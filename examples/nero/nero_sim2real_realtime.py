"""Real-time ROS2 <-> MuJoCo Sim-vs-Real comparator, external force estimator & 3D visualizer."""

from __future__ import annotations

import argparse
import csv
import json
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from examples.nero.nero_mujoco import build_nero_mujoco_model
from examples.nero.nero_sim2real_validation import evaluate_friction_torque
from examples.nero.workcell_config import (
    DEFAULT_NERO_MESH_DIR,
    DEFAULT_NERO_URDF,
    DEFAULT_SAFE_Q0,
    NERO_ARM_JOINT_NAMES,
)


# Conservative per-joint dynamic external torque detection deadbands (Nm), augmented
# near zero velocity by the identified Coulomb stiction band [-Fc, +Fc].
DEFAULT_EXT_TAU_THRESHOLDS_NM = np.array(
    [0.45, 1.15, 0.55, 0.75, 0.20, 0.26, 0.18],
    dtype=float,
)


def _extract_coulomb_magnitudes(
    id_friction: NDArray[np.float64],
    friction_cfg: dict[str, Any],
) -> NDArray[np.float64]:
    """Extract per-joint Coulomb magnitude Fc (Nm) matching friction_parameter_names order."""

    f = np.asarray(id_friction, dtype=float).reshape(-1)
    asym = bool(friction_cfg.get("asymmetric_coulomb", False))
    inc_off = bool(friction_cfg.get("include_offset", True))
    if asym:
        stride = 4 if inc_off else 3
        fc_pos = np.abs(f[1::stride]) if f.size >= 7 * stride else np.zeros(7)
        fc_neg = np.abs(f[2::stride]) if f.size >= 7 * stride else np.zeros(7)
        return np.maximum(fc_pos, fc_neg)
    stride = 3 if inc_off else 2
    return np.abs(f[1::stride]) if f.size >= 7 * stride else np.zeros(7)


def _launch_passive_viewer(model: mujoco.MjModel, data: mujoco.MjData) -> Any:
    import mujoco.viewer

    return mujoco.viewer.launch_passive(model, data)


@dataclass
class CausalJointStateFilter:
    """Low-latency causal EMA filter for live velocity, acceleration, and torque estimation."""

    alpha_vel: float = 0.25
    alpha_acc: float = 0.20
    alpha_tau: float = 0.25
    alpha_ext: float = 0.15
    prev_t: float | None = None
    qd_filt: NDArray[np.float64] | None = None
    prev_qd_filt: NDArray[np.float64] | None = None
    qdd_filt: NDArray[np.float64] | None = None
    tau_filt: NDArray[np.float64] | None = None
    tau_ext_filt: NDArray[np.float64] | None = None

    def update(
        self,
        t_sec: float,
        qd_meas: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        qd = np.asarray(qd_meas, dtype=float).reshape(7)
        if self.prev_t is None or self.qd_filt is None:
            self.prev_t = float(t_sec)
            self.qd_filt = qd.copy()
            self.prev_qd_filt = qd.copy()
            self.qdd_filt = np.zeros(7, dtype=float)
            return self.qd_filt.copy(), self.qdd_filt.copy()

        dt = max(1e-4, float(t_sec) - self.prev_t)
        self.prev_t = float(t_sec)
        self.qd_filt = self.alpha_vel * qd + (1.0 - self.alpha_vel) * self.qd_filt
        raw_acc = (self.qd_filt - self.prev_qd_filt) / dt
        self.prev_qd_filt = self.qd_filt.copy()
        self.qdd_filt = self.alpha_acc * raw_acc + (1.0 - self.alpha_acc) * self.qdd_filt
        return self.qd_filt.copy(), self.qdd_filt.copy()

    def update_torque(self, tau_meas: NDArray[np.float64]) -> NDArray[np.float64]:
        tau = np.asarray(tau_meas, dtype=float).reshape(7)
        if self.tau_filt is None:
            self.tau_filt = tau.copy()
        else:
            self.tau_filt = self.alpha_tau * tau + (1.0 - self.alpha_tau) * self.tau_filt
        return self.tau_filt.copy()

    def update_ext_torque(self, tau_ext_raw: NDArray[np.float64]) -> NDArray[np.float64]:
        te = np.asarray(tau_ext_raw, dtype=float).reshape(7)
        if self.tau_ext_filt is None:
            self.tau_ext_filt = te.copy()
        else:
            self.tau_ext_filt = self.alpha_ext * te + (1.0 - self.alpha_ext) * self.tau_ext_filt
        return self.tau_ext_filt.copy()


@dataclass(frozen=True)
class ExternalForceEstimate:
    """Instantaneous external joint torque, isolated contact link, and 3D world force."""

    tau_ext_nm: NDArray[np.float64]
    ratios: NDArray[np.float64]
    active_joints: list[int]
    dominant_joint: int
    contact_active: bool
    contact_link_idx: int
    contact_body_name: str
    contact_point_world: NDArray[np.float64]
    force_world_n: NDArray[np.float64]
    force_mag_n: float
    ee_force_world_n: NDArray[np.float64]


class ExternalForceEstimator:
    """Estimates 3D external contact forces and isolates impacted Nero links."""

    def __init__(
        self,
        *,
        thresholds_nm: NDArray[np.float64] = DEFAULT_EXT_TAU_THRESHOLDS_NM,
        threshold_scale: float = 1.0,
        coulomb_nm: NDArray[np.float64] | None = None,
        stiction_vel_scale: float = 0.05,
        damping: float = 0.05,
    ) -> None:
        self.thresholds_nm = (
            np.asarray(thresholds_nm, dtype=float).reshape(7) * float(threshold_scale)
        )
        self.coulomb_nm = (
            np.zeros(7, dtype=float)
            if coulomb_nm is None
            else np.abs(np.asarray(coulomb_nm, dtype=float).reshape(7))
        )
        self.stiction_vel_scale = float(stiction_vel_scale)
        self.damping = float(damping)
        self._body_id_cache: dict[str, int] = {}

    def dynamic_thresholds(self, qd: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
        """Return effective external torque deadband including zero-velocity stiction margin."""

        if qd is None:
            return self.thresholds_nm
        qd_arr = np.asarray(qd, dtype=float).reshape(7)
        stiction = 1.15 * self.coulomb_nm * (
            1.0 - np.abs(np.tanh(qd_arr / max(self.stiction_vel_scale, 1e-3)))
        )
        return self.thresholds_nm + stiction

    def _body_id(self, model: mujoco.MjModel, body_name: str) -> int:
        if body_name not in self._body_id_cache:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name))
            if bid < 0:
                raise ValueError(f"body {body_name!r} not found in MuJoCo model")
            self._body_id_cache[body_name] = bid
        return self._body_id_cache[body_name]

    def _solve_link_force(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        link_idx: int,
        tau_ext: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        body_name = f"link{link_idx}"
        bid = self._body_id(model, body_name)
        if link_idx == 7:
            r7 = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)
            p_app = np.asarray(data.xpos[bid], dtype=float) + r7 @ np.array(
                [0.10, 0.0, -0.02], dtype=float
            )
        elif link_idx == 4:
            r4 = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)
            p_app = np.asarray(data.xpos[bid], dtype=float) + r4 @ np.array(
                [0.0, -0.09, 0.0], dtype=float
            )
        else:
            p_app = np.asarray(data.xipos[bid], dtype=float).copy()
        jacp = np.zeros((3, model.nv), dtype=float)
        jacr = np.zeros((3, model.nv), dtype=float)
        mujoco.mj_jac(model, data, jacp, jacr, p_app, bid)
        j_sub = jacp[:, :link_idx]
        jjt = j_sub @ j_sub.T + (self.damping**2) * np.eye(3, dtype=float)
        force = np.linalg.solve(jjt, j_sub @ tau_ext[:link_idx])
        return p_app, np.asarray(force, dtype=float)

    def estimate(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        tau_real_filt: NDArray[np.float64],
        tau_id: NDArray[np.float64],
        tau_ext_override: NDArray[np.float64] | None = None,
        qd: NDArray[np.float64] | None = None,
    ) -> ExternalForceEstimate:
        """Estimate external torque/force on robot from ``tau_ext = tau_id - tau_real``."""

        if tau_ext_override is not None:
            tau_ext = np.asarray(tau_ext_override, dtype=float).reshape(7)
        else:
            tau_ext = np.asarray(tau_id, dtype=float).reshape(7) - np.asarray(
                tau_real_filt, dtype=float
            ).reshape(7)
        thr = self.dynamic_thresholds(qd)
        ratios = np.abs(tau_ext) / np.maximum(thr, 1e-6)
        active_joints = [j + 1 for j in range(7) if ratios[j] >= 1.0]
        dominant_joint = int(np.argmax(ratios)) + 1

        # Always compute continuous distal link7 force estimate for smooth plots.
        p_ee, f_ee = self._solve_link_force(model, data, link_idx=7, tau_ext=tau_ext)

        if active_joints:
            contact_active = True
            contact_link_idx = max(active_joints)
            contact_body_name = f"link{contact_link_idx}"
            if contact_link_idx == 7:
                p_contact, f_contact = p_ee, f_ee
            else:
                p_contact, f_contact = self._solve_link_force(
                    model, data, link_idx=contact_link_idx, tau_ext=tau_ext
                )
            f_mag = float(np.linalg.norm(f_contact))
        else:
            contact_active = False
            contact_link_idx = 0
            contact_body_name = "none"
            p_contact = p_ee
            f_contact = np.zeros(3, dtype=float)
            f_mag = 0.0

        return ExternalForceEstimate(
            tau_ext_nm=tau_ext,
            ratios=ratios,
            active_joints=active_joints,
            dominant_joint=dominant_joint,
            contact_active=contact_active,
            contact_link_idx=contact_link_idx,
            contact_body_name=contact_body_name,
            contact_point_world=p_contact,
            force_world_n=f_contact,
            force_mag_n=f_mag,
            ee_force_world_n=f_ee,
        )


def _joint_indicator_color(ratio: float) -> NDArray[np.float32]:
    if ratio >= 1.2:
        return np.array([0.96, 0.18, 0.12, 0.95], dtype=np.float32)  # Red: strongly loaded
    if ratio >= 1.0:
        return np.array([1.0, 0.45, 0.08, 0.95], dtype=np.float32)  # Orange: active contact
    if ratio >= 0.7:
        return np.array([0.96, 0.76, 0.12, 0.90], dtype=np.float32)  # Amber: near threshold
    return np.array([0.18, 0.78, 0.45, 0.75], dtype=np.float32)  # Green: free motion


def populate_force_scene(
    scene: mujoco.MjvScene,
    model_viz: mujoco.MjModel,
    data_viz: mujoco.MjData,
    est: ExternalForceEstimate,
    *,
    rmse_id_nm: float | None = None,
    reset_ngeom: bool = False,
) -> None:
    """Inject 3D external force vectors, joint torque spheres/arrows, and labels into MjvScene."""

    if reset_ngeom:
        scene.ngeom = 0
    mujoco.mj_kinematics(model_viz, data_viz)
    ident_mat = np.eye(3, dtype=float).ravel()

    def _next_geom() -> mujoco.MjvGeom | None:
        if scene.ngeom >= scene.maxgeom:
            return None
        g = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        return g

    # 1. Per-joint load indicator spheres + active torque axis arrows at joints 1..7
    n_j = min(7, int(data_viz.xanchor.shape[0]))
    for j in range(n_j):
        anchor = np.asarray(data_viz.xanchor[j], dtype=float)
        axis = np.asarray(data_viz.xaxis[j], dtype=float)
        norm_a = float(np.linalg.norm(axis))
        u_axis = axis / norm_a if norm_a > 1e-8 else np.array([0.0, 0.0, 1.0])
        # Slightly separate concentric yaw/pitch pivots visually along joint axis.
        offset = 0.042 if (j % 2 == 0) else 0.0
        vis_pos = anchor + offset * u_axis

        ratio = float(est.ratios[j])
        radius = float(np.clip(0.015 + 0.014 * min(ratio, 2.2), 0.015, 0.048))
        g_sph = _next_geom()
        if g_sph is None:
            break
        mujoco.mjv_initGeom(
            g_sph,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0.0, 0.0], dtype=float),
            vis_pos,
            ident_mat,
            _joint_indicator_color(ratio),
        )
        if ratio >= 1.0:
            if (j + 1) == est.dominant_joint and (j + 1) != est.contact_link_idx:
                g_sph.label = f"J{j+1} {est.tau_ext_nm[j]:+.2f}Nm".encode("ascii", "ignore")
            else:
                g_sph.label = b""
            # Draw joint torque direction arrow along +/- joint axis
            g_jarr = _next_geom()
            if g_jarr is not None:
                sgn = 1.0 if est.tau_ext_nm[j] >= 0.0 else -1.0
                j_len = float(np.clip(0.055 + 0.020 * ratio, 0.06, 0.16))
                mujoco.mjv_initGeom(
                    g_jarr,
                    mujoco.mjtGeom.mjGEOM_ARROW,
                    np.zeros(3, dtype=float),
                    np.zeros(3, dtype=float),
                    ident_mat,
                    np.array([1.0, 0.55, 0.05, 0.90], dtype=np.float32),
                )
                mujoco.mjv_connector(
                    g_jarr,
                    mujoco.mjtGeom.mjGEOM_ARROW,
                    0.006,
                    vis_pos,
                    vis_pos + sgn * j_len * u_axis,
                )
        else:
            g_sph.label = b""

    # 2. Isolated contact marker & 3D external force arrow pointing INTO contact link
    if est.contact_active and est.force_mag_n >= 0.3:
        p_c = np.asarray(est.contact_point_world, dtype=float)
        g_hit = _next_geom()
        if g_hit is not None:
            mujoco.mjv_initGeom(
                g_hit,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.028, 0.0, 0.0], dtype=float),
                p_c,
                ident_mat,
                np.array([1.0, 0.15, 0.05, 0.85], dtype=np.float32),
            )
            g_hit.label = b""

        u_f = est.force_world_n / max(est.force_mag_n, 1e-8)
        arrow_len = float(np.clip(0.08 + 0.018 * est.force_mag_n, 0.08, 0.36))
        p_tail = p_c - u_f * arrow_len
        g_f = _next_geom()
        if g_f is not None:
            mujoco.mjv_initGeom(
                g_f,
                mujoco.mjtGeom.mjGEOM_ARROW,
                np.zeros(3, dtype=float),
                np.zeros(3, dtype=float),
                ident_mat,
                np.array([1.0, 0.14, 0.05, 0.96], dtype=np.float32),
            )
            mujoco.mjv_connector(
                g_f,
                mujoco.mjtGeom.mjGEOM_ARROW,
                0.012,
                p_tail,
                p_c,
            )
            g_f.label = f"F={est.force_mag_n:.1f}N @ {est.contact_body_name}".encode(
                "ascii", "ignore"
            )

    # 3. Floating status banner positioned cleanly in top-left clear area
    g_lbl = _next_geom()
    if g_lbl is not None:
        if est.contact_active:
            dom = est.dominant_joint
            txt = f"{est.contact_body_name.upper()} | F={est.force_mag_n:.1f}N | max:J{dom}"
            rgba = np.array([1.0, 0.25, 0.10, 0.95], dtype=np.float32)
        else:
            rmse_txt = f" | RMSE={rmse_id_nm:.2f}Nm" if rmse_id_nm is not None else ""
            txt = f"FREE{rmse_txt}"
            rgba = np.array([0.20, 0.85, 0.50, 0.85], dtype=np.float32)
        mujoco.mjv_initGeom(
            g_lbl,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.004, 0.0, 0.0], dtype=float),
            np.array([0.12, -0.32, 0.88], dtype=float),
            ident_mat,
            rgba,
        )
        g_lbl.label = txt.encode("ascii", "ignore")


@dataclass
class RealtimeSim2RealComparator:
    """Computes live Nominal & Identified MuJoCo torques and external forces."""

    model_nom: mujoco.MjModel
    data_nom: mujoco.MjData
    model_id: mujoco.MjModel
    data_id: mujoco.MjData
    id_friction: NDArray[np.float64]
    friction_cfg: dict[str, Any]
    model_viz: mujoco.MjModel | None = None
    data_viz: mujoco.MjData | None = None
    effort_to_torque_scale: NDArray[np.float64] = field(
        default_factory=lambda: np.ones(7, dtype=float)
    )
    j6_velocity_ratio: float = 1.0
    threshold_scale: float = 1.0
    tare_samples: int = 0
    state_filter: CausalJointStateFilter = field(default_factory=CausalJointStateFilter)
    force_estimator: ExternalForceEstimator = field(init=False)
    _tare_buf: list[NDArray[np.float64]] = field(default_factory=list)
    _tau_bias_offset: NDArray[np.float64] = field(default_factory=lambda: np.zeros(7, dtype=float))
    last_estimate: ExternalForceEstimate | None = None

    times: list[float] = field(default_factory=list)
    q_log: list[list[float]] = field(default_factory=list)
    tau_real_log: list[list[float]] = field(default_factory=list)
    tau_nom_log: list[list[float]] = field(default_factory=list)
    tau_id_log: list[list[float]] = field(default_factory=list)
    tau_grav_log: list[list[float]] = field(default_factory=list)
    tau_ext_log: list[list[float]] = field(default_factory=list)
    force_world_log: list[list[float]] = field(default_factory=list)
    contact_link_log: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        coulomb_nm = _extract_coulomb_magnitudes(self.id_friction, self.friction_cfg)
        self.force_estimator = ExternalForceEstimator(
            threshold_scale=self.threshold_scale,
            coulomb_nm=coulomb_nm,
        )

    @classmethod
    def from_params_json(
        cls,
        params_json: Path,
        *,
        urdf_path: Path = DEFAULT_NERO_URDF,
        mesh_dir: Path = DEFAULT_NERO_MESH_DIR,
        include_workcell: bool = True,
        threshold_scale: float = 1.0,
        tare_samples: int = 0,
    ) -> "RealtimeSim2RealComparator":
        cfg = json.loads(params_json.read_text(encoding="utf-8"))
        id_full = np.asarray(cfg["full_dynamic_parameters"], dtype=float)
        id_fric = np.asarray(cfg["friction_parameters"], dtype=float)
        fric_cfg = dict(cfg["friction_config"])
        inc_motor = bool(cfg.get("include_motor_dynamics", False))
        effort_scale = np.asarray(
            cfg.get("effort_to_torque_scale", np.ones(7, dtype=float)),
            dtype=float,
        ).reshape(7)
        j6_ratio = float(cfg.get("j6_velocity_ratio", 1.0))

        model_nom, data_nom = build_nero_mujoco_model(
            urdf_path=urdf_path,
            mesh_dir=mesh_dir,
            include_workcell=False,
            include_d405=True,
        )
        # Keep dynamics model free of workcell contacts so mj_inverse/qfrc_bias
        # are never polluted by virtual obstacle contact impulses.
        model_id, data_id = build_nero_mujoco_model(
            urdf_path=urdf_path,
            mesh_dir=mesh_dir,
            include_workcell=False,
            include_d405=True,
            identified_full_params=id_full,
            include_motor_dynamics=inc_motor,
        )
        model_viz: mujoco.MjModel | None = None
        data_viz: mujoco.MjData | None = None
        if include_workcell:
            model_viz, data_viz = build_nero_mujoco_model(
                urdf_path=urdf_path,
                mesh_dir=mesh_dir,
                include_workcell=True,
                include_d405=True,
                identified_full_params=id_full,
                include_motor_dynamics=inc_motor,
            )
        return cls(
            model_nom=model_nom,
            data_nom=data_nom,
            model_id=model_id,
            data_id=data_id,
            id_friction=id_fric,
            friction_cfg=fric_cfg,
            model_viz=model_viz,
            data_viz=data_viz,
            effort_to_torque_scale=effort_scale,
            j6_velocity_ratio=j6_ratio,
            threshold_scale=threshold_scale,
            tare_samples=tare_samples,
        )

    def step(
        self,
        *,
        t_sec: float,
        q: NDArray[np.float64],
        qd_raw: NDArray[np.float64],
        tau_real: NDArray[np.float64],
    ) -> dict[str, Any]:
        q_arr = np.asarray(q, dtype=float).reshape(7)
        qd_corr = np.asarray(qd_raw, dtype=float).reshape(7).copy()
        if abs(self.j6_velocity_ratio) > 1e-6:
            qd_corr[5] = qd_corr[5] / float(self.j6_velocity_ratio)
        qd_filt, qdd_filt = self.state_filter.update(t_sec, qd_corr)
        tau_arr = np.asarray(tau_real, dtype=float).reshape(7) * self.effort_to_torque_scale
        tau_real_filt = self.state_filter.update_torque(tau_arr)

        self.data_nom.qpos[:7] = q_arr
        self.data_nom.qvel[:7] = qd_filt
        self.data_nom.qacc[:7] = qdd_filt
        mujoco.mj_inverse(self.model_nom, self.data_nom)
        tau_nom = self.data_nom.qfrc_inverse[:7].copy()

        self.data_id.qpos[:7] = q_arr
        self.data_id.qvel[:7] = qd_filt
        self.data_id.qacc[:7] = qdd_filt
        mujoco.mj_inverse(self.model_id, self.data_id)
        tau_id_rbd = self.data_id.qfrc_inverse[:7].copy()
        tau_fric = evaluate_friction_torque(
            qd_filt[None, :], self.id_friction, self.friction_cfg
        )[0]
        tau_id = tau_id_rbd + tau_fric

        # Compute Jacobians & xipos on data_id at (q_arr, qd_filt) before gravity check.
        mujoco.mj_kinematics(self.model_id, self.data_id)
        if self.tare_samples > 0 and len(self._tare_buf) < self.tare_samples:
            self._tare_buf.append((tau_id - tau_real_filt).copy())
            if len(self._tare_buf) == self.tare_samples:
                self._tau_bias_offset = np.mean(self._tare_buf, axis=0)

        tau_ext_filt = self.state_filter.update_ext_torque(
            tau_id - (tau_real_filt + self._tau_bias_offset)
        )
        est = self.force_estimator.estimate(
            self.model_id,
            self.data_id,
            tau_real_filt=tau_real_filt + self._tau_bias_offset,
            tau_id=tau_id,
            tau_ext_override=tau_ext_filt,
            qd=qd_filt,
        )
        self.last_estimate = est

        # Zero-vel forward only for gravity vector readout.
        self.data_id.qvel[:7] = 0.0
        self.data_id.qacc[:7] = 0.0
        mujoco.mj_forward(self.model_id, self.data_id)
        tau_grav = self.data_id.qfrc_bias[:7].copy()

        # Keep live kinematic pose on data_viz (or data_id) for viewer sync.
        if self.model_viz is not None and self.data_viz is not None:
            self.data_viz.qpos[:7] = q_arr
            self.data_viz.qvel[:7] = qd_filt
            mujoco.mj_kinematics(self.model_viz, self.data_viz)
        else:
            self.data_id.qpos[:7] = q_arr
            self.data_id.qvel[:7] = qd_filt
            mujoco.mj_kinematics(self.model_id, self.data_id)

        self.times.append(float(t_sec))
        self.q_log.append(q_arr.tolist())
        self.tau_real_log.append(tau_arr.tolist())
        self.tau_nom_log.append(tau_nom.tolist())
        self.tau_id_log.append(tau_id.tolist())
        self.tau_grav_log.append(tau_grav.tolist())
        self.tau_ext_log.append(est.tau_ext_nm.tolist())
        self.force_world_log.append(est.force_world_n.tolist())
        self.contact_link_log.append(int(est.contact_link_idx))
        return {
            "tau_real": tau_arr,
            "tau_nom": tau_nom,
            "tau_id": tau_id,
            "tau_grav": tau_grav,
            "ext_force": est,
        }

    def rolling_summary(self, window: int = 200) -> dict[str, Any]:
        if not self.times:
            return {"samples": 0}
        real = np.asarray(self.tau_real_log[-window:], dtype=float)
        nom = np.asarray(self.tau_nom_log[-window:], dtype=float)
        ident = np.asarray(self.tau_id_log[-window:], dtype=float)
        f_w = np.asarray(self.force_world_log[-window:], dtype=float)
        c_links = np.asarray(self.contact_link_log[-window:], dtype=int)
        f_mags = np.linalg.norm(f_w, axis=1)

        rmse_nom = np.sqrt(np.mean((real - nom) ** 2, axis=0))
        rmse_id = np.sqrt(np.mean((real - ident) ** 2, axis=0))
        link_counts = {
            f"link{k}": int(np.sum(c_links == k)) for k in range(1, 8) if np.any(c_links == k)
        }
        return {
            "samples": len(self.times),
            "window": int(real.shape[0]),
            "effort_to_torque_scale": self.effort_to_torque_scale.round(5).tolist(),
            "j6_velocity_ratio": float(self.j6_velocity_ratio),
            "nominal_rmse_per_joint_nm": rmse_nom.round(4).tolist(),
            "identified_rmse_per_joint_nm": rmse_id.round(4).tolist(),
            "nominal_overall_rmse_nm": float(np.sqrt(np.mean((real - nom) ** 2))),
            "identified_overall_rmse_nm": float(np.sqrt(np.mean((real - ident) ** 2))),
            "contact_sample_count": int(np.sum(c_links > 0)),
            "max_ext_force_n": float(np.max(f_mags)),
            "contact_link_counts": link_counts,
        }

    def save_session(self, output_dir: Path) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = self.rolling_summary(window=max(1, len(self.times)))
        if not self.times:
            return summary

        t_arr = np.asarray(self.times, dtype=float)
        q_arr = np.asarray(self.q_log, dtype=float)
        real_arr = np.asarray(self.tau_real_log, dtype=float)
        nom_arr = np.asarray(self.tau_nom_log, dtype=float)
        id_arr = np.asarray(self.tau_id_log, dtype=float)
        grav_arr = np.asarray(self.tau_grav_log, dtype=float)
        ext_arr = np.asarray(self.tau_ext_log, dtype=float)
        f_arr = np.asarray(self.force_world_log, dtype=float)
        link_arr = np.asarray(self.contact_link_log, dtype=np.int64)

        np.savez_compressed(
            output_dir / "realtime_sim2real_log.npz",
            time=t_arr,
            q=q_arr,
            tau_real=real_arr,
            tau_nominal=nom_arr,
            tau_identified=id_arr,
            tau_gravity=grav_arr,
            tau_ext=ext_arr,
            force_world=f_arr,
            contact_link=link_arr,
        )
        with (output_dir / "realtime_sim2real_log.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                ["time", "contact_link", "force_x_n", "force_y_n", "force_z_n", "force_mag_n"]
                + [f"tau_ext_{j}" for j in NERO_ARM_JOINT_NAMES]
                + [f"tau_real_{j}" for j in NERO_ARM_JOINT_NAMES]
                + [f"tau_nom_{j}" for j in NERO_ARM_JOINT_NAMES]
                + [f"tau_id_{j}" for j in NERO_ARM_JOINT_NAMES]
                + [f"tau_grav_{j}" for j in NERO_ARM_JOINT_NAMES]
            )
            for i in range(t_arr.size):
                w.writerow(
                    [
                        t_arr[i],
                        int(link_arr[i]),
                        f_arr[i, 0],
                        f_arr[i, 1],
                        f_arr[i, 2],
                        float(np.linalg.norm(f_arr[i])),
                        *ext_arr[i],
                        *real_arr[i],
                        *nom_arr[i],
                        *id_arr[i],
                        *grav_arr[i],
                    ]
                )
        (output_dir / "realtime_sim2real_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        return summary


def _sync_viewer(
    *,
    comparator: RealtimeSim2RealComparator,
    passive_viewer: Any,
    step_out: dict[str, Any],
    stats: dict[str, Any] | None = None,
) -> bool:
    if passive_viewer is None:
        return True
    if not passive_viewer.is_running():
        return False
    est: ExternalForceEstimate = step_out["ext_force"]
    v_model = comparator.model_viz if comparator.model_viz is not None else comparator.model_id
    v_data = comparator.data_viz if comparator.data_viz is not None else comparator.data_id
    rmse_val = None if stats is None else stats.get("identified_overall_rmse_nm")
    with passive_viewer.lock():
        populate_force_scene(
            passive_viewer.user_scn,
            v_model,
            v_data,
            est,
            rmse_id_nm=rmse_val,
            reset_ngeom=True,
        )
    passive_viewer.sync()
    return True


def _format_status_line(prefix: str, stats: dict[str, Any], est: ExternalForceEstimate) -> str:
    if est.contact_active:
        j_str = ",".join(f"J{j}" for j in est.active_joints)
        fx, fy, fz = est.force_world_n
        ext_str = (
            f"CONTACT {est.contact_body_name} | active=[{j_str}] | "
            f"F={est.force_mag_n:.1f}N [{fx:+.1f},{fy:+.1f},{fz:+.1f}]"
        )
    else:
        ext_str = f"FREE (max tau_ext={np.max(np.abs(est.tau_ext_nm)):.2f} Nm)"
    return (
        f"[{prefix}] nom_rmse={stats['nominal_overall_rmse_nm']:.4f} -> "
        f"id_rmse={stats['identified_overall_rmse_nm']:.4f} Nm | {ext_str}"
    )


def render_force_overlay_preview(
    comparator: RealtimeSim2RealComparator,
    snapshots: list[tuple[str, NDArray[np.float64], ExternalForceEstimate]],
    output_path: Path,
    *,
    width: int = 560,
    height: int = 440,
) -> Path | None:
    """Render an offscreen multi-panel MuJoCo image showing 3D external force overlays."""

    v_model = comparator.model_viz if comparator.model_viz is not None else comparator.model_id
    v_data = comparator.data_viz if comparator.data_viz is not None else comparator.data_id

    renderer = None
    for backend in ("egl", "osmesa"):
        try:
            import os

            os.environ["MUJOCO_GL"] = backend
            renderer = mujoco.Renderer(v_model, height=height, width=width)
            break
        except Exception:
            renderer = None
    if renderer is None:
        return None

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    frames = []
    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[3] = 0
    try:
        for title, q_snap, est in snapshots:
            v_data.qpos[:7] = q_snap
            mujoco.mj_forward(v_model, v_data)
            renderer.update_scene(v_data, camera="front_iso", scene_option=scene_opt)
            populate_force_scene(renderer.scene, v_model, v_data, est, reset_ngeom=False)
            frames.append((title, renderer.render().copy(), est))
    finally:
        renderer.close()

    fig, axes = plt.subplots(1, len(frames), figsize=(5.2 * len(frames), 4.6), layout="constrained")
    axes_flat = np.atleast_1d(axes).reshape(-1)
    for ax, (title, img, est) in zip(axes_flat, frames):
        ax.imshow(img)
        if est.contact_active:
            subtitle = (
                f"{title}\nDetected: {est.contact_body_name}, F={est.force_mag_n:.1f}N, "
                f"Active: {','.join(f'J{j}' for j in est.active_joints)}"
            )
        else:
            subtitle = f"{title}\nFree Motion (no contact detected)"
        ax.set_title(subtitle, fontsize=9.5)
        ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_replay_mode(
    comparator: RealtimeSim2RealComparator,
    *,
    npz_path: Path,
    speed: float = 1.0,
    max_samples: int = 0,
    viewer: bool = False,
    print_every: int = 50,
) -> dict[str, Any]:
    raw = np.load(npz_path, allow_pickle=True)
    t_all = np.asarray(raw["feedback_time"], dtype=float)
    q_all = np.asarray(raw["feedback_position"], dtype=float)[:, :7]
    qd_all = np.asarray(raw["feedback_velocity"], dtype=float)[:, :7]
    tau_all = np.asarray(raw["feedback_effort"], dtype=float)[:, :7]
    if max_samples > 0 and t_all.size > max_samples:
        t_all = t_all[:max_samples]
        q_all = q_all[:max_samples]
        qd_all = qd_all[:max_samples]
        tau_all = tau_all[:max_samples]

    passive_viewer = None
    if viewer:
        v_model = comparator.model_viz if comparator.model_viz is not None else comparator.model_id
        v_data = comparator.data_viz if comparator.data_viz is not None else comparator.data_id
        passive_viewer = _launch_passive_viewer(v_model, v_data)

    try:
        t0_wall = time.monotonic()
        t0_data = float(t_all[0])
        for i in range(t_all.size):
            if speed > 0.0:
                target_wall = t0_wall + (float(t_all[i]) - t0_data) / float(speed)
                rem = target_wall - time.monotonic()
                if rem > 0.0:
                    time.sleep(min(rem, 0.05))
            out = comparator.step(
                t_sec=float(t_all[i]),
                q=q_all[i],
                qd_raw=qd_all[i],
                tau_real=tau_all[i],
            )
            stats = comparator.rolling_summary(window=max(1, print_every or 50))
            if not _sync_viewer(
                comparator=comparator,
                passive_viewer=passive_viewer,
                step_out=out,
                stats=stats,
            ):
                break
            if print_every > 0 and (i + 1) % print_every == 0:
                print(_format_status_line(f"Replay {i+1}/{t_all.size}", stats, out["ext_force"]))
    finally:
        if passive_viewer is not None:
            passive_viewer.close()
    return comparator.rolling_summary(window=max(1, len(comparator.times)))


def run_demo_force_mode(
    comparator: RealtimeSim2RealComparator,
    *,
    speed: float = 1.0,
    viewer: bool = False,
    print_every: int = 50,
    preview_path: Path | None = None,
) -> dict[str, Any]:
    """Simulate a 6s trajectory with injected elbow (link4) and TCP (link7) pushes."""

    dt = 0.01
    t_all = np.arange(0.0, 6.0 + 1e-9, dt, dtype=float)
    q_all = np.tile(DEFAULT_SAFE_Q0, (t_all.size, 1))
    q_all[:, 0] += 0.22 * np.sin(2.0 * np.pi * t_all / 6.0)
    q_all[:, 1] += 0.10 * np.sin(2.0 * np.pi * t_all / 3.0)
    q_all[:, 2] += 0.18 * np.sin(2.0 * np.pi * t_all / 3.0)
    q_all[:, 3] += 0.22 * np.sin(2.0 * np.pi * t_all / 6.0)
    q_all[:, 4] += 0.20 * np.sin(4.0 * np.pi * t_all / 6.0)
    q_all[:, 5] += 0.18 * np.sin(2.0 * np.pi * t_all / 3.0)
    q_all[:, 6] += 0.20 * np.sin(4.0 * np.pi * t_all / 6.0)
    qd_all = np.gradient(q_all, t_all, axis=0, edge_order=2)
    qdd_all = np.gradient(qd_all, t_all, axis=0, edge_order=2)

    m_id, d_id = comparator.model_id, comparator.data_id
    passive_viewer = None
    if viewer:
        v_model = comparator.model_viz if comparator.model_viz is not None else m_id
        v_data = comparator.data_viz if comparator.data_viz is not None else d_id
        passive_viewer = _launch_passive_viewer(v_model, v_data)

    capture_indices = {
        50: "t=0.5s Free Motion",
        200: "t=2.0s Forearm Push (-10X, -10Z N)",
        450: "t=4.5s Gripper Push (+6X, -10Y, -8Z N)",
    }
    snapshots: list[tuple[str, NDArray[np.float64], ExternalForceEstimate]] = []

    try:
        t0_wall = time.monotonic()
        for i, t_s in enumerate(t_all):
            if speed > 0.0:
                rem = t0_wall + t_s / float(speed) - time.monotonic()
                if rem > 0.0:
                    time.sleep(min(rem, 0.05))

            d_id.qpos[:7] = q_all[i]
            d_id.qvel[:7] = qd_all[i]
            d_id.qacc[:7] = qdd_all[i]
            mujoco.mj_inverse(m_id, d_id)
            tau_free = d_id.qfrc_inverse[:7].copy() + evaluate_friction_torque(
                qd_all[i : i + 1], comparator.id_friction, comparator.friction_cfg
            )[0]

            # Inject external wrench at link4 (1..3s) or link7 TCP (3.5..5.5s).
            mujoco.mj_kinematics(m_id, d_id)
            mujoco.mj_comPos(m_id, d_id)
            tau_ext_true = np.zeros(7, dtype=float)
            if 1.0 <= t_s < 3.0:
                bid = mujoco.mj_name2id(m_id, mujoco.mjtObj.mjOBJ_BODY, "link4")
                jacp = np.zeros((3, m_id.nv), dtype=float)
                jacr = np.zeros((3, m_id.nv), dtype=float)
                r4 = np.asarray(d_id.xmat[bid], dtype=float).reshape(3, 3)
                p4 = np.asarray(d_id.xpos[bid], dtype=float) + r4 @ np.array([0.0, -0.14, 0.0])
                mujoco.mj_jac(m_id, d_id, jacp, jacr, p4, bid)
                f_ext = np.array([-10.0, 0.0, -10.0], dtype=float)
                tau_ext_true = jacp[:, :7].T @ f_ext
            elif 3.5 <= t_s < 5.5:
                bid = mujoco.mj_name2id(m_id, mujoco.mjtObj.mjOBJ_BODY, "link7")
                jacp = np.zeros((3, m_id.nv), dtype=float)
                jacr = np.zeros((3, m_id.nv), dtype=float)
                r7 = np.asarray(d_id.xmat[bid], dtype=float).reshape(3, 3)
                p_tip = np.asarray(d_id.xpos[bid], dtype=float) + r7 @ np.array([0.10, 0.0, -0.02])
                mujoco.mj_jac(m_id, d_id, jacp, jacr, p_tip, bid)
                f_ext = np.array([6.0, -10.0, -8.0], dtype=float)
                tau_ext_true = jacp[:, :7].T @ f_ext

            tau_meas_nm = tau_free - tau_ext_true
            # Convert to raw ROS effort units so comparator scales consistently.
            effort_in = tau_meas_nm / comparator.effort_to_torque_scale
            qd_in = qd_all[i].copy()
            qd_in[5] *= comparator.j6_velocity_ratio

            out = comparator.step(
                t_sec=float(t_s),
                q=q_all[i],
                qd_raw=qd_in,
                tau_real=effort_in,
            )
            if i in capture_indices:
                snapshots.append((capture_indices[i], q_all[i].copy(), out["ext_force"]))

            stats = comparator.rolling_summary(window=max(1, print_every or 50))
            if not _sync_viewer(
                comparator=comparator,
                passive_viewer=passive_viewer,
                step_out=out,
                stats=stats,
            ):
                break
            if print_every > 0 and (i + 1) % print_every == 0:
                print(_format_status_line(f"Demo t={t_s:.2f}s", stats, out["ext_force"]))
    finally:
        if passive_viewer is not None:
            passive_viewer.close()

    if preview_path is not None and snapshots:
        render_force_overlay_preview(comparator, snapshots, preview_path)

    return comparator.rolling_summary(window=max(1, len(comparator.times)))


def run_ros2_live_mode(
    comparator: RealtimeSim2RealComparator,
    *,
    viewer: bool = False,
    duration_s: float = 0.0,
    print_every: int = 50,
) -> dict[str, Any]:
    import rclpy
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = rclpy.create_node("nero_sim2real_realtime_monitor")
    passive_viewer = None
    if viewer:
        v_model = comparator.model_viz if comparator.model_viz is not None else comparator.model_id
        v_data = comparator.data_viz if comparator.data_viz is not None else comparator.data_id
        passive_viewer = _launch_passive_viewer(v_model, v_data)

    stop_flag = {"stop": False}

    def _on_sig(_s, _f) -> None:
        stop_flag["stop"] = True

    prev_int = signal.signal(signal.SIGINT, _on_sig)
    prev_term = signal.signal(signal.SIGTERM, _on_sig)

    t0 = time.monotonic()
    joint_names = list(NERO_ARM_JOINT_NAMES)
    latest_out: dict[str, Any] = {"out": None, "t_rel": 0.0}

    def _extract(msg: JointState, field_name: str) -> NDArray[np.float64]:
        vals = list(getattr(msg, field_name, []))
        names = list(getattr(msg, "name", []))
        by_name = {str(n): float(vals[i]) for i, n in enumerate(names) if i < len(vals)}
        return np.array([by_name.get(jn, np.nan) for jn in joint_names], dtype=float)

    def _on_msg(msg: JointState) -> None:
        q = _extract(msg, "position")
        qd = _extract(msg, "velocity")
        tau = _extract(msg, "effort")
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qd)) and np.all(np.isfinite(tau))):
            return
        t_rel = time.monotonic() - t0
        out = comparator.step(t_sec=t_rel, q=q, qd_raw=qd, tau_real=tau)
        latest_out["out"] = out
        latest_out["t_rel"] = t_rel
        n = len(comparator.times)
        if print_every > 0 and n % print_every == 0:
            stats = comparator.rolling_summary(window=print_every)
            print(_format_status_line(f"Live t={t_rel:.2f}s n={n}", stats, out["ext_force"]))

    node.create_subscription(JointState, "/feedback/joint_states", _on_msg, 50)
    try:
        while rclpy.ok() and not stop_flag["stop"]:
            if duration_s > 0.0 and (time.monotonic() - t0) >= duration_s:
                break
            rclpy.spin_once(node, timeout_sec=0.01)
            if latest_out["out"] is not None:
                stats = comparator.rolling_summary(window=max(1, print_every or 50))
                if not _sync_viewer(
                    comparator=comparator,
                    passive_viewer=passive_viewer,
                    step_out=latest_out["out"],
                    stats=stats,
                ):
                    break
            elif passive_viewer is not None:
                if not passive_viewer.is_running():
                    break
                passive_viewer.sync()
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        if passive_viewer is not None:
            passive_viewer.close()
        node.destroy_node()
        rclpy.shutdown()
    return comparator.rolling_summary(window=max(1, len(comparator.times)))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params-json", type=Path, required=True)
    parser.add_argument("--source", choices=["ros2", "replay", "demo-force"], default="ros2")
    parser.add_argument("--npz", type=Path, default=None, help="Collection NPZ for --source replay.")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_NERO_URDF)
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_NERO_MESH_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/nero_sim2real_realtime"))
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier (0 = max speed).")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--duration-s", type=float, default=0.0, help="Optional live duration cap (0 = until Ctrl+C).")
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--threshold-scale", type=float, default=1.0, help="Scale factor on external torque detection deadbands.")
    parser.add_argument("--tare-samples", type=int, default=0, help="Initial static samples used to zero steady residual bias.")
    parser.add_argument("--viewer", action="store_true", default=False)
    parser.add_argument("--save-preview", type=Path, default=None, help="Optional offscreen PNG path for --source demo-force.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    comparator = RealtimeSim2RealComparator.from_params_json(
        args.params_json,
        urdf_path=args.urdf,
        mesh_dir=args.mesh_dir,
        include_workcell=True,
        threshold_scale=args.threshold_scale,
        tare_samples=args.tare_samples,
    )
    if args.source == "replay":
        if args.npz is None:
            raise ValueError("--npz is required when --source replay is selected")
        run_replay_mode(
            comparator,
            npz_path=args.npz,
            speed=args.speed,
            max_samples=args.max_samples,
            viewer=args.viewer,
            print_every=args.print_every,
        )
    elif args.source == "demo-force":
        preview_out = args.save_preview or (args.output_dir / "demo_force_overlay_preview.png")
        run_demo_force_mode(
            comparator,
            speed=args.speed,
            viewer=args.viewer,
            print_every=args.print_every,
            preview_path=preview_out,
        )
    else:
        run_ros2_live_mode(
            comparator,
            viewer=args.viewer,
            duration_s=args.duration_s,
            print_every=args.print_every,
        )
    summary = comparator.save_session(args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
