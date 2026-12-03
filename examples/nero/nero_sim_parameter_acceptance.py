"""MuJoCo simulation parameter-recovery acceptance suite for AgileX Nero.

Proves via three controlled simulation benchmarks that our identification
pipeline recovers known ground-truth parameters — not merely torque fit:

1. Case 1 (Oracle Noise-Free Recovery): Zero-noise exact ``mj_inverse`` data on the
   collision-free excitation trajectory. Verifies OLS machine-precision recovery
   and Physical SDP recovery across all 43 base inertial + 21 friction params.
2. Case 2 (Realistic 200 Hz Noisy Closed-Loop Recovery): Realistic closed-loop
   implicit-PD MuJoCo rollouts with sensor noise and the exact real-robot
   preprocessing pipeline (zero-phase Butterworth + central diff + WLS + CAD
   prior + CoM-box LMI SDP). Evaluates parameter error vs ground truth by
   identifiability tier (strong / moderate / weak) and friction components.
3. Case 3 (Target End-Effector Payload Mass/CoM/Inertia Recovery): Attaches a
   known 0.500 kg payload block onto ``link7`` in MuJoCo, runs noisy closed-loop
   rollout + preprocessing + Physical SDP (links 1..6 fixed, link7 free), and
   verifies recovered payload mass (within 15 g), composite CoM (within 3 mm),
   and friction accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from functools import partial
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import cvxpy as cp
import numpy as np
from numpy.typing import NDArray
import pinocchio as pin

from examples.nero.nero_dynamics_identification import (
    compute_fit_metrics,
    preprocess_nero_collection,
)
from examples.nero.nero_mujoco import (
    build_nero_mujoco_model,
    link_com_boxes_from_stl,
    load_reduced_nero_dynamics,
)
from examples.nero.nero_sim2real_validation import (
    mujoco_closed_loop_pd_rollout,
    mujoco_inverse_dynamics_replay,
)
from examples.nero.workcell_config import (
    DEFAULT_NERO_MESH_DIR,
    DEFAULT_NERO_URDF,
    DEFAULT_SAFE_Q0,
    NERO_ARM_JOINT_NAMES,
)
from robot_calibration.data import CalibrationDataset
from robot_calibration.dynamics import (
    TorqueDrivenBaseDynamicsIdentifier,
    audit_physical_consistency,
    classify_identifiability_rsd,
    friction_nonnegative_indices,
    smooth_friction_regressor,
)


DEFAULT_TRAIN_TRAJ = Path("outputs/nero_excitation/nero_excitation.npz")
DEFAULT_VAL_TRAJ = Path("outputs/nero_excitation/nero_validation.npz")

_TRUE_FRICTION_CFG: dict[str, Any] = {
    "tanh_scale": 0.05,
    "asymmetric_coulomb": False,
    "include_offset": True,
}
_TRUE_FRICTION = np.array(
    [
        0.35, 0.45, 0.04,
        0.40, 0.55, -0.05,
        0.28, 0.35, 0.03,
        0.22, 0.28, -0.02,
        0.12, 0.18, 0.02,
        0.10, 0.15, -0.01,
        0.08, 0.12, 0.01,
    ],
    dtype=float,
)


def _solve_sdp_with_fallback(
    identifier: TorqueDrivenBaseDynamicsIdentifier,
    dataset: CalibrationDataset,
    *,
    solvers: tuple[str, ...] = ("CLARABEL", "SCS"),
    **kwargs: Any,
):
    errors: list[str] = []
    for solver in solvers:
        try:
            cand = identifier.identify(dataset, method="sdp", solver=solver, **kwargs)
            if cand.success:
                return cand, solver
            errors.append(f"{solver}: status={cand.status}")
        except (cp.SolverError, RuntimeError) as exc:
            errors.append(f"{solver}: {exc}")
    raise RuntimeError("all CVXPY solvers failed: " + "; ".join(errors))


def _perturbed_full_arm_params(
    nominal_full: NDArray[np.float64],
    *,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Perturb nominal Pinocchio full inertias safely via CoM-frame Pinocchio Inertia."""

    rng = np.random.default_rng(seed)
    true_full = nominal_full.copy()
    for link_idx in range(7):
        s = link_idx * 10
        nom_inertia = pin.Inertia.FromDynamicParameters(nominal_full[s : s + 10])
        m_scale = 1.15 if link_idx == 6 else (1.0 + float(rng.uniform(-0.14, 0.18)))
        d_com = rng.uniform(-0.005, 0.005, size=3)
        perturbed = pin.Inertia(
            float(nom_inertia.mass) * m_scale,
            np.asarray(nom_inertia.lever, dtype=float) + d_com,
            np.asarray(nom_inertia.inertia, dtype=float) * m_scale,
        )
        true_full[s : s + 10] = perturbed.toDynamicParameters()
    return true_full


def _relative_l2(est: NDArray[np.float64], true: NDArray[np.float64]) -> float:
    denom = float(np.linalg.norm(true))
    if denom <= 1e-12:
        return 0.0
    return float(np.linalg.norm(est - true) / denom)


def _friction_metrics(
    est_fric: NDArray[np.float64],
    true_fric: NDArray[np.float64],
) -> dict[str, Any]:
    fc_est, fc_true = est_fric[0::3], true_fric[0::3]
    fv_est, fv_true = est_fric[1::3], true_fric[1::3]
    b0_est, b0_true = est_fric[2::3], true_fric[2::3]
    return {
        "overall_rel_l2": _relative_l2(est_fric, true_fric),
        "overall_max_abs_nm": float(np.max(np.abs(est_fric - true_fric))),
        "fc_rel_l2": _relative_l2(fc_est, fc_true),
        "fc_max_abs_nm": float(np.max(np.abs(fc_est - fc_true))),
        "fv_rel_l2": _relative_l2(fv_est, fv_true),
        "fv_max_abs_nms_rad": float(np.max(np.abs(fv_est - fv_true))),
        "b0_max_abs_nm": float(np.max(np.abs(b0_est - b0_true))),
        "fc_true": fc_true.tolist(),
        "fc_est": fc_est.tolist(),
        "fv_true": fv_true.tolist(),
        "fv_est": fv_est.tolist(),
        "b0_true": b0_true.tolist(),
        "b0_est": b0_est.tolist(),
    }


def _load_traj_samples(
    traj_npz: Path,
    *,
    max_samples: int = 400,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    raw = np.load(traj_npz, allow_pickle=True)
    t = np.asarray(raw["time"], dtype=float)
    q = np.asarray(raw["q"], dtype=float).T
    qd = np.asarray(raw["qd"], dtype=float).T
    qdd = np.asarray(raw["qdd"], dtype=float).T
    if max_samples > 0 and t.size > max_samples:
        idx = np.linspace(0, t.size - 1, num=max_samples, dtype=int)
        t, q, qd, qdd = t[idx], q[idx], qd[idx], qdd[idx]
    return t, q, qd, qdd


def _simulate_noisy_collection(
    *,
    traj_npz: Path,
    model_roll: Any,
    data_roll: Any,
    model_inv: Any,
    data_inv: Any,
    kp: NDArray[np.float64],
    kd: NDArray[np.float64],
    friction_params: NDArray[np.float64],
    friction_cfg: dict[str, Any],
    seed: int,
    out_npz: Path,
) -> Path:
    rng = np.random.default_rng(seed)
    raw = np.load(traj_npz, allow_pickle=True)
    t = np.asarray(raw["time"], dtype=float)
    q_ref = np.asarray(raw["q"], dtype=float).T
    qd_ref = np.asarray(raw["qd"], dtype=float).T
    roll = mujoco_closed_loop_pd_rollout(
        model=model_roll,
        data=data_roll,
        time_s=t,
        q_ref=q_ref,
        qd_ref=qd_ref,
        kp=kp,
        kd=kd,
        friction_params=friction_params,
        friction_cfg=friction_cfg,
    )
    qdd_est = np.gradient(roll["qd"], t, axis=0, edge_order=2)
    tau_true, _ = mujoco_inverse_dynamics_replay(
        model=model_inv,
        data=data_inv,
        q=roll["q"],
        qd=roll["qd"],
        qdd=qdd_est,
        friction_params=friction_params,
        friction_cfg=friction_cfg,
    )
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        joint_names=np.asarray(NERO_ARM_JOINT_NAMES),
        q0=DEFAULT_SAFE_Q0,
        command_time=t,
        command_phase=np.ones(t.size, dtype=np.int64),
        command_position=q_ref,
        feedback_time=t,
        feedback_ros_time=t,
        feedback_position=roll["q"] + rng.normal(0.0, 2e-4, size=roll["q"].shape),
        feedback_velocity=roll["qd"] + rng.normal(0.0, 4e-3, size=roll["qd"].shape),
        feedback_effort=tau_true + rng.normal(0.0, 0.04, size=tau_true.shape),
    )
    return out_npz


def run_case1_oracle_exact_recovery(
    *,
    train_traj_npz: Path = DEFAULT_TRAIN_TRAJ,
    val_traj_npz: Path = DEFAULT_VAL_TRAJ,
    urdf_path: Path = DEFAULT_NERO_URDF,
    mesh_dir: Path = DEFAULT_NERO_MESH_DIR,
    max_samples: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Case 1: Noise-free oracle MuJoCo recovery of all 43 base + 21 friction params."""

    dynamics = load_reduced_nero_dynamics(urdf_path, include_motor_dynamics=False)
    base = dynamics.extract_base_parameters(800, rng=np.random.default_rng(0))
    nominal_full = dynamics.dynamic_parameter_vector()
    true_full = _perturbed_full_arm_params(nominal_full, seed=seed)
    true_fric = _TRUE_FRICTION.copy()

    model_true, data_true = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=true_full,
    )

    t_tr, q_tr, qd_tr, qdd_tr = _load_traj_samples(train_traj_npz, max_samples=max_samples)
    tau_tr, _ = mujoco_inverse_dynamics_replay(
        model=model_true,
        data=data_true,
        q=q_tr,
        qd=qd_tr,
        qdd=qdd_tr,
        friction_params=true_fric,
        friction_cfg=_TRUE_FRICTION_CFG,
    )
    t_val, q_val, qd_val, qdd_val = _load_traj_samples(val_traj_npz, max_samples=max_samples)
    tau_val, _ = mujoco_inverse_dynamics_replay(
        model=model_true,
        data=data_true,
        q=q_val,
        qd=qd_val,
        qdd=qdd_val,
        friction_params=true_fric,
        friction_cfg=_TRUE_FRICTION_CFG,
    )

    train_ds = CalibrationDataset(
        t_tr, q_tr, velocities=qd_tr, accelerations=qdd_tr, torques=tau_tr
    )
    identifier = TorqueDrivenBaseDynamicsIdentifier(dynamics, base)
    friction_fn = partial(smooth_friction_regressor, **_TRUE_FRICTION_CFG)
    fric_nonneg = friction_nonnegative_indices(7, asymmetric_coulomb=False, include_offset=True)
    com_boxes = link_com_boxes_from_stl(urdf_path, mesh_dir=mesh_dir, include_d405=True)

    ols_res = identifier.identify(train_ds, method="least_square", friction_regressor=friction_fn)
    sdp_res, used_solver = _solve_sdp_with_fallback(
        identifier,
        train_ds,
        mass_error_range=0.25,
        friction_regressor=friction_fn,
        friction_nonnegative_indices=fric_nonneg,
        use_wls=False,
        prior_regularization=0.0,
        com_box_bounds=com_boxes,
        pseudo_inertia_eps=0.0,
    )

    nom_base = base.mapping.base_parameter_vector(nominal_full)
    true_base = base.mapping.base_parameter_vector(true_full)
    ols_base = np.asarray(ols_res.base_parameters, dtype=float).reshape(-1)
    ols_fric = np.asarray(ols_res.friction_parameters, dtype=float).reshape(-1)
    sdp_base = np.asarray(sdp_res.base_parameters, dtype=float).reshape(-1)
    sdp_fric = np.asarray(sdp_res.friction_parameters, dtype=float).reshape(-1)
    sdp_full = np.asarray(sdp_res.full_parameters, dtype=float).reshape(-1)

    audits = audit_physical_consistency(
        sdp_full,
        n_links=7,
        include_motor_dynamics=False,
        com_box_bounds=com_boxes,
    )
    all_consistent = all(a.is_physically_consistent for a in audits)

    # Unseen validation torque replay via MuJoCo using recovered SDP model.
    model_id, data_id = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=sdp_full,
    )
    tau_val_sdp, _ = mujoco_inverse_dynamics_replay(
        model=model_id,
        data=data_id,
        q=q_val,
        qd=qd_val,
        qdd=qdd_val,
        friction_params=sdp_fric,
        friction_cfg=_TRUE_FRICTION_CFG,
    )
    val_metrics_sdp = compute_fit_metrics(tau_val, tau_val_sdp)

    nom_base_rel = _relative_l2(nom_base, true_base)
    ols_base_rel = _relative_l2(ols_base, true_base)
    ols_fric_rel = _relative_l2(ols_fric, true_fric)
    sdp_base_rel = _relative_l2(sdp_base, true_base)
    sdp_fric_stats = _friction_metrics(sdp_fric, true_fric)

    gates = {
        "ols_base_rel_err_lt_1e-4": bool(ols_base_rel < 1e-4),
        "ols_friction_rel_err_lt_1e-4": bool(ols_fric_rel < 1e-4),
        "sdp_base_rel_err_lt_0.005": bool(sdp_base_rel < 0.005),
        "sdp_friction_rel_err_lt_0.005": bool(sdp_fric_stats["overall_rel_l2"] < 0.005),
        "sdp_val_rmse_lt_0.005_nm": bool(val_metrics_sdp["overall_rmse_nm"] < 0.005),
        "physical_audit_all_consistent": bool(all_consistent),
    }
    return {
        "name": "case1_oracle_noise_free_recovery",
        "solver": used_solver,
        "base_parameter_count": int(base.num_base_params),
        "nominal_base_rel_err": nom_base_rel,
        "ols_base_rel_err": ols_base_rel,
        "ols_base_max_abs_err": float(np.max(np.abs(ols_base - true_base))),
        "ols_friction_rel_err": ols_fric_rel,
        "sdp_base_rel_err": sdp_base_rel,
        "sdp_base_max_abs_err": float(np.max(np.abs(sdp_base - true_base))),
        "sdp_friction": sdp_fric_stats,
        "sdp_val_rmse_nm": float(val_metrics_sdp["overall_rmse_nm"]),
        "physical_audit_all_consistent": bool(all_consistent),
        "true_base": true_base.tolist(),
        "nom_base": nom_base.tolist(),
        "ols_base": ols_base.tolist(),
        "sdp_base": sdp_base.tolist(),
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def run_case2_noisy_full_arm_recovery(
    *,
    train_traj_npz: Path = DEFAULT_TRAIN_TRAJ,
    val_traj_npz: Path = DEFAULT_VAL_TRAJ,
    work_dir: Path,
    urdf_path: Path = DEFAULT_NERO_URDF,
    mesh_dir: Path = DEFAULT_NERO_MESH_DIR,
    max_samples: int = 400,
    prior_reg: float = 1e-2,
    seed: int = 42,
) -> dict[str, Any]:
    """Case 2: Realistic 200 Hz noisy PD rollout + filter/diff + WLS Physical SDP."""

    dynamics = load_reduced_nero_dynamics(urdf_path, include_motor_dynamics=False)
    base = dynamics.extract_base_parameters(800, rng=np.random.default_rng(0))
    nominal_full = dynamics.dynamic_parameter_vector()
    true_full = _perturbed_full_arm_params(nominal_full, seed=seed)
    true_fric = _TRUE_FRICTION.copy()

    kp = np.array([120.0, 120.0, 90.0, 90.0, 45.0, 35.0, 25.0], dtype=float)
    kd = np.array([6.0, 6.0, 4.5, 4.5, 2.2, 1.8, 1.2], dtype=float)
    model_inv, data_inv = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=true_full,
    )
    model_roll, data_roll = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=true_full,
        actuator_kp=kp,
        actuator_kd=kd,
    )

    tr_npz = _simulate_noisy_collection(
        traj_npz=train_traj_npz,
        model_roll=model_roll,
        data_roll=data_roll,
        model_inv=model_inv,
        data_inv=data_inv,
        kp=kp,
        kd=kd,
        friction_params=true_fric,
        friction_cfg=_TRUE_FRICTION_CFG,
        seed=seed,
        out_npz=work_dir / "case2_noisy_train.npz",
    )
    val_npz = _simulate_noisy_collection(
        traj_npz=val_traj_npz,
        model_roll=model_roll,
        data_roll=data_roll,
        model_inv=model_inv,
        data_inv=data_inv,
        kp=kp,
        kd=kd,
        friction_params=true_fric,
        friction_cfg=_TRUE_FRICTION_CFG,
        seed=seed + 1,
        out_npz=work_dir / "case2_noisy_val.npz",
    )

    train_data = preprocess_nero_collection(
        tr_npz, cutoff_hz=8.0, edge_trim_sec=0.25, max_samples=max_samples
    )
    val_data = preprocess_nero_collection(
        val_npz, cutoff_hz=8.0, edge_trim_sec=0.25, max_samples=max_samples
    )
    train_ds = CalibrationDataset(
        train_data["time"],
        train_data["q"],
        velocities=train_data["qd"],
        accelerations=train_data["qdd"],
        torques=train_data["tau"],
    )

    identifier = TorqueDrivenBaseDynamicsIdentifier(dynamics, base)
    friction_fn = partial(smooth_friction_regressor, **_TRUE_FRICTION_CFG)
    fric_nonneg = friction_nonnegative_indices(7, asymmetric_coulomb=False, include_offset=True)
    com_boxes = link_com_boxes_from_stl(urdf_path, mesh_dir=mesh_dir, include_d405=True)

    full_obs = np.vstack(
        [
            dynamics.regressor(q_i, qd_i, qdd_i)
            for q_i, qd_i, qdd_i in zip(train_ds.positions, train_ds.velocities, train_ds.accelerations)
        ]
    )
    ident_report = dynamics.analyze_identifiability(base, observation_matrix=full_obs)

    ols_res = identifier.identify(train_ds, method="least_square", friction_regressor=friction_fn)
    sdp_res, used_solver = _solve_sdp_with_fallback(
        identifier,
        train_ds,
        mass_error_range=0.25,
        friction_regressor=friction_fn,
        friction_nonnegative_indices=fric_nonneg,
        use_wls=True,
        prior_regularization=float(prior_reg),
        com_box_bounds=com_boxes,
        pseudo_inertia_eps=1e-7,
    )

    nom_base = base.mapping.base_parameter_vector(nominal_full)
    true_base = base.mapping.base_parameter_vector(true_full)
    ols_base = np.asarray(ols_res.base_parameters, dtype=float).reshape(-1)
    sdp_base = np.asarray(sdp_res.base_parameters, dtype=float).reshape(-1)
    sdp_fric = np.asarray(sdp_res.friction_parameters, dtype=float).reshape(-1)
    sdp_full = np.asarray(sdp_res.full_parameters, dtype=float).reshape(-1)

    audits = audit_physical_consistency(
        sdp_full,
        n_links=7,
        include_motor_dynamics=False,
        com_box_bounds=com_boxes,
    )
    all_consistent = all(a.is_physically_consistent for a in audits)

    # RSD tier classification on actual regressor.
    base_rsd_tiers = classify_identifiability_rsd(
        sdp_res.estimated_relative_standard_deviation[: base.num_base_params]
    )
    strong_indices = [
        i
        for i, tier in enumerate(base_rsd_tiers)
        if tier == "strong" and abs(true_base[i]) >= 1e-3
    ]
    dominant_indices = [i for i in range(base.num_base_params) if abs(true_base[i]) >= 0.02]
    strong_mean_rel_err = (
        float(np.mean([abs(sdp_base[i] - true_base[i]) / abs(true_base[i]) for i in strong_indices]))
        if strong_indices
        else 0.0
    )
    dominant_mean_rel_err = (
        float(np.mean([abs(sdp_base[i] - true_base[i]) / abs(true_base[i]) for i in dominant_indices]))
        if dominant_indices
        else 0.0
    )

    # Validation torque RMSE in MuJoCo.
    model_nom, data_nom = build_nero_mujoco_model(
        urdf_path=urdf_path, mesh_dir=mesh_dir, include_workcell=False, include_d405=True
    )
    model_id, data_id = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=sdp_full,
    )
    tau_val_nom, _ = mujoco_inverse_dynamics_replay(
        model=model_nom, data=data_nom, q=val_data["q"], qd=val_data["qd"], qdd=val_data["qdd"]
    )
    tau_val_id, _ = mujoco_inverse_dynamics_replay(
        model=model_id,
        data=data_id,
        q=val_data["q"],
        qd=val_data["qd"],
        qdd=val_data["qdd"],
        friction_params=sdp_fric,
        friction_cfg=_TRUE_FRICTION_CFG,
    )
    val_nom_metrics = compute_fit_metrics(val_data["tau"], tau_val_nom)
    val_id_metrics = compute_fit_metrics(val_data["tau"], tau_val_id)

    nom_base_rel = _relative_l2(nom_base, true_base)
    ols_base_rel = _relative_l2(ols_base, true_base)
    sdp_base_rel = _relative_l2(sdp_base, true_base)
    fric_stats = _friction_metrics(sdp_fric, true_fric)

    gates = {
        "sdp_base_rel_err_lt_0.02": bool(sdp_base_rel < 0.02),
        "sdp_beats_nominal_by_4x": bool(sdp_base_rel <= 0.25 * nom_base_rel),
        "dominant_base_mean_rel_err_lt_0.02": bool(dominant_mean_rel_err < 0.02),
        "strong_tier_base_mean_rel_err_lt_0.05": bool(strong_mean_rel_err < 0.05),
        "friction_overall_rel_err_lt_0.08": bool(fric_stats["overall_rel_l2"] < 0.08),
        "friction_fc_rel_err_lt_0.08": bool(fric_stats["fc_rel_l2"] < 0.08),
        "friction_fv_rel_err_lt_0.08": bool(fric_stats["fv_rel_l2"] < 0.08),
        "val_torque_rmse_lt_0.03_nm": bool(val_id_metrics["overall_rmse_nm"] < 0.03),
        "physical_audit_all_consistent": bool(all_consistent),
    }
    return {
        "name": "case2_noisy_full_arm_recovery",
        "solver": used_solver,
        "prior_regularization": float(prior_reg),
        "base_parameter_count": int(base.num_base_params),
        "nominal_base_rel_err": nom_base_rel,
        "ols_base_rel_err": ols_base_rel,
        "sdp_base_rel_err": sdp_base_rel,
        "sdp_base_max_abs_err": float(np.max(np.abs(sdp_base - true_base))),
        "strong_tier_count": len(strong_indices),
        "strong_tier_mean_rel_err": strong_mean_rel_err,
        "dominant_base_count": len(dominant_indices),
        "dominant_base_mean_rel_err": dominant_mean_rel_err,
        "sdp_friction": fric_stats,
        "val_nominal_rmse_nm": float(val_nom_metrics["overall_rmse_nm"]),
        "val_identified_rmse_nm": float(val_id_metrics["overall_rmse_nm"]),
        "physical_audit_all_consistent": bool(all_consistent),
        "base_expressions": [expr.expression for expr in ident_report.base_expressions],
        "base_rsd_tiers": base_rsd_tiers,
        "true_base": true_base.tolist(),
        "nom_base": nom_base.tolist(),
        "ols_base": ols_base.tolist(),
        "sdp_base": sdp_base.tolist(),
        "true_fric": true_fric.tolist(),
        "sdp_fric": sdp_fric.tolist(),
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def run_case3_payload_mass_com_recovery(
    *,
    train_traj_npz: Path = DEFAULT_TRAIN_TRAJ,
    work_dir: Path,
    urdf_path: Path = DEFAULT_NERO_URDF,
    mesh_dir: Path = DEFAULT_NERO_MESH_DIR,
    payload_mass_kg: float = 0.500,
    payload_com_in_link7: tuple[float, float, float] = (0.025, -0.015, 0.055),
    max_samples: int = 400,
    seed: int = 77,
) -> dict[str, Any]:
    """Case 3: Recover exact 0.500 kg payload mass, CoM, and inertia on link7."""

    dynamics = load_reduced_nero_dynamics(urdf_path, include_motor_dynamics=False)
    base = dynamics.extract_base_parameters(800, rng=np.random.default_rng(0))
    nominal_full = dynamics.dynamic_parameter_vector()

    # Exact rigid-body addition of a 0.500 kg block payload onto nominal link7.
    nom_link7 = pin.Inertia.FromDynamicParameters(nominal_full[60:70])
    box_dims = (0.08, 0.06, 0.05)
    I_payload_com = np.diag(
        [
            payload_mass_kg * (box_dims[1] ** 2 + box_dims[2] ** 2) / 12.0,
            payload_mass_kg * (box_dims[0] ** 2 + box_dims[2] ** 2) / 12.0,
            payload_mass_kg * (box_dims[0] ** 2 + box_dims[1] ** 2) / 12.0,
        ]
    )
    payload_inertia = pin.Inertia(
        float(payload_mass_kg),
        np.asarray(payload_com_in_link7, dtype=float),
        I_payload_com,
    )
    true_link7 = nom_link7 + payload_inertia
    true_full = nominal_full.copy()
    true_full[60:70] = true_link7.toDynamicParameters()
    true_fric = _TRUE_FRICTION.copy()

    kp = np.array([120.0, 120.0, 90.0, 90.0, 45.0, 35.0, 25.0], dtype=float)
    kd = np.array([6.0, 6.0, 4.5, 4.5, 2.2, 1.8, 1.2], dtype=float)
    model_inv, data_inv = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=true_full,
    )
    model_roll, data_roll = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=true_full,
        actuator_kp=kp,
        actuator_kd=kd,
    )

    tr_npz = _simulate_noisy_collection(
        traj_npz=train_traj_npz,
        model_roll=model_roll,
        data_roll=data_roll,
        model_inv=model_inv,
        data_inv=data_inv,
        kp=kp,
        kd=kd,
        friction_params=true_fric,
        friction_cfg=_TRUE_FRICTION_CFG,
        seed=seed,
        out_npz=work_dir / "case3_payload_train.npz",
    )
    train_data = preprocess_nero_collection(
        tr_npz, cutoff_hz=8.0, edge_trim_sec=0.25, max_samples=max_samples
    )
    train_ds = CalibrationDataset(
        train_data["time"],
        train_data["q"],
        velocities=train_data["qd"],
        accelerations=train_data["qdd"],
        torques=train_data["tau"],
    )

    identifier = TorqueDrivenBaseDynamicsIdentifier(dynamics, base)
    friction_fn = partial(smooth_friction_regressor, **_TRUE_FRICTION_CFG)
    fric_nonneg = friction_nonnegative_indices(7, asymmetric_coulomb=False, include_offset=True)

    com_boxes = link_com_boxes_from_stl(urdf_path, mesh_dir=mesh_dir, include_d405=True)
    # Expand link7 CoM box conservatively to accommodate added tool/payload volume.
    pmin7 = np.minimum(com_boxes[6][0] - 0.045, np.asarray(true_link7.lever) - 0.03)
    pmax7 = np.maximum(com_boxes[6][1] + 0.045, np.asarray(true_link7.lever) + 0.03)
    com_boxes_payload = [*com_boxes[:6], (pmin7, pmax7)]

    # Freeze upstream links 1..6 to nominal; keep link7 (10 params) + friction (21 params) free.
    sdp_res, used_solver = _solve_sdp_with_fallback(
        identifier,
        train_ds,
        mass_error_range=1.0,
        freeze_full_parameter_indices=list(range(60)),
        friction_regressor=friction_fn,
        friction_nonnegative_indices=fric_nonneg,
        use_wls=True,
        prior_regularization=1e-4,
        com_box_bounds=com_boxes_payload,
        pseudo_inertia_eps=1e-7,
    )

    est_full = np.asarray(sdp_res.full_parameters, dtype=float).reshape(-1)
    est_fric = np.asarray(sdp_res.friction_parameters, dtype=float).reshape(-1)
    est_link7 = pin.Inertia.FromDynamicParameters(est_full[60:70])

    audits = audit_physical_consistency(
        est_full,
        n_links=7,
        include_motor_dynamics=False,
        com_box_bounds=com_boxes_payload,
    )
    all_consistent = all(a.is_physically_consistent for a in audits)

    m_nom = float(nom_link7.mass)
    m_true = float(true_link7.mass)
    m_est = float(est_link7.mass)
    added_mass_est = m_est - m_nom
    mass_err_kg = abs(m_est - m_true)

    com_true = np.asarray(true_link7.lever, dtype=float)
    com_est = np.asarray(est_link7.lever, dtype=float)
    com_err_mm = float(np.linalg.norm(com_est - com_true) * 1000.0)

    I_nom = np.sort(np.linalg.eigvalsh(np.asarray(nom_link7.inertia, dtype=float)))
    I_true = np.sort(np.linalg.eigvalsh(np.asarray(true_link7.inertia, dtype=float)))
    I_est = np.sort(np.linalg.eigvalsh(np.asarray(est_link7.inertia, dtype=float)))
    fric_stats = _friction_metrics(est_fric, true_fric)

    gates = {
        "link7_mass_error_lt_15g": bool(mass_err_kg < 0.015),
        "link7_com_error_lt_3mm": bool(com_err_mm < 3.0),
        "friction_overall_rel_err_lt_0.08": bool(fric_stats["overall_rel_l2"] < 0.08),
        "physical_audit_all_consistent": bool(all_consistent),
    }
    return {
        "name": "case3_payload_mass_com_recovery",
        "solver": used_solver,
        "target_payload_mass_kg": float(payload_mass_kg),
        "recovered_added_payload_mass_kg": added_mass_est,
        "payload_mass_recovery_rel_err": float(abs(added_mass_est - payload_mass_kg) / payload_mass_kg),
        "link7_nominal_mass_kg": m_nom,
        "link7_true_mass_kg": m_true,
        "link7_estimated_mass_kg": m_est,
        "link7_mass_abs_error_g": float(mass_err_kg * 1000.0),
        "link7_nominal_com_m": np.asarray(nom_link7.lever, dtype=float).tolist(),
        "link7_true_com_m": com_true.tolist(),
        "link7_estimated_com_m": com_est.tolist(),
        "link7_com_error_mm": com_err_mm,
        "link7_nominal_principal_inertias": I_nom.tolist(),
        "link7_true_principal_inertias": I_true.tolist(),
        "link7_estimated_principal_inertias": I_est.tolist(),
        "sdp_friction": fric_stats,
        "physical_audit_all_consistent": bool(all_consistent),
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def _save_acceptance_artifacts(
    report: dict[str, Any],
    *,
    output_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    c1 = report["case1_oracle"]
    c2 = report["case2_noisy"]
    c3 = report["case3_payload"]

    # CSV exports
    with (output_dir / "case1_oracle_base_params.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "true", "nominal", "ols", "physical_sdp", "ols_abs_err", "sdp_abs_err"])
        for i, (t_v, n_v, o_v, s_v) in enumerate(
            zip(c1["true_base"], c1["nom_base"], c1["ols_base"], c1["sdp_base"])
        ):
            w.writerow([i, t_v, n_v, o_v, s_v, abs(o_v - t_v), abs(s_v - t_v)])

    with (output_dir / "case2_noisy_base_params.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "tier", "expression", "true", "nominal", "ols", "wls_physical_sdp", "sdp_abs_err"])
        for i, (tier, expr, t_v, n_v, o_v, s_v) in enumerate(
            zip(
                c2["base_rsd_tiers"],
                c2["base_expressions"],
                c2["true_base"],
                c2["nom_base"],
                c2["ols_base"],
                c2["sdp_base"],
            )
        ):
            w.writerow([i, tier, expr, t_v, n_v, o_v, s_v, abs(s_v - t_v)])

    with (output_dir / "case2_noisy_friction_params.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["joint", "Fc_true", "Fc_est", "Fv_true", "Fv_est", "b0_true", "b0_est"])
        sf = c2["sdp_friction"]
        for j in range(7):
            w.writerow(
                [
                    NERO_ARM_JOINT_NAMES[j],
                    sf["fc_true"][j],
                    sf["fc_est"][j],
                    sf["fv_true"][j],
                    sf["fv_est"][j],
                    sf["b0_true"][j],
                    sf["b0_est"][j],
                ]
            )

    with (output_dir / "case3_payload_recovery.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "nominal", "true_target", "identified", "abs_error"])
        w.writerow(
            [
                "link7_total_mass_kg",
                c3["link7_nominal_mass_kg"],
                c3["link7_true_mass_kg"],
                c3["link7_estimated_mass_kg"],
                abs(c3["link7_estimated_mass_kg"] - c3["link7_true_mass_kg"]),
            ]
        )
        w.writerow(
            [
                "added_payload_mass_kg",
                0.0,
                c3["target_payload_mass_kg"],
                c3["recovered_added_payload_mass_kg"],
                abs(c3["recovered_added_payload_mass_kg"] - c3["target_payload_mass_kg"]),
            ]
        )
        for axis_idx, axis_name in enumerate(("com_x_m", "com_y_m", "com_z_m")):
            w.writerow(
                [
                    axis_name,
                    c3["link7_nominal_com_m"][axis_idx],
                    c3["link7_true_com_m"][axis_idx],
                    c3["link7_estimated_com_m"][axis_idx],
                    abs(c3["link7_estimated_com_m"][axis_idx] - c3["link7_true_com_m"][axis_idx]),
                ]
            )

    # Plot 1: Case 2 Base Parameters Parity & Top-10 Bar Comparison
    tb = np.asarray(c2["true_base"], dtype=float)
    nb = np.asarray(c2["nom_base"], dtype=float)
    sb = np.asarray(c2["sdp_base"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    lim = float(max(np.max(np.abs(tb)), np.max(np.abs(sb)), np.max(np.abs(nb))) * 1.08)
    axes[0].plot([-lim, lim], [-lim, lim], "--", color="0.4", lw=1.2, label="Ideal (y = x)")
    axes[0].scatter(tb, nb, color="#d55e00", alpha=0.8, s=36, label=f"Nominal URDF (rel={c2['nominal_base_rel_err']*100:.2f}%)")
    axes[0].scatter(tb, sb, color="#0072b2", alpha=0.9, s=42, marker="x", label=f"Identified WLS+SDP (rel={c2['sdp_base_rel_err']*100:.2f}%)")
    axes[0].set_xlabel("True Base Parameter Value")
    axes[0].set_ylabel("Model Base Parameter Value")
    axes[0].set_title("43 Base Inertial Parameters: True vs Nominal & Identified")
    axes[0].legend(frameon=True, fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    top_idx = np.argsort(-np.abs(tb))[:10]
    x = np.arange(top_idx.size)
    w_bar = 0.27
    axes[1].bar(x - w_bar, tb[top_idx], w_bar, color="0.25", label="True Target")
    axes[1].bar(x, nb[top_idx], w_bar, color="#d55e00", label="Nominal URDF")
    axes[1].bar(x + w_bar, sb[top_idx], w_bar, color="#0072b2", label="Identified WLS+SDP")
    axes[1].set_xticks(x, [f"b[{k}]" for k in top_idx], rotation=35, ha="right")
    axes[1].set_ylabel("Value")
    axes[1].set_title("Top-10 Dominant Base Parameters (Noisy 200 Hz Sim)")
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    fig.savefig(output_dir / "nero_sim_acceptance_base_params.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Case 2 Friction Parameter Recovery
    sf = c2["sdp_friction"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    xj = np.arange(7)
    w_f = 0.35
    for ax, (title, t_key, e_key, unit) in zip(
        axes,
        [
            ("Coulomb Friction Fc", "fc_true", "fc_est", "Nm"),
            ("Viscous Friction Fv", "fv_true", "fv_est", "Nms/rad"),
            ("Torque Offset b0", "b0_true", "b0_est", "Nm"),
        ],
    ):
        ax.bar(xj - w_f / 2, sf[t_key], w_f, color="0.25", label="True Target")
        ax.bar(xj + w_f / 2, sf[e_key], w_f, color="#009e73", label="Identified")
        ax.set_xticks(xj, [f"J{k}" for k in range(1, 8)])
        ax.set_ylabel(unit)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=True, fontsize=8.5)
    fig.suptitle(
        f"Case 2 Noisy Simulation: Friction Recovery (overall rel err = {sf['overall_rel_l2']*100:.2f}%)",
        fontsize=12,
    )
    fig.savefig(output_dir / "nero_sim_acceptance_friction.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Case 3 End-Effector Payload Mass / CoM / Principal Inertia Recovery
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), layout="constrained")
    axes[0].bar(
        [0, 1, 2],
        [c3["link7_nominal_mass_kg"], c3["link7_true_mass_kg"], c3["link7_estimated_mass_kg"]],
        color=["#d55e00", "0.25", "#0072b2"],
        width=0.55,
    )
    axes[0].set_xticks([0, 1, 2], ["Nominal\n(No Payload)", "True Target\n(+0.500 kg)", "Identified\n(WLS+SDP)"])
    axes[0].set_ylabel("Mass [kg]")
    axes[0].set_title(f"Link7 Mass (err = {c3['link7_mass_abs_error_g']:.2f} g)")
    axes[0].grid(axis="y", alpha=0.3)

    xc = np.arange(3)
    wc = 0.27
    axes[1].bar(xc - wc, np.asarray(c3["link7_nominal_com_m"]) * 1000.0, wc, color="#d55e00", label="Nominal")
    axes[1].bar(xc, np.asarray(c3["link7_true_com_m"]) * 1000.0, wc, color="0.25", label="True Target")
    axes[1].bar(xc + wc, np.asarray(c3["link7_estimated_com_m"]) * 1000.0, wc, color="#0072b2", label="Identified")
    axes[1].set_xticks(xc, ["CoM X", "CoM Y", "CoM Z"])
    axes[1].set_ylabel("Position in link7 [mm]")
    axes[1].set_title(f"Link7 CoM (||err|| = {c3['link7_com_error_mm']:.2f} mm)")
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(xc - wc, np.asarray(c3["link7_nominal_principal_inertias"]) * 1000.0, wc, color="#d55e00", label="Nominal")
    axes[2].bar(xc, np.asarray(c3["link7_true_principal_inertias"]) * 1000.0, wc, color="0.25", label="True Target")
    axes[2].bar(xc + wc, np.asarray(c3["link7_estimated_principal_inertias"]) * 1000.0, wc, color="#0072b2", label="Identified")
    axes[2].set_xticks(xc, ["I1", "I2", "I3"])
    axes[2].set_ylabel("Principal Inertia [g*m^2]")
    axes[2].set_title("Link7 Principal Inertias")
    axes[2].legend(frameon=True, fontsize=8.5)
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Case 3: Known 0.500 kg End-Effector Payload Recovery in MuJoCo", fontsize=12)
    fig.savefig(output_dir / "nero_sim_acceptance_payload.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    (output_dir / "acceptance_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )


def run_acceptance_suite(
    *,
    train_traj_npz: Path = DEFAULT_TRAIN_TRAJ,
    val_traj_npz: Path = DEFAULT_VAL_TRAJ,
    output_dir: Path = Path("outputs/nero_sim_acceptance"),
    urdf_path: Path = DEFAULT_NERO_URDF,
    mesh_dir: Path = DEFAULT_NERO_MESH_DIR,
    max_samples: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute all 3 simulation parameter-recovery acceptance benchmarks."""

    work_dir = output_dir / "sim_collections"
    work_dir.mkdir(parents=True, exist_ok=True)
    case1 = run_case1_oracle_exact_recovery(
        train_traj_npz=train_traj_npz,
        val_traj_npz=val_traj_npz,
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        max_samples=max_samples,
        seed=seed,
    )
    case2 = run_case2_noisy_full_arm_recovery(
        train_traj_npz=train_traj_npz,
        val_traj_npz=val_traj_npz,
        work_dir=work_dir,
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        max_samples=max_samples,
        seed=seed,
    )
    case3 = run_case3_payload_mass_com_recovery(
        train_traj_npz=train_traj_npz,
        work_dir=work_dir,
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        max_samples=max_samples,
        seed=seed + 35,
    )
    report = {
        "train_trajectory": str(train_traj_npz),
        "validation_trajectory": str(val_traj_npz),
        "all_passed": bool(case1["passed"] and case2["passed"] and case3["passed"]),
        "case1_oracle": case1,
        "case2_noisy": case2,
        "case3_payload": case3,
    }
    _save_acceptance_artifacts(report, output_dir=output_dir)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-traj", type=Path, default=DEFAULT_TRAIN_TRAJ)
    parser.add_argument("--val-traj", type=Path, default=DEFAULT_VAL_TRAJ)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_NERO_URDF)
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_NERO_MESH_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/nero_sim_acceptance"))
    parser.add_argument("--max-samples", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_acceptance_suite(
        train_traj_npz=args.train_traj,
        val_traj_npz=args.val_traj,
        output_dir=args.output_dir,
        urdf_path=args.urdf,
        mesh_dir=args.mesh_dir,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    c1 = report["case1_oracle"]
    c2 = report["case2_noisy"]
    c3 = report["case3_payload"]
    print("=== AgileX Nero MuJoCo Simulation Parameter-Recovery Acceptance ===")
    print(
        f"[Case 1 Oracle ] passed={c1['passed']} | "
        f"OLS base_rel={c1['ols_base_rel_err']:.2e} fric_rel={c1['ols_friction_rel_err']:.2e} | "
        f"SDP base_rel={c1['sdp_base_rel_err']:.4%} fric_rel={c1['sdp_friction']['overall_rel_l2']:.4%} | "
        f"val_rmse={c1['sdp_val_rmse_nm']:.5f} Nm"
    )
    print(
        f"[Case 2 Noisy  ] passed={c2['passed']} | "
        f"Nom base_rel={c2['nominal_base_rel_err']:.2%} -> SDP base_rel={c2['sdp_base_rel_err']:.2%} "
        f"(dominant={c2['dominant_base_mean_rel_err']:.2%}, strong={c2['strong_tier_mean_rel_err']:.2%}) | "
        f"fric_rel={c2['sdp_friction']['overall_rel_l2']:.2%} "
        f"(Fc={c2['sdp_friction']['fc_rel_l2']:.2%}, Fv={c2['sdp_friction']['fv_rel_l2']:.2%}) | "
        f"val_rmse: {c2['val_nominal_rmse_nm']:.4f} -> {c2['val_identified_rmse_nm']:.4f} Nm"
    )
    print(
        f"[Case 3 Payload] passed={c3['passed']} | "
        f"payload={c3['recovered_added_payload_mass_kg']*1000:.1f}g / {c3['target_payload_mass_kg']*1000:.1f}g "
        f"(mass_err={c3['link7_mass_abs_error_g']:.2f}g, CoM_err={c3['link7_com_error_mm']:.2f}mm, "
        f"fric_rel={c3['sdp_friction']['overall_rel_l2']:.2%})"
    )
    print(f"Overall Acceptance: {'PASS' if report['all_passed'] else 'FAIL'} -> {args.output_dir}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
