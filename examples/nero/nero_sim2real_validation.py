"""MuJoCo Sim-vs-Real verification suite (3 examples + synthetic real-robot generator)."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import mujoco
import numpy as np
from numpy.typing import NDArray

from examples.nero.nero_dynamics_identification import (
    compute_fit_metrics,
    preprocess_nero_collection,
)
from examples.nero.nero_mujoco import (
    build_nero_mujoco_model,
    load_reduced_nero_dynamics,
)
from examples.nero.workcell_config import (
    DEFAULT_NERO_MESH_DIR,
    DEFAULT_NERO_URDF,
    DEFAULT_SAFE_Q0,
    NERO_ARM_JOINT_NAMES,
)
from robot_calibration.dynamics import smooth_friction_regressor


def evaluate_friction_torque(
    qd: NDArray[np.float64],
    friction_params: NDArray[np.float64],
    friction_cfg: dict[str, Any],
) -> NDArray[np.float64]:
    """Evaluate identified friction torque ``(N, 7)`` from velocity samples ``(N, 7)``."""

    tanh_scale = float(friction_cfg.get("tanh_scale", 0.05))
    asym = bool(friction_cfg.get("asymmetric_coulomb", False))
    inc_off = bool(friction_cfg.get("include_offset", True))
    out = np.empty_like(qd, dtype=float)
    for i in range(qd.shape[0]):
        yf = smooth_friction_regressor(
            qd[i],
            tanh_scale=tanh_scale,
            asymmetric_coulomb=asym,
            include_offset=inc_off,
        )
        out[i] = yf @ friction_params
    return out


def mujoco_inverse_dynamics_replay(
    *,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q: NDArray[np.float64],
    qd: NDArray[np.float64],
    qdd: NDArray[np.float64],
    friction_params: NDArray[np.float64] | None = None,
    friction_cfg: dict[str, Any] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute MuJoCo ``mj_inverse`` torque (with optional friction) and pure gravity."""

    n = q.shape[0]
    tau_total = np.empty((n, 7), dtype=float)
    tau_gravity = np.empty((n, 7), dtype=float)
    for i in range(n):
        data.qpos[:7] = q[i]
        data.qvel[:7] = qd[i]
        data.qacc[:7] = qdd[i]
        mujoco.mj_inverse(model, data)
        tau_total[i] = data.qfrc_inverse[:7].copy()

        data.qvel[:7] = 0.0
        data.qacc[:7] = 0.0
        mujoco.mj_forward(model, data)
        tau_gravity[i] = data.qfrc_bias[:7].copy()

    if friction_params is not None and friction_cfg is not None:
        tau_total = tau_total + evaluate_friction_torque(qd, friction_params, friction_cfg)
    return tau_total, tau_gravity


def mujoco_closed_loop_pd_rollout(
    *,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    time_s: NDArray[np.float64],
    q_ref: NDArray[np.float64],
    qd_ref: NDArray[np.float64],
    kp: NDArray[np.float64],
    kd: NDArray[np.float64],
    friction_params: NDArray[np.float64] | None = None,
    friction_cfg: dict[str, Any] | None = None,
    substeps_per_sample: int = 5,
) -> dict[str, NDArray[np.float64]]:
    """Simulate closed-loop PD trajectory tracking in MuJoCo and log states & motor torques."""

    n = time_s.size
    q_sim = np.empty((n, 7), dtype=float)
    qd_sim = np.empty((n, 7), dtype=float)
    tau_sim = np.empty((n, 7), dtype=float)

    mujoco.mj_resetData(model, data)
    data.qpos[:7] = q_ref[0]
    data.qvel[:7] = qd_ref[0]
    mujoco.mj_forward(model, data)

    tanh_scale = float((friction_cfg or {}).get("tanh_scale", 0.05))
    asym = bool((friction_cfg or {}).get("asymmetric_coulomb", False))
    inc_off = bool((friction_cfg or {}).get("include_offset", True))

    for i in range(n):
        q_cur = data.qpos[:7].copy()
        qd_cur = data.qvel[:7].copy()
        tau_cmd = kp * (q_ref[i] - q_cur) + kd * (qd_ref[i] - qd_cur)
        q_sim[i] = q_cur
        qd_sim[i] = qd_cur
        tau_sim[i] = tau_cmd

        if i == n - 1:
            break
        dt_step = float(time_s[i + 1] - time_s[i])
        n_sub = max(int(substeps_per_sample), int(np.ceil(dt_step / 0.002)))
        sub_dt = dt_step / float(n_sub)
        model.opt.timestep = sub_dt
        use_implicit_servo = model.nu == 14
        for s in range(n_sub):
            frac = (s + 1) / float(n_sub)
            q_des = (1.0 - frac) * q_ref[i] + frac * q_ref[i + 1]
            qd_des = (1.0 - frac) * qd_ref[i] + frac * qd_ref[i + 1]
            q_now = data.qpos[:7]
            qd_now = data.qvel[:7]
            if use_implicit_servo:
                data.ctrl[0::2] = q_des
                data.ctrl[1::2] = qd_des
            else:
                tau_motor = kp * (q_des - q_now) + kd * (qd_des - qd_now)
                data.ctrl[:7] = tau_motor
            if friction_params is not None and friction_cfg is not None:
                yf = smooth_friction_regressor(
                    qd_now,
                    tanh_scale=tanh_scale,
                    asymmetric_coulomb=asym,
                    include_offset=inc_off,
                )
                data.qfrc_applied[:7] = -(yf @ friction_params)
            else:
                data.qfrc_applied[:7] = 0.0
            mujoco.mj_step(model, data)

    return {"time": time_s, "q": q_sim, "qd": qd_sim, "tau": tau_sim}


def generate_synthetic_nero_demo(
    *,
    train_traj_npz: Path,
    val_traj_npz: Path,
    output_dir: Path,
    urdf_path: Path = DEFAULT_NERO_URDF,
    mesh_dir: Path = DEFAULT_NERO_MESH_DIR,
    seed: int = 42,
) -> dict[str, Path]:
    """Create perturbed 'real-world' MuJoCo synthetic collections for end-to-end validation."""

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dynamics = load_reduced_nero_dynamics(urdf_path, include_motor_dynamics=False)
    nominal_full = dynamics.dynamic_parameter_vector()

    # Build a physically valid perturbed 'true' robot (+8..18% mass & shifted CoM/inertia)
    # using Pinocchio Inertia at CoM so parallel-axis inertia I_O stays strictly PSD.
    import pinocchio as pin

    true_full = nominal_full.copy()
    for link_idx in range(7):
        s = link_idx * 10
        nom_inertia = pin.Inertia.FromDynamicParameters(nominal_full[s : s + 10])
        m_scale = 1.15 if link_idx == 6 else (1.0 + float(rng.uniform(-0.14, 0.18)))
        d_com = rng.uniform(-0.005, 0.005, size=3)
        perturbed_inertia = pin.Inertia(
            float(nom_inertia.mass) * m_scale,
            np.asarray(nom_inertia.lever, dtype=float) + d_com,
            np.asarray(nom_inertia.inertia, dtype=float) * m_scale,
        )
        true_full[s : s + 10] = perturbed_inertia.toDynamicParameters()

    true_friction_cfg = {"tanh_scale": 0.05, "asymmetric_coulomb": False, "include_offset": True}
    true_friction = np.array(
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

    model_true, data_true = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=true_full,
    )
    kp = np.array([120.0, 120.0, 90.0, 90.0, 45.0, 35.0, 25.0], dtype=float)
    kd = np.array([6.0, 6.0, 4.5, 4.5, 2.2, 1.8, 1.2], dtype=float)
    model_true_roll, data_true_roll = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=true_full,
        actuator_kp=kp,
        actuator_kd=kd,
    )

    outputs: dict[str, Path] = {}
    for label, traj_npz in (("train", train_traj_npz), ("val", val_traj_npz)):
        raw = np.load(traj_npz, allow_pickle=True)
        t = np.asarray(raw["time"], dtype=float)
        q_ref = np.asarray(raw["q"], dtype=float).T
        qd_ref = np.asarray(raw["qd"], dtype=float).T
        roll = mujoco_closed_loop_pd_rollout(
            model=model_true_roll,
            data=data_true_roll,
            time_s=t,
            q_ref=q_ref,
            qd_ref=qd_ref,
            kp=kp,
            kd=kd,
            friction_params=true_friction,
            friction_cfg=true_friction_cfg,
        )
        # Compute clean ground-truth torque at rolled-out states + add realistic sensor noise.
        qdd_est = np.gradient(roll["qd"], t, axis=0, edge_order=2)
        tau_true, _ = mujoco_inverse_dynamics_replay(
            model=model_true,
            data=data_true,
            q=roll["q"],
            qd=roll["qd"],
            qdd=qdd_est,
            friction_params=true_friction,
            friction_cfg=true_friction_cfg,
        )
        q_meas = roll["q"] + rng.normal(0.0, 2e-4, size=roll["q"].shape)
        qd_meas = roll["qd"] + rng.normal(0.0, 4e-3, size=roll["qd"].shape)
        tau_meas = tau_true + rng.normal(0.0, 0.04, size=tau_true.shape)

        out_npz = output_dir / f"synthetic_{label}_collection.npz"
        np.savez_compressed(
            out_npz,
            joint_names=np.asarray(NERO_ARM_JOINT_NAMES),
            q0=DEFAULT_SAFE_Q0,
            command_time=t,
            command_phase=np.ones(t.size, dtype=np.int64),
            command_position=q_ref,
            feedback_time=t,
            feedback_ros_time=t,
            feedback_position=q_meas,
            feedback_velocity=qd_meas,
            feedback_effort=tau_meas,
        )
        outputs[label] = out_npz

    # Example 3 quasi-static slow gravity sweep dataset across workspace poses.
    t_grav = np.linspace(0.0, 8.0, 401, dtype=float)
    q_grav = np.tile(DEFAULT_SAFE_Q0, (t_grav.size, 1))
    q_grav[:, 0] += 0.6 * np.sin(2.0 * np.pi * t_grav / 8.0)
    q_grav[:, 1] += 0.45 * np.sin(2.0 * np.pi * t_grav / 8.0 + 0.4)
    q_grav[:, 3] += 0.40 * np.cos(2.0 * np.pi * t_grav / 8.0)
    q_grav[:, 5] += 0.30 * np.sin(4.0 * np.pi * t_grav / 8.0)
    qd_grav = np.gradient(q_grav, t_grav, axis=0, edge_order=2)
    qdd_grav = np.gradient(qd_grav, t_grav, axis=0, edge_order=2)
    tau_grav_true, _ = mujoco_inverse_dynamics_replay(
        model=model_true,
        data=data_true,
        q=q_grav,
        qd=qd_grav,
        qdd=qdd_grav,
        friction_params=true_friction,
        friction_cfg=true_friction_cfg,
    )
    grav_npz = output_dir / "synthetic_gravity_collection.npz"
    np.savez_compressed(
        grav_npz,
        joint_names=np.asarray(NERO_ARM_JOINT_NAMES),
        q0=DEFAULT_SAFE_Q0,
        command_time=t_grav,
        command_phase=np.ones(t_grav.size, dtype=np.int64),
        command_position=q_grav,
        feedback_time=t_grav,
        feedback_ros_time=t_grav,
        feedback_position=q_grav + rng.normal(0.0, 1e-4, size=q_grav.shape),
        feedback_velocity=qd_grav + rng.normal(0.0, 2e-3, size=qd_grav.shape),
        feedback_effort=tau_grav_true + rng.normal(0.0, 0.025, size=tau_grav_true.shape),
    )
    outputs["gravity"] = grav_npz

    gt_json = output_dir / "synthetic_ground_truth.json"
    gt_json.write_text(
        json.dumps(
            {
                "true_full_dynamic_parameters": true_full.tolist(),
                "true_friction_parameters": true_friction.tolist(),
                "true_friction_config": true_friction_cfg,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    outputs["ground_truth"] = gt_json
    return outputs


def run_sim2real_validation(
    *,
    params_json: Path,
    train_npz: Path,
    val_npz: Path | None = None,
    gravity_npz: Path | None = None,
    urdf_path: Path = DEFAULT_NERO_URDF,
    mesh_dir: Path = DEFAULT_NERO_MESH_DIR,
    output_dir: Path = Path("outputs/nero_sim2real_validation"),
    cutoff_hz: float | None = None,
) -> dict[str, Any]:
    """Run all 3 MuJoCo Sim-vs-Real verification examples and save plots/CSVs."""

    output_dir.mkdir(parents=True, exist_ok=True)
    params_data = json.loads(params_json.read_text(encoding="utf-8"))
    id_full = np.asarray(params_data["full_dynamic_parameters"], dtype=float)
    id_fric = np.asarray(params_data["friction_parameters"], dtype=float)
    fric_cfg = dict(params_data["friction_config"])
    inc_motor = bool(params_data.get("include_motor_dynamics", False))
    eff_cutoff = (
        float(params_data.get("cutoff_hz", 8.0)) if cutoff_hz is None else float(cutoff_hz)
    )
    vel_source = str(params_data.get("vel_source", "feedback"))
    effort_scale = np.asarray(
        params_data.get("effort_to_torque_scale", np.ones(7, dtype=float)),
        dtype=float,
    ).reshape(7)

    model_nom, data_nom = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
    )
    model_id, data_id = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=id_full,
        include_motor_dynamics=inc_motor,
    )

    eval_npz = val_npz if val_npz is not None else train_npz
    eval_data = preprocess_nero_collection(
        eval_npz,
        cutoff_hz=eff_cutoff,
        edge_trim_sec=0.25,
        max_samples=400,
        vel_source=vel_source,
    )
    eval_tau_ros = eval_data["tau"].copy()
    eval_data["tau"] = eval_data["tau"] * effort_scale[None, :]

    # Example 1: Inverse-Dynamics Torque Replay (Nominal vs Identified MuJoCo)
    tau_nom_inv, _ = mujoco_inverse_dynamics_replay(
        model=model_nom,
        data=data_nom,
        q=eval_data["q"],
        qd=eval_data["qd"],
        qdd=eval_data["qdd"],
    )
    tau_id_inv, _ = mujoco_inverse_dynamics_replay(
        model=model_id,
        data=data_id,
        q=eval_data["q"],
        qd=eval_data["qd"],
        qdd=eval_data["qdd"],
        friction_params=id_fric,
        friction_cfg=fric_cfg,
    )
    ex1_nom = compute_fit_metrics(eval_data["tau"], tau_nom_inv)
    ex1_id = compute_fit_metrics(eval_data["tau"], tau_id_inv)

    # Example 2: Forward Closed-Loop PD Rollout in MuJoCo (implicit PD servos)
    kp = np.array([120.0, 120.0, 90.0, 90.0, 45.0, 35.0, 25.0], dtype=float)
    kd = np.array([6.0, 6.0, 4.5, 4.5, 2.2, 1.8, 1.2], dtype=float)
    model_nom_roll, data_nom_roll = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        actuator_kp=kp,
        actuator_kd=kd,
    )
    model_id_roll, data_id_roll = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        identified_full_params=id_full,
        include_motor_dynamics=inc_motor,
        actuator_kp=kp,
        actuator_kd=kd,
    )
    roll_nom = mujoco_closed_loop_pd_rollout(
        model=model_nom_roll,
        data=data_nom_roll,
        time_s=eval_data["time"],
        q_ref=eval_data["q"],
        qd_ref=eval_data["qd"],
        kp=kp,
        kd=kd,
    )
    roll_id = mujoco_closed_loop_pd_rollout(
        model=model_id_roll,
        data=data_id_roll,
        time_s=eval_data["time"],
        q_ref=eval_data["q"],
        qd_ref=eval_data["qd"],
        kp=kp,
        kd=kd,
        friction_params=id_fric,
        friction_cfg=fric_cfg,
    )
    ex2_nom_tau = compute_fit_metrics(eval_data["tau"], roll_nom["tau"])
    ex2_id_tau = compute_fit_metrics(eval_data["tau"], roll_id["tau"])
    ex2_nom_q_rmse = np.sqrt(np.mean((eval_data["q"] - roll_nom["q"]) ** 2, axis=0)).tolist()
    ex2_id_q_rmse = np.sqrt(np.mean((eval_data["q"] - roll_id["q"]) ** 2, axis=0)).tolist()

    # Example 3: Quasi-Static Gravity Compensation Verification
    if gravity_npz is not None:
        grav_data = preprocess_nero_collection(
            gravity_npz,
            cutoff_hz=4.0,
            edge_trim_sec=0.1,
            max_samples=300,
            vel_source=vel_source,
        )
        grav_data["tau"] = grav_data["tau"] * effort_scale[None, :]
    else:
        grav_data = eval_data
    _, g_nom = mujoco_inverse_dynamics_replay(
        model=model_nom,
        data=data_nom,
        q=grav_data["q"],
        qd=grav_data["qd"],
        qdd=grav_data["qdd"],
    )
    _, g_id = mujoco_inverse_dynamics_replay(
        model=model_id,
        data=data_id,
        q=grav_data["q"],
        qd=grav_data["qd"],
        qdd=grav_data["qdd"],
    )
    # Remove estimated viscous+coulomb+offset friction from measured slow-motion torque
    # so gravity prediction accuracy can be isolated cleanly.
    tau_grav_meas_net = grav_data["tau"] - evaluate_friction_torque(
        grav_data["qd"], id_fric, fric_cfg
    )
    ex3_nom = compute_fit_metrics(tau_grav_meas_net, g_nom)
    ex3_id = compute_fit_metrics(tau_grav_meas_net, g_id)

    # Save validation plots.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = eval_data["time"]
    fig, axes = plt.subplots(7, 1, figsize=(13, 15), sharex=True, layout="constrained")
    for j, ax in enumerate(axes):
        ax.plot(t, eval_data["tau"][:, j], color="black", lw=1.1, label="Real Measured" if j == 0 else None)
        ax.plot(t, tau_nom_inv[:, j], color="#d55e00", lw=0.9, alpha=0.85, label="MuJoCo Nominal" if j == 0 else None)
        ax.plot(t, tau_id_inv[:, j], color="#0072b2", lw=1.0, label="MuJoCo Identified" if j == 0 else None)
        ax.set_ylabel(f"J{j+1}\n[Nm]")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Example 1: MuJoCo Inverse-Dynamics Sim-vs-Real Replay", fontsize=13)
    fig.savefig(output_dir / "example1_inverse_dynamics_sim2real.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(7, 1, figsize=(13, 15), sharex=True, layout="constrained")
    for j, ax in enumerate(axes):
        ax.plot(t, eval_data["tau"][:, j], color="black", lw=1.1, label="Real Measured" if j == 0 else None)
        ax.plot(t, roll_nom["tau"][:, j], color="#d55e00", lw=0.9, alpha=0.85, label="MuJoCo PD Nominal" if j == 0 else None)
        ax.plot(t, roll_id["tau"][:, j], color="#009e73", lw=1.0, label="MuJoCo PD Identified" if j == 0 else None)
        ax.set_ylabel(f"J{j+1}\n[Nm]")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Example 2: MuJoCo Closed-Loop PD Forward Rollout Sim-vs-Real", fontsize=13)
    fig.savefig(output_dir / "example2_forward_rollout_sim2real.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    tg = grav_data["time"]
    fig, axes = plt.subplots(7, 1, figsize=(13, 15), sharex=True, layout="constrained")
    for j, ax in enumerate(axes):
        ax.plot(tg, tau_grav_meas_net[:, j], color="black", lw=1.1, label="Real Net Gravity" if j == 0 else None)
        ax.plot(tg, g_nom[:, j], color="#d55e00", lw=0.9, alpha=0.85, label="MuJoCo Nominal qfrc_bias" if j == 0 else None)
        ax.plot(tg, g_id[:, j], color="#0072b2", lw=1.0, label="MuJoCo Identified qfrc_bias" if j == 0 else None)
        ax.set_ylabel(f"J{j+1}\n[Nm]")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Example 3: Quasi-Static Gravity Compensation Sim-vs-Real", fontsize=13)
    fig.savefig(output_dir / "example3_gravity_compensation_sim2real.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Save summary table CSV.
    with (output_dir / "sim2real_comparison_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["example", "joint", "nominal_rmse_nm", "identified_rmse_nm", "nominal_fit_pct", "identified_fit_pct"])
        for ex_name, m_nom, m_id in (
            ("ex1_inverse_dynamics", ex1_nom, ex1_id),
            ("ex2_forward_pd_torque", ex2_nom_tau, ex2_id_tau),
            ("ex3_gravity_compensation", ex3_nom, ex3_id),
        ):
            for j in range(7):
                w.writerow(
                    [
                        ex_name,
                        NERO_ARM_JOINT_NAMES[j],
                        m_nom["rmse_per_joint_nm"][j],
                        m_id["rmse_per_joint_nm"][j],
                        m_nom["fit_percent_per_joint"][j],
                        m_id["fit_percent_per_joint"][j],
                    ]
                )

    summary = {
        "eval_dataset": str(eval_npz),
        "gravity_dataset": str(gravity_npz or eval_npz),
        "effort_to_torque_scale": effort_scale.tolist(),
        "vel_source": vel_source,
        "cutoff_hz": eff_cutoff,
        "example1_inverse_dynamics_replay": {
            "nominal": ex1_nom,
            "identified": ex1_id,
            "identified_ros_effort_equivalent": compute_fit_metrics(
                eval_tau_ros, tau_id_inv / effort_scale[None, :]
            ),
        },
        "example2_forward_closed_loop_pd": {
            "nominal_torque": ex2_nom_tau,
            "identified_torque": ex2_id_tau,
            "nominal_tracking_q_rmse_rad": ex2_nom_q_rmse,
            "identified_tracking_q_rmse_rad": ex2_id_q_rmse,
        },
        "example3_quasistatic_gravity": {
            "nominal": ex3_nom,
            "identified": ex3_id,
        },
    }
    (output_dir / "sim2real_validation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params-json", type=Path, default=None)
    parser.add_argument("--train-npz", type=Path, default=None)
    parser.add_argument("--val-npz", type=Path, default=None)
    parser.add_argument("--gravity-npz", type=Path, default=None)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_NERO_URDF)
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_NERO_MESH_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/nero_sim2real_validation"),
    )
    parser.add_argument(
        "--cutoff-hz",
        type=float,
        default=None,
        help="Low-pass filter cutoff Hz (defaults to cutoff_hz recorded in --params-json).",
    )
    parser.add_argument(
        "--generate-synthetic-demo",
        action="store_true",
        default=False,
        help="Generate perturbed MuJoCo synthetic train/val/gravity datasets.",
    )
    parser.add_argument("--synth-train-traj", type=Path, default=Path("outputs/nero_excitation/nero_excitation.npz"))
    parser.add_argument("--synth-val-traj", type=Path, default=Path("outputs/nero_excitation/nero_validation.npz"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.generate_synthetic_demo:
        paths = generate_synthetic_nero_demo(
            train_traj_npz=args.synth_train_traj,
            val_traj_npz=args.synth_val_traj,
            output_dir=args.output_dir / "synthetic_data",
            urdf_path=args.urdf,
            mesh_dir=args.mesh_dir,
        )
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
        if args.params_json is None:
            return 0

    if args.params_json is None or args.train_npz is None:
        raise ValueError("--params-json and --train-npz are required unless only generating synthetic demo")

    summary = run_sim2real_validation(
        params_json=args.params_json,
        train_npz=args.train_npz,
        val_npz=args.val_npz,
        gravity_npz=args.gravity_npz,
        urdf_path=args.urdf,
        mesh_dir=args.mesh_dir,
        output_dir=args.output_dir,
        cutoff_hz=args.cutoff_hz,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
