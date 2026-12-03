"""Senior-grade physical-consistency dynamics identification for AgileX Nero."""

from __future__ import annotations

import argparse
import csv
import json
import os
from functools import partial
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import cvxpy as cp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

from examples.nero.nero_mujoco import (
    export_identified_mujoco_xml,
    export_identified_urdf,
    link_com_boxes_from_stl,
    load_reduced_nero_dynamics,
)
from examples.nero.workcell_config import (
    DEFAULT_NERO_MESH_DIR,
    DEFAULT_NERO_URDF,
    NERO_ARM_JOINT_NAMES,
)
from robot_calibration.data import CalibrationDataset
from robot_calibration.dynamics import (
    TorqueDrivenBaseDynamicsIdentifier,
    audit_physical_consistency,
    classify_identifiability_rsd,
    friction_nonnegative_indices,
    friction_parameter_names,
    predict_torque,
    smooth_friction_regressor,
)
from robot_calibration.filtering import (
    central_difference,
    fourier_frequency_derivative,
    lowpass_zero_phase,
)


RIGID_PARAM_NAMES = ["m", "hx", "hy", "hz", "Ixx", "Ixy", "Iyy", "Ixz", "Iyz", "Izz"]

# Piper-inherited current->effort coefficients hardcoded inside pyAgxArm
# (ArmMsgFeedbackHighSpdBase + NeroParser): J1..J3,J7 use 1.18125; J4..J6 use 0.95844.
# Recover raw motor phase current via I_motor = effort_ros / NERO_SDK_EFFORT_COEFFICIENTS.
NERO_SDK_EFFORT_COEFFICIENTS = np.array(
    [1.18125, 1.18125, 1.18125, 0.95844, 0.95844, 0.95844, 1.18125],
    dtype=float,
)


def preprocess_nero_collection(
    npz_path: str | Path,
    *,
    cutoff_hz: float = 8.0,
    edge_trim_sec: float = 0.25,
    resample_hz: float = 200.0,
    max_samples: int = 400,
    diff_method: str = "central",
    vel_source: str = "feedback",
) -> dict[str, NDArray[np.float64]]:
    """Load, trim, uniformly resample, zero-phase filter, and differentiate Nero data."""

    raw = np.load(npz_path, allow_pickle=True)
    time = np.asarray(raw["feedback_time"], dtype=float)
    q = np.asarray(raw["feedback_position"], dtype=float)[:, :7]
    qd_raw = np.asarray(raw["feedback_velocity"], dtype=float)[:, :7]
    tau_raw = np.asarray(raw["feedback_effort"], dtype=float)[:, :7]

    finite_mask = (
        np.isfinite(time)
        & np.all(np.isfinite(q), axis=1)
        & np.all(np.isfinite(qd_raw), axis=1)
        & np.all(np.isfinite(tau_raw), axis=1)
    )
    time = time[finite_mask]
    q = q[finite_mask]
    qd_raw = qd_raw[finite_mask]
    tau_raw = tau_raw[finite_mask]

    if "command_time" in raw and "command_phase" in raw:
        cmd_t = np.asarray(raw["command_time"], dtype=float)
        cmd_p = np.asarray(raw["command_phase"], dtype=int)
        traj_t = cmd_t[cmd_p == 1]
        if traj_t.size >= 2:
            t_start = float(traj_t[0] + edge_trim_sec)
            t_stop = float(traj_t[-1] - edge_trim_sec)
        else:
            t_start = float(time[0] + edge_trim_sec)
            t_stop = float(time[-1] - edge_trim_sec)
    else:
        t_start = float(time[0] + edge_trim_sec)
        t_stop = float(time[-1] - edge_trim_sec)

    if t_stop <= t_start:
        t_start = float(time[0])
        t_stop = float(time[-1])
    window = (time >= t_start) & (time <= t_stop)
    time_w = time[window] - time[window][0]
    q_w = q[window]
    qd_w = qd_raw[window]
    tau_w = tau_raw[window]

    # Deduplicate non-increasing timestamps before uniform resampling.
    keep = np.concatenate([[True], np.diff(time_w) > 1e-6])
    time_w = time_w[keep]
    q_w = q_w[keep]
    qd_w = qd_w[keep]
    tau_w = tau_w[keep]

    # Resample onto a uniform grid for clean zero-phase Butterworth filtering.
    dt_uniform = 1.0 / float(resample_hz)
    n_uniform = max(16, int(np.floor(time_w[-1] / dt_uniform)) + 1)
    t_u = np.linspace(0.0, (n_uniform - 1) * dt_uniform, n_uniform, dtype=float)
    q_u = np.column_stack([np.interp(t_u, time_w, q_w[:, j]) for j in range(7)])
    qd_raw_u = np.column_stack([np.interp(t_u, time_w, qd_w[:, j]) for j in range(7)])
    tau_raw_u = np.column_stack([np.interp(t_u, time_w, tau_w[:, j]) for j in range(7)])

    nyquist = 0.5 * resample_hz
    eff_cutoff = min(float(cutoff_hz), 0.45 * nyquist)
    q_filt = lowpass_zero_phase(q_u, sample_rate=resample_hz, cutoff_hz=eff_cutoff, order=4)
    qd_fb_filt = lowpass_zero_phase(qd_raw_u, sample_rate=resample_hz, cutoff_hz=eff_cutoff, order=4)
    tau_filt = lowpass_zero_phase(tau_raw_u, sample_rate=resample_hz, cutoff_hz=eff_cutoff, order=4)

    if vel_source == "position_diff":
        if diff_method == "fourier":
            qd_est = fourier_frequency_derivative(t_u, q_filt, max_freq_hz=eff_cutoff)
        else:
            qd_est = lowpass_zero_phase(
                central_difference(t_u, q_filt),
                sample_rate=resample_hz,
                cutoff_hz=eff_cutoff,
                order=4,
            )
        qd_filt = qd_est
    elif vel_source == "feedback":
        qd_filt = qd_fb_filt
    else:
        raise ValueError(f"unsupported vel_source={vel_source!r}")

    if diff_method == "fourier":
        qdd_pre = fourier_frequency_derivative(t_u, qd_filt, max_freq_hz=eff_cutoff)
        qdd_filt = qdd_pre
    else:
        qdd_pre = central_difference(t_u, qd_filt)
        qdd_filt = lowpass_zero_phase(
            qdd_pre, sample_rate=resample_hz, cutoff_hz=eff_cutoff, order=4
        )

    dataset = {
        "time": t_u,
        "q": q_filt,
        "qd_raw": qd_raw_u,
        "qd_fb": qd_fb_filt,
        "qd": qd_filt,
        "qdd_pre_filter": qdd_pre,
        "qdd": qdd_filt,
        "tau_raw": tau_raw_u,
        "tau": tau_filt,
        "sample_rate": np.array(resample_hz, dtype=float),
    }

    if max_samples > 0 and t_u.size > max_samples:
        idx = np.unique(np.linspace(0, t_u.size - 1, num=max_samples, dtype=int))
        limited: dict[str, NDArray[np.float64]] = {}
        for k, v in dataset.items():
            limited[k] = v[idx] if (v.ndim >= 1 and v.shape[0] == t_u.size) else v
        limited["sample_rate"] = np.array(1.0 / float(np.median(np.diff(limited["time"]))))
        return limited
    return dataset


def merge_nero_collections(
    datasets: Sequence[dict[str, NDArray[np.float64]]],
) -> dict[str, NDArray[np.float64]]:
    """Concatenate one or more preprocessed Nero runs with strictly increasing time."""

    if len(datasets) == 1:
        return dict(datasets[0])
    times: list[NDArray[np.float64]] = []
    t_offset = 0.0
    for ds in datasets:
        t_cur = np.asarray(ds["time"], dtype=float)
        dt = float(np.median(np.diff(t_cur))) if t_cur.size > 1 else 0.005
        times.append(t_cur - t_cur[0] + t_offset)
        t_offset += float(t_cur[-1] - t_cur[0]) + max(dt, 1e-4)

    merged: dict[str, NDArray[np.float64]] = {
        "time": np.concatenate(times, axis=0),
        "sample_rate": np.asarray(datasets[0]["sample_rate"], dtype=float),
    }
    for key in ("q", "qd_raw", "qd_fb", "qd", "qdd_pre_filter", "qdd", "tau_raw", "tau"):
        if key in datasets[0]:
            merged[key] = np.vstack([ds[key] for ds in datasets])
    return merged


def calibrate_nero_drive_gains(
    train_data: dict[str, NDArray[np.float64]],
    dynamics: Any,
    *,
    mode: str = "none",
    explicit_scale: Sequence[float] | None = None,
    tanh_scale: float = 0.015,
) -> dict[str, Any]:
    """Calibrate per-joint ``effort_ros -> torque_nm`` scale & J6 velocity ratio.

    AgileX Nero shares two actuator families (J1..J4 big motors, J5..J7 small motors)
    while ``pyAgxArm`` hardcodes Piper coefficients in ``feedback.effort``. Moreover,
    Nero's wrist pitch joint 6 reports ~1.20x differential motor velocity on
    ``feedback_velocity``. In ``mode='grouped'``, we fit ``Kt_big`` from gravity-rich
    joints J2..J4 and ``Kt_small`` from J5 & J7 against nominal Pinocchio RNEA torques,
    setting ``Kt_6 = Kt_small * j6_velocity_ratio``.
    """

    q = train_data["q"]
    qd = train_data["qd"]
    qdd = train_data["qdd"]
    eff = train_data["tau"]

    j6_ratio = 1.0
    if "qd_fb" in train_data:
        mask6 = np.abs(qd[:, 5]) > 0.15
        if int(np.sum(mask6)) >= 15:
            cand_ratio = float(np.median(train_data["qd_fb"][mask6, 5] / qd[mask6, 5]))
            if np.isfinite(cand_ratio) and 0.90 <= cand_ratio <= 1.50:
                j6_ratio = cand_ratio

    if explicit_scale is not None:
        scale = np.asarray(list(explicit_scale), dtype=float).reshape(7)
        kt = scale * NERO_SDK_EFFORT_COEFFICIENTS
        return {
            "mode": "explicit",
            "effort_to_torque_scale": scale,
            "calibrated_kt_nm_per_a": kt,
            "j6_velocity_ratio": j6_ratio,
        }

    if mode == "none":
        return {
            "mode": "none",
            "effort_to_torque_scale": np.ones(7, dtype=float),
            "calibrated_kt_nm_per_a": NERO_SDK_EFFORT_COEFFICIENTS.copy(),
            "j6_velocity_ratio": j6_ratio,
        }
    if mode != "grouped":
        raise ValueError(f"unsupported drive-gain calibration mode={mode!r}")

    import pinocchio as pin

    pin_m, pin_d = dynamics.robot.model, dynamics.robot.data
    tau_nom = np.array(
        [pin.rnea(pin_m, pin_d, qi, qdi, qddi) for qi, qdi, qddi in zip(q, qd, qdd)],
        dtype=float,
    )
    currents = eff / NERO_SDK_EFFORT_COEFFICIENTS[None, :]

    def _fit_group_kt(joint_indices: Sequence[int]) -> float:
        rows_x: list[NDArray[np.float64]] = []
        rows_y: list[NDArray[np.float64]] = []
        n_j = len(joint_indices)
        for loc, j in enumerate(joint_indices):
            x_block = np.zeros((q.shape[0], 1 + 3 * n_j), dtype=float)
            x_block[:, 0] = tau_nom[:, j]
            x_block[:, 1 + 3 * loc] = np.tanh(qd[:, j] / float(tanh_scale))
            x_block[:, 2 + 3 * loc] = qd[:, j]
            x_block[:, 3 + 3 * loc] = 1.0
            rows_x.append(x_block)
            rows_y.append(currents[:, j])
        x_mat = np.vstack(rows_x)
        y_vec = np.concatenate(rows_y)
        lb = [0.05] + [0.0, 0.0, -np.inf] * n_j
        ub = [2.0] + [np.inf] * (3 * n_j)
        sol = lsq_linear(x_mat, y_vec, bounds=(lb, ub))
        return float(1.0 / max(sol.x[0], 1e-4))

    kt_big = _fit_group_kt((1, 2, 3))
    kt_small = _fit_group_kt((4, 6))
    kt = np.array(
        [kt_big, kt_big, kt_big, kt_big, kt_small, kt_small * j6_ratio, kt_small],
        dtype=float,
    )
    scale = kt / NERO_SDK_EFFORT_COEFFICIENTS
    return {
        "mode": "grouped",
        "kt_big_nm_per_a": kt_big,
        "kt_small_nm_per_a": kt_small,
        "effort_to_torque_scale": scale,
        "calibrated_kt_nm_per_a": kt,
        "j6_velocity_ratio": j6_ratio,
    }


def compute_fit_metrics(
    measured: NDArray[np.float64],
    predicted: NDArray[np.float64],
) -> dict[str, Any]:
    res = measured - predicted
    rmse = np.sqrt(np.mean(res**2, axis=0))
    centered = measured - np.mean(measured, axis=0, keepdims=True)
    denom = np.linalg.norm(centered, axis=0)
    fit = np.where(
        denom > 1e-12,
        100.0 * (1.0 - np.linalg.norm(res, axis=0) / np.maximum(denom, 1e-12)),
        0.0,
    )
    overall_rmse = float(np.sqrt(np.mean(res**2)))
    overall_den = float(np.sqrt(np.mean(centered**2)))
    return {
        "rmse_per_joint_nm": rmse.tolist(),
        "fit_percent_per_joint": fit.tolist(),
        "overall_rmse_nm": overall_rmse,
        "overall_relative_rmse": overall_rmse / max(overall_den, 1e-12),
    }


def _solve_sdp_with_fallback(
    identifier: TorqueDrivenBaseDynamicsIdentifier,
    dataset: CalibrationDataset,
    *,
    solvers: list[str],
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


def _save_diagnostic_plots(
    *,
    output_dir: Path,
    train_data: dict[str, NDArray[np.float64]],
    tau_initial: NDArray[np.float64],
    tau_ols: NDArray[np.float64],
    tau_sdp: NDArray[np.float64],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = train_data["time"]
    tau_m = train_data["tau"]

    # 1. Torque prediction fit
    fit_path = output_dir / "nero_torque_fit.png"
    fig, axes = plt.subplots(7, 1, figsize=(13, 15), sharex=True, layout="constrained")
    for j, ax in enumerate(axes):
        ax.plot(t, tau_m[:, j], color="black", lw=1.1, label="Measured (filtered)" if j == 0 else None)
        ax.plot(t, tau_initial[:, j], color="#d55e00", lw=0.9, alpha=0.85, label="Nominal URDF" if j == 0 else None)
        ax.plot(t, tau_sdp[:, j], color="#0072b2", lw=1.0, label="Identified WLS+Physical SDP" if j == 0 else None)
        ax.set_ylabel(f"J{j+1}\n[Nm]")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Nero Torque Fit: Nominal URDF vs Identified Physical SDP", fontsize=13)
    fig.savefig(fit_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Residuals
    res_path = output_dir / "nero_torque_residuals.png"
    fig, axes = plt.subplots(7, 1, figsize=(13, 15), sharex=True, layout="constrained")
    for j, ax in enumerate(axes):
        ax.axhline(0.0, color="0.6", lw=0.8)
        ax.plot(t, tau_m[:, j] - tau_initial[:, j], color="#d55e00", lw=0.85, alpha=0.85, label="Nominal residual" if j == 0 else None)
        ax.plot(t, tau_m[:, j] - tau_sdp[:, j], color="#0072b2", lw=1.0, label="Physical SDP residual" if j == 0 else None)
        ax.set_ylabel(f"J{j+1}\n[Nm]")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=2, fontsize=9)
    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Nero Torque Prediction Residuals", fontsize=13)
    fig.savefig(res_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Per-joint RMSE bar chart
    rmse_path = output_dir / "nero_rmse_comparison.png"
    x = np.arange(7)
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.bar(x - w, np.sqrt(np.mean((tau_m - tau_initial) ** 2, axis=0)), w, color="#d55e00", label="Nominal URDF")
    ax.bar(x, np.sqrt(np.mean((tau_m - tau_ols) ** 2, axis=0)), w, color="#cc79a7", label="Unconstrained OLS")
    ax.bar(x + w, np.sqrt(np.mean((tau_m - tau_sdp) ** 2, axis=0)), w, color="#0072b2", label="WLS + Physical SDP")
    ax.set_xticks(x, [f"J{j}" for j in range(1, 8)])
    ax.set_ylabel("RMSE [Nm]")
    ax.set_title("Per-Joint Torque Prediction RMSE")
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.35)
    fig.savefig(rmse_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Residual FFT spectrum
    fft_path = output_dir / "nero_residual_spectrum.png"
    dt = float(np.median(np.diff(t)))
    freqs = np.fft.rfftfreq(t.size, d=dt)
    res_sdp = tau_m - tau_sdp
    fig, axes = plt.subplots(7, 1, figsize=(12, 13), sharex=True, layout="constrained")
    for j, ax in enumerate(axes):
        amp = np.abs(np.fft.rfft(res_sdp[:, j])) * (2.0 / t.size)
        ax.plot(freqs, amp, color="#0072b2", lw=0.9)
        ax.set_ylabel(f"J{j+1}\n[Nm]")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Frequency [Hz]")
    fig.suptitle("Residual Frequency Spectrum (WLS + Physical SDP)", fontsize=13)
    fig.savefig(fft_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. Filter comparison
    filt_path = output_dir / "nero_filter_comparison.png"
    fig, axes = plt.subplots(7, 1, figsize=(13, 14), sharex=True, layout="constrained")
    for j, ax in enumerate(axes):
        ax.plot(t, train_data["tau_raw"][:, j], color="0.65", lw=0.8, label="Raw effort" if j == 0 else None)
        ax.plot(t, tau_m[:, j], color="#0072b2", lw=1.0, label="Zero-phase filtered" if j == 0 else None)
        ax.set_ylabel(f"J{j+1}\n[Nm]")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=2, fontsize=9)
    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Torque Signal Conditioning (Zero-Phase Butterworth)", fontsize=13)
    fig.savefig(filt_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return [fit_path.name, res_path.name, rmse_path.name, fft_path.name, filt_path.name]


def run_identification_pipeline(
    *,
    data_npz: Path | Sequence[Path],
    val_npz: Path | None = None,
    urdf_path: Path = DEFAULT_NERO_URDF,
    mesh_dir: Path = DEFAULT_NERO_MESH_DIR,
    output_dir: Path = Path("outputs/nero_dynamics_identification"),
    cutoff_hz: float = 8.0,
    edge_trim_sec: float = 0.25,
    resample_hz: float = 200.0,
    max_samples: int = 400,
    diff_method: str = "central",
    vel_source: str = "feedback",
    base_sample_count: int = 800,
    mass_error_range: float = 0.25,
    prior_reg: float = 1e-2,
    prior_reg_sweep: bool = False,
    use_wls: bool = True,
    friction_tanh_scale: float = 0.05,
    asymmetric_coulomb: bool = False,
    include_offset: bool = True,
    include_motor_dynamics: bool = False,
    calibrate_drive_gains: str = "none",
    explicit_effort_scale: Sequence[float] | None = None,
    solver: str = "auto",
) -> dict[str, Any]:
    """Execute full Nero dynamics identification, audit, and model export."""

    output_dir.mkdir(parents=True, exist_ok=True)
    data_paths = [Path(data_npz)] if isinstance(data_npz, (str, Path)) else [Path(p) for p in data_npz]
    if not data_paths:
        raise ValueError("at least one training NPZ path is required")
    train_runs = [
        preprocess_nero_collection(
            p,
            cutoff_hz=cutoff_hz,
            edge_trim_sec=edge_trim_sec,
            resample_hz=resample_hz,
            max_samples=max_samples,
            diff_method=diff_method,
            vel_source=vel_source,
        )
        for p in data_paths
    ]
    train_data = merge_nero_collections(train_runs)

    dynamics = load_reduced_nero_dynamics(
        urdf_path,
        include_motor_dynamics=include_motor_dynamics,
    )
    gain_cal = calibrate_nero_drive_gains(
        train_data,
        dynamics,
        mode=calibrate_drive_gains,
        explicit_scale=explicit_effort_scale,
        tanh_scale=friction_tanh_scale,
    )
    effort_scale = np.asarray(gain_cal["effort_to_torque_scale"], dtype=float).reshape(7)
    train_data["tau_ros_effort"] = train_data["tau"].copy()
    train_data["tau"] = train_data["tau"] * effort_scale[None, :]
    train_data["tau_raw"] = train_data["tau_raw"] * effort_scale[None, :]

    train_ds = CalibrationDataset(
        train_data["time"],
        train_data["q"],
        velocities=train_data["qd"],
        accelerations=train_data["qdd"],
        torques=train_data["tau"],
    )

    val_data = None
    val_ds = None
    if val_npz is not None:
        val_data = preprocess_nero_collection(
            val_npz,
            cutoff_hz=cutoff_hz,
            edge_trim_sec=edge_trim_sec,
            resample_hz=resample_hz,
            max_samples=max_samples,
            diff_method=diff_method,
            vel_source=vel_source,
        )
        val_data["tau_ros_effort"] = val_data["tau"].copy()
        val_data["tau"] = val_data["tau"] * effort_scale[None, :]
        val_ds = CalibrationDataset(
            val_data["time"],
            val_data["q"],
            velocities=val_data["qd"],
            accelerations=val_data["qdd"],
            torques=val_data["tau"],
        )

    eff_include_offset = bool(include_offset)
    if asymmetric_coulomb and eff_include_offset:
        # 0.5*(1+tanh) - (-0.5*(1-tanh)) == 1 is identically collinear with constant offset.
        eff_include_offset = False

    base = dynamics.extract_base_parameters(
        base_sample_count,
        rng=np.random.default_rng(0),
    )
    identifier = TorqueDrivenBaseDynamicsIdentifier(dynamics, base)
    friction_fn = partial(
        smooth_friction_regressor,
        tanh_scale=friction_tanh_scale,
        asymmetric_coulomb=asymmetric_coulomb,
        include_offset=eff_include_offset,
    )
    fric_nonneg = friction_nonnegative_indices(
        7,
        asymmetric_coulomb=asymmetric_coulomb,
        include_offset=eff_include_offset,
    )
    fric_names = friction_parameter_names(
        7,
        asymmetric_coulomb=asymmetric_coulomb,
        include_offset=eff_include_offset,
    )

    # Identifiability & coupling report on actual training matrix.
    full_obs_rows = [
        dynamics.regressor(q_i, qd_i, qdd_i)
        for q_i, qd_i, qdd_i in zip(train_ds.positions, train_ds.velocities, train_ds.accelerations)
    ]
    full_obs = np.vstack(full_obs_rows)
    ident_report = dynamics.analyze_identifiability(base, observation_matrix=full_obs)

    com_boxes = link_com_boxes_from_stl(
        urdf_path,
        mesh_dir=mesh_dir,
        include_d405=True,
    )

    solvers = ["CLARABEL", "SCS"] if solver.lower() == "auto" else [solver]

    # 1. Baseline Unconstrained OLS
    ols_res = identifier.identify(
        train_ds,
        method="least_square",
        friction_regressor=friction_fn,
    )

    # 2. Baseline Unweighted & Unregularized SDP
    plain_sdp_res, _ = _solve_sdp_with_fallback(
        identifier,
        train_ds,
        solvers=solvers,
        mass_error_range=mass_error_range,
        friction_regressor=friction_fn,
        friction_nonnegative_indices=fric_nonneg,
        use_wls=False,
        prior_regularization=0.0,
    )

    # 3. Senior WLS + Prior-Regularized + CoM-Box Physical SDP (with optional val sweep)
    val_obs_mat = None
    if val_ds is not None:
        val_obs_mat, _ = identifier.build_observation_matrix(
            val_ds,
            friction_regressor=friction_fn,
        )

    chosen_prior_reg = float(prior_reg)
    sweep_results: list[dict[str, Any]] = []
    if prior_reg_sweep and val_ds is not None and val_obs_mat is not None:
        best_val_rmse = np.inf
        best_pack = None
        for cand_reg in (0.0, 1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.2):
            cand_res, cand_solver = _solve_sdp_with_fallback(
                identifier,
                train_ds,
                solvers=solvers,
                mass_error_range=mass_error_range,
                friction_regressor=friction_fn,
                friction_nonnegative_indices=fric_nonneg,
                use_wls=use_wls,
                prior_regularization=cand_reg,
                com_box_bounds=com_boxes,
                pseudo_inertia_eps=1e-7,
            )
            cand_params = np.concatenate([cand_res.base_parameters, cand_res.friction_parameters])
            val_pred = predict_torque(val_obs_mat, cand_params).reshape((-1, 7))
            val_metrics = compute_fit_metrics(val_data["tau"], val_pred)
            sweep_results.append(
                {
                    "prior_regularization": cand_reg,
                    "val_overall_rmse_nm": val_metrics["overall_rmse_nm"],
                    "val_fit_percent_per_joint": val_metrics["fit_percent_per_joint"],
                }
            )
            if val_metrics["overall_rmse_nm"] < best_val_rmse:
                best_val_rmse = float(val_metrics["overall_rmse_nm"])
                chosen_prior_reg = cand_reg
                best_pack = (cand_res, cand_solver)
        assert best_pack is not None
        sdp_res, used_solver = best_pack
    else:
        sdp_res, used_solver = _solve_sdp_with_fallback(
            identifier,
            train_ds,
            solvers=solvers,
            mass_error_range=mass_error_range,
            friction_regressor=friction_fn,
            friction_nonnegative_indices=fric_nonneg,
            use_wls=use_wls,
            prior_regularization=chosen_prior_reg,
            com_box_bounds=com_boxes,
            pseudo_inertia_eps=1e-7,
        )

    nominal_dynamic = dynamics.dynamic_parameter_vector()
    nominal_base = base.mapping.base_parameter_vector(nominal_dynamic)
    nominal_full_vec = np.concatenate([nominal_base, np.zeros(len(fric_names), dtype=float)])
    tau_initial = predict_torque(sdp_res.observation_matrix, nominal_full_vec).reshape((-1, 7))
    tau_ols = np.asarray(ols_res.predicted_torque, dtype=float).reshape((-1, 7))
    tau_plain_sdp = np.asarray(plain_sdp_res.predicted_torque, dtype=float).reshape((-1, 7))
    tau_sdp = np.asarray(sdp_res.predicted_torque, dtype=float).reshape((-1, 7))

    assert sdp_res.full_parameters is not None
    full_value = np.asarray(sdp_res.full_parameters, dtype=float).reshape(-1)
    base_value = np.asarray(sdp_res.base_parameters, dtype=float).reshape(-1)
    friction_value = np.asarray(sdp_res.friction_parameters, dtype=float).reshape(-1)

    # Physical audit & %RSD statistical classification.
    phys_audits = audit_physical_consistency(
        full_value,
        n_links=7,
        include_motor_dynamics=include_motor_dynamics,
        com_box_bounds=com_boxes,
    )
    rsd_labels = classify_identifiability_rsd(sdp_res.estimated_relative_standard_deviation)
    base_rsd = sdp_res.estimated_relative_standard_deviation[: base.num_base_params]
    fric_rsd = sdp_res.estimated_relative_standard_deviation[base.num_base_params :]
    base_labels = rsd_labels[: base.num_base_params]
    fric_labels = rsd_labels[base.num_base_params :]

    # Validation metrics on unseen trajectory if provided.
    validation_metrics = None
    validation_ros_effort = None
    if val_ds is not None and val_obs_mat is not None:
        val_tau = val_data["tau"]
        val_init = predict_torque(val_obs_mat, nominal_full_vec).reshape((-1, 7))
        val_ols = predict_torque(
            val_obs_mat,
            np.concatenate([ols_res.base_parameters, ols_res.friction_parameters]),
        ).reshape((-1, 7))
        val_plain = predict_torque(
            val_obs_mat,
            np.concatenate([plain_sdp_res.base_parameters, plain_sdp_res.friction_parameters]),
        ).reshape((-1, 7))
        val_sdp = predict_torque(
            val_obs_mat,
            np.concatenate([base_value, friction_value]),
        ).reshape((-1, 7))
        validation_metrics = {
            "nominal_urdf": compute_fit_metrics(val_tau, val_init),
            "ols": compute_fit_metrics(val_tau, val_ols),
            "plain_sdp": compute_fit_metrics(val_tau, val_plain),
            "wls_physical_sdp": compute_fit_metrics(val_tau, val_sdp),
        }
        val_eff = val_data["tau_ros_effort"]
        validation_ros_effort = {
            "ols": compute_fit_metrics(val_eff, val_ols / effort_scale[None, :]),
            "plain_sdp": compute_fit_metrics(val_eff, val_plain / effort_scale[None, :]),
            "wls_physical_sdp": compute_fit_metrics(val_eff, val_sdp / effort_scale[None, :]),
        }

    # Export identified models & CSV tables.
    id_urdf_path = export_identified_urdf(
        output_dir / "nero_identified.urdf",
        full_value,
        source_urdf_path=urdf_path,
        include_motor_dynamics=include_motor_dynamics,
    )
    id_mjcf_path = export_identified_mujoco_xml(
        output_dir / "nero_identified_mujoco.xml",
        full_value,
        source_urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=False,
        include_d405=True,
        include_motor_dynamics=include_motor_dynamics,
    )

    with (output_dir / "nero_parameter_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "joint", "parameter", "before_urdf", "after_sdp", "delta"])
        block_w = dynamics.parameter_block_width
        rigid_labels = list(RIGID_PARAM_NAMES) + (["Im"] if include_motor_dynamics else [])
        for j in range(7):
            s = j * block_w
            for p_idx, pname in enumerate(rigid_labels):
                old = float(nominal_dynamic[s + p_idx])
                new = float(full_value[s + p_idx])
                w.writerow(["rigid_body", j + 1, pname, old, new, new - old])
        for f_idx, fname in enumerate(fric_names):
            new = float(friction_value[f_idx])
            w.writerow(["friction", fname.split("_")[0], fname, 0.0, new, new])

    with (output_dir / "nero_base_identifiability.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["base_index", "expression", "identified_value", "std", "rel_std_percent", "tier"])
        for expr in ident_report.base_expressions:
            k = expr.index
            w.writerow(
                [
                    k,
                    expr.expression,
                    float(base_value[k]),
                    float(sdp_res.estimated_standard_deviation[k]),
                    float(base_rsd[k]),
                    base_labels[k],
                ]
            )

    ident_json = {
        "total_dynamic_parameters": ident_report.total_parameters,
        "base_parameter_count": ident_report.base_count,
        "dependent_unidentifiable_count": ident_report.dependent_count,
        "unidentifiable_parameters": list(ident_report.unidentifiable_names),
        "observation_condition_number_full": ident_report.condition_number,
        "collinear_pairs": [
            {
                "param_a": a_name,
                "param_b": b_name,
                "abs_cosine_similarity": sim,
            }
            for _, a_name, _, b_name, sim in ident_report.collinear_pairs
        ],
        "base_parameter_tier_counts": {
            "strong_le_10pct": int(sum(t == "strong" for t in base_labels)),
            "moderate_10_to_25pct": int(sum(t == "moderate" for t in base_labels)),
            "weak_gt_25pct": int(sum(t == "weak" for t in base_labels)),
        },
        "friction_parameters": [
            {
                "name": fric_names[i],
                "value": float(friction_value[i]),
                "std": float(sdp_res.estimated_standard_deviation[base.num_base_params + i]),
                "rel_std_percent": float(fric_rsd[i]),
                "tier": fric_labels[i],
            }
            for i in range(len(fric_names))
        ],
    }
    (output_dir / "nero_identifiability_report.json").write_text(
        json.dumps(ident_json, indent=2),
        encoding="utf-8",
    )

    params_json = {
        "joint_names": list(NERO_ARM_JOINT_NAMES),
        "urdf_path": str(urdf_path),
        "identified_urdf": str(id_urdf_path),
        "identified_mujoco_xml": str(id_mjcf_path),
        "include_motor_dynamics": bool(include_motor_dynamics),
        "vel_source": str(vel_source),
        "cutoff_hz": float(cutoff_hz),
        "drive_gain_calibration_mode": str(gain_cal["mode"]),
        "sdk_effort_coefficients": NERO_SDK_EFFORT_COEFFICIENTS.tolist(),
        "effort_to_torque_scale": effort_scale.tolist(),
        "calibrated_kt_nm_per_a": np.asarray(gain_cal["calibrated_kt_nm_per_a"], dtype=float).tolist(),
        "j6_velocity_ratio": float(gain_cal["j6_velocity_ratio"]),
        "full_dynamic_parameters": full_value.tolist(),
        "nominal_dynamic_parameters": nominal_dynamic.tolist(),
        "base_parameters": base_value.tolist(),
        "friction_parameters": friction_value.tolist(),
        "friction_parameter_names": fric_names,
        "friction_config": {
            "tanh_scale": float(friction_tanh_scale),
            "asymmetric_coulomb": bool(asymmetric_coulomb),
            "include_offset": bool(eff_include_offset),
        },
    }
    (output_dir / "nero_identified_params.json").write_text(
        json.dumps(params_json, indent=2),
        encoding="utf-8",
    )

    np.savez(
        output_dir / "nero_dynamics_identification.npz",
        time=train_data["time"],
        q=train_data["q"],
        qd=train_data["qd"],
        qdd=train_data["qdd"],
        tau=train_data["tau"],
        tau_initial=tau_initial,
        tau_ols=tau_ols,
        tau_plain_sdp=tau_plain_sdp,
        tau_sdp=tau_sdp,
        full_dynamic_parameters=full_value,
        nominal_dynamic_parameters=nominal_dynamic,
        base_parameters=base_value,
        friction_parameters=friction_value,
    )

    plot_names = _save_diagnostic_plots(
        output_dir=output_dir,
        train_data=train_data,
        tau_initial=tau_initial,
        tau_ols=tau_ols,
        tau_sdp=tau_sdp,
    )

    summary = {
        "backend": "pinocchio+cvxpy",
        "solver": used_solver,
        "status": sdp_res.status,
        "success": bool(sdp_res.success),
        "use_wls": bool(use_wls),
        "vel_source": str(vel_source),
        "cutoff_hz": float(cutoff_hz),
        "drive_gain_calibration": {
            "mode": str(gain_cal["mode"]),
            "effort_to_torque_scale": effort_scale.tolist(),
            "calibrated_kt_nm_per_a": np.asarray(gain_cal["calibrated_kt_nm_per_a"], dtype=float).tolist(),
            "j6_velocity_ratio": float(gain_cal["j6_velocity_ratio"]),
        },
        "train_files": [str(p) for p in data_paths],
        "chosen_prior_regularization": chosen_prior_reg,
        "prior_reg_sweep": sweep_results,
        "mass_error_range": float(mass_error_range),
        "sample_rate_hz": float(train_data["sample_rate"]),
        "used_samples": int(train_data["time"].size),
        "base_parameters": int(base.num_base_params),
        "dependent_parameters": int(base.num_dep_params),
        "train_metrics": {
            "nominal_urdf": compute_fit_metrics(train_data["tau"], tau_initial),
            "ols": compute_fit_metrics(train_data["tau"], tau_ols),
            "plain_sdp": compute_fit_metrics(train_data["tau"], tau_plain_sdp),
            "wls_physical_sdp": compute_fit_metrics(train_data["tau"], tau_sdp),
        },
        "validation_metrics": validation_metrics,
        "validation_ros_effort_equivalent": validation_ros_effort,
        "physical_audit_all_consistent": all(a.is_physically_consistent for a in phys_audits),
        "link_physical_audits": [
            {
                "link": f"link{a.link_index}",
                "mass_kg": a.mass,
                "com_m": list(a.com),
                "principal_inertias": list(a.principal_inertias),
                "min_pseudo_inertia_eig": a.min_pseudo_inertia_eig,
                "triangle_inequality_margin": a.triangle_inequality_margin,
                "com_inside_stl_box": a.com_inside_box,
                "consistent": a.is_physically_consistent,
            }
            for a in phys_audits
        ],
        "plots": plot_names,
        "outputs": {
            "params_json": str(output_dir / "nero_identified_params.json"),
            "identified_urdf": str(id_urdf_path),
            "identified_mujoco_xml": str(id_mjcf_path),
            "identifiability_report": str(output_dir / "nero_identifiability_report.json"),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-npz", type=Path, nargs="+", required=True)
    parser.add_argument("--val-npz", type=Path, default=None)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_NERO_URDF)
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_NERO_MESH_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/nero_dynamics_identification"),
    )
    parser.add_argument("--cutoff-hz", type=float, default=8.0)
    parser.add_argument("--edge-trim-sec", type=float, default=0.25)
    parser.add_argument("--resample-hz", type=float, default=200.0)
    parser.add_argument("--max-samples", type=int, default=400)
    parser.add_argument("--diff-method", choices=["central", "fourier"], default="central")
    parser.add_argument("--vel-source", choices=["position_diff", "feedback"], default="feedback")
    parser.add_argument("--base-sample-count", type=int, default=800)
    parser.add_argument("--mass-error-range", type=float, default=0.25)
    parser.add_argument("--prior-reg", type=float, default=1e-2)
    parser.add_argument("--prior-reg-sweep", action="store_true", default=False)
    parser.add_argument("--no-wls", dest="use_wls", action="store_false", default=True)
    parser.add_argument("--friction-tanh-scale", type=float, default=0.05)
    parser.add_argument("--asymmetric-coulomb", action="store_true", default=False)
    parser.add_argument("--no-friction-offset", action="store_true", default=False)
    parser.add_argument("--include-motor-dynamics", action="store_true", default=False)
    parser.add_argument("--calibrate-drive-gains", choices=["none", "grouped"], default="none")
    parser.add_argument("--effort-scale", type=str, default=None, help="Comma-separated 7 floats overriding effort_to_torque_scale.")
    parser.add_argument("--solver", default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    explicit_scale = (
        [float(x) for x in args.effort_scale.split(",")]
        if args.effort_scale is not None
        else None
    )
    summary = run_identification_pipeline(
        data_npz=args.data_npz,
        val_npz=args.val_npz,
        urdf_path=args.urdf,
        mesh_dir=args.mesh_dir,
        output_dir=args.output_dir,
        cutoff_hz=args.cutoff_hz,
        edge_trim_sec=args.edge_trim_sec,
        resample_hz=args.resample_hz,
        max_samples=args.max_samples,
        diff_method=args.diff_method,
        vel_source=args.vel_source,
        base_sample_count=args.base_sample_count,
        mass_error_range=args.mass_error_range,
        prior_reg=args.prior_reg,
        prior_reg_sweep=args.prior_reg_sweep,
        use_wls=args.use_wls,
        friction_tanh_scale=args.friction_tanh_scale,
        asymmetric_coulomb=args.asymmetric_coulomb,
        include_offset=not args.no_friction_offset,
        include_motor_dynamics=args.include_motor_dynamics,
        calibrate_drive_gains=args.calibrate_drive_gains,
        explicit_effort_scale=explicit_scale,
        solver=args.solver,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
