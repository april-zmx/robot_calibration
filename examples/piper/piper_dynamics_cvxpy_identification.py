"""Physically constrained CVXPY identification for Piper excitation data.

Usage:
    python examples/piper/piper_dynamics_cvxpy_identification.py

Optional:
    python examples/piper/piper_dynamics_cvxpy_identification.py \
        --data-dir examples/piper/piper_excitation_20260521_115001 \
        --urdf agx_arm_urdf/piper/urdf/piper_description.urdf \
        --output-dir outputs/piper_dynamics_identification \
        --solver auto
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import cvxpy as cp
import numpy as np

from robot_calibration.data import CalibrationDataset
from robot_calibration.dynamics import (
    PinocchioDynamicsModel,
    TorqueDrivenBaseDynamicsIdentifier,
)
from robot_calibration.filtering import central_difference, lowpass_zero_phase


PARAMETER_NAMES = [
    "m",
    "hx",
    "hy",
    "hz",
    "Ixx",
    "Ixy",
    "Iyy",
    "Ixz",
    "Iyz",
    "Izz",
]

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
REPO_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_DATA_DIR = SCRIPT_DIR / "piper_excitation_20260521_115001"
DEFAULT_URDF = REPO_ROOT / "agx_arm_urdf/piper/urdf/piper_description.urdf"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs/piper_dynamics_identification"


def build_dataset(collection_path: Path, cutoff_hz: float, edge_trim_sec: float) -> dict[str, np.ndarray]:
    data = np.load(collection_path, allow_pickle=True)
    time = data["left_feedback_time"].astype(float)
    q = data["left_feedback_position"][:, :6].astype(float)
    qd = data["left_feedback_velocity"][:, :6].astype(float)
    tau = data["left_feedback_effort"][:, :6].astype(float)

    command_time = data["left_command_time"].astype(float)
    command_phase = data["left_command_phase"].astype(int)
    trajectory_time = command_time[command_phase == 1]
    start = float(trajectory_time[0] + edge_trim_sec)
    stop = float(trajectory_time[-1] - edge_trim_sec)
    mask = (time >= start) & (time <= stop)

    time = time[mask]
    time = time - time[0]
    sample_rate = 1.0 / float(np.median(np.diff(time)))
    q = q[mask]
    qd_raw = qd[mask]
    tau_raw = tau[mask]
    qd = lowpass_zero_phase(
        qd_raw,
        sample_rate=sample_rate,
        cutoff_hz=cutoff_hz,
        order=4,
    )
    qdd_pre_filter = central_difference(time, qd)
    qdd = lowpass_zero_phase(
        qdd_pre_filter,
        sample_rate=sample_rate,
        cutoff_hz=cutoff_hz,
        order=4,
    )
    tau = lowpass_zero_phase(
        tau_raw,
        sample_rate=sample_rate,
        cutoff_hz=cutoff_hz,
        order=4,
    )
    return {
        "time": time,
        "q": q,
        "qd_raw": qd_raw,
        "qd": qd,
        "qdd_pre_filter": qdd_pre_filter,
        "qdd": qdd,
        "tau_raw": tau_raw,
        "tau": tau,
        "sample_rate": np.array(sample_rate),
    }


def limit_sample_count(
    dataset: dict[str, np.ndarray],
    max_samples: int,
) -> dict[str, np.ndarray]:
    """Keep an evenly spaced subset of time-aligned samples for example-scale runs."""

    if max_samples <= 0:
        return dataset
    n_samples = int(dataset["time"].size)
    if n_samples <= max_samples:
        return dataset

    indices = np.linspace(0, n_samples - 1, num=max_samples, dtype=int)
    indices = np.unique(indices)
    limited: dict[str, np.ndarray] = {}
    for name, values in dataset.items():
        if values.ndim >= 1 and values.shape[0] == n_samples:
            limited[name] = values[indices]
        else:
            limited[name] = values
    if limited["time"].size > 1:
        sample_rate = 1.0 / float(np.median(np.diff(limited["time"])))
    else:
        sample_rate = float(dataset["sample_rate"])
    limited["sample_rate"] = np.array(sample_rate)
    return limited


def resolve_solver_candidates(solver: str) -> list[str]:
    """Expand example-friendly solver aliases into an ordered fallback list."""

    if solver.lower() == "auto":
        return ["CLARABEL", "SCS"]
    return [solver]


def metrics(measured: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    residual = measured - predicted
    rmse = np.sqrt(np.mean(residual**2, axis=0))
    centered = measured - measured.mean(axis=0)
    fit = 100.0 * (1.0 - np.linalg.norm(residual, axis=0) / np.linalg.norm(centered, axis=0))
    return {
        "rmse_per_joint": rmse.tolist(),
        "fit_percent_per_joint": fit.tolist(),
        "overall_rmse": float(np.sqrt(np.mean(residual**2))),
        "overall_relative_rmse": float(
            np.sqrt(np.mean(residual**2)) / np.sqrt(np.mean(centered**2))
        ),
    }


def write_parameters(path: Path, full: np.ndarray, friction: np.ndarray) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "joint", "parameter", "value"])
        for joint in range(6):
            block = full[joint * 10 : joint * 10 + 10]
            for name, value in zip(PARAMETER_NAMES, block):
                writer.writerow(["rigid_body", joint + 1, name, value])
        for joint in range(6):
            block = friction[joint * 3 : joint * 3 + 3]
            for name, value in zip(["viscous", "coulomb", "offset"], block):
                writer.writerow(["friction", joint + 1, name, value])


def write_comparison(path: Path, nominal: np.ndarray, full: np.ndarray, friction: np.ndarray) -> None:
    identified = np.concatenate([full, friction])
    before = np.concatenate([nominal, np.zeros(18)])
    names = PARAMETER_NAMES * 6 + ["viscous", "coulomb", "offset"] * 6
    groups = ["rigid_body"] * 60 + ["friction"] * 18
    joints = [joint for joint in range(1, 7) for _ in range(10)]
    joints += [joint for joint in range(1, 7) for _ in range(3)]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "joint", "parameter", "before_urdf", "after_cvxpy", "delta"])
        for group, joint, name, old, new in zip(groups, joints, names, before, identified):
            writer.writerow([group, joint, name, old, new, new - old])


def save_torque_plots(
    output_dir: Path,
    time: np.ndarray,
    measured: np.ndarray,
    initial: np.ndarray,
    predicted: np.ndarray,
) -> list[str]:
    matplotlib_config = output_dir / ".matplotlib"
    matplotlib_config.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid")
    figure_path = output_dir / "piper_torque_cvxpy_physical.png"
    residual_path = output_dir / "piper_torque_residual_cvxpy_physical.png"
    rmse_path = output_dir / "piper_torque_rmse_cvxpy_physical.png"

    fig, axes = plt.subplots(6, 1, figsize=(14, 15), sharex=True, layout="constrained")
    for joint, ax in enumerate(axes, start=1):
        ax.plot(
            time,
            measured[:, joint - 1],
            color="black",
            linewidth=1.1,
            label="Measured" if joint == 1 else None,
        )
        ax.plot(
            time,
            initial[:, joint - 1],
            color="#d55e00",
            linewidth=0.9,
            alpha=0.9,
            label="Initial URDF + zero friction" if joint == 1 else None,
        )
        ax.plot(
            time,
            predicted[:, joint - 1],
            color="#0072b2",
            linewidth=1.0,
            label="CVXPY physical" if joint == 1 else None,
        )
        ax.set_ylabel(f"J{joint}\nNm")
        ax.margins(x=0)
    axes[0].legend(loc="upper right", frameon=True)
    axes[-1].set_xlabel("Time in trajectory window (s)")
    fig.suptitle("Piper Torque Prediction: CVXPY Physical Constraints", fontsize=14)
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    initial_residual = measured - initial
    residual = measured - predicted
    fig, axes = plt.subplots(6, 1, figsize=(14, 15), sharex=True, layout="constrained")
    for joint, ax in enumerate(axes, start=1):
        ax.axhline(0.0, color="0.65", linewidth=0.8)
        ax.plot(
            time,
            initial_residual[:, joint - 1],
            color="#d55e00",
            linewidth=0.9,
            alpha=0.9,
            label="Measured - initial" if joint == 1 else None,
        )
        ax.plot(
            time,
            residual[:, joint - 1],
            color="#0072b2",
            linewidth=1.0,
            label="Measured - CVXPY physical" if joint == 1 else None,
        )
        ax.set_ylabel(f"J{joint}\nNm")
        ax.margins(x=0)
    axes[0].legend(loc="upper right", frameon=True)
    axes[-1].set_xlabel("Time in trajectory window (s)")
    fig.suptitle("Piper Torque Residuals: CVXPY Physical Constraints", fontsize=14)
    fig.savefig(residual_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    initial_rmse = np.sqrt(np.mean(initial_residual**2, axis=0))
    rmse = np.sqrt(np.mean(residual**2, axis=0))
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    x = np.arange(6)
    width = 0.36
    ax.bar(x - width / 2, initial_rmse, width, color="#d55e00", label="Initial")
    ax.bar(x + width / 2, rmse, width, color="#0072b2", label="CVXPY physical")
    ax.set_xticks(np.arange(6), [f"J{joint}" for joint in range(1, 7)])
    ax.set_ylabel("RMSE (Nm)")
    ax.set_title("Torque Prediction RMSE by Joint")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.35)
    fig.savefig(rmse_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return [figure_path.name, residual_path.name, rmse_path.name]


def save_filter_comparison_plots(
    *,
    output_dir: Path,
    time: np.ndarray,
    qd_raw: np.ndarray,
    qd_filtered: np.ndarray,
    qdd_pre_filter: np.ndarray,
    qdd_filtered: np.ndarray,
    tau_raw: np.ndarray,
    tau_filtered: np.ndarray,
) -> list[str]:
    matplotlib_config = output_dir / ".matplotlib"
    matplotlib_config.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid")
    plot_specs = [
        (
            qd_raw,
            qd_filtered,
            "Velocity",
            "qd [rad/s]",
            output_dir / "piper_velocity_filter_comparison.png",
        ),
        (
            qdd_pre_filter,
            qdd_filtered,
            "Acceleration",
            "qdd [rad/s^2]",
            output_dir / "piper_acceleration_filter_comparison.png",
        ),
        (
            tau_raw,
            tau_filtered,
            "Torque",
            "tau [Nm]",
            output_dir / "piper_torque_filter_comparison.png",
        ),
    ]
    output_names: list[str] = []
    for raw, filtered, title, ylabel, path in plot_specs:
        fig, axes = plt.subplots(6, 1, figsize=(14, 15), sharex=True, layout="constrained")
        for joint, ax in enumerate(axes, start=1):
            ax.plot(
                time,
                raw[:, joint - 1],
                color="#7f7f7f",
                linewidth=0.9,
                alpha=0.9,
                label="Before filter" if joint == 1 else None,
            )
            ax.plot(
                time,
                filtered[:, joint - 1],
                color="#0072b2",
                linewidth=1.0,
                label="After filter" if joint == 1 else None,
            )
            ax.set_ylabel(f"J{joint}\n{ylabel}")
            ax.margins(x=0)
        axes[0].legend(loc="upper right", frameon=True)
        axes[-1].set_xlabel("Time in trajectory window (s)")
        fig.suptitle(f"Piper {title}: Before vs After Filtering", fontsize=14)
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        output_names.append(path.name)
    return output_names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=DEFAULT_URDF,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cutoff-hz", type=float, default=8.0)
    parser.add_argument("--edge-trim-sec", type=float, default=0.25)
    parser.add_argument("--base-sample-count", type=int, default=1000)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=240,
        help="Evenly keep at most this many filtered samples. Use 0 to keep all samples.",
    )
    parser.add_argument("--mass-error-range", type=float, default=0.25)
    parser.add_argument(
        "--solver",
        default="auto",
        help="CVXPY solver name, or 'auto' to try CLARABEL then SCS.",
    )
    parser.add_argument(
        "--freeze-full-parameter-indices",
        type=int,
        nargs="*",
        default=(),
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset(
        args.data_dir / "piper_excitation_collection.npz",
        args.cutoff_hz,
        args.edge_trim_sec,
    )
    dataset = limit_sample_count(dataset, args.max_samples)
    dynamics = PinocchioDynamicsModel.from_urdf(args.urdf, model_only=True)
    base = dynamics.extract_base_parameters(
        args.base_sample_count,
        rng=np.random.default_rng(0),
    )
    calibration_dataset = CalibrationDataset(
        dataset["time"],
        dataset["q"],
        velocities=dataset["qd"],
        accelerations=dataset["qdd"],
        torques=dataset["tau"],
    )
    identifier = TorqueDrivenBaseDynamicsIdentifier(dynamics, base)
    solver_errors: list[str] = []
    result = None
    used_solver = None
    for solver_name in resolve_solver_candidates(args.solver):
        try:
            candidate = identifier.identify(
                calibration_dataset,
                method="sdp",
                solver=solver_name,
                mass_error_range=args.mass_error_range,
                freeze_full_parameter_indices=args.freeze_full_parameter_indices,
            )
        except (cp.SolverError, RuntimeError) as exc:
            solver_errors.append(f"{solver_name}: {exc}")
            continue
        if candidate.success:
            result = candidate
            used_solver = solver_name
            break
        solver_errors.append(f"{solver_name}: status={candidate.status}")
    if result is None or used_solver is None:
        raise RuntimeError(
            "cvxpy identification failed for all candidate solvers: "
            + "; ".join(solver_errors)
        )

    nominal_dynamic = dynamics.dynamic_parameter_vector()
    if result.full_parameters is None:
        raise RuntimeError("sdp identification did not return full dynamic parameters")
    base_value = np.asarray(result.base_parameters, dtype=float).reshape(-1)
    full_value = np.asarray(result.full_parameters, dtype=float).reshape(-1)
    friction_value = np.asarray(result.friction_parameters, dtype=float).reshape(-1)
    sorted_full_value = base.mapping.sort_parameters(full_value)
    dep_value = sorted_full_value[base.mapping.rank :]
    predicted = np.asarray(result.predicted_torque, dtype=float).reshape((-1, 6))
    measured = dataset["tau"]
    nominal_base = base.mapping.base_parameter_vector(nominal_dynamic)
    nominal_identified = np.concatenate([nominal_base, np.zeros(18)])
    initial_predicted = (result.observation_matrix @ nominal_identified).reshape((-1, 6))

    write_parameters(
        args.output_dir / "piper_dynamics_parameters_cvxpy.csv",
        full_value,
        friction_value,
    )
    write_comparison(
        args.output_dir / "piper_dynamics_parameter_comparison_cvxpy.csv",
        nominal_dynamic,
        full_value,
        friction_value,
    )
    prediction_table = np.column_stack(
        [dataset["time"], measured, initial_predicted, predicted]
    )
    header = (
        ["time"]
        + [f"tau_measured_j{i}" for i in range(1, 7)]
        + [f"tau_initial_j{i}" for i in range(1, 7)]
        + [f"tau_cvxpy_j{i}" for i in range(1, 7)]
    )
    np.savetxt(
        args.output_dir / "piper_torque_prediction_cvxpy.csv",
        prediction_table,
        delimiter=",",
        header=",".join(header),
        comments="",
    )
    np.savez(
        args.output_dir / "piper_dynamics_identification_cvxpy.npz",
        base_parameters=base_value,
        dependent_parameters=dep_value,
        full_dynamic_parameters=full_value,
        friction_parameters=friction_value,
        observation_matrix=result.observation_matrix,
        measured_torque=result.measured_torque,
        predicted_torque=result.predicted_torque,
        q=dataset["q"],
        qd=dataset["qd"],
        qd_raw=dataset["qd_raw"],
        qd_filtered=dataset["qd"],
        qdd_pre_filter=dataset["qdd_pre_filter"],
        qdd=dataset["qdd"],
        qdd_filtered=dataset["qdd"],
        tau_raw=dataset["tau_raw"],
        tau=dataset["tau"],
        tau_filtered=dataset["tau"],
        time=dataset["time"],
    )
    filter_plot_outputs = save_filter_comparison_plots(
        output_dir=args.output_dir,
        time=dataset["time"],
        qd_raw=dataset["qd_raw"],
        qd_filtered=dataset["qd"],
        qdd_pre_filter=dataset["qdd_pre_filter"],
        qdd_filtered=dataset["qdd"],
        tau_raw=dataset["tau_raw"],
        tau_filtered=dataset["tau"],
    )
    plot_outputs = save_torque_plots(
        args.output_dir,
        dataset["time"],
        measured,
        initial_predicted,
        predicted,
    )
    summary = {
        "backend": "pinocchio+cvxpy",
        "solver": used_solver,
        "solver_request": args.solver,
        "status": result.status,
        "success": result.success,
        "objective_value": float(result.objective_value),
        "mass_error_range": args.mass_error_range,
        "freeze_full_parameter_indices": list(args.freeze_full_parameter_indices),
        "sample_rate_hz": float(dataset["sample_rate"]),
        "used_samples": int(dataset["time"].size),
        "base_parameters": int(base.num_base_params),
        "dependent_parameters": int(base.num_dep_params),
        "observation_shape": list(result.observation_matrix.shape),
        "initial_urdf_zero_friction_metrics": metrics(measured, initial_predicted),
        "metrics": metrics(measured, predicted),
        "outputs": [
            "piper_dynamics_parameters_cvxpy.csv",
            "piper_dynamics_parameter_comparison_cvxpy.csv",
            "piper_torque_prediction_cvxpy.csv",
            "piper_dynamics_identification_cvxpy.npz",
            *filter_plot_outputs,
            *plot_outputs,
        ],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
