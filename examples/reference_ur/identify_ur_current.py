"""Reference UR current-driven identification workflow."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.reference_ur.common import load_ur_csv
from robot_calibration.cli.helpers import (
    format_vector,
    parse_float_list,
    parse_int_list,
)
from robot_calibration.data import CalibrationDataset
from robot_calibration.dynamics import (
    build_pinocchio_regressor_from_urdf,
    identify_current_driven_dynamics,
)
from robot_calibration.filtering import central_difference, preprocess_dataset
from robot_calibration.metrics import rmse


def acceleration_diagonal_regressor(_q, _qd, qdd):
    """Simple joint-wise inertia regressor useful for smoke tests."""

    return np.diag(np.asarray(qdd, dtype=float))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Path to a UR-style no-header CSV file.")
    parser.add_argument(
        "--drive-gains",
        type=parse_float_list,
        required=True,
        help="Comma-separated current-to-torque gains, one per joint.",
    )
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--stop-index", type=int, default=None)
    parser.add_argument(
        "--regressor",
        choices=["acceleration-diagonal", "pinocchio"],
        default="acceleration-diagonal",
        help="Regressor backend to use.",
    )
    parser.add_argument(
        "--urdf",
        default=None,
        help="URDF path for the Pinocchio regressor backend.",
    )
    parser.add_argument(
        "--include-motor-dynamics",
        action="store_true",
        help="Append one reflected motor inertia column per joint.",
    )
    parser.add_argument(
        "--link-parameter-count",
        type=int,
        default=10,
        help="Number of rigid-body dynamic parameters per joint link.",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Skip low-pass filtering and estimate acceleration by central difference.",
    )
    parser.add_argument(
        "--no-friction",
        action="store_true",
        help="Do not append the linear friction regressor.",
    )
    parser.add_argument(
        "--method",
        choices=["ols", "bounded", "cvxpy"],
        default="ols",
        help="Identification method.",
    )
    parser.add_argument(
        "--nonnegative-indices",
        type=parse_int_list,
        default=None,
        help="Comma-separated parameter indices constrained to be nonnegative.",
    )
    parser.add_argument(
        "--physical-consistency",
        action="store_true",
        help="Add Pinocchio-style pseudo-inertia PSD constraints for CVXPY.",
    )
    parser.add_argument("--velocity-cutoff", type=float, default=2.0)
    parser.add_argument("--current-cutoff", type=float, default=2.0)
    parser.add_argument("--acceleration-cutoff", type=float, default=2.0)
    return parser


def _build_dataset(args: argparse.Namespace) -> CalibrationDataset:
    dataset = load_ur_csv(
        args.csv,
        start_index=args.start_index,
        stop_index=args.stop_index,
    )
    if not args.no_filter:
        return preprocess_dataset(
            dataset,
            velocity_cutoff_hz=args.velocity_cutoff,
            current_cutoff_hz=args.current_cutoff,
            acceleration_cutoff_hz=args.acceleration_cutoff,
        )
    if dataset.accelerations is not None:
        return dataset
    return CalibrationDataset(
        time=dataset.time,
        positions=dataset.positions,
        velocities=dataset.velocities,
        accelerations=central_difference(dataset.time, dataset.velocities),
        currents=dataset.currents,
        desired_currents=dataset.desired_currents,
        desired_torques=dataset.desired_torques,
        metadata=dataset.metadata,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.regressor == "acceleration-diagonal":
        regressor = acceleration_diagonal_regressor
    elif args.regressor == "pinocchio":
        if args.urdf is None:
            parser.error("--urdf is required when --regressor pinocchio")
        regressor = build_pinocchio_regressor_from_urdf(
            args.urdf,
            include_motor_dynamics=args.include_motor_dynamics,
            link_parameter_count=args.link_parameter_count,
        )
    else:
        parser.error(f"unsupported regressor: {args.regressor}")

    dataset = _build_dataset(args)
    result = identify_current_driven_dynamics(
        dataset,
        regressor,
        drive_gains=args.drive_gains,
        include_friction=not args.no_friction,
        method=args.method,
        nonnegative_indices=args.nonnegative_indices,
        physical_consistency=args.physical_consistency,
        physical_block_width=args.link_parameter_count
        + (1 if args.include_motor_dynamics else 0),
        physical_has_motor_inertia=args.include_motor_dynamics,
    )
    print(
        f"ur current identification residual rmse: "
        f"{rmse(result.measured_torque, result.predicted_torque):.6g}"
    )
    print("estimated dynamic parameters:", format_vector(result.dynamic_parameters))
    if result.friction_parameters is not None:
        print(
            "estimated friction parameters:",
            format_vector(result.friction_parameters),
        )
    print(f"observation matrix shape: {result.observation_matrix.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
