"""Command-line entry point for generic calibration demos."""

from __future__ import annotations

from robot_calibration.cli.demos import (
    run_current_dynamics_demo,
    run_dynamics_demo,
    run_kinematics_demo,
)
from robot_calibration.cli.parser import build_parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch top-level generic demo commands."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        from robot_calibration import __version__

        print(__version__)
        return 0
    if args.command == "kinematics-demo":
        return run_kinematics_demo()
    if args.command == "dynamics-demo":
        return run_dynamics_demo()
    if args.command == "current-dynamics-demo":
        return run_current_dynamics_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
