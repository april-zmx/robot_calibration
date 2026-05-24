"""Parser construction for the generic calibration CLI."""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level generic calibration parser."""

    parser = argparse.ArgumentParser(
        prog="robot-calib",
        description="Robot kinematics and dynamics calibration utilities.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the package version and exit.",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser(
        "kinematics-demo",
        help="Run a synthetic 2R DH calibration demo.",
    )
    subparsers.add_parser(
        "dynamics-demo",
        help="Run a synthetic OLS dynamics identification demo.",
    )
    subparsers.add_parser(
        "current-dynamics-demo",
        help="Run a synthetic current-driven dynamics identification demo.",
    )
    return parser
