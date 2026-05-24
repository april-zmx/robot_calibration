"""Shared CLI parsing and formatting helpers."""

from __future__ import annotations

import argparse

import numpy as np


def parse_float_list(value: str) -> np.ndarray:
    """Parse comma-separated floats from a CLI argument."""

    try:
        parsed = np.array([float(item) for item in value.split(",")], dtype=float)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated floats") from exc
    if parsed.size == 0:
        raise argparse.ArgumentTypeError("expected at least one float")
    return parsed


def parse_int_list(value: str) -> list[int]:
    """Parse comma-separated integers from a CLI argument."""

    if value.strip() == "":
        return []
    try:
        return [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc


def format_vector(values: np.ndarray, *, zero_tolerance: float = 1e-12) -> str:
    """Format a vector with tiny values rounded to zero for display."""

    clean = np.asarray(values, dtype=float).copy()
    clean[np.abs(clean) < zero_tolerance] = 0.0
    return " ".join(f"{value:.6g}" for value in clean)
