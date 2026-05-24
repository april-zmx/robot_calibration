"""Shared helpers for stacking dynamics observation matrices."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from robot_calibration.data import CalibrationDataset


def validate_regressor_output(
    regressor_output,
    *,
    n_joints: int,
    name: str = "regressor",
) -> NDArray[np.float64]:
    """Validate and normalize one per-sample regressor block."""

    matrix = np.asarray(regressor_output, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != n_joints:
        raise ValueError(f"{name} output must have one row per joint")
    return matrix


def build_dynamic_regressor_matrix(
    dataset: CalibrationDataset,
    regressor,
    *,
    base_projection: NDArray[np.float64] | None = None,
    friction_regressor=None,
) -> tuple[NDArray[np.float64], int]:
    """Stack per-sample dynamics regressors with optional projections / friction."""

    if dataset.velocities is None or dataset.accelerations is None:
        raise ValueError("velocities and accelerations are required")

    rows = []
    dynamic_width = None
    for q, qd, qdd in zip(dataset.positions, dataset.velocities, dataset.accelerations):
        yi = validate_regressor_output(regressor(q, qd, qdd), n_joints=dataset.n_joints)
        if base_projection is not None:
            yi = yi @ base_projection
        if dynamic_width is None:
            dynamic_width = yi.shape[1]
        if friction_regressor is not None:
            yi_friction = validate_regressor_output(
                friction_regressor(qd),
                n_joints=dataset.n_joints,
                name="friction_regressor",
            )
            yi = np.concatenate([yi, yi_friction], axis=1)
        rows.append(yi)

    if dynamic_width is None:
        raise ValueError("dataset must contain at least one sample")
    return np.vstack(rows), int(dynamic_width)
