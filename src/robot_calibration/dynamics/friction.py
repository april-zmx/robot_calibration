"""Friction models and regressors."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def linear_friction_regressor(velocities: ArrayLike) -> NDArray[np.float64]:
    """Return block-diagonal rows for Fv * qd + Fc * sign(qd) + F0."""

    qd = np.asarray(velocities, dtype=float)
    if qd.ndim != 1:
        raise ValueError("velocities must be a 1D array")
    n_joints = qd.shape[0]
    regressor = np.zeros((n_joints, 3 * n_joints), dtype=float)
    for joint in range(n_joints):
        start = 3 * joint
        regressor[joint, start : start + 3] = [
            qd[joint],
            np.sign(qd[joint]),
            1.0,
        ]
    return regressor


def smooth_friction_regressor(
    velocities: ArrayLike,
    *,
    tanh_scale: float = 0.05,
    asymmetric_coulomb: bool = False,
    include_offset: bool = True,
) -> NDArray[np.float64]:
    """Return block-diagonal smooth friction regressor using ``tanh(qd / tanh_scale)``.

    When ``asymmetric_coulomb=False``, each joint contributes ``[qd, tanh(qd/s), (1.0)]``.
    When ``asymmetric_coulomb=True``, each joint contributes
    ``[qd, max(tanh(qd/s), 0), min(tanh(qd/s), 0), (1.0)]`` so positive and negative
    Coulomb friction amplitudes ``Fc+ >= 0`` and ``Fc- >= 0`` remain nonnegative.
    """

    if tanh_scale <= 0.0:
        raise ValueError("tanh_scale must be positive")
    qd = np.asarray(velocities, dtype=float)
    if qd.ndim != 1:
        raise ValueError("velocities must be a 1D array")
    n_joints = qd.shape[0]
    width = (4 if asymmetric_coulomb else 3) - (0 if include_offset else 1)
    regressor = np.zeros((n_joints, width * n_joints), dtype=float)
    smooth_sign = np.tanh(qd / float(tanh_scale))
    for joint in range(n_joints):
        start = width * joint
        if asymmetric_coulomb:
            row = [qd[joint], max(smooth_sign[joint], 0.0), min(smooth_sign[joint], 0.0)]
        else:
            row = [qd[joint], smooth_sign[joint]]
        if include_offset:
            row.append(1.0)
        regressor[joint, start : start + width] = row
    return regressor


def friction_parameter_names(
    n_joints: int,
    *,
    asymmetric_coulomb: bool = False,
    include_offset: bool = True,
) -> list[str]:
    """Return ordered friction parameter names matching ``smooth_friction_regressor``."""

    if n_joints <= 0:
        raise ValueError("n_joints must be positive")
    base = ["viscous", "coulomb_pos", "coulomb_neg"] if asymmetric_coulomb else ["viscous", "coulomb"]
    if include_offset:
        base.append("offset")
    return [f"j{joint + 1}_{name}" for joint in range(n_joints) for name in base]


def friction_nonnegative_indices(
    n_joints: int,
    *,
    asymmetric_coulomb: bool = False,
    include_offset: bool = True,
) -> list[int]:
    """Return indices of friction parameters constrained to be nonnegative."""

    if n_joints <= 0:
        raise ValueError("n_joints must be positive")
    width = (4 if asymmetric_coulomb else 3) - (0 if include_offset else 1)
    nonneg_offsets = (0, 1, 2) if asymmetric_coulomb else (0, 1)
    indices: list[int] = []
    for joint in range(n_joints):
        start = width * joint
        for offset in nonneg_offsets:
            indices.append(start + offset)
    return indices
