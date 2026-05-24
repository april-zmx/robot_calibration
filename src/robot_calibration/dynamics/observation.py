"""Observation matrix assembly for dynamic identification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from robot_calibration.data import CalibrationDataset
from robot_calibration.dynamics.observation_builders import build_dynamic_regressor_matrix


class Regressor(Protocol):
    """Maps a single sample state to an inverse-dynamics regressor."""

    def __call__(
        self,
        q: NDArray[np.float64],
        qd: NDArray[np.float64],
        qdd: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        ...


@dataclass(frozen=True)
class ObservationMatrix:
    matrix: NDArray[np.float64]
    torque: NDArray[np.float64]


def assemble_observation_matrix(
    dataset: CalibrationDataset,
    regressor: Regressor,
) -> ObservationMatrix:
    """Stack per-sample regressors and measured torques."""

    if dataset.velocities is None or dataset.accelerations is None:
        raise ValueError("velocities and accelerations are required")
    if dataset.torques is None:
        raise ValueError("torques are required")

    matrix, _ = build_dynamic_regressor_matrix(dataset, regressor)
    return ObservationMatrix(
        matrix=matrix,
        torque=np.asarray(dataset.torques, dtype=float).reshape(-1),
    )
