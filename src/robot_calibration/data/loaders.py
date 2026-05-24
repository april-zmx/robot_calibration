"""Load calibration datasets from common file formats."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from robot_calibration.data.dataset import CalibrationDataset


def _column_stack(data: np.ndarray, columns: Sequence[str] | None) -> np.ndarray | None:
    if columns is None:
        return None
    missing = [column for column in columns if column not in data.dtype.names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    return np.column_stack([data[column] for column in columns])


def load_csv(
    path: str | Path,
    *,
    time_column: str = "time",
    position_columns: Sequence[str],
    velocity_columns: Sequence[str] | None = None,
    acceleration_columns: Sequence[str] | None = None,
    torque_columns: Sequence[str] | None = None,
    current_columns: Sequence[str] | None = None,
    desired_current_columns: Sequence[str] | None = None,
    desired_torque_columns: Sequence[str] | None = None,
) -> CalibrationDataset:
    """Load a calibration dataset from a headered CSV file."""

    csv_path = Path(path)
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    if data.dtype.names is None:
        raise ValueError("CSV file must contain a header row")
    if time_column not in data.dtype.names:
        raise ValueError(f"missing time column: {time_column}")

    return CalibrationDataset(
        time=np.atleast_1d(data[time_column]),
        positions=_column_stack(data, position_columns),
        velocities=_column_stack(data, velocity_columns),
        accelerations=_column_stack(data, acceleration_columns),
        torques=_column_stack(data, torque_columns),
        currents=_column_stack(data, current_columns),
        desired_currents=_column_stack(data, desired_current_columns),
        desired_torques=_column_stack(data, desired_torque_columns),
        metadata={"source": str(csv_path)},
    )
