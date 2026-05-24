"""Reference UR dataset helpers kept outside the generic core package."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from robot_calibration.data import CalibrationDataset
from robot_calibration.filtering import central_difference, lowpass_zero_phase


def load_ur_csv(
    path: str | Path,
    *,
    start_index: int | None = None,
    stop_index: int | None = None,
) -> CalibrationDataset:
    """Load a UR-style current-identification CSV without a header row."""

    csv_path = Path(path)
    data = np.loadtxt(csv_path, delimiter=",")
    data = np.atleast_2d(data)
    if data.shape[1] < 31:
        raise ValueError("UR CSV must contain at least 31 columns")

    start = 0 if start_index is None else start_index
    stop = data.shape[0] if stop_index is None else stop_index
    if start < 0 or stop > data.shape[0] or start >= stop:
        raise ValueError("invalid UR CSV crop range")
    window = data[start:stop]
    time = window[:, 0] - window[0, 0]

    return CalibrationDataset(
        time=time,
        positions=window[:, 1:7],
        velocities=window[:, 7:13],
        currents=window[:, 13:19],
        desired_currents=window[:, 19:25],
        desired_torques=window[:, 25:31],
        metadata={"source": str(csv_path), "format": "ur"},
    )


def preprocess_reference_ur10e_dataset(
    dataset: CalibrationDataset,
    *,
    velocity_normalized_cutoff: float = 0.15,
    current_normalized_cutoff: float = 0.2,
    acceleration_normalized_cutoff: float = 0.15,
    filter_order: int = 5,
) -> CalibrationDataset:
    """Match the reference UR10e notebook / MATLAB preprocessing workflow."""

    if dataset.velocities is None:
        raise ValueError("velocities are required")
    if dataset.currents is None:
        raise ValueError("currents are required")

    sample_rate = 1.0 / float(np.median(np.diff(dataset.time)))
    velocities = lowpass_zero_phase(
        dataset.velocities,
        sample_rate=sample_rate,
        normalized_cutoff=velocity_normalized_cutoff,
        order=filter_order,
        padtype=None,
    )
    accelerations = np.zeros_like(velocities)
    accelerations[1:-1] = central_difference(dataset.time, velocities)[1:-1]
    accelerations = lowpass_zero_phase(
        accelerations,
        sample_rate=sample_rate,
        normalized_cutoff=acceleration_normalized_cutoff,
        order=filter_order,
        padtype=None,
    )
    currents = lowpass_zero_phase(
        dataset.currents,
        sample_rate=sample_rate,
        normalized_cutoff=current_normalized_cutoff,
        order=filter_order,
        padtype=None,
    )

    return CalibrationDataset(
        time=dataset.time.copy(),
        positions=dataset.positions.copy(),
        velocities=velocities.copy(),
        accelerations=accelerations.copy(),
        torques=None if dataset.torques is None else dataset.torques.copy(),
        currents=currents.copy(),
        desired_currents=None
        if dataset.desired_currents is None
        else dataset.desired_currents.copy(),
        desired_torques=None
        if dataset.desired_torques is None
        else dataset.desired_torques.copy(),
        metadata={**dataset.metadata, "preprocess": "reference_ur10e"},
    )
