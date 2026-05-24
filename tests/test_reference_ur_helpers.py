import numpy as np

from examples.reference_ur.common import (
    load_ur_csv,
    preprocess_reference_ur10e_dataset,
)
from robot_calibration.data import CalibrationDataset


def test_reference_ur_load_ur_csv_parses_reference_column_layout(tmp_path):
    csv_path = tmp_path / "ur.csv"
    rows = []
    for sample in range(3):
        time = 10.0 + 0.1 * sample
        q = np.arange(1, 7, dtype=float) + sample
        qd = 10.0 + q
        currents = 20.0 + q
        desired_currents = 30.0 + q
        desired_torques = 40.0 + q
        rows.append(np.concatenate([[time], q, qd, currents, desired_currents, desired_torques]))
    np.savetxt(csv_path, np.vstack(rows), delimiter=",")

    dataset = load_ur_csv(csv_path, start_index=1, stop_index=3)

    np.testing.assert_allclose(dataset.time, [0.0, 0.1])
    np.testing.assert_allclose(dataset.positions[0], [2, 3, 4, 5, 6, 7])
    np.testing.assert_allclose(dataset.velocities[0], [12, 13, 14, 15, 16, 17])
    np.testing.assert_allclose(dataset.currents[0], [22, 23, 24, 25, 26, 27])
    np.testing.assert_allclose(dataset.desired_currents[0], [32, 33, 34, 35, 36, 37])
    np.testing.assert_allclose(dataset.desired_torques[0], [42, 43, 44, 45, 46, 47])
    assert dataset.metadata["format"] == "ur"


def test_reference_ur_preprocessing_matches_notebook_filtering():
    time = np.linspace(0.0, 2.0, 200)
    velocities = np.column_stack([np.sin(time), np.cos(0.5 * time)])
    currents = np.column_stack([np.sin(2.0 * time), np.cos(1.5 * time)])
    dataset = CalibrationDataset(
        time=time,
        positions=np.zeros((time.size, 2)),
        velocities=velocities,
        currents=currents,
        desired_currents=currents + 1.0,
        desired_torques=currents + 2.0,
    )

    processed = preprocess_reference_ur10e_dataset(dataset)

    assert processed.n_samples == dataset.n_samples
    assert processed.n_joints == dataset.n_joints
    assert processed.accelerations is not None
    np.testing.assert_allclose(processed.desired_currents, dataset.desired_currents)
    np.testing.assert_allclose(processed.desired_torques, dataset.desired_torques)
