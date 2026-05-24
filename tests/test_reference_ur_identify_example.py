import importlib.util
from pathlib import Path
import sys

import numpy as np

from robot_calibration.filtering import central_difference


def load_example_module():
    path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "reference_ur"
        / "identify_ur_current.py"
    )
    spec = importlib.util.spec_from_file_location("identify_ur_current", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_reference_ur_identification_example_supports_acceleration_diagonal_regressor(tmp_path):
    module = load_example_module()
    csv_path = tmp_path / "ur.csv"
    q = np.array(
        [
            [0.0, 0.1],
            [0.2, -0.1],
            [0.4, 0.3],
            [0.6, -0.2],
            [0.8, 0.5],
            [1.0, -0.4],
            [1.2, 0.7],
            [1.4, -0.6],
        ]
    )
    qd = np.array(
        [
            [0.5, -0.7],
            [-0.8, 0.4],
            [1.2, -1.1],
            [-1.5, 0.9],
            [1.7, -1.3],
            [-2.0, 1.5],
            [2.2, -1.7],
            [-2.4, 1.9],
        ]
    )
    qd_full = np.column_stack([qd, np.zeros((q.shape[0], 4))])
    qdd_full = central_difference(np.arange(q.shape[0], dtype=float), qd_full)
    dynamic_parameters = np.array([1.5, -2.0, 0.0, 0.0, 0.0, 0.0])
    currents = (qdd_full * dynamic_parameters) / np.array([10.0, 20.0, 1.0, 1.0, 1.0, 1.0])
    desired = np.zeros_like(currents)
    rows = np.column_stack(
        [
            np.arange(q.shape[0], dtype=float),
            np.column_stack([q, np.zeros((q.shape[0], 4))]),
            qd_full,
            currents,
            desired,
            desired,
        ]
    )
    np.savetxt(csv_path, rows, delimiter=",")

    exit_code = module.main(
        [
            str(csv_path),
            "--drive-gains",
            "10,20,1,1,1,1",
            "--regressor",
            "acceleration-diagonal",
            "--no-filter",
            "--no-friction",
        ]
    )

    assert exit_code == 0
