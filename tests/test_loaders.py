import numpy as np

from robot_calibration.data.loaders import load_csv


def test_load_csv_with_generic_joint_columns(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "time,q1,q2,qd1,qd2,tau1,tau2\n"
        "0.0,1.0,2.0,0.1,0.2,3.0,4.0\n"
        "0.1,1.1,2.1,0.2,0.3,3.1,4.1\n",
        encoding="utf-8",
    )

    dataset = load_csv(
        csv_path,
        position_columns=["q1", "q2"],
        velocity_columns=["qd1", "qd2"],
        torque_columns=["tau1", "tau2"],
    )

    np.testing.assert_allclose(dataset.time, [0.0, 0.1])
    np.testing.assert_allclose(dataset.positions, [[1.0, 2.0], [1.1, 2.1]])
    np.testing.assert_allclose(dataset.velocities, [[0.1, 0.2], [0.2, 0.3]])
    np.testing.assert_allclose(dataset.torques, [[3.0, 4.0], [3.1, 4.1]])
