"""Generic CLI demo commands for the calibration library."""

from __future__ import annotations

import numpy as np

from robot_calibration.data import CalibrationDataset
from robot_calibration.dynamics import (
    identify_current_driven_dynamics,
    identify_ols,
    linear_friction_regressor,
    predict_torque,
)
from robot_calibration.kinematics import (
    DHParameter,
    calibrate_dh_offsets,
    forward_kinematics,
)
from robot_calibration.metrics import rmse

from robot_calibration.cli.helpers import format_vector


def run_kinematics_demo() -> int:
    """Run a synthetic 2R kinematics calibration demo."""

    true_params = [
        DHParameter(a=1.1, alpha=0.0, d=0.0, theta=0.0),
        DHParameter(a=0.7, alpha=0.0, d=0.0, theta=0.0),
    ]
    initial_params = [
        DHParameter(a=1.0, alpha=0.0, d=0.0, theta=0.0),
        DHParameter(a=0.6, alpha=0.0, d=0.0, theta=0.0),
    ]
    joint_positions = np.array(
        [
            [0.0, 0.0],
            [np.pi / 4.0, -np.pi / 6.0],
            [np.pi / 2.0, -np.pi / 4.0],
            [-np.pi / 3.0, np.pi / 5.0],
        ]
    )
    observations = np.array(
        [forward_kinematics(true_params, q)[:3, 3] for q in joint_positions]
    )
    result = calibrate_dh_offsets(
        initial_params,
        joint_positions,
        observations,
        estimate=("a",),
    )
    print(f"kinematics residual rmse: {rmse(result.residuals, 0.0):.6g}")
    print(
        "estimated link lengths:",
        format_vector(np.array([row.a for row in result.parameters])),
    )
    return 0 if result.success else 1


def run_dynamics_demo() -> int:
    """Run a synthetic OLS dynamics identification demo."""

    matrix = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, -1.0],
        ],
        dtype=float,
    )
    true_parameters = np.array([2.0, -3.0])
    torque = matrix @ true_parameters
    result = identify_ols(matrix, torque)
    predicted = predict_torque(matrix, result.parameters)
    print(f"dynamics residual rmse: {rmse(torque, predicted):.6g}")
    print("estimated parameters:", format_vector(result.parameters))
    return 0


def run_current_dynamics_demo() -> int:
    """Run a synthetic current-driven dynamics identification demo."""

    q = np.array(
        [
            [0.0, 0.1],
            [0.2, -0.1],
            [0.4, 0.3],
            [0.6, -0.2],
            [0.8, 0.5],
            [1.0, -0.4],
        ],
        dtype=float,
    )
    qd = np.array(
        [
            [0.5, -0.7],
            [-0.8, 0.4],
            [1.2, -1.1],
            [-1.5, 0.9],
            [1.7, -1.3],
            [-2.0, 1.5],
        ],
        dtype=float,
    )
    qdd = np.array(
        [
            [1.0, 0.2],
            [1.5, -0.3],
            [2.0, 0.5],
            [2.5, -0.7],
            [3.0, 0.9],
            [3.5, -1.1],
        ],
        dtype=float,
    )
    dynamic_parameters = np.array([1.5, -2.0])
    friction_parameters = np.array([0.2, 0.4, 0.1, 0.3, 0.5, -0.2])
    drive_gains = np.array([10.0, 20.0])

    def regressor(_q, _qd, sample_qdd):
        return np.array([[sample_qdd[0], 0.0], [0.0, sample_qdd[1]]])

    torque = []
    for sample_q, sample_qd, sample_qdd in zip(q, qd, qdd):
        y = regressor(sample_q, sample_qd, sample_qdd)
        y_friction = linear_friction_regressor(sample_qd)
        torque.append(y @ dynamic_parameters + y_friction @ friction_parameters)
    torque = np.asarray(torque)
    dataset = CalibrationDataset(
        time=np.arange(q.shape[0], dtype=float),
        positions=q,
        velocities=qd,
        accelerations=qdd,
        currents=torque / drive_gains,
    )

    result = identify_current_driven_dynamics(
        dataset,
        regressor,
        drive_gains=drive_gains,
        include_friction=True,
    )
    print(
        "current-driven dynamics residual rmse: "
        f"{rmse(result.measured_torque, result.predicted_torque):.6g}"
    )
    print("estimated dynamic parameters:", format_vector(result.dynamic_parameters))
    print("estimated friction parameters:", format_vector(result.friction_parameters))
    return 0
