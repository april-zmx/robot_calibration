"""Base-parameter identification workflows built on top of Pinocchio models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cvxpy as cp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from robot_calibration.data import CalibrationDataset
from robot_calibration.dynamics.current_identification import estimate_current_torque
from robot_calibration.dynamics.observation_builders import build_dynamic_regressor_matrix
from robot_calibration.dynamics.pinocchio_model import (
    BaseDynamicsParameters,
    PinocchioDynamicsModel,
)
from robot_calibration.dynamics.validation import predict_torque


@dataclass(frozen=True)
class BaseDynamicsIdentificationResult:
    """Notebook-style base-parameter identification result."""

    base_parameters: NDArray[np.float64]
    full_parameters: NDArray[np.float64] | None
    friction_parameters: NDArray[np.float64]
    estimated_standard_deviation: NDArray[np.float64]
    estimated_relative_standard_deviation: NDArray[np.float64]
    observation_matrix: NDArray[np.float64]
    measured_torque: NDArray[np.float64]
    predicted_torque: NDArray[np.float64]
    objective_value: float
    status: str
    success: bool

    @property
    def est_std(self) -> NDArray[np.float64]:
        return self.estimated_standard_deviation

    @property
    def est_rel_std(self) -> NDArray[np.float64]:
        return self.estimated_relative_standard_deviation

    @property
    def pi_base(self) -> NDArray[np.float64]:
        return self.base_parameters

    @property
    def pi_full(self) -> NDArray[np.float64] | None:
        return self.full_parameters

    @property
    def pi_frictions(self) -> NDArray[np.float64]:
        return self.friction_parameters


class _BaseDynamicsIdentifier:
    """Shared base/friction identification workflow."""

    def __init__(
        self,
        dynamics_model: PinocchioDynamicsModel,
        base_parameters: BaseDynamicsParameters,
    ) -> None:
        self.dynamics_model = dynamics_model
        self.base_parameters = base_parameters

    def build_observation_matrix(
        self,
        dataset: CalibrationDataset,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        observation_matrix, _ = build_dynamic_regressor_matrix(
            dataset,
            self.dynamics_model.regressor,
            base_projection=self.base_parameters.base_projection,
            friction_regressor=self.dynamics_model.friction_regressor,
        )
        torque = self._measured_torque_samples(dataset)
        return observation_matrix, torque.reshape(-1)

    def identify(
        self,
        dataset: CalibrationDataset,
        *,
        method: str = "least_square",
        solver: str = "CLARABEL",
        mass_error_range: float = 0.1,
        freeze_full_parameter_indices: Sequence[int] | None = None,
    ) -> BaseDynamicsIdentificationResult:
        observation_matrix, measured_torque = self.build_observation_matrix(dataset)
        if method == "least_square":
            parameters = self._solve_least_square(observation_matrix, measured_torque)
            base_parameters = parameters[: self.base_parameters.num_base_params]
            friction_parameters = parameters[self.base_parameters.num_base_params :]
            full_parameters = None
            objective_value = float(
                np.linalg.norm(measured_torque - observation_matrix @ parameters)
            )
            status = "solved"
            success = True
        elif method == "sdp":
            (
                base_parameters,
                full_parameters,
                friction_parameters,
                objective_value,
                status,
                success,
            ) = self._solve_sdp(
                observation_matrix,
                measured_torque,
                solver=solver,
                mass_error_range=mass_error_range,
                freeze_full_parameter_indices=freeze_full_parameter_indices,
            )
            parameters = np.concatenate([base_parameters, friction_parameters], axis=0)
        else:
            raise ValueError("method must be 'least_square' or 'sdp'")

        predicted_torque = predict_torque(observation_matrix, parameters)
        estimated_standard_deviation, estimated_relative_standard_deviation = (
            self._estimate_statistics(
                observation_matrix,
                measured_torque,
                parameters,
            )
        )
        return BaseDynamicsIdentificationResult(
            base_parameters=base_parameters,
            full_parameters=full_parameters,
            friction_parameters=friction_parameters,
            estimated_standard_deviation=estimated_standard_deviation,
            estimated_relative_standard_deviation=estimated_relative_standard_deviation,
            observation_matrix=observation_matrix,
            measured_torque=measured_torque,
            predicted_torque=predicted_torque,
            objective_value=objective_value,
            status=status,
            success=success,
        )

    def _measured_torque_samples(
        self,
        dataset: CalibrationDataset,
    ) -> NDArray[np.float64]:
        raise NotImplementedError

    def _solve_least_square(
        self,
        observation_matrix: NDArray[np.float64],
        measured_torque: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        normal = observation_matrix.T @ observation_matrix
        rhs = observation_matrix.T @ measured_torque
        return np.linalg.solve(normal, rhs)

    def _solve_sdp(
        self,
        observation_matrix: NDArray[np.float64],
        measured_torque: NDArray[np.float64],
        *,
        solver: str,
        mass_error_range: float,
        freeze_full_parameter_indices: Sequence[int] | None,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        float,
        str,
        bool,
    ]:
        if self.dynamics_model.link_parameter_count != 10:
            raise ValueError(
                "sdp identification requires 10 inertial parameters per link"
            )

        nb = self.base_parameters.num_base_params
        nd = self.base_parameters.num_dep_params
        full_dynamic_size = self.base_parameters.full_parameters.size
        friction_width = self.dynamics_model.nq * 3
        nominal_dynamic = np.asarray(self.base_parameters.full_parameters, dtype=float).reshape(-1)
        freeze_indices = np.array([], dtype=int)
        if freeze_full_parameter_indices is not None:
            freeze_indices = np.asarray(freeze_full_parameter_indices, dtype=int)
            if freeze_indices.ndim != 1:
                raise ValueError("freeze_full_parameter_indices must be a 1D sequence")
            if np.any((freeze_indices < 0) | (freeze_indices >= full_dynamic_size)):
                raise ValueError("freeze_full_parameter_indices contains index out of range")
            freeze_indices = np.unique(freeze_indices)

        pi_base = cp.Variable(nb)
        pi_dep = None if nd == 0 else cp.Variable(nd)
        pi_friction = cp.Variable(friction_width)

        sorted_parameters = pi_base if nd == 0 else cp.hstack([pi_base, pi_dep])
        reconstruction = self.base_parameters.mapping.reconstruction_matrix()
        pi_dynamic = reconstruction @ sorted_parameters

        constraints = []
        masses = np.array(
            [inertia.mass for inertia in self.dynamics_model.robot.model.inertias[1:]],
            dtype=float,
        )
        mass_lower_bounds, mass_upper_bounds = self._mass_bounds(
            masses,
            mass_error_range,
        )
        mass_indices = np.arange(
            0,
            full_dynamic_size,
            self.dynamics_model.parameter_block_width,
        )
        constraints.append(pi_dynamic[mass_indices] >= mass_lower_bounds)
        constraints.append(pi_dynamic[mass_indices] <= mass_upper_bounds)

        for block_start in range(
            0,
            full_dynamic_size,
            self.dynamics_model.parameter_block_width,
        ):
            inertia_matrix = cp.bmat(
                [
                    [
                        pi_dynamic[block_start + 4],
                        pi_dynamic[block_start + 5],
                        pi_dynamic[block_start + 7],
                    ],
                    [
                        pi_dynamic[block_start + 5],
                        pi_dynamic[block_start + 6],
                        pi_dynamic[block_start + 8],
                    ],
                    [
                        pi_dynamic[block_start + 7],
                        pi_dynamic[block_start + 8],
                        pi_dynamic[block_start + 9],
                    ],
                ]
            )
            first_moment = pi_dynamic[block_start + 1 : block_start + 4]
            pseudo_inertia = cp.bmat(
                [
                    [
                        0.5 * cp.trace(inertia_matrix) * np.eye(3) - inertia_matrix,
                        first_moment[:, None],
                    ],
                    [
                        first_moment[None, :],
                        cp.reshape(pi_dynamic[block_start], (1, 1), order="C"),
                    ],
                ]
            )
            constraints.append(pseudo_inertia >> 0)
            if self.dynamics_model.include_motor_dynamics:
                constraints.append(
                    pi_dynamic[block_start + self.dynamics_model.parameter_block_width - 1]
                    >= 0.0
                )

        constraints.append(pi_friction[0::3] >= 0.0)
        constraints.append(pi_friction[1::3] >= 0.0)
        if freeze_indices.size:
            constraints.append(pi_dynamic[freeze_indices] == nominal_dynamic[freeze_indices])

        residual = observation_matrix @ cp.hstack([pi_base, pi_friction]) - measured_torque
        problem = cp.Problem(cp.Minimize(self._sdp_objective(residual)), constraints)
        solve_kwargs = self._solve_kwargs()
        if solver is not None:
            solve_kwargs["solver"] = solver
        problem.solve(**solve_kwargs)

        if pi_base.value is None or pi_friction.value is None:
            raise RuntimeError(f"CVXPY solve failed with status {problem.status}")
        if pi_dep is not None and pi_dep.value is None:
            raise RuntimeError(f"CVXPY solve failed with status {problem.status}")

        base_value = np.asarray(pi_base.value, dtype=float).reshape(-1)
        dep_value = (
            np.zeros(0, dtype=float)
            if pi_dep is None
            else np.asarray(pi_dep.value, dtype=float).reshape(-1)
        )
        friction_value = np.asarray(pi_friction.value, dtype=float).reshape(-1)
        full_value = reconstruction @ np.concatenate([base_value, dep_value], axis=0)
        success = problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
        return (
            base_value,
            full_value,
            friction_value,
            float(problem.value) if problem.value is not None else np.nan,
            str(problem.status),
            success,
        )

    def _mass_bounds(
        self,
        nominal_masses: NDArray[np.float64],
        mass_error_range: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        raise NotImplementedError

    def _sdp_objective(self, residual: Any) -> Any:
        return cp.pnorm(residual)

    def _solve_kwargs(self) -> dict[str, Any]:
        return {"verbose": False}

    def _estimate_statistics(
        self,
        observation_matrix: NDArray[np.float64],
        measured_torque: NDArray[np.float64],
        parameters: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        residual = measured_torque - observation_matrix @ parameters
        dof = observation_matrix.shape[0] - observation_matrix.shape[1]
        if dof <= 0:
            variance = 0.0
        else:
            variance = float(residual @ residual / dof)
        covariance = variance * np.linalg.pinv(observation_matrix.T @ observation_matrix)
        standard_deviation = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        relative = np.divide(
            100.0 * standard_deviation,
            np.abs(parameters),
            out=np.full_like(standard_deviation, np.inf),
            where=np.abs(parameters) > 0.0,
        )
        return standard_deviation, relative


class CurrentDrivenBaseDynamicsIdentifier(_BaseDynamicsIdentifier):
    """Current-driven base-parameter identification following the notebook."""

    def __init__(
        self,
        dynamics_model: PinocchioDynamicsModel,
        base_parameters: BaseDynamicsParameters,
        *,
        drive_gains: ArrayLike,
    ) -> None:
        super().__init__(dynamics_model, base_parameters)
        self.drive_gains = np.asarray(drive_gains, dtype=float).reshape(-1)
        if self.drive_gains.shape != (self.dynamics_model.nq,):
            raise ValueError("drive_gains must have one value per joint")

    def _measured_torque_samples(
        self,
        dataset: CalibrationDataset,
    ) -> NDArray[np.float64]:
        if dataset.currents is None:
            raise ValueError("currents are required")
        return estimate_current_torque(dataset.currents, self.drive_gains)

    def _mass_bounds(
        self,
        nominal_masses: NDArray[np.float64],
        mass_error_range: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return (
            np.zeros_like(nominal_masses, dtype=float),
            nominal_masses * (1.0 + mass_error_range),
        )

    def _solve_kwargs(self) -> dict[str, Any]:
        return {"verbose": False, "max_iter": 2000}


class TorqueDrivenBaseDynamicsIdentifier(_BaseDynamicsIdentifier):
    """Torque-driven base-parameter identification with shared physical constraints."""

    def _measured_torque_samples(
        self,
        dataset: CalibrationDataset,
    ) -> NDArray[np.float64]:
        if dataset.torques is None:
            raise ValueError("torques are required")
        return np.asarray(dataset.torques, dtype=float)

    def _mass_bounds(
        self,
        nominal_masses: NDArray[np.float64],
        mass_error_range: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return (
            nominal_masses * (1.0 - mass_error_range),
            nominal_masses * (1.0 + mass_error_range),
        )

    def _sdp_objective(self, residual: Any) -> Any:
        return cp.sum_squares(residual)
