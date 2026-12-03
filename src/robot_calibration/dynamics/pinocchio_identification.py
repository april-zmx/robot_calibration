"""Base-parameter identification workflows built on top of Pinocchio models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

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
        *,
        friction_regressor: Callable[[ArrayLike], NDArray[np.float64]] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        active_friction = (
            self.dynamics_model.friction_regressor
            if friction_regressor is None
            else friction_regressor
        )
        observation_matrix, _ = build_dynamic_regressor_matrix(
            dataset,
            self.dynamics_model.regressor,
            base_projection=self.base_parameters.base_projection,
            friction_regressor=active_friction,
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
        friction_regressor: Callable[[ArrayLike], NDArray[np.float64]] | None = None,
        friction_nonnegative_indices: Sequence[int] | None = None,
        joint_weights: ArrayLike | None = None,
        use_wls: bool = False,
        prior_regularization: float = 0.0,
        prior_scales: ArrayLike | None = None,
        com_box_bounds: Sequence[tuple[ArrayLike, ArrayLike]] | None = None,
        pseudo_inertia_eps: float = 0.0,
    ) -> BaseDynamicsIdentificationResult:
        if method not in {"least_square", "sdp"}:
            raise ValueError("method must be 'least_square' or 'sdp'")
        if prior_regularization < 0.0:
            raise ValueError("prior_regularization must be non-negative")
        if pseudo_inertia_eps < 0.0:
            raise ValueError("pseudo_inertia_eps must be non-negative")

        observation_matrix, measured_torque = self.build_observation_matrix(
            dataset,
            friction_regressor=friction_regressor,
        )
        nb = self.base_parameters.num_base_params
        friction_width = int(observation_matrix.shape[1] - nb)
        if friction_width <= 0:
            raise ValueError("observation_matrix must include friction columns")

        normalized_weights = self._normalize_joint_weights(joint_weights)
        if use_wls and normalized_weights is None:
            initial = self._run_identification_pass(
                observation_matrix,
                measured_torque,
                method=method,
                solver=solver,
                mass_error_range=mass_error_range,
                freeze_full_parameter_indices=freeze_full_parameter_indices,
                friction_width=friction_width,
                friction_nonnegative_indices=friction_nonnegative_indices,
                joint_weights=None,
                prior_regularization=prior_regularization,
                prior_scales=prior_scales,
                com_box_bounds=com_box_bounds,
                pseudo_inertia_eps=pseudo_inertia_eps,
            )
            init_params = np.concatenate(
                [initial[0], initial[2]],
                axis=0,
            )
            init_res = (measured_torque - observation_matrix @ init_params).reshape(
                (-1, self.dynamics_model.nq)
            )
            sigma = np.sqrt(np.mean(init_res**2, axis=0))
            pos = sigma[sigma > 0.0]
            floor = 1e-3 * float(np.median(pos)) if pos.size else 1.0
            sigma = np.maximum(sigma, max(floor, 1e-9))
            normalized_weights = self._normalize_joint_weights(1.0 / sigma)

        (
            base_parameters,
            full_parameters,
            friction_parameters,
            objective_value,
            status,
            success,
        ) = self._run_identification_pass(
            observation_matrix,
            measured_torque,
            method=method,
            solver=solver,
            mass_error_range=mass_error_range,
            freeze_full_parameter_indices=freeze_full_parameter_indices,
            friction_width=friction_width,
            friction_nonnegative_indices=friction_nonnegative_indices,
            joint_weights=normalized_weights,
            prior_regularization=prior_regularization,
            prior_scales=prior_scales,
            com_box_bounds=com_box_bounds,
            pseudo_inertia_eps=pseudo_inertia_eps,
        )
        parameters = np.concatenate([base_parameters, friction_parameters], axis=0)

        predicted_torque = predict_torque(observation_matrix, parameters)
        estimated_standard_deviation, estimated_relative_standard_deviation = (
            self._estimate_statistics(
                observation_matrix,
                measured_torque,
                parameters,
                joint_weights=normalized_weights,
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

    def _normalize_joint_weights(
        self,
        joint_weights: ArrayLike | None,
    ) -> NDArray[np.float64] | None:
        if joint_weights is None:
            return None
        weights = np.asarray(joint_weights, dtype=float).reshape(-1)
        if weights.shape != (self.dynamics_model.nq,):
            raise ValueError("joint_weights must have one entry per joint")
        if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("joint_weights must be finite and positive")
        return weights / float(np.mean(weights))

    def _run_identification_pass(
        self,
        observation_matrix: NDArray[np.float64],
        measured_torque: NDArray[np.float64],
        *,
        method: str,
        solver: str,
        mass_error_range: float,
        freeze_full_parameter_indices: Sequence[int] | None,
        friction_width: int,
        friction_nonnegative_indices: Sequence[int] | None,
        joint_weights: NDArray[np.float64] | None,
        prior_regularization: float,
        prior_scales: ArrayLike | None,
        com_box_bounds: Sequence[tuple[ArrayLike, ArrayLike]] | None,
        pseudo_inertia_eps: float,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64] | None,
        NDArray[np.float64],
        float,
        str,
        bool,
    ]:
        if method == "least_square":
            if joint_weights is not None:
                n_samples = measured_torque.size // self.dynamics_model.nq
                row_weights = np.tile(joint_weights, n_samples)
                w_obs = observation_matrix * row_weights[:, None]
                w_tau = measured_torque * row_weights
            else:
                w_obs = observation_matrix
                w_tau = measured_torque
            parameters = self._solve_least_square(w_obs, w_tau)
            nb = self.base_parameters.num_base_params
            return (
                parameters[:nb],
                None,
                parameters[nb:],
                float(np.linalg.norm(w_tau - w_obs @ parameters)),
                "solved",
                True,
            )
        return self._solve_sdp(
            observation_matrix,
            measured_torque,
            solver=solver,
            mass_error_range=mass_error_range,
            freeze_full_parameter_indices=freeze_full_parameter_indices,
            friction_width=friction_width,
            friction_nonnegative_indices=friction_nonnegative_indices,
            joint_weights=joint_weights,
            prior_regularization=prior_regularization,
            prior_scales=prior_scales,
            com_box_bounds=com_box_bounds,
            pseudo_inertia_eps=pseudo_inertia_eps,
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
        friction_width: int | None = None,
        friction_nonnegative_indices: Sequence[int] | None = None,
        joint_weights: NDArray[np.float64] | None = None,
        prior_regularization: float = 0.0,
        prior_scales: ArrayLike | None = None,
        com_box_bounds: Sequence[tuple[ArrayLike, ArrayLike]] | None = None,
        pseudo_inertia_eps: float = 0.0,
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
        nq = self.dynamics_model.nq
        friction_width = nq * 3 if friction_width is None else int(friction_width)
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

        if com_box_bounds is not None and len(com_box_bounds) != nq:
            raise ValueError("com_box_bounds must have one (min, max) pair per link")

        for link_idx, block_start in enumerate(
            range(
                0,
                full_dynamic_size,
                self.dynamics_model.parameter_block_width,
            )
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
            if pseudo_inertia_eps > 0.0:
                constraints.append(pseudo_inertia >> float(pseudo_inertia_eps) * np.eye(4))
            else:
                constraints.append(pseudo_inertia >> 0)
            if com_box_bounds is not None:
                p_min = np.asarray(com_box_bounds[link_idx][0], dtype=float).reshape(3)
                p_max = np.asarray(com_box_bounds[link_idx][1], dtype=float).reshape(3)
                if np.any(p_min > p_max):
                    raise ValueError("com_box_bounds min must be <= max")
                link_mass = pi_dynamic[block_start]
                constraints.append(first_moment >= link_mass * p_min)
                constraints.append(first_moment <= link_mass * p_max)
            if self.dynamics_model.include_motor_dynamics:
                constraints.append(
                    pi_dynamic[block_start + self.dynamics_model.parameter_block_width - 1]
                    >= 0.0
                )

        if friction_nonnegative_indices is None:
            if friction_width == nq * 3:
                constraints.append(pi_friction[0::3] >= 0.0)
                constraints.append(pi_friction[1::3] >= 0.0)
        else:
            nonneg_idx = np.asarray(list(friction_nonnegative_indices), dtype=int)
            if nonneg_idx.size:
                if np.any((nonneg_idx < 0) | (nonneg_idx >= friction_width)):
                    raise ValueError("friction_nonnegative_indices contains index out of range")
                constraints.append(pi_friction[nonneg_idx] >= 0.0)
        if freeze_indices.size:
            constraints.append(pi_dynamic[freeze_indices] == nominal_dynamic[freeze_indices])

        residual = observation_matrix @ cp.hstack([pi_base, pi_friction]) - measured_torque
        if joint_weights is not None:
            n_samples = measured_torque.size // nq
            row_weights = np.tile(joint_weights, n_samples)
            residual = cp.multiply(row_weights, residual)

        objective_expr = self._sdp_objective(residual)
        if prior_regularization > 0.0:
            if prior_scales is None:
                scales = np.maximum(np.abs(nominal_dynamic), 1e-3)
            else:
                scales = np.asarray(prior_scales, dtype=float).reshape(-1)
                if scales.shape != (full_dynamic_size,) or np.any(scales <= 0.0):
                    raise ValueError("prior_scales must be positive with shape (full_dynamic_size,)")
            inv_scales = 1.0 / scales
            objective_expr = objective_expr + float(prior_regularization) * cp.sum_squares(
                cp.multiply(inv_scales, pi_dynamic - nominal_dynamic)
            )

        problem = cp.Problem(cp.Minimize(objective_expr), constraints)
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
        *,
        joint_weights: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if joint_weights is not None:
            n_samples = measured_torque.size // self.dynamics_model.nq
            row_weights = np.tile(joint_weights, n_samples)
            w_obs = observation_matrix * row_weights[:, None]
            w_tau = measured_torque * row_weights
        else:
            w_obs = observation_matrix
            w_tau = measured_torque
        residual = w_tau - w_obs @ parameters
        dof = w_obs.shape[0] - w_obs.shape[1]
        if dof <= 0:
            variance = 0.0
        else:
            variance = float(residual @ residual / dof)
        covariance = variance * np.linalg.pinv(w_obs.T @ w_obs)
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


@dataclass(frozen=True)
class LinkPhysicalAudit:
    """Physical realizability audit for one rigid-body link."""

    link_index: int
    mass: float
    com: tuple[float, float, float]
    principal_inertias: tuple[float, float, float]
    min_pseudo_inertia_eig: float
    triangle_inequality_margin: float
    com_inside_box: bool | None
    is_physically_consistent: bool


def audit_physical_consistency(
    full_parameters: ArrayLike,
    *,
    n_links: int,
    include_motor_dynamics: bool = False,
    com_box_bounds: Sequence[tuple[ArrayLike, ArrayLike]] | None = None,
    tol: float = 1e-8,
) -> list[LinkPhysicalAudit]:
    """Audit mass, CoM box, inertia eigenvalues, triangle inequalities, and LMI."""

    params = np.asarray(full_parameters, dtype=float).reshape(-1)
    block_width = 11 if include_motor_dynamics else 10
    if params.size != n_links * block_width:
        raise ValueError("full_parameters size does not match n_links and block_width")
    if com_box_bounds is not None and len(com_box_bounds) != n_links:
        raise ValueError("com_box_bounds must have one (min, max) pair per link")

    audits: list[LinkPhysicalAudit] = []
    for link_idx in range(n_links):
        start = link_idx * block_width
        m = float(params[start])
        h = params[start + 1 : start + 4]
        ixx, ixy, iyy, ixz, iyz, izz = [float(v) for v in params[start + 4 : start + 10]]
        inertia_origin = np.array(
            [
                [ixx, ixy, ixz],
                [ixy, iyy, iyz],
                [ixz, iyz, izz],
            ],
            dtype=float,
        )
        pseudo = np.zeros((4, 4), dtype=float)
        pseudo[:3, :3] = 0.5 * np.trace(inertia_origin) * np.eye(3) - inertia_origin
        pseudo[:3, 3] = h
        pseudo[3, :3] = h
        pseudo[3, 3] = m
        min_pseudo_eig = float(np.min(np.linalg.eigvalsh(0.5 * (pseudo + pseudo.T))))

        if m > 1e-12:
            com = h / m
            skew = np.array(
                [
                    [0.0, -com[2], com[1]],
                    [com[2], 0.0, -com[0]],
                    [-com[1], com[0], 0.0],
                ],
                dtype=float,
            )
            inertia_com = inertia_origin - m * (skew.T @ skew)
        else:
            com = np.zeros(3, dtype=float)
            inertia_com = inertia_origin.copy()
        principal = np.sort(np.linalg.eigvalsh(0.5 * (inertia_com + inertia_com.T)))
        tri_margin = float(principal[0] + principal[1] - principal[2])

        com_inside: bool | None = None
        if com_box_bounds is not None:
            p_min = np.asarray(com_box_bounds[link_idx][0], dtype=float).reshape(3)
            p_max = np.asarray(com_box_bounds[link_idx][1], dtype=float).reshape(3)
            com_inside = bool(np.all(com >= p_min - tol) and np.all(com <= p_max + tol))

        consistent = (
            m > tol
            and min_pseudo_eig >= -tol
            and float(principal[0]) > -tol
            and tri_margin >= -tol
            and (com_inside is None or com_inside)
        )
        audits.append(
            LinkPhysicalAudit(
                link_index=link_idx + 1,
                mass=m,
                com=(float(com[0]), float(com[1]), float(com[2])),
                principal_inertias=(
                    float(principal[0]),
                    float(principal[1]),
                    float(principal[2]),
                ),
                min_pseudo_inertia_eig=min_pseudo_eig,
                triangle_inequality_margin=tri_margin,
                com_inside_box=com_inside,
                is_physically_consistent=consistent,
            )
        )
    return audits


def classify_identifiability_rsd(
    relative_std_percent: ArrayLike,
    *,
    strong_pct: float = 10.0,
    moderate_pct: float = 25.0,
) -> list[str]:
    """Classify parameters into ``strong``, ``moderate``, or ``weak`` by %RSD."""

    rsd = np.asarray(relative_std_percent, dtype=float).reshape(-1)
    labels: list[str] = []
    for val in rsd:
        if not np.isfinite(val) or val > moderate_pct:
            labels.append("weak")
        elif val <= strong_pct:
            labels.append("strong")
        else:
            labels.append("moderate")
    return labels
