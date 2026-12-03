"""Pinocchio model wrappers and base-parameter extraction helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pinocchio as pin
from pinocchio.robot_wrapper import RobotWrapper

from robot_calibration.dynamics.base_parameters import (
    BaseParameterMapping,
    IdentifiabilityReport,
    analyze_identifiability,
    extract_base_parameters,
)
from robot_calibration.dynamics.friction import (
    friction_parameter_names,
    linear_friction_regressor,
)
from robot_calibration.dynamics.pinocchio_adapter import PinocchioRegressor


def _as_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _reduce_pinocchio_model(
    pinocchio_module: Any,
    model: Any,
    locked_joint_names: Sequence[str],
    locked_joint_positions: Mapping[str, float],
    *,
    geom_models: Sequence[Any] | None = None,
):
    locked_ids: list[int] = []
    q_ref = pinocchio_module.neutral(model)
    for name in locked_joint_names:
        if not model.existJointName(name):
            raise ValueError(f"locked joint {name!r} does not exist in URDF model")
        jid = int(model.getJointId(name))
        locked_ids.append(jid)
        if name in locked_joint_positions:
            q_ref[model.joints[jid].idx_q] = float(locked_joint_positions[name])
    for name, val in locked_joint_positions.items():
        if name not in locked_joint_names and model.existJointName(name):
            jid = int(model.getJointId(name))
            q_ref[model.joints[jid].idx_q] = float(val)
    if geom_models is None:
        return pinocchio_module.buildReducedModel(model, locked_ids, q_ref)
    return pinocchio_module.buildReducedModel(model, list(geom_models), locked_ids, q_ref)


@dataclass(frozen=True)
class BaseDynamicsParameters:
    """QR-derived minimum dynamic-parameter set."""

    mapping: BaseParameterMapping
    full_parameters: NDArray[np.float64]
    base_parameters: NDArray[np.float64]
    dependent_parameters: NDArray[np.float64]
    observation_matrix: NDArray[np.float64]
    torque_samples: NDArray[np.float64]

    @property
    def num_base_params(self) -> int:
        return self.mapping.num_base_params

    @property
    def num_dep_params(self) -> int:
        return self.mapping.num_dep_params

    @property
    def permutation_matrix(self) -> NDArray[np.float64]:
        return self.mapping.permutation_matrix

    @property
    def beta(self) -> NDArray[np.float64]:
        return self.mapping.beta

    @property
    def base_projection(self) -> NDArray[np.float64]:
        return self.mapping.base_projection()


@dataclass(frozen=True)
class PinocchioDynamicsModel:
    """Pinocchio-backed dynamics helpers matching the notebook workflow."""

    robot: Any
    include_motor_dynamics: bool = False
    link_parameter_count: int = 10
    pinocchio: Any | None = "auto"
    _regressor: PinocchioRegressor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.link_parameter_count <= 0:
            raise ValueError("link_parameter_count must be positive")
        object.__setattr__(
            self,
            "_regressor",
            PinocchioRegressor(
                self.robot,
                include_motor_dynamics=self.include_motor_dynamics,
                link_parameter_count=self.link_parameter_count,
                pinocchio=self.pinocchio,
            ),
        )

    @classmethod
    def from_urdf(
        cls,
        urdf_path: str | Path,
        *,
        include_motor_dynamics: bool = False,
        link_parameter_count: int = 10,
        model_only: bool = True,
        verbose: bool = False,
        pinocchio: Any | None = "auto",
        robot_wrapper_cls: Any | None = "auto",
        locked_joint_names: Sequence[str] | None = None,
        locked_joint_positions: Mapping[str, float] | None = None,
    ) -> "PinocchioDynamicsModel":
        pinocchio_module = pin if pinocchio == "auto" else pinocchio
        if pinocchio_module is None:
            raise ModuleNotFoundError(
                "pinocchio is required for PinocchioDynamicsModel.from_urdf"
            )
        locked_names = list(locked_joint_names or [])
        locked_pos = dict(locked_joint_positions or {})
        if model_only:
            model = pinocchio_module.buildModelFromUrdf(str(urdf_path))
            if locked_names:
                model = _reduce_pinocchio_model(
                    pinocchio_module,
                    model,
                    locked_names,
                    locked_pos,
                )
            robot = SimpleNamespace(model=model, data=model.createData())
        else:
            wrapper_cls = RobotWrapper if robot_wrapper_cls == "auto" else robot_wrapper_cls
            if wrapper_cls is None:
                raise ModuleNotFoundError(
                    "pinocchio.robot_wrapper is required when model_only=False"
                )
            model, collision_model, visual_model = pinocchio_module.buildModelsFromUrdf(
                str(urdf_path),
                verbose=verbose,
            )
            if locked_names:
                model, (collision_model, visual_model) = _reduce_pinocchio_model(
                    pinocchio_module,
                    model,
                    locked_names,
                    locked_pos,
                    geom_models=[collision_model, visual_model],
                )
            robot = wrapper_cls(model, collision_model, visual_model)
        return cls(
            robot,
            include_motor_dynamics=include_motor_dynamics,
            link_parameter_count=link_parameter_count,
            pinocchio=pinocchio_module,
        )

    @property
    def nq(self) -> int:
        return int(self.robot.model.nq)

    @property
    def joint_names(self) -> list[str]:
        names = getattr(self.robot.model, "names", None)
        if names is not None and len(names) >= self.nq + 1:
            return [str(names[i]) for i in range(1, self.nq + 1)]
        return [f"joint{i}" for i in range(1, self.nq + 1)]

    @property
    def parameter_block_width(self) -> int:
        return self.link_parameter_count + (1 if self.include_motor_dynamics else 0)

    def parameter_names(self, *, include_friction_model: bool = False) -> list[str]:
        rigid_labels = ["m", "hx", "hy", "hz", "Ixx", "Ixy", "Iyy", "Ixz", "Iyz", "Izz"]
        if self.link_parameter_count != len(rigid_labels):
            rigid_labels = [f"p{k}" for k in range(self.link_parameter_count)]
        names: list[str] = []
        for idx, jname in enumerate(self.joint_names, start=1):
            prefix = jname if jname else f"j{idx}"
            for label in rigid_labels:
                names.append(f"{prefix}_{label}")
            if self.include_motor_dynamics:
                names.append(f"{prefix}_Im")
        if include_friction_model:
            names.extend(friction_parameter_names(self.nq))
        return names

    def analyze_identifiability(
        self,
        base_parameters: BaseDynamicsParameters,
        observation_matrix: ArrayLike | None = None,
        *,
        collinearity_threshold: float = 0.99,
    ) -> IdentifiabilityReport:
        matrix = (
            base_parameters.observation_matrix
            if observation_matrix is None
            else observation_matrix
        )
        return analyze_identifiability(
            base_parameters.mapping,
            self.parameter_names(),
            matrix,
            collinearity_threshold=collinearity_threshold,
        )

    def regressor(
        self,
        q: ArrayLike,
        qd: ArrayLike,
        qdd: ArrayLike,
    ) -> NDArray[np.float64]:
        return self._regressor(q, qd, qdd)

    def friction_regressor(self, qd: ArrayLike) -> NDArray[np.float64]:
        return linear_friction_regressor(qd)

    def dynamic_parameter_vector(
        self,
        *,
        include_friction_model: bool = False,
    ) -> NDArray[np.float64]:
        parameters = []
        for joint in range(1, self.nq + 1):
            block = np.asarray(
                self.robot.model.inertias[joint].toDynamicParameters(),
                dtype=float,
            ).reshape(-1)
            if block.shape != (self.link_parameter_count,):
                raise ValueError(
                    "dynamic parameter block size does not match link_parameter_count"
                )
            parameters.append(block)
            if self.include_motor_dynamics:
                parameters.append(np.zeros(1, dtype=float))
        if include_friction_model:
            parameters.append(np.zeros(self.nq * 3, dtype=float))
        return np.concatenate(parameters, axis=0)

    def random_state_samples(
        self,
        sample_count: int,
        *,
        rng: np.random.Generator | int | None = None,
        acceleration_limit_scale: float = 2.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if sample_count < 1:
            raise ValueError("sample_count must be at least 1")
        if acceleration_limit_scale <= 0.0:
            raise ValueError("acceleration_limit_scale must be positive")
        generator = _as_rng(rng)
        q_min = np.asarray(self.robot.model.lowerPositionLimit, dtype=float).reshape(-1)
        q_max = np.asarray(self.robot.model.upperPositionLimit, dtype=float).reshape(-1)
        qd_max = np.asarray(self.robot.model.velocityLimit, dtype=float).reshape(-1)
        if q_min.shape != (self.nq,) or q_max.shape != (self.nq,) or qd_max.shape != (self.nq,):
            raise ValueError("robot limits must have one entry per joint")
        qdd_max = acceleration_limit_scale * qd_max
        q = np.empty((sample_count, self.nq), dtype=float)
        qd = np.empty((sample_count, self.nq), dtype=float)
        qdd = np.empty((sample_count, self.nq), dtype=float)
        for sample in range(sample_count):
            q[sample] = generator.uniform(q_min, q_max)
            qd[sample] = generator.uniform(-qd_max, qd_max)
            qdd[sample] = generator.uniform(-qdd_max, qdd_max)
        return q, qd, qdd

    def extract_base_parameters(
        self,
        sample_count: int,
        *,
        rng: np.random.Generator | int | None = None,
        acceleration_limit_scale: float = 2.0,
        tolerance: float | None = None,
    ) -> BaseDynamicsParameters:
        q, qd, qdd = self.random_state_samples(
            sample_count,
            rng=rng,
            acceleration_limit_scale=acceleration_limit_scale,
        )
        full_parameters = self.dynamic_parameter_vector()
        observation_rows = []
        torque_rows = []
        for sample_q, sample_qd, sample_qdd in zip(q, qd, qdd):
            y = self.regressor(sample_q, sample_qd, sample_qdd)
            observation_rows.append(y)
            torque_rows.append(y @ full_parameters)
        observation_matrix = np.vstack(observation_rows)
        torque_samples = np.asarray(torque_rows, dtype=float).reshape(-1)
        mapping = extract_base_parameters(observation_matrix, tolerance=tolerance)
        sorted_parameters = mapping.sort_parameters(full_parameters)
        dependent_parameters = sorted_parameters[mapping.rank :]
        return BaseDynamicsParameters(
            mapping=mapping,
            full_parameters=full_parameters,
            base_parameters=mapping.base_parameter_vector(full_parameters),
            dependent_parameters=dependent_parameters,
            observation_matrix=observation_matrix,
            torque_samples=torque_samples,
        )
