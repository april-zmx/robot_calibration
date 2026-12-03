"""Base-parameter extraction from rank-deficient regressors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import qr


@dataclass(frozen=True)
class BaseParameterExpression:
    """Symbolic/numeric linear combination defining one base parameter."""

    index: int
    independent_index: int
    independent_name: str
    terms: tuple[tuple[int, str, float], ...]
    expression: str


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Structural identifiability and collinearity diagnostics."""

    total_parameters: int
    base_count: int
    dependent_count: int
    base_expressions: tuple[BaseParameterExpression, ...]
    unidentifiable_indices: tuple[int, ...]
    unidentifiable_names: tuple[str, ...]
    singular_values: NDArray[np.float64]
    condition_number: float
    collinear_pairs: tuple[tuple[int, str, int, str, float], ...]


@dataclass(frozen=True)
class BaseParameterMapping:
    rank: int
    permutation: NDArray[np.float64]
    beta: NDArray[np.float64]
    pivot_indices: NDArray[np.int64]

    @property
    def num_base_params(self) -> int:
        return int(self.rank)

    @property
    def num_dep_params(self) -> int:
        return int(self.permutation.shape[1] - self.rank)

    @property
    def permutation_matrix(self) -> NDArray[np.float64]:
        return self.permutation

    def base_projection(self) -> NDArray[np.float64]:
        return self.permutation[:, : self.rank]

    def dependent_projection(self) -> NDArray[np.float64]:
        return self.permutation[:, self.rank :]

    def sort_parameters(self, parameters: ArrayLike) -> NDArray[np.float64]:
        vector = np.asarray(parameters, dtype=float).reshape(-1)
        if vector.shape != (self.permutation.shape[0],):
            raise ValueError("parameter vector has incompatible size")
        return self.permutation.T @ vector

    def base_parameter_vector(self, parameters: ArrayLike) -> NDArray[np.float64]:
        sorted_parameters = self.sort_parameters(parameters)
        independent = sorted_parameters[: self.rank]
        dependent = sorted_parameters[self.rank :]
        if dependent.size == 0:
            return independent.copy()
        return independent + self.beta @ dependent

    def reconstruction_matrix(self) -> NDArray[np.float64]:
        total_parameters = self.permutation.shape[0]
        inverse = np.eye(total_parameters, dtype=float)
        if self.num_dep_params:
            inverse[: self.rank, self.rank :] = -self.beta
        return self.permutation @ inverse

    def reconstruct_full_parameters(
        self,
        base_parameters: ArrayLike,
        dependent_parameters: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        base = np.asarray(base_parameters, dtype=float).reshape(-1)
        if base.shape != (self.rank,):
            raise ValueError("base_parameters has incompatible size")
        if dependent_parameters is None:
            dependent = np.zeros(self.num_dep_params, dtype=float)
        else:
            dependent = np.asarray(dependent_parameters, dtype=float).reshape(-1)
            if dependent.shape != (self.num_dep_params,):
                raise ValueError("dependent_parameters has incompatible size")
        return self.reconstruction_matrix() @ np.concatenate([base, dependent])


def extract_base_parameters(
    observation_matrix: ArrayLike,
    *,
    tolerance: float | None = None,
) -> BaseParameterMapping:
    """Find independent and dependent columns using pivoted QR."""

    matrix = np.asarray(observation_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("observation_matrix must be 2D")
    _, r, pivots = qr(matrix, pivoting=True, mode="economic")
    diag = np.abs(np.diag(r))
    if tolerance is None:
        tolerance = np.finfo(float).eps * max(matrix.shape) * (diag[0] if diag.size else 0.0)
    rank = int(np.sum(diag > tolerance))
    permutation = np.eye(matrix.shape[1])[:, pivots]

    if rank == 0 or rank == matrix.shape[1]:
        beta = np.zeros((rank, matrix.shape[1] - rank), dtype=float)
    else:
        r1 = r[:rank, :rank]
        r2 = r[:rank, rank:]
        beta = np.linalg.solve(r1, r2)
        beta[np.abs(beta) < np.sqrt(np.finfo(float).eps)] = 0.0

    return BaseParameterMapping(
        rank=rank,
        permutation=permutation,
        beta=beta,
        pivot_indices=np.asarray(pivots, dtype=int),
    )


def analyze_identifiability(
    mapping: BaseParameterMapping,
    parameter_names: Sequence[str],
    observation_matrix: ArrayLike | None = None,
    *,
    collinearity_threshold: float = 0.99,
    coeff_tol: float = 1e-6,
) -> IdentifiabilityReport:
    """Summarize identifiable base combinations, nullspace params, and collinearity."""

    total_parameters = int(mapping.permutation.shape[0])
    names = [str(n) for n in parameter_names]
    if len(names) != total_parameters:
        raise ValueError("parameter_names length must match mapping dimension")
    if not 0.0 < collinearity_threshold <= 1.0:
        raise ValueError("collinearity_threshold must be in (0, 1]")

    pivots = np.asarray(mapping.pivot_indices, dtype=int)
    rank = int(mapping.rank)
    expressions: list[BaseParameterExpression] = []
    for row_idx in range(rank):
        ind_idx = int(pivots[row_idx])
        ind_name = names[ind_idx]
        terms: list[tuple[int, str, float]] = [(ind_idx, ind_name, 1.0)]
        parts = [ind_name]
        for col_idx in range(mapping.num_dep_params):
            coeff = float(mapping.beta[row_idx, col_idx])
            if abs(coeff) < coeff_tol:
                continue
            dep_idx = int(pivots[rank + col_idx])
            dep_name = names[dep_idx]
            terms.append((dep_idx, dep_name, coeff))
            sign = "+" if coeff >= 0.0 else "-"
            parts.append(f"{sign} {abs(coeff):.4g}*{dep_name}")
        expressions.append(
            BaseParameterExpression(
                index=row_idx,
                independent_index=ind_idx,
                independent_name=ind_name,
                terms=tuple(terms),
                expression=" ".join(parts),
            )
        )

    unident_indices = tuple(int(pivots[rank + j]) for j in range(mapping.num_dep_params))
    unident_names = tuple(names[idx] for idx in unident_indices)

    collinear_pairs: list[tuple[int, str, int, str, float]] = []
    if observation_matrix is not None:
        matrix = np.asarray(observation_matrix, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("observation_matrix must be 2D")
        singular_values = np.linalg.svd(matrix, compute_uv=False)
        cond = (
            float(singular_values[0] / singular_values[-1])
            if singular_values.size > 0 and singular_values[-1] > 0.0
            else float(np.inf)
        )
        if matrix.shape[1] == total_parameters:
            norms = np.linalg.norm(matrix, axis=0)
            active = np.where(norms > 1e-12)[0]
            if active.size > 1:
                unit = matrix[:, active] / norms[active]
                corr = np.abs(unit.T @ unit)
                for a_pos in range(active.size):
                    for b_pos in range(a_pos + 1, active.size):
                        val = float(corr[a_pos, b_pos])
                        if val >= collinearity_threshold:
                            ia = int(active[a_pos])
                            ib = int(active[b_pos])
                            collinear_pairs.append((ia, names[ia], ib, names[ib], val))
    else:
        singular_values = np.zeros(0, dtype=float)
        cond = float("nan")

    return IdentifiabilityReport(
        total_parameters=total_parameters,
        base_count=rank,
        dependent_count=mapping.num_dep_params,
        base_expressions=tuple(expressions),
        unidentifiable_indices=unident_indices,
        unidentifiable_names=unident_names,
        singular_values=singular_values,
        condition_number=cond,
        collinear_pairs=tuple(collinear_pairs),
    )
