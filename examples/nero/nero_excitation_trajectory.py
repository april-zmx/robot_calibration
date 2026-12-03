"""Generate collision-free excitation and validation trajectories for AgileX Nero."""

from __future__ import annotations

import argparse
import json
import os
from functools import partial
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import numpy as np
from numpy.typing import NDArray

from examples.nero.nero_mujoco import (
    NeroWorkcellCollisionChecker,
    load_reduced_nero_dynamics,
    render_workcell_trajectory_sheet,
)
from examples.nero.workcell_config import (
    DEFAULT_NERO_MESH_DIR,
    DEFAULT_NERO_URDF,
    DEFAULT_SAFE_Q0,
    NERO_ARM_JOINT_NAMES,
    NERO_CONSERVATIVE_TORQUE_LIMITS,
    NERO_JOINT_POSITION_LIMITS,
    NERO_URDF_VELOCITY_LIMIT,
)
from robot_calibration.dynamics import smooth_friction_regressor
from robot_calibration.trajectory import (
    ConditionNumberExcitationOptimizer,
    ExcitationConditionNumberProblem,
)


BASE_PARAMETER_SAMPLE_COUNT = 80


def scaled_joint_limits(
    *,
    q0: NDArray[np.float64],
    amp_scale: float,
    vel_scale: float,
    acc_scale: float,
    max_vel_rad_s: float | None,
    max_acc_rad_s2: float | None,
    pos_margin_rad: float = 0.05,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute scaled position, velocity, and acceleration bounds around ``q0``."""

    if not 0.0 < amp_scale <= 1.0:
        raise ValueError("amp_scale must be in (0, 1]")
    if not 0.0 < vel_scale <= 1.0:
        raise ValueError("vel_scale must be in (0, 1]")
    if not 0.0 < acc_scale <= 1.0:
        raise ValueError("acc_scale must be in (0, 1]")

    base_pos = NERO_JOINT_POSITION_LIMITS.copy()
    base_pos[:, 0] += pos_margin_rad
    base_pos[:, 1] -= pos_margin_rad
    pos_limits = np.column_stack(
        [
            q0 + amp_scale * (base_pos[:, 0] - q0),
            q0 + amp_scale * (base_pos[:, 1] - q0),
        ]
    )
    if np.any(pos_limits[:, 0] >= pos_limits[:, 1]):
        raise ValueError("q0 lies outside safe position bounds")

    vel_limits = NERO_URDF_VELOCITY_LIMIT * float(vel_scale)
    if max_vel_rad_s is not None:
        vel_limits = np.minimum(vel_limits, float(max_vel_rad_s))

    # Default nominal ceiling acceleration before scaling is 10.0 rad/s^2.
    acc_limits = np.full(7, 10.0 * float(acc_scale), dtype=float)
    if max_acc_rad_s2 is not None:
        acc_limits = np.minimum(acc_limits, float(max_acc_rad_s2))
    return pos_limits, vel_limits, acc_limits


def build_extra_constraint_evaluator(
    *,
    collision_checker: NeroWorkcellCollisionChecker,
    dynamics_model: Any,
    nominal_params: NDArray[np.float64],
    torque_limits: NDArray[np.float64],
    env_margin: float,
    self_margin: float,
):
    """Return an inequality constraint callback ``g(q, qd, qdd) <= 0``."""

    def evaluate_extra(
        q: NDArray[np.float64],
        qd: NDArray[np.float64],
        qdd: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        n_samples = q.shape[1]
        min_env = np.inf
        min_self = np.inf
        max_torque_excess = -np.inf
        for i in range(n_samples):
            rep = collision_checker.check_configuration(
                q[:, i],
                env_margin=env_margin,
                self_margin=self_margin,
            )
            min_env = min(min_env, rep.min_env_dist)
            min_self = min(min_self, rep.min_self_dist)
            tau_nom = np.asarray(
                dynamics_model.regressor(q[:, i], qd[:, i], qdd[:, i]) @ nominal_params,
                dtype=float,
            ).reshape(-1)
            excess = float(np.max(np.abs(tau_nom) - torque_limits))
            max_torque_excess = max(max_torque_excess, excess)

        return np.array(
            [
                float(env_margin) - float(min_env),
                float(self_margin) - float(min_self),
                float(max_torque_excess),
            ],
            dtype=float,
        )

    return evaluate_extra


def find_feasible_warm_start(
    problem: ExcitationConditionNumberProblem,
    *,
    n_trials: int = 80,
    seed: int = 1,
) -> tuple[NDArray[np.float64], float]:
    """Sample harmonic-weighted Fourier seeds and shrink into the feasible region."""

    rng = np.random.default_rng(seed)
    n_joints = problem.n_joints
    n_harmonics = problem.n_harmonics
    weights = 1.0 / (np.arange(1, n_harmonics + 1, dtype=float) ** 1.5)
    weight_vec = np.concatenate([np.tile(weights, n_joints), np.tile(weights, n_joints)])

    best_vec = np.zeros(problem.n_var, dtype=float)
    best_obj = float(problem.evaluate_objective(best_vec))

    for _ in range(max(1, n_trials)):
        raw = rng.normal(0.0, 0.45, size=problem.n_var) * weight_vec
        if problem.xl is not None and problem.xu is not None:
            raw = np.clip(raw, problem.xl, problem.xu)
        # Binary-like shrink until all position/vel/acc/collision/torque constraints pass.
        scale = 1.0
        feasible = None
        for _step in range(14):
            cand = raw * scale
            g = problem.evaluate_limit_constraints(cand)
            if np.all(g <= 0.0):
                feasible = cand
                break
            scale *= 0.68
        if feasible is None:
            continue
        metrics = problem.evaluate_observation_metrics(feasible)
        if metrics.observation_rank == metrics.target_rank and metrics.objective_value < best_obj:
            best_obj = float(metrics.objective_value)
            best_vec = feasible
    return best_vec, best_obj


def optimize_nero_trajectory(
    *,
    urdf_path: Path,
    mesh_dir: Path,
    q0: NDArray[np.float64],
    duration: float,
    n_harmonics: int,
    opt_sample_count: int,
    audit_sample_count: int,
    max_evaluations: int,
    amp_scale: float,
    vel_scale: float,
    acc_scale: float,
    max_vel_rad_s: float | None,
    max_acc_rad_s2: float | None,
    torque_scale: float,
    env_margin: float,
    self_margin: float,
    include_motor_dynamics: bool,
    warm_start_trials: int,
    seed: int,
) -> dict[str, Any]:
    """Optimize a collision-free Nero excitation trajectory and audit at dense rate."""

    checker = NeroWorkcellCollisionChecker(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_d405=True,
    )
    q0_report = checker.check_configuration(q0, env_margin=env_margin, self_margin=self_margin)
    if not q0_report.is_collision_free:
        raise RuntimeError(
            f"q0 is not collision-free! env_dist={q0_report.min_env_dist:.4f} "
            f"({q0_report.closest_env_pair}), self_dist={q0_report.min_self_dist:.4f} "
            f"({q0_report.closest_self_pair})"
        )

    dynamics = load_reduced_nero_dynamics(
        urdf_path,
        include_motor_dynamics=include_motor_dynamics,
    )
    base_params = dynamics.extract_base_parameters(
        BASE_PARAMETER_SAMPLE_COUNT,
        rng=np.random.default_rng(seed),
    )
    nominal_params = dynamics.dynamic_parameter_vector()
    pos_limits, vel_limits, acc_limits = scaled_joint_limits(
        q0=q0,
        amp_scale=amp_scale,
        vel_scale=vel_scale,
        acc_scale=acc_scale,
        max_vel_rad_s=max_vel_rad_s,
        max_acc_rad_s2=max_acc_rad_s2,
    )
    torque_limits = NERO_CONSERVATIVE_TORQUE_LIMITS * float(torque_scale)
    # Guard against inter-sample dips between coarse optimization grid points and 200 Hz audit.
    opt_env_margin = min(
        env_margin + 0.004,
        max(env_margin + 0.001, q0_report.min_env_dist - 0.002),
    )
    opt_self_margin = min(
        self_margin + 0.003,
        max(self_margin + 0.001, q0_report.min_self_dist - 0.002),
    )
    extra_fn = build_extra_constraint_evaluator(
        collision_checker=checker,
        dynamics_model=dynamics,
        nominal_params=nominal_params,
        torque_limits=torque_limits,
        env_margin=opt_env_margin,
        self_margin=opt_self_margin,
    )
    friction_fn = partial(smooth_friction_regressor, tanh_scale=0.05)

    fundamental_frequency = 2.0 * np.pi / float(duration)
    optimizer = ConditionNumberExcitationOptimizer(
        q0=q0,
        n_harmonics=n_harmonics,
        fundamental_frequency=fundamental_frequency,
        duration=duration,
        sample_count=opt_sample_count,
        coefficient_bounds=(-1.5, 1.5),
        regressor=dynamics.regressor,
        base_parameter_mapping=base_params.mapping,
        friction_regressor=friction_fn,
        joint_position_limits=pos_limits,
        joint_velocity_limits=vel_limits,
        joint_acceleration_limits=acc_limits,
        normalize_columns=True,
        extra_constraint_fn=extra_fn,
        n_extra_ieq_constr=3,
    )

    x0, warm_obj = find_feasible_warm_start(
        optimizer.problem,
        n_trials=warm_start_trials,
        seed=seed,
    )
    result = optimizer.optimize(
        max_evaluations=max_evaluations,
        seed=seed,
        initial_guess=x0,
    )
    # Fall back to warm-start if PatternSearch stayed worse or infeasible.
    chosen_vec = result.decision_vector
    if np.any(optimizer.problem.evaluate_limit_constraints(chosen_vec) > 1e-6):
        chosen_vec = x0
    elif result.objective_value > warm_obj and np.all(
        optimizer.problem.evaluate_limit_constraints(x0) <= 0.0
    ):
        chosen_vec = x0

    # Dense 200 Hz audit across full trajectory (pull back toward collision-free q0 on inter-sample dip).
    for _ in range(12):
        traj = optimizer.problem.trajectory_from_vector(chosen_vec)
        time_dense, q_dense, qd_dense, qdd_dense = traj.sample_uniform(audit_sample_count)
        audit = checker.audit_trajectory(
            q_dense,
            env_margin=env_margin,
            self_margin=self_margin,
        )
        if audit.passed:
            break
        chosen_vec = chosen_vec * 0.92
    else:
        raise RuntimeError(
            f"Dense collision audit failed: min_env={audit.min_env_dist:.4f} m "
            f"({audit.worst_env_pair}), min_self={audit.min_self_dist:.4f} m "
            f"({audit.worst_self_pair})"
        )
    sine, cosine = optimizer.problem.coefficients_from_vector(chosen_vec)
    opt_metrics = optimizer.problem.evaluate_observation_metrics(chosen_vec)

    # Compute raw (unnormalized) condition number on dense matrix for reference.
    tau_nom_dense = np.array(
        [
            dynamics.regressor(q_dense[:, i], qd_dense[:, i], qdd_dense[:, i]) @ nominal_params
            for i in range(time_dense.size)
        ],
        dtype=float,
    )
    return {
        "time": time_dense,
        "q": q_dense,
        "qd": qd_dense,
        "qdd": qdd_dense,
        "q0": q0,
        "duration": float(duration),
        "fundamental_frequency": float(fundamental_frequency),
        "sine_coefficients": sine,
        "cosine_coefficients": cosine,
        "joint_names": list(NERO_ARM_JOINT_NAMES),
        "normalized_condition_number": float(opt_metrics.condition_number),
        "observation_rank": int(opt_metrics.observation_rank),
        "target_rank": int(opt_metrics.target_rank),
        "base_parameter_count": int(base_params.num_base_params),
        "full_dynamic_parameter_count": int(base_params.full_parameters.size),
        "audit": audit,
        "q0_report": q0_report,
        "max_abs_vel": np.max(np.abs(qd_dense), axis=1).tolist(),
        "max_abs_acc": np.max(np.abs(qdd_dense), axis=1).tolist(),
        "max_abs_nominal_torque": np.max(np.abs(tau_nom_dense), axis=0).tolist(),
        "vel_limits": vel_limits.tolist(),
        "acc_limits": acc_limits.tolist(),
        "pos_limits": pos_limits.tolist(),
        "torque_limits": torque_limits.tolist(),
    }


def save_nero_trajectory_bundle(
    payload: dict[str, Any],
    *,
    output_dir: Path,
    prefix: str,
    urdf_path: Path,
    mesh_dir: Path,
    render_preview: bool = True,
) -> dict[str, str]:
    """Save NPZ, JSON summary, trajectory/clearance plots, and MuJoCo preview."""

    output_dir.mkdir(parents=True, exist_ok=True)
    audit = payload["audit"]
    npz_path = output_dir / f"{prefix}.npz"
    summary_path = output_dir / f"{prefix}_summary.json"
    plot_path = output_dir / f"{prefix}_plot.png"
    preview_path = output_dir / f"{prefix}_mujoco_preview.png"

    np.savez(
        npz_path,
        time=payload["time"],
        q=payload["q"],
        qd=payload["qd"],
        qdd=payload["qdd"],
        q0=payload["q0"],
        duration=np.array(payload["duration"], dtype=float),
        fundamental_frequency=np.array(payload["fundamental_frequency"], dtype=float),
        sine_coefficients=payload["sine_coefficients"],
        cosine_coefficients=payload["cosine_coefficients"],
        joint_names=np.asarray(payload["joint_names"]),
        env_clearances_m=audit.env_dists,
        self_clearances_m=audit.self_dists,
    )

    summary = {
        "urdf": str(urdf_path),
        "joint_names": payload["joint_names"],
        "duration_s": payload["duration"],
        "sample_count": int(payload["time"].size),
        "q0": payload["q0"].tolist(),
        "normalized_condition_number": payload["normalized_condition_number"],
        "observation_rank": payload["observation_rank"],
        "target_rank": payload["target_rank"],
        "base_parameter_count": payload["base_parameter_count"],
        "full_dynamic_parameter_count": payload["full_dynamic_parameter_count"],
        "max_abs_vel_rad_s": payload["max_abs_vel"],
        "max_abs_acc_rad_s2": payload["max_abs_acc"],
        "max_abs_nominal_torque_nm": payload["max_abs_nominal_torque"],
        "limits": {
            "position_rad": payload["pos_limits"],
            "velocity_rad_s": payload["vel_limits"],
            "acceleration_rad_s2": payload["acc_limits"],
            "torque_nm": payload["torque_limits"],
        },
        "collision_audit": {
            "passed": bool(audit.passed),
            "env_margin_m": audit.env_margin,
            "self_margin_m": audit.self_margin,
            "min_env_dist_m": audit.min_env_dist,
            "min_self_dist_m": audit.min_self_dist,
            "worst_env_pair": list(audit.worst_env_pair),
            "worst_self_pair": list(audit.worst_self_pair),
            "q0_min_env_dist_m": payload["q0_report"].min_env_dist,
            "q0_min_self_dist_m": payload["q0_report"].min_self_dist,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, layout="constrained")
    t = payload["time"]
    for j, name in enumerate(payload["joint_names"]):
        axes[0].plot(t, payload["q"][j], label=name)
        axes[1].plot(t, payload["qd"][j], label=name)
        axes[2].plot(t, payload["qdd"][j], label=name)
    axes[0].set_ylabel("q [rad]")
    axes[1].set_ylabel("qd [rad/s]")
    axes[2].set_ylabel("qdd [rad/s^2]")
    axes[0].legend(ncol=4, fontsize=8, loc="upper right")
    axes[3].plot(t, audit.env_dists * 100.0, label="min env clearance [cm]", color="#0072b2")
    axes[3].plot(t, audit.self_dists * 100.0, label="min self clearance [cm]", color="#009e73")
    axes[3].axhline(audit.env_margin * 100.0, linestyle="--", color="#d55e00", label="env margin")
    axes[3].axhline(audit.self_margin * 100.0, linestyle=":", color="#cc79a7", label="self margin")
    axes[3].set_ylabel("Clearance [cm]")
    axes[3].set_xlabel("Time [s]")
    axes[3].legend(ncol=4, fontsize=8, loc="upper right")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Nero Collision-Free Excitation ({prefix})", fontsize=13)
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    rendered = None
    if render_preview:
        rendered = render_workcell_trajectory_sheet(
            payload["q"],
            preview_path,
            urdf_path=urdf_path,
            mesh_dir=mesh_dir,
        )

    files = {
        "npz": str(npz_path),
        "summary": str(summary_path),
        "plot": str(plot_path),
    }
    if rendered is not None:
        files["preview"] = str(rendered)
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_NERO_URDF)
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_NERO_MESH_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/nero_excitation"))
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--n-harmonics", type=int, default=5)
    parser.add_argument("--opt-sample-count", type=int, default=64)
    parser.add_argument("--audit-sample-count", type=int, default=2401)
    parser.add_argument("--max-evaluations", type=int, default=800)
    parser.add_argument("--warm-start-trials", type=int, default=80)
    parser.add_argument("--amp-scale", type=float, default=0.85)
    parser.add_argument("--vel-scale", type=float, default=0.35)
    parser.add_argument("--acc-scale", type=float, default=0.45)
    parser.add_argument("--max-vel-rad-s", type=float, default=1.4)
    parser.add_argument("--max-acc-rad-s2", type=float, default=4.0)
    parser.add_argument("--torque-scale", type=float, default=0.85)
    parser.add_argument("--env-margin", type=float, default=0.04)
    parser.add_argument("--self-margin", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--validation-seed", type=int, default=7)
    parser.add_argument("--generate-validation", action="store_true", default=True)
    parser.add_argument("--no-validation", dest="generate_validation", action="store_false")
    parser.add_argument("--include-motor-dynamics", action="store_true", default=False)
    parser.add_argument("--no-preview", action="store_true", default=False)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    id_payload = optimize_nero_trajectory(
        urdf_path=args.urdf,
        mesh_dir=args.mesh_dir,
        q0=DEFAULT_SAFE_Q0.copy(),
        duration=args.duration,
        n_harmonics=args.n_harmonics,
        opt_sample_count=args.opt_sample_count,
        audit_sample_count=args.audit_sample_count,
        max_evaluations=args.max_evaluations,
        amp_scale=args.amp_scale,
        vel_scale=args.vel_scale,
        acc_scale=args.acc_scale,
        max_vel_rad_s=args.max_vel_rad_s,
        max_acc_rad_s2=args.max_acc_rad_s2,
        torque_scale=args.torque_scale,
        env_margin=args.env_margin,
        self_margin=args.self_margin,
        include_motor_dynamics=args.include_motor_dynamics,
        warm_start_trials=args.warm_start_trials,
        seed=args.seed,
    )
    id_files = save_nero_trajectory_bundle(
        id_payload,
        output_dir=args.output_dir,
        prefix="nero_excitation",
        urdf_path=args.urdf,
        mesh_dir=args.mesh_dir,
        render_preview=not args.no_preview,
    )
    print(
        f"[ID] rank={id_payload['observation_rank']}/{id_payload['target_rank']} "
        f"norm_cond={id_payload['normalized_condition_number']:.3f} "
        f"min_env={id_payload['audit'].min_env_dist:.4f}m "
        f"min_self={id_payload['audit'].min_self_dist:.4f}m"
    )
    print("ID files:", json.dumps(id_files, indent=2))

    if args.generate_validation:
        val_payload = optimize_nero_trajectory(
            urdf_path=args.urdf,
            mesh_dir=args.mesh_dir,
            q0=DEFAULT_SAFE_Q0.copy(),
            duration=max(8.0, args.duration * 0.85),
            n_harmonics=args.n_harmonics,
            opt_sample_count=args.opt_sample_count,
            audit_sample_count=args.audit_sample_count,
            max_evaluations=max(400, args.max_evaluations // 2),
            amp_scale=args.amp_scale,
            vel_scale=args.vel_scale,
            acc_scale=args.acc_scale,
            max_vel_rad_s=args.max_vel_rad_s,
            max_acc_rad_s2=args.max_acc_rad_s2,
            torque_scale=args.torque_scale,
            env_margin=args.env_margin,
            self_margin=args.self_margin,
            include_motor_dynamics=args.include_motor_dynamics,
            warm_start_trials=args.warm_start_trials,
            seed=args.validation_seed,
        )
        val_files = save_nero_trajectory_bundle(
            val_payload,
            output_dir=args.output_dir,
            prefix="nero_validation",
            urdf_path=args.urdf,
            mesh_dir=args.mesh_dir,
            render_preview=not args.no_preview,
        )
        print(
            f"[VAL] rank={val_payload['observation_rank']}/{val_payload['target_rank']} "
            f"norm_cond={val_payload['normalized_condition_number']:.3f} "
            f"min_env={val_payload['audit'].min_env_dist:.4f}m "
            f"min_self={val_payload['audit'].min_self_dist:.4f}m"
        )
        print("VAL files:", json.dumps(val_files, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
