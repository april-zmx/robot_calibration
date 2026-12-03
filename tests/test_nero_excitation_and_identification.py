import numpy as np
import pytest

from examples.nero.nero_dynamics_identification import run_identification_pipeline
from examples.nero.nero_excitation_trajectory import (
    optimize_nero_trajectory,
    save_nero_trajectory_bundle,
)
from examples.nero.nero_mujoco import load_reduced_nero_dynamics
from examples.nero.nero_sim2real_validation import (
    generate_synthetic_nero_demo,
    run_sim2real_validation,
)
from examples.nero.workcell_config import (
    DEFAULT_NERO_MESH_DIR,
    DEFAULT_NERO_URDF,
    DEFAULT_SAFE_Q0,
)
from robot_calibration.dynamics import (
    friction_nonnegative_indices,
    friction_parameter_names,
    smooth_friction_regressor,
)
from robot_calibration.filtering import fourier_frequency_derivative


def test_smooth_friction_regressor_and_fourier_derivative():
    qd = np.array([0.4, -0.3, 0.0, 1.2, -0.8, 0.1, -0.02])
    yf_sym = smooth_friction_regressor(qd, tanh_scale=0.05, asymmetric_coulomb=False)
    assert yf_sym.shape == (7, 21)
    assert len(friction_parameter_names(7, asymmetric_coulomb=False)) == 21
    assert len(friction_nonnegative_indices(7, asymmetric_coulomb=False)) == 14

    yf_asym = smooth_friction_regressor(qd, tanh_scale=0.05, asymmetric_coulomb=True)
    assert yf_asym.shape == (7, 28)
    assert len(friction_parameter_names(7, asymmetric_coulomb=True)) == 28
    assert len(friction_nonnegative_indices(7, asymmetric_coulomb=True)) == 21

    t = np.linspace(0.0, 4.0, 401)
    y = np.sin(2.0 * np.pi * t) + 0.5 * np.cos(4.0 * np.pi * t)
    dy_true = 2.0 * np.pi * np.cos(2.0 * np.pi * t) - 2.0 * np.pi * np.sin(4.0 * np.pi * t)
    dy_est = fourier_frequency_derivative(t, y, max_freq_hz=20.0)[:, 0]
    np.testing.assert_allclose(dy_est[10:-10], dy_true[10:-10], atol=0.05)


def test_nero_identifiability_analysis_reports_motor_inertia_collinearity():
    dyn_no_motor = load_reduced_nero_dynamics(DEFAULT_NERO_URDF, include_motor_dynamics=False)
    base_nm = dyn_no_motor.extract_base_parameters(60, rng=np.random.default_rng(0))
    rep_nm = dyn_no_motor.analyze_identifiability(base_nm)
    assert rep_nm.total_parameters == 70
    assert 35 <= rep_nm.base_count <= 55
    assert rep_nm.base_count + rep_nm.dependent_count == 70
    assert len(rep_nm.base_expressions) == rep_nm.base_count

    dyn_motor = load_reduced_nero_dynamics(DEFAULT_NERO_URDF, include_motor_dynamics=True)
    base_m = dyn_motor.extract_base_parameters(60, rng=np.random.default_rng(0))
    rep_m = dyn_motor.analyze_identifiability(base_m)
    assert rep_m.total_parameters == 77
    assert any("Im" in a or "Im" in b for _, a, _, b, _ in rep_m.collinear_pairs)


def test_nero_end_to_end_collision_free_excitation_identification_and_sim2real(tmp_path):
    traj_dir = tmp_path / "traj"
    id_payload = optimize_nero_trajectory(
        urdf_path=DEFAULT_NERO_URDF,
        mesh_dir=DEFAULT_NERO_MESH_DIR,
        q0=DEFAULT_SAFE_Q0.copy(),
        duration=8.0,
        n_harmonics=3,
        opt_sample_count=24,
        audit_sample_count=201,
        max_evaluations=30,
        amp_scale=0.75,
        vel_scale=0.35,
        acc_scale=0.45,
        max_vel_rad_s=1.4,
        max_acc_rad_s2=4.0,
        torque_scale=0.90,
        env_margin=0.04,
        self_margin=0.015,
        include_motor_dynamics=False,
        warm_start_trials=25,
        seed=1,
    )
    assert id_payload["audit"].passed
    assert id_payload["observation_rank"] == id_payload["target_rank"]
    id_files = save_nero_trajectory_bundle(
        id_payload,
        output_dir=traj_dir,
        prefix="nero_excitation",
        urdf_path=DEFAULT_NERO_URDF,
        mesh_dir=DEFAULT_NERO_MESH_DIR,
        render_preview=False,
    )

    val_payload = optimize_nero_trajectory(
        urdf_path=DEFAULT_NERO_URDF,
        mesh_dir=DEFAULT_NERO_MESH_DIR,
        q0=DEFAULT_SAFE_Q0.copy(),
        duration=7.0,
        n_harmonics=3,
        opt_sample_count=24,
        audit_sample_count=201,
        max_evaluations=20,
        amp_scale=0.75,
        vel_scale=0.35,
        acc_scale=0.45,
        max_vel_rad_s=1.4,
        max_acc_rad_s2=4.0,
        torque_scale=0.90,
        env_margin=0.04,
        self_margin=0.015,
        include_motor_dynamics=False,
        warm_start_trials=25,
        seed=5,
    )
    assert val_payload["audit"].passed
    val_files = save_nero_trajectory_bundle(
        val_payload,
        output_dir=traj_dir,
        prefix="nero_validation",
        urdf_path=DEFAULT_NERO_URDF,
        mesh_dir=DEFAULT_NERO_MESH_DIR,
        render_preview=False,
    )

    synth_paths = generate_synthetic_nero_demo(
        train_traj_npz=traj_dir / "nero_excitation.npz",
        val_traj_npz=traj_dir / "nero_validation.npz",
        output_dir=tmp_path / "synth",
        seed=99,
    )

    id_out_dir = tmp_path / "id_out"
    id_summary = run_identification_pipeline(
        data_npz=synth_paths["train"],
        val_npz=synth_paths["val"],
        output_dir=id_out_dir,
        max_samples=160,
        base_sample_count=200,
        prior_reg=1e-2,
        use_wls=True,
    )
    assert id_summary["success"]
    assert id_summary["physical_audit_all_consistent"]
    nom_val_rmse = id_summary["validation_metrics"]["nominal_urdf"]["overall_rmse_nm"]
    sdp_val_rmse = id_summary["validation_metrics"]["wls_physical_sdp"]["overall_rmse_nm"]
    assert sdp_val_rmse < nom_val_rmse * 0.5

    s2r_summary = run_sim2real_validation(
        params_json=id_out_dir / "nero_identified_params.json",
        train_npz=synth_paths["train"],
        val_npz=synth_paths["val"],
        gravity_npz=synth_paths["gravity"],
        output_dir=tmp_path / "sim2real",
    )
    ex1_nom = s2r_summary["example1_inverse_dynamics_replay"]["nominal"]["overall_rmse_nm"]
    ex1_id = s2r_summary["example1_inverse_dynamics_replay"]["identified"]["overall_rmse_nm"]
    assert ex1_id < ex1_nom * 0.5

    ex3_nom = s2r_summary["example3_quasistatic_gravity"]["nominal"]["overall_rmse_nm"]
    ex3_id = s2r_summary["example3_quasistatic_gravity"]["identified"]["overall_rmse_nm"]
    assert ex3_id < ex3_nom * 0.5
    assert "npz" in id_files and "npz" in val_files
