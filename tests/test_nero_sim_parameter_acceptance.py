from pathlib import Path

from examples.nero.nero_excitation_trajectory import (
    optimize_nero_trajectory,
    save_nero_trajectory_bundle,
)
from examples.nero.nero_sim_parameter_acceptance import (
    DEFAULT_TRAIN_TRAJ,
    DEFAULT_VAL_TRAJ,
    run_acceptance_suite,
)
from examples.nero.workcell_config import (
    DEFAULT_NERO_MESH_DIR,
    DEFAULT_NERO_URDF,
    DEFAULT_SAFE_Q0,
)


def test_nero_simulation_parameter_recovery_acceptance(tmp_path):
    if DEFAULT_TRAIN_TRAJ.exists() and DEFAULT_VAL_TRAJ.exists():
        train_traj = DEFAULT_TRAIN_TRAJ
        val_traj = DEFAULT_VAL_TRAJ
    else:
        traj_dir = tmp_path / "traj"
        for name, seed, dur in (("nero_excitation", 1, 8.0), ("nero_validation", 5, 7.0)):
            payload = optimize_nero_trajectory(
                urdf_path=DEFAULT_NERO_URDF,
                mesh_dir=DEFAULT_NERO_MESH_DIR,
                q0=DEFAULT_SAFE_Q0.copy(),
                duration=dur,
                n_harmonics=3,
                opt_sample_count=24,
                audit_sample_count=201,
                max_evaluations=25,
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
                seed=seed,
            )
            save_nero_trajectory_bundle(
                payload,
                output_dir=traj_dir,
                prefix=name,
                urdf_path=DEFAULT_NERO_URDF,
                mesh_dir=DEFAULT_NERO_MESH_DIR,
                render_preview=False,
            )
        train_traj = traj_dir / "nero_excitation.npz"
        val_traj = traj_dir / "nero_validation.npz"

    out_dir = tmp_path / "acceptance"
    report = run_acceptance_suite(
        train_traj_npz=train_traj,
        val_traj_npz=val_traj,
        output_dir=out_dir,
        max_samples=250,
    )
    assert report["all_passed"] is True
    assert report["case1_oracle"]["passed"] is True
    assert report["case2_noisy"]["passed"] is True
    assert report["case3_payload"]["passed"] is True

    for expected_name in (
        "acceptance_report.json",
        "case1_oracle_base_params.csv",
        "case2_noisy_base_params.csv",
        "case2_noisy_friction_params.csv",
        "case3_payload_recovery.csv",
        "nero_sim_acceptance_base_params.png",
        "nero_sim_acceptance_friction.png",
        "nero_sim_acceptance_payload.png",
    ):
        assert (out_dir / Path(expected_name)).exists()
