import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from examples.nero.nero_sim2real_realtime import (
    ExternalForceEstimator,
    RealtimeSim2RealComparator,
    populate_force_scene,
    run_demo_force_mode,
    run_replay_mode,
)
from examples.nero.run_nero_excitation_collection import (
    NeroExcitationRunner,
    build_cosine_ramp,
    load_and_scale_trajectory,
    parse_args,
    validate_step_safety,
)
from examples.nero.workcell_config import DEFAULT_SAFE_Q0, NERO_ARM_JOINT_NAMES
from robot_calibration.dynamics import smooth_friction_regressor


def _write_dummy_trajectory(path: Path) -> None:
    t = np.linspace(0.0, 4.0, 201)
    q = np.tile(DEFAULT_SAFE_Q0[:, None], (1, t.size))
    q[0] += 0.25 * (1.0 - np.cos(2.0 * np.pi * t / 4.0))
    qd = np.gradient(q, t, axis=1)
    qdd = np.gradient(qd, t, axis=1)
    np.savez(
        path,
        time=t,
        q=q,
        qd=qd,
        qdd=qdd,
        q0=DEFAULT_SAFE_Q0,
        joint_names=np.asarray(NERO_ARM_JOINT_NAMES),
    )


def test_collection_cli_defaults_to_move_js_and_conservative_rate_scale():
    args = parse_args([])
    assert args.control_mode == "move_js"
    assert args.rate_scale == pytest.approx(0.3)
    assert args.execute is False


def test_load_and_scale_trajectory_scales_rate_and_amplitude(tmp_path):
    traj_path = tmp_path / "traj.npz"
    _write_dummy_trajectory(traj_path)

    half = load_and_scale_trajectory(
        traj_path, rate_scale=0.5, amp_scale=0.5, cycles=2, cmd_hz=100.0
    )
    assert half.time[-1] == pytest.approx(16.0, abs=0.05)
    assert half.q.shape[1] == 7
    assert np.max(np.abs(half.q[:, 0] - DEFAULT_SAFE_Q0[0])) == pytest.approx(0.25, abs=1e-3)
    max_step = validate_step_safety(half.q, max_step_rad=0.03)
    assert max_step < 0.01


def test_cosine_ramp_has_zero_endpoint_velocity_and_bounded_step():
    cur = np.zeros(7)
    tgt = DEFAULT_SAFE_Q0.copy()
    ramp = build_cosine_ramp(current=cur, target=tgt, cmd_hz=100.0, max_vel_rad_s=0.35)
    np.testing.assert_allclose(ramp[0], cur)
    np.testing.assert_allclose(ramp[-1], tgt)
    steps = np.abs(np.diff(ramp, axis=0))
    assert float(np.max(steps)) <= 0.35 / 100.0 + 1e-4
    # Zero slope at endpoints: first and last steps should be tiny compared to mid-ramp.
    assert float(np.max(steps[0])) < 0.1 * float(np.max(steps[len(steps) // 2]))
    assert float(np.max(steps[-1])) < 0.1 * float(np.max(steps[len(steps) // 2]))


def test_runner_hold_current_position_never_calls_disable_service():
    published = []
    service_calls = []

    class FakePub:
        def __init__(self, topic):
            self.topic = topic

        def publish(self, msg):
            published.append((self.topic, list(msg.position)))

    class FakeNode:
        def create_publisher(self, _t, topic, _q):
            return FakePub(topic)

        def create_subscription(self, *_a, **_kw):
            return None

        def create_client(self, *_a, **_kw):
            service_calls.append("create_client")

        def get_logger(self):
            return SimpleNamespace(warning=lambda *_a: None)

        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: SimpleNamespace(sec=0, nanosec=0)))

    class FakeJointState:
        def __init__(self):
            self.header = SimpleNamespace(stamp=None)
            self.name = []
            self.position = []
            self.velocity = []
            self.effort = []

    runner = NeroExcitationRunner(
        node=FakeNode(),
        joint_state_type=FakeJointState,
        command_topic="/control/move_js",
        joint_names=list(NERO_ARM_JOINT_NAMES),
        start_monotonic=0.0,
        max_step_rad=0.03,
        max_tracking_error_rad=0.35,
    )
    runner.recorder.last_feedback_position = DEFAULT_SAFE_Q0.copy()
    # Patch sleep/spin so unit test finishes instantaneously.
    runner.sleep_until = lambda _t: None
    runner.spin_once = lambda timeout_sec=0.0: None
    runner.hold_current_position(duration_sec=0.1, hz=50.0)

    assert len(published) >= 5
    assert all(topic == "/control/move_js" for topic, _ in published)
    assert service_calls == []


def test_realtime_sim2real_replay_mode_runs_and_logs(tmp_path):
    from examples.nero.nero_mujoco import load_reduced_nero_dynamics

    dyn = load_reduced_nero_dynamics()
    nom = dyn.dynamic_parameter_vector()
    fric = np.zeros(21, dtype=float)
    params_path = tmp_path / "params.json"
    params_path.write_text(
        json.dumps(
            {
                "full_dynamic_parameters": nom.tolist(),
                "friction_parameters": fric.tolist(),
                "friction_config": {
                    "tanh_scale": 0.05,
                    "asymmetric_coulomb": False,
                    "include_offset": True,
                },
                "include_motor_dynamics": False,
            }
        ),
        encoding="utf-8",
    )

    t = np.linspace(0.0, 1.0, 51)
    q = np.tile(DEFAULT_SAFE_Q0, (t.size, 1))
    q[:, 0] += 0.1 * np.sin(2.0 * np.pi * t)
    qd = np.gradient(q, t, axis=0)
    qdd = np.gradient(qd, t, axis=0)
    tau = np.array([dyn.regressor(q[i], qd[i], qdd[i]) @ nom for i in range(t.size)])
    coll_path = tmp_path / "coll.npz"
    np.savez(
        coll_path,
        feedback_time=t,
        feedback_position=q,
        feedback_velocity=qd,
        feedback_effort=tau,
    )

    comp = RealtimeSim2RealComparator.from_params_json(params_path, include_workcell=True)
    stats = run_replay_mode(comp, npz_path=coll_path, speed=0.0, print_every=0)
    assert stats["samples"] == t.size
    assert stats["identified_overall_rmse_nm"] < 0.25
    saved = comp.save_session(tmp_path / "rt_out")
    assert saved["samples"] == t.size
    assert (tmp_path / "rt_out/realtime_sim2real_log.csv").exists()


def test_realtime_comparator_applies_drive_gain_scale_and_j6_velocity_ratio(tmp_path):
    from examples.nero.nero_dynamics_identification import (
        NERO_SDK_EFFORT_COEFFICIENTS,
        calibrate_nero_drive_gains,
    )
    from examples.nero.nero_mujoco import load_reduced_nero_dynamics

    dyn = load_reduced_nero_dynamics()
    nom = dyn.dynamic_parameter_vector()
    t = np.linspace(0.0, 2.0, 201)
    q = np.tile(DEFAULT_SAFE_Q0, (t.size, 1))
    q[:, 1] += 0.25 * np.sin(2.0 * np.pi * t / 2.0)
    q[:, 3] += 0.30 * np.cos(2.0 * np.pi * t / 2.0)
    q[:, 4] += 0.25 * np.sin(4.0 * np.pi * t / 2.0)
    q[:, 5] += 0.25 * np.sin(4.0 * np.pi * t / 2.0)
    q[:, 6] += 0.25 * np.cos(4.0 * np.pi * t / 2.0)
    qd = np.gradient(q, t, axis=0)
    qdd = np.gradient(qd, t, axis=0)
    tau_true = np.array([dyn.regressor(q[i], qd[i], qdd[i]) @ nom for i in range(t.size)])

    true_kt = np.array([4.6, 4.6, 4.6, 4.6, 1.7, 1.7 * 1.2, 1.7])
    scale = true_kt / NERO_SDK_EFFORT_COEFFICIENTS
    effort_ros = tau_true / scale[None, :]
    qd_fb = qd.copy()
    qd_fb[:, 5] *= 1.2

    cal = calibrate_nero_drive_gains(
        {"q": q, "qd": qd, "qd_fb": qd_fb, "qdd": qdd, "tau": effort_ros},
        dyn,
        mode="grouped",
    )
    assert cal["j6_velocity_ratio"] == pytest.approx(1.2, abs=1e-2)
    np.testing.assert_allclose(cal["calibrated_kt_nm_per_a"], true_kt, atol=0.05)

    params_path = tmp_path / "params_scaled.json"
    params_path.write_text(
        json.dumps(
            {
                "full_dynamic_parameters": nom.tolist(),
                "friction_parameters": np.zeros(21, dtype=float).tolist(),
                "friction_config": {
                    "tanh_scale": 0.05,
                    "asymmetric_coulomb": False,
                    "include_offset": True,
                },
                "include_motor_dynamics": False,
                "effort_to_torque_scale": scale.tolist(),
                "j6_velocity_ratio": 1.2,
            }
        ),
        encoding="utf-8",
    )
    coll_path = tmp_path / "coll_scaled.npz"
    np.savez(
        coll_path,
        feedback_time=t,
        feedback_position=q,
        feedback_velocity=qd_fb,
        feedback_effort=effort_ros,
    )
    comp = RealtimeSim2RealComparator.from_params_json(params_path, include_workcell=False)
    stats = run_replay_mode(comp, npz_path=coll_path, speed=0.0, print_every=0)
    assert stats["samples"] == t.size
    assert stats["identified_overall_rmse_nm"] < 0.25


def test_external_force_estimator_isolates_link4_and_link7_and_recovers_3d_force():
    from examples.nero.nero_mujoco import build_nero_mujoco_model

    model, data = build_nero_mujoco_model(include_workcell=False)
    q_test = DEFAULT_SAFE_Q0 + np.array([0.2, 0.15, -0.2, 0.25, 0.15, -0.2, 0.1])
    data.qpos[:7] = q_test
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)

    estimator = ExternalForceEstimator(threshold_scale=1.0, damping=1e-3)

    # Case 1: Known 3D force applied on link4 (distal joints 5..7 see ~0 torque).
    bid4 = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link4"))
    r4 = np.asarray(data.xmat[bid4], dtype=float).reshape(3, 3)
    p4 = np.asarray(data.xpos[bid4], dtype=float) + r4 @ np.array([0.0, -0.09, 0.0])
    jacp4 = np.zeros((3, model.nv), dtype=float)
    jacr4 = np.zeros((3, model.nv), dtype=float)
    mujoco.mj_jac(model, data, jacp4, jacr4, p4, bid4)
    f4_true = np.array([-10.0, 2.0, -10.0], dtype=float)
    tau4_ext = jacp4[:, :7].T @ f4_true
    est4 = estimator.estimate(
        model,
        data,
        tau_real_filt=np.zeros(7),
        tau_id=tau4_ext,
        tau_ext_override=tau4_ext,
        qd=np.ones(7),
    )
    assert est4.contact_active is True
    assert est4.contact_body_name == "link4"
    cos4 = float(np.dot(est4.force_world_n, f4_true) / (np.linalg.norm(est4.force_world_n) * np.linalg.norm(f4_true)))
    assert cos4 > 0.98
    assert np.linalg.norm(est4.force_world_n) == pytest.approx(np.linalg.norm(f4_true), rel=0.10)

    # Case 2: Known 3D force applied on link7 TCP tip.
    bid7 = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link7"))
    r7 = np.asarray(data.xmat[bid7], dtype=float).reshape(3, 3)
    p7 = np.asarray(data.xpos[bid7], dtype=float) + r7 @ np.array([0.10, 0.0, -0.02])
    jacp7 = np.zeros((3, model.nv), dtype=float)
    jacr7 = np.zeros((3, model.nv), dtype=float)
    mujoco.mj_jac(model, data, jacp7, jacr7, p7, bid7)
    f7_true = np.array([6.0, -10.0, -8.0], dtype=float)
    tau7_ext = jacp7[:, :7].T @ f7_true
    est7 = estimator.estimate(
        model,
        data,
        tau_real_filt=np.zeros(7),
        tau_id=tau7_ext,
        tau_ext_override=tau7_ext,
        qd=np.ones(7),
    )
    assert est7.contact_active is True
    assert est7.contact_body_name == "link7"
    cos7 = float(np.dot(est7.force_world_n, f7_true) / (np.linalg.norm(est7.force_world_n) * np.linalg.norm(f7_true)))
    assert cos7 > 0.98
    assert np.linalg.norm(est7.force_world_n) == pytest.approx(np.linalg.norm(f7_true), rel=0.10)

    # Verify MuJoCo overlay populates spheres, active joint torque arrows, force arrow, and banner.
    scene = mujoco.MjvScene(model, maxgeom=200)
    populate_force_scene(scene, model, data, est7, rmse_id_nm=0.12, reset_ngeom=True)
    assert scene.ngeom >= 9


def test_demo_force_mode_runs_and_saves_preview_and_logs(tmp_path):
    from examples.nero.nero_mujoco import load_reduced_nero_dynamics

    dyn = load_reduced_nero_dynamics()
    nom = dyn.dynamic_parameter_vector()
    params_path = tmp_path / "params.json"
    params_path.write_text(
        json.dumps(
            {
                "full_dynamic_parameters": nom.tolist(),
                "friction_parameters": np.zeros(21, dtype=float).tolist(),
                "friction_config": {
                    "tanh_scale": 0.05,
                    "asymmetric_coulomb": False,
                    "include_offset": True,
                },
                "include_motor_dynamics": False,
            }
        ),
        encoding="utf-8",
    )
    comp = RealtimeSim2RealComparator.from_params_json(params_path, include_workcell=False)
    preview_path = tmp_path / "preview.png"
    stats = run_demo_force_mode(
        comp,
        speed=0.0,
        viewer=False,
        print_every=0,
        preview_path=preview_path,
    )
    assert stats["samples"] == 601
    assert stats["contact_sample_count"] > 200
    assert stats["max_ext_force_n"] > 10.0
    assert preview_path.is_file()

    out_dir = tmp_path / "session"
    comp.save_session(out_dir)
    saved = np.load(out_dir / "realtime_sim2real_log.npz")
    for key in ("tau_ext", "force_world", "contact_link"):
        assert key in saved
        assert saved[key].shape[0] == 601
