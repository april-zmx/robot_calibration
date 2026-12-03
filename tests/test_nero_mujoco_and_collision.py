import numpy as np
import pinocchio as pin
import mujoco

from examples.nero.nero_mujoco import (
    NeroWorkcellCollisionChecker,
    build_nero_mujoco_model,
    export_identified_urdf,
    link_com_boxes_from_stl,
    load_reduced_nero_dynamics,
)
from examples.nero.workcell_config import DEFAULT_NERO_URDF, DEFAULT_SAFE_Q0


def test_pinocchio_reduced_model_matches_mujoco_rnea_and_gravity():
    dynamics = load_reduced_nero_dynamics(DEFAULT_NERO_URDF, include_motor_dynamics=False)
    pin_model = dynamics.robot.model
    pin_data = dynamics.robot.data
    mj_model, mj_data = build_nero_mujoco_model(
        urdf_path=DEFAULT_NERO_URDF,
        include_workcell=False,
        include_d405=True,
    )

    rng = np.random.default_rng(123)
    for _ in range(10):
        q = DEFAULT_SAFE_Q0 + rng.uniform(-0.35, 0.35, size=7)
        qd = rng.uniform(-1.5, 1.5, size=7)
        qdd = rng.uniform(-3.0, 3.0, size=7)

        tau_pin = np.asarray(pin.rnea(pin_model, pin_data, q, qd, qdd), dtype=float)
        mj_data.qpos[:7] = q
        mj_data.qvel[:7] = qd
        mj_data.qacc[:7] = qdd
        mujoco.mj_inverse(mj_model, mj_data)
        tau_mj = mj_data.qfrc_inverse[:7].copy()
        np.testing.assert_allclose(tau_mj, tau_pin, atol=1e-4)

        g_pin = np.asarray(pin.computeGeneralizedGravity(pin_model, pin_data, q), dtype=float)
        mj_data.qvel[:7] = 0.0
        mj_data.qacc[:7] = 0.0
        mujoco.mj_forward(mj_model, mj_data)
        g_mj = mj_data.qfrc_bias[:7].copy()
        np.testing.assert_allclose(g_mj, g_pin, atol=1e-4)


def test_workcell_collision_checker_safe_q0_and_obstacle_detection():
    checker = NeroWorkcellCollisionChecker(include_d405=True)
    rep_safe = checker.check_configuration(DEFAULT_SAFE_Q0, env_margin=0.04, self_margin=0.015)
    assert rep_safe.is_collision_free
    assert rep_safe.min_env_dist >= 0.04
    assert rep_safe.min_self_dist >= 0.015

    # Reach straight into the tabletop (-x, low z) -> must detect small/negative env distance.
    q_table_hit = np.array([0.0, 1.35, 0.0, 0.25, 0.0, 0.3, 0.0], dtype=float)
    rep_table = checker.check_configuration(q_table_hit, env_margin=0.04, self_margin=0.015)
    assert not rep_table.is_collision_free
    assert rep_table.min_env_dist < 0.04

    # Fold sharply back onto itself -> must reduce self distance or hit env.
    q_self_fold = np.array([0.0, 0.1, 0.0, 2.12, 0.0, -0.7, 0.0], dtype=float)
    rep_fold = checker.check_configuration(q_self_fold, env_margin=0.04, self_margin=0.015)
    assert rep_fold.min_self_dist < rep_safe.min_self_dist


def test_link_com_boxes_contain_nominal_coms_and_export_urdf_roundtrips(tmp_path):
    dynamics = load_reduced_nero_dynamics(DEFAULT_NERO_URDF, include_motor_dynamics=False)
    boxes = link_com_boxes_from_stl(DEFAULT_NERO_URDF, include_d405=True)
    assert len(boxes) == 7
    for idx, (p_min, p_max) in enumerate(boxes, start=1):
        com = np.asarray(dynamics.robot.model.inertias[idx].lever, dtype=float)
        assert np.all(com >= p_min)
        assert np.all(com <= p_max)

    nom = dynamics.dynamic_parameter_vector()
    out_urdf = export_identified_urdf(tmp_path / "nero_id.urdf", nom)
    assert out_urdf.exists()
    reloaded = load_reduced_nero_dynamics(out_urdf, include_motor_dynamics=False)
    np.testing.assert_allclose(reloaded.dynamic_parameter_vector(), nom, atol=1e-6)
