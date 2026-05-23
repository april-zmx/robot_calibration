import importlib.util
from pathlib import Path
import sys

import numpy as np


def load_example_module():
    path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "piper"
        / "piper_dynamics_cvxpy_identification.py"
    )
    spec = importlib.util.spec_from_file_location(
        "piper_dynamics_cvxpy_identification",
        path,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_build_dataset_keeps_raw_and_filtered_signals(monkeypatch, tmp_path):
    module = load_example_module()
    collection = tmp_path / "piper_excitation_collection.npz"
    time = np.array([0.0, 0.5, 1.0, 1.5])
    q = np.arange(24, dtype=float).reshape(4, 6)
    qd = np.arange(24, dtype=float).reshape(4, 6) + 100.0
    tau = np.arange(24, dtype=float).reshape(4, 6) + 200.0
    command_time = np.array([0.0, 0.5, 1.0, 1.5])
    command_phase = np.array([0, 1, 1, 2])
    np.savez(
        collection,
        left_feedback_time=time,
        left_feedback_position=q,
        left_feedback_velocity=qd,
        left_feedback_effort=tau,
        left_command_time=command_time,
        left_command_phase=command_phase,
    )

    monkeypatch.setattr(
        module,
        "lowpass_zero_phase",
        lambda signal, **_: np.asarray(signal, dtype=float) + 10.0,
    )
    monkeypatch.setattr(
        module,
        "central_difference",
        lambda _time, signal: np.asarray(signal, dtype=float) + 100.0,
    )

    dataset = module.build_dataset(collection, cutoff_hz=8.0, edge_trim_sec=0.0)

    expected_qd_raw = qd[1:3]
    expected_tau_raw = tau[1:3]
    expected_qd_filtered = expected_qd_raw + 10.0
    expected_qdd_pre_filter = expected_qd_filtered + 100.0
    expected_qdd_filtered = expected_qdd_pre_filter + 10.0
    expected_tau_filtered = expected_tau_raw + 10.0

    np.testing.assert_allclose(dataset["qd_raw"], expected_qd_raw)
    np.testing.assert_allclose(dataset["qd"], expected_qd_filtered)
    np.testing.assert_allclose(dataset["qdd_pre_filter"], expected_qdd_pre_filter)
    np.testing.assert_allclose(dataset["qdd"], expected_qdd_filtered)
    np.testing.assert_allclose(dataset["tau_raw"], expected_tau_raw)
    np.testing.assert_allclose(dataset["tau"], expected_tau_filtered)


def test_save_filter_comparison_plots_writes_expected_files(tmp_path):
    module = load_example_module()
    time = np.linspace(0.0, 1.0, 5)
    qd_raw = np.tile(time[:, None], (1, 6))
    qd_filtered = qd_raw * 0.8
    qdd_pre_filter = qd_raw * 2.0
    qdd_filtered = qdd_pre_filter * 0.7
    tau_raw = qd_raw * 3.0
    tau_filtered = tau_raw * 0.9

    outputs = module.save_filter_comparison_plots(
        output_dir=tmp_path,
        time=time,
        qd_raw=qd_raw,
        qd_filtered=qd_filtered,
        qdd_pre_filter=qdd_pre_filter,
        qdd_filtered=qdd_filtered,
        tau_raw=tau_raw,
        tau_filtered=tau_filtered,
    )

    assert outputs == [
        "piper_velocity_filter_comparison.png",
        "piper_acceleration_filter_comparison.png",
        "piper_torque_filter_comparison.png",
    ]
    for name in outputs:
        assert (tmp_path / name).exists()
