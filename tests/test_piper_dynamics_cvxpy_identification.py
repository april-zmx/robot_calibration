import importlib.util
from pathlib import Path
import json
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


def test_limit_sample_count_keeps_time_aligned_subset():
    module = load_example_module()
    dataset = {
        "time": np.array([0.0, 0.1, 0.2, 0.3, 0.4]),
        "q": np.arange(30, dtype=float).reshape(5, 6),
        "qd": np.arange(30, dtype=float).reshape(5, 6) + 100.0,
        "tau": np.arange(30, dtype=float).reshape(5, 6) + 200.0,
        "sample_rate": np.array(10.0),
    }

    limited = module.limit_sample_count(dataset, max_samples=3)

    np.testing.assert_allclose(limited["time"], np.array([0.0, 0.2, 0.4]))
    np.testing.assert_allclose(limited["q"], dataset["q"][[0, 2, 4]])
    np.testing.assert_allclose(limited["qd"], dataset["qd"][[0, 2, 4]])
    np.testing.assert_allclose(limited["tau"], dataset["tau"][[0, 2, 4]])
    assert float(limited["sample_rate"]) == 5.0


def test_main_uses_torque_driven_identifier(monkeypatch, tmp_path):
    module = load_example_module()
    collection = tmp_path / "piper_excitation_collection.npz"
    collection.touch()
    captured: dict[str, object] = {}

    dataset = {
        "time": np.array([0.0, 0.5]),
        "q": np.zeros((2, 6)),
        "qd_raw": np.zeros((2, 6)),
        "qd": np.zeros((2, 6)),
        "qdd_pre_filter": np.zeros((2, 6)),
        "qdd": np.zeros((2, 6)),
        "tau_raw": np.arange(12, dtype=float).reshape(2, 6),
        "tau": np.arange(12, dtype=float).reshape(2, 6),
        "sample_rate": np.array(100.0),
    }

    class FakeBaseParameters:
        num_base_params = 4
        num_dep_params = 2
        base_parameters = np.array([1.0, 2.0, 3.0, 4.0])

        class _Mapping:
            rank = 4

            @staticmethod
            def base_parameter_vector(parameters):
                return np.asarray(parameters[:4], dtype=float)

            @staticmethod
            def sort_parameters(parameters):
                return np.asarray(parameters[:6], dtype=float)

        mapping = _Mapping()

    class FakeDynamicsModel:
        def dynamic_parameter_vector(self):
            return np.arange(60, dtype=float)

        def extract_base_parameters(self, sample_count, *, rng):
            captured["base_sample_count"] = sample_count
            captured["rng_type"] = type(rng).__name__
            return FakeBaseParameters()

    class FakeResult:
        base_parameters = np.array([10.0, 20.0, 30.0, 40.0])
        full_parameters = np.arange(60, dtype=float) + 100.0
        friction_parameters = np.arange(18, dtype=float) + 200.0
        observation_matrix = np.arange(264, dtype=float).reshape(12, 22)
        measured_torque = np.arange(12, dtype=float)
        predicted_torque = np.arange(12, dtype=float)
        objective_value = 1.5
        status = "optimal"
        success = True

    class FakeIdentifier:
        def __init__(self, dynamics, base_parameters):
            captured["identifier_init"] = (dynamics, base_parameters)

        def identify(
            self,
            calibration_dataset,
            *,
            method,
            solver,
            mass_error_range,
            freeze_full_parameter_indices,
        ):
            captured["identify_kwargs"] = {
                "dataset_type": type(calibration_dataset).__name__,
                "method": method,
                "solver": solver,
                "mass_error_range": mass_error_range,
                "freeze_full_parameter_indices": tuple(freeze_full_parameter_indices),
            }
            return FakeResult()

    monkeypatch.setattr(module, "build_dataset", lambda *_args, **_kwargs: dataset)
    monkeypatch.setattr(module.PinocchioDynamicsModel, "from_urdf", lambda *_args, **_kwargs: FakeDynamicsModel())
    monkeypatch.setattr(module, "TorqueDrivenBaseDynamicsIdentifier", FakeIdentifier)
    monkeypatch.setattr(module, "save_filter_comparison_plots", lambda **_kwargs: ["filter.png"])
    monkeypatch.setattr(module, "save_torque_plots", lambda *_args, **_kwargs: ["torque.png"])

    exit_code = module.main(
        [
            "--data-dir",
            str(tmp_path),
            "--urdf",
            str(tmp_path / "robot.urdf"),
            "--output-dir",
            str(tmp_path / "out"),
            "--solver",
            "CLARABEL",
            "--freeze-full-parameter-indices",
            "4",
            "6",
        ]
    )

    assert exit_code == 0
    assert captured["base_sample_count"] == 1000
    assert captured["rng_type"] == "Generator"
    assert captured["identify_kwargs"] == {
        "dataset_type": "CalibrationDataset",
        "method": "sdp",
        "solver": "CLARABEL",
        "mass_error_range": 0.25,
        "freeze_full_parameter_indices": (4, 6),
    }
    assert (tmp_path / "out" / "summary.json").exists()


def test_main_retries_with_fallback_solver(monkeypatch, tmp_path):
    module = load_example_module()
    collection = tmp_path / "piper_excitation_collection.npz"
    collection.touch()
    captured: dict[str, object] = {"solver_attempts": []}

    dataset = {
        "time": np.array([0.0, 0.5]),
        "q": np.zeros((2, 6)),
        "qd_raw": np.zeros((2, 6)),
        "qd": np.zeros((2, 6)),
        "qdd_pre_filter": np.zeros((2, 6)),
        "qdd": np.zeros((2, 6)),
        "tau_raw": np.arange(12, dtype=float).reshape(2, 6),
        "tau": np.arange(12, dtype=float).reshape(2, 6),
        "sample_rate": np.array(100.0),
    }

    class FakeBaseParameters:
        num_base_params = 4
        num_dep_params = 2
        base_parameters = np.array([1.0, 2.0, 3.0, 4.0])

        class _Mapping:
            rank = 4

            @staticmethod
            def base_parameter_vector(parameters):
                return np.asarray(parameters[:4], dtype=float)

            @staticmethod
            def sort_parameters(parameters):
                return np.asarray(parameters[:6], dtype=float)

        mapping = _Mapping()

    class FakeDynamicsModel:
        def dynamic_parameter_vector(self):
            return np.arange(60, dtype=float)

        def extract_base_parameters(self, sample_count, *, rng):
            return FakeBaseParameters()

    class FakeResult:
        base_parameters = np.array([10.0, 20.0, 30.0, 40.0])
        full_parameters = np.arange(60, dtype=float) + 100.0
        friction_parameters = np.arange(18, dtype=float) + 200.0
        observation_matrix = np.arange(264, dtype=float).reshape(12, 22)
        measured_torque = np.arange(12, dtype=float)
        predicted_torque = np.arange(12, dtype=float)
        objective_value = 1.5
        status = "optimal"
        success = True

    class FakeIdentifier:
        def __init__(self, dynamics, base_parameters):
            del dynamics, base_parameters

        def identify(
            self,
            calibration_dataset,
            *,
            method,
            solver,
            mass_error_range,
            freeze_full_parameter_indices,
        ):
            del calibration_dataset, method, mass_error_range, freeze_full_parameter_indices
            captured["solver_attempts"].append(solver)
            if solver == "CLARABEL":
                raise module.cp.SolverError("clarabel failed")
            return FakeResult()

    monkeypatch.setattr(module, "build_dataset", lambda *_args, **_kwargs: dataset)
    monkeypatch.setattr(module.PinocchioDynamicsModel, "from_urdf", lambda *_args, **_kwargs: FakeDynamicsModel())
    monkeypatch.setattr(module, "TorqueDrivenBaseDynamicsIdentifier", FakeIdentifier)
    monkeypatch.setattr(module, "save_filter_comparison_plots", lambda **_kwargs: ["filter.png"])
    monkeypatch.setattr(module, "save_torque_plots", lambda *_args, **_kwargs: ["torque.png"])

    exit_code = module.main(
        [
            "--data-dir",
            str(tmp_path),
            "--urdf",
            str(tmp_path / "robot.urdf"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )

    assert exit_code == 0
    assert captured["solver_attempts"] == ["CLARABEL", "SCS"]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["solver_request"] == "auto"
    assert summary["solver"] == "SCS"
