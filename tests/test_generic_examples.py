import subprocess
import sys
from pathlib import Path


def run_example(*relative_path: str):
    path = Path(__file__).resolve().parents[1].joinpath(*relative_path)
    return subprocess.run(
        [sys.executable, str(path)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_kinematics_2r_example_runs():
    result = run_example("examples", "kinematics_2r.py")

    assert result.returncode == 0
    assert "kinematics residual rmse" in result.stdout


def test_dynamics_ols_example_runs():
    result = run_example("examples", "dynamics_ols.py")

    assert result.returncode == 0
    assert "dynamics residual rmse" in result.stdout
