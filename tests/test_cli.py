import subprocess
import sys

def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "robot_calibration.cli.main", *args],
        check=False,
        capture_output=True,
        text=True,
    )


def test_cli_help():
    result = run_cli("--help")

    assert result.returncode == 0
    assert "kinematics-demo" in result.stdout
    assert "dynamics-demo" in result.stdout
    assert "identify-ur-current" not in result.stdout


def test_cli_kinematics_demo():
    result = run_cli("kinematics-demo")

    assert result.returncode == 0
    assert "kinematics residual rmse" in result.stdout


def test_cli_dynamics_demo():
    result = run_cli("dynamics-demo")

    assert result.returncode == 0
    assert "dynamics residual rmse" in result.stdout


def test_cli_current_dynamics_demo():
    result = run_cli("current-dynamics-demo")

    assert result.returncode == 0
    assert "current-driven dynamics residual rmse" in result.stdout
