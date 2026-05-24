# Repository Features

## Overview

`robot_calibration` 现在按两层边界组织：

- `src/robot_calibration`
  通用标定库。这里放与具体机器人无关的可复用能力。
- `examples/`
  机器人专用脚本、数据格式适配和端到端工作流。这里可以放 UR、Piper 这类定制化流程，而不把特例沉到核心库。

这份文档描述的是当前仓库真实可用的能力快照，不是历史设计草稿。

## Current Package Layout

```text
src/robot_calibration/
  cli/
  data/
  dynamics/
  filtering/
  kinematics/
  metrics/
  models/
  trajectory/

examples/
  reference_ur/
  piper/
  kinematics_2r.py
  dynamics_ols.py
  matlab_reference_consistency.py
```

## Core Library Features

### 1. Data Models

Files:

- `src/robot_calibration/data/dataset.py`

Current capabilities:

- `CalibrationDataset` stores:
  - `time`
  - `positions`
  - `velocities`
  - `accelerations`
  - `torques`
  - `currents`
  - `desired_currents`
  - `desired_torques`
- Validates timestamp monotonicity and array shape consistency.
- Supports cropping by index range.

Notes:

- The core package now exposes the generic dataset container only.
- Robot-specific CSV parsing is intentionally kept under `examples/`.

### 2. Generic Filtering And Preprocessing

Files:

- `src/robot_calibration/filtering/butterworth.py`
- `src/robot_calibration/filtering/differentiation.py`
- `src/robot_calibration/filtering/pipeline.py`

Current capabilities:

- Zero-phase Butterworth low-pass filtering via `scipy.signal.filtfilt`.
- Central-difference derivative estimation.
- Generic dataset preprocessing pipeline that:
  - filters joint velocities
  - estimates accelerations from filtered velocities
  - filters currents, desired currents, and desired torques
- Returns new datasets instead of mutating inputs.

Notes:

- Reference-workflow-specific preprocessing is no longer part of the core filtering package.
- The UR10e notebook-style preprocessing helper lives in `examples/reference_ur/common.py`.

### 3. Kinematics

Files:

- `src/robot_calibration/kinematics/dh.py`
- `src/robot_calibration/kinematics/calibration.py`

Current capabilities:

- Standard DH parameter representation.
- Forward kinematics for serial chains.
- Least-squares calibration of selected DH offsets.
- Small synthetic runnable example in `examples/kinematics_2r.py`.

### 4. Dynamics Building Blocks

Files:

- `src/robot_calibration/dynamics/observation.py`
- `src/robot_calibration/dynamics/observation_builders.py`
- `src/robot_calibration/dynamics/friction.py`
- `src/robot_calibration/dynamics/base_parameters.py`
- `src/robot_calibration/dynamics/identification.py`
- `src/robot_calibration/dynamics/current_identification.py`
- `src/robot_calibration/dynamics/constrained_identification.py`
- `src/robot_calibration/dynamics/cvxpy_identification.py`
- `src/robot_calibration/dynamics/validation.py`

Current capabilities:

- Linear friction regressor with viscous, Coulomb, and offset terms.
- Shared observation-matrix builders for stacked regressor assembly.
- QR-based base-parameter extraction.
- Ordinary least squares parameter identification.
- Bounded least squares with simple lower and upper bounds.
- CVXPY-based constrained least squares with:
  - nonnegative parameter constraints
  - mass bounds
  - pseudo-inertia semidefinite constraints
- Torque prediction and residual validation helpers.

### 5. Current-Driven Dynamics Workflow

Files:

- `src/robot_calibration/dynamics/current_identification.py`

Current capabilities:

- Converts motor currents to joint torques through drive gains.
- Builds current-driven observation matrices from `q`, `qd`, `qdd`.
- Optionally appends friction regressors.
- Supports `ols`, `bounded`, and `cvxpy` identification modes.

Notes:

- This module is generic. It does not assume a particular robot log format.
- Robot-specific CSV parsing and default gains belong in `examples/`.

### 6. Pinocchio Integration

Files:

- `src/robot_calibration/dynamics/pinocchio_adapter.py`
- `src/robot_calibration/dynamics/pinocchio_model.py`
- `src/robot_calibration/dynamics/pinocchio_identification.py`
- `src/robot_calibration/dynamics/pinocchio_dynamics.py`

Current capabilities:

- Pinocchio-backed inverse-dynamics regressor wrapper.
- URDF-based model construction helpers.
- Model-only URDF loading for workflows that do not need mesh geometry.
- Optional reflected motor inertia columns.
- Base-parameter extraction from sampled Pinocchio regressors.
- Current-driven and torque-driven base-dynamics identification wrappers.
- Compatibility re-exports through `pinocchio_dynamics.py`.

Parameter block layout:

```text
[m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz]
```

When motor dynamics are enabled, each joint contributes one extra reflected
motor inertia parameter:

```text
[m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz, Im]
```

Notes:

- `pinocchio` is now treated as a required dependency in this repository.
- Reference UR and Piper workflows use these generic Pinocchio helpers from `examples/`.

### 7. Excitation Trajectory Generation And Optimization

Files:

- `src/robot_calibration/trajectory/fourier.py`
- `src/robot_calibration/trajectory/optimization.py`

Current capabilities:

- Fourier-series excitation trajectory generation.
- Fifth-order boundary correction for rest-to-rest trajectories.
- Mixed trajectory sampling for `q`, `qd`, `qdd`.
- Class-based trajectory APIs:
  - `FourierExcitationTrajectory`
  - `FifthOrderBoundaryPolynomial`
  - `MixedExcitationTrajectory`
  - `ExcitationTrajectoryGenerator`
- `pymoo`-backed condition-number optimization with:
  - joint position limits
  - joint velocity limits
  - joint acceleration limits
- Observation-matrix metrics for structurally rank-deficient regressors.

Notes:

- `pymoo` is treated as a required dependency here.
- The trajectory optimizer is generic; robot-specific URDF workflows belong in `examples/`.

### 8. Metrics

Files:

- `src/robot_calibration/metrics/errors.py`

Current capabilities:

- RMSE helpers.
- Relative residual error.
- Observation matrix condition number.

### 9. Generic CLI

Files:

- `src/robot_calibration/cli/parser.py`
- `src/robot_calibration/cli/demos.py`
- `src/robot_calibration/cli/helpers.py`
- `src/robot_calibration/cli/main.py`

Current commands:

- `robot-calib kinematics-demo`
- `robot-calib dynamics-demo`
- `robot-calib current-dynamics-demo`

Notes:

- The packaged CLI is intentionally generic.
- Robot-specific workflows such as UR reference identification now live in `examples/`, not in the installed CLI surface.

## Example Workflows

### 1. Generic Smoke Examples

Files:

- `examples/kinematics_2r.py`
- `examples/dynamics_ols.py`

Current capabilities:

- Minimal runnable demonstrations of the core library.
- Useful as fast smoke tests after refactors.

### 2. Reference UR Workflow

Files:

- `examples/reference_ur/common.py`
- `examples/reference_ur/identify_ur_current.py`
- `examples/matlab_reference_consistency.py`

Current capabilities:

- Loads UR-style current-identification CSV logs.
- Reproduces the notebook-style UR10e preprocessing path.
- Runs current-driven dynamics identification from a UR-flavored dataset.
- Compares Python outputs against reference notebook / MATLAB artifacts when available.

Notes:

- These scripts are intentionally example-level because they depend on a specific CSV layout, reference gains, and external reference assets.

### 3. Piper Workflow

Files:

- `examples/piper/piper_excitation_trajectory.py`
- `examples/piper/piper_rviz_visualization.py`
- `examples/piper/run_piper_excitation_collection.py`
- `examples/piper/piper_dynamics_cvxpy_identification.py`

Current capabilities:

- Generates a Piper excitation trajectory from URDF.
- Saves trajectory arrays, summary metadata, and plots.
- Provides an RViz helper for offline visualization.
- Replays the excitation trajectory through `piper_ros` and records command and feedback data.
- Runs constrained dynamics identification on collected Piper data.
- Ships a repository-local sample data directory for example-scale verification.

Notes:

- ROS2 and real-robot assumptions are kept inside the Piper examples instead of the core package.
- The identification example now supports an example-friendly `--solver auto` mode and capped sample count for faster local verification.

## Test Coverage

Files under `tests/` currently cover:

- dataset validation and cropping
- generic filtering and differentiation
- kinematics
- dynamics identification helpers
- constrained and CVXPY-based identification
- trajectory generation and optimization
- metrics
- generic CLI smoke tests
- Pinocchio adapter and workflow behavior
- generic smoke examples
- reference UR helpers and workflow entrypoints
- Piper example helpers and entrypoints

## Current Limitations

- The public API is still a mix of dataclasses, function helpers, and workflow wrappers.
- Robot-specific workflows are runnable, but they are still script-first rather than packaged application modules.
- The generic CLI intentionally exposes only demos; there is not yet a polished installed workflow command set for real datasets.
- Some higher-level documentation still trails the codebase and needs periodic cleanup as the boundary between `src` and `examples` evolves.

## Recommended Entry Points

For day-to-day use, start with:

- `README.md` for quickstart and repository structure
- `examples/README.md` for workflow discovery
- `src/robot_calibration/dynamics/__init__.py` and `src/robot_calibration/trajectory/__init__.py` for core reusable APIs
- `docs/roadmap.md` for likely next refactors
