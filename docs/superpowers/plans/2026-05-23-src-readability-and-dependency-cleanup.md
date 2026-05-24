# Src Readability And Dependency Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Current repo note:** The implemented refactor path ended up treating `pinocchio`, `cvxpy`, `scipy`, and `pymoo` as required dependencies, and moved robot-specific workflows into `examples/`. The two identified higher-priority solver-correctness changes were intentionally deferred.

**Goal:** Make `src/robot_calibration` easier to read and safer to maintain by fixing solver correctness issues, clarifying dependency policy, and splitting oversized modules along responsibility boundaries.

**Architecture:** Keep the public API stable while tightening internal boundaries. First fix the numerics and test harness so behavior is trustworthy, then centralize dependency-loading rules, and only after that split large files such as `pinocchio_dynamics.py` and `cli/main.py` into smaller modules with one clear responsibility each.

**Tech Stack:** Python 3.10+, NumPy, SciPy, CVXPY, Pinocchio, pymoo, pytest.

---

## File Structure

- Modify: `pyproject.toml`
  - Remove ambiguous test-path setup and make the dependency contract explicit.
- Modify: `src/robot_calibration/dynamics/constrained_identification.py`
  - Replace the incorrect clipped-OLS fallback with a mathematically valid bounded-solver policy.
- Modify: `src/robot_calibration/dynamics/pinocchio_dynamics.py`
  - Replace normal-equation solves with stable least-squares helpers.
  - Narrow the physical-consistency API so it cannot be combined with incompatible base-parameter projections.
- Modify: `src/robot_calibration/dynamics/current_identification.py`
  - Separate observation-matrix assembly from solver selection and enforce constraint preconditions.
- Modify: `src/robot_calibration/dynamics/base_parameters.py`
  - Align optional-import behavior with the final SciPy policy.
- Modify: `src/robot_calibration/kinematics/calibration.py`
  - Align SciPy import policy with packaging.
- Modify: `src/robot_calibration/trajectory/optimization.py`
  - Align `pymoo` import policy with packaging and reduce fallback noise if `pymoo` remains required.
- Modify: `src/robot_calibration/cli/main.py`
  - Split parser creation, demo commands, and dataset-identification workflow helpers.
- Create: `src/robot_calibration/cli/commands/`
  - Move concrete subcommands into focused modules if the CLI split is approved.
- Create: `src/robot_calibration/dynamics/solvers.py`
  - Shared OLS / bounded / CVXPY wrappers, if solver logic is extracted from workflow modules.
- Create: `src/robot_calibration/dynamics/observation_builders.py`
  - Shared stacked-regressor assembly helpers, if duplication is removed.
- Modify: `tests/test_constrained_identification.py`
  - Add a counterexample proving that clipping unconstrained OLS is not a valid bounded least-squares solver.
- Modify: `tests/test_pinocchio_dynamics_workflow.py`
  - Add rank-deficient least-squares coverage and guard optional-dependency tests with `pytest.importorskip`.
- Create: `tests/test_current_identification.py`
  - Cover `physical_consistency` with and without `base_mapping`.
- Modify: `tests/test_imports.py`
  - Assert the package and CLI import cleanly under the chosen dependency policy.

---

### Task 1: Stabilize Test And Dependency Contract

**Files:**
- Modify: `pyproject.toml`
- Modify: `tests/test_imports.py`
- Modify: `tests/test_pinocchio_dynamics_workflow.py`
- Modify: `README.md`

- [ ] **Step 1: Write failing environment tests**

Cover:

- plain `pytest` collection in a fresh environment
- optional-dependency tests skipping cleanly when `cvxpy` is missing
- import behavior for modules that are supposed to work without Pinocchio or CVXPY

- [ ] **Step 2: Run tests to verify current failures**

Run: `PYTHONPATH=src python3 -m pytest tests/test_imports.py tests/test_pinocchio_dynamics_workflow.py -v`

Expected:

- a warning or failure around unsupported `pythonpath` config
- unguarded optional-dependency tests failing when `cvxpy` is absent

- [ ] **Step 3: Choose and implement one dependency policy**

Pick one path and apply it consistently:

- `scipy` and `pymoo` are hard dependencies: import them normally, remove local fallback branches, and document editable install before testing.
- `scipy` and/or `pymoo` are optional: move them to extras, keep lazy imports, and make error messages uniform.

Also remove the unsupported `pythonpath = ["src"]` assumption unless the repo explicitly adds the plugin that owns that setting.

- [ ] **Step 4: Re-run the import and smoke tests**

Run: `PYTHONPATH=src python3 -m pytest tests/test_imports.py tests/test_constrained_identification.py -v`

Expected: PASS with no unsupported-config warning and with clear optional-dependency behavior.

---

### Task 2: Fix Solver Correctness Before Refactoring

**Files:**
- Modify: `src/robot_calibration/dynamics/constrained_identification.py`
- Modify: `src/robot_calibration/dynamics/pinocchio_dynamics.py`
- Modify: `tests/test_constrained_identification.py`
- Modify: `tests/test_pinocchio_dynamics_workflow.py`

- [ ] **Step 1: Write failing bounded-solver and rank-deficiency tests**

Add tests for:

- a bounded least-squares counterexample where `np.clip(np.linalg.lstsq(...))` is not optimal
- a rank-deficient observation matrix for `_BaseDynamicsIdentifier.identify(method="least_square")`

- [ ] **Step 2: Run the focused tests to verify they fail**

Run: `PYTHONPATH=src python3 -m pytest tests/test_constrained_identification.py tests/test_pinocchio_dynamics_workflow.py -v`

Expected:

- bounded fallback test fails under the clip-based implementation
- least-square workflow fails or raises `LinAlgError` on a singular normal matrix

- [ ] **Step 3: Implement stable solver behavior**

Make these changes:

- replace the clip-based fallback with a valid policy, such as:
  - requiring SciPy for bounded solves and failing loudly when absent, or
  - implementing a real bounded-solver fallback with well-defined guarantees
- replace `np.linalg.solve(Y.T @ Y, Y.T @ tau)` with `np.linalg.lstsq(Y, tau, rcond=None)` or a shared OLS helper that reports rank and residuals

- [ ] **Step 4: Re-run solver tests**

Run: `PYTHONPATH=src python3 -m pytest tests/test_constrained_identification.py tests/test_pinocchio_dynamics_workflow.py -v`

Expected: PASS for both bounded-solver correctness and singular-matrix least-squares handling.

---

### Task 3: Tighten Physical-Consistency And Base-Parameter APIs

**Files:**
- Modify: `src/robot_calibration/dynamics/current_identification.py`
- Modify: `src/robot_calibration/dynamics/cvxpy_identification.py`
- Create: `tests/test_current_identification.py`

- [ ] **Step 1: Write failing API-contract tests**

Cover:

- `physical_consistency=True` with `method!="cvxpy"` raises a clear error
- `physical_consistency=True` with `base_mapping is not None` raises a clear error, or reconstructs full blocks through an explicit full-parameter path if that design is preferred
- physical blocks align exactly with the intended inertial block width

- [ ] **Step 2: Run tests to verify current ambiguity**

Run: `PYTHONPATH=src python3 -m pytest tests/test_current_identification.py -v`

Expected: FAIL because the current implementation builds pseudo-inertia blocks from `dynamic_width`, which may already be base-projected.

- [ ] **Step 3: Implement one explicit contract**

Preferred contract:

- forbid `physical_consistency=True` when `base_mapping` is supplied, with a precise `ValueError`

Alternative contract:

- reconstruct or solve in the full dynamic-parameter space first, then project only for reporting

- [ ] **Step 4: Re-run the API tests**

Run: `PYTHONPATH=src python3 -m pytest tests/test_current_identification.py -v`

Expected: PASS with unambiguous behavior.

---

### Task 4: Reduce Local Import Noise And Split Oversized Modules

**Files:**
- Modify: `src/robot_calibration/dynamics/pinocchio_dynamics.py`
- Modify: `src/robot_calibration/cli/main.py`
- Modify: `src/robot_calibration/trajectory/optimization.py`
- Modify: `src/robot_calibration/dynamics/base_parameters.py`
- Modify: `src/robot_calibration/kinematics/calibration.py`
- Create: `src/robot_calibration/dynamics/dependency_loaders.py`
- Create: `src/robot_calibration/cli/commands/*.py`

- [ ] **Step 1: Write or update import-behavior tests**

Cover:

- importing `robot_calibration.dynamics`
- importing `robot_calibration.trajectory`
- calling CLI help

under the chosen dependency policy from Task 1.

- [ ] **Step 2: Split one responsibility at a time**

Suggested extraction order:

1. move solver helpers out of `pinocchio_dynamics.py`
2. move observation-matrix assembly helpers out of workflow modules
3. move CLI subcommands out of `cli/main.py`
4. centralize optional dependency loaders instead of scattering inline imports

- [ ] **Step 3: Keep public exports stable**

Re-export moved symbols from package `__init__.py` modules so downstream imports do not break during the refactor.

- [ ] **Step 4: Run the targeted module suites**

Run: `PYTHONPATH=src python3 -m pytest tests/test_imports.py tests/test_cli.py tests/test_trajectory_optimization.py tests/test_pinocchio_dynamics_workflow.py -v`

Expected: PASS with cleaner module responsibilities and no accidental import regressions.

---

### Task 5: Full Regression And Documentation Pass

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/plans/2026-05-23-src-readability-and-dependency-cleanup.md`
- Modify: any touched test files

- [ ] **Step 1: Run the full suite**

Run: `PYTHONPATH=src python3 -m pytest -v`

Expected: PASS.

- [ ] **Step 2: Update contributor guidance**

Document:

- required vs optional dependencies
- standard local test command
- which modules intentionally use lazy imports and why

- [ ] **Step 3: Commit in reviewable slices**

Suggested commits:

- `test: stabilize pytest environment and optional dependency guards`
- `fix: use numerically stable identification solvers`
- `refactor: split dynamics workflows and centralize dependency loaders`
- `refactor: split cli command handlers`

---

## Notes

- Do not refactor file boundaries before locking down solver behavior and tests.
- Keep lazy imports only where they enforce an explicit optional-dependency boundary.
- Prefer small, named helpers over long workflow methods that mix validation, matrix assembly, solving, and reporting.
