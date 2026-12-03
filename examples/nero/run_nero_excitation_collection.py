"""Execute a collision-free Nero excitation trajectory via official agx_arm_ros and record ID data.

Start official ``agx_arm_ros`` first, for example::

    source /opt/ros/humble/setup.bash
    source ~/robotics/agilex/agx_arm_ws/install/setup.bash
    ros2 launch agx_arm_ctrl start_single_agx_arm.launch.py \\
        can_port:=can_nero \\
        arm_type:=nero \\
        effector_type:=agx_gripper \\
        pub_rate:=200 \\
        speed_percent:=100

Then dry-run this script first (no ``--execute``), verify the printed scaled
velocity/acceleration/step summary, and run with ``--execute --rate-scale 0.3``
to step up speed progressively.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


PHASE_RAMP = 0
PHASE_TRAJECTORY = 1
PHASE_SETTLE = 2

PHASE_NAMES = {
    PHASE_RAMP: "ramp",
    PHASE_TRAJECTORY: "trajectory",
    PHASE_SETTLE: "settle",
}

DEFAULT_JOINT_NAMES = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
)
NERO_POSITION_LIMITS = np.array(
    [
        [-2.70526, 2.70526],
        [-1.74, 1.74],
        [-2.75, 2.75],
        [-1.01, 2.14],
        [-2.75, 2.75],
        [-0.73, 0.95],
        [-1.5707963, 1.5707963],
    ],
    dtype=float,
)


@dataclass(frozen=True)
class ScaledTrajectory:
    time: NDArray[np.float64]
    q: NDArray[np.float64]  # shape (N, 7)
    qd: NDArray[np.float64]  # shape (N, 7)
    qdd: NDArray[np.float64]  # shape (N, 7)
    cycle_index: NDArray[np.int64]  # shape (N,)
    joint_names: list[str]
    q0: NDArray[np.float64]
    rate_scale: float
    amp_scale: float
    cycles: int
    collision_audit_passed: bool | None


@dataclass
class NeroRecorder:
    joint_names: list[str]
    command_time: list[float]
    command_phase: list[int]
    command_cycle: list[int]
    command_trajectory_index: list[int]
    command_position: list[list[float]]
    feedback_time: list[float]
    feedback_ros_time: list[float]
    feedback_position: list[list[float]]
    feedback_velocity: list[list[float]]
    feedback_effort: list[list[float]]
    feedback_gripper_width: list[float]
    status_time: list[float]
    status_ctrl_mode: list[int]
    status_arm_status: list[int]
    status_mode_feedback: list[int]
    status_motion_status: list[int]
    status_any_angle_limit: list[int]
    status_any_comm_error: list[int]
    last_feedback_position: NDArray[np.float64] | None = None
    last_feedback_monotonic: float | None = None
    last_arm_status: int = 0
    last_mode_feedback: int = -1
    last_angle_limit_fault: bool = False
    last_comm_fault: bool = False

    @classmethod
    def create(cls, joint_names: list[str]) -> "NeroRecorder":
        return cls(
            joint_names=joint_names,
            command_time=[],
            command_phase=[],
            command_cycle=[],
            command_trajectory_index=[],
            command_position=[],
            feedback_time=[],
            feedback_ros_time=[],
            feedback_position=[],
            feedback_velocity=[],
            feedback_effort=[],
            feedback_gripper_width=[],
            status_time=[],
            status_ctrl_mode=[],
            status_arm_status=[],
            status_mode_feedback=[],
            status_motion_status=[],
            status_any_angle_limit=[],
            status_any_comm_error=[],
        )


def _evaluate_mixed_fourier(
    time_s: NDArray[np.float64],
    *,
    q0: NDArray[np.float64],
    sine: NDArray[np.float64],
    cosine: NDArray[np.float64],
    fundamental_frequency: float,
    duration: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Standalone mixed Fourier + 5th-order boundary evaluator (no heavy deps)."""

    def eval_fourier(t: NDArray[np.float64], offset: NDArray[np.float64]):
        qf = np.repeat(offset[:, None], t.size, axis=1)
        qdf = np.zeros_like(qf)
        qddf = np.zeros_like(qf)
        for h in range(1, sine.shape[1] + 1):
            w = fundamental_frequency * h
            s = np.sin(w * t)
            c = np.cos(w * t)
            a = sine[:, h - 1 : h]
            b = cosine[:, h - 1 : h]
            qf = qf + a / w * s - b / w * c
            qdf = qdf + a * c + b * s
            qddf = qddf - a * w * s + b * w * c
        return qf, qdf, qddf

    n_joints = q0.size
    q_s, qd_s, qdd_s = eval_fourier(np.array([0.0]), np.zeros(n_joints))
    q_e, qd_e, qdd_e = eval_fourier(np.array([duration]), np.zeros(n_joints))
    coeffs = np.zeros((n_joints, 6), dtype=float)
    coeffs[:, 0] = q0 - q_s[:, 0]
    coeffs[:, 1] = -qd_s[:, 0]
    coeffs[:, 2] = -0.5 * qdd_s[:, 0]
    sys_mat = np.array(
        [
            [duration**3, duration**4, duration**5],
            [3 * duration**2, 4 * duration**3, 5 * duration**4],
            [6 * duration, 12 * duration**2, 20 * duration**3],
        ],
        dtype=float,
    )
    for j in range(n_joints):
        known_end = coeffs[j, 0] + coeffs[j, 1] * duration + coeffs[j, 2] * duration**2
        known_vel = coeffs[j, 1] + 2.0 * coeffs[j, 2] * duration
        known_acc = 2.0 * coeffs[j, 2]
        rhs = np.array(
            [
                q0[j] - q_e[j, 0] - known_end,
                -qd_e[j, 0] - known_vel,
                -qdd_e[j, 0] - known_acc,
            ],
            dtype=float,
        )
        coeffs[j, 3:] = np.linalg.solve(sys_mat, rhs)

    qf, qdf, qddf = eval_fourier(time_s, np.zeros(n_joints))
    powers = np.vstack([time_s**i for i in range(6)])
    qp = coeffs @ powers
    qdp = (
        coeffs[:, 1:2]
        + 2.0 * coeffs[:, 2:3] * time_s
        + 3.0 * coeffs[:, 3:4] * time_s**2
        + 4.0 * coeffs[:, 4:5] * time_s**3
        + 5.0 * coeffs[:, 5:6] * time_s**4
    )
    qddp = (
        2.0 * coeffs[:, 2:3]
        + 6.0 * coeffs[:, 3:4] * time_s
        + 12.0 * coeffs[:, 4:5] * time_s**2
        + 20.0 * coeffs[:, 5:6] * time_s**3
    )
    return qf + qp, qdf + qdp, qddf + qddp


def load_and_scale_trajectory(
    npz_path: str | Path,
    *,
    rate_scale: float = 0.3,
    amp_scale: float = 1.0,
    cycles: int = 2,
    cmd_hz: float = 100.0,
) -> ScaledTrajectory:
    """Load Nero trajectory NPZ, resample at ``cmd_hz``, and apply rate/amp scaling."""

    if rate_scale <= 0.0 or rate_scale > 1.5:
        raise ValueError("rate_scale must be in (0, 1.5]")
    if amp_scale <= 0.0 or amp_scale > 1.0:
        raise ValueError("amp_scale must be in (0, 1.0]")
    if cycles < 1:
        raise ValueError("cycles must be >= 1")
    if cmd_hz <= 0.0:
        raise ValueError("cmd_hz must be positive")

    data = np.load(npz_path, allow_pickle=True)
    raw_t = np.asarray(data["time"], dtype=float)
    raw_q = np.asarray(data["q"], dtype=float)
    raw_qd = np.asarray(data["qd"], dtype=float) if "qd" in data else np.zeros_like(raw_q)
    raw_qdd = np.asarray(data["qdd"], dtype=float) if "qdd" in data else np.zeros_like(raw_q)
    joint_names = (
        [str(v) for v in data["joint_names"].tolist()]
        if "joint_names" in data
        else list(DEFAULT_JOINT_NAMES)
    )
    if raw_q.shape != (7, raw_t.size):
        raise ValueError(f"expected q shape (7, N), got {raw_q.shape}")
    q0 = (
        np.asarray(data["q0"], dtype=float).reshape(7)
        if "q0" in data
        else raw_q[:, 0].copy()
    )
    base_duration = float(raw_t[-1] - raw_t[0])
    scaled_cycle_duration = base_duration / float(rate_scale)
    n_per_cycle = max(2, int(round(scaled_cycle_duration * cmd_hz)) + 1)
    t_cycle_wall = np.linspace(0.0, scaled_cycle_duration, n_per_cycle, dtype=float)
    t_cycle_nominal = t_cycle_wall * float(rate_scale)

    has_fourier = (
        "sine_coefficients" in data
        and "cosine_coefficients" in data
        and "fundamental_frequency" in data
    )
    if has_fourier:
        q_nom, qd_nom, qdd_nom = _evaluate_mixed_fourier(
            t_cycle_nominal,
            q0=q0,
            sine=np.asarray(data["sine_coefficients"], dtype=float),
            cosine=np.asarray(data["cosine_coefficients"], dtype=float),
            fundamental_frequency=float(data["fundamental_frequency"]),
            duration=base_duration,
        )
    else:
        q_nom = np.vstack([np.interp(t_cycle_nominal, raw_t - raw_t[0], raw_q[j]) for j in range(7)])
        qd_nom = np.vstack([np.interp(t_cycle_nominal, raw_t - raw_t[0], raw_qd[j]) for j in range(7)])
        qdd_nom = np.vstack([np.interp(t_cycle_nominal, raw_t - raw_t[0], raw_qdd[j]) for j in range(7)])

    q_scaled_cycle = q0[:, None] + float(amp_scale) * (q_nom - q0[:, None])
    qd_scaled_cycle = float(amp_scale) * float(rate_scale) * qd_nom
    qdd_scaled_cycle = float(amp_scale) * (float(rate_scale) ** 2) * qdd_nom

    # Validate URDF position limits after scaling.
    if np.any(q_scaled_cycle < NERO_POSITION_LIMITS[:, 0:1] - 1e-6) or np.any(
        q_scaled_cycle > NERO_POSITION_LIMITS[:, 1:2] + 1e-6
    ):
        raise ValueError("scaled trajectory violates Nero URDF joint position limits")

    # Concatenate cycles cleanly (avoid duplicating shared boundary point).
    t_list = []
    q_list = []
    qd_list = []
    qdd_list = []
    c_list = []
    for c_idx in range(cycles):
        start_slice = 0 if c_idx == 0 else 1
        t_list.append(c_idx * scaled_cycle_duration + t_cycle_wall[start_slice:])
        q_list.append(q_scaled_cycle[:, start_slice:].T)
        qd_list.append(qd_scaled_cycle[:, start_slice:].T)
        qdd_list.append(qdd_scaled_cycle[:, start_slice:].T)
        c_list.append(np.full(n_per_cycle - start_slice, c_idx, dtype=np.int64))

    collision_passed: bool | None = None
    summary_candidate = Path(npz_path).with_name(f"{Path(npz_path).stem}_summary.json")
    if summary_candidate.exists():
        try:
            meta = json.loads(summary_candidate.read_text(encoding="utf-8"))
            collision_passed = bool(meta.get("collision_audit", {}).get("passed"))
        except Exception:
            collision_passed = None

    return ScaledTrajectory(
        time=np.concatenate(t_list),
        q=np.vstack(q_list),
        qd=np.vstack(qd_list),
        qdd=np.vstack(qdd_list),
        cycle_index=np.concatenate(c_list),
        joint_names=joint_names,
        q0=q0,
        rate_scale=float(rate_scale),
        amp_scale=float(amp_scale),
        cycles=int(cycles),
        collision_audit_passed=collision_passed,
    )


def build_cosine_ramp(
    *,
    current: NDArray[np.float64],
    target: NDArray[np.float64],
    cmd_hz: float,
    max_vel_rad_s: float = 0.35,
    min_duration_s: float = 2.0,
) -> NDArray[np.float64]:
    """Build a zero-endpoint-velocity cosine ramp from ``current`` to ``target``."""

    cur = np.asarray(current, dtype=float).reshape(-1)
    tgt = np.asarray(target, dtype=float).reshape(-1)
    if cur.shape != tgt.shape:
        raise ValueError("current and target must match shape")
    if max_vel_rad_s <= 0.0:
        raise ValueError("max_vel_rad_s must be positive")
    max_delta = float(np.max(np.abs(tgt - cur)))
    # Cosine interpolation peak velocity is (pi / 2) * max_delta / duration.
    req_duration = (0.5 * math.pi * max_delta) / float(max_vel_rad_s)
    duration = max(float(min_duration_s), req_duration)
    n_samples = max(2, int(math.ceil(duration * cmd_hz)) + 1)
    s = np.linspace(0.0, 1.0, n_samples, dtype=float)[:, None]
    alpha = 0.5 * (1.0 - np.cos(math.pi * s))
    return cur[None, :] + alpha * (tgt - cur)[None, :]


def validate_step_safety(
    positions: NDArray[np.float64],
    *,
    max_step_rad: float,
) -> float:
    """Verify consecutive command delta never exceeds ``max_step_rad``."""

    if positions.shape[0] < 2:
        return 0.0
    max_step = float(np.max(np.abs(np.diff(positions, axis=0))))
    if max_step > max_step_rad:
        raise ValueError(
            f"command step {max_step:.4f} rad exceeds --max-step-rad={max_step_rad:.4f}"
        )
    return max_step


def ros_stamp_to_float(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) / 1e9


def msg_values_by_name(msg: Any, field_name: str, joint_names: list[str]) -> list[float]:
    values = list(getattr(msg, field_name, []))
    msg_names = list(getattr(msg, "name", []))
    if msg_names:
        by_name = {
            str(name): float(values[idx])
            for idx, name in enumerate(msg_names)
            if idx < len(values)
        }
        return [by_name.get(name, math.nan) for name in joint_names]
    return [float(values[idx]) if idx < len(values) else math.nan for idx in range(len(joint_names))]


def msg_scalar_by_name(msg: Any, field_name: str, joint_name: str) -> float:
    values = list(getattr(msg, field_name, []))
    msg_names = list(getattr(msg, "name", []))
    for idx, name in enumerate(msg_names):
        if str(name) == joint_name and idx < len(values):
            return float(values[idx])
    return math.nan


class NeroExcitationRunner:
    """ROS2 excitation playback & data collection controller for AgileX Nero."""

    def __init__(
        self,
        *,
        node: Any,
        joint_state_type: Any,
        command_topic: str,
        joint_names: list[str],
        start_monotonic: float,
        max_step_rad: float,
        max_tracking_error_rad: float,
        feedback_timeout_s: float = 0.30,
    ) -> None:
        self.node = node
        self.joint_state_type = joint_state_type
        self.command_topic = command_topic
        self.joint_names = list(joint_names)
        self.start_monotonic = start_monotonic
        self.max_step_rad = float(max_step_rad)
        self.max_tracking_error_rad = float(max_tracking_error_rad)
        self.feedback_timeout_s = float(feedback_timeout_s)
        self.abort_reason: str | None = None
        self.last_sent_position: NDArray[np.float64] | None = None

        self.recorder = NeroRecorder.create(self.joint_names)
        self.arm_pub = node.create_publisher(joint_state_type, command_topic, 10)
        self.gripper_pub = node.create_publisher(joint_state_type, "/control/joint_states", 10)

        node.create_subscription(
            joint_state_type,
            "/feedback/joint_states",
            self._on_joint_states,
            50,
        )
        try:
            from agx_arm_msgs.msg import AgxArmStatus

            node.create_subscription(
                AgxArmStatus,
                "/feedback/arm_status",
                self._on_arm_status,
                20,
            )
        except ImportError as exc:
            node.get_logger().warning(
                f"agx_arm_msgs unavailable; /feedback/arm_status disabled: {exc}"
            )

    def elapsed(self) -> float:
        return time.monotonic() - self.start_monotonic

    def _on_joint_states(self, msg: Any) -> None:
        now_m = time.monotonic()
        t_rel = now_m - self.start_monotonic
        ros_t = ros_stamp_to_float(msg.header.stamp)
        pos = msg_values_by_name(msg, "position", self.joint_names)
        vel = msg_values_by_name(msg, "velocity", self.joint_names)
        eff = msg_values_by_name(msg, "effort", self.joint_names)
        g_width = msg_scalar_by_name(msg, "position", "gripper")
        self.recorder.feedback_time.append(t_rel)
        self.recorder.feedback_ros_time.append(ros_t)
        self.recorder.feedback_position.append(pos)
        self.recorder.feedback_velocity.append(vel)
        self.recorder.feedback_effort.append(eff)
        self.recorder.feedback_gripper_width.append(g_width)
        self.recorder.last_feedback_position = np.asarray(pos, dtype=float)
        self.recorder.last_feedback_monotonic = now_m

    def _on_arm_status(self, msg: Any) -> None:
        angle_limits = list(getattr(msg, "joint_angle_limit", []))
        comm_status = list(getattr(msg, "communication_status_joint", []))
        any_lim = bool(any(bool(v) for v in angle_limits))
        any_comm = bool(any(bool(v) for v in comm_status))
        arm_st = int(getattr(msg, "arm_status", 0))
        mode_fb = int(getattr(msg, "mode_feedback", -1))
        self.recorder.status_time.append(self.elapsed())
        self.recorder.status_ctrl_mode.append(int(getattr(msg, "ctrl_mode", -1)))
        self.recorder.status_arm_status.append(arm_st)
        self.recorder.status_mode_feedback.append(mode_fb)
        self.recorder.status_motion_status.append(int(getattr(msg, "motion_status", -1)))
        self.recorder.status_any_angle_limit.append(int(any_lim))
        self.recorder.status_any_comm_error.append(int(any_comm))
        self.recorder.last_arm_status = arm_st
        self.recorder.last_mode_feedback = mode_fb
        self.recorder.last_angle_limit_fault = any_lim
        self.recorder.last_comm_fault = any_comm

    def spin_once(self, timeout_sec: float = 0.0) -> None:
        import rclpy

        rclpy.spin_once(self.node, timeout_sec=timeout_sec)

    def spin_sleep(self, duration_sec: float) -> None:
        end_t = time.monotonic() + max(0.0, duration_sec)
        while time.monotonic() < end_t:
            self.spin_once(timeout_sec=min(0.01, end_t - time.monotonic()))

    def sleep_until(self, target_monotonic: float) -> None:
        while True:
            rem = target_monotonic - time.monotonic()
            if rem <= 0.0:
                return
            self.spin_once(timeout_sec=min(0.005, rem))

    def wait_for_ready(self, *, timeout_sec: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if (
                self.node.count_subscribers(self.command_topic) > 0
                and self.recorder.last_feedback_position is not None
                and np.all(np.isfinite(self.recorder.last_feedback_position))
            ):
                break
            self.spin_once(timeout_sec=0.02)
        if self.node.count_subscribers(self.command_topic) == 0:
            raise RuntimeError(
                f"No subscriber on {self.command_topic}. Is agx_arm_ctrl_single running?"
            )
        if self.recorder.last_feedback_position is None or not np.all(
            np.isfinite(self.recorder.last_feedback_position)
        ):
            raise RuntimeError("No valid /feedback/joint_states received for Nero 7 joints")

    def lock_gripper(self, *, width_m: float, force_n: float) -> None:
        msg = self.joint_state_type()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = ["gripper"]
        msg.position = [float(width_m)]
        msg.velocity = []
        msg.effort = [float(force_n)]
        self.gripper_pub.publish(msg)
        self.spin_sleep(0.25)

    def check_watchdog(self, q_cmd: NDArray[np.float64] | None = None) -> None:
        if self.abort_reason is not None:
            raise RuntimeError(self.abort_reason)
        if self.recorder.last_feedback_monotonic is not None:
            age = time.monotonic() - self.recorder.last_feedback_monotonic
            if age > self.feedback_timeout_s:
                raise RuntimeError(f"feedback stalled for {age:.3f}s (> {self.feedback_timeout_s}s)")
        if self.recorder.last_arm_status != 0:
            raise RuntimeError(f"agx_arm_status fault code={self.recorder.last_arm_status}")
        if self.recorder.last_angle_limit_fault:
            raise RuntimeError("joint_angle_limit fault reported on /feedback/arm_status")
        if self.recorder.last_comm_fault:
            raise RuntimeError("joint communication fault reported on /feedback/arm_status")
        if q_cmd is not None and self.recorder.last_feedback_position is not None:
            err = float(np.max(np.abs(q_cmd - self.recorder.last_feedback_position)))
            if err > self.max_tracking_error_rad:
                raise RuntimeError(
                    f"tracking error {err:.3f} rad exceeds --max-tracking-error-rad={self.max_tracking_error_rad:.3f}"
                )

    def publish_arm_command(
        self,
        *,
        position: NDArray[np.float64],
        phase: int,
        cycle: int,
        trajectory_index: int,
    ) -> None:
        pos_arr = np.asarray(position, dtype=float).reshape(7)
        if not np.all(np.isfinite(pos_arr)):
            raise ValueError("non-finite joint command")
        if self.last_sent_position is not None:
            step = float(np.max(np.abs(pos_arr - self.last_sent_position)))
            if step > self.max_step_rad:
                raise RuntimeError(
                    f"command step {step:.4f} rad exceeds --max-step-rad={self.max_step_rad:.4f}"
                )

        msg = self.joint_state_type()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(self.joint_names)
        msg.position = pos_arr.astype(float).tolist()
        msg.velocity = []
        msg.effort = []
        self.arm_pub.publish(msg)
        self.last_sent_position = pos_arr.copy()

        self.recorder.command_time.append(self.elapsed())
        self.recorder.command_phase.append(int(phase))
        self.recorder.command_cycle.append(int(cycle))
        self.recorder.command_trajectory_index.append(int(trajectory_index))
        self.recorder.command_position.append(list(msg.position))

    def hold_current_position(self, *, duration_sec: float = 0.5, hz: float = 50.0) -> None:
        """Hold current measured feedback position safely without disabling torque."""

        q_hold = self.recorder.last_feedback_position
        if q_hold is None or not np.all(np.isfinite(q_hold)):
            q_hold = self.last_sent_position
        if q_hold is None:
            return
        q_hold = np.asarray(q_hold, dtype=float).reshape(7)
        self.last_sent_position = q_hold.copy()
        n = max(1, int(round(duration_sec * hz)))
        dt = 1.0 / hz
        t0 = time.monotonic()
        for idx in range(n):
            self.sleep_until(t0 + idx * dt)
            msg = self.joint_state_type()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.name = list(self.joint_names)
            msg.position = q_hold.astype(float).tolist()
            msg.velocity = []
            msg.effort = []
            self.arm_pub.publish(msg)
            self.spin_once()

    def run_sequence(
        self,
        *,
        traj: ScaledTrajectory,
        cmd_hz: float,
        ramp_max_vel: float,
        settle_sec: float,
    ) -> None:
        self.check_watchdog()
        q_cur = np.asarray(self.recorder.last_feedback_position, dtype=float).reshape(7)
        # Seed last_sent_position with current position and hold briefly to enter mode cleanly.
        self.last_sent_position = q_cur.copy()
        for _ in range(10):
            self.publish_arm_command(
                position=q_cur,
                phase=PHASE_RAMP,
                cycle=-1,
                trajectory_index=-1,
            )
            self.spin_sleep(0.02)

        ramp = build_cosine_ramp(
            current=q_cur,
            target=traj.q[0],
            cmd_hz=cmd_hz,
            max_vel_rad_s=ramp_max_vel,
        )
        validate_step_safety(ramp, max_step_rad=self.max_step_rad)
        dt = 1.0 / cmd_hz
        t_start = time.monotonic()
        for idx in range(ramp.shape[0]):
            self.sleep_until(t_start + idx * dt)
            self.check_watchdog(ramp[idx])
            self.publish_arm_command(
                position=ramp[idx],
                phase=PHASE_RAMP,
                cycle=-1,
                trajectory_index=-1,
            )
            self.spin_once()

        # Verify settled near q(0) before starting excitation clock.
        self.spin_sleep(0.20)
        self.check_watchdog(traj.q[0])

        t_traj = time.monotonic()
        for idx in range(traj.time.size):
            self.sleep_until(t_traj + float(traj.time[idx]))
            self.check_watchdog(traj.q[idx])
            self.publish_arm_command(
                position=traj.q[idx],
                phase=PHASE_TRAJECTORY,
                cycle=int(traj.cycle_index[idx]),
                trajectory_index=idx,
            )
            self.spin_once()

        n_settle = max(1, int(round(settle_sec * cmd_hz)))
        t_settle = time.monotonic()
        for idx in range(n_settle):
            self.sleep_until(t_settle + idx * dt)
            self.check_watchdog(traj.q[-1])
            self.publish_arm_command(
                position=traj.q[-1],
                phase=PHASE_SETTLE,
                cycle=-1,
                trajectory_index=-1,
            )
            self.spin_once()


def save_collection_outputs(
    *,
    output_dir: Path,
    traj: ScaledTrajectory,
    recorder: NeroRecorder,
    metadata: dict[str, Any],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "nero_excitation_collection.npz"

    def _mat(rows: list[list[float]], width: int) -> NDArray[np.float64]:
        if not rows:
            return np.empty((0, width), dtype=float)
        return np.asarray(rows, dtype=float).reshape((-1, width))

    np.savez_compressed(
        npz_path,
        joint_names=np.asarray(recorder.joint_names),
        q0=traj.q0,
        rate_scale=np.array(traj.rate_scale, dtype=float),
        amp_scale=np.array(traj.amp_scale, dtype=float),
        cycles=np.array(traj.cycles, dtype=np.int64),
        trajectory_time=traj.time,
        trajectory_q=traj.q,
        trajectory_qd=traj.qd,
        trajectory_qdd=traj.qdd,
        trajectory_cycle=traj.cycle_index,
        command_time=np.asarray(recorder.command_time, dtype=float),
        command_phase=np.asarray(recorder.command_phase, dtype=np.int64),
        command_cycle=np.asarray(recorder.command_cycle, dtype=np.int64),
        command_trajectory_index=np.asarray(recorder.command_trajectory_index, dtype=np.int64),
        command_position=_mat(recorder.command_position, 7),
        feedback_time=np.asarray(recorder.feedback_time, dtype=float),
        feedback_ros_time=np.asarray(recorder.feedback_ros_time, dtype=float),
        feedback_position=_mat(recorder.feedback_position, 7),
        feedback_velocity=_mat(recorder.feedback_velocity, 7),
        feedback_effort=_mat(recorder.feedback_effort, 7),
        feedback_gripper_width=np.asarray(recorder.feedback_gripper_width, dtype=float),
        status_time=np.asarray(recorder.status_time, dtype=float),
        status_arm_status=np.asarray(recorder.status_arm_status, dtype=np.int64),
        status_mode_feedback=np.asarray(recorder.status_mode_feedback, dtype=np.int64),
    )

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with (output_dir / "nero_command.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["time_from_start", "phase", "cycle", "trajectory_index"]
            + [f"pos_cmd_{j}" for j in recorder.joint_names]
        )
        for i, t in enumerate(recorder.command_time):
            w.writerow(
                [
                    t,
                    PHASE_NAMES[recorder.command_phase[i]],
                    recorder.command_cycle[i],
                    recorder.command_trajectory_index[i],
                    *recorder.command_position[i],
                ]
            )

    with (output_dir / "nero_feedback.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["time_from_start", "ros_time", "gripper_width"]
            + [f"pos_{j}" for j in recorder.joint_names]
            + [f"vel_{j}" for j in recorder.joint_names]
            + [f"eff_{j}" for j in recorder.joint_names]
        )
        for i, t in enumerate(recorder.feedback_time):
            w.writerow(
                [
                    t,
                    recorder.feedback_ros_time[i],
                    recorder.feedback_gripper_width[i],
                    *recorder.feedback_position[i],
                    *recorder.feedback_velocity[i],
                    *recorder.feedback_effort[i],
                ]
            )
    return npz_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=Path("outputs/nero_excitation/nero_excitation.npz"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/nero_excitation_collection"),
    )
    parser.add_argument(
        "--control-mode",
        choices=["move_js", "move_j"],
        default="move_js",
        help="ROS2 arm control topic: move_js (/control/move_js, direct MIT pass-through) or move_j.",
    )
    parser.add_argument("--rate-scale", type=float, default=0.3)
    parser.add_argument("--amp-scale", type=float, default=1.0)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--cmd-hz", type=float, default=100.0)
    parser.add_argument("--ramp-max-vel", type=float, default=0.35)
    parser.add_argument("--settle-sec", type=float, default=1.0)
    parser.add_argument("--max-step-rad", type=float, default=0.03)
    parser.add_argument("--max-tracking-error-rad", type=float, default=0.40)
    parser.add_argument("--gripper-width", type=float, default=0.0)
    parser.add_argument("--gripper-force", type=float, default=1.0)
    parser.add_argument("--execute", action="store_true", default=False)
    parser.add_argument(
        "--yes",
        action="store_true",
        default=False,
        help="Skip interactive YES prompt when --execute is set.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    traj = load_and_scale_trajectory(
        args.trajectory,
        rate_scale=args.rate_scale,
        amp_scale=args.amp_scale,
        cycles=args.cycles,
        cmd_hz=args.cmd_hz,
    )
    max_step = validate_step_safety(traj.q, max_step_rad=args.max_step_rad)
    topic = "/control/move_js" if args.control_mode == "move_js" else "/control/move_j"
    summary = {
        "trajectory_npz": str(args.trajectory),
        "control_topic": topic,
        "rate_scale": args.rate_scale,
        "amp_scale": args.amp_scale,
        "cycles": args.cycles,
        "cmd_hz": args.cmd_hz,
        "total_duration_s": float(traj.time[-1]),
        "peak_vel_rad_s": np.max(np.abs(traj.qd), axis=0).round(4).tolist(),
        "peak_acc_rad_s2": np.max(np.abs(traj.qdd), axis=0).round(4).tolist(),
        "max_command_step_rad": round(max_step, 5),
        "collision_audit_passed": traj.collision_audit_passed,
        "execute": bool(args.execute),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not args.execute:
        print("Dry-run complete. Pass --execute when ready to move the physical Nero arm.")
        return 0
    if traj.collision_audit_passed is not True:
        print("WARNING: trajectory summary collision_audit.passed is not True!")
    if not args.yes:
        reply = input("Type YES to execute on physical Nero arm: ").strip()
        if reply != "YES":
            print("Aborted by user.")
            return 1

    import rclpy
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = rclpy.create_node("nero_excitation_collector")
    runner = NeroExcitationRunner(
        node=node,
        joint_state_type=JointState,
        command_topic=topic,
        joint_names=traj.joint_names,
        start_monotonic=time.monotonic(),
        max_step_rad=args.max_step_rad,
        max_tracking_error_rad=args.max_tracking_error_rad,
    )

    def _handle_signal(signum, _frame) -> None:
        runner.abort_reason = f"received signal {signum}"

    prev_int = signal.signal(signal.SIGINT, _handle_signal)
    prev_term = signal.signal(signal.SIGTERM, _handle_signal)

    run_dir = args.output_dir / f"nero_excitation_{time.strftime('%Y%m%d_%H%M%S')}"
    try:
        runner.wait_for_ready(timeout_sec=5.0)
        runner.lock_gripper(width_m=args.gripper_width, force_n=args.gripper_force)
        runner.run_sequence(
            traj=traj,
            cmd_hz=args.cmd_hz,
            ramp_max_vel=args.ramp_max_vel,
            settle_sec=args.settle_sec,
        )
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        # Drop-proof exit: hold current position; NEVER disable torque (Nero has no brake).
        try:
            runner.hold_current_position(duration_sec=0.4, hz=50.0)
        except Exception:
            pass
        if runner.recorder.feedback_time:
            npz_out = save_collection_outputs(
                output_dir=run_dir,
                traj=traj,
                recorder=runner.recorder,
                metadata={
                    **summary,
                    "abort_reason": runner.abort_reason,
                    "feedback_samples": len(runner.recorder.feedback_time),
                    "command_samples": len(runner.recorder.command_time),
                },
            )
            print(f"Saved collection data to: {npz_out}")
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
