"""Run a Piper excitation trajectory through piper_ros and record ID data.

Start the robot with piper_ros first, for example:

    ros2 launch piper start_two_piper.launch.py \
        can_left_port:=can_left_front \
        can_right_port:=can_right_front \
        auto_enable:=true \
        girpper_exist:=true

Then dry-run this script once, and run it with ``--execute`` when the workcell is
clear.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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

STATUS_FIELDS = [
    "ctrl_mode",
    "arm_status",
    "mode_feedback",
    "teach_status",
    "motion_status",
    "trajectory_num",
    "err_code",
    "joint_1_angle_limit",
    "joint_2_angle_limit",
    "joint_3_angle_limit",
    "joint_4_angle_limit",
    "joint_5_angle_limit",
    "joint_6_angle_limit",
    "communication_status_joint_1",
    "communication_status_joint_2",
    "communication_status_joint_3",
    "communication_status_joint_4",
    "communication_status_joint_5",
    "communication_status_joint_6",
]


@dataclass(frozen=True)
class TrajectoryData:
    time: NDArray[np.float64]
    q: NDArray[np.float64]
    qd: NDArray[np.float64]
    qdd: NDArray[np.float64]
    joint_names: list[str]


@dataclass(frozen=True)
class JointCommandArrays:
    names: list[str]
    positions: NDArray[np.float64]
    velocities: NDArray[np.float64]
    efforts: NDArray[np.float64]
    desired_qd: NDArray[np.float64]
    desired_qdd: NDArray[np.float64]


@dataclass(frozen=True)
class ArmTopics:
    arm: str
    command_topic: str
    feedback_topic: str
    control_feedback_topic: str
    status_topic: str


@dataclass
class ArmRecorder:
    joint_names: list[str]
    command_time: list[float]
    command_phase: list[int]
    command_trajectory_index: list[int]
    command_position: list[list[float]]
    command_velocity: list[list[float]]
    command_effort: list[list[float]]
    feedback_time: list[float]
    feedback_ros_time: list[float]
    feedback_position: list[list[float]]
    feedback_velocity: list[list[float]]
    feedback_effort: list[list[float]]
    control_feedback_time: list[float]
    control_feedback_ros_time: list[float]
    control_feedback_position: list[list[float]]
    control_feedback_velocity: list[list[float]]
    control_feedback_effort: list[list[float]]
    status_time: list[float]
    status_value: list[list[float]]
    last_feedback_position: NDArray[np.float64] | None = None

    @classmethod
    def create(cls, joint_names: list[str]) -> ArmRecorder:
        return cls(
            joint_names=joint_names,
            command_time=[],
            command_phase=[],
            command_trajectory_index=[],
            command_position=[],
            command_velocity=[],
            command_effort=[],
            feedback_time=[],
            feedback_ros_time=[],
            feedback_position=[],
            feedback_velocity=[],
            feedback_effort=[],
            control_feedback_time=[],
            control_feedback_ros_time=[],
            control_feedback_position=[],
            control_feedback_velocity=[],
            control_feedback_effort=[],
            status_time=[],
            status_value=[],
        )


def load_trajectory(path: str | Path) -> TrajectoryData:
    data = np.load(path)
    time_array = np.asarray(data["time"], dtype=np.float64)
    q = np.asarray(data["q"], dtype=np.float64)
    qd = np.asarray(data["qd"], dtype=np.float64) if "qd" in data else np.zeros_like(q)
    qdd = np.asarray(data["qdd"], dtype=np.float64) if "qdd" in data else np.zeros_like(q)
    joint_names = [str(name) for name in data["joint_names"].tolist()]

    if time_array.ndim != 1:
        raise ValueError("time must be 1D")
    if time_array.size < 2:
        raise ValueError("trajectory must contain at least two samples")
    if not np.all(np.isfinite(time_array)):
        raise ValueError("time contains non-finite values")
    if np.any(np.diff(time_array) <= 0.0):
        raise ValueError("time must be strictly increasing")
    if q.ndim != 2 or q.shape[1] != time_array.size:
        raise ValueError("q must have shape (n_joints, n_samples)")
    if q.shape[0] != len(joint_names):
        raise ValueError("joint_names length must match q rows")
    if qd.shape != q.shape:
        raise ValueError("qd must have the same shape as q")
    if qdd.shape != q.shape:
        raise ValueError("qdd must have the same shape as q")
    if not np.all(np.isfinite(q)):
        raise ValueError("q contains non-finite values")
    if not np.all(np.isfinite(qd)):
        raise ValueError("qd contains non-finite values")
    if not np.all(np.isfinite(qdd)):
        raise ValueError("qdd contains non-finite values")
    return TrajectoryData(
        time=time_array,
        q=q,
        qd=qd,
        qdd=qdd,
        joint_names=joint_names,
    )


def build_joint_command_arrays(
    trajectory: TrajectoryData,
    *,
    gripper_position: float,
    gripper_effort: float,
    speed_percent: float,
) -> JointCommandArrays:
    if not 0.0 <= gripper_position <= 0.08:
        raise ValueError("gripper_position must be in [0.0, 0.08] meters")
    if not 0.5 <= gripper_effort <= 3.0:
        raise ValueError("gripper_effort must be in [0.5, 3.0] N")
    if not 1.0 <= speed_percent <= 100.0:
        raise ValueError("speed_percent must be in [1, 100]")

    sample_count = trajectory.time.size
    names = [*trajectory.joint_names, "gripper"]
    positions = np.column_stack(
        [
            trajectory.q.T,
            np.full(sample_count, gripper_position, dtype=np.float64),
        ]
    )
    velocities = np.zeros((sample_count, len(names)), dtype=np.float64)
    velocities[:, -1] = float(speed_percent)
    efforts = np.zeros((sample_count, len(names)), dtype=np.float64)
    efforts[:, -1] = float(gripper_effort)
    return JointCommandArrays(
        names=names,
        positions=positions,
        velocities=velocities,
        efforts=efforts,
        desired_qd=trajectory.qd.T.copy(),
        desired_qdd=trajectory.qdd.T.copy(),
    )


def build_linear_ramp(
    *,
    current: NDArray[np.float64],
    target: NDArray[np.float64],
    sample_count: int,
) -> NDArray[np.float64]:
    if sample_count <= 0:
        return np.empty((0, target.size), dtype=np.float64)
    if current.shape != target.shape:
        raise ValueError("current and target must have the same shape")
    return np.linspace(current, target, sample_count, dtype=np.float64)


def default_arm_topics(arm: str) -> ArmTopics:
    if arm not in {"left", "right"}:
        raise ValueError(f"unsupported arm: {arm}")
    return ArmTopics(
        arm=arm,
        command_topic=f"/joint_ctrl_cmd_{arm}",
        feedback_topic=f"/joint_states_{arm}",
        control_feedback_topic=f"/joint_states_ctrl_{arm}",
        status_topic=f"/arm_status_{arm}",
    )


def selected_arms(name: str) -> list[str]:
    if name == "both":
        return ["left", "right"]
    if name in {"left", "right"}:
        return [name]
    raise ValueError(f"unsupported arm selection: {name}")


def ros_stamp_to_float(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) / 1e9


def msg_values_by_name(
    msg: Any,
    field_name: str,
    joint_names: list[str],
) -> list[float]:
    values = list(getattr(msg, field_name, []))
    msg_names = list(getattr(msg, "name", []))
    if msg_names:
        by_name = {
            str(name): float(values[idx])
            for idx, name in enumerate(msg_names)
            if idx < len(values)
        }
        result = [by_name.get(name, math.nan) for name in joint_names]
    else:
        result = [
            float(values[idx]) if idx < len(values) else math.nan
            for idx in range(len(joint_names))
        ]
    return result


def status_values(msg: Any) -> list[float]:
    values = []
    for field in STATUS_FIELDS:
        value = getattr(msg, field, math.nan)
        if isinstance(value, bool):
            values.append(float(int(value)))
        else:
            values.append(float(value))
    return values


class PiperExcitationRunner:
    def __init__(
        self,
        *,
        node: Any,
        joint_state_type: Any,
        bool_type: Any,
        command: JointCommandArrays,
        arm_topics: list[ArmTopics],
        start_monotonic: float,
        subscribe_status: bool,
    ) -> None:
        self.node = node
        self.joint_state_type = joint_state_type
        self.bool_type = bool_type
        self.command = command
        self.start_monotonic = start_monotonic
        self.recorders = {
            topics.arm: ArmRecorder.create(command.names) for topics in arm_topics
        }
        self.publishers = {
            topics.arm: node.create_publisher(
                joint_state_type,
                topics.command_topic,
                10,
            )
            for topics in arm_topics
        }
        self.topics = {topics.arm: topics for topics in arm_topics}
        self.enable_publisher = node.create_publisher(bool_type, "/enable_flag", 10)

        for topics in arm_topics:
            recorder = self.recorders[topics.arm]
            node.create_subscription(
                joint_state_type,
                topics.feedback_topic,
                self._make_joint_callback(recorder, kind="feedback"),
                50,
            )
            node.create_subscription(
                joint_state_type,
                topics.control_feedback_topic,
                self._make_joint_callback(recorder, kind="control_feedback"),
                50,
            )

        if subscribe_status:
            try:
                from piper_msgs.msg import PiperStatusMsg
            except ImportError as exc:
                node.get_logger().warning(
                    f"piper_msgs is unavailable; arm status will not be recorded: {exc}"
                )
            else:
                for topics in arm_topics:
                    recorder = self.recorders[topics.arm]
                    node.create_subscription(
                        PiperStatusMsg,
                        topics.status_topic,
                        self._make_status_callback(recorder),
                        20,
                    )

    def elapsed(self) -> float:
        return time.monotonic() - self.start_monotonic

    def publish_enable(self, value: bool, duration_sec: float) -> None:
        msg = self.bool_type()
        msg.data = bool(value)
        end_time = time.monotonic() + duration_sec
        while time.monotonic() < end_time:
            self.enable_publisher.publish(msg)
            self.spin_sleep(0.1)

    def wait_for_subscribers(
        self,
        *,
        timeout_sec: float,
        allow_missing: bool,
    ) -> None:
        deadline = time.monotonic() + timeout_sec
        missing = self._missing_subscriber_arms()
        while missing and time.monotonic() < deadline:
            self.spin_sleep(0.05)
            missing = self._missing_subscriber_arms()
        if missing and not allow_missing:
            details = ", ".join(
                f"{arm}:{self.topics[arm].command_topic}" for arm in missing
            )
            raise RuntimeError(
                "No piper_ros subscriber found on command topic(s): "
                f"{details}. Is start_two_piper.launch.py running?"
            )

    def wait_for_feedback(
        self,
        *,
        timeout_sec: float,
        allow_missing: bool,
    ) -> None:
        deadline = time.monotonic() + timeout_sec
        missing = self._missing_feedback_arms()
        while missing and time.monotonic() < deadline:
            self.spin_sleep(0.05)
            missing = self._missing_feedback_arms()
        if missing and not allow_missing:
            details = ", ".join(
                f"{arm}:{self.topics[arm].feedback_topic}" for arm in missing
            )
            raise RuntimeError(
                "No feedback received from topic(s): "
                f"{details}. Check CAN, piper_ros, and arm enable state."
            )

    def run_ramp(
        self,
        *,
        first_position: NDArray[np.float64],
        ramp_sec: float,
        ramp_hz: float,
        velocity: NDArray[np.float64],
        effort: NDArray[np.float64],
        allow_no_feedback: bool,
    ) -> None:
        if ramp_sec <= 0.0:
            return
        sample_count = max(2, int(round(ramp_sec * ramp_hz)) + 1)
        arm_ramps = {}
        for arm, recorder in self.recorders.items():
            current = recorder.last_feedback_position
            if current is None:
                if not allow_no_feedback:
                    raise RuntimeError(f"missing {arm} feedback for ramp start")
                current = first_position.copy()
            else:
                current = np.asarray(current, dtype=np.float64)
                current = np.where(np.isfinite(current), current, first_position)
            arm_ramps[arm] = build_linear_ramp(
                current=current,
                target=first_position,
                sample_count=sample_count,
            )

        dt = 1.0 / ramp_hz
        start_time = time.monotonic()
        for sample_idx in range(sample_count):
            self.sleep_until(start_time + sample_idx * dt)
            for arm, ramp in arm_ramps.items():
                self.publish_arm_command(
                    arm=arm,
                    position=ramp[sample_idx],
                    velocity=velocity,
                    effort=effort,
                    phase=PHASE_RAMP,
                    trajectory_index=-1,
                )
            self.spin_once()

    def run_trajectory(
        self,
        *,
        trajectory: TrajectoryData,
        command: JointCommandArrays,
        rate_scale: float,
    ) -> None:
        start_time = time.monotonic()
        for sample_idx, trajectory_time in enumerate(trajectory.time):
            self.sleep_until(start_time + float(trajectory_time) / rate_scale)
            for arm in self.recorders:
                self.publish_arm_command(
                    arm=arm,
                    position=command.positions[sample_idx],
                    velocity=command.velocities[sample_idx],
                    effort=command.efforts[sample_idx],
                    phase=PHASE_TRAJECTORY,
                    trajectory_index=sample_idx,
                )
            self.spin_once()

    def hold_final(
        self,
        *,
        position: NDArray[np.float64],
        velocity: NDArray[np.float64],
        effort: NDArray[np.float64],
        hold_sec: float,
        hold_hz: float,
    ) -> None:
        if hold_sec <= 0.0:
            return
        sample_count = max(1, int(round(hold_sec * hold_hz)))
        dt = 1.0 / hold_hz
        start_time = time.monotonic()
        for sample_idx in range(sample_count):
            self.sleep_until(start_time + sample_idx * dt)
            for arm in self.recorders:
                self.publish_arm_command(
                    arm=arm,
                    position=position,
                    velocity=velocity,
                    effort=effort,
                    phase=PHASE_SETTLE,
                    trajectory_index=-1,
                )
            self.spin_once()

    def publish_arm_command(
        self,
        *,
        arm: str,
        position: NDArray[np.float64],
        velocity: NDArray[np.float64],
        effort: NDArray[np.float64],
        phase: int,
        trajectory_index: int,
    ) -> None:
        msg = self.joint_state_type()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(self.command.names)
        msg.position = np.asarray(position, dtype=np.float64).astype(float).tolist()
        msg.velocity = np.asarray(velocity, dtype=np.float64).astype(float).tolist()
        msg.effort = np.asarray(effort, dtype=np.float64).astype(float).tolist()
        self.publishers[arm].publish(msg)

        recorder = self.recorders[arm]
        recorder.command_time.append(self.elapsed())
        recorder.command_phase.append(int(phase))
        recorder.command_trajectory_index.append(int(trajectory_index))
        recorder.command_position.append(list(msg.position))
        recorder.command_velocity.append(list(msg.velocity))
        recorder.command_effort.append(list(msg.effort))

    def spin_sleep(self, duration_sec: float) -> None:
        end_time = time.monotonic() + max(0.0, duration_sec)
        while time.monotonic() < end_time:
            self.spin_once(timeout_sec=min(0.02, end_time - time.monotonic()))

    def sleep_until(self, target_time: float) -> None:
        while True:
            remaining = target_time - time.monotonic()
            if remaining <= 0.0:
                return
            self.spin_once(timeout_sec=min(0.01, remaining))

    def spin_once(self, timeout_sec: float = 0.0) -> None:
        import rclpy

        rclpy.spin_once(self.node, timeout_sec=timeout_sec)

    def _missing_subscriber_arms(self) -> list[str]:
        return [
            arm
            for arm, topics in self.topics.items()
            if self.node.count_subscribers(topics.command_topic) == 0
        ]

    def _missing_feedback_arms(self) -> list[str]:
        return [
            arm
            for arm, recorder in self.recorders.items()
            if recorder.last_feedback_position is None
        ]

    def _make_joint_callback(self, recorder: ArmRecorder, *, kind: str) -> Any:
        def callback(msg: Any) -> None:
            now = self.elapsed()
            ros_time = ros_stamp_to_float(msg.header.stamp)
            position = msg_values_by_name(msg, "position", recorder.joint_names)
            velocity = msg_values_by_name(msg, "velocity", recorder.joint_names)
            effort = msg_values_by_name(msg, "effort", recorder.joint_names)
            if kind == "feedback":
                recorder.feedback_time.append(now)
                recorder.feedback_ros_time.append(ros_time)
                recorder.feedback_position.append(position)
                recorder.feedback_velocity.append(velocity)
                recorder.feedback_effort.append(effort)
                recorder.last_feedback_position = np.asarray(position, dtype=np.float64)
            elif kind == "control_feedback":
                recorder.control_feedback_time.append(now)
                recorder.control_feedback_ros_time.append(ros_time)
                recorder.control_feedback_position.append(position)
                recorder.control_feedback_velocity.append(velocity)
                recorder.control_feedback_effort.append(effort)
            else:
                raise ValueError(f"unknown callback kind: {kind}")

        return callback

    def _make_status_callback(self, recorder: ArmRecorder) -> Any:
        def callback(msg: Any) -> None:
            recorder.status_time.append(self.elapsed())
            recorder.status_value.append(status_values(msg))

        return callback


def matrix(rows: list[list[float]], width: int) -> NDArray[np.float64]:
    if not rows:
        return np.empty((0, width), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64).reshape((-1, width))


def vector(values: list[float], dtype: Any = np.float64) -> NDArray[Any]:
    return np.asarray(values, dtype=dtype)


def save_results(
    *,
    output_dir: Path,
    trajectory: TrajectoryData,
    command: JointCommandArrays,
    recorders: dict[str, ArmRecorder],
    metadata: dict[str, Any],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "piper_excitation_collection.npz"
    joint_width = len(command.names)
    arrays: dict[str, Any] = {
        "trajectory_time": trajectory.time,
        "trajectory_q": trajectory.q,
        "trajectory_qd": trajectory.qd,
        "trajectory_qdd": trajectory.qdd,
        "trajectory_joint_names": np.asarray(trajectory.joint_names),
        "command_joint_names": np.asarray(command.names),
        "command_desired_qd": command.desired_qd,
        "command_desired_qdd": command.desired_qdd,
        "phase_codes": np.asarray(sorted(PHASE_NAMES.keys()), dtype=np.int64),
        "phase_names": np.asarray([PHASE_NAMES[idx] for idx in sorted(PHASE_NAMES)]),
    }
    for arm, recorder in recorders.items():
        prefix = f"{arm}_"
        arrays[f"{prefix}command_time"] = vector(recorder.command_time)
        arrays[f"{prefix}command_phase"] = vector(
            recorder.command_phase,
            dtype=np.int64,
        )
        arrays[f"{prefix}command_trajectory_index"] = vector(
            recorder.command_trajectory_index,
            dtype=np.int64,
        )
        arrays[f"{prefix}command_position"] = matrix(
            recorder.command_position,
            joint_width,
        )
        arrays[f"{prefix}command_velocity"] = matrix(
            recorder.command_velocity,
            joint_width,
        )
        arrays[f"{prefix}command_effort"] = matrix(recorder.command_effort, joint_width)
        arrays[f"{prefix}feedback_time"] = vector(recorder.feedback_time)
        arrays[f"{prefix}feedback_ros_time"] = vector(recorder.feedback_ros_time)
        arrays[f"{prefix}feedback_position"] = matrix(
            recorder.feedback_position,
            joint_width,
        )
        arrays[f"{prefix}feedback_velocity"] = matrix(
            recorder.feedback_velocity,
            joint_width,
        )
        arrays[f"{prefix}feedback_effort"] = matrix(recorder.feedback_effort, joint_width)
        arrays[f"{prefix}control_feedback_time"] = vector(
            recorder.control_feedback_time,
        )
        arrays[f"{prefix}control_feedback_ros_time"] = vector(
            recorder.control_feedback_ros_time,
        )
        arrays[f"{prefix}control_feedback_position"] = matrix(
            recorder.control_feedback_position,
            joint_width,
        )
        arrays[f"{prefix}control_feedback_velocity"] = matrix(
            recorder.control_feedback_velocity,
            joint_width,
        )
        arrays[f"{prefix}control_feedback_effort"] = matrix(
            recorder.control_feedback_effort,
            joint_width,
        )
        arrays[f"{prefix}status_time"] = vector(recorder.status_time)
        arrays[f"{prefix}status_value"] = matrix(
            recorder.status_value,
            len(STATUS_FIELDS),
        )

    np.savez_compressed(npz_path, **arrays)
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for arm, recorder in recorders.items():
        write_arm_csvs(output_dir=output_dir, arm=arm, recorder=recorder)
    return npz_path


def write_arm_csvs(*, output_dir: Path, arm: str, recorder: ArmRecorder) -> None:
    write_joint_csv(
        output_dir / f"{arm}_command.csv",
        time_values=recorder.command_time,
        ros_time_values=None,
        positions=recorder.command_position,
        velocities=recorder.command_velocity,
        efforts=recorder.command_effort,
        joint_names=recorder.joint_names,
        extra_columns={
            "phase": [PHASE_NAMES[value] for value in recorder.command_phase],
            "trajectory_index": recorder.command_trajectory_index,
        },
    )
    write_joint_csv(
        output_dir / f"{arm}_feedback.csv",
        time_values=recorder.feedback_time,
        ros_time_values=recorder.feedback_ros_time,
        positions=recorder.feedback_position,
        velocities=recorder.feedback_velocity,
        efforts=recorder.feedback_effort,
        joint_names=recorder.joint_names,
    )
    write_joint_csv(
        output_dir / f"{arm}_control_feedback.csv",
        time_values=recorder.control_feedback_time,
        ros_time_values=recorder.control_feedback_ros_time,
        positions=recorder.control_feedback_position,
        velocities=recorder.control_feedback_velocity,
        efforts=recorder.control_feedback_effort,
        joint_names=recorder.joint_names,
    )
    status_path = output_dir / f"{arm}_status.csv"
    with status_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_from_start", *STATUS_FIELDS])
        for time_value, row in zip(recorder.status_time, recorder.status_value):
            writer.writerow([time_value, *row])


def write_joint_csv(
    path: Path,
    *,
    time_values: list[float],
    ros_time_values: list[float] | None,
    positions: list[list[float]],
    velocities: list[list[float]],
    efforts: list[list[float]],
    joint_names: list[str],
    extra_columns: dict[str, list[Any]] | None = None,
) -> None:
    extra_columns = extra_columns or {}
    headers = ["time_from_start"]
    if ros_time_values is not None:
        headers.append("ros_time")
    headers.extend(extra_columns.keys())
    headers.extend(f"position_{name}" for name in joint_names)
    headers.extend(f"velocity_{name}" for name in joint_names)
    headers.extend(f"effort_{name}" for name in joint_names)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for idx, time_value in enumerate(time_values):
            row: list[Any] = [time_value]
            if ros_time_values is not None:
                row.append(ros_time_values[idx])
            for values in extra_columns.values():
                row.append(values[idx])
            row.extend(positions[idx])
            row.extend(velocities[idx])
            row.extend(efforts[idx])
            writer.writerow(row)


def timestamped_output_dir(base_dir: str | Path) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return Path(base_dir) / f"piper_excitation_{stamp}"


def validate_joint_limits(
    trajectory: TrajectoryData,
    *,
    max_abs_joint_rad: float,
) -> None:
    max_abs = float(np.max(np.abs(trajectory.q)))
    if max_abs > max_abs_joint_rad:
        raise ValueError(
            f"trajectory joint angle {max_abs:.3f} rad exceeds "
            f"--max-abs-joint-rad={max_abs_joint_rad:.3f}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory",
        default="outputs/piper_excitation/piper_excitation.npz",
        help="NPZ trajectory with time/q/qd/qdd/joint_names.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/piper_excitation_collection",
        help="Base directory for timestamped output.",
    )
    parser.add_argument(
        "--arm",
        choices=["left", "right", "both"],
        default="left",
        help="Which arm(s) to command. Start with one arm before using both.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually publish commands. Without this flag the script only checks inputs.",
    )
    parser.add_argument(
        "--rate-scale",
        type=float,
        default=1.0,
        help="Playback rate multiplier. 0.5 is half speed, 1.0 is nominal.",
    )
    parser.add_argument(
        "--speed-percent",
        type=float,
        default=10.0,
        help="piper_ros global joint speed percentage sent as velocity[6].",
    )
    parser.add_argument("--gripper-position", type=float, default=0.0)
    parser.add_argument("--gripper-effort", type=float, default=1.0)
    parser.add_argument("--ramp-sec", type=float, default=5.0)
    parser.add_argument("--ramp-hz", type=float, default=30.0)
    parser.add_argument("--hold-start-sec", type=float, default=1.0)
    parser.add_argument("--settle-sec", type=float, default=1.0)
    parser.add_argument("--hold-hz", type=float, default=20.0)
    parser.add_argument("--subscriber-timeout", type=float, default=10.0)
    parser.add_argument("--feedback-timeout", type=float, default=10.0)
    parser.add_argument(
        "--allow-no-subscribers",
        action="store_true",
        help="Do not abort if no piper_ros command subscribers are discovered.",
    )
    parser.add_argument(
        "--allow-no-feedback",
        action="store_true",
        help="Allow direct playback without initial joint feedback.",
    )
    parser.add_argument(
        "--publish-enable",
        action="store_true",
        help="Publish True on /enable_flag for one second before moving.",
    )
    parser.add_argument(
        "--no-status",
        action="store_true",
        help="Skip piper_msgs/PiperStatusMsg subscriptions.",
    )
    parser.add_argument(
        "--max-abs-joint-rad",
        type=float,
        default=3.5,
        help="Abort if any commanded arm joint exceeds this absolute angle.",
    )
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.rate_scale <= 0.0:
        raise ValueError("--rate-scale must be positive")
    if args.ramp_hz <= 0.0:
        raise ValueError("--ramp-hz must be positive")
    if args.hold_hz <= 0.0:
        raise ValueError("--hold-hz must be positive")

    trajectory = load_trajectory(args.trajectory)
    validate_joint_limits(trajectory, max_abs_joint_rad=args.max_abs_joint_rad)
    command = build_joint_command_arrays(
        trajectory,
        gripper_position=args.gripper_position,
        gripper_effort=args.gripper_effort,
        speed_percent=args.speed_percent,
    )
    arms = selected_arms(args.arm)
    topics = [default_arm_topics(arm) for arm in arms]
    output_dir = timestamped_output_dir(args.output_dir)

    summary = {
        "trajectory": str(Path(args.trajectory).resolve()),
        "samples": int(trajectory.time.size),
        "duration_sec": float(trajectory.time[-1] - trajectory.time[0]),
        "joint_names": trajectory.joint_names,
        "arms": arms,
        "topics": {topic.arm: topic.__dict__ for topic in topics},
        "rate_scale": args.rate_scale,
        "speed_percent": args.speed_percent,
        "output_dir": str(output_dir),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not args.execute:
        print("Dry run only. Add --execute after checking the summary and workcell.")
        return 0

    import rclpy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool

    rclpy.init(args=None)
    node = rclpy.create_node("piper_excitation_data_collector")
    runner = PiperExcitationRunner(
        node=node,
        joint_state_type=JointState,
        bool_type=Bool,
        command=command,
        arm_topics=topics,
        start_monotonic=time.monotonic(),
        subscribe_status=not args.no_status,
    )
    metadata = {
        **summary,
        "args": vars(args),
        "phase_names": PHASE_NAMES,
        "status_fields": STATUS_FIELDS,
        "notes": [
            "command_velocity is the piper_ros speed-percent command field, not desired qd.",
            "desired qd/qdd from the excitation file are saved as command_desired_qd/qdd.",
        ],
    }

    try:
        runner.wait_for_subscribers(
            timeout_sec=args.subscriber_timeout,
            allow_missing=args.allow_no_subscribers,
        )
        runner.wait_for_feedback(
            timeout_sec=args.feedback_timeout,
            allow_missing=args.allow_no_feedback,
        )
        if args.publish_enable:
            runner.publish_enable(True, duration_sec=1.0)

        first_position = command.positions[0]
        runner.run_ramp(
            first_position=first_position,
            ramp_sec=args.ramp_sec,
            ramp_hz=args.ramp_hz,
            velocity=command.velocities[0],
            effort=command.efforts[0],
            allow_no_feedback=args.allow_no_feedback,
        )
        runner.hold_final(
            position=first_position,
            velocity=command.velocities[0],
            effort=command.efforts[0],
            hold_sec=args.hold_start_sec,
            hold_hz=args.hold_hz,
        )
        runner.run_trajectory(
            trajectory=trajectory,
            command=command,
            rate_scale=args.rate_scale,
        )
        runner.hold_final(
            position=command.positions[-1],
            velocity=command.velocities[-1],
            effort=command.efforts[-1],
            hold_sec=args.settle_sec,
            hold_hz=args.hold_hz,
        )
    except KeyboardInterrupt:
        print("Interrupted; saving data collected so far.")
    finally:
        npz_path = save_results(
            output_dir=output_dir,
            trajectory=trajectory,
            command=command,
            recorders=runner.recorders,
            metadata=metadata,
        )
        print(f"Saved collection data to {npz_path}")
        node.destroy_node()
        rclpy.shutdown()
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
