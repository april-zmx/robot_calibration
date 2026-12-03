"""Verified AgileX Nero model constants, joint limits, and workcell obstacle geometry.

All obstacle coordinates are expressed in Nero's ``base_link`` frame (``Z``-up, origin
at the top surface center of the Nero mounting baseplate), extracted from
``../table_robots`` scene assets:
- ``assets/nero/runtime/agx_arm_sim/agx_arm_description/urdf/nero_gripper_d435.urdf``
- ``assets/nero/cameras/d405-wrist.json``
- ``assets/nero/cameras/d435i-tabletop-stand.usda``
- ``assets/nero/workcell/nero-baseplate.usda``
- ``.local/assets/scenes/room_astra_v5/runtime/robot-base.usda``
- ``.local/assets/scenes/observed_room_v1/components/workcell-observed-props-v3/context.usda``
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE_ROBOTS_ROOT = REPO_ROOT.parent / "table_robots"
DEFAULT_NERO_URDF = (
    TABLE_ROBOTS_ROOT
    / "assets/nero/runtime/agx_arm_sim/agx_arm_description/urdf/nero_gripper_d435.urdf"
)
DEFAULT_NERO_MESH_DIR = (
    TABLE_ROBOTS_ROOT
    / "assets/nero/runtime/agx_arm_sim/agx_arm_description/agx_arm_urdf/nero/meshes"
)

NERO_ARM_JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
)
NERO_LOCKED_GRIPPER_JOINTS: tuple[str, ...] = ("gripper_joint1", "gripper_joint2")
NERO_DEFAULT_LOCKED_POSITIONS: dict[str, float] = {
    "gripper_joint1": 0.0,
    "gripper_joint2": 0.0,
}

# Elevated, centered workcell posture clear of the tabletop, D435i stand, sofa, and bed.
DEFAULT_SAFE_Q0 = np.array([0.0, 0.0, 0.0, 0.80, 0.0, 0.15, 0.0], dtype=float)

# URDF hardware joint limits (rad) and effort ratings (Nm).
NERO_JOINT_POSITION_LIMITS = np.array(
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
NERO_URDF_VELOCITY_LIMIT = np.full(7, 5.0, dtype=float)
NERO_URDF_EFFORT_LIMIT = np.full(7, 100.0, dtype=float)

# Conservative operational torque envelopes for excitation safety auditing (Nm).
NERO_CONSERVATIVE_TORQUE_LIMITS = np.array(
    [35.0, 35.0, 25.0, 25.0, 12.0, 12.0, 8.0],
    dtype=float,
)

# Link STL filenames corresponding to Pinocchio reduced-model bodies 1..7.
NERO_ARM_STL_FILES: tuple[str, ...] = (
    "link1.stl",
    "link2.stl",
    "link3.stl",
    "link4.stl",
    "link5.stl",
    "link6.stl",
    "link7.stl",
)
NERO_END_EFFECTOR_STL_FILES: tuple[str, ...] = (
    "gripper_flange.stl",
    "gripper_base.stl",
    "gripper_link1.stl",
    "gripper_link2.stl",
)

# D405 wrist camera + adapter boxes in `gripper_flange` frame (from d405-wrist.json / .usda).
D405_ADAPTER_BOX_IN_FLANGE = {
    "name": "d405_adapter_collision",
    "pos": (0.047, 0.001, 0.015),
    "size": (0.020, 0.015, 0.020),  # MuJoCo half-extents
    "rgba": (0.15, 0.15, 0.18, 1.0),
}
D405_BODY_BOX_IN_FLANGE = {
    "name": "d405_camera_collision",
    "pos": (0.075, 0.000, 0.024),
    "size": (0.020, 0.026, 0.026),  # 40mm x 52mm x 52mm conservative envelope
    "rgba": (0.25, 0.45, 0.70, 1.0),
}


@dataclass(frozen=True)
class WorkcellObstacle:
    """Static collision primitive in Nero ``base_link`` frame."""

    name: str
    category: str
    shape: str  # "box" or "cylinder"
    pos: tuple[float, float, float]
    size: tuple[float, ...]  # half-extents (hx, hy, hz) for box; (r, half_h) for cylinder
    rgba: tuple[float, float, float, float] = (0.55, 0.55, 0.58, 0.45)
    allow_base_contact: bool = False


def _box_from_bounds(
    name: str,
    category: str,
    mn: Sequence[float],
    mx: Sequence[float],
    *,
    rgba: tuple[float, float, float, float] = (0.55, 0.55, 0.58, 0.45),
    allow_base_contact: bool = False,
) -> WorkcellObstacle:
    mn_arr = np.asarray(mn, dtype=float)
    mx_arr = np.asarray(mx, dtype=float)
    ctr = 0.5 * (mn_arr + mx_arr)
    half = 0.5 * (mx_arr - mn_arr)
    return WorkcellObstacle(
        name=name,
        category=category,
        shape="box",
        pos=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
        size=(float(half[0]), float(half[1]), float(half[2])),
        rgba=rgba,
        allow_base_contact=allow_base_contact,
    )


def default_workcell_obstacles() -> list[WorkcellObstacle]:
    """Return static obstacles around Nero in ``base_link`` frame (unit: meters)."""

    return [
        # --- Table & baseplate mounting zone (allow base_link/link1 adjacency) ---
        _box_from_bounds(
            "worktable_top",
            "table",
            (-0.52, -0.42, -0.025),
            (0.11, 0.42, 0.000),
            rgba=(0.20, 0.22, 0.25, 0.90),
            allow_base_contact=True,
        ),
        _box_from_bounds(
            "worktable_under_frame",
            "table",
            (-0.55, -0.42, -0.750),
            (0.11, 0.42, -0.025),
            rgba=(0.18, 0.18, 0.20, 0.50),
            allow_base_contact=True,
        ),
        _box_from_bounds(
            "baseplate_clamps",
            "baseplate",
            (-0.095, -0.072, -0.010),
            (0.065, 0.072, 0.010),
            rgba=(0.12, 0.12, 0.14, 0.90),
            allow_base_contact=True,
        ),
        _box_from_bounds(
            "base_rear_cable_bundle",
            "cable",
            (0.030, 0.020, -0.530),
            (0.115, 0.350, 0.055),
            rgba=(0.25, 0.20, 0.15, 0.70),
            allow_base_contact=True,
        ),
        _box_from_bounds(
            "room_floor",
            "room",
            (-1.60, -1.60, -0.850),
            (1.40, 1.60, -0.750),
            rgba=(0.35, 0.32, 0.28, 0.40),
            allow_base_contact=True,
        ),
        # --- Tabletop items kept in place (not cleared) ---
        _box_from_bounds(
            "prop_tissue_box",
            "table_prop",
            (-0.158, -0.380, 0.000),
            (0.003, -0.214, 0.090),
            rgba=(0.82, 0.42, 0.30, 0.75),
        ),
        _box_from_bounds(
            "prop_tissue_pack",
            "table_prop",
            (-0.292, 0.183, 0.000),
            (-0.188, 0.297, 0.128),
            rgba=(0.30, 0.72, 0.75, 0.75),
        ),
        # --- External D435i tabletop stand + swing arms + camera + cable loop ---
        _box_from_bounds(
            "d435i_stand_clamp",
            "camera_stand",
            (-0.540, 0.235, -0.110),
            (-0.470, 0.315, 0.002),
            rgba=(0.15, 0.15, 0.15, 0.85),
        ),
        WorkcellObstacle(
            name="d435i_stand_pole",
            category="camera_stand",
            shape="cylinder",
            pos=(-0.505, 0.275, 0.410),
            size=(0.026, 0.415),
            rgba=(0.18, 0.18, 0.20, 0.90),
        ),
        _box_from_bounds(
            "d435i_swing_link_1",
            "camera_stand",
            (-0.638, 0.150, 0.566),
            (-0.480, 0.299, 0.604),
            rgba=(0.22, 0.22, 0.25, 0.90),
        ),
        _box_from_bounds(
            "d435i_swing_link_2",
            "camera_stand",
            (-0.634, 0.005, 0.607),
            (-0.597, 0.190, 0.649),
            rgba=(0.22, 0.22, 0.25, 0.90),
        ),
        _box_from_bounds(
            "d435i_swing_link_3",
            "camera_stand",
            (-0.640, -0.072, 0.644),
            (-0.462, 0.045, 0.691),
            rgba=(0.22, 0.22, 0.25, 0.90),
        ),
        _box_from_bounds(
            "d435i_ballhead_camera",
            "camera_stand",
            (-0.502, -0.096, 0.682),
            (-0.431, -0.001, 0.738),
            rgba=(0.70, 0.72, 0.75, 0.95),
        ),
        _box_from_bounds(
            "d435i_service_cable_loop",
            "cable",
            (-0.550, -0.010, 0.000),
            (-0.415, 0.320, 0.760),
            rgba=(0.20, 0.20, 0.24, 0.35),
        ),
        # --- Surrounding room furniture & wall ---
        _box_from_bounds(
            "room_sofa",
            "furniture",
            (0.105, 0.156, -0.750),
            (0.871, 1.500, 0.262),
            rgba=(0.55, 0.50, 0.60, 0.45),
        ),
        _box_from_bounds(
            "room_bed_duvet",
            "furniture",
            (-1.180, -1.600, -0.446),
            (1.016, -0.420, 0.455),
            rgba=(0.45, 0.52, 0.62, 0.45),
        ),
        _box_from_bounds(
            "room_bed_headboard",
            "furniture",
            (0.930, -1.600, 0.310),
            (1.020, -0.450, 0.780),
            rgba=(0.50, 0.48, 0.46, 0.45),
        ),
        _box_from_bounds(
            "room_bedside_table_carton",
            "furniture",
            (0.630, -0.300, -0.750),
            (1.060, 0.180, 0.175),
            rgba=(0.68, 0.38, 0.32, 0.50),
        ),
        _box_from_bounds(
            "room_back_wall",
            "room",
            (1.070, -1.600, -0.750),
            (1.140, 1.600, 1.850),
            rgba=(0.75, 0.75, 0.75, 0.25),
        ),
    ]
