"""MuJoCo workcell builder, exact collision auditor, URDF/XML exporter, and renderer for Nero."""

from __future__ import annotations

import functools
import os
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from numpy.typing import ArrayLike, NDArray
import pinocchio as pin
from scipy.spatial.transform import Rotation

from examples.nero.workcell_config import (
    D405_ADAPTER_BOX_IN_FLANGE,
    D405_BODY_BOX_IN_FLANGE,
    DEFAULT_NERO_MESH_DIR,
    DEFAULT_NERO_URDF,
    NERO_ARM_JOINT_NAMES,
    NERO_ARM_STL_FILES,
    NERO_DEFAULT_LOCKED_POSITIONS,
    NERO_END_EFFECTOR_STL_FILES,
    NERO_JOINT_POSITION_LIMITS,
    NERO_LOCKED_GRIPPER_JOINTS,
    WorkcellObstacle,
    default_workcell_obstacles,
)
from robot_calibration.dynamics import PinocchioDynamicsModel


# Arm body colors for crisp visual distinction in MuJoCo previews.
_LINK_RGBA = (
    (0.18, 0.20, 0.23, 1.0),  # base_link
    (0.22, 0.24, 0.28, 1.0),  # link1
    (0.86, 0.88, 0.90, 1.0),  # link2
    (0.22, 0.24, 0.28, 1.0),  # link3
    (0.86, 0.88, 0.90, 1.0),  # link4
    (0.22, 0.24, 0.28, 1.0),  # link5
    (0.86, 0.88, 0.90, 1.0),  # link6
    (0.28, 0.30, 0.34, 1.0),  # link7
)


@dataclass(frozen=True)
class CollisionReport:
    """Collision distance report for a single joint configuration."""

    min_env_dist: float
    min_self_dist: float
    closest_env_pair: tuple[str, str]
    closest_self_pair: tuple[str, str]
    is_collision_free: bool


@dataclass(frozen=True)
class TrajectoryCollisionAudit:
    """Dense trajectory collision audit summary."""

    env_dists: NDArray[np.float64]
    self_dists: NDArray[np.float64]
    min_env_dist: float
    min_self_dist: float
    worst_env_pair: tuple[str, str]
    worst_self_pair: tuple[str, str]
    worst_env_sample_idx: int
    worst_self_sample_idx: int
    env_margin: float
    self_margin: float
    passed: bool


def read_stl_vertices(stl_path: str | Path) -> NDArray[np.float64]:
    """Read triangle vertices from a binary or ASCII STL file without extra deps."""

    path = Path(stl_path)
    raw = path.read_bytes()
    if len(raw) >= 84:
        n_tris = struct.unpack("<I", raw[80:84])[0]
        if 84 + n_tris * 50 == len(raw):
            dt = np.dtype(
                [
                    ("normal", "<f4", 3),
                    ("v1", "<f4", 3),
                    ("v2", "<f4", 3),
                    ("v3", "<f4", 3),
                    ("attr", "<u2"),
                ]
            )
            tris = np.frombuffer(raw, dtype=dt, offset=84, count=n_tris)
            verts = np.vstack([tris["v1"], tris["v2"], tris["v3"]]).astype(np.float64)
            return verts
    # ASCII STL fallback.
    verts_list = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0] == "vertex":
            verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not verts_list:
        raise ValueError(f"failed to parse STL vertices from {path}")
    return np.asarray(verts_list, dtype=np.float64)


@functools.lru_cache(maxsize=32)
def _stl_aabb(stl_path_str: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return cached ``(center, half_extents)`` bounding box of an STL mesh."""

    verts = read_stl_vertices(stl_path_str)
    mn = np.min(verts, axis=0)
    mx = np.max(verts, axis=0)
    center = 0.5 * (mn + mx)
    half = np.maximum(0.5 * (mx - mn), 1e-3)
    return (
        (float(center[0]), float(center[1]), float(center[2])),
        (float(half[0]), float(half[1]), float(half[2])),
    )


def _rot_to_mj_quat(rot: NDArray[np.float64]) -> list[float]:
    """Convert 3x3 rotation matrix to MuJoCo [w, x, y, z] quaternion."""

    xyzw = Rotation.from_matrix(rot).as_quat()
    return [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def _transform_points(points: NDArray[np.float64], placement: pin.SE3) -> NDArray[np.float64]:
    return (points @ placement.rotation.T) + placement.translation[None, :]


def load_reduced_nero_dynamics(
    urdf_path: str | Path = DEFAULT_NERO_URDF,
    *,
    include_motor_dynamics: bool = False,
    gripper_width: float = 0.0,
) -> PinocchioDynamicsModel:
    """Load the 7-DOF reduced Pinocchio model for Nero with gripper rigidly closed."""

    half_w = 0.5 * float(gripper_width)
    locked_pos = {
        "gripper_joint1": half_w,
        "gripper_joint2": -half_w,
    }
    return PinocchioDynamicsModel.from_urdf(
        urdf_path,
        include_motor_dynamics=include_motor_dynamics,
        model_only=True,
        locked_joint_names=NERO_LOCKED_GRIPPER_JOINTS,
        locked_joint_positions=locked_pos,
    )


def _frame_placement_in_joint(model: pin.Model, frame_name: str, joint_id: int) -> pin.SE3:
    if not model.existFrame(frame_name):
        raise ValueError(f"frame {frame_name!r} not found in reduced Pinocchio model")
    frame = model.frames[model.getFrameId(frame_name)]
    parent_joint = int(frame.parentJoint if hasattr(frame, "parentJoint") else frame.parent)
    if parent_joint != int(joint_id):
        raise ValueError(
            f"expected frame {frame_name!r} parentJoint={joint_id}, got {parent_joint}"
        )
    return frame.placement


def link_com_boxes_from_stl(
    urdf_path: str | Path = DEFAULT_NERO_URDF,
    *,
    mesh_dir: str | Path = DEFAULT_NERO_MESH_DIR,
    include_d405: bool = True,
    gripper_width: float = 0.0,
    padding: float = 0.015,
) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Return conservative per-link CoM bounding boxes ``(p_min, p_max)`` in link frames."""

    dynamics = load_reduced_nero_dynamics(urdf_path, gripper_width=gripper_width)
    model = dynamics.robot.model
    meshes = Path(mesh_dir)
    boxes: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    for link_idx in range(1, 8):
        verts = read_stl_vertices(meshes / NERO_ARM_STL_FILES[link_idx - 1])
        all_pts = [verts]
        if link_idx == 7:
            ee_specs = [
                ("gripper_flange", "gripper_flange.stl"),
                ("gripper_base", "gripper_base.stl"),
                ("gripper_link1", "gripper_link1.stl"),
                ("gripper_link2", "gripper_link2.stl"),
            ]
            for frame_name, stl_name in ee_specs:
                placement = _frame_placement_in_joint(model, frame_name, 7)
                ee_verts = read_stl_vertices(meshes / stl_name)
                all_pts.append(_transform_points(ee_verts, placement))
            if include_d405:
                flange_se3 = _frame_placement_in_joint(model, "gripper_flange", 7)
                for box in (D405_ADAPTER_BOX_IN_FLANGE, D405_BODY_BOX_IN_FLANGE):
                    c = np.asarray(box["pos"], dtype=float)
                    s = np.asarray(box["size"], dtype=float)
                    corners = c + np.array(
                        [
                            [dx, dy, dz]
                            for dx in (-s[0], s[0])
                            for dy in (-s[1], s[1])
                            for dz in (-s[2], s[2])
                        ],
                        dtype=float,
                    )
                    all_pts.append(_transform_points(corners, flange_se3))

        pts = np.vstack(all_pts)
        # Ensure nominal CAD CoM also lies strictly inside the box with padding.
        nom_com = np.asarray(model.inertias[link_idx].lever, dtype=float).reshape(1, 3)
        pts = np.vstack([pts, nom_com])
        p_min = np.min(pts, axis=0) - float(padding)
        p_max = np.max(pts, axis=0) + float(padding)
        boxes.append((p_min, p_max))
    return boxes


def _pinocchio_inertia_to_mujoco(inertia: pin.Inertia) -> tuple[float, list[float], list[float]]:
    mass = float(inertia.mass)
    ipos = [float(v) for v in inertia.lever]
    mat = np.asarray(inertia.inertia, dtype=float)
    # MuJoCo fullinertia ordering: [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] about body CoM.
    fullinertia = [
        float(mat[0, 0]),
        float(mat[1, 1]),
        float(mat[2, 2]),
        float(mat[0, 1]),
        float(mat[0, 2]),
        float(mat[1, 2]),
    ]
    return mass, ipos, fullinertia


def _full_param_blocks_to_inertias(
    full_dynamic_params: ArrayLike,
    *,
    n_links: int = 7,
    include_motor_dynamics: bool = False,
) -> list[pin.Inertia]:
    params = np.asarray(full_dynamic_params, dtype=float).reshape(-1)
    width = 11 if include_motor_dynamics else 10
    if params.size != n_links * width:
        raise ValueError("full_dynamic_params size mismatch")
    inertias: list[pin.Inertia] = []
    for idx in range(n_links):
        block = params[idx * width : idx * width + 10]
        inertias.append(pin.Inertia.FromDynamicParameters(block))
    return inertias


def build_nero_mujoco_spec(
    *,
    urdf_path: str | Path = DEFAULT_NERO_URDF,
    mesh_dir: str | Path = DEFAULT_NERO_MESH_DIR,
    include_workcell: bool = True,
    include_d405: bool = True,
    gripper_width: float = 0.0,
    identified_full_params: ArrayLike | None = None,
    include_motor_dynamics: bool = False,
    joint_damping: ArrayLike | None = None,
    joint_armature: ArrayLike | None = None,
    actuator_kp: ArrayLike | None = None,
    actuator_kd: ArrayLike | None = None,
    obstacles: Sequence[WorkcellObstacle] | None = None,
) -> mujoco.MjSpec:
    """Build a MuJoCo ``MjSpec`` for 7-DOF Nero + Gripper + D405 + real workcell."""

    dynamics = load_reduced_nero_dynamics(
        urdf_path,
        include_motor_dynamics=include_motor_dynamics,
        gripper_width=gripper_width,
    )
    model = dynamics.robot.model
    meshes = Path(mesh_dir)

    if identified_full_params is not None:
        link_inertias = _full_param_blocks_to_inertias(
            identified_full_params,
            n_links=7,
            include_motor_dynamics=include_motor_dynamics,
        )
    else:
        link_inertias = [model.inertias[i] for i in range(1, 8)]

    spec = mujoco.MjSpec()
    spec.modelname = "agilex_nero_workcell"
    spec.compiler.degree = False
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.option.timestep = 0.002
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.ccd_iterations = 200

    # Visual & lighting defaults for clean previews.
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    spec.visual.headlight.specular = [0.2, 0.2, 0.2]

    # Register arm + gripper STL mesh assets.
    all_stl_names = ("base_link.stl", *NERO_ARM_STL_FILES, *NERO_END_EFFECTOR_STL_FILES)
    for stl_name in all_stl_names:
        stl_path = meshes / stl_name
        if not stl_path.exists():
            raise FileNotFoundError(f"missing Nero STL mesh: {stl_path}")
        mesh_asset = spec.add_mesh(name=Path(stl_name).stem)
        mesh_asset.file = str(stl_path.resolve())

    # Studio lights & overview cameras.
    spec.worldbody.add_light(
        name="key_light",
        pos=[0.8, -0.8, 1.8],
        dir=[-0.4, 0.4, -0.9],
        diffuse=[0.85, 0.85, 0.85],
    )
    spec.worldbody.add_camera(
        name="front_iso",
        pos=[1.15, -1.15, 1.15],
        xyaxes=[0.707, 0.707, 0.0, -0.35, 0.35, 0.866],
    )
    spec.worldbody.add_camera(
        name="side_view",
        pos=[0.10, -1.55, 0.65],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.25, 0.968],
    )
    spec.worldbody.add_camera(
        name="top_view",
        pos=[-0.15, 0.0, 1.85],
        xyaxes=[0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
    )

    # Fixed base_link geom attached on worldbody: keep high-poly STL visual-only and
    # pair with tight analytical box collision proxies for exact mj_geomDistance checks.
    base_body = spec.worldbody.add_body(name="base_link", pos=[0.0, 0.0, 0.0])
    base_mass, base_ipos, base_fi = _pinocchio_inertia_to_mujoco(model.inertias[0])
    if base_mass > 0.0:
        base_body.mass = base_mass
        base_body.ipos = base_ipos
        base_body.fullinertia = base_fi
    else:
        base_body.mass = 1.0
        base_body.ipos = [0.0, 0.0, 0.04]
        base_body.diaginertia = [0.001, 0.001, 0.001]
    base_body.add_geom(
        name="vis_base_link_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="base_link",
        rgba=list(_LINK_RGBA[0]),
        group=0,
        contype=0,
        conaffinity=0,
    )
    base_ctr, base_half = _stl_aabb(str((meshes / "base_link.stl").resolve()))
    base_body.add_geom(
        name="arm_base_link_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(base_half),
        pos=list(base_ctr),
        rgba=[0.2, 0.7, 0.9, 0.25],
        group=3,
        contype=1,
        conaffinity=1,
    )

    damping_arr = (
        np.zeros(7, dtype=float)
        if joint_damping is None
        else np.asarray(joint_damping, dtype=float).reshape(7)
    )
    armature_arr = (
        np.zeros(7, dtype=float)
        if joint_armature is None
        else np.asarray(joint_armature, dtype=float).reshape(7)
    )

    parent_body = base_body
    link_body_names = ["base_link"]
    for idx in range(1, 8):
        placement = model.jointPlacements[idx]
        link_name = f"link{idx}"
        link_body_names.append(link_name)
        body = parent_body.add_body(
            name=link_name,
            pos=[float(v) for v in placement.translation],
            quat=_rot_to_mj_quat(placement.rotation),
        )
        mass, ipos, fullinertia = _pinocchio_inertia_to_mujoco(link_inertias[idx - 1])
        body.mass = mass
        body.ipos = ipos
        body.fullinertia = fullinertia

        jname = NERO_ARM_JOINT_NAMES[idx - 1]
        jlimit = NERO_JOINT_POSITION_LIMITS[idx - 1]
        body.add_joint(
            name=jname,
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 0.0, 1.0],
            range=[float(jlimit[0]), float(jlimit[1])],
            damping=float(damping_arr[idx - 1]),
            armature=float(armature_arr[idx - 1]),
        )
        body.add_geom(
            name=f"vis_{link_name}_geom",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=link_name,
            rgba=list(_LINK_RGBA[idx]),
            group=0,
            contype=0,
            conaffinity=0,
        )
        link_ctr, link_half = _stl_aabb(str((meshes / NERO_ARM_STL_FILES[idx - 1]).resolve()))
        body.add_geom(
            name=f"arm_{link_name}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(link_half),
            pos=list(link_ctr),
            rgba=[0.2, 0.7, 0.9, 0.25],
            group=3,
            contype=1,
            conaffinity=1,
        )

        if idx == 7:
            # Attach end-effector visual meshes + tight analytical box collision proxies.
            for frame_name, mesh_stem, rgba in (
                ("gripper_flange", "gripper_flange", (0.25, 0.25, 0.28, 1.0)),
                ("gripper_base", "gripper_base", (0.20, 0.22, 0.25, 1.0)),
                ("gripper_link1", "gripper_link1", (0.72, 0.74, 0.78, 1.0)),
                ("gripper_link2", "gripper_link2", (0.72, 0.74, 0.78, 1.0)),
            ):
                f_se3 = _frame_placement_in_joint(model, frame_name, 7)
                body.add_geom(
                    name=f"vis_{frame_name}_geom",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=mesh_stem,
                    pos=[float(v) for v in f_se3.translation],
                    quat=_rot_to_mj_quat(f_se3.rotation),
                    rgba=list(rgba),
                    group=0,
                    contype=0,
                    conaffinity=0,
                )
                ee_ctr, ee_half = _stl_aabb(str((meshes / f"{mesh_stem}.stl").resolve()))
                box_in_link7 = f_se3 * pin.SE3(np.eye(3), np.asarray(ee_ctr, dtype=float))
                body.add_geom(
                    name=f"arm_{frame_name}_col",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=list(ee_half),
                    pos=[float(v) for v in box_in_link7.translation],
                    quat=_rot_to_mj_quat(box_in_link7.rotation),
                    rgba=[0.2, 0.7, 0.9, 0.25],
                    group=3,
                    contype=1,
                    conaffinity=1,
                )
            if include_d405:
                flange_se3 = _frame_placement_in_joint(model, "gripper_flange", 7)
                for box in (D405_ADAPTER_BOX_IN_FLANGE, D405_BODY_BOX_IN_FLANGE):
                    local_se3 = pin.SE3(
                        np.eye(3),
                        np.asarray(box["pos"], dtype=float),
                    )
                    in_link7 = flange_se3 * local_se3
                    body.add_geom(
                        name=f"arm_{box['name']}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=list(box["size"]),
                        pos=[float(v) for v in in_link7.translation],
                        quat=_rot_to_mj_quat(in_link7.rotation),
                        rgba=list(box["rgba"]),
                        group=0,
                        contype=1,
                        conaffinity=1,
                    )

        parent_body = body

    # Exclude adjacent arm links (and link0<->link2 which shares shoulder pivot).
    for i in range(len(link_body_names) - 1):
        spec.add_exclude(bodyname1=link_body_names[i], bodyname2=link_body_names[i + 1])
    spec.add_exclude(bodyname1="base_link", bodyname2="link2")
    spec.add_exclude(bodyname1="link1", bodyname2="link3")
    spec.add_exclude(bodyname1="link3", bodyname2="link5")
    spec.add_exclude(bodyname1="link5", bodyname2="link7")

    # Add workcell obstacles to worldbody.
    if include_workcell:
        obs_list = list(obstacles) if obstacles is not None else default_workcell_obstacles()
        for obs in obs_list:
            obs_body = spec.worldbody.add_body(
                name=f"obs_{obs.name}",
                pos=list(obs.pos),
            )
            geom_type = (
                mujoco.mjtGeom.mjGEOM_CYLINDER
                if obs.shape == "cylinder"
                else mujoco.mjtGeom.mjGEOM_BOX
            )
            geom_size = (
                [float(obs.size[0]), float(obs.size[1]), 0.0]
                if obs.shape == "cylinder"
                else [float(obs.size[0]), float(obs.size[1]), float(obs.size[2])]
            )
            obs_body.add_geom(
                name=f"env_{obs.name}",
                type=geom_type,
                size=geom_size,
                rgba=list(obs.rgba),
                contype=2,
                conaffinity=1,
            )
            if obs.allow_base_contact:
                spec.add_exclude(bodyname1="base_link", bodyname2=f"obs_{obs.name}")
                spec.add_exclude(bodyname1="link1", bodyname2=f"obs_{obs.name}")

    # Actuators: motor actuators by default, or position/velocity servos when kp/kd given.
    if actuator_kp is not None or actuator_kd is not None:
        kp_arr = (
            np.full(7, 80.0, dtype=float)
            if actuator_kp is None
            else np.asarray(actuator_kp, dtype=float).reshape(7)
        )
        kd_arr = (
            np.full(7, 4.0, dtype=float)
            if actuator_kd is None
            else np.asarray(actuator_kd, dtype=float).reshape(7)
        )
        for idx, jname in enumerate(NERO_ARM_JOINT_NAMES):
            act_p = spec.add_actuator(name=f"pos_{jname}", target=jname)
            act_p.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act_p.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act_p.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act_p.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act_p.gainprm[0] = float(kp_arr[idx])
            act_p.biasprm[1] = -float(kp_arr[idx])
            act_v = spec.add_actuator(name=f"vel_{jname}", target=jname)
            act_v.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act_v.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act_v.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act_v.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act_v.gainprm[0] = float(kd_arr[idx])
            act_v.biasprm[2] = -float(kd_arr[idx])
    else:
        for idx, jname in enumerate(NERO_ARM_JOINT_NAMES):
            act = spec.add_actuator(name=f"tau_{jname}", target=jname)
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_NONE
            act.gainprm[0] = 1.0

    return spec


def build_nero_mujoco_model(**kwargs: Any) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile and return ``(MjModel, MjData)`` from ``build_nero_mujoco_spec``."""

    spec = build_nero_mujoco_spec(**kwargs)
    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data


class NeroWorkcellCollisionChecker:
    """Fast signed-distance collision checker backed by MuJoCo's geom distance engine."""

    def __init__(
        self,
        *,
        urdf_path: str | Path = DEFAULT_NERO_URDF,
        mesh_dir: str | Path = DEFAULT_NERO_MESH_DIR,
        include_d405: bool = True,
        gripper_width: float = 0.0,
        obstacles: Sequence[WorkcellObstacle] | None = None,
        distmax: float = 0.6,
    ) -> None:
        self.model, self.data = build_nero_mujoco_model(
            urdf_path=urdf_path,
            mesh_dir=mesh_dir,
            include_workcell=True,
            include_d405=include_d405,
            gripper_width=gripper_width,
            obstacles=obstacles,
        )
        self.distmax = float(distmax)

        excluded_body_pairs: set[tuple[int, int]] = set()
        for idx in range(self.model.nexclude):
            sig = int(self.model.exclude_signature[idx])
            b1 = sig >> 16
            b2 = sig & 0xFFFF
            excluded_body_pairs.add((min(b1, b2), max(b1, b2)))

        arm_geoms: list[int] = []
        env_geoms: list[int] = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if int(self.model.geom_contype[gid]) == 0:
                continue
            if gname.startswith("arm_"):
                arm_geoms.append(gid)
            elif gname.startswith("env_"):
                env_geoms.append(gid)

        self.geom_names: dict[int, str] = {
            gid: (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}")
            for gid in range(self.model.ngeom)
        }
        self.geom_rbound = np.asarray(self.model.geom_rbound, dtype=float)

        self.env_pairs: list[tuple[int, int]] = []
        for agid in arm_geoms:
            ab = int(self.model.geom_bodyid[agid])
            for egid in env_geoms:
                eb = int(self.model.geom_bodyid[egid])
                key = (min(ab, eb), max(ab, eb))
                if key not in excluded_body_pairs:
                    self.env_pairs.append((agid, egid))

        self.self_pairs: list[tuple[int, int]] = []
        for i, g1 in enumerate(arm_geoms):
            b1 = int(self.model.geom_bodyid[g1])
            for g2 in arm_geoms[i + 1 :]:
                b2 = int(self.model.geom_bodyid[g2])
                if b1 == b2:
                    continue
                key = (min(b1, b2), max(b1, b2))
                if key not in excluded_body_pairs:
                    self.self_pairs.append((g1, g2))

    def check_configuration(
        self,
        q: ArrayLike,
        *,
        env_margin: float = 0.04,
        self_margin: float = 0.015,
    ) -> CollisionReport:
        q_arr = np.asarray(q, dtype=float).reshape(7)
        self.data.qpos[:7] = q_arr
        mujoco.mj_kinematics(self.model, self.data)
        geom_xpos = self.data.geom_xpos
        rbound = self.geom_rbound

        min_env = float(self.distmax)
        worst_env = ("", "")
        fromto = np.zeros(6, dtype=float)
        for g1, g2 in self.env_pairs:
            # Fast bounding-sphere cull: exact distance >= center_dist - r1 - r2.
            center_dist = float(np.linalg.norm(geom_xpos[g1] - geom_xpos[g2]))
            if center_dist - (rbound[g1] + rbound[g2]) >= min_env:
                continue
            d = float(
                mujoco.mj_geomDistance(
                    self.model, self.data, g1, g2, min_env, fromto
                )
            )
            if d < min_env:
                min_env = d
                worst_env = (self.geom_names[g1], self.geom_names[g2])

        min_self = float(self.distmax)
        worst_self = ("", "")
        for g1, g2 in self.self_pairs:
            center_dist = float(np.linalg.norm(geom_xpos[g1] - geom_xpos[g2]))
            if center_dist - (rbound[g1] + rbound[g2]) >= min_self:
                continue
            d = float(
                mujoco.mj_geomDistance(
                    self.model, self.data, g1, g2, min_self, fromto
                )
            )
            if d < min_self:
                min_self = d
                worst_self = (self.geom_names[g1], self.geom_names[g2])

        return CollisionReport(
            min_env_dist=min_env,
            min_self_dist=min_self,
            closest_env_pair=worst_env,
            closest_self_pair=worst_self,
            is_collision_free=(min_env >= env_margin and min_self >= self_margin),
        )

    def audit_trajectory(
        self,
        q_traj: ArrayLike,
        *,
        env_margin: float = 0.04,
        self_margin: float = 0.015,
    ) -> TrajectoryCollisionAudit:
        """Evaluate collision clearances across a trajectory ``(7, N)`` or ``(N, 7)``."""

        q_mat = np.asarray(q_traj, dtype=float)
        if q_mat.ndim != 2:
            raise ValueError("q_traj must be 2D")
        if q_mat.shape[0] == 7 and q_mat.shape[1] != 7:
            q_mat = q_mat.T
        elif q_mat.shape[1] != 7:
            raise ValueError("q_traj must have 7 joints")

        n_samples = q_mat.shape[0]
        env_dists = np.empty(n_samples, dtype=float)
        self_dists = np.empty(n_samples, dtype=float)
        env_pairs: list[tuple[str, str]] = []
        self_pairs: list[tuple[str, str]] = []
        for idx in range(n_samples):
            rep = self.check_configuration(
                q_mat[idx],
                env_margin=env_margin,
                self_margin=self_margin,
            )
            env_dists[idx] = rep.min_env_dist
            self_dists[idx] = rep.min_self_dist
            env_pairs.append(rep.closest_env_pair)
            self_pairs.append(rep.closest_self_pair)

        worst_env_idx = int(np.argmin(env_dists))
        worst_self_idx = int(np.argmin(self_dists))
        min_env = float(env_dists[worst_env_idx])
        min_self = float(self_dists[worst_self_idx])
        return TrajectoryCollisionAudit(
            env_dists=env_dists,
            self_dists=self_dists,
            min_env_dist=min_env,
            min_self_dist=min_self,
            worst_env_pair=env_pairs[worst_env_idx],
            worst_self_pair=self_pairs[worst_self_idx],
            worst_env_sample_idx=worst_env_idx,
            worst_self_sample_idx=worst_self_idx,
            env_margin=float(env_margin),
            self_margin=float(self_margin),
            passed=(min_env >= env_margin and min_self >= self_margin),
        )


def export_identified_urdf(
    output_urdf_path: str | Path,
    full_dynamic_params: ArrayLike,
    *,
    source_urdf_path: str | Path = DEFAULT_NERO_URDF,
    include_motor_dynamics: bool = False,
) -> Path:
    """Write a Nero URDF with identified inertias merged into ``link1``..``link7``.

    Fixed distal sub-links (``gripper_flange``, ``gripper_base``, ``gripper_link1/2``,
    ``camera_stand_link``, ``camera_link``) already have their combined inertial
    contribution identified inside ``link7``, so their individual masses/inertias
    are zeroed to avoid double-counting when downstream Pinocchio/Isaac loaders
    parse the exported URDF.
    """

    inertias = _full_param_blocks_to_inertias(
        full_dynamic_params,
        n_links=7,
        include_motor_dynamics=include_motor_dynamics,
    )
    tree = ET.parse(source_urdf_path)
    root = tree.getroot()
    link_map = {f"link{i}": inertias[i - 1] for i in range(1, 8)}
    zero_links = {
        "gripper_flange",
        "gripper_base",
        "gripper_link1",
        "gripper_link2",
        "camera_stand_link",
        "camera_link",
    }

    for link in root.findall("link"):
        name = link.attrib.get("name", "")
        inertial = link.find("inertial")
        if inertial is None:
            continue
        if name in link_map:
            inert = link_map[name]
            origin = inertial.find("origin")
            if origin is None:
                origin = ET.SubElement(inertial, "origin")
            origin.attrib["rpy"] = "0 0 0"
            origin.attrib["xyz"] = " ".join(f"{float(v):.10g}" for v in inert.lever)
            mass_el = inertial.find("mass")
            if mass_el is None:
                mass_el = ET.SubElement(inertial, "mass")
            mass_el.attrib["value"] = f"{float(inert.mass):.10g}"
            inertia_el = inertial.find("inertia")
            if inertia_el is None:
                inertia_el = ET.SubElement(inertial, "inertia")
            mat = np.asarray(inert.inertia, dtype=float)
            inertia_el.attrib.update(
                {
                    "ixx": f"{mat[0, 0]:.10g}",
                    "ixy": f"{mat[0, 1]:.10g}",
                    "ixz": f"{mat[0, 2]:.10g}",
                    "iyy": f"{mat[1, 1]:.10g}",
                    "iyz": f"{mat[1, 2]:.10g}",
                    "izz": f"{mat[2, 2]:.10g}",
                }
            )
        elif name in zero_links:
            origin = inertial.find("origin")
            if origin is not None:
                origin.attrib["xyz"] = "0 0 0"
            mass_el = inertial.find("mass")
            if mass_el is not None:
                mass_el.attrib["value"] = "0"
            inertia_el = inertial.find("inertia")
            if inertia_el is not None:
                for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                    inertia_el.attrib[key] = "0"

    out_path = Path(output_urdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def export_identified_mujoco_xml(
    output_xml_path: str | Path,
    full_dynamic_params: ArrayLike,
    *,
    source_urdf_path: str | Path = DEFAULT_NERO_URDF,
    mesh_dir: str | Path = DEFAULT_NERO_MESH_DIR,
    include_workcell: bool = False,
    include_d405: bool = True,
    include_motor_dynamics: bool = False,
    joint_damping: ArrayLike | None = None,
) -> Path:
    """Compile and export an identified MuJoCo MJCF XML model."""

    spec = build_nero_mujoco_spec(
        urdf_path=source_urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=include_workcell,
        include_d405=include_d405,
        identified_full_params=full_dynamic_params,
        include_motor_dynamics=include_motor_dynamics,
        joint_damping=joint_damping,
    )
    out_path = Path(output_xml_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(spec.to_xml(), encoding="utf-8")
    return out_path


def render_workcell_trajectory_sheet(
    q_traj: ArrayLike,
    output_path: str | Path,
    *,
    urdf_path: str | Path = DEFAULT_NERO_URDF,
    mesh_dir: str | Path = DEFAULT_NERO_MESH_DIR,
    camera_name: str = "front_iso",
    n_frames: int = 6,
    width: int = 480,
    height: int = 360,
) -> Path | None:
    """Render a multi-frame MuJoCo workcell preview contact sheet."""

    q_mat = np.asarray(q_traj, dtype=float)
    if q_mat.ndim != 2:
        raise ValueError("q_traj must be 2D")
    if q_mat.shape[0] == 7 and q_mat.shape[1] != 7:
        q_mat = q_mat.T
    if q_mat.shape[1] != 7:
        raise ValueError("q_traj must have 7 joints")

    if "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    model, data = build_nero_mujoco_model(
        urdf_path=urdf_path,
        mesh_dir=mesh_dir,
        include_workcell=True,
        include_d405=True,
    )
    indices = np.linspace(0, q_mat.shape[0] - 1, num=max(1, n_frames), dtype=int)
    frames = []
    renderer = None
    for backend in (os.environ.get("MUJOCO_GL", "egl"), "osmesa"):
        try:
            os.environ["MUJOCO_GL"] = backend
            renderer = mujoco.Renderer(model, height=height, width=width)
            break
        except Exception:
            renderer = None
    if renderer is None:
        return None

    try:
        scene_option = mujoco.MjvOption()
        scene_option.geomgroup[3] = 0
        for idx in indices:
            data.qpos[:7] = q_mat[idx]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera_name, scene_option=scene_option)
            frames.append(renderer.render().copy())
    finally:
        renderer.close()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = min(3, len(frames))
    rows = int(np.ceil(len(frames) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.6 * rows), layout="constrained")
    axes_flat = np.atleast_1d(axes).reshape(-1)
    for k, ax in enumerate(axes_flat):
        if k < len(frames):
            ax.imshow(frames[k])
            ax.set_title(f"Sample {indices[k]}")
        ax.axis("off")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
