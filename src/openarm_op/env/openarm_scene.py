"""MuJoCo workcell: OpenArm V1, table, objects and two RGB-D cameras."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

from .camera_geometry import (
    Intrinsics,
    camera_pose_world,
    invert_T,
    make_T,
    transform,
)
from .depth_noise import DepthNoise

REPO = Path(__file__).resolve().parents[3]
SCENE_XML = REPO / "assets/scenes/tabletop_openarm_v1.xml"
SCENE_CONFIG = REPO / "configs/scene_tabletop.yaml"

ARM_JOINTS = [f"openarm_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["openarm_finger_joint1", "openarm_finger_joint2"]
ARM_ACTUATORS = [f"joint{i}_ctrl" for i in range(1, 8)]
FINGER_ACTUATOR = "finger_ctrl"
BASE_BODY, HAND_BODY, TCP_BODY = "openarm_link0", "openarm_hand", "openarm_hand_tcp"
FINGER_GEOMS = ["openarm_right_finger_collision", "openarm_left_finger_collision"]
TABLE_GEOMS = ["table_top"] + [f"table_leg_{i}" for i in range(1, 5)]
OBJECTS = ["red_cube_1", "red_cube_2", "green_cube", "yellow_cube", "blue_block", "tall_box"]
ARM = "arm/"  # prefix of every upstream OpenArm name inside the composed scene
CAMERAS = {"head": "head_cam", "wrist": ARM + "wrist_cam"}


def openarm_dir() -> Path:
    """Source checkout of enactic/openarm_mujoco (the PyPI wheel has no V1)."""
    path = Path(os.environ.get("OPENARM_MUJOCO_DIR", REPO / "third_party/openarm_mujoco"))
    if not (path / "v1/single/single.xml").exists():
        raise FileNotFoundError(
            f"OpenArm V1 not found in {path}. Run `python scripts/fetch_openarm.py` "
            "or set OPENARM_MUJOCO_DIR."
        )
    return path


def load_config(path: Path | str = SCENE_CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def load_arm_spec() -> mujoco.MjSpec:
    """The upstream arm, unmodified. Also what the controller uses as its robot model."""
    return mujoco.MjSpec.from_file(str(openarm_dir() / "v1/single/single.xml"))


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def _add_wrist_camera(spec: mujoco.MjSpec, cfg: dict) -> None:
    # Untilted, the camera looks along hand +z. Image up is hand -x, which is world +x
    # at yaw 0, so the wrist and head images share the same left/right.
    tilt = np.radians(cfg["tilt_deg"])
    c, s = np.cos(tilt), np.sin(tilt)
    x_axis = np.array([0.0, -1.0, 0.0])
    look = np.array([-s, 0.0, c])  # towards the fingertips
    y_axis = np.cross(-look, x_axis)
    R = np.stack([x_axis, y_axis, -look], axis=1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.ravel())
    hand = spec.body(HAND_BODY)
    hand.add_camera(name="wrist_cam", pos=cfg["pos"], quat=quat, fovy=cfg["fovy_deg"])
    # Visual housing, behind the lens. No mass, no collision.
    hand.add_geom(
        name="wrist_cam_housing",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.012, 0.022, 0.010],
        pos=np.asarray(cfg["pos"]) - 0.012 * look,
        quat=quat,
        contype=0,
        conaffinity=0,
        mass=0,
        group=2,
        rgba=[0.1, 0.1, 0.12, 1],
    )


def build_model(cfg: dict) -> mujoco.MjModel:
    scene = mujoco.MjSpec.from_file(str(SCENE_XML))
    arm = load_arm_spec()
    for key in list(arm.keys):  # home key does not fit a scene with free objects
        arm.delete(key)
    _add_wrist_camera(arm, cfg["wrist_cam"])

    pos = np.asarray(cfg["arm"]["base_pos_world"], float)
    quat = _yaw_quat(np.radians(cfg["arm"]["base_yaw_deg"]))
    scene.worldbody.add_geom(
        name="pedestal",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.055, pos[2] / 2, 0],
        pos=[pos[0], pos[1], pos[2] / 2],
        material="steel",
        contype=0,
        conaffinity=0,
    )
    mount = scene.worldbody.add_frame(name="arm_mount", pos=pos, quat=quat)
    scene.attach(arm, frame=mount, prefix=ARM)
    return scene.compile()


@dataclass
class CameraFrame:
    """One calibrated RGB-D image. Everything a real camera driver would provide."""

    name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32, metres along the optical axis
    K: Intrinsics
    T_base_cv: np.ndarray  # camera pose in the robot base frame at capture time


class OpenArmScene:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.model = build_model(self.cfg)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.arm_qadr = np.array([m.joint(ARM + j).qposadr[0] for j in ARM_JOINTS])
        self.arm_vadr = np.array([m.joint(ARM + j).dofadr[0] for j in ARM_JOINTS])
        self.finger_qadr = np.array([m.joint(ARM + j).qposadr[0] for j in FINGER_JOINTS])
        self.finger_vadr = np.array([m.joint(ARM + j).dofadr[0] for j in FINGER_JOINTS])
        self.arm_act = np.array([m.actuator(ARM + a).id for a in ARM_ACTUATORS])
        self.finger_act = m.actuator(ARM + FINGER_ACTUATOR).id
        self.tcp_id = m.body(ARM + TCP_BODY).id
        self._table_geoms = {m.geom(g).id for g in TABLE_GEOMS}
        base = m.body(ARM + BASE_BODY).id
        self._robot_geoms = {
            g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == base
        }
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self.depth_noise: DepthNoise | None = None  # None: exact depth
        self.noise_rng = np.random.default_rng(0)
        self.table_contact_steps = 0
        self.self_contact_steps = 0
        mujoco.mj_forward(m, self.data)
        self.T_world_base = make_T(
            self.data.xmat[base].reshape(3, 3).copy(), self.data.xpos[base].copy()
        )
        self.T_base_world = invert_T(self.T_world_base)
        # Known from workcell calibration, like the base pose.
        surface = self.data.site_xpos[m.site("table_surface").id]
        self.table_z = float(transform(self.T_base_world, surface)[2])

    # ---- simulation -----------------------------------------------------------

    def reset(self, q_arm: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qadr] = q_arm
        self.data.qpos[self.finger_qadr] = self.cfg["gripper"]["open_q"]
        self.data.ctrl[self.arm_act] = q_arm
        self.data.ctrl[self.finger_act] = self.cfg["gripper"]["open_q"]
        self.table_contact_steps = self.self_contact_steps = 0
        mujoco.mj_forward(self.model, self.data)

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)
        table = own = False
        for g1, g2 in self.data.contact.geom[: self.data.ncon]:
            r1, r2 = g1 in self._robot_geoms, g2 in self._robot_geoms
            own |= r1 and r2
            table |= (r1 and g2 in self._table_geoms) or (r2 and g1 in self._table_geoms)
        self.table_contact_steps += table
        self.self_contact_steps += own

    def place_object(self, name: str, xyz_base, yaw: float = 0.0) -> None:
        """Teleport an object at episode setup."""
        adr = self.model.joint(name).qposadr[0]
        R = self.T_world_base[:3, :3]
        base_yaw = np.arctan2(R[1, 0], R[0, 0])
        self.data.qpos[adr : adr + 3] = transform(self.T_world_base, xyz_base)
        quat = _yaw_quat(base_yaw + yaw)
        self.data.qpos[adr + 3 : adr + 7] = quat
        self.data.qvel[self.model.joint(name).dofadr[0] :][:6] = 0
        mujoco.mj_forward(self.model, self.data)

    def show_state(self, qpos: np.ndarray) -> None:
        """Set a recorded state, to render it."""
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    # ---- robot state (proprioception) ------------------------------------------

    @property
    def q_arm(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    @property
    def q_fingers(self) -> np.ndarray:
        return self.data.qpos[self.finger_qadr].copy()

    # ---- cameras ---------------------------------------------------------------

    def _renderer(self, width: int, height: int) -> mujoco.Renderer:
        if (width, height) not in self._renderers:
            self._renderers[width, height] = mujoco.Renderer(self.model, height, width)
        return self._renderers[width, height]

    def _size(self, width, height) -> tuple[int, int]:
        r = self.cfg["render"]
        return width or r["width"], height or r["height"]

    def render_rgb(self, camera: str, width: int | None = None, height: int | None = None):
        r = self._renderer(*self._size(width, height))
        r.update_scene(self.data, CAMERAS.get(camera, camera))
        return r.render().copy()

    def capture(self, camera: str, width: int | None = None, height: int | None = None):
        """RGB-D frame from "head" or "wrist" with its calibration."""
        width, height = self._size(width, height)
        rgb = self.render_rgb(camera, width, height)
        r = self._renderer(width, height)
        r.enable_depth_rendering()
        depth = r.render().copy()
        r.disable_depth_rendering()
        cam_id = self.model.camera(CAMERAS[camera]).id
        K = Intrinsics.from_fovy(self.model.cam_fovy[cam_id], width, height)
        if self.depth_noise:
            depth = self.depth_noise.apply(depth, K.fx, self.noise_rng)
        return CameraFrame(
            name=camera,
            rgb=rgb,
            depth=depth,
            K=K,
            T_base_cv=self.T_base_world @ camera_pose_world(self.data, cam_id),
        )

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()

    # ---- simulator ground truth: evaluator, oracle mode and tests only ----------

    def gt_object_pose(self, name: str) -> tuple[np.ndarray, float]:
        """(centre in base frame, yaw in base frame)."""
        body = self.model.body(name).id
        R = self.T_base_world[:3, :3] @ self.data.xmat[body].reshape(3, 3)
        return (
            transform(self.T_base_world, self.data.xpos[body]),
            float(np.arctan2(R[1, 0], R[0, 0])),
        )

    def gt_mask(self, name: str, camera: str, width=None, height=None) -> np.ndarray:
        """Boolean image of the pixels that show this object."""
        return self._geom_mask([self.model.geom(name).id], camera, width, height)

    def gt_body_mask(self, name: str, camera: str) -> np.ndarray:
        """The same for a body made of several geoms, such as a tray."""
        body = self.model.body(name)
        first = body.geomadr[0]
        return self._geom_mask(range(first, first + body.geomnum[0]), camera)

    def _geom_mask(self, geoms, camera: str, width=None, height=None) -> np.ndarray:
        r = self._renderer(*self._size(width, height))
        r.enable_segmentation_rendering()
        r.update_scene(self.data, CAMERAS[camera])
        seg = r.render()
        r.disable_segmentation_rendering()
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        return is_geom & np.isin(seg[..., 0], list(geoms))
