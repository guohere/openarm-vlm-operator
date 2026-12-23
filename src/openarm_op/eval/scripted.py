"""Milestone 1 checks: scripted stacking and camera accuracy, scored against ground truth.

The scripted operator reads ground-truth poses. It tests control, not perception, and is
never part of a benchmark condition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from ..control.primitives import Primitives
from ..env.camera_geometry import camera_pose_world, pixel_to_base, pixel_to_camera
from ..env.openarm_scene import CAMERAS, OpenArmScene
from ..env.tasks import spawn

STACK = ["yellow_cube", "green_cube", "red_cube_1"]  # bottom to top
XY_TOL, Z_TOL = 0.010, 0.005


@dataclass
class StackReport:
    seed: int
    success: bool
    xy_error_mm: list[float]  # each cube relative to the one below it
    table_contacts: int
    self_contacts: int
    messages: list[str]


def run_stack(
    seed: int, scene: OpenArmScene | None = None, on_tick: Callable[[], None] | None = None
) -> StackReport:
    """Build a three-cube tower: two picks and two places from a random layout."""
    scene = scene or OpenArmScene()
    robot = Primitives(scene, on_tick=on_tick)
    spawn(scene, STACK, seed)
    messages, ok = [], True
    for below, top in zip(STACK, STACK[1:]):
        (xyz, yaw), (base_xyz, base_yaw) = scene.gt_object_pose(top), scene.gt_object_pose(below)
        height = 2 * scene.model.geom(top).size[2]
        pick = robot.pick_at(*xyz, np.degrees(yaw))
        messages.append(f"pick {top}: {pick.message}")
        ok &= pick.success
        if not pick.success:
            break
        # Release 1 mm above contact so the arm never presses on the tower.
        place = robot.place_at(*(base_xyz + [0, 0, height + 0.001]), np.degrees(base_yaw))
        messages.append(f"place on {below}: {place.message}")
        ok &= place.success
        if not place.success:
            break
    robot.go_home()
    robot._hold(1.0)  # a badly balanced tower falls here

    errors = []
    for below, top in zip(STACK, STACK[1:]):
        offset = scene.gt_object_pose(top)[0] - scene.gt_object_pose(below)[0]
        xy = float(np.linalg.norm(offset[:2]))
        errors.append(round(xy * 1000, 2))
        ok &= xy < XY_TOL and abs(offset[2] - 2 * scene.model.geom(top).size[2]) < Z_TOL
    return StackReport(
        seed, bool(ok), errors, scene.table_contact_steps, scene.self_contact_steps, messages
    )


def estimate_center(points: np.ndarray, table_z: float) -> np.ndarray:
    """Centre of an upright box resting on the table, from the points a camera sees.

    A camera only sees surfaces, so the raw point mean sits up to half an object away
    from the body centre. The top face gives x and y, and the box spans from it down to
    the known table height.
    """
    top_z = np.percentile(points[:, 2], 95)
    top = points[np.abs(points[:, 2] - top_z) < 0.003]
    xy = (top[:, :2].min(axis=0) + top[:, :2].max(axis=0)) / 2
    return np.array([xy[0], xy[1], (top_z + table_z) / 2])


def camera_errors(scene: OpenArmScene, camera: str, names: list[str]) -> dict[str, dict]:
    """Unprojection errors in metres for every named object the camera sees well.

    ``surface``  each object pixel against an exact ray cast, so geometry alone
    ``center``   estimated object centre against the ground-truth body position
    """
    frame = scene.capture(camera)
    cam_id = scene.model.camera(CAMERAS[camera]).id
    T_world_cv = camera_pose_world(scene.data, cam_id)
    out = {}
    for name in names:
        v, u = np.nonzero(scene.gt_mask(name, camera))
        on_border = u.size and (
            u.min() == 0 or v.min() == 0 or u.max() == frame.K.width - 1
            or v.max() == frame.K.height - 1
        )
        if u.size < 200 or on_border:
            continue
        points = pixel_to_base(u, v, frame.depth[v, u], frame.K, frame.T_base_cv)
        errors = []
        for i in np.linspace(0, u.size - 1, 50).astype(int):
            ray = T_world_cv[:3, :3] @ pixel_to_camera(u[i], v[i], 1.0, frame.K)
            ray /= np.linalg.norm(ray)
            hit = np.zeros(1, np.int32)
            dist = mujoco.mj_ray(
                scene.model, scene.data, T_world_cv[:3, 3], ray, None, 1, -1, hit, None
            )
            if hit[0] != scene.model.geom(name).id:
                continue  # silhouette pixel: the ray grazes past the object
            point = scene.T_base_world[:3, :3] @ (T_world_cv[:3, 3] + dist * ray)
            errors.append(np.linalg.norm(point + scene.T_base_world[:3, 3] - points[i]))
        center = estimate_center(points, scene.table_z)
        out[name] = {
            "surface": float(np.max(errors)),
            "center": float(np.linalg.norm(center - scene.gt_object_pose(name)[0])),
        }
    return out
