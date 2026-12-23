"""Pinhole camera geometry for MuJoCo RGB-D images.

Frames used here
    world  MuJoCo world
    base   robot base (OpenArm link0), the frame every tool speaks
    gl     MuJoCo / OpenGL camera: +x right, +y up,   looks along -z
    cv     OpenCV camera:          +x right, +y down, looks along +z

``T_a_b`` maps coordinates in frame b to frame a: ``p_a = T_a_b @ p_b``.

Pixel (u, v) = (column, row), with integer values at pixel centres. Depth is the
distance along the optical axis (cv z), not the length of the ray. That is what
MuJoCo's renderer and real RGB-D cameras both return.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

# Rotating 180 deg about x flips y (up -> down) and z (backward -> forward).
R_GL_CV = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_fovy(cls, fovy_deg: float, width: int, height: int) -> "Intrinsics":
        """MuJoCo gives only the vertical field of view; its pixels are square."""
        f = 0.5 * height / np.tan(0.5 * np.radians(fovy_deg))
        return cls(f, f, (width - 1) / 2, (height - 1) / 2, width, height)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform: R^T and -R^T t, no matrix inversion needed."""
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def transform(T_a_b: np.ndarray, points_b: np.ndarray) -> np.ndarray:
    """Apply a rigid transform to an (..., 3) array of points."""
    return np.asarray(points_b) @ T_a_b[:3, :3].T + T_a_b[:3, 3]


def camera_pose_world(data: mujoco.MjData, cam_id: int) -> np.ndarray:
    """T_world_cv from forward kinematics, so it is right for a moving camera too."""
    R_world_gl = data.cam_xmat[cam_id].reshape(3, 3)
    return make_T(R_world_gl @ R_GL_CV, data.cam_xpos[cam_id])


def pixel_to_camera(u, v, depth, K: Intrinsics) -> np.ndarray:
    """Back-project pixels with metric depth to (..., 3) points in the cv frame."""
    u, v, depth = np.broadcast_arrays(
        np.asarray(u, float), np.asarray(v, float), np.asarray(depth, float)
    )
    x = (u - K.cx) / K.fx * depth
    y = (v - K.cy) / K.fy * depth
    return np.stack([x, y, depth], axis=-1)


def camera_to_pixel(points_cv: np.ndarray, K: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Project (..., 3) cv-frame points to (uv, depth)."""
    p = np.asarray(points_cv, float)
    z = p[..., 2]
    uv = np.stack([K.fx * p[..., 0] / z + K.cx, K.fy * p[..., 1] / z + K.cy], axis=-1)
    return uv, z


def pixel_to_base(u, v, depth, K: Intrinsics, T_base_cv: np.ndarray) -> np.ndarray:
    """The full chain: pixel -> cv camera ray * depth -> robot base."""
    return transform(T_base_cv, pixel_to_camera(u, v, depth, K))


def base_to_pixel(points_base, K: Intrinsics, T_base_cv: np.ndarray):
    return camera_to_pixel(transform(invert_T(T_base_cv), points_base), K)
