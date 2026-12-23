import numpy as np
import pytest

from openarm_op.env.camera_geometry import (
    Intrinsics,
    base_to_pixel,
    invert_T,
    make_T,
    pixel_to_base,
    pixel_to_camera,
)
from openarm_op.env.openarm_scene import OpenArmScene, load_config
from openarm_op.env.tasks import spawn
from openarm_op.eval.scripted import STACK, camera_errors

MAX_CENTER_ERROR = 0.015  # the milestone gate
MAX_SURFACE_ERROR = 0.001


def assert_accurate(errors: dict) -> None:
    for name, e in errors.items():
        assert e["surface"] < MAX_SURFACE_ERROR, (name, e)
        assert e["center"] < MAX_CENTER_ERROR, (name, e)


def test_intrinsics_from_fovy():
    K = Intrinsics.from_fovy(90, 640, 480)
    assert K.fx == K.fy == pytest.approx(240)  # tan(45 deg) = 1
    assert (K.cx, K.cy) == (319.5, 239.5)


def test_cv_axes_point_right_down_forward():
    K = Intrinsics.from_fovy(60, 640, 480)
    x, y, z = pixel_to_camera(600, 400, 2.0, K)
    assert x > 0 and y > 0 and z == 2.0


def test_projection_round_trip():
    K = Intrinsics.from_fovy(50, 640, 480)
    c, s = np.cos(0.7), np.sin(0.7)
    T = make_T(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), np.array([0.3, -0.2, 0.9]))
    assert np.allclose(invert_T(T) @ T, np.eye(4))
    p = pixel_to_base(123, 321, 0.8, K, T)
    uv, depth = base_to_pixel(p, K, T)
    assert np.allclose(uv, [123, 321]) and depth == pytest.approx(0.8)


@pytest.mark.parametrize("seed", range(3))
def test_head_cam_unprojection(scene, robot, seed):
    spawn(scene, STACK, seed)
    errors = camera_errors(scene, "head", STACK)
    assert set(errors) == set(STACK)
    assert_accurate(errors)


@pytest.mark.parametrize("x, y, yaw", [(0.24, 0.0, 0), (0.22, 0.10, 30), (0.22, -0.10, -30)])
def test_wrist_cam_unprojection_while_the_arm_moves(scene, robot, x, y, yaw):
    spawn(scene, STACK, seed=0)
    assert robot.move_ee(x, y, scene.table_z + 0.20, yaw).success
    errors = camera_errors(scene, "wrist", STACK)
    assert errors
    assert_accurate(errors)


def test_unprojection_with_a_rotated_base():
    """With base and world axes aligned, a missing base rotation would go unnoticed."""
    cfg = load_config()
    cfg["arm"]["base_yaw_deg"] = 12.0
    scene = OpenArmScene(cfg)
    scene.reset(np.array(cfg["arm"]["q_home"]))
    spawn(scene, STACK, seed=1)
    errors = camera_errors(scene, "head", STACK)
    scene.close()
    assert set(errors) == set(STACK)
    assert_accurate(errors)
