import multiprocessing as mp
import os

import numpy as np
import pytest

from openarm_op.control.ik_controller import top_down_rotation
from openarm_op.eval.scripted import run_stack

REACH_TOL = 0.005  # m, measured on the simulated arm


@pytest.mark.parametrize("yaw", [-40, 0, 40])
def test_reaches_targets_across_the_workspace(scene, robot, yaw):
    for x in (0.20, 0.27, 0.33):
        for y in (-0.10, 0.0, 0.10):
            for height in (0.0225, 0.18):
                target = np.array([x, y, scene.table_z + height])
                result = robot.move_ee(*target, yaw)
                assert result.success, (target, result.message)
                p, R = robot.ik.fk(scene.q_arm)
                error = np.linalg.norm(p - target)
                if (x, y, height, yaw) == (0.33, 0.10, 0.18, -40):
                    # Known corner: joint 6 only turns +-45 deg and runs out at hover
                    # height. The shortfall has to be small and has to be reported.
                    assert error < 0.015 and "short" in result.message
                else:
                    assert error < REACH_TOL, (target, result.message)
                # A jaw turned by 180 deg is the same grasp, so compare the jaw axis.
                assert abs(R[:, 1] @ top_down_rotation(np.radians(yaw))[:, 1]) > 0.999
                assert R[2, 2] < -0.999, "gripper must point straight down"
    assert scene.table_contact_steps == scene.self_contact_steps == 0


def test_trays_are_reachable(scene, robot):
    for y in (-0.19, 0.19):
        target = np.array([0.27, y, scene.table_z + 0.0265])
        assert robot.move_ee(*target).success
        assert np.linalg.norm(robot.ee_pose()[0] - target) < REACH_TOL


def test_references_respect_joint_and_velocity_limits(robot):
    ik = robot.ik
    plan = ik.plan_cartesian(robot.q_ready, [0.33, -0.1, -0.17], top_down_rotation(0.5))
    assert plan.limit_margin >= ik.cfg["limit_margin"] - 1e-6
    speed = np.abs(np.diff(plan.q, axis=0)) / ik.dt
    assert np.all(speed <= np.array(ik.cfg["joint_velocity_limit"]) + 1e-6)


def test_low_target_is_clamped_above_the_table(scene, robot):
    result = robot.move_ee(0.27, 0.0, scene.table_z - 0.01)
    assert result.success and "clamped" in result.message
    fingertip = robot.ee_pose()[0][2] - robot.ik.fingertip_below_tcp
    assert fingertip > scene.table_z
    assert scene.table_contact_steps == 0


@pytest.mark.parametrize(
    "xyz, yaw, error",
    [
        ((0.80, 0.0, -0.17), 0, "out_of_workspace"),
        ((0.27, 0.0, -0.60), 0, "out_of_workspace"),
        ((float("nan"), 0.0, -0.17), 0, "out_of_workspace"),
        ((0.27, 0.0, -0.17), float("inf"), "bad_argument"),
        ((0.33, -0.22, -0.10), 45, "ik_unreachable"),
    ],
)
def test_bad_targets_return_errors_without_moving(scene, robot, xyz, yaw, error):
    before = scene.q_arm
    result = robot.pick_at(*xyz, yaw)
    assert not result.success and result.error == error
    assert np.array_equal(scene.q_arm, before)


def test_missed_grasp_is_reported(scene, robot):
    result = robot.pick_at(0.27, 0.0, scene.table_z + 0.0225)
    assert result.error == "grasp_missed"
    assert not result.object_grasped and result.finger_gap_m < 0.006


@pytest.mark.parametrize("name, width", [("green_cube", 0.045), ("blue_block", 0.035)])
def test_pick_carry_home_and_place_in_tray(scene, robot, name, width):
    half = width / 2
    scene.place_object(name, [0.28, -0.04, scene.table_z + half], np.radians(20))
    result = robot.pick_at(0.28, -0.04, scene.table_z + half, 20)
    assert result.success and result.object_grasped
    assert result.finger_gap_m == pytest.approx(width, abs=0.002)
    assert robot.go_home().object_grasped, "object must survive the trip home"

    target = np.array([0.27, 0.19, scene.table_z + 0.004 + half])  # 4 mm tray floor
    assert robot.place_at(*target).success
    assert np.linalg.norm(scene.gt_object_pose(name)[0] - target) < 0.01
    assert robot.place_at(*target).error == "gripper_empty"
    assert scene.table_contact_steps == 0


def test_moves_the_tall_box(scene, robot):
    """The occluder of the third task has to be graspable."""
    z = scene.table_z + 0.065
    scene.place_object("tall_box", [0.27, 0.0, z])
    assert robot.pick_at(0.27, 0.0, z + 0.03).success
    assert robot.place_at(0.27, -0.09, z + 0.031).success
    assert np.allclose(scene.gt_object_pose("tall_box")[0], [0.27, -0.09, z], atol=0.01)


def test_scripted_stacking_10_of_10_seeds():
    with mp.get_context("spawn").Pool(min(4, os.cpu_count() or 1)) as pool:
        reports = pool.map(run_stack, range(10))
    failed = [r for r in reports if not r.success]
    assert not failed, failed
    assert sum(r.table_contacts + r.self_contacts for r in reports) == 0
