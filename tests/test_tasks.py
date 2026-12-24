import numpy as np
import pytest

from openarm_op.env.tasks import CUBE_HALF, MIN_SPACING, TASKS, sample_layout, setup_task


def test_layouts_are_seeded():
    a = sample_layout(np.random.default_rng(7), 3)
    assert a == sample_layout(np.random.default_rng(7), 3)
    assert a != sample_layout(np.random.default_rng(8), 3)


def test_spawns_do_not_overlap():
    for seed in range(200):
        xy = np.array(sample_layout(np.random.default_rng(seed), 3))[:, :2]
        d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)[np.triu_indices(3, 1)]
        assert d.min() >= MIN_SPACING


def _drop_on(scene, name, onto, height):
    x, y, _ = scene.gt_object_pose(onto)[0]
    scene.place_object(name, [x, y, height])
    for _ in range(400):
        scene.step()


@pytest.mark.parametrize("task_name", TASKS)
def test_tasks_are_seeded_and_start_unsolved(robot, task_name):
    first = setup_task(robot.scene, task_name, 203)
    poses = [robot.scene.gt_object_pose(o)[0] for o in first.objects]
    assert not all(first.subgoals(robot.scene, holding=False).values())
    robot.reset()
    again = setup_task(robot.scene, task_name, 203)
    assert again.instruction == first.instruction
    assert np.allclose(poses, [robot.scene.gt_object_pose(o)[0] for o in again.objects])


def test_sort_needs_the_named_cube_and_the_side_alternates(robot):
    scene = robot.scene
    tasks = []
    for seed in (200, 201):
        robot.reset()
        tasks.append(setup_task(scene, "counterfactual_sort", seed))
    assert [t.info["side"] for t in tasks] == ["left", "right"]
    task = tasks[1]
    decoy = task.info["decoy"]
    assert scene.gt_object_pose(task.target)[0][1] < scene.gt_object_pose(decoy)[0][1]
    tray_z = scene.table_z + 0.05
    home = scene.gt_object_pose(decoy)[0]
    _drop_on(scene, decoy, "blue_tray", tray_z)
    assert not task.subgoals(scene, False)["target_in_tray"]
    assert not task.subgoals(scene, False)["other_cube_left_alone"]
    scene.place_object(decoy, home)
    _drop_on(scene, task.target, "blue_tray", tray_z)
    assert all(task.subgoals(scene, holding=False).values())
    assert not all(task.subgoals(scene, holding=True).values())


def test_stack_needs_the_right_order(robot):
    scene = robot.scene
    task = setup_task(scene, "two_stage_stack", 200)
    top = scene.table_z + 3 * CUBE_HALF + 0.002
    _drop_on(scene, task.target, task.goal, top)
    assert all(task.subgoals(scene, holding=False).values())
    robot.reset()
    task = setup_task(scene, "two_stage_stack", 200)
    _drop_on(scene, task.goal, task.target, top)
    assert not all(task.subgoals(scene, holding=False).values())


def test_the_block_is_mostly_but_not_fully_hidden(robot):
    for seed in range(200, 205):
        robot.reset()
        scene = robot.scene
        setup_task(scene, "occluded_retrieval", seed)
        hidden = scene.gt_mask("blue_block", "head").sum()
        scene.place_object("tall_box", [0.1, 0.3, 0.5])
        assert 0 < hidden < 0.5 * scene.gt_mask("blue_block", "head").sum()
