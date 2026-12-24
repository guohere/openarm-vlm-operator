"""Seeded object layouts and the three benchmark tasks.

A task owns its instruction, its layout and its success check. The checks read ground
truth, so they belong to the evaluator: nothing here is ever passed to the operator
except the instruction text.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .openarm_scene import OpenArmScene

# Object centres are drawn from here (base frame). It leaves the trays free and keeps
# every spot inside the arm's top-down reach at transit height.
SPAWN_X = (0.20, 0.34)
SPAWN_Y = (-0.10, 0.10)
MAX_YAW = np.radians(40)
# 45 mm cubes at any yaw are 64 mm across. The rest is room for the open jaws.
MIN_SPACING = 0.095


def sample_layout(rng: np.random.Generator, n: int) -> list[tuple[float, float, float]]:
    """n non-overlapping (x, y, yaw) poses, by rejection sampling."""
    for _ in range(1000):
        xy = rng.uniform([SPAWN_X[0], SPAWN_Y[0]], [SPAWN_X[1], SPAWN_Y[1]], size=(n, 2))
        gaps = [np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[:i]]
        if not gaps or min(gaps) >= MIN_SPACING:
            yaw = rng.uniform(-MAX_YAW, MAX_YAW, size=n)
            return [(float(x), float(y), float(w)) for (x, y), w in zip(xy, yaw)]
    raise RuntimeError(f"could not fit {n} objects with {MIN_SPACING} m spacing")


def spawn(scene: OpenArmScene, names: list[str], seed: int) -> None:
    """Put the named objects on the table at seeded poses."""
    layout = sample_layout(np.random.default_rng(seed), len(names))
    for name, (x, y, yaw) in zip(names, layout):
        half_height = scene.model.geom(name).size[2]
        scene.place_object(name, [x, y, scene.table_z + half_height], yaw)


# ---- benchmark tasks -----------------------------------------------------------------

TASKS = ("counterfactual_sort", "two_stage_stack", "occluded_retrieval")
CUBE_HALF = 0.0225
TRAY_HALF = 0.060


@dataclass
class Task:
    name: str
    seed: int
    instruction: str
    target: str  # the object that has to be moved
    goal: str | None  # what it has to end up on, None for a plain pick-up
    objects: list[str]
    info: dict = field(default_factory=dict)

    def subgoals(self, scene: OpenArmScene, holding: bool) -> dict[str, bool]:
        """Ground-truth state of the task right now. All true means solved."""
        if self.name == "counterfactual_sort":
            return {
                "target_in_tray": _in_tray(scene, self.target, self.goal),
                "other_cube_left_alone": not _in_tray(scene, self.info["decoy"], self.goal),
                "released": not holding,
            }
        if self.name == "two_stage_stack":
            return {
                "base_upright_on_table": _height(scene, self.goal) < CUBE_HALF + 0.005,
                "target_on_base": _stacked(scene, self.target, self.goal),
                "released": not holding,
            }
        return {"target_held": holding and _height(scene, self.target) > 0.05}


def _height(scene: OpenArmScene, name: str) -> float:
    """Height of the object centre above the table."""
    return float(scene.gt_object_pose(name)[0][2] - scene.table_z)


def _in_tray(scene: OpenArmScene, name: str, tray: str) -> bool:
    offset = scene.gt_object_pose(name)[0] - scene.gt_object_pose(tray)[0]
    return bool(np.abs(offset[:2]).max() < TRAY_HALF and 0 < offset[2] < 0.04)


def _stacked(scene: OpenArmScene, top: str, base: str) -> bool:
    offset = scene.gt_object_pose(top)[0] - scene.gt_object_pose(base)[0]
    return bool(np.hypot(*offset[:2]) < CUBE_HALF and abs(offset[2] - 2 * CUBE_HALF) < 0.008)


def setup_task(scene: OpenArmScene, name: str, seed: int) -> Task:
    """Lay out the task for this seed. Call it on a freshly reset scene."""
    rng = np.random.default_rng([TASKS.index(name), seed])
    if name == "counterfactual_sort":
        return _counterfactual_sort(scene, rng, seed)
    if name == "two_stage_stack":
        return _two_stage_stack(scene, rng, seed)
    return _occluded_retrieval(scene, rng, seed)


def _put(scene: OpenArmScene, name: str, x: float, y: float, yaw: float) -> None:
    half_height = scene.model.geom(name).size[2]
    scene.place_object(name, [x, y, scene.table_z + half_height], yaw)


def _counterfactual_sort(scene, rng, seed) -> Task:
    """Two identical red cubes. Which one counts depends on one word, and the word
    alternates with the seed, so always picking the same side scores 50%."""
    cubes = ["red_cube_1", "red_cube_2"]
    while True:
        layout = sample_layout(rng, 3)
        if abs(layout[0][1] - layout[1][1]) > 0.05:  # left and right are unambiguous
            break
    for obj, pose in zip([*cubes, "green_cube"], layout):
        _put(scene, obj, *pose)
    side = "left" if seed % 2 == 0 else "right"
    left_first = sorted(range(2), key=lambda i: -layout[i][1])  # +y is left
    chosen = left_first[0] if side == "left" else left_first[1]
    return Task(
        "counterfactual_sort",
        seed,
        f"Put the red cube on the {side} into the blue tray.",
        cubes[chosen],
        "blue_tray",
        [*cubes, "green_cube"],
        {"side": side, "decoy": cubes[1 - chosen]},
    )


def _two_stage_stack(scene, rng, seed) -> Task:
    objects = ["green_cube", "yellow_cube", "red_cube_1"]
    for obj, pose in zip(objects, sample_layout(rng, 3)):
        _put(scene, obj, *pose)
    return Task(
        "two_stage_stack",
        seed,
        "Stack the green block on top of the yellow block.",
        "green_cube",
        "yellow_cube",
        objects,
    )


def _occluded_retrieval(scene, rng, seed) -> Task:
    """The block sits in the tall box's shadow as seen from head_cam.

    It stays far enough behind the box for the hand to fit in between, so the task can be
    solved by looking with wrist_cam as well as by moving the box.
    """
    box_x = rng.uniform(0.285, 0.305)
    box_y = rng.uniform(-0.07, 0.07)
    _put(scene, "tall_box", box_x, box_y, 0.0)
    # Along the line of sight, which starts at head_cam above the arm base.
    gap = rng.uniform(0.064, 0.070)
    direction = np.array([box_x, box_y]) / np.hypot(box_x, box_y)
    x, y = np.array([box_x, box_y]) + gap * direction
    _put(scene, "blue_block", x, y, rng.uniform(-0.2, 0.2))
    return Task(
        "occluded_retrieval",
        seed,
        "Pick up the small blue block hidden behind the tall box.",
        "blue_block",
        None,
        ["tall_box", "blue_block"],
    )
