"""Seeded object layouts. The three benchmark tasks build on this in Milestone 3."""

from __future__ import annotations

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
