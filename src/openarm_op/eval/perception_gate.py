"""Milestone 2 checks: perception accuracy, and perception driving the arm.

The scripted operator acts on ``Grounder`` output only. Ground truth is read to score
what happened, never to decide what to do.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..control.primitives import Primitives
from ..env.depth_noise import DepthNoise
from ..env.openarm_scene import OpenArmScene
from ..env.tasks import spawn
from ..perception.grounding import Grounder
from ..perception.types import BoundingBox, GroundedObject3D
from .scripted import STACK, XY_TOL, Z_TOL

QUERIES = {"yellow_cube": "yellow cube", "green_cube": "green cube", "red_cube_1": "red cube"}
CENTER_TOL = 0.015  # m, the localization gate
ABSENT = "absent"  # target of a query for something that is not there
RELEASE_GAP = 0.003  # m above the estimated contact, to absorb height errors


class CachedBackend:
    """Remembers detector and segmenter answers per image.

    Clean and noisy runs share their RGB frames, and so do the ablation variants. On a
    CPU the networks are most of the run time.
    """

    def __init__(self, detector, segmenter):
        self._detector, self._segmenter = detector, segmenter
        self._memo: dict = {}

    def detect(self, frame, query, threshold):
        key = (frame.rgb.tobytes(), query, threshold)
        if key not in self._memo:
            self._memo[key] = self._detector.detect(frame, query, threshold)
        return self._memo[key]

    def segment(self, frame, boxes: list[BoundingBox]):
        image = frame.rgb.tobytes()
        missing = [b for b in boxes if (image, b) not in self._memo]
        for box, mask in zip(missing, self._segmenter.segment(frame, missing) if missing else []):
            self._memo[image, box] = mask
        return [self._memo[image, b] for b in boxes]


@dataclass
class Localization:
    query: str
    target: str
    found: bool
    correct: bool  # centre within CENTER_TOL of the object that was meant
    center_mm: float = np.nan
    skin_mm: float = np.nan  # the single surface pixel, for comparison
    yaw_deg: float = np.nan
    message: str = ""


def score(scene: OpenArmScene, result: GroundedObject3D, target: str) -> Localization:
    if target == ABSENT:
        return Localization(result.query, target, result.found, not result.found)
    if not result.found:
        return Localization(result.query, target, False, False, message=result.message)
    gt, gt_yaw = scene.gt_object_pose(target)
    error = np.linalg.norm(np.array(result.xyz_base_m) - gt)
    return Localization(
        result.query,
        target,
        True,
        bool(error < CENTER_TOL),
        float(error * 1000),
        float(np.linalg.norm(result.skin_xyz - gt) * 1000),
        float(abs((result.yaw_deg - np.degrees(gt_yaw) + 45) % 90 - 45)),
        result.message,
    )


@dataclass
class StackRun:
    seed: int
    success: bool
    outcome: str  # "ok" or what went wrong first
    localizations: list[Localization] = field(default_factory=list)
    xy_error_mm: list[float] = field(default_factory=list)
    table_contacts: int = 0


def run_perceived_stack(
    scene: OpenArmScene, grounder: Grounder, seed: int, noise: DepthNoise | None, on_tick=None
) -> StackRun:
    """The three-cube tower from Milestone 1, with every coordinate from the camera."""
    robot = Primitives(scene, on_tick=on_tick)
    scene.depth_noise, scene.noise_rng = noise, np.random.default_rng(seed)
    spawn(scene, STACK, seed)
    run = StackRun(seed, False, "ok")

    def locate(name: str) -> GroundedObject3D:
        result = grounder.locate(scene.capture("head"), QUERIES[name])
        run.localizations.append(score(scene, result, name))
        return result

    def attempt() -> str:
        for below, top in zip(STACK, STACK[1:]):
            item = locate(top)
            if not item.found:
                return f"perception: {item.message}"
            pick = robot.pick_at(*item.xyz_base_m, item.yaw_deg)
            if not pick.success:
                wrong = "" if run.localizations[-1].correct else " at the wrong place"
                return f"pick {top}{wrong}: {pick.message}"
            robot.go_home()  # out of head_cam's view
            base = locate(below)
            if not base.found:
                return f"perception: {base.message}"
            x, y, _ = base.xyz_base_m
            z = base.top_z_m + item.size_m[2] / 2 + RELEASE_GAP
            place = robot.place_at(x, y, z, base.yaw_deg)
            if not place.success:
                return f"place on {below}: {place.message}"
            robot.go_home()
        robot._hold(1.0)
        return "ok"

    run.outcome = attempt()
    scene.depth_noise = None
    run.table_contacts = scene.table_contact_steps
    if run.outcome == "ok":
        run.success = True
        for below, top in zip(STACK, STACK[1:]):
            offset = scene.gt_object_pose(top)[0] - scene.gt_object_pose(below)[0]
            xy = float(np.linalg.norm(offset[:2]))
            run.xy_error_mm.append(round(xy * 1000, 1))
            run.success &= bool(xy < XY_TOL and abs(offset[2] - 0.045) < Z_TOL)
        if not run.success:
            run.outcome = f"tower misaligned, xy offsets {run.xy_error_mm} mm"
    return run


def run_single_pick(
    scene: OpenArmScene, grounder: Grounder, seed: int, target: str, noise, use_skin: bool
) -> str:
    """One pick from one locate. ``use_skin`` grasps the raw surface pixel instead.

    A single pixel carries no orientation, so the skin baseline keeps yaw 0.
    """
    robot = Primitives(scene)
    scene.depth_noise, scene.noise_rng = noise, np.random.default_rng(seed)
    spawn(scene, STACK, seed)
    item = grounder.locate(scene.capture("head"), QUERIES[target])
    scene.depth_noise = None
    if not item.found:
        return "not_found"
    z_before = scene.gt_object_pose(target)[0][2]
    pick = robot.pick_at(*(item.skin_xyz if use_skin else item.xyz_base_m),
                         0.0 if use_skin else item.yaw_deg)
    if not pick.success:
        return pick.error
    robot.go_home()  # a weak grasp shows up on the way
    lifted = scene.gt_object_pose(target)[0][2] > z_before + 0.05
    return "ok" if lifted and robot.holding else "grasp_slip"


# ---- which object -------------------------------------------------------------------

VARIANTS = {  # name -> Grounder switches
    "detector only": dict(size_check=False, color_check=False, spatial_rerank=False),
    "+ spatial": dict(size_check=False, color_check=False, spatial_rerank=True),
    "+ size, spatial": dict(size_check=True, color_check=False, spatial_rerank=True),
    "+ size, colour, spatial": dict(size_check=True, color_check=True, spatial_rerank=True),
}


def spatial_queries(scene: OpenArmScene) -> dict[str, str]:
    """Which cube each phrase means in the current layout."""
    a, b = "red_cube_1", "red_cube_2"
    pa, pb = scene.gt_object_pose(a)[0], scene.gt_object_pose(b)[0]
    left, right = (a, b) if pa[1] > pb[1] else (b, a)
    front, back = (a, b) if pa[0] < pb[0] else (b, a)
    queries = {"green cube": "green_cube", "yellow cube": "yellow_cube"}
    # A direction is only a fair question if the cubes clearly differ along it.
    if abs(pa[1] - pb[1]) > 0.03:
        queries |= {"red cube on the left": left, "red cube on the right": right}
    if abs(pa[0] - pb[0]) > 0.03:
        queries |= {"red cube in the front": front, "red cube in the back": back}
    return queries


def grounding_queries(scene: OpenArmScene) -> dict[str, dict[str, str]]:
    """group -> {query: target}, for a table with two red, a green and a yellow cube."""
    spatial = spatial_queries(scene)
    return {
        "direction": {q: t for q, t in spatial.items() if "red" in q},
        "colour": {q: t for q, t in spatial.items() if "red" not in q},
        "tray": {"blue tray": "blue_tray", "white tray": "white_tray"},
        "absent": {"purple cube": ABSENT},
    }


def run_grounding_ablation(
    scene: OpenArmScene, backend: CachedBackend, seed: int
) -> dict[str, dict[str, list[Localization]]]:
    """variant -> group -> results, all on the same clean head_cam frame."""
    Primitives(scene)
    spawn(scene, ["red_cube_1", "red_cube_2", "green_cube", "yellow_cube"], seed)
    frame = scene.capture("head")
    out = {}
    for name, switches in VARIANTS.items():
        grounder = Grounder(backend, backend, scene.table_z, **switches)
        out[name] = {
            group: [score(scene, grounder.locate(frame, q), t) for q, t in queries.items()]
            for group, queries in grounding_queries(scene).items()
        }
    return out
