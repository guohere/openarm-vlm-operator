"""Ground-truth judgement of what happened in an episode, and the failure taxonomy.

Five failure classes, decided by rules so that every row of the table can be traced:

    max_steps         the call budget ran out before the operator said done
    perception_error  the last unrepaired fault is a wrong, inaccurate or missed locate
    ik_unreachable    ... is a target the arm cannot reach
    grasp_slip        ... is a grasp that failed although it aimed at a graspable object
    planning_error    none of the above: tools worked, the plan did not

A fault is repaired if the same thing succeeds later in the episode. A move_ee only
prepares other actions, so any later pick or place that works repairs it too. For
``max_steps`` the fault underneath is reported as well.
"""

from __future__ import annotations

import re

import numpy as np

from ..env.openarm_scene import OBJECTS, OpenArmScene
from ..operator.agent import Step
from ..operator.tools import ToolResult
from ..perception.grounding import color_word
from ..perception.spatial import parse_spatial_cues

FAILURES = ("perception_error", "ik_unreachable", "grasp_slip", "planning_error", "max_steps")
TRAYS = ("blue_tray", "white_tray")
CENTER_TOL = 0.015  # m
AIM_TOL = 0.015  # m, horizontal: closer than this counts as aiming at the object
MIN_VISIBLE_PX = 60


def referents(scene: OpenArmScene, query: str, present: list[str]) -> list[str]:
    """The objects a query can mean, by ground truth. Several if it is ambiguous."""
    words = set(re.findall(r"[a-z]+", query.lower()))
    if "tray" in words:
        names = list(TRAYS)
    elif words & {"cube", "block"}:
        names = [n for n in present if n != "tall_box"]
    elif "box" in words:
        names = [n for n in present if n == "tall_box"]
    else:
        names = [*present, *TRAYS]
    color = color_word(query)
    if color and color != "brown":
        names = [n for n in names if n.startswith(color)]
    if len(names) > 1:
        axis = {"left": (1, 1), "right": (1, -1), "back": (0, 1), "front": (0, -1)}
        for cue in parse_spatial_cues(query):
            if cue in axis:
                i, sign = axis[cue]
                names = [max(names, key=lambda n: sign * scene.gt_object_pose(n)[0][i])]
    return names


def nearest_object(scene: OpenArmScene, xyz, names) -> tuple[str | None, float]:
    if not names:
        return None, np.inf
    distance = {
        n: float(np.linalg.norm(scene.gt_object_pose(n)[0][:2] - np.asarray(xyz)[:2])) for n in names
    }
    best = min(distance, key=distance.get)
    return best, distance[best]


class Judge:
    """Annotates each step with ground truth, at the moment the step happens."""

    def __init__(self, scene: OpenArmScene, present: list[str]):
        self.scene = scene
        self.present = present

    def __call__(self, step: Step) -> dict:
        result = step.result
        if result is None:
            return {"verdict": "invalid"}
        if result.located is not None:
            return self._locate(step, result)
        if result.action is not None:
            return self._action(step)
        return {"verdict": "invalid" if not result.ok else "ok"}

    def _locate(self, step: Step, result: ToolResult) -> dict:
        found = result.located
        names = referents(self.scene, found.query, self.present)
        if not names:
            verdict = "ok" if not found.found else "wrong_object"
            return {"verdict": verdict, "subject": found.query}
        subject = "+".join(names)
        if not found.found:
            visible = max(int(self._mask(n, found.camera).sum()) for n in names)
            verdict = "missed" if visible >= MIN_VISIBLE_PX else "not_visible"
            return {"verdict": verdict, "subject": subject, "visible_px": visible}
        errors = {n: float(np.linalg.norm(self._pose(n) - found.xyz_base_m)) for n in names}
        name = min(errors, key=errors.get)
        others = [n for n in [*self.present, *TRAYS] if n not in names]
        other = min((np.linalg.norm(self._pose(n) - found.xyz_base_m) for n in others), default=np.inf)
        if errors[name] < CENTER_TOL:
            verdict = "ok"
        else:
            verdict = "wrong_object" if other < errors[name] or errors[name] > 0.06 else "inaccurate"
        return {"verdict": verdict, "subject": subject, "error_mm": round(errors[name] * 1000, 1)}

    def _pose(self, name: str) -> np.ndarray:
        return self.scene.gt_object_pose(name)[0]

    def _mask(self, name: str, camera: str) -> np.ndarray:
        if name in TRAYS:
            return self.scene.gt_body_mask(name, camera)
        return self.scene.gt_mask(name, camera)

    def _action(self, step: Step) -> dict:
        action, args = step.result.action, step.args or {}
        out = {"verdict": "ok" if action.success else action.error}
        if "x" in args and step.tool in ("pick_at", "place_at"):
            # Closing on a tray is not a slip: there was nothing there to grasp.
            names = self.present if step.tool == "pick_at" else [*self.present, *TRAYS]
            name, distance = nearest_object(self.scene, [args["x"], args["y"]], names)
            out |= {"near": name, "off_mm": round(distance * 1000, 1)}
        return out


def classify_failure(steps: list[dict], ended: str) -> tuple[str, str]:
    """(failure class, underlying fault). ``steps`` are logged steps with a "gt" entry."""
    cause = _last_fault(steps)
    return ("max_steps" if ended == "max_steps" else cause), cause


def _last_fault(steps: list[dict]) -> str:
    repaired: set = set()
    for step in reversed(steps):
        gt, tool = step["gt"], step["tool"]
        verdict = gt["verdict"]
        key = (tool, gt.get("subject"))
        if verdict == "ok":
            repaired.add(key)
            if tool in ("pick_at", "place_at") and "queued" not in step.get("payload", {}):
                repaired.add(("move_ee", None))
            continue
        if key in repaired:
            continue
        if verdict in ("wrong_object", "inaccurate", "missed"):
            return "perception_error"
        if verdict in ("ik_unreachable", "out_of_workspace"):
            return "ik_unreachable"
        if verdict in ("grasp_slip", "grasp_missed") and gt.get("off_mm", 1e9) < AIM_TOL * 1000:
            return "grasp_slip"
    return "planning_error"
