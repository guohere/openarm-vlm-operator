"""The tools a VLM gets, and the executor behind them.

Every call is validated against a strict schema first. Whatever goes wrong, from a
misspelt argument to an unreachable target, comes back to the model as a structured
error. Nothing raises out of ``ToolExecutor.execute``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..control.primitives import ActionResult, Primitives
from ..env.openarm_scene import CameraFrame
from ..eval.visualizer import draw_result
from ..perception.grounding import Grounder
from ..perception.types import GroundedObject3D

Camera = Literal["head", "wrist"]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Observe(_Args):
    """Look through a camera. Returns the image, hand pose and gripper state."""

    camera: Literal["head", "wrist", "both"] = Field("head", description="which camera")


class LocateObject(_Args):
    """Find one object in a camera image. Returns its centre xyz_base_m, yaw_deg, size_m
    [length, width, height] and top_z_m, and an image with the match outlined in green."""

    query: str = Field(min_length=1, max_length=120, description="short noun phrase, e.g. 'green cube'")
    camera: Camera = Field("head", description="which camera")


class _Target(_Args):
    x: float = Field(description="metres, away from the robot")
    y: float = Field(description="metres, to the robot's left")
    z: float = Field(description="metres, up")
    yaw_deg: float = Field(0.0, description="hand rotation about the vertical")


class PickAt(_Target):
    """Grasp the object whose centre is at (x, y, z) and lift it."""


class PlaceAt(_Target):
    """Lower the held object until its centre is at (x, y, z), release it and move up."""


class MoveEE(_Target):
    """Move the hand to (x, y, z), pointing down. Useful to aim the wrist camera."""


class GoHome(_Args):
    """Park the arm beside the table, out of the head camera's view. Keeps a held object."""


class Done(_Args):
    """End the episode. Call it once the task is finished or cannot be finished."""

    summary: str = Field(max_length=500, description="one sentence on the outcome")


TOOLS: dict[str, type[_Args]] = {
    "observe": Observe,
    "locate_object": LocateObject,
    "pick_at": PickAt,
    "place_at": PlaceAt,
    "move_ee": MoveEE,
    "go_home": GoHome,
    "done": Done,
}
ACTIONS = ("pick_at", "place_at", "move_ee", "go_home")


def tool_schemas(cameras: tuple[str, ...]) -> list[dict]:
    """OpenAI-style function definitions. Cameras the condition lacks are not offered."""
    out = []
    for name, model in TOOLS.items():
        schema = model.model_json_schema()
        properties = {}
        for key, prop in schema.get("properties", {}).items():
            prop = {k: v for k, v in prop.items() if k != "title"}
            if key == "camera":
                prop["enum"] = [c for c in prop["enum"] if c in cameras or len(cameras) > 1]
            properties[key] = prop
        parameters = {
            "type": "object",
            "properties": properties,
            "required": schema.get("required", []),
            "additionalProperties": False,
        }
        description = " ".join(model.__doc__.split())
        out.append(
            {
                "type": "function",
                "function": {"name": name, "description": description, "parameters": parameters},
            }
        )
    return out


@dataclass
class ToolResult:
    payload: dict  # sent to the model as JSON
    images: list[tuple[str, np.ndarray]] = field(default_factory=list)  # (caption, rgb)
    # For the log and the evaluator, never sent to the model.
    located: GroundedObject3D | None = None
    frame: CameraFrame | None = None
    action: ActionResult | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return "error" not in self.payload


def _error(code: str, message: str) -> ToolResult:
    return ToolResult({"success": False, "error": code, "message": message})


class ToolExecutor:
    """Runs validated tool calls on the robot.

    With ``frozen`` set, perception answers from the images taken at the start and
    actions are queued instead of run. That is the open-loop condition: the model plans
    with the same tools and the same schemas, but nothing it does feeds back.
    """

    def __init__(
        self,
        robot: Primitives,
        grounder: Grounder,
        cameras: tuple[str, ...] = ("head", "wrist"),
        frozen: bool = False,
    ):
        self.robot = robot
        self.grounder = grounder
        self.cameras = cameras
        self.queue: list[tuple[str, _Args]] = []
        self._snapshot = {c: robot.scene.capture(c) for c in cameras} if frozen else None

    # ---- entry points ------------------------------------------------------------

    def parse(self, name: str, args: dict) -> _Args | ToolResult:
        if name not in TOOLS:
            return _error("unknown_tool", f"no tool {name!r}, use one of {', '.join(TOOLS)}")
        try:
            call = TOOLS[name].model_validate(args)
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(map(str, p['loc'])) or 'arguments'}: {p['msg']}" for p in e.errors()
            )
            return _error("invalid_arguments", problems)
        camera = getattr(call, "camera", None)
        if camera and camera not in self.cameras and not (camera == "both" and len(self.cameras) > 1):
            return _error("invalid_arguments", f"camera must be one of {', '.join(self.cameras)}")
        return call

    def execute(self, name: str, args: dict) -> ToolResult:
        call = self.parse(name, args)
        if isinstance(call, ToolResult):
            return call
        if self._snapshot is not None and name in ACTIONS:
            self.queue.append((name, call))
            return ToolResult({"queued": True, "position": len(self.queue)})
        return self._run(name, call)

    def run_queue(self):
        """Carry out the queued plan blindly, whatever happens on the way."""
        for name, call in self.queue:
            yield name, call.model_dump(), self._run(name, call)
        self.queue = []

    def current_view(self) -> list[tuple[str, np.ndarray]]:
        return [(f"{c} camera", self._frame(c).rgb) for c in self.cameras]

    def state(self) -> dict:
        xyz, yaw = self.robot.ee_pose()
        return {
            "ee_xyz_m": [round(float(v), 3) for v in xyz],
            "ee_yaw_deg": round(float(np.degrees(yaw)), 1),
            "finger_gap_m": round(self.robot.finger_gap, 4),
            "holding_object": self.robot.holding,
        }

    # ---- tools ---------------------------------------------------------------------

    def _frame(self, camera: str) -> CameraFrame:
        return self._snapshot[camera] if self._snapshot else self.robot.scene.capture(camera)

    def _run(self, name: str, call: _Args) -> ToolResult:
        if name == "observe":
            cameras = self.cameras if call.camera == "both" else (call.camera,)
            images = [(f"{c} camera", self._frame(c).rgb) for c in cameras]
            return ToolResult(self.state(), images)
        if name == "locate_object":
            return self._locate(call)
        if name == "done":
            return ToolResult({"done": True})
        return self._act(name, call)

    def _locate(self, call: LocateObject) -> ToolResult:
        frame = self._frame(call.camera)
        found = self.grounder.locate(frame, call.query)
        payload = {k: v for k, v in found.to_dict().items() if v not in ("", None)}
        if payload.get("partly_hidden") is False:
            del payload["partly_hidden"]
        images = [(f"{call.camera} camera, match outlined", draw_result(frame, found))]
        return ToolResult(
            payload,
            images if found.found else [],
            located=found,
            frame=frame,
            timings_ms=dict(found.timings_ms),
        )

    def _act(self, name: str, call: _Args) -> ToolResult:
        t0 = time.perf_counter()
        result: ActionResult = getattr(self.robot, name)(**call.model_dump())
        payload = {
            "success": result.success,
            "message": result.message,
            "ee_xyz_m": [round(v, 3) for v in result.ee_xyz],
            "finger_gap_m": result.finger_gap_m,
            "holding_object": result.object_grasped,
        }
        if result.error:
            payload["error"] = result.error
        elapsed = (time.perf_counter() - t0) * 1000
        return ToolResult(payload, action=result, timings_ms={"motion": elapsed})
