"""The System-2 loop: model turn, tool calls, results back, until done or out of budget."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from .prompts import system_prompt
from .tools import ACTIONS, ToolExecutor, ToolResult, tool_schemas
from .vlm_client import VLMClient, image_part


@dataclass
class Step:
    """One tool call, or one model turn without a usable call (``tool`` is None)."""

    index: int
    tool: str | None
    args: dict | None
    payload: dict
    text: str = ""  # what the model wrote next to the call
    blind: bool = False  # ran from the open-loop queue
    timings_ms: dict[str, float] = field(default_factory=dict)
    result: ToolResult | None = field(default=None, repr=False)


@dataclass
class EpisodeLog:
    ended: str = "running"  # "done" | "max_steps" | "invalid_output"
    steps: list[Step] = field(default_factory=list)
    vlm_ms: list[float] = field(default_factory=list)
    prompt_tokens: int = 0  # of the last turn, the size of the whole context
    completion_tokens: int = 0


class OperatorAgent:
    def __init__(
        self,
        client: VLMClient,
        executor: ToolExecutor,
        closed_loop: bool,
        max_calls: int = 20,
        max_invalid: int = 3,
        on_step: Callable[[Step], None] | None = None,
    ):
        self.client = client
        self.executor = executor
        self.closed_loop = closed_loop
        self.max_calls = max_calls
        self.max_invalid = max_invalid  # in a row
        self.on_step = on_step

    def run(self, instruction: str) -> EpisodeLog:
        ex, log = self.executor, EpisodeLog()
        tools = tool_schemas(ex.cameras)
        robot = ex.robot
        prompt = system_prompt(
            robot.cfg["workspace"], robot.scene.table_z, self.closed_loop, "wrist" in ex.cameras
        )
        # At the start the arm is parked and the wrist camera sees nothing of interest.
        first = [image_part(ex.current_view()[0][1])]
        first.append({"type": "text", "text": f"This is the head camera image.\nTask: {instruction}"})
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": first}]

        calls = invalid = 0
        while log.ended == "running":
            turn = self.client.chat(messages, tools)
            log.vlm_ms.append(turn.latency_ms)
            log.prompt_tokens = turn.usage.get("prompt_tokens", 0)
            log.completion_tokens += turn.usage.get("completion_tokens", 0)
            messages.append(turn.message)

            if not turn.calls:
                invalid += 1
                self._record(log, None, None, {"error": "no_tool_call"}, turn.text)
                messages.append({"role": "user", "content": "Answer with a tool call."})
            images = []
            for call in turn.calls:
                if log.ended != "running":
                    break
                if call.args is None:
                    _blank_arguments(turn.message, call.id)
                    problem = {"error": "invalid_arguments", "message": "arguments are not JSON"}
                    result = ToolResult({"success": False, **problem})
                else:
                    result = ex.execute(call.name, call.args)
                calls += 1
                bad = result.payload.get("error") in ("invalid_arguments", "unknown_tool")
                invalid = invalid + 1 if bad else 0
                self._record(log, call.name, call.args, result.payload, turn.text, result)
                content = json.dumps(result.payload)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                images += result.images
                if call.name == "done" and result.ok:
                    log.ended = "done"
                elif calls >= self.max_calls:
                    log.ended = "max_steps"
            if log.ended == "running" and invalid >= self.max_invalid:
                log.ended = "invalid_output"
            acted = self.closed_loop and any(c.name in ACTIONS for c in turn.calls)
            if log.ended == "running" and (images or acted):
                if acted:  # one fresh view per turn, after its last action
                    images += ex.current_view()
                content = []
                for caption, rgb in images:
                    content += [image_part(rgb), {"type": "text", "text": f"({caption})"}]
                messages.append({"role": "user", "content": content})

        for name, args, result in ex.run_queue():
            self._record(log, name, args, result.payload, "", result, blind=True)
        return log

    def _record(self, log, tool, args, payload, text, result=None, blind=False) -> None:
        timings = dict(result.timings_ms) if result else {}
        step = Step(len(log.steps), tool, args, payload, text, blind, timings, result)
        log.steps.append(step)
        if self.on_step:
            self.on_step(step)


def _blank_arguments(message: dict, call_id: str) -> None:
    """Servers refuse a history that contains malformed JSON arguments."""
    for entry in message["tool_calls"]:
        if entry["id"] == call_id:
            entry["function"]["arguments"] = "{}"
