"""Tool-calling chat clients.

One wire format, OpenAI chat completions, covers a local vLLM or llama.cpp server,
Gemini through its OpenAI-compatible endpoint, and OpenAI itself. ``MockVLMClient``
speaks the same interface without a network.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from PIL import Image


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict | None  # None if the model produced something that is not a JSON object


@dataclass
class Turn:
    text: str
    calls: list[ToolCall]
    message: dict  # the assistant message exactly as received, to append to the history
    latency_ms: float = 0.0
    usage: dict = field(default_factory=dict)


class VLMClient(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict]) -> Turn: ...


def image_part(rgb: np.ndarray) -> dict:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


# backend -> (base URL, environment variable with the key, default model)
BACKENDS = {
    "local": ("http://localhost:8000/v1", None, "google/gemma-4-E4B-it"),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        None,
    ),
    "openai_compat": ("https://api.openai.com/v1", "OPENAI_API_KEY", None),
}


class OpenAICompatClient:
    def __init__(
        self,
        backend: str = "local",
        model: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        extra_body: dict | None = None,
        timeout: float = 600.0,
    ):
        url, key_variable, default_model = BACKENDS[backend]
        self.model = model or default_model
        if not self.model:
            raise ValueError(f"backend {backend!r} needs an explicit model name")
        self.url = (base_url or url).rstrip("/") + "/chat/completions"
        self._key = os.environ.get(key_variable, "") if key_variable else ""
        if key_variable and not self._key:
            raise ValueError(f"set {key_variable} to use the {backend} backend")
        self.name = f"{backend}:{self.model}"
        self._options = {"temperature": temperature, "max_tokens": max_tokens, **(extra_body or {})}
        self._timeout = timeout

    def chat(self, messages: list[dict], tools: list[dict]) -> Turn:
        body = {"model": self.model, "messages": messages, "tools": tools, **self._options}
        t0 = time.perf_counter()
        reply = self._post(body)
        message = reply["choices"][0]["message"]
        calls = [
            ToolCall(c["id"], c["function"]["name"], _json_object(c["function"]["arguments"]))
            for c in message.get("tool_calls") or []
        ]
        return Turn(
            message.get("content") or "",
            calls,
            message,
            (time.perf_counter() - t0) * 1000,
            reply.get("usage") or {},
        )

    def _post(self, body: dict, attempts: int = 4) -> dict:
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                retry = e.code in (408, 429) or e.code >= 500
                if not retry or attempt == attempts - 1:
                    raise RuntimeError(f"{self.name}: HTTP {e.code}: {detail}") from None
            time.sleep(2.0**attempt)
        raise AssertionError("unreachable")


def _json_object(text) -> dict | None:
    if isinstance(text, dict):
        return text
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


# ---- mock ------------------------------------------------------------------------------


class MockVLMClient:
    """A scripted planner behind the VLM interface.

    It sees what a VLM sees, minus the pixels: the instruction, the tool list and the tool
    results. That makes it a deterministic stand-in for tests. On the real benchmark it
    doubles as a reference: what it fails at is not the VLM's fault.
    """

    name = "mock"

    def __init__(self):
        self._policy = None
        self._count = 0

    def chat(self, messages: list[dict], tools: list[dict]) -> Turn:
        if messages[-1]["role"] == "user" and not any(m["role"] == "assistant" for m in messages):
            self._policy = self._plan(_instruction(messages[1]), _cameras(tools))
            name, args = next(self._policy)
        else:
            results = [m for m in messages if m["role"] == "tool"]
            name, args = self._policy.send(json.loads(results[-1]["content"]))
        self._count += 1
        call_id = f"mock_{self._count}"
        function = {"name": name, "arguments": json.dumps(args)}
        message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": call_id, "type": "function", "function": function}],
        }
        return Turn("", [ToolCall(call_id, name, args)], message)

    def _plan(self, instruction: str, cameras: list[str]):
        text = instruction.strip().rstrip(".").lower()
        if m := re.fullmatch(r"put (?:the )?(.+?) into (?:the )?(.+)", text):
            yield from self._transfer(*m.groups(), cameras)
        elif m := re.fullmatch(r"stack (?:the )?(.+?) on top of (?:the )?(.+)", text):
            yield from self._transfer(*m.groups(), cameras)
        elif m := re.fullmatch(r"pick up (?:the )?(.+?) hidden behind (?:the )?(.+)", text):
            yield from self._uncover(*m.groups(), cameras)
        while True:
            yield "done", {"summary": "script finished"}

    def _transfer(self, item: str, goal: str, cameras):
        base = yield "locate_object", {"query": goal, "camera": "head"}
        for _ in range(3):
            found = yield from self._grasp(item, cameras)
            if not found or not base.get("found"):
                return
            x, y, _ = base["xyz_base_m"]
            z = base["top_z_m"] + found["size_m"][2] / 2 + 0.003
            target = {"x": x, "y": y, "z": round(z, 4), "yaw_deg": base["yaw_deg"]}
            placed = yield "place_at", target
            yield "go_home", {}
            if placed.get("success", True):
                return

    def _uncover(self, item: str, cover: str, cameras):
        if "wrist" not in cameras:  # move the cover aside, then it is an ordinary pick
            box = yield from self._grasp(cover, cameras)
            if box:
                x, y, z = box["xyz_base_m"]
                aside = {"x": x, "y": y - 0.11 if y > 0 else y + 0.11, "z": z + 0.003}
                yield "place_at", aside
                yield "go_home", {}
        yield from self._grasp(item, cameras)

    def _grasp(self, item: str, cameras):
        """Locate and pick, up to three times. Returns the located object or None."""
        for _ in range(3):
            found = yield "locate_object", {"query": item, "camera": "head"}
            if not found.get("found"):
                return None
            x, y, z = found["xyz_base_m"]
            if "wrist" in cameras:  # look again from close by
                yield "move_ee", {"x": max(x - 0.02, 0.17), "y": y, "z": 0.0}
                close = yield "locate_object", {"query": item, "camera": "wrist"}
                if close.get("found"):
                    found = close
                    x, y, z = found["xyz_base_m"]
            pick = yield "pick_at", {"x": x, "y": y, "z": z, "yaw_deg": found["yaw_deg"]}
            if pick.get("success", True):  # a queued action reports no success
                return found
            yield "go_home", {}
        return None


def _instruction(message: dict) -> str:
    text = message["content"] if isinstance(message["content"], str) else " ".join(
        p["text"] for p in message["content"] if p["type"] == "text"
    )
    return re.search(r"Task: (.+)", text).group(1)


def _cameras(tools: list[dict]) -> list[str]:
    for tool in tools:
        if tool["function"]["name"] == "locate_object":
            return tool["function"]["parameters"]["properties"]["camera"]["enum"]
    return []
