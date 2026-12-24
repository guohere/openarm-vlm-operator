"""Side-by-side episode video: head camera, wrist camera and the operator's tool log.

Re-renders the recorded simulator states, so filming costs nothing during the run.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..env.openarm_scene import OpenArmScene

FPS = 10
STATE_STRIDE = 2  # states are 0.2 s apart, so this plays at 4x
THINK_FRAMES = 12  # how long a tool call without motion stays on screen
VIEW = (480, 360)
PANEL = 520
BAR = 44

BACKGROUND, INK, MUTED = (25, 25, 25), (239, 239, 239), (156, 156, 156)
GOOD, BAD = (83, 197, 86), (235, 98, 99)


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size)


def _describe(step: dict) -> list[tuple[str, tuple]]:
    """One tool call as (text, colour) lines."""
    if step["tool"] is None:
        return [(f"{step['index']}  (no tool call) {step['text'][:90]}", BAD)]
    args = step["args"] or {}
    text = ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v!r}" for k, v in args.items())
    queued = step["payload"].get("queued")
    note = " [queued]" if queued else " [blind]" if step["blind"] else ""
    lines = [(f"{step['index']}  {step['tool']}({text}){note}", INK)]
    p, verdict = step["payload"], step["gt"]["verdict"]
    if "found" in p:
        where = p["xyz_base_m"] if p["found"] else p.get("message", "")
        lines.append((f"     found {where}" if p["found"] else f"     {where}", MUTED))
    elif p.get("message"):
        lines.append((f"     {p['message']}", MUTED))
    if step["tool"] in ("locate_object", "pick_at", "place_at", "move_ee") and not queued:
        error = step["gt"].get("error_mm")
        detail = f", {error} mm off" if error is not None else ""
        lines.append((f"     ground truth: {verdict}{detail}", GOOD if verdict == "ok" else BAD))
    return lines


def _panel(record: dict, upto: int, height: int) -> np.ndarray:
    image = Image.new("RGB", (PANEL, height), BACKGROUND)
    draw, font = ImageDraw.Draw(image), _font(12)
    lines = []
    for step in record["steps"][: upto + 1]:
        for text, color in _describe(step):
            for part in textwrap.wrap(text, 78, subsequent_indent="       ", drop_whitespace=False):
                lines.append((part, color))
    room = (height - 12) // 15
    for i, (text, color) in enumerate(lines[-room:]):
        draw.text((10, 6 + 15 * i), text, fill=color, font=font)
    return np.asarray(image)


def _bar(record: dict, width: int, over: bool) -> np.ndarray:
    image = Image.new("RGB", (width, BAR), (12, 12, 12))
    draw = ImageDraw.Draw(image)
    title = f"{record['condition']}   seed {record['seed']}   \"{record['instruction']}\""
    draw.text((10, 4), title, fill=INK, font=_font(15))
    if over:
        outcome = "SUCCESS" if record["success"] else f"FAILED: {record['failure']}"
        if record["failure"] == "max_steps":
            outcome += f" (underlying {record['underlying']})"
        draw.text((10, 23), outcome, fill=GOOD if record["success"] else BAD, font=_font(15))
    else:
        draw.text((10, 25), "head_cam | wrist_cam | tool log", fill=MUTED, font=_font(13))
    return np.asarray(image)


def render_episode(scene: OpenArmScene, folder: Path, out: Path) -> Path:
    record = json.loads((folder / "episode.json").read_text())
    states = np.load(folder / "rollout.npz")["states"]
    out.parent.mkdir(parents=True, exist_ok=True)
    width = 2 * VIEW[0] + PANEL
    writer = imageio.get_writer(out, fps=FPS, codec="libx264", quality=6, macro_block_size=4)

    def views(i: int) -> dict[str, np.ndarray]:
        scene.show_state(states[i][1:])
        return {c: scene.render_rgb(c, *VIEW) for c in ("head", "wrist")}

    def write(shown: dict, upto: int, repeat: int = 1, over: bool = False) -> None:
        body = np.hstack([shown["head"], shown["wrist"], _panel(record, upto, VIEW[1])])
        frame = np.vstack([_bar(record, width, over), body])
        for _ in range(repeat):
            writer.append_data(frame)

    at, shown = 0, views(0)
    for k, step in enumerate(record["steps"]):
        for i in range(at, step["state"], STATE_STRIDE):  # the motion of this step
            shown = views(i)
            write(shown, k)
        if step["state"] > at:
            at = step["state"]
            shown = views(at)
        view = dict(shown)
        if step.get("image"):
            camera = step["args"].get("camera", "head")
            picture = Image.open(folder / step["image"]).resize(VIEW)
            view[camera] = np.asarray(picture)
        write(view, k, THINK_FRAMES)
    write(views(len(states) - 1), len(record["steps"]), 3 * FPS, over=True)
    writer.close()
    return out
