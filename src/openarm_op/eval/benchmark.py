"""Runs tasks x conditions x seeds and writes one folder per episode.

    <out>/<condition>/<task>/<seed>/
        episode.json   result, every step with its ground-truth verdict, latencies
        rollout.npz    simulator states, for rendering a video afterwards
        *.jpg          what locate_object showed the model

Episodes that already have an episode.json are skipped, so a stopped run can resume.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from ..control.primitives import Primitives
from ..env.depth_noise import DepthNoise
from ..env.openarm_scene import OpenArmScene
from ..env.tasks import TASKS, setup_task
from ..operator.agent import OperatorAgent, Step
from ..operator.tools import ToolExecutor
from ..operator.vlm_client import VLMClient
from ..perception.grounding import Grounder
from .metrics import FAILURES, Judge, classify_failure

STATE_EVERY = 20  # control ticks between saved states, 0.2 s


@dataclass(frozen=True)
class Condition:
    name: str
    closed_loop: bool
    cameras: tuple[str, ...]
    spatial_rerank: bool


def conditions_from_config(cfg: dict) -> dict[str, Condition]:
    return {
        name: Condition(name, c["closed_loop"], tuple(c["cameras"]), c["spatial_rerank"])
        for name, c in cfg["conditions"].items()
    }


def run_episode(
    scene: OpenArmScene,
    detector,
    segmenter,
    client: VLMClient,
    condition: Condition,
    task_name: str,
    seed: int,
    out: Path,
    max_calls: int = 20,
    depth_noise: bool = True,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    states: list[np.ndarray] = []
    ticks = 0

    def save_state(force: bool = False) -> None:
        nonlocal ticks
        if force or ticks % STATE_EVERY == 0:
            states.append(np.r_[scene.data.time, scene.data.qpos])
        ticks += 1

    robot = Primitives(scene, on_tick=save_state)
    task = setup_task(scene, task_name, seed)
    states.clear()
    save_state(force=True)
    # The same noise for every condition: it depends on the task and the seed only.
    scene.depth_noise = DepthNoise() if depth_noise else None
    scene.noise_rng = np.random.default_rng([TASKS.index(task_name), seed, 1])
    grounder = Grounder(detector, segmenter, scene.table_z, spatial_rerank=condition.spatial_rerank)
    executor = ToolExecutor(robot, grounder, condition.cameras, frozen=not condition.closed_loop)
    judge = Judge(scene, task.objects)
    rows: list[dict] = []

    def on_step(step: Step) -> None:
        save_state(force=True)
        row = {k: v for k, v in step.__dict__.items() if k != "result"}
        row |= {"gt": judge(step), "state": len(states) - 1}
        if step.result and step.result.located:
            row["image"] = f"step_{step.index:02}.jpg"
            view = step.result.images[0][1] if step.result.images else step.result.frame.rgb
            Image.fromarray(view).save(out / row["image"], quality=88)
        rows.append(row)

    t0 = time.perf_counter()
    agent = OperatorAgent(client, executor, condition.closed_loop, max_calls, on_step=on_step)
    log = agent.run(task.instruction)
    robot._hold(1.0)  # whatever is balanced badly falls now
    save_state(force=True)

    subgoals = task.subgoals(scene, robot.holding)
    success = all(subgoals.values())
    failure, cause = (None, None) if success else classify_failure(rows, log.ended)
    record = {
        "condition": condition.name,
        "task": task_name,
        "seed": seed,
        "model": client.name,
        "instruction": task.instruction,
        "success": success,
        "failure": failure,
        "underlying": cause,
        "ended": log.ended,
        "subgoals": subgoals,
        "claimed_done": log.ended == "done",
        "tool_calls": sum(s["tool"] is not None and not s["blind"] for s in rows),
        "latency_ms": _latency(log.vlm_ms, rows),
        "wall_s": round(time.perf_counter() - t0, 1),
        "robot_s": round(float(states[-1][0] - states[0][0]), 1),
        "prompt_tokens": log.prompt_tokens,
        "completion_tokens": log.completion_tokens,
        "table_contact_steps": scene.table_contact_steps,
        "steps": rows,
    }
    scene.depth_noise = None
    np.savez_compressed(out / "rollout.npz", states=np.array(states))
    (out / "episode.json").write_text(json.dumps(record, indent=1, default=float))
    return record


def _latency(vlm_ms: list[float], rows: list[dict]) -> dict[str, dict]:
    stages: dict[str, list[float]] = {"vlm": vlm_ms}
    for row in rows:
        for stage, ms in row["timings_ms"].items():
            stages.setdefault(stage, []).append(ms)
    return {k: {"n": len(v), "total": round(sum(v), 1)} for k, v in stages.items() if v}


def run_benchmark(
    scene, detector, segmenter, make_client: Callable[[], VLMClient], cfg: dict, seeds, out: Path,
    tasks=None, conditions=None,
) -> list[dict]:
    """Seed by seed, so a run that is cut short still covers every cell equally."""
    table = conditions_from_config(cfg)
    records = []
    for seed in seeds:
        for task in tasks or cfg["tasks"]:
            for name in conditions or table:
                folder = out / name / task / str(seed)
                if (folder / "episode.json").exists():
                    records.append(json.loads((folder / "episode.json").read_text()))
                    continue
                record = run_episode(
                    scene, detector, segmenter, make_client(), table[name], task, seed, folder,
                    cfg["max_calls"], cfg["depth_noise"],
                )
                records.append(record)
                outcome = "ok" if record["success"] else f"{record['failure']} ({record['underlying']})"
                print(
                    f"seed {seed} {task:20} {name:21} {outcome:36} "
                    f"{record['tool_calls']:2} calls {record['wall_s']:6.0f} s",
                    flush=True,
                )
    return records


# ---- reporting -------------------------------------------------------------------------


def load_records(out: Path, cfg: dict) -> list[dict]:
    order = {name: i for i, name in enumerate(cfg["conditions"])}
    records = [json.loads(p.read_text()) for p in out.glob("*/*/*/episode.json")]
    return sorted(records, key=lambda r: (order[r["condition"]], TASKS.index(r["task"]), r["seed"]))


def summarize(records: list[dict]) -> str:
    """Markdown: success table, failure classes, subgoals and latency."""
    conditions = list(dict.fromkeys(r["condition"] for r in records))
    tasks = [t for t in TASKS if any(r["task"] == t for r in records)]
    pick = lambda **kw: [r for r in records if all(r[k] == v for k, v in kw.items())]  # noqa: E731
    lines = ["### Success", "", "| Condition | " + " | ".join(tasks) + " | all |"]
    lines.append("| --- " * (len(tasks) + 2) + "|")
    for c in conditions:
        cells = [pick(condition=c, task=t) for t in tasks] + [pick(condition=c)]
        lines.append(f"| {c} | " + " | ".join(_rate(cell) for cell in cells) + " |")

    lines += ["", "### Failure classes", "", "| Condition | " + " | ".join(FAILURES) + " |"]
    lines.append("| --- " * (len(FAILURES) + 1) + "|")
    for c in conditions:
        count = Counter(r["failure"] for r in pick(condition=c))
        lines.append(f"| {c} | " + " | ".join(str(count[f]) for f in FAILURES) + " |")

    lines += ["", "### Behaviour", ""]
    lines.append("| Condition | subgoals reached | tool calls | said done but failed | robot time |")
    lines.append("| --- | --- | --- | --- | --- |")
    for c in conditions:
        rows = pick(condition=c)
        goals = [v for r in rows for v in r["subgoals"].values()]
        false_done = sum(r["claimed_done"] and not r["success"] for r in rows)
        lines.append(
            f"| {c} | {sum(goals)}/{len(goals)} | {np.mean([r['tool_calls'] for r in rows]):.1f} "
            f"| {false_done}/{len(rows)} | {np.mean([r['robot_s'] for r in rows]):.0f} s |"
        )

    stages = ["vlm", "detect", "segment", "bridge", "motion"]
    lines += ["", "### Latency per call (s)", "", "| Condition | " + " | ".join(stages) + " |"]
    lines.append("| --- " * (len(stages) + 1) + "|")
    for c in conditions:
        cells = []
        for stage in stages:
            entries = [r["latency_ms"][stage] for r in pick(condition=c) if stage in r["latency_ms"]]
            n = sum(e["n"] for e in entries)
            cells.append(f"{sum(e['total'] for e in entries) / n / 1000:.2f}" if n else "-")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _rate(rows: list[dict]) -> str:
    return f"{sum(r['success'] for r in rows)}/{len(rows)}" if rows else "-"

