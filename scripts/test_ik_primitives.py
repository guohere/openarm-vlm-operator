"""Milestone 1 gate: scripted 3-cube stacking and camera accuracy over several seeds."""

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import imageio.v2 as iio
import numpy as np

import openarm_op  # noqa: F401  (sets MUJOCO_GL, must come before mujoco)
import mujoco

from openarm_op.control.primitives import Primitives
from openarm_op.env.openarm_scene import OpenArmScene
from openarm_op.env.tasks import spawn
from openarm_op.eval.scripted import STACK, camera_errors, run_stack


def camera_report(seed: int) -> list[tuple[str, dict]]:
    """Errors from head_cam at home and from wrist_cam at three hover poses."""
    scene = OpenArmScene()
    robot = Primitives(scene)
    spawn(scene, STACK, seed)
    out = [("head", camera_errors(scene, "head", STACK))]
    for x, y, yaw in [(0.24, 0.0, 0), (0.22, 0.10, 30), (0.22, -0.10, -30)]:
        moved = robot.move_ee(x, y, scene.table_z + 0.20, yaw)
        assert moved.success, moved.message
        out.append(("wrist", camera_errors(scene, "wrist", STACK)))
    scene.close()
    return out


def render_states(job: tuple[str, np.ndarray]) -> list[np.ndarray]:
    camera, states = job
    scene = OpenArmScene()
    frames = []
    for qpos in states:
        scene.data.qpos[:] = qpos
        mujoco.mj_forward(scene.model, scene.data)
        frames.append(scene.render_rgb(camera, 480, 360))
    scene.close()
    return frames


def record(seed: int, path: Path, pool) -> None:
    """MP4 at twice real time: side view, head_cam, wrist_cam."""
    scene = OpenArmScene()
    states = []
    run_stack(seed, scene, on_tick=lambda: states.append(scene.data.qpos.copy()))
    # Rendering is slow without a GPU, so split it by camera and time.
    chunks = np.array_split(np.array(states[::16]), 2)
    cameras = ("side_cam", "head", "wrist")
    parts = pool.map(render_states, [(c, chunk) for c in cameras for chunk in chunks], 1)
    views = [parts[i] + parts[i + 1] for i in range(0, len(parts), 2)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with iio.get_writer(path, fps=12.5, macro_block_size=8) as video:
        for frames in zip(*views):
            video.append_data(np.hstack(frames))
    print(f"video: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--video", type=Path, help="also record seed 0 to this MP4")
    args = parser.parse_args()
    seeds = range(args.seeds)
    with mp.get_context("spawn").Pool(min(4, os.cpu_count() or 1)) as pool:
        stacks = pool.map(run_stack, seeds)
        cams = pool.map(camera_report, seeds)
        if args.video:
            record(0, args.video, pool)

    print("seed  stacked  xy error (mm)      table contacts  self contacts")
    for r in stacks:
        print(
            f"{r.seed:4}  {'yes' if r.success else 'NO':7}  {str(r.xy_error_mm):18} "
            f"{r.table_contacts:14}  {r.self_contacts:13}"
        )
        if not r.success:
            print("      " + "; ".join(r.messages))
    n_ok = sum(r.success for r in stacks)
    print(f"stacked {n_ok}/{len(stacks)}\n")

    print("camera  objects  surface max (mm)  centre mean (mm)  centre max (mm)")
    worst = 0.0
    for cam in ("head", "wrist"):
        errs = [e for report in cams for c, d in report if c == cam for e in d.values()]
        surface = max(e["surface"] for e in errs) * 1000
        center = np.array([e["center"] for e in errs]) * 1000
        worst = max(worst, center.max())
        print(f"{cam:6}  {len(errs):7}  {surface:16.4f}  {center.mean():16.2f}  {center.max():15.2f}")

    clean = all(r.table_contacts == 0 and r.self_contacts == 0 for r in stacks)
    return 0 if n_ok == len(stacks) and clean and worst < 15 else 1


if __name__ == "__main__":
    sys.exit(main())
