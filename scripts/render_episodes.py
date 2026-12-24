"""Film recorded benchmark episodes, by default the failed ones.

python scripts/render_episodes.py outputs/gemma4_e4b --workers 4
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from openarm_op.env.openarm_scene import OpenArmScene
from openarm_op.eval.video import render_episode

_scene = None


def _film(job: tuple[Path, Path]) -> str:
    global _scene
    _scene = _scene or OpenArmScene()
    return str(render_episode(_scene, *job))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--all", action="store_true", help="successful episodes too")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    jobs = []
    for path in sorted(args.run.glob("*/*/*/episode.json")):
        record = json.loads(path.read_text())
        if record["success"] and not args.all:
            continue
        outcome = record["failure"] or "success"
        name = f"{record['condition']}__{record['task']}__{record['seed']}__{outcome}.mp4"
        target = args.run / "videos" / name
        if not target.exists():
            jobs.append((path.parent, target))
    # A renderer must not be shared with a forked child.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for name in pool.map(_film, jobs):
            print(name, flush=True)


if __name__ == "__main__":
    main()
