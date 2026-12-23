"""Milestone 2 gate: stack three cubes from camera data alone, on clean and noisy depth.

    python scripts/run_m2_gate.py                    # colour-blob mock, CPU, no downloads
    python scripts/run_m2_gate.py --backend neural   # Grounding DINO + SAM 2.1
"""

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from openarm_op.env.depth_noise import DepthNoise
from openarm_op.env.openarm_scene import OpenArmScene
from openarm_op.eval.perception_gate import (
    QUERIES,
    VARIANTS,
    CachedBackend,
    run_perceived_stack,
    run_single_pick,
    run_grounding_ablation,
)
from openarm_op.perception.grounding import (
    Grounder,
    GroundingDINODetector,
    MockDetector,
    MockSegmenter,
    SAM2Segmenter,
)


def stats(values) -> str:
    v = np.array([x for x in values if np.isfinite(x)])
    return f"{np.median(v):5.1f} /{v.max():6.1f}" if v.size else "    -"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--backend", choices=["mock", "neural"], default="mock")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument(
        "--skin-baseline", action="store_true", help="also compare grasping the raw surface pixel"
    )
    parser.add_argument("--out", type=Path, help="write all results to this JSON file")
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.seeds)

    if args.backend == "neural":
        backend = CachedBackend(GroundingDINODetector(), SAM2Segmenter())
    else:
        backend = CachedBackend(MockDetector(), MockSegmenter())
    scene = OpenArmScene()
    grounder = Grounder(backend, backend, scene.table_z)
    results = {"backend": args.backend, "stack": {}, "ablation": {}}

    print(f"closed loop, {args.backend} backend: locate -> pick -> locate -> place")
    all_ok = True
    for label, noise in (("clean", None), ("noisy", DepthNoise())):
        runs = []
        for seed in seeds:
            t0 = time.time()
            run = run_perceived_stack(scene, grounder, seed, noise)
            runs.append(run)
            print(f"  {label} seed {seed}: {run.outcome} ({time.time() - t0:.0f} s)", flush=True)
        locs = [x for r in runs for x in r.localizations]
        n_ok = sum(r.success for r in runs)
        all_ok &= n_ok == len(runs)
        print(f"{label}: stacked {n_ok}/{len(runs)}, located within 15 mm {sum(x.correct for x in locs)}"
              f"/{len(locs)}, table contact steps {sum(r.table_contacts for r in runs)}")
        good = [x for x in locs if x.found]
        print("  median / max   centre", stats(x.center_mm for x in good), "mm   skin pixel",
              stats(x.skin_mm for x in good), "mm   yaw", stats(x.yaw_deg for x in good), "deg\n")
        results["stack"][label] = [asdict(r) for r in runs]

    if not args.skip_ablation:
        table = {name: {} for name in VARIANTS}
        for seed in seeds:
            for name, groups in run_grounding_ablation(scene, backend, seed).items():
                for group, rows in groups.items():
                    table[name].setdefault(group, []).extend(rows)
        print("right answers: two red cubes, a green and a yellow one, two trays")
        for name, groups in table.items():
            cells = [f"{g} {sum(r.correct for r in rows):2}/{len(rows)}" for g, rows in groups.items()]
            print(f"  {name:26} " + "   ".join(cells))
        results["ablation"] = {
            k: {g: [asdict(r) for r in rows] for g, rows in v.items()} for k, v in table.items()
        }

    if args.skin_baseline:
        print("\nsingle picks, same images")
        results["skin_baseline"] = {}
        for label, noise in (("clean", None), ("noisy", DepthNoise())):
            for point in ("fitted box", "skin pixel"):
                outcomes = Counter(
                    run_single_pick(scene, grounder, seed, name, noise, point == "skin pixel")
                    for seed in seeds
                    for name in QUERIES
                )
                print(f"  {label} {point:11} {dict(outcomes)}", flush=True)
                results["skin_baseline"][f"{label} {point}"] = dict(outcomes)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
    scene.close()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
