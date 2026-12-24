"""Run the 3 x 3 benchmark, or a part of it.

    # CPU, no downloads: scripted planner and colour-blob perception
    python scripts/run_benchmark.py --vlm mock --perception mock --out outputs/ci

    # Gemma 4 E4B behind a local OpenAI-compatible server (vLLM, llama.cpp)
    python scripts/run_benchmark.py --vlm local --out outputs/gemma4_e4b

    # an API model on the same seeds
    GEMINI_API_KEY=... python scripts/run_benchmark.py --vlm gemini --model <name> --out outputs/api
"""

import argparse
import json
from pathlib import Path

import yaml

from openarm_op.env.openarm_scene import REPO, OpenArmScene
from openarm_op.env.tasks import TASKS
from openarm_op.eval.benchmark import load_records, run_benchmark, summarize
from openarm_op.eval.chart import outcome_chart
from openarm_op.operator.vlm_client import BACKENDS, MockVLMClient, OpenAICompatClient
from openarm_op.perception.grounding import (
    GroundingDINODetector,
    MockDetector,
    MockSegmenter,
    SAM2Segmenter,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=REPO / "configs/eval_benchmark.yaml")
    parser.add_argument("--vlm", choices=["mock", *BACKENDS], default="mock")
    parser.add_argument("--model", help="model name, default depends on the backend")
    parser.add_argument("--base-url", help="server address, e.g. http://localhost:8080/v1")
    parser.add_argument("--extra-body", type=json.loads, help="JSON merged into each request")
    parser.add_argument("--perception", choices=["neural", "mock"], default="neural")
    parser.add_argument("--dev", action="store_true", help="use the development seeds")
    parser.add_argument("--seeds", type=int, nargs="+", help="override the seeds")
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    if not args.summary_only:
        if args.vlm == "mock":
            make_client = MockVLMClient
        else:
            client = OpenAICompatClient(
                args.vlm, args.model, args.base_url, extra_body=args.extra_body
            )
            make_client = lambda: client  # noqa: E731  (keeps no state between episodes)
        if args.perception == "neural":
            detector, segmenter = GroundingDINODetector(), SAM2Segmenter()
        else:
            detector, segmenter = MockDetector(), MockSegmenter()
        seeds = args.seeds or cfg["dev_seeds" if args.dev else "seeds"]
        run_benchmark(
            OpenArmScene(), detector, segmenter, make_client, cfg, seeds, args.out,
            args.tasks, args.conditions,
        )
    records = load_records(args.out, cfg)
    summary = summarize(records)
    outcome_chart(records, list(cfg["conditions"]), args.out / "outcomes.svg")
    (args.out / "summary.md").write_text(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()
