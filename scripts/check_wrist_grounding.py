"""Neural locate_object on wrist_cam: open table, and next to the tall box.

    python scripts/check_wrist_grounding.py --seeds 200 201 202 203

Ground truth aims the camera and scores the answers. The networks see only the image.
"""

import argparse

import numpy as np

from openarm_op.control.primitives import Primitives
from openarm_op.env.depth_noise import DepthNoise
from openarm_op.env.openarm_scene import OpenArmScene
from openarm_op.env.tasks import setup_task, spawn
from openarm_op.perception.grounding import Grounder, GroundingDINODetector, SAM2Segmenter

CUBES = {"red_cube_1": "red cube", "green_cube": "green cube", "yellow_cube": "yellow cube"}
HOVER = 0.20  # above the table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[200, 201, 202, 203])
    parser.add_argument("--part", choices=["open", "box", "both"], default="both")
    args = parser.parse_args()
    scene = OpenArmScene()
    grounder = Grounder(GroundingDINODetector(), SAM2Segmenter(), scene.table_z)

    def check(label: str, x: float, y: float, yaw: float, queries: dict[str, str]) -> None:
        result = robot.move_ee(x, y, scene.table_z + HOVER, yaw)
        if not result.success:
            print(label, result.message)
            return
        frame = scene.capture("wrist")
        for name, query in queries.items():
            found = grounder.locate(frame, query)
            center = scene.gt_object_pose(name)[0]
            answer = "not found"
            if found.found:
                error = 1000 * np.linalg.norm(np.subtract(found.xyz_base_m, center))
                answer = f"{'ok   ' if error < 15 else 'WRONG'} {error:6.1f} mm off, size {found.size_m}"
            print(f"{label:9} {query:20} {answer}", flush=True)

    for seed in args.seeds:
        if args.part != "box":
            robot = Primitives(scene)
            scene.depth_noise = None
            spawn(scene, list(CUBES), seed)
            check(f"open {seed}", 0.24, 0.0, 0.0, CUBES)
            check(f"open {seed}", 0.22, 0.08, 30.0, CUBES)
        if args.part != "open":
            robot = Primitives(scene)
            scene.depth_noise = None
            setup_task(scene, "occluded_retrieval", seed)
            scene.depth_noise, scene.noise_rng = DepthNoise(), np.random.default_rng(seed)
            x, y, _ = scene.gt_object_pose("blue_block")[0]
            queries = {"blue_block": "blue block", "tall_box": "tall cardboard box"}
            check(f"box {seed}", x - 0.02, y, 0.0, queries)


if __name__ == "__main__":
    main()
