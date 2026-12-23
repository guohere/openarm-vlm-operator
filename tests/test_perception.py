import json

import numpy as np
import pytest

from openarm_op.env.camera_geometry import Intrinsics
from openarm_op.env.depth_noise import DepthNoise
from openarm_op.env.tasks import spawn
from openarm_op.eval.oracle import OracleBackend
from openarm_op.eval.perception_gate import run_perceived_stack, score, spatial_queries
from openarm_op.eval.scripted import STACK
from openarm_op.perception.bridge_3d import (
    NoGeometry,
    fit_box,
    interior_pole,
    robust_mask_depth,
)
from openarm_op.perception.grounding import Grounder, MockDetector, MockSegmenter
from openarm_op.perception.spatial import parse_spatial_cues, spatial_rerank, strip_spatial_cues

TABLE_Z = -0.2


@pytest.fixture
def grounder(scene):
    return Grounder(MockDetector(), MockSegmenter(), scene.table_z)


@pytest.fixture
def noisy(scene):
    scene.depth_noise, scene.noise_rng = DepthNoise(), np.random.default_rng(0)
    yield
    scene.depth_noise = None


# ---- 2D pieces ported from open_vocab_grounding --------------------------------------


def test_interior_pole_stays_inside_a_concave_mask():
    mask = np.zeros((60, 60), bool)
    mask[5:55, 5:15] = mask[45:55, 5:55] = True  # an L, its centroid is outside
    u, v = interior_pole(mask)
    assert mask[v, u]


def test_mask_depth_ignores_rim_holes_and_outliers():
    mask = np.zeros((40, 40), bool)
    mask[10:30, 10:30] = True
    depth = np.full((40, 40), 0.7)
    depth[10:30, 10] = 2.0  # background bleeding in
    depth[15, 12:18] = 0.0  # holes
    depth[20, 20] = 9.0
    assert robust_mask_depth(mask, depth) == pytest.approx(0.7)


@pytest.mark.parametrize(
    "query, cues",
    [
        ("red cube on the left", ["left"]),
        ("the rightmost red cube", ["right"]),
        ("the red cube at the back left", ["left", "back"]),
        ("the bright red cube", []),  # "right" inside "bright"
        ("the red cube left of the cup", []),  # a relation, not a direction
        ("block on top of the box", []),
        ("between left and right", []),
    ],
)
def test_spatial_cues_use_word_boundaries(query, cues):
    assert parse_spatial_cues(query) == cues


@pytest.mark.parametrize(
    "query, stripped",
    [
        ("the red cube on the left", "the red cube"),
        ("the rightmost red cube", "the red cube"),
        ("red cube in the back", "red cube"),
        ("left red cube", "red cube"),
        ("the red cube left of the cup", "the red cube left of the cup"),
        ("the left one", "the left one"),
    ],
)
def test_detector_query_drops_direction_words(query, stripped):
    assert strip_spatial_cues(query) == stripped


def test_rerank_only_among_semantic_matches():
    xyz = np.array([[0.3, 0.02, 0], [0.3, -0.05, 0], [0.3, 0.10, 0]])
    scores = [0.6, 0.7, 0.2]  # the third is leftmost, but a poor match
    assert np.argmax(spatial_rerank(scores, xyz, ["left"], 0.35, 0.5)) == 0
    assert np.argmax(spatial_rerank(scores, xyz, ["right"], 0.35, 0.5)) == 1
    assert np.argmax(spatial_rerank(scores, xyz, [], 0.35, 0.5)) == 1


# ---- surface to volume ---------------------------------------------------------------


def box_surface(center, size, yaw_deg, rng, n=1500):
    """Points on the top and the robot-facing side of a box."""
    half = np.array(size) / 2
    top = rng.uniform(-half, half, (n, 3))
    top[:, 2] = half[2]
    side = rng.uniform(-half, half, (n // 3, 3))
    side[:, 0] = -half[0]
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.vstack([top, side]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]).T + center


def test_fit_box_recovers_centre_size_and_yaw():
    center = np.array([0.3, 0.05, TABLE_Z + 0.0225])
    fit = fit_box(box_surface(center, [0.045] * 3, 25, np.random.default_rng(0)), TABLE_Z)
    assert np.linalg.norm(fit.center - center) < 0.002
    assert fit.yaw_deg == pytest.approx(25, abs=2)
    assert [fit.length, fit.width, fit.height] == pytest.approx([0.045] * 3, abs=0.002)


@pytest.mark.parametrize("yaw", [-30, 0, 30, 80])
def test_fit_box_grasps_the_narrow_side(yaw):
    """Long axis at `yaw` from base x: the jaws close across it, so at the same yaw."""
    points = box_surface([0.3, 0, TABLE_Z + 0.03], [0.09, 0.04, 0.06], yaw, np.random.default_rng(0))
    fit = fit_box(points, TABLE_Z)
    assert abs((fit.yaw_deg - yaw + 90) % 180 - 90) < 2
    assert fit.width == pytest.approx(0.04, abs=0.002)


def test_fit_box_does_not_assume_the_table_under_a_stacked_cube():
    center = np.array([0.3, 0.0, TABLE_Z + 0.0675])  # second cube of a tower
    fit = fit_box(box_surface(center, [0.045] * 3, 10, np.random.default_rng(0)), TABLE_Z)
    assert np.linalg.norm(fit.center - center) < 0.003


def test_fit_box_ignores_stray_pixels_below_the_object():
    rng = np.random.default_rng(0)
    center = np.array([0.3, 0.0, TABLE_Z + 0.0675])
    stray = center + rng.uniform(-0.02, 0.02, (60, 3))
    stray[:, 2] = TABLE_Z + rng.uniform(0, 0.045, 60)
    points = np.vstack([box_surface(center, [0.045] * 3, 10, rng), stray])
    assert np.linalg.norm(fit_box(points, TABLE_Z).center - center) < 0.004


def test_fit_box_height_with_few_pixel_rows_on_the_side():
    """A side seen square-on is a handful of rows at fixed heights, not an even spread."""
    points = box_surface([0.3, 0.0, TABLE_Z + 0.0225], [0.045] * 3, 0, np.random.default_rng(0))
    side = points[:, 2] < TABLE_Z + 0.0449
    points[side, 2] = TABLE_Z + np.round((points[side, 2] - TABLE_Z) / 0.0037) * 0.0037
    assert fit_box(points, TABLE_Z).height == pytest.approx(0.045, abs=0.002)


def test_fit_box_needs_points():
    with pytest.raises(NoGeometry):
        fit_box(np.zeros((5, 3)), TABLE_Z)


# ---- noise ---------------------------------------------------------------------------


def test_depth_noise_grows_with_distance_and_drops_edges():
    noise, fx = DepthNoise(), Intrinsics.from_fovy(50, 640, 480).fx
    depth = np.full((200, 200), 0.6)
    depth[:, 100:] = 1.2
    out = noise.apply(depth, fx, np.random.default_rng(0))
    near, far = out[:, 10:90], out[:, 110:190]
    std_near, std_far = near[near > 0].std(), far[far > 0].std()
    assert std_near == pytest.approx(noise.sigma(0.6, fx), rel=0.15)
    assert std_far / std_near == pytest.approx(4, rel=0.2)  # twice as far, four times worse
    assert (out[:, 99:101] == 0).mean() > 0.4 and (near == 0).mean() < 0.02


# ---- the whole pipeline ---------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_locates_cubes_from_head_cam(scene, robot, grounder, seed):
    spawn(scene, STACK, seed)
    frame = scene.capture("head")
    for name, query in zip(STACK, ["yellow cube", "green cube", "red cube"]):
        s = score(scene, grounder.locate(frame, query), name)
        assert s.correct and s.center_mm < 5 and s.yaw_deg < 3, s
        assert s.skin_mm > 15, "a single surface pixel is not the centre"


def test_locates_cubes_with_noise(scene, robot, grounder, noisy):
    for seed in range(4):
        spawn(scene, STACK, seed)
        s = score(scene, grounder.locate(scene.capture("head"), "green cube"), "green_cube")
        assert s.correct and s.center_mm < 15, s


def test_locates_a_cube_from_the_moving_wrist_cam(scene, robot, grounder):
    spawn(scene, ["green_cube"], seed=2)
    x, y, _ = scene.gt_object_pose("green_cube")[0]
    assert robot.move_ee(x - 0.03, y, scene.table_z + 0.20, 30).success
    s = score(scene, grounder.locate(scene.capture("wrist"), "green cube"), "green_cube")
    assert s.correct and s.center_mm < 5, s


@pytest.mark.parametrize("seed", range(3))
def test_direction_words_pick_between_identical_cubes(scene, robot, grounder, seed):
    spawn(scene, ["red_cube_1", "red_cube_2", "green_cube", "yellow_cube"], seed)
    frame = scene.capture("head")
    for query, target in spatial_queries(scene).items():
        assert score(scene, grounder.locate(frame, query), target).correct, query


def test_left_means_the_robots_left_in_a_turned_wrist_view(scene, robot, grounder):
    scene.place_object("red_cube_1", [0.27, 0.04, scene.table_z + 0.0225])
    scene.place_object("red_cube_2", [0.27, -0.04, scene.table_z + 0.0225])
    robot.move_ee(0.24, 0.0, scene.table_z + 0.20, 80)
    frame = scene.capture("wrist")
    for query, target in (("left red cube", "red_cube_1"), ("right red cube", "red_cube_2")):
        assert score(scene, grounder.locate(frame, query), target).correct, query


def test_absent_objects_are_not_found(scene, robot, grounder):
    spawn(scene, STACK, seed=0)
    result = grounder.locate(scene.capture("head"), "purple cube")
    assert not result.found and result.message


def test_wrong_colour_and_table_sized_candidates_are_rejected(scene, robot):
    """What Grounding DINO really does: high scores for other colours and for the table."""

    class Confused(OracleBackend):
        def detect(self, frame, query, threshold):
            return super().detect(frame, "green", threshold)

    spawn(scene, STACK, seed=0)
    frame, backend = scene.capture("head"), Confused(scene)
    assert Grounder(backend, backend, scene.table_z, color_check=False).locate(frame, "red cube").found
    result = Grounder(backend, backend, scene.table_z).locate(frame, "red cube")
    assert not result.found and "not red" in result.message
    tiny = Grounder(backend, backend, scene.table_z, color_check=False, max_object_size=0.01)
    assert "too large" in tiny.locate(frame, "red cube").message


def test_stacked_cube_is_separated_from_the_one_below(scene, robot):
    """Found with the real networks: one mask over the whole tower put the centre 22 mm low."""

    class OneMaskForTheTower(MockSegmenter):
        def segment(self, frame, boxes):
            tower = scene.gt_mask("green_cube", "head") | scene.gt_mask("yellow_cube", "head")
            return [tower for _ in boxes]

    x, y, z = 0.28, 0.03, scene.table_z + 0.0225
    scene.place_object("yellow_cube", [x, y, z])
    scene.place_object("green_cube", [x, y, z + 0.045])
    grounder = Grounder(MockDetector(), OneMaskForTheTower(), scene.table_z)
    s = score(scene, grounder.locate(scene.capture("head"), "green cube"), "green_cube")
    assert s.correct and s.center_mm < 5, s


def test_partly_hidden_object_is_flagged(scene, robot, grounder):
    z = scene.table_z
    scene.place_object("blue_block", [0.32, 0.0, z + 0.0175])
    assert not grounder.locate(scene.capture("head"), "blue block").partly_hidden
    scene.place_object("tall_box", [0.262, 0.02, z + 0.065])
    result = grounder.locate(scene.capture("head"), "blue block")
    assert not result.found or result.partly_hidden


def test_result_is_plain_json(scene, robot, grounder):
    spawn(scene, STACK, seed=0)
    out = json.loads(json.dumps(grounder.locate(scene.capture("head"), "red cube").to_dict()))
    assert {"found", "xyz_base_m", "yaw_deg", "approx_width_m", "confidence"} <= out.keys()
    assert "mask" not in out


@pytest.mark.parametrize("noise", [None, DepthNoise()], ids=["clean", "noisy"])
def test_perception_drives_the_arm(scene, grounder, noise):
    """Camera pixels in, three-cube tower out. No ground truth on the way."""
    run = run_perceived_stack(scene, grounder, seed=1, noise=noise)
    assert run.success, run.outcome
    assert run.table_contacts == 0
