import json

import numpy as np
import pytest

from openarm_op.env.openarm_scene import REPO
from openarm_op.env.tasks import setup_task
from openarm_op.eval.benchmark import conditions_from_config, run_benchmark, summarize
from openarm_op.eval.metrics import classify_failure, referents
from openarm_op.operator.agent import OperatorAgent
from openarm_op.operator.prompts import system_prompt
from openarm_op.operator.tools import TOOLS, ToolExecutor, tool_schemas
from openarm_op.operator.vlm_client import MockVLMClient, OpenAICompatClient, ToolCall, Turn
from openarm_op.perception.grounding import Grounder, MockDetector, MockSegmenter

yaml = pytest.importorskip("yaml")
CONFIG = yaml.safe_load((REPO / "configs/eval_benchmark.yaml").read_text())


@pytest.fixture
def make_executor(robot):
    def make(cameras=("head", "wrist"), frozen=False, task="two_stage_stack", seed=200):
        setup_task(robot.scene, task, seed)
        grounder = Grounder(MockDetector(), MockSegmenter(), robot.scene.table_z)
        return ToolExecutor(robot, grounder, cameras, frozen)

    return make


class Replies:
    """A client that plays back fixed replies: lists of (name, args), or a string."""

    name = "replies"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools):
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            return Turn(reply, [], {"role": "assistant", "content": reply})
        calls = [ToolCall(f"c{i}", name, args) for i, (name, args) in enumerate(reply)]
        message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": "{oops"}}
                for c in calls
            ],
        }
        return Turn("", calls, message)


DONE = [("done", {"summary": "x"})]

# ---- tool layer ------------------------------------------------------------------------


def test_schemas_only_offer_cameras_the_condition_has():
    def cameras(names):
        by_name = {t["function"]["name"]: t["function"]["parameters"] for t in tool_schemas(names)}
        assert set(by_name) == set(TOOLS)
        return [by_name[t]["properties"]["camera"]["enum"] for t in ("observe", "locate_object")]

    assert cameras(("head",)) == [["head"], ["head"]]
    assert cameras(("head", "wrist")) == [["head", "wrist", "both"], ["head", "wrist"]]


@pytest.mark.parametrize(
    "name, args, code",
    [
        ("grab", {}, "unknown_tool"),
        ("pick_at", {"x": 0.3, "y": 0.0}, "invalid_arguments"),
        ("pick_at", {"x": 0.3, "y": 0.0, "z": -0.18, "force": 5}, "invalid_arguments"),
        ("pick_at", {"x": float("nan"), "y": 0.0, "z": -0.18}, "invalid_arguments"),
        ("locate_object", {"query": ""}, "invalid_arguments"),
        ("locate_object", {"query": "cube", "camera": "wrist"}, "invalid_arguments"),
        ("observe", {"camera": "both"}, "invalid_arguments"),
        ("move_ee", {"x": 2.0, "y": 0.0, "z": 0.0}, "out_of_workspace"),
        ("place_at", {"x": 0.3, "y": 0.0, "z": -0.17}, "gripper_empty"),
    ],
)
def test_bad_calls_become_structured_errors(make_executor, name, args, code):
    result = make_executor(cameras=("head",)).execute(name, args)
    assert not result.ok
    assert result.payload["error"] == code
    assert result.payload["message"]


def test_results_are_json_and_hold_no_ground_truth_fields(make_executor):
    result = make_executor().execute("locate_object", {"query": "green cube"})
    assert result.payload["found"]
    assert "mask" not in json.loads(json.dumps(result.payload))
    assert len(result.images) == 1


def test_frozen_executor_queues_actions_and_sees_only_the_first_image(make_executor):
    ex = make_executor(cameras=("head",), frozen=True)
    before = ex.execute("locate_object", {"query": "green cube"}).payload
    q = ex.robot.scene.q_arm
    x, y, z = before["xyz_base_m"]
    pick = {"x": x, "y": y, "z": z, "yaw_deg": before["yaw_deg"]}
    assert ex.execute("pick_at", pick).payload == {"queued": True, "position": 1}
    assert np.array_equal(q, ex.robot.scene.q_arm)
    ran = list(ex.run_queue())
    assert [name for name, _, _ in ran] == ["pick_at"]
    assert ran[0][2].payload["success"] and ex.robot.holding
    assert ex.execute("locate_object", {"query": "green cube"}).payload["xyz_base_m"] == [x, y, z]


# ---- agent loop ------------------------------------------------------------------------


def test_agent_repairs_bad_output_and_keeps_the_history_valid(make_executor):
    client = Replies("I will think.", [("pick_at", None)], [("observe", {})], DONE)
    log = OperatorAgent(client, make_executor(), closed_loop=True).run("do it")
    assert log.ended == "done"
    assert [s.payload.get("error") for s in log.steps[:2]] == ["no_tool_call", "invalid_arguments"]
    for message in client.seen[-1]:
        for call in message.get("tool_calls", []):
            if call["function"]["name"] == "pick_at":
                json.loads(call["function"]["arguments"])


def test_agent_stops_on_budget_and_on_repeated_nonsense(make_executor):
    client = Replies(*[[("observe", {})]] * 3)
    assert OperatorAgent(client, make_executor(), True, max_calls=3).run("x").ended == "max_steps"
    client = Replies("a", "b", "c")
    assert OperatorAgent(client, make_executor(), True).run("x").ended == "invalid_output"


def test_only_the_closed_loop_gets_new_images_after_an_action(make_executor):
    def images_after_action(closed_loop):
        client = Replies([("go_home", {})], DONE)
        executor = make_executor(cameras=("head",), frozen=not closed_loop)
        OperatorAgent(client, executor, closed_loop).run("x")
        last = client.seen[-1][-1]
        return sum(p["type"] == "image_url" for p in last["content"]) if last["role"] == "user" else 0

    assert images_after_action(True) == 1
    assert images_after_action(False) == 0


def test_prompts_name_no_task_objects():
    for closed_loop in (True, False):
        text = system_prompt(
            {"x": [0.1, 0.4], "y": [-0.2, 0.2], "z_max": 0.02}, -0.2, closed_loop, wrist=closed_loop
        ).lower()
        for word in ("cube", "tray", "red", "green", "blue", "yellow", "hidden behind"):
            assert word not in text.split()


# ---- VLM client ------------------------------------------------------------------------


def test_client_parses_calls_and_marks_malformed_arguments(monkeypatch):
    def call(arguments):
        return {"id": "a", "type": "function", "function": {"name": "f", "arguments": arguments}}

    message = {"role": "assistant", "content": None, "tool_calls": [call('{"x": 1}'), call("{x")]}
    client = OpenAICompatClient("local", extra_body={"top_k": 1})
    sent = {}
    reply = {"choices": [{"message": message}], "usage": {"prompt_tokens": 5}}
    monkeypatch.setattr(client, "_post", lambda body: sent.update(body) or reply)
    turn = client.chat([], [])
    assert [c.args for c in turn.calls] == [{"x": 1}, None]
    assert turn.message is message
    assert sent["model"] == "google/gemma-4-E4B-it" and sent["top_k"] == 1


def test_api_backends_need_a_key_and_a_model(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="model"):
        OpenAICompatClient("gemini")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        OpenAICompatClient("gemini", model="m")


# ---- evaluator -------------------------------------------------------------------------


def test_held_out_seeds_are_disjoint_from_every_development_seed():
    held_out = set(CONFIG["seeds"])
    assert len(held_out) == 10
    assert not held_out & (set(range(10)) | set(CONFIG["dev_seeds"]))


def _step(tool, verdict, **gt):
    return {"tool": tool, "gt": {"verdict": verdict, **gt}}


@pytest.mark.parametrize(
    "steps, ended, expected",
    [
        ([_step("done", "ok")], "done", ("planning_error", "planning_error")),
        ([_step("locate_object", "missed", subject="a")], "done", ("perception_error",) * 2),
        (  # the miss was repaired, so it is not what went wrong
            [_step("locate_object", "missed", subject="a"), _step("locate_object", "ok", subject="a")],
            "done",
            ("planning_error",) * 2,
        ),
        ([_step("pick_at", "ik_unreachable")], "done", ("ik_unreachable",) * 2),
        (  # the arm got there anyway
            [_step("move_ee", "out_of_workspace"), _step("place_at", "ok")],
            "done",
            ("planning_error",) * 2,
        ),
        ([_step("pick_at", "grasp_slip", off_mm=4.0)], "done", ("grasp_slip",) * 2),
        ([_step("pick_at", "grasp_missed", off_mm=80.0)], "done", ("planning_error",) * 2),
        ([_step("pick_at", "grasp_slip", off_mm=4.0)], "max_steps", ("max_steps", "grasp_slip")),
        ([_step(None, "invalid")], "invalid_output", ("planning_error",) * 2),
    ],
)
def test_failure_classes(steps, ended, expected):
    assert classify_failure(steps, ended) == expected


def test_referents_follow_colour_noun_and_side(robot):
    task = setup_task(robot.scene, "counterfactual_sort", 200)
    assert referents(robot.scene, "red cube", task.objects) == ["red_cube_1", "red_cube_2"]
    assert referents(robot.scene, "red cube on the left", task.objects) == [task.target]
    assert referents(robot.scene, "red cube on the right", task.objects) == [task.info["decoy"]]
    assert referents(robot.scene, "blue tray", task.objects) == ["blue_tray"]
    assert referents(robot.scene, "purple cube", task.objects) == []


def test_mock_benchmark_runs_records_and_resumes(scene, tmp_path):
    run = lambda client: run_benchmark(  # noqa: E731
        scene, MockDetector(), MockSegmenter(), client, CONFIG, [201], tmp_path,
        tasks=["counterfactual_sort"],
    )
    records = run(MockVLMClient)
    # The mock detector has no notion of left and right. Only the condition with the
    # spatial reranker can tell the two red cubes apart.
    assert [r["success"] for r in records] == [False, False, True]
    assert records[0]["failure"] == "perception_error"
    assert all(s["blind"] for s in records[0]["steps"] if s["tool"] == "pick_at" and "success" in s["payload"])
    assert set(records[2]["latency_ms"]) >= {"vlm", "detect", "segment", "bridge", "motion"}
    folder = tmp_path / "closed_loop_dual_cam/counterfactual_sort/201"
    assert (folder / "episode.json").exists() and (folder / "rollout.npz").exists()

    def never():
        raise AssertionError("finished episodes must not run again")

    assert run(never) == json.loads(json.dumps(records))
    assert "| closed_loop_dual_cam | 1/1 | 1/1 |" in summarize(records)
    assert list(conditions_from_config(CONFIG)) == [r["condition"] for r in records]
