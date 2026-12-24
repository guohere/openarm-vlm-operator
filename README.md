# openarm-vlm-operator

A vision-language model that has never seen this robot operates an OpenArm V1 in MuJoCo through a small set of tools. The model (System 2) decides what to do. A differential-IK controller (System 1) does the moving.

```mermaid
flowchart LR
  T[Instruction] --> V
  subgraph S2[System 2, seconds]
    V[Gemma 4 E4B<br/>or API model or mock]
  end
  V -- "tool call, strict schema" --> X[ToolExecutor]
  X -- "result, errors, images" --> V
  subgraph P[Perception]
    G[Grounding DINO] --> M[SAM 2.1] --> C[size and colour checks<br/>spatial rerank] --> B[mask + depth<br/>to 3D box]
  end
  subgraph S1[System 1, 100 Hz]
    W[Workspace gate] --> I[mink IK, 7 DoF] --> F[servos + gravity<br/>feed-forward]
  end
  X -- locate_object --> G
  X -- "pick_at, place_at, move_ee, go_home" --> W
  F --> R[(MuJoCo<br/>head_cam, wrist_cam)]
  R -- RGB-D --> X
  R -. ground truth .-> E[Evaluator only]
```

![Scripted stacking, seed 0](docs/m1_stack.gif)

| Milestone | State |
| --- | --- |
| 1. Scene, cameras, 7-DoF IK, pick and place | done |
| 2. Open-vocabulary 2D to 3D grounding, driving the arm | done |
| 3. VLM operator (`google/gemma-4-E4B-it`) with tool calls | done |
| 4. 3 tasks x 3 conditions ablation | done |

## Run it

```bash
pip install -e ".[dev]"
python scripts/fetch_openarm.py       # OpenArm V1 at a pinned commit, not in the PyPI wheel
python scripts/inspect_openarm.py     # joints, actuators, frames, sample RGB-D images
python scripts/test_ik_primitives.py  # milestone 1 gate on 10 seeds, add --video out.mp4
python scripts/run_m2_gate.py         # milestone 2 gate with a CPU mock detector
pytest

pip install -e ".[neural]"            # Grounding DINO + SAM 2.1, GPU recommended
python scripts/run_m2_gate.py --backend neural --skin-baseline

python scripts/run_benchmark.py --vlm mock --perception mock --out outputs/ci  # 3x3, CPU, no weights
python scripts/run_benchmark.py --vlm local --out outputs/gemma4_e4b           # needs a server, see below
python scripts/render_episodes.py outputs/gemma4_e4b                           # films failed episodes
```

`--vlm local` expects an OpenAI-compatible server at `localhost:8000` (`--base-url` changes that):

```bash
# GPU, about 24 GB, full precision. The template is in the vLLM repository under examples/.
vllm serve google/gemma-4-E4B-it --enable-auto-tool-choice --tool-call-parser gemma4 \
  --reasoning-parser gemma4 --chat-template tool_chat_template_gemma4.jinja
# CPU, 4-bit, what the results below used. Files from google/gemma-4-E4B-it-qat-q4_0-gguf.
llama-server -m gemma-4-E4B_q4_0-it.gguf --mmproj gemma-4-E4B-it-mmproj.gguf --jinja -c 24576 --port 8000
```

`--vlm gemini` and `--vlm openai_compat` use an API model on the same seeds. They need `--model` and `GEMINI_API_KEY` or `OPENAI_API_KEY`. `notebooks/colab_gpu_eval.ipynb` has the GPU version of everything. The benchmark cells in it have not been run yet.

Rendering is headless through EGL (`apt install libegl1 libgl1-mesa-dri` without a GPU). Set `MUJOCO_GL=osmesa` for software rendering without EGL.

## Milestone 1 results

`scripts/test_ik_primitives.py`, 10 random layouts. Each run builds a three-cube tower, so two picks and two places.

| Check | Gate | Measured |
| --- | --- | --- |
| Towers built | 10/10 | 10/10 |
| Robot contact with the table, or with itself | 0 | 0 |
| Offset between stacked cubes | 10 mm | 0.74 mm worst |
| Object centre from `head_cam` RGB-D | 15 mm | 0.85 mm worst (30 views) |
| Object centre from moving `wrist_cam` RGB-D | 15 mm | 0.50 mm worst (74 views) |

These runs use ground-truth poses for the grasps and ground-truth masks for the pixels, on noise-free depth. They show that control and geometry are right. They say nothing about perception, which Milestone 2 tests.

## Milestone 2 results

`scripts/run_m2_gate.py --backend neural`: Grounding DINO base and SAM 2.1 small, 10 random layouts. The scripted operator calls `locate_object`, then `pick_at` or `place_at` with what came back, four times per tower. It never reads a ground-truth pose or mask. Ground truth only scores the result.

| | Clean depth | Noisy depth |
| --- | --- | --- |
| Three-cube towers built | 10/10 | 10/10 |
| Estimates within 15 mm | 40/40 | 40/40 |
| Centre error, median / worst | 0.4 / 0.7 mm | 0.9 / 9.2 mm |
| Grasp yaw error, median / worst | 0.2 / 1.8 deg | 2.1 / 5.6 deg |
| Offset between stacked cubes, worst | 2.8 mm | 3.8 mm |
| Single picks from the fitted box | 30/30 | 30/30 |
| Single picks from one surface pixel | 25/30 | 26/30 |

The scene is easy to see: plain saturated colours, one lighting setup, no clutter on the cubes. The fixes below were made on these same 10 seeds, so this is not a held-out test.

**Which object?** Two red cubes, a green and a yellow one, two trays. Right answers:

| Checks on top of Grounding DINO | Direction words | Colour | Trays | Absent object |
| --- | --- | --- | --- | --- |
| none | 28/32 | 20/20 | 10/20 | 0/10 |
| spatial | 32/32 | 20/20 | 10/20 | 0/10 |
| size + spatial | 32/32 | 20/20 | 11/20 | 0/10 |
| size + colour + spatial | 32/32 | 20/20 | 11/20 | 10/10 |

![Failure cases](docs/m2_cases.jpg)

### Failures found on the way

- **SAM masked a stacked cube together with the one below.** The box fit then saw a 90 mm object and put the centre 22 mm too low, on every tower. Stacking still worked, because placing only needs the top height, so the success rate hid it. The localization error showed it. Mask parts that clearly have another colour are now cut away.
- **Grounding DINO is weak on colour.** "Purple cube" returned a red cube with score 0.66. The colour check rejects that.
- **"White tray" returns the whole table** (score 0.78), and in 9 of 10 layouts the tray itself is not among the candidates. The checks turn a wrong answer into "not found". It is still a miss.
- **All four wrong directions were "in the front".** Left, right and back were right without reranking.
- **Worst noisy estimate, 9.2 mm.** One cube seen square-on has few pixel rows on its side, and with noise its height came out too small.

### From surface to centre

A camera sees skin, not volume. The interior pole of the mask with its median depth gives one robust surface point, 21 mm from the cube's centre here. From this steep camera most of that is height: the point sits on the top face. Grasping there holds only the top few millimetres, and about one in seven cubes slipped out.

`perception/bridge_3d.py` uses the whole visible surface instead. The top face gives x, y and the grasp yaw through its smallest enclosing rectangle. Walking down the visible side gives the height, so a cube on top of another is not assumed to stand on the table.

### Spatial words

The reranker is ported from [open_vocab_grounding](https://github.com/guohere/open_vocab_grounding), with two changes. Positions are compared in the robot base frame, so "left" is the robot's left even in a turned wrist image, and front (towards the robot) and back work. The bonus is relative to the other matching candidates, because two cubes 10 cm apart barely differ in image-normalised position. "Left of the cup" is a relation between objects and is left alone.

### Depth noise

`scene.depth_noise = DepthNoise()` adds stereo-camera noise: sigma = z^2 * subpixel / (f * baseline), about 1.7 mm at 0.75 m, correlated over neighbouring pixels, plus dropout at depth edges. Parameters are typical D435 values, not fitted to a real camera.

## Milestone 4 results

`scripts/run_benchmark.py --vlm local`: 3 tasks x 3 conditions x 10 held-out seeds (100-109), noisy depth, 20 tool calls per episode. Prompts, tools, thresholds and the failure rules were committed in `e70280c` before the first episode and not changed after it.

The model is Google's 4-bit build of Gemma 4 E4B (`google/gemma-4-E4B-it-qat-q4_0-gguf`) in llama.cpp on 4 CPU cores, temperature 0, thinking off. The full-precision model may score differently.

| Condition | counterfactual_sort | two_stage_stack | occluded_retrieval | all |
| --- | --- | --- | --- | --- |
| `open_loop` | 6/10 | 9/10 | 0/10 | 15/30 |
| `closed_loop_head` | 8/10 | 8/10 | 0/10 | 16/30 |
| `closed_loop_dual_cam` | 9/10 | 10/10 | 0/10 | 19/30 |
| reference: scripted planner, both cameras | 10/10 | 10/10 | 0/10 | 20/30 |

The reference row replaces Gemma with a fixed script and keeps the real perception and control. On sorting and stacking the tools are good enough for 20/20, so what is missing there is the VLM's. On the hidden block even a correct plan fails, so that one is perception's.

![Outcomes](docs/m4_outcomes.svg)

| Condition | perception_error | ik_unreachable | grasp_slip | planning_error | max_steps |
| --- | --- | --- | --- | --- | --- |
| `open_loop` | 10 | 1 | 0 | 4 | 0 |
| `closed_loop_head` | 3 | 1 | 0 | 2 | 8 |
| `closed_loop_dual_cam` | 10 | 1 | 0 | 0 | 0 |

| Seconds per call | VLM | Grounding DINO | SAM 2.1 | mask to 3D | motion (computing) | motion (robot, per episode) |
| --- | --- | --- | --- | --- | --- | --- |
| `open_loop` | 13.3 | 11.7 | 2.3 | 0.4 | 1.0 | 12 |
| `closed_loop_head` | 22.2 | 11.7 | 2.2 | 0.4 | 1.1 | 29 |
| `closed_loop_dual_cam` | 38.5 | 11.6 | 2.2 | 0.4 | 1.1 | 25 |

These are CPU times. The VLM share grows with every image in the history: 72%, 80% and 90% of the episode.

![Gemma stacks green on yellow, held-out seed 100, 4x speed](docs/m4_stack.gif)

### What went wrong

The classes above come from fixed rules. Going through all 40 failed episodes by hand gives these causes:

| Cause | Episodes |
| --- | --- |
| "Small blue block" returns the blue tray, so the hand closes inside the tray | 30 |
| Gemma asks for "red cube" and drops "on the left", then takes the wrong cube | 6 |
| Arm in front of `head_cam`: the tray mask includes parts of the arm, the 3D box is 18 cm off | 1 |
| Grasp height 0.02 instead of -0.18, then 14 searches for a cube behind the arm without calling `go_home` | 1 |
| Picks the yellow cube and puts it on the green one | 1 |
| Stacks correctly, then picks up the red cube as well | 1 |

![Failure frames](docs/m4_failures.jpg)

*Top left: tray partly behind the arm. Top right: the hidden block, mistaken for the tray. Bottom left: "red cube" without the side. Bottom right: "blue block" in a scene that has none.*

- **The tray mix-up is the main bottleneck.** Every hidden-block episode fails at its first `locate_object`. The block is a sliver behind the box and the tray is large and blue. The colour check passes, and the size check only rejects things above 20 cm. The answer contains the evidence (0.116 x 0.115 x 0.004 m for a "small block"), and Gemma never questions it.
- **The wrist camera did not earn its place.** Gemma called `locate_object` on it once in 30 episodes. It looked through it 14 times, 11 of them from above the tray, and in 9 of the 10 hidden-block episodes it then wrote that the view confirmed the block. The reference planner does use it and still gets the tray, because the tray is in that view too.
- **So 19 against 15 is weak evidence for the second camera.** Ten seeds per cell cannot separate one or two episodes, and the spatial reranker had nothing to fix. On these seeds, whenever the query named a side, Grounding DINO was right without it.
- **Feedback changes honesty more than success.** Open loop reports success in all 15 failures. With feedback that drops to 3 in `closed_loop_head` and 1 in `closed_loop_dual_cam`. The other failures end in giving up or running out of calls.
- **Retries repeat.** After a miss Gemma mostly picks at the same coordinates again. Seven of the eight `max_steps` episodes are this loop on the hidden block.

### Reading the classes

The rules look at the last fault that was not repaired, which is not always the first cause. In four episodes that matters: the arm occlusion case, one wrong-cube case and one tray mix-up ended as `ik_unreachable`, and the wrong grasp height counts as `grasp_slip` underneath its `max_steps` because the rule compares horizontal distance only. The rules were left as they were for this run.

Every tool call of all 120 episodes is in `results/m4/`. Videos: `scripts/render_episodes.py` films every failed episode with both cameras, the tool log and the ground-truth verdict of each call.

## The operator

The model gets seven tools: `observe`, `locate_object`, `pick_at`, `place_at`, `move_ee`, `go_home` and `done`. `go_home` is a tool because the arm hides the table from `head_cam`, and noticing that is the model's job. Arguments go through Pydantic with unknown fields forbidden. Every problem, from a misspelt argument to an unreachable pose, comes back as `{"success": false, "error": ..., "message": ...}`. The system prompt describes the robot, the frame and the tools. It names no object and no task, and a test checks that.

The conditions differ in what flows back:

| Condition | Sees | After an action |
| --- | --- | --- |
| `open_loop` | first `head_cam` image | nothing, actions are queued and run blind after `done` |
| `closed_loop_head` | `head_cam` | result, gripper state and a new image |
| `closed_loop_dual_cam` | `head_cam`, `wrist_cam`, spatial reranker | the same from both cameras |

**Failure classes.** `eval/metrics.py` compares each tool call with ground truth when it happens. A failed episode gets the class of its last fault that was not repaired later: `perception_error`, `ik_unreachable` or `grasp_slip`. If the tools did what they were asked, it is a `planning_error`. Running out of the 20 calls is `max_steps`, stored with the fault underneath.

## Interview notes

- **Why split System 1 and System 2?** Gemma needs 13 to 38 s per decision here and the servo loop needs 10 ms. Metric accuracy also sits outside the VLM: it copies coordinates from `locate_object` and never estimates them from pixels.
- **Why no fine-tuning?** The question is what a model can do on an arm it has never seen, given good tools. Swapping the VLM is a flag, so two models can be compared on the same seeds.
- **How do you know which part failed?** Three rows of evidence: ground-truth input shows control works (Milestone 1), a scripted planner on real perception shows what the tools allow (20/30), and the VLM on top shows what the VLM loses.
- **Does closing the loop help?** Less than expected. Retries only pay off when the next attempt uses new information. Here the same query on the same view returned the same wrong object.
- **What does a high-confidence detector tell you?** Little about identity. "Blue block" scored 0.87 on the tray. Size, depth and context have to be checked separately.
- **What would break on a real arm?** Hand-eye calibration error, uneven lighting for the colour check, shiny or transparent objects for depth, and friction for the grasp-lag signal. None of these is tested here.

## Frames

Tools and controllers speak the **base frame**: +x from the arm over the table, +y to the robot's left, +z up. The table top is at z = -0.20 m. A pixel becomes a base-frame point in three steps (`env/camera_geometry.py`):

```
p_cv   = depth * K^-1 [u, v, 1]          OpenCV axes: x right, y down, z forward
p_base = T_base_world T_world_gl T_gl_cv p_cv
```

- `T_gl_cv = diag(1, -1, -1)`. MuJoCo cameras look along -z with +y up. Leaving this out moves the green cube of seed 0 by 0.83 m.
- `T_world_gl` is `cam_xpos` and `cam_xmat`, read when the image is taken. For `wrist_cam` it changes with every joint.
- Depth is measured along the optical axis, not along the ray.

## Control

**IK.** Every 10 ms `mink` solves a QP for joint velocities: track the hand pose, stay within joint and velocity limits, and lean weakly towards an elbow-up posture. A hand pose fixes 6 of 7 degrees of freedom, so the elbow can swing with the hand still. With the posture cost at zero, tracing one rectangle ten times left the elbow creeping about 0.2 degrees per lap. With it, every lap ended in the same joint angles, at a cost of 0.006 mm in tracking.

**Plan, then move.** The IK runs on the kinematic model first. Unreachable targets are reported before the arm moves.

**Gravity.** OpenArm's joints are position servos, `tau = kp (ctrl - q) - kv dq`, so they sag under load. At x = 0.33 m that was 18 mm at the hand. Adding `tau_gravity / kp` to the command brings it to 0.25 mm.

**Grasping.** The finger servo is a spring too. While closing, the lag between command and finger grows only when something is in the way. That lag is the contact signal, and holding it constant sets the grip force (25 N). The remaining jaw gap tells a catch (45 mm for a cube) from a miss (0 mm).

**Safety gate.** Targets up to 3 cm outside the workspace are clamped and the result says so. Beyond that they are rejected, because a silent clamp would grasp somewhere nobody asked for.

## Known limits

- Boxes only: the 3D fit assumes an upright box with a visible top face.
- Separating stacked objects needs a colour word in the query and different colours. The colour check knows red, yellow, green, blue, purple, brown and white.
- `wrist_cam` grounding with the networks (`scripts/check_wrist_grounding.py`) is right 24/24 times on an open table (seeds 200-203). Next to the tall box "blue block" returns the blue tray, see the results.
- Top-down grasps need shoulder, elbow and wrist pitch to add up to 180 degrees. That caps the hand at about 0.2 m above the table and 0.40 m from the base axis.
- Joint 6 turns only 45 degrees each way. At negative yaw on the left side of the table the hand can stop up to 14 mm short at hover height. The result reports it. Grasp height is not affected inside the spawn area.
- `head_cam` sits above the arm, so the arm hides the table while it works. `go_home` parks it to the side, and it can do that while holding an object.
- Finger joint range is 0 to 44 mm per finger, so the jaw gap is 0 to 86 mm. `finger_gap_m` is the full gap.

OpenArm V1 is by [Enactic](https://github.com/enactic/openarm_mujoco), Apache-2.0.
