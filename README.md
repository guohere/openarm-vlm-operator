# openarm-vlm-operator

A vision-language model that has never seen this robot operates an OpenArm V1 in MuJoCo through a small set of tools. The model (System 2) decides what to do. A differential-IK controller (System 1) does the moving.

![Scripted stacking, seed 0](docs/m1_stack.gif)

| Milestone | State |
| --- | --- |
| 1. Scene, cameras, 7-DoF IK, pick and place | done |
| 2. Open-vocabulary 2D to 3D grounding, driving the arm | done |
| 3. VLM operator (`google/gemma-4-E4B-it`) with tool calls | not started |
| 4. 3 tasks x 3 conditions ablation | not started |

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
```

`notebooks/colab_gpu_eval.ipynb` runs the neural gate on Colab.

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
- The networks were tested on `head_cam` only. `wrist_cam` grounding is tested with the mock.
- Top-down grasps need shoulder, elbow and wrist pitch to add up to 180 degrees. That caps the hand at about 0.2 m above the table and 0.40 m from the base axis.
- Joint 6 turns only 45 degrees each way. At negative yaw on the left side of the table the hand can stop up to 14 mm short at hover height. The result reports it. Grasp height is not affected inside the spawn area.
- `head_cam` sits above the arm, so the arm hides the table while it works. `go_home` parks it to the side, and it can do that while holding an object.
- Finger joint range is 0 to 44 mm per finger, so the jaw gap is 0 to 86 mm. `finger_gap_m` is the full gap.

OpenArm V1 is by [Enactic](https://github.com/enactic/openarm_mujoco), Apache-2.0.
