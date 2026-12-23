# openarm-vlm-operator

A vision-language model that has never seen this robot operates an OpenArm V1 in MuJoCo through a small set of tools. The model (System 2) decides what to do. A differential-IK controller (System 1) does the moving.

![Scripted stacking, seed 0](docs/m1_stack.gif)

| Milestone | State |
| --- | --- |
| 1. Scene, cameras, 7-DoF IK, pick and place | done |
| 2. Open-vocabulary 2D to 3D grounding | not started |
| 3. VLM operator (`google/gemma-4-E4B-it`) with tool calls | not started |
| 4. 3 tasks x 3 conditions ablation | not started |

## Run it

```bash
pip install -e ".[dev]"
python scripts/fetch_openarm.py       # OpenArm V1 at a pinned commit, not in the PyPI wheel
python scripts/inspect_openarm.py     # joints, actuators, frames, sample RGB-D images
python scripts/test_ik_primitives.py  # milestone 1 gate on 10 seeds, add --video out.mp4
pytest
```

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

These runs use ground-truth poses for the grasps and ground-truth masks for the pixels, on noise-free depth. They show that control and geometry are right. They say nothing yet about perception, which is Milestone 2.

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

- Top-down grasps need shoulder, elbow and wrist pitch to add up to 180 degrees. That caps the hand at about 0.2 m above the table and 0.40 m from the base axis.
- Joint 6 turns only 45 degrees each way. At negative yaw on the left side of the table the hand can stop up to 14 mm short at hover height. The result reports it. Grasp height is not affected inside the spawn area.
- `head_cam` sits above the arm, so the arm hides the table while it works. `go_home` parks it to the side, and it can do that while holding an object.
- Finger joint range is 0 to 44 mm per finger, so the jaw gap is 0 to 86 mm. `finger_gap_m` is the full gap.

OpenArm V1 is by [Enactic](https://github.com/enactic/openarm_mujoco), Apache-2.0.
