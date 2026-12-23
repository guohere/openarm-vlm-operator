"""Print the OpenArm V1 joints, actuators, frames and gripper geometry, save RGB-D PNGs."""

import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np

import openarm_op  # noqa: F401  (sets MUJOCO_GL, must come before mujoco)
import mujoco

from openarm_op.control.ik_controller import IKController
from openarm_op.control.primitives import Primitives
from openarm_op.env.openarm_scene import OpenArmScene, load_arm_spec, load_config
from openarm_op.env.tasks import spawn


def print_arm() -> None:
    spec = load_arm_spec()
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    print(f"OpenArm V1 single arm: nq={m.nq} nv={m.nv} nu={m.nu} mass={m.body_mass.sum():.2f} kg\n")
    print(f"{'joint':24}{'type':8}{'axis':14}{'range':22}{'home':>8}")
    for i in range(m.njnt):
        j = m.joint(i)
        hinge = j.type[0] == mujoco.mjtJoint.mjJNT_HINGE
        lo, hi = np.degrees(j.range) if hinge else j.range * 1000
        q = np.degrees(d.qpos[j.qposadr[0]]) if hinge else d.qpos[j.qposadr[0]] * 1000
        unit = "deg" if hinge else "mm"
        axis = " ".join(f"{a:.0f}" for a in j.axis)
        kind = "hinge" if hinge else "slide"
        print(f"{j.name:24}{kind:8}{axis:14}{f'[{lo:.1f}, {hi:.1f}] {unit}':22}{q:8.1f}")
    print(f"\n{'actuator':14}{'drives':24}{'kp':>7}{'kv':>7}  {'ctrlrange':20}{'forcerange'}")
    for i in range(m.nu):
        a = m.actuator(i)
        lo, hi = a.ctrlrange
        fr = f"+-{a.forcerange[1]:g} {'N' if 'finger' in a.name else 'Nm'}"
        print(
            f"{a.name:14}{m.joint(a.trnid[0]).name:24}{a.gainprm[0]:7g}{-a.biasprm[2]:7g}  "
            f"{f'[{lo:.3f}, {hi:.3f}]':20}{fr}"
        )
    print("\nframes at the home keyframe (base frame, m)")
    for name in ["openarm_link0", "openarm_link7", "openarm_hand", "openarm_hand_tcp"]:
        print(f"  {name:20}{np.round(d.body(name).xpos, 4)}")
    ik = IKController(load_config())
    print("\ngripper, measured from the finger collision meshes")
    print(f"  jaw gap = q1 + q2 {ik.gap_at_zero * 1000:+.1f} mm, so fully open is "
          f"{(0.088 + ik.gap_at_zero) * 1000:.1f} mm")
    print(f"  fingertips reach {ik.fingertip_below_tcp * 1000:.1f} mm past the TCP")


def save_images(out: Path) -> None:
    scene = OpenArmScene()
    robot = Primitives(scene)
    spawn(scene, ["yellow_cube", "green_cube", "red_cube_1"], seed=0)
    out.mkdir(parents=True, exist_ok=True)
    for camera in ("head", "wrist"):
        if camera == "wrist":
            robot.move_ee(0.24, 0.0, scene.table_z + 0.20)
        f = scene.capture(camera)
        near, far = np.percentile(f.depth, [1, 90])
        gray = (255 * (1 - np.clip((f.depth - near) / (far - near), 0, 1))).astype(np.uint8)
        iio.imwrite(out / f"{camera}_rgb.png", f.rgb)
        iio.imwrite(out / f"{camera}_depth.png", gray)
        print(f"\n{camera}_cam: fx=fy={f.K.fx:.1f} cx={f.K.cx} cy={f.K.cy}, T_base_cv =")
        print(np.array2string(f.T_base_cv, precision=4, suppress_small=True))
    print(f"\nimages in {out}")
    scene.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/inspect"))
    args = parser.parse_args()
    print_arm()
    save_images(args.out)
