"""Motion primitives: the System-1 actions the VLM will call as tools.

Every primitive plans its whole motion first and only then moves, so a target that
cannot be reached returns an error with the arm still where it was. Nothing here reads
object poses: the inputs are target coordinates, joint encoders and finger width.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from ..env.openarm_scene import OpenArmScene
from .ik_controller import IKController, Plan, top_down_rotation, yaw_of
from .safety import SafetyGate


@dataclass
class ActionResult:
    success: bool
    message: str
    ee_xyz: list[float]
    ee_yaw_deg: float
    finger_gap_m: float
    object_grasped: bool
    error: str | None = None  # "out_of_workspace" | "ik_unreachable" | "grasp_missed" | ...

    def to_dict(self) -> dict:
        return asdict(self)


class Unreachable(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Primitives:
    def __init__(self, scene: OpenArmScene, on_tick: Callable[[], None] | None = None):
        self.scene = scene
        self.cfg = scene.cfg
        self.ik = IKController(self.cfg)
        self.gate = SafetyGate(
            self.cfg["workspace"], scene.table_z, self.ik.fingertip_below_tcp
        )
        self.on_tick = on_tick  # called once per control tick, for recording
        self.q_home = np.array(self.cfg["arm"]["q_home"], float)
        self.q_ready = self.ik.q_ready
        self._substeps = round(self.ik.dt / scene.model.opt.timestep)
        self.transit_z = scene.table_z + self.cfg["motion"]["transit_height"]
        self.reset()

    def reset(self) -> None:
        self.scene.reset(self.q_home)
        self._q_ref = self.q_home.copy()
        self._finger_ctrl = self.cfg["gripper"]["open_q"]
        self._hold(0.2)

    # ---- state -----------------------------------------------------------------

    @property
    def finger_gap(self) -> float:
        """Distance between the jaw pads, from the finger encoders."""
        return max(0.0, float(self.scene.q_fingers.sum()) + self.ik.gap_at_zero)

    @property
    def holding(self) -> bool:
        closed = self._finger_ctrl < self.cfg["gripper"]["open_q"] - 1e-6
        return closed and self.finger_gap > self.cfg["gripper"]["grasped_min_gap"]

    def ee_pose(self) -> tuple[np.ndarray, float]:
        p, R = self.ik.fk(self.scene.q_arm)
        return p, yaw_of(R)

    def _result(self, success: bool, message: str, error: str | None = None) -> ActionResult:
        p, yaw = self.ee_pose()
        return ActionResult(
            success,
            message,
            [round(float(v), 4) for v in p],
            round(float(np.degrees(yaw)), 1),
            round(self.finger_gap, 4),
            self.holding,
            error,
        )

    # ---- actions ---------------------------------------------------------------

    def move_ee(self, x: float, y: float, z: float, yaw_deg: float = 0.0) -> ActionResult:
        """Top-down TCP move. Lateral travel happens at transit height."""
        try:
            xyz, note = self._checked((x, y, z))
            plans = self._plan(yaw_deg, [(xyz, None)])
            self._run(plans)
        except Unreachable as e:
            return self._result(False, str(e), e.code)
        short = plans[-1].position_residual
        if short > self.ik.cfg["planned_tol"]:
            shortfall = f"stopped {short * 1000:.0f} mm short, wrist at a joint limit"
            note = f"{note}; {shortfall}" if note else shortfall
        return self._result(True, _join("reached target", note))

    def pick_at(self, x: float, y: float, z: float, yaw_deg: float = 0.0) -> ActionResult:
        """Grasp at (x, y, z), the object centre. The jaws open along base y at yaw 0."""
        if self.holding:
            return self._result(False, "already holding an object, place it first", "gripper_full")
        try:
            xyz, note = self._checked((x, y, z))
            above = self._above(xyz)
            down = self.cfg["motion"]["descend_speed"]
            approach = self._plan(yaw_deg, [(above, None), (xyz, down)], lift_after=True)
        except Unreachable as e:
            return self._result(False, str(e), e.code)
        self._drive_fingers_open()
        self._run(approach)
        self._close()
        caught = self.holding
        self._lift()
        if not caught:
            return self._result(
                False, _join("fingers closed on nothing, no object here", note), "grasp_missed"
            )
        if not self.holding:
            return self._result(False, "object slipped out during the lift", "grasp_slip")
        return self._result(True, _join("object grasped and lifted", note))

    def place_at(self, x: float, y: float, z: float, yaw_deg: float = 0.0) -> ActionResult:
        """Release so that the held object's centre is at (x, y, z)."""
        if not self.holding:
            return self._result(False, "nothing in the gripper to place", "gripper_empty")
        try:
            xyz, note = self._checked((x, y, z))
            above = self._above(xyz)
            down = self.cfg["motion"]["descend_speed"]
            approach = self._plan(yaw_deg, [(above, None), (xyz, down)], lift_after=True)
        except Unreachable as e:
            return self._result(False, str(e), e.code)
        self._run(approach)
        if not self.holding:
            self._lift()
            return self._result(False, "object was lost before release", "grasp_slip")
        self._drive_fingers_open()
        self._lift()
        return self._result(True, _join("object released", note))

    def set_gripper(self, command: str) -> ActionResult:
        if command == "open":
            self._drive_fingers_open()
            return self._result(True, "gripper open")
        if command == "close":
            self._close()
            return self._result(True, "holding an object" if self.holding else "closed, empty")
        return self._result(False, f"unknown gripper command {command!r}", "bad_argument")

    def go_home(self) -> ActionResult:
        """Park beside the table, out of head_cam's view. Keeps hold of any object."""
        if np.abs(self._q_ref - self.q_home).max() > 1e-6:
            try:
                p, yaw = self.ee_pose()
                up = np.array([p[0], p[1], self.transit_z])
                if p[2] < self.transit_z - 0.005:
                    self._run([self._segment(self._q_ref, up, yaw, None)])
            except Unreachable as e:
                return self._result(False, str(e), e.code)
            self._run([self.ik.plan_joint(self._q_ref, self.q_ready)])
            self._run([self.ik.plan_joint(self._q_ref, self.q_home)])
        return self._result(True, "at home")

    # ---- planning --------------------------------------------------------------

    def _checked(self, xyz) -> tuple[np.ndarray, str]:
        verdict = self.gate.check(xyz)
        if not verdict.ok:
            raise Unreachable("out_of_workspace", verdict.message)
        return verdict.xyz, verdict.message

    def _above(self, xyz: np.ndarray) -> np.ndarray:
        z = min(xyz[2] + self.cfg["motion"]["pregrasp_height"], self.gate.hi[2])
        return np.array([xyz[0], xyz[1], max(z, xyz[2])])

    def _segment(self, q, xyz, yaw, speed) -> Plan:
        plan = self.ik.plan_cartesian(q, xyz, top_down_rotation(yaw), speed)
        if not self.ik.reachable(plan):
            raise Unreachable(
                "ik_unreachable",
                f"arm cannot reach ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}) at yaw "
                f"{np.degrees(yaw):.0f} deg: best pose is {plan.position_residual * 100:.1f} cm "
                f"and {np.degrees(plan.angle_residual):.0f} deg off",
            )
        return plan

    def _plan(self, yaw_deg: float, waypoints, lift_after: bool = False) -> list[Plan]:
        """Plan up, across at transit height, then through the waypoints.

        A parallel jaw looks the same after half a turn, so yaw and yaw + 180 are the
        same grasp but very different wrist postures. Both are planned and the one that
        stays further from the joint stops wins.
        """
        if not np.isfinite(yaw_deg):
            raise Unreachable("bad_argument", "yaw_deg must be a finite number")
        yaw = (np.radians(yaw_deg) + np.pi) % (2 * np.pi) - np.pi
        candidates, first_error = [], None
        for alias in (yaw, yaw - np.pi if yaw > 0 else yaw + np.pi):
            try:
                candidates.append(self._plan_one(alias, waypoints, lift_after))
            except Unreachable as e:
                first_error = first_error or e
        if not candidates:
            raise first_error
        return max(candidates, key=lambda plans: min(p.limit_margin for p in plans))

    def _plan_one(self, yaw: float, waypoints, lift_after: bool) -> list[Plan]:
        plans: list[Plan] = []
        q = self._q_ref
        if np.allclose(q, self.q_home):
            plans.append(self.ik.plan_joint(q, self.q_ready))
            q = plans[-1].q[-1]
        p, R = self.ik.fk(q)
        first = waypoints[0][0]
        if np.linalg.norm(first[:2] - p[:2]) > 0.02:
            if p[2] < self.transit_z - 0.005:
                up = np.array([p[0], p[1], self.transit_z])
                plans.append(self._segment(q, up, yaw_of(R), None))
                q = plans[-1].q[-1]
            across = np.array([first[0], first[1], max(self.transit_z, first[2])])
            plans.append(self._segment(q, across, yaw, None))
            q = plans[-1].q[-1]
        for xyz, speed in waypoints:
            plans.append(self._segment(q, xyz, yaw, speed))
            q = plans[-1].q[-1]
        if lift_after:  # make sure the way back up exists before going down
            xyz = waypoints[-1][0]
            self._segment(q, np.array([xyz[0], xyz[1], self.transit_z]), yaw, None)
        return plans

    # ---- execution -------------------------------------------------------------

    def _run(self, plans: list[Plan]) -> None:
        for plan in plans:
            for q in plan.q:
                self._tick(q)
        self._settle()

    def _tick(self, q_next: np.ndarray) -> None:
        dq = (q_next - self._q_ref) / self.ik.dt
        ctrl_from = self.ik.servo_command(self._q_ref, dq)
        ctrl_to = self.ik.servo_command(q_next, dq)
        d = self.scene.data
        for i in range(1, self._substeps + 1):
            a = i / self._substeps
            d.ctrl[self.scene.arm_act] = (1 - a) * ctrl_from + a * ctrl_to
            d.ctrl[self.scene.finger_act] = self._finger_ctrl
            self.scene.step()
        self._q_ref = q_next.copy()
        if self.on_tick:
            self.on_tick()

    def _hold(self, seconds: float) -> None:
        for _ in range(round(seconds / self.ik.dt)):
            self._tick(self._q_ref)

    def _settle(self, timeout: float = 0.5) -> None:
        for _ in range(round(timeout / self.ik.dt)):
            self._tick(self._q_ref)
            if np.abs(self.scene.data.qvel[self.scene.arm_vadr]).max() < 0.01:
                return

    def _lift(self) -> None:
        """Straight up to transit height at the current yaw."""
        p, R = self.ik.fk(self._q_ref)
        if p[2] < self.transit_z:
            target = np.array([p[0], p[1], self.transit_z])
            self._run([self.ik.plan_cartesian(self._q_ref, target, R)])

    def _drive_fingers_open(self) -> None:
        g = self.cfg["gripper"]
        while self._finger_ctrl < g["open_q"]:
            self._finger_ctrl = min(g["open_q"], self._finger_ctrl + g["close_speed"] * self.ik.dt)
            self._tick(self._q_ref)
        self._hold(0.1)

    def _close(self) -> None:
        """Close until the fingers stall, then hold with a bounded force.

        The finger servo is a spring: force = kp * (q - ctrl). Ramping ctrl down makes
        the lag grow only once something blocks the fingers, so the lag is the contact
        signal and freezing ctrl at that lag sets the grip force.
        """
        g = self.cfg["gripper"]
        m, act = self.scene.model, self.scene.finger_act
        lag = g["grip_force"] / m.actuator_gainprm[act, 0]
        ctrl_min = max(m.actuator_ctrlrange[act, 0], -lag)
        while self._finger_ctrl > ctrl_min:
            self._finger_ctrl = max(ctrl_min, self._finger_ctrl - g["close_speed"] * self.ik.dt)
            self._tick(self._q_ref)
            q = self.scene.q_fingers.mean()
            speed = np.abs(self.scene.data.qvel[self.scene.finger_vadr]).max()
            if q - self._finger_ctrl > lag and speed < 0.005:
                self._finger_ctrl = q - lag
                break
        self._hold(0.2)


def _join(message: str, note: str) -> str:
    return f"{message} ({note})" if note else message
