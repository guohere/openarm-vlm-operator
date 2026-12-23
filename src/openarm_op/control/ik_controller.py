"""Differential IK for the 7-DoF OpenArm, solved as a QP with mink.

At each 10 ms tick mink solves for joint velocities v:

    min_v  || J(q) v dt - e(q) ||^2_W  +  posture_cost * || q + v dt - q_ready ||^2
    s.t.   joint position limits, joint velocity limits

A 6-DoF hand pose leaves the 7-DoF arm one free direction (the elbow can swing
while the hand stays still). J alone says nothing about it, so without the posture
term the elbow creeps a little on every lap of a repeated hand path. This is a
soft weighting rather than a strict nullspace projection: the posture term costs a
little tracking accuracy, which is why its weight is ~1000x below the hand's.

The controller owns its own arm-only model in the base frame, as on a real robot.
It never sees the simulated scene.
"""

from __future__ import annotations

from dataclasses import dataclass

import mink
import mujoco
import numpy as np

from ..env.openarm_scene import (
    ARM_ACTUATORS,
    ARM_JOINTS,
    FINGER_GEOMS,
    TCP_BODY,
    load_arm_spec,
)

# Hand axes in the base frame for a top-down grasp at yaw 0: approach (hand z) points
# down, the jaws open along base y.
R_TOP_DOWN = np.diag([-1.0, 1.0, -1.0])


def top_down_rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R_TOP_DOWN


def yaw_of(R: np.ndarray) -> float:
    """Yaw of a (near) top-down hand rotation."""
    Rz = R @ R_TOP_DOWN.T
    return float(np.arctan2(Rz[1, 0], Rz[0, 0]))


def min_jerk(s: np.ndarray) -> np.ndarray:
    """0..1 with zero velocity and acceleration at both ends. Peak speed is 1.875."""
    return s**3 * (10 - 15 * s + 6 * s**2)


@dataclass
class Plan:
    q: np.ndarray  # (T, 7) joint references, one per control tick
    position_residual: float  # m, at the last tick
    angle_residual: float  # rad
    limit_margin: float  # smallest distance to a joint stop over the plan, rad


class IKController:
    def __init__(self, cfg: dict):
        self.cfg = cfg["ik"]
        self.motion = cfg["motion"]
        self.dt = self.motion["control_dt"]
        self.q_ready = np.array(cfg["arm"]["q_ready"], float)

        self.model = load_arm_spec().compile()
        m = self.model
        self.qadr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.limits = np.array([m.joint(j).range for j in ARM_JOINTS])
        self.data = mujoco.MjData(m)
        self._tcp = m.body(TCP_BODY).id

        act = [m.actuator(a).id for a in ARM_ACTUATORS]
        self.kp = m.actuator_gainprm[act, 0]
        self._kd = -m.actuator_biasprm[act, 2] + m.dof_damping[self.vadr].ravel()
        self._ctrl_range = m.actuator_ctrlrange[act]

        self.configuration = mink.Configuration(m)
        self.frame_task = mink.FrameTask(
            TCP_BODY,
            "body",
            position_cost=self.cfg["position_cost"],
            orientation_cost=self.cfg["orientation_cost"],
            lm_damping=self.cfg["lm_damping"],  # extra damping while the error is large
        )
        self.posture_task = mink.PostureTask(m, cost=self.cfg["posture_cost"])
        self.posture_task.set_target(self._full(self.q_ready))
        self._limits = [
            mink.ConfigurationLimit(m, min_distance_from_limits=self.cfg["limit_margin"]),
            mink.VelocityLimit(m, dict(zip(ARM_JOINTS, self.cfg["joint_velocity_limit"]))),
        ]
        self.gap_at_zero, self.fingertip_below_tcp = self._finger_geometry()

    def _full(self, q_arm: np.ndarray) -> np.ndarray:
        q = np.zeros(self.model.nq)
        q[self.qadr] = q_arm
        return q

    # ---- kinematics ------------------------------------------------------------

    def fk(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TCP (position, rotation) in the base frame."""
        self.data.qpos[:] = self._full(q_arm)
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[self._tcp].copy(), self.data.xmat[self._tcp].reshape(3, 3).copy()

    def _finger_geometry(self) -> tuple[float, float]:
        """Jaw gap at finger joint 0, and how far the fingertips reach past the TCP."""
        m, d = self.model, self.data
        d.qpos[:] = 0
        mujoco.mj_kinematics(m, d)
        R, p = d.xmat[self._tcp].reshape(3, 3), d.xpos[self._tcp]
        verts = []
        for name in FINGER_GEOMS:
            g = m.geom(name).id
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            v = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
            verts.append((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - p) @ R)
        right, left = verts
        return float(left[:, 1].min() - right[:, 1].max()), float(left[:, 2].max())

    # ---- planning --------------------------------------------------------------

    def plan_cartesian(
        self, q_start: np.ndarray, xyz, R: np.ndarray, linear_speed: float | None = None
    ) -> Plan:
        """Straight-line TCP motion, rolled out kinematically before anything moves."""
        speed = linear_speed or self.motion["linear_speed"]
        p0, R0 = self.fk(q_start)
        xyz = np.asarray(xyz, float)
        rot0, rot1 = mink.SO3.from_matrix(R0), mink.SO3.from_matrix(R)
        dw = (rot0.inverse() @ rot1).log()
        duration = 1.875 * max(
            np.linalg.norm(xyz - p0) / speed,
            np.linalg.norm(dw) / np.radians(self.motion["angular_speed_deg"]),
        )
        n = max(1, int(np.ceil(duration / self.dt)))
        blend = min_jerk(np.arange(1, n + 1) / n)

        self.configuration.update(self._full(q_start))
        path = []
        for s in blend:
            target = mink.SE3.from_rotation_and_translation(
                rot0 @ mink.SO3.exp(s * dw), p0 + s * (xyz - p0)
            )
            path.append(self._ik_tick(target))
        # Let the solver converge on the final pose. Stop early once it is close enough.
        target = mink.SE3.from_rotation_and_translation(rot1, xyz)
        for _ in range(100):
            pos_err, ang_err = self._residual(path[-1], xyz, R)
            if pos_err < self.cfg["planned_tol"] and ang_err < np.radians(1.0):
                break
            path.append(self._ik_tick(target))
        pos_err, ang_err = self._residual(path[-1], xyz, R)
        q = np.array(path)
        return Plan(q, pos_err, ang_err, self.limit_margin(q))

    def plan_joint(self, q_start: np.ndarray, q_goal: np.ndarray) -> Plan:
        """Joint-space move, used between home and ready."""
        q_start, q_goal = np.asarray(q_start, float), np.asarray(q_goal, float)
        duration = 1.875 * np.abs(q_goal - q_start).max() / self.motion["joint_speed"]
        n = max(1, int(np.ceil(duration / self.dt)))
        blend = min_jerk(np.arange(1, n + 1) / n)[:, None]
        q = q_start + blend * (q_goal - q_start)
        return Plan(q, 0.0, 0.0, self.limit_margin(q))

    def reachable(self, plan: Plan) -> bool:
        return plan.position_residual <= self.cfg[
            "reject_residual"
        ] and plan.angle_residual <= np.radians(self.cfg["reject_angle_deg"])

    def limit_margin(self, q: np.ndarray) -> float:
        return float(np.minimum(q - self.limits[:, 0], self.limits[:, 1] - q).min())

    def _ik_tick(self, target: mink.SE3) -> np.ndarray:
        self.frame_task.set_target(target)
        v = mink.solve_ik(
            self.configuration,
            [self.frame_task, self.posture_task],
            self.dt,
            solver="daqp",
            damping=self.cfg["damping"],
            limits=self._limits,
        )
        self.configuration.integrate_inplace(v, self.dt)
        return self.configuration.q[self.qadr].copy()

    def _residual(self, q, xyz, R) -> tuple[float, float]:
        p, R_now = self.fk(q)
        cos = np.clip((np.trace(R @ R_now.T) - 1) / 2, -1, 1)
        return float(np.linalg.norm(xyz - p)), float(np.arccos(cos))

    # ---- joint servo -------------------------------------------------------------

    def servo_command(self, q_ref: np.ndarray, dq_ref: np.ndarray) -> np.ndarray:
        """Position command that tracks q_ref with gravity and velocity feedforward.

        OpenArm's position servo gives tau = kp (ctrl - q) - kv dq. On its own it sags
        under gravity by tau_g / kp, about 2 cm at the hand with the arm stretched out. Adding tau_ff / kp to
        the command cancels that, the same as the feedforward torque input on the motors.
        """
        d = self.data
        d.qpos[:] = self._full(q_ref)
        d.qvel[:] = 0
        d.qvel[self.vadr] = dq_ref
        mujoco.mj_fwdPosition(self.model, d)
        mujoco.mj_fwdVelocity(self.model, d)
        tau_ff = d.qfrc_bias[self.vadr] + self._kd * dq_ref
        return np.clip(q_ref + tau_ff / self.kp, *self._ctrl_range.T)
