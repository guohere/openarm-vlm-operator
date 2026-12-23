"""Workspace checks that run before any motion is planned."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SafetyVerdict:
    ok: bool
    xyz: np.ndarray  # target to use, possibly clamped
    message: str = ""


class SafetyGate:
    """Clamps small violations and rejects large ones.

    Silently clamping a target that is far outside would make the arm grasp at a
    place nobody asked for, so beyond ``max_clamp`` the caller gets an error.
    """

    def __init__(self, workspace: dict, table_z: float, fingertip_below_tcp: float):
        self.lo = np.array(
            [
                workspace["x"][0],
                workspace["y"][0],
                table_z + fingertip_below_tcp + workspace["table_clearance"],
            ]
        )
        self.hi = np.array([workspace["x"][1], workspace["y"][1], workspace["z_max"]])
        self.radius_max = workspace["radius_max"]
        self.max_clamp = workspace["max_clamp"]

    def check(self, xyz) -> SafetyVerdict:
        xyz = np.asarray(xyz, float)
        if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
            return SafetyVerdict(False, xyz, "target must be three finite numbers")
        safe = np.clip(xyz, self.lo, self.hi)
        radius = np.hypot(*safe[:2])
        if radius > self.radius_max:
            safe[:2] *= self.radius_max / radius
        moved = float(np.linalg.norm(safe - xyz))
        if moved > self.max_clamp:
            return SafetyVerdict(
                False,
                xyz,
                f"target {_fmt(xyz)} is outside the workspace: x {_rng(self, 0)}, "
                f"y {_rng(self, 1)}, z {_rng(self, 2)}, "
                f"horizontal reach <= {self.radius_max:.2f} m",
            )
        if moved > 1e-6:
            return SafetyVerdict(True, safe, f"target clamped to {_fmt(safe)}")
        return SafetyVerdict(True, safe)


def _fmt(p) -> str:
    return "(" + ", ".join(f"{v:.3f}" for v in p) + ")"


def _rng(gate: SafetyGate, i: int) -> str:
    return f"[{gate.lo[i]:.3f}, {gate.hi[i]:.3f}]"
