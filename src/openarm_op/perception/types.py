"""Data passed between the detector, the segmenter, the 3D bridge and the operator."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Pixel box [x1, y1, x2, y2]."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    def clip(self, width: int, height: int) -> "BoundingBox":
        x1, x2 = np.clip([self.x1, self.x2], 0, width)
        y1, y2 = np.clip([self.y1, self.y2], 0, height)
        return BoundingBox(float(x1), float(y1), float(x2), float(y2))

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass(frozen=True)
class Detection:
    box: BoundingBox
    score: float  # used for ranking, may include a spatial bonus
    label: str
    raw_score: float  # from the detector alone


@dataclass
class GroundedObject3D:
    """What ``locate_object`` reports. Base frame, metres and degrees.

    Plain numbers only, so any operator backend can read it. ``xyz_base_m`` is the
    estimated centre of the object's volume, ready for ``pick_at``. To stack a held
    object of height h on this one, place it at ``top_z_m + h / 2``.
    """

    query: str
    camera: str
    found: bool
    message: str = ""
    xyz_base_m: list[float] | None = None
    yaw_deg: float | None = None  # grasp yaw: jaws close across the narrow side
    approx_width_m: float | None = None  # extent between the jaws at that yaw
    size_m: list[float] | None = None  # [along the fingers, between the jaws, height]
    top_z_m: float | None = None
    confidence: float = 0.0
    partly_hidden: bool = False  # something nearer to the camera covers part of it
    num_candidates: int = 0
    # Kept for overlays and evaluation, never sent to the operator.
    box: BoundingBox | None = field(default=None, repr=False)
    mask: np.ndarray | None = field(default=None, repr=False)
    skin_xyz: np.ndarray | None = field(default=None, repr=False)
    timings_ms: dict[str, float] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict:
        """JSON-ready tool result."""
        hidden = {"box", "mask", "skin_xyz", "timings_ms"}
        out = {k: v for k, v in self.__dict__.items() if k not in hidden and v is not None}
        out["confidence"] = round(self.confidence, 3)
        return out
