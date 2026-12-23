"""Oracle perception: ground-truth masks behind the normal detector interface.

For the oracle-perception ablation and for tests. It lives here and not in
``perception`` so that the real pipeline cannot reach simulator state by accident.
"""

from __future__ import annotations

from ..env.openarm_scene import OBJECTS, OpenArmScene
from ..perception.grounding import color_word
from ..perception.types import BoundingBox, Detection


class OracleBackend:
    """Detector and segmenter in one. Depth still comes from the camera frame."""

    def __init__(self, scene: OpenArmScene):
        self.scene = scene
        self._masks: dict[BoundingBox, object] = {}

    def detect(self, frame, query: str, threshold: float) -> list[Detection]:
        color = color_word(query)
        out = []
        for name in OBJECTS:
            if (name == "tall_box") != ("box" in query) or (color or "") not in name + " brown":
                continue
            mask = self.scene.gt_mask(name, frame.name)
            if mask.any():
                rows, cols = mask.any(1).nonzero()[0], mask.any(0).nonzero()[0]
                box = BoundingBox(cols[0], rows[0], cols[-1] + 1, rows[-1] + 1)
                self._masks[box] = mask
                out.append(Detection(box, 1.0, name, 1.0))
        return out

    def segment(self, frame, boxes):
        return [self._masks[b] for b in boxes]
