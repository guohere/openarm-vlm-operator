"""Text query -> 2D detection -> mask -> 3D object.

``Grounder`` runs the pipeline on any detector and segmenter with the two interfaces
below. The neural backends load lazily, so nothing here needs torch until they are used.
"""

from __future__ import annotations

import re
import time
from typing import Protocol

import numpy as np
from scipy import ndimage

from ..env.openarm_scene import CameraFrame
from .bridge_3d import NoGeometry, fit_box, hidden_fraction, mask_points, skin_point
from .spatial import parse_spatial_cues, spatial_rerank, strip_spatial_cues
from .types import BoundingBox, Detection, GroundedObject3D


class Detector(Protocol):
    def detect(self, frame: CameraFrame, query: str, threshold: float) -> list[Detection]: ...


class Segmenter(Protocol):
    def segment(self, frame: CameraFrame, boxes: list[BoundingBox]) -> list[np.ndarray]: ...


# ---- neural backends -----------------------------------------------------------------


def _device(device: str | None) -> str:
    import torch

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


class GroundingDINODetector:
    def __init__(
        self, model_id: str = "IDEA-Research/grounding-dino-base", device: str | None = None
    ):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = _device(device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self.model = model.to(self.device).eval()

    def detect(self, frame: CameraFrame, query: str, threshold: float) -> list[Detection]:
        import torch
        from PIL import Image

        height, width = frame.rgb.shape[:2]
        text = query.strip().lower().rstrip(".") + "."  # the prompt format DINO expects
        inputs = self.processor(images=Image.fromarray(frame.rgb), text=text, return_tensors="pt")
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=threshold,
            text_threshold=threshold,
            target_sizes=[(height, width)],
        )[0]
        labels = result.get("text_labels") or [query] * len(result["scores"])
        found = [
            Detection(BoundingBox(*box).clip(width, height), float(score), str(label), float(score))
            for box, score, label in zip(
                result["boxes"].cpu().tolist(), result["scores"].cpu().tolist(), labels
            )
        ]
        return sorted(found, key=lambda d: -d.score)


class SAM2Segmenter:
    def __init__(self, model_id: str = "facebook/sam2.1-hiera-small", device: str | None = None):
        from transformers import Sam2Model, Sam2Processor

        self.device = _device(device)
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(self.device).eval()

    def segment(self, frame: CameraFrame, boxes: list[BoundingBox]) -> list[np.ndarray]:
        import torch
        from PIL import Image

        if not boxes:
            return []
        inputs = self.processor(
            images=Image.fromarray(frame.rgb),
            input_boxes=[[b.as_list() for b in boxes]],
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs, multimask_output=True)
        masks = self.processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"].cpu()
        )[0].numpy()
        best = outputs.iou_scores[0].cpu().numpy().argmax(axis=1)
        return [masks[i, k] > 0 for i, k in enumerate(best)]


# ---- colour --------------------------------------------------------------------------

# Hue ranges in degrees. All of them also need a saturated, not too dark pixel.
_HUES = {
    "red": (345, 15),
    "yellow": (40, 65),
    "green": (100, 165),
    "blue": (200, 250),
    "purple": (260, 320),
}
COLORS = (*_HUES, "brown", "white")


def color_word(query: str) -> str | None:
    """The one known colour named in the query. Two colours are left to the detector."""
    found = {w for w in re.findall(r"[a-z]+", query.lower()) if w in COLORS}
    return found.pop() if len(found) == 1 else None


def color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    c = rgb.astype(np.float32) / 255
    high, low = c.max(axis=-1), c.min(axis=-1)
    chroma = high - low
    sat = chroma / np.maximum(high, 1e-6)
    r, g, b = np.moveaxis(c, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        hue = np.select(
            [high == r, high == g], [(g - b) / chroma % 6, (b - r) / chroma + 2], (r - g) / chroma + 4
        )
    hue = np.nan_to_num(hue * 60)
    if color == "white":
        return (sat < 0.08) & (high > 0.6)
    if color == "brown":
        return (hue > 15) & (hue < 38) & (sat > 0.45) & (sat < 0.7) & (high > 0.1)
    lo, hi = _HUES[color]
    in_range = (hue >= lo) | (hue <= hi) if lo > hi else (hue >= lo) & (hue <= hi)
    return in_range & (sat > 0.7) & (high > 0.15)



def largest_blob(mask: np.ndarray) -> np.ndarray:
    labels, n = ndimage.label(mask)
    if n < 2:
        return mask
    return labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])


# ---- CPU mock ------------------------------------------------------------------------


class MockDetector:
    """Finds blobs of a named colour. Pixels only: no ground truth and no weights.

    Understands "red|yellow|green|blue|brown|white ... [tray]" and nothing else. Like
    Grounding DINO it ignores direction words, so the reranker has work to do in tests.
    """

    block_area = (0.0003, 0.008)  # m^2 of visible surface
    tray_area = (0.008, 0.03)

    def detect(self, frame: CameraFrame, query: str, threshold: float) -> list[Detection]:
        color = color_word(query)
        if color is None:
            return []
        labels, n = ndimage.label(color_mask(frame.rgb, color))
        out = []
        for i, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
            blob = labels[rows, cols] == i
            depth = np.median(frame.depth[rows, cols][blob])
            area = blob.sum() * (depth / frame.K.fx) ** 2
            low, high = self.tray_area if "tray" in query.lower() else self.block_area
            if not low <= area < high:
                continue
            box = BoundingBox(cols.start, rows.start, cols.stop, rows.stop)
            out.append(Detection(box, 0.8, color, 0.8))
        return out


class MockSegmenter:
    """Largest single-colour blob inside each box."""

    def segment(self, frame: CameraFrame, boxes: list[BoundingBox]) -> list[np.ndarray]:
        masks = [color_mask(frame.rgb, c) for c in COLORS]
        out = []
        for b in boxes:
            window = np.zeros(frame.depth.shape, bool)
            window[int(b.y1) : int(np.ceil(b.y2)), int(b.x1) : int(np.ceil(b.x2))] = True
            out.append(max((m & window for m in masks), key=np.sum))
        return out


# ---- pipeline ------------------------------------------------------------------------


class Grounder:
    """The perception half of ``locate_object``. Input: one RGB-D frame and a query.

    Grounding DINO proposes boxes and SAM turns them into masks. Three checks then use
    what the detector is weak at: the size of the object in metres, its colour, and
    where it is. Each one can be switched off for an ablation.
    """

    def __init__(
        self,
        detector: Detector,
        segmenter: Segmenter,
        table_z: float,
        spatial_rerank: bool = True,
        size_check: bool = True,
        color_check: bool = True,
        max_object_size: float = 0.20,
        min_color_share: float = 0.4,
        max_foreign_share: float = 0.05,
        box_threshold: float = 0.25,
        spatial_weight: float = 0.35,
        semantic_gate: float = 0.5,
        max_candidates: int = 8,
    ):
        self.detector = detector
        self.segmenter = segmenter
        self.table_z = table_z  # from workcell calibration
        self.spatial_rerank = spatial_rerank
        self.size_check = size_check
        self.color_check = color_check
        self.max_object_size = max_object_size
        self.min_color_share = min_color_share
        self.max_foreign_share = max_foreign_share
        self.box_threshold = box_threshold
        self.spatial_weight = spatial_weight
        self.semantic_gate = semantic_gate
        self.max_candidates = max_candidates

    def locate(self, frame: CameraFrame, query: str) -> GroundedObject3D:
        t0 = time.perf_counter()
        cues = parse_spatial_cues(query) if self.spatial_rerank else []
        text = strip_spatial_cues(query) if cues else query
        candidates = self.detector.detect(frame, text, self.box_threshold)[: self.max_candidates]
        t1 = time.perf_counter()
        miss = GroundedObject3D(query, frame.name, False, num_candidates=len(candidates))
        miss.timings_ms = {"detect": (t1 - t0) * 1000}
        if not candidates:
            miss.message = f"no match for {query!r} in the {frame.name} camera"
            return miss

        masks = self.segmenter.segment(frame, [d.box for d in candidates])
        t2 = time.perf_counter()
        color = color_word(query) if self.color_check else None
        if color:
            color_pixels = color_mask(frame.rgb, color)
            others = [color_mask(frame.rgb, c) for c in COLORS if c != color]
            other_pixels = np.logical_or.reduce(others)
        usable, rejected = [], []
        for detection, mask in zip(candidates, masks):
            if color:
                if color_pixels[mask].mean() < self.min_color_share:
                    rejected.append(f"not {color}")
                    continue
                # A box around a stacked cube often takes in the cube below, and SAM then
                # masks both. Cut away what clearly has another colour. A mask without
                # such a part is left exactly as SAM made it.
                if other_pixels[mask].mean() > self.max_foreign_share:
                    mask = largest_blob(mask & ~other_pixels)
            try:
                skin = skin_point(mask, frame.depth, frame.K, frame.T_base_cv)
                fit = fit_box(
                    mask_points(mask, frame.depth, frame.K, frame.T_base_cv), self.table_z
                )
            except NoGeometry:
                rejected.append("no usable depth")
                continue
            if self.size_check and max(fit.length, fit.width) > self.max_object_size:
                rejected.append("too large")  # the table itself is a popular answer
            else:
                usable.append((detection, mask, skin, fit))
        if not usable:
            reasons = ", ".join(sorted(set(rejected)))
            miss.message = f"no match for {query!r}: {len(rejected)} candidates rejected ({reasons})"
            return miss

        scores = spatial_rerank(
            [d.score for d, *_ in usable],
            np.array([fit.center for *_, fit in usable]),
            cues,
            self.spatial_weight,
            self.semantic_gate,
        )
        detection, mask, skin, fit = usable[int(np.argmax(scores))]
        hidden = hidden_fraction(mask, frame.depth) > 0.10
        t3 = time.perf_counter()
        return GroundedObject3D(
            query=query,
            camera=frame.name,
            found=True,
            message="partly hidden, position is less certain" if hidden else "",
            xyz_base_m=[round(float(v), 4) for v in fit.center],
            yaw_deg=round(fit.yaw_deg, 1),
            approx_width_m=round(fit.width, 4),
            size_m=[round(v, 4) for v in (fit.length, fit.width, fit.height)],
            top_z_m=round(fit.top_z, 4),
            confidence=detection.raw_score,
            partly_hidden=hidden,
            num_candidates=len(candidates),
            box=detection.box,
            mask=mask,
            skin_xyz=skin,
            timings_ms={
                "detect": (t1 - t0) * 1000,
                "segment": (t2 - t1) * 1000,
                "bridge": (t3 - t2) * 1000,
            },
        )
