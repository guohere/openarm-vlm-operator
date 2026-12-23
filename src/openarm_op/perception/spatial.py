"""Word-boundary spatial reranking, ported from open_vocab_grounding.

Grounding DINO is good at nouns and colours but tends to return the same box for "the
red cube on the left" and "... on the right". The reranker reads the spatial word itself.

Two things differ from the 2D original:
  * Position is measured in the robot base frame, not the image. A turned wrist camera
    puts the robot's left anywhere in its image. This also adds front and back.
  * The bonus is relative to the other candidates that match the noun about as well.
    Two cubes 10 cm apart differ by only ~0.1 in image-normalised position, too little
    to outvote ordinary score differences between them.
"""

from __future__ import annotations

import re

import numpy as np

# cue -> (words, base axis, sign). Base frame: +x away from the robot, +y left, +z up.
# "front" is the side facing the robot and head_cam.
_CUES = {
    "left": (r"left|leftmost", 1, +1),
    "right": (r"right|rightmost", 1, -1),
    "front": (r"front|frontmost|nearest|closest", 0, -1),
    "back": (r"back|rear|farthest|furthest", 0, +1),
    "top": (r"top|topmost|upper|highest", 2, +1),
    "bottom": (r"bottom|bottommost|lower|lowest", 2, -1),
}
_OPPOSITES = [("left", "right"), ("front", "back"), ("top", "bottom")]
# "left of the cup" relates two objects. It does not mean the leftmost one, so it is no cue.
_RELATION = re.compile(r"\b(?:left|right|front|back|top|bottom)\s+(?:side\s+)?of\b")
_CUE_PHRASE = re.compile(
    r"\s*,?\s*\b(?:(?:on|at|in|to)\s+(?:the\s+)?)?(?:far\s+)?(?:"
    + "|".join(words for words, _, _ in _CUES.values())
    + r")(?:[\s-]+(?:side|one))?\b"
)


def parse_spatial_cues(query: str) -> list[str]:
    """Absolute direction words in the query. Contradicting pairs cancel out."""
    text = _RELATION.sub(" ", query.lower())
    found = [c for c, (words, _, _) in _CUES.items() if re.search(rf"\b(?:{words})\b", text)]
    for a, b in _OPPOSITES:
        if a in found and b in found:
            found = [c for c in found if c not in (a, b)]
    return found


def strip_spatial_cues(query: str) -> str:
    """The query without its absolute direction words, for the detector."""
    text = query.lower().strip().rstrip(".")
    if _RELATION.search(text) or not parse_spatial_cues(text):
        return text
    stripped = re.sub(r"\s+", " ", _CUE_PHRASE.sub(" ", text)).strip()
    stripped = re.sub(r",?\s+the$", "", stripped)  # left over from "..., the left one"
    return stripped if re.sub(r"\b(the|a|an|one)\b", "", stripped).strip() else text


def spatial_rerank(
    scores: list[float], xyz_base: np.ndarray, cues: list[str], weight: float, gate: float
) -> np.ndarray:
    """New scores for candidates at (N, 3) base positions.

    Only candidates scoring at least ``gate`` times the best one compete for the bonus,
    so a leftmost *blue* cube never wins "red cube on the left".
    """
    scores = np.asarray(scores, float)
    if len(scores) < 2 or not cues:
        return scores
    eligible = scores >= gate * scores.max()
    bonus = np.zeros(len(scores))
    for cue in cues:
        _, axis, sign = _CUES[cue]
        p = sign * np.asarray(xyz_base, float)[:, axis]
        lo, hi = p[eligible].min(), p[eligible].max()
        if hi - lo > 1e-3:
            bonus += np.clip((p - lo) / (hi - lo), 0, 1) / len(cues)
    return np.where(eligible, (1 - weight) * scores + weight * bonus, (1 - weight) * scores)
