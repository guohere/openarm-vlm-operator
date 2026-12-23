"""Mask + depth -> graspable 3D object in the robot base frame.

Interior pole and eroded trimmed-median depth are ported from open_vocab_grounding.
Together they give one robust point on the visible *skin* of the object. That is not
where a gripper should close: seen from an angled camera the skin point sits on the top
or front face, up to half an object away from the centre. ``fit_box`` turns the
whole visible surface into a centre, a size and a grasp yaw instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..env.camera_geometry import Intrinsics, pixel_to_base

MIN_POINTS = 60
TOP_BAND = 0.006  # m, half thickness of the slab taken as the top face
TABLE_SNAP = 0.012  # m, a bottom edge this close to the table is on the table


class NoGeometry(ValueError):
    """The mask has too little valid depth to say where the object is."""


# ---- ported from open_vocab_grounding ------------------------------------------------


def interior_pole(mask: np.ndarray) -> tuple[int, int]:
    """Pixel (u, v) deepest inside the mask, so it is on the object even if concave."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        raise NoGeometry("empty mask")
    padded = np.pad(mask, 1)  # the image border counts as an edge
    dist = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    v, u = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(u), int(v)


def robust_mask_depth(
    mask: np.ndarray, depth: np.ndarray, erosion_px: int = 2, trim: float = 0.15
) -> float:
    """Median depth after dropping the mask rim, invalid pixels and both tails."""
    eroded = ndimage.binary_erosion(mask, iterations=erosion_px)
    values = depth[eroded if eroded.sum() >= 9 else mask]
    values = values[np.isfinite(values) & (values > 1e-3)]
    if values.size == 0:
        raise NoGeometry("no valid depth inside the mask")
    if values.size >= 10:
        lo, hi = np.quantile(values, [trim, 1 - trim])
        values = values[(values >= lo) & (values <= hi)]
    return float(np.median(values))


def skin_point(mask, depth, K: Intrinsics, T_base_cv: np.ndarray) -> np.ndarray:
    """The single-pixel estimate: interior pole at the robust mask depth."""
    u, v = interior_pole(mask)
    return pixel_to_base(u, v, robust_mask_depth(mask, depth), K, T_base_cv)


# ---- surface to volume ---------------------------------------------------------------


@dataclass(frozen=True)
class BoxFit:
    center: np.ndarray  # (3,) base frame
    yaw_deg: float  # hand yaw that closes the jaws across the narrow side
    length: float  # extent along the finger faces
    width: float  # extent between the jaws
    height: float
    top_z: float


def mask_points(mask, depth, K: Intrinsics, T_base_cv: np.ndarray) -> np.ndarray:
    """Base-frame points of every mask pixel with a valid depth."""
    v, u = np.nonzero(np.asarray(mask, bool) & np.isfinite(depth) & (depth > 1e-3))
    return pixel_to_base(u, v, depth[v, u], K, T_base_cv)


def fit_box(points: np.ndarray, table_z: float) -> BoxFit:
    """Upright box from the visible surface points of an object.

    x, y, yaw come from the top face: every camera here looks down, so it is the face
    seen most completely. The height runs from the top face to the lowest visible side
    point. Without a visible side the object is taken to stand on the table.
    """
    if len(points) < MIN_POINTS:
        raise NoGeometry(f"only {len(points)} pixels with depth")
    z = points[:, 2]
    top_z = np.percentile(z, 95)
    for _ in range(4):  # slide onto the top plane: a high percentile rides on the noise
        top_z = np.median(z[np.abs(z - top_z) < TOP_BAND])
    top = points[np.abs(z - top_z) < TOP_BAND, :2]

    angle, lo, hi = _min_area_rectangle(top)
    c, s = np.cos(angle), np.sin(angle)
    axes = np.array([[c, s], [-s, c]])  # rows: rectangle axes in the base frame
    center_xy = (lo + hi) / 2 @ axes
    extent = hi - lo

    bottom_z = _side_bottom(z, top_z)
    if top_z - bottom_z < 2 * TOP_BAND or bottom_z - table_z < TABLE_SNAP:
        bottom_z = min(table_z, top_z)

    # At yaw 0 the jaws close along base y, which is rectangle axis 1 at angle 0.
    yaw = np.degrees(angle)
    if extent[1] > 1.15 * extent[0]:  # clearly oblong: turn to grasp the narrow side
        yaw, extent = yaw + 90, extent[::-1]
    yaw = (yaw + 90) % 180 - 90  # a jaw turned by 180 deg is the same grasp
    if extent[0] <= 1.15 * extent[1]:  # square: 90 deg turns are equal too
        yaw = (yaw + 45) % 90 - 45
    return BoxFit(
        center=np.array([*center_xy, (top_z + bottom_z) / 2]),
        yaw_deg=float(yaw),
        length=float(extent[0]),
        width=float(extent[1]),
        height=float(top_z - bottom_z),
        top_z=float(top_z),
    )


def _side_bottom(z: np.ndarray, top_z: float, step: float = 0.005) -> float:
    """Lowest height the visible side reaches, walking down from the top face.

    The side covers every height about evenly. Stray mask pixels on whatever is below do
    not, so the walk stops where the points thin out. A low percentile would follow them.
    """
    below = z[z < top_z - TOP_BAND]
    if below.size == 0:
        return top_z
    slab = ((top_z - TOP_BAND - below) / step).astype(int)
    # Averaging neighbours: a side seen square-on has few pixel rows, some slabs get one less.
    counts = np.convolve(np.bincount(slab), [0.5, 0.5])[1:]
    end = 0
    while end < len(counts) and counts[end] >= 0.3 * np.median(counts[: end + 1]):
        end += 1
    side = below[slab < end]
    return float(np.percentile(side, 1)) if side.size >= 0.05 * z.size else top_z


def _min_area_rectangle(xy: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Smallest rectangle around 2D points, as (angle, low corner, high corner).

    Extents are 1-99 percentiles, so stray pixels on the mask rim do not stretch it.
    """
    angles = np.radians(np.arange(0, 90, 1.0))
    c, s = np.cos(angles), np.sin(angles)
    a = xy[:, :1] * c + xy[:, 1:] * s  # (N, angles)
    b = -xy[:, :1] * s + xy[:, 1:] * c
    (a_lo, a_hi), (b_lo, b_hi) = (np.percentile(p, [1, 99], axis=0) for p in (a, b))
    i = int(np.argmin((a_hi - a_lo) * (b_hi - b_lo)))
    return angles[i], np.array([a_lo[i], b_lo[i]]), np.array([a_hi[i], b_hi[i]])


def hidden_fraction(mask: np.ndarray, depth: np.ndarray, step: float = 0.015) -> float:
    """Share of the mask outline that borders on something nearer to the camera."""
    mask = np.asarray(mask, bool)
    valid = np.where(depth > 1e-3, depth, np.inf)
    inner = mask & ~ndimage.binary_erosion(mask, iterations=2)
    if not inner.any():
        return 0.0
    # Nearest surface just outside the mask, looked up from each outline pixel.
    outside = np.where(mask, np.inf, valid)
    nearest = ndimage.minimum_filter(outside, size=7)
    return float(np.mean(nearest[inner] < valid[inner] - step))
