"""Overlays of perception results on camera images."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from ..env.camera_geometry import base_to_pixel
from ..env.openarm_scene import CameraFrame
from ..perception.types import GroundedObject3D

MASK = (60, 230, 90)
CROSS = (255, 0, 200)


def draw_result(frame: CameraFrame, result: GroundedObject3D) -> np.ndarray:
    """Mask outline, detector box, estimated 3D centre and a caption."""
    rgb = frame.rgb.copy()
    if result.mask is not None:
        outline = result.mask ^ ndimage.binary_erosion(result.mask, iterations=2)
        rgb[outline] = MASK
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    caption = f"{result.query}: "
    if result.found:
        draw.rectangle(result.box.as_list(), outline=(255, 255, 255))
        (u, v), _ = base_to_pixel(np.array(result.xyz_base_m), frame.K, frame.T_base_cv)
        draw.line([u - 6, v, u + 6, v], fill=CROSS, width=2)
        draw.line([u, v - 6, u, v + 6], fill=CROSS, width=2)
        x, y, z = result.xyz_base_m
        caption += f"({x:.3f}, {y:.3f}, {z:.3f}) m, yaw {result.yaw_deg:.0f}, {result.confidence:.2f}"
    else:
        caption += result.message
    draw.rectangle([0, 0, image.width, 18], fill=(20, 20, 20))
    draw.text((6, 3), caption, fill=(255, 255, 255))
    return np.asarray(image)
