"""Optional RealSense-like noise for the simulated depth image.

MuJoCo's depth is exact, which makes any depth estimator look good. A stereo depth
camera gets depth from a disparity d = f B / z, so a fixed matching error in pixels
turns into a depth error that grows with z squared:

    sigma_z = z^2 * subpixel / (f * B)

Matching windows cover many pixels, so neighbouring errors move together and a median
over a small patch does not average them away. At depth edges the two images disagree
about what is behind the edge and the match is dropped (depth 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class DepthNoise:
    baseline: float = 0.050  # m, D435 stereo baseline
    subpixel: float = 0.08  # px, typical matching error on a textured surface
    correlation_px: float = 1.5  # blur radius of the error field
    edge_step: float = 0.01  # m, depth jump that counts as an edge
    edge_px: int = 2  # width of the affected band on each side of the edge
    edge_dropout: float = 0.6  # share of band pixels lost
    hole_rate: float = 0.005  # share of pixels lost anywhere

    def sigma(self, z: np.ndarray | float, fx: float):
        return np.square(z) * self.subpixel / (fx * self.baseline)

    def apply(self, depth: np.ndarray, fx: float, rng: np.random.Generator) -> np.ndarray:
        field = ndimage.gaussian_filter(rng.standard_normal(depth.shape), self.correlation_px)
        field /= field.std()
        noisy = depth + field * self.sigma(depth, fx)

        jump = ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(depth, 3)
        band = ndimage.binary_dilation(jump > self.edge_step, iterations=self.edge_px - 1)
        lost = band & (rng.random(depth.shape) < self.edge_dropout)
        lost |= rng.random(depth.shape) < self.hole_rate
        noisy[lost] = 0.0
        return noisy.astype(np.float32)
