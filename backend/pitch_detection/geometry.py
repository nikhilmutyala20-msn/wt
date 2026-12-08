"""Planar pitch perspective geometry and coordinate transformations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np

from backend.config import PITCH_HALF_WIDTH_M, PITCH_LENGTH_M


def _project_point(mat: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    """Apply a 3x3 homography matrix to a single 2D point."""
    w = mat[2, 0] * x + mat[2, 1] * y + mat[2, 2]
    if abs(w) < 1e-12:
        return 0.0, 0.0
    px = (mat[0, 0] * x + mat[0, 1] * y + mat[0, 2]) / w
    py = (mat[1, 0] * x + mat[1, 1] * y + mat[1, 2]) / w
    return float(px), float(py)


@dataclass
class PitchGeometry:
    """Stabilized perspective geometry of the cricket pitch and central wicket strip."""

    bbox: Tuple[float, float, float, float]
    raw_py1: float
    top_y: float
    bottom_y: float
    top_left_x: float
    top_right_x: float
    bottom_left_x: float
    bottom_right_x: float
    stumps_center_top_x: float
    stumps_center_bottom_x: float
    inline_half_width_top: float
    inline_half_width_bottom: float
    visible_length_m: float = PITCH_LENGTH_M
    homography: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.homography is None:
            image_corners = np.array(
                [
                    [self.top_left_x, self.top_y],
                    [self.top_right_x, self.top_y],
                    [self.bottom_right_x, self.bottom_y],
                    [self.bottom_left_x, self.bottom_y],
                ],
                dtype=np.float32,
            )
            pitch_corners = np.array(
                [
                    [-PITCH_HALF_WIDTH_M, 0.0],
                    [PITCH_HALF_WIDTH_M, 0.0],
                    [PITCH_HALF_WIDTH_M, PITCH_LENGTH_M],
                    [-PITCH_HALF_WIDTH_M, PITCH_LENGTH_M],
                ],
                dtype=np.float32,
            )
            self.homography = cv2.getPerspectiveTransform(image_corners, pitch_corners).astype(np.float64)
        else:
            self.homography = np.asarray(self.homography, dtype=np.float64)
        self._inv_homography = np.linalg.inv(self.homography)

    @property
    def height(self) -> float:
        return max(1.0, self.bottom_y - self.top_y)

    @property
    def top_width(self) -> float:
        return max(1.0, self.top_right_x - self.top_left_x)

    def pitch_x_bounds_at_y(self, y: float) -> Tuple[float, float]:
        distance = self.distance_m_at_y(y)
        left = self.pitch_to_image(-PITCH_HALF_WIDTH_M, distance)
        right = self.pitch_to_image(PITCH_HALF_WIDTH_M, distance)
        return float(left[0]), float(right[0])

    def pitch_to_image(self, x_m: float, y_m: float) -> Tuple[float, float]:
        return _project_point(self._inv_homography, x_m, y_m)

    def image_to_pitch(self, x_px: float, y_px: float) -> Tuple[float, float]:
        return _project_point(self.homography, x_px, y_px)

    def y_at_distance_m(self, dist_m: float) -> float:
        """Project a distance from the striker's bowling crease into image Y pixels."""
        return self.pitch_to_image(0.0, dist_m)[1]

    def distance_m_at_y(self, y: float) -> float:
        """Invert the projected centerline y(d) in closed form along x_m = 0."""
        y_start = self.y_at_distance_m(0.0)
        y_end = self.y_at_distance_m(PITCH_LENGTH_M)
        increasing = y_end >= y_start
        if (y <= y_start) == increasing:
            return 0.0
        if (y >= y_end) == increasing:
            return PITCH_LENGTH_M

        inv = self._inv_homography
        denom = y * inv[2, 1] - inv[1, 1]
        if abs(denom) < 1e-12:
            return 0.0
        dist_m = (inv[1, 2] - y * inv[2, 2]) / denom
        return float(min(PITCH_LENGTH_M, max(0.0, dist_m)))

    def inline_strip_polygon(self) -> np.ndarray:
        tl = self.stumps_center_top_x - self.inline_half_width_top
        tr = self.stumps_center_top_x + self.inline_half_width_top
        br = self.stumps_center_bottom_x + self.inline_half_width_bottom
        bl = self.stumps_center_bottom_x - self.inline_half_width_bottom
        return np.array(
            [
                [int(round(tl)), int(round(self.top_y))],
                [int(round(tr)), int(round(self.top_y))],
                [int(round(br)), int(round(self.bottom_y))],
                [int(round(bl)), int(round(self.bottom_y))],
            ],
            dtype=np.int32,
        )

    def band_polygon(self, dist_start_m: float, dist_end_m: float) -> np.ndarray:
        """Return the 4-point perspective polygon on the pitch between two meter marks."""
        y1 = self.y_at_distance_m(dist_start_m)
        y2 = self.y_at_distance_m(dist_end_m)
        lx1, rx1 = self.pitch_x_bounds_at_y(y1)
        lx2, rx2 = self.pitch_x_bounds_at_y(y2)
        return np.array(
            [
                [int(round(lx1)), int(round(y1))],
                [int(round(rx1)), int(round(y1))],
                [int(round(rx2)), int(round(y2))],
                [int(round(lx2)), int(round(y2))],
            ],
            dtype=np.int32,
        )
