"""Pitching-point coordinate estimation from bounce events and pitch homography."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from backend.ball_detection import BallDetection
from backend.ball_tracking import BounceDetector
from backend.config import PITCH_LENGTH_M, PITCH_WIDTH_M, POPPING_CREASE_M
from backend.length_classification import (
    classify_length_zone,
    classify_line_and_matrix,
    is_lbw_pitching_in_line,
)
from backend.pitch_detection import PitchGeometry


@dataclass
class PitchingPointResult:
    """Estimated pitching point and coaching analytics for a tracked delivery."""

    start_frame: int
    bounce_frame: float
    impact_frame: int
    end_frame: int
    bounce_pt: Tuple[float, float]
    end_pt: Tuple[float, float]
    ref_py1: float = 0.0
    ref_top_y: float = 0.0
    ref_height: float = 1.0
    ref_cx: float = 0.0
    pitching_distance_m: float = 6.0
    pitching_length_zone: str = "Good"
    pitching_line: str = "OUTSIDE OFF"
    corridor_of_uncertainty: bool = False
    lbw_pitching_in_line: bool = False
    lbw_pitching_eligible: bool = True
    is_full_toss: bool = False
    matrix_18_cell: str = "G-M"
    bowler_type: str = "pace"
    batter_hand: str = "RHB"
    lateral_offset_norm: float = 0.0
    lateral_offset_m: float = 0.0

    def project_pts_to_geom(self, pts: np.ndarray, geom: PitchGeometry) -> np.ndarray:
        """Project bounce/reference image coordinates onto a target `PitchGeometry`."""
        if len(pts) == 0 or self.ref_height <= 1.0:
            return pts.copy()
        out = pts.copy()
        scale_y = geom.height / self.ref_height
        out[:, 0] = pts[:, 0] + (geom.stumps_center_top_x - self.ref_cx)
        out[:, 1] = geom.top_y + (pts[:, 1] - self.ref_top_y) * scale_y
        return out


# Backward-compatible symbol name retained for external imports.
TrajectoryModel = PitchingPointResult


class PitchingPointEstimator:
    """Computes stabilized pitch coordinates, length zone, and line metrics."""

    def __init__(self, bowler_type: str = "auto", batter_hand: str = "RHB") -> None:
        self.bowler_type = bowler_type
        self.batter_hand = (batter_hand or "RHB").upper()

    def estimate_from_chain(
        self,
        chain: List[BallDetection],
        ref_geom: PitchGeometry,
        pitch_geoms: Optional[Sequence[PitchGeometry]] = None,
        fps: float = 25.0,
    ) -> Optional[PitchingPointResult]:
        bounce = BounceDetector.detect_bounce(chain, ref_geom, pitch_geoms=pitch_geoms)
        if bounce is None:
            return None

        ordered = sorted(chain, key=lambda d: d.frame_idx)
        flight_frames = float(bounce.bounce_frame - bounce.start_frame)
        flight_seconds = flight_frames / max(1.0, float(fps))
        b_type = self.bowler_type
        if b_type == "auto":
            b_type = "spin" if flight_seconds >= 0.72 else "pace"

        if not bounce.is_full_toss and pitch_geoms is not None and bounce.bounce_idx is not None:
            b_fidx = bounce.original_frame_idx
            if 0 <= b_fidx < len(pitch_geoms):
                b_geom = pitch_geoms[b_fidx]
                _, dist_m = b_geom.image_to_pitch(
                    float(ordered[bounce.bounce_idx].x), float(ordered[bounce.bounce_idx].y)
                )
            else:
                _, dist_m = ref_geom.image_to_pitch(bounce.bounce_x, bounce.bounce_y)
        else:
            _, dist_m = ref_geom.image_to_pitch(bounce.bounce_x, bounce.bounce_y)
        dist_m = float(np.clip(dist_m, 0.0, PITCH_LENGTH_M))

        if bounce.is_full_toss:
            dist_m = min(dist_m, POPPING_CREASE_M - np.finfo(float).eps)
        zone_name = classify_length_zone(dist_m, bowler_type=b_type)
        if not bounce.is_full_toss and zone_name == "Full Toss":
            zone_name = "Yorker"

        p_line, corridor, matrix_cell, offset_m = classify_line_and_matrix(
            bounce.bounce_x,
            bounce.bounce_y,
            ref_geom,
            zone_name,
            batter_hand=self.batter_hand,
        )
        lbw_in_line = False if bounce.is_full_toss else is_lbw_pitching_in_line(offset_m)
        lbw_eligible = True if bounce.is_full_toss else (p_line != "OUTSIDE LEG")

        return PitchingPointResult(
            start_frame=bounce.start_frame,
            bounce_frame=bounce.bounce_frame,
            impact_frame=bounce.end_frame,
            end_frame=bounce.end_frame,
            bounce_pt=(bounce.bounce_x, bounce.bounce_y),
            end_pt=(bounce.end_x, bounce.end_y),
            ref_py1=ref_geom.raw_py1,
            ref_top_y=ref_geom.top_y,
            ref_height=ref_geom.height,
            ref_cx=ref_geom.stumps_center_top_x,
            pitching_distance_m=dist_m,
            pitching_length_zone=zone_name,
            pitching_line=p_line,
            corridor_of_uncertainty=corridor,
            lbw_pitching_in_line=lbw_in_line,
            lbw_pitching_eligible=lbw_eligible,
            is_full_toss=bounce.is_full_toss,
            matrix_18_cell=matrix_cell,
            bowler_type=b_type,
            batter_hand=self.batter_hand,
            lateral_offset_norm=float(np.clip(offset_m / PITCH_WIDTH_M, -0.5, 0.5)),
            lateral_offset_m=offset_m,
        )
