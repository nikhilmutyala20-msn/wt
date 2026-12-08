"""Internal temporal ball association, camera-cut detection, and bounce detection.

Internal ball tracking keeps frame-to-frame continuity solely to detect camera
cuts, locate the bounce frame, and estimate ground pitching coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np

from backend.ball_detection import BallDetection
from backend.config import POPPING_CREASE_M
from backend.pitch_detection import PitchGeometry


@dataclass(frozen=True)
class BounceEvent:
    """Identified ground bounce (or popping-crease fallback for a full toss)."""

    is_full_toss: bool
    bounce_idx: Optional[int]
    bounce_frame: float
    bounce_x: float
    bounce_y: float
    start_frame: int
    end_frame: int
    end_x: float
    end_y: float
    original_frame_idx: int


class CameraCutDetector:
    """Incremental HSV + pixel-delta scene cut detector for streaming frames."""

    def __init__(self, hist_threshold: float = 0.62, delta_threshold: float = 0.12) -> None:
        self.hist_threshold = hist_threshold
        self.delta_threshold = delta_threshold
        self._previous_hist: Optional[np.ndarray] = None
        self._previous_small: Optional[np.ndarray] = None
        self.cuts: List[int] = []

    def reset(self) -> None:
        self._previous_hist = None
        self._previous_small = None
        self.cuts = []

    def update(self, frame: np.ndarray, frame_idx: int) -> bool:
        small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)

        is_cut = False
        if self._previous_hist is not None and self._previous_small is not None:
            hist_distance = cv2.compareHist(self._previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            frame_delta = float(np.mean(cv2.absdiff(self._previous_small, small))) / 255.0
            if hist_distance >= self.hist_threshold and frame_delta >= self.delta_threshold:
                self.cuts.append(frame_idx)
                is_cut = True

        self._previous_hist = hist
        self._previous_small = small
        return is_cut

    @classmethod
    def detect_sequence(cls, frames: Sequence[np.ndarray]) -> List[int]:
        if len(frames) < 2:
            return []
        detector = cls()
        for frame_idx, frame in enumerate(frames):
            detector.update(frame, frame_idx)
        return detector.cuts


class InternalBallTracker:
    """Temporal DP ball association and multi-delivery segmentation."""

    @staticmethod
    def select_clean_delivery_chain(all_detections: List[BallDetection]) -> List[BallDetection]:
        if not all_detections:
            return []

        dets = sorted(all_detections, key=lambda d: (d.frame_idx, -d.conf))
        n = len(dets)
        dp = np.array([d.conf * 5.0 if d.conf >= 0.20 else -1e6 for d in dets], dtype=np.float64)
        parent = np.full(n, -1, dtype=np.int32)
        vx_arr = np.zeros(n, dtype=np.float64)
        vy_arr = np.zeros(n, dtype=np.float64)

        for i in range(n):
            di = dets[i]
            # Walk backward so we stop once the frame gap exceeds 8 frames.
            for j in range(i - 1, -1, -1):
                dj = dets[j]
                dt = di.frame_idx - dj.frame_idx
                if dt > 8:
                    break
                if dt <= 0 or dp[j] < 0:
                    continue

                vx = (di.x - dj.x) / dt
                vy = (di.y - dj.y) / dt
                if abs(vx) > 22.0 or abs(vy) > 85.0:
                    continue
                if parent[j] != -1:
                    if abs(vx - vx_arr[j]) > 5.5:
                        continue
                    if vy_arr[j] < -5.0 and vy > 5.0:
                        continue

                dvx = abs(vx - vx_arr[j]) if parent[j] != -1 else 0.0
                score = dp[j] + 10.0 + di.conf * 8.0 - 0.6 * dvx - 0.3 * (dt - 1)
                if score > dp[i]:
                    dp[i] = score
                    parent[i] = j
                    vx_arr[i] = vx
                    vy_arr[i] = vy

        best_idx = int(np.argmax(dp))
        if dp[best_idx] < 0:
            return []

        chain: List[BallDetection] = []
        curr = best_idx
        while curr != -1:
            chain.append(dets[curr])
            curr = int(parent[curr])
        chain.reverse()
        return chain

    @classmethod
    def segment_all_deliveries_in_video(
        cls,
        all_detections: List[BallDetection],
        min_chain_len: int = 5,
        min_frame_gap: int = 12,
        camera_cut_frames: Sequence[int] = (),
    ) -> List[List[BallDetection]]:
        """Split a detection stream into isolated delivery chains across camera cuts."""
        if not all_detections:
            return []

        dets = sorted(all_detections, key=lambda d: d.frame_idx)
        cuts = sorted(camera_cut_frames)
        cut_idx = 0
        clusters: List[List[BallDetection]] = [[dets[0]]]

        for det in dets[1:]:
            prev_frame = clusters[-1][-1].frame_idx
            while cut_idx < len(cuts) and cuts[cut_idx] <= prev_frame:
                cut_idx += 1
            crossed_cut = cut_idx < len(cuts) and cuts[cut_idx] <= det.frame_idx
            if det.frame_idx - prev_frame > min_frame_gap or crossed_cut:
                clusters.append([det])
            else:
                clusters[-1].append(det)

        valid_chains: List[List[BallDetection]] = []
        for cluster in clusters:
            chain = cls.select_clean_delivery_chain(cluster)
            if len(chain) >= min_chain_len:
                ys = [c.y for c in chain]
                if max(ys) - min(ys) >= 22.0:
                    valid_chains.append(chain)
        return valid_chains


class BounceDetector:
    """Identifies the ball's turf bounce event from an internally tracked chain."""

    @staticmethod
    def detect_bounce(
        chain: List[BallDetection],
        ref_geom: PitchGeometry,
        pitch_geoms: Optional[Sequence[PitchGeometry]] = None,
    ) -> Optional[BounceEvent]:
        if len(chain) < 3:
            return None

        ordered = sorted(chain, key=lambda d: d.frame_idx)
        t_arr = np.array([d.frame_idx for d in ordered], dtype=np.float64)
        x_arr = np.array([d.x for d in ordered], dtype=np.float64)
        y_arr = np.array([d.y for d in ordered], dtype=np.float64)
        raw_y_arr = y_arr.copy()

        if pitch_geoms is not None:
            for idx, frame_idx in enumerate(t_arr.astype(int)):
                if 0 <= frame_idx < len(pitch_geoms):
                    xm, ym = pitch_geoms[frame_idx].image_to_pitch(x_arr[idx], y_arr[idx])
                    x_arr[idx], y_arr[idx] = ref_geom.pitch_to_image(xm, ym)

        distance_arr = np.array([ref_geom.distance_m_at_y(y) for y in y_arr], dtype=np.float64)
        bounce_idx: Optional[int] = None
        best_peak_y = -1e9
        for idx in range(1, len(ordered) - 1):
            before_dy = raw_y_arr[idx] - raw_y_arr[idx - 1]
            after_dy = raw_y_arr[idx + 1] - raw_y_arr[idx]
            after2_dy = (raw_y_arr[idx + 2] - raw_y_arr[idx]) if idx + 2 < len(ordered) else after_dy
            if (
                before_dy > 0.8
                and (after_dy < -0.5 or (after_dy <= 0.5 and after2_dy < -1.5))
                and distance_arr[idx] > 0.15
                and raw_y_arr[idx] > best_peak_y
            ):
                best_peak_y = raw_y_arr[idx]
                bounce_idx = idx

        is_full_toss = bounce_idx is None
        if is_full_toss:
            crease_candidates = np.where(distance_arr <= POPPING_CREASE_M)[0]
            if len(crease_candidates) == 0:
                return None
            chosen_idx = int(crease_candidates[0])
            if chosen_idx < 2:
                return None
        else:
            assert bounce_idx is not None
            chosen_idx = bounce_idx

        return BounceEvent(
            is_full_toss=is_full_toss,
            bounce_idx=bounce_idx,
            bounce_frame=float(t_arr[chosen_idx]),
            bounce_x=float(x_arr[chosen_idx]),
            bounce_y=float(y_arr[chosen_idx]),
            start_frame=int(round(t_arr[0])),
            end_frame=int(round(t_arr[-1])),
            end_x=float(x_arr[-1]),
            end_y=float(y_arr[-1]),
            original_frame_idx=int(t_arr[chosen_idx]),
        )
