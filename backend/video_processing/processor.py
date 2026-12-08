"""Streaming 2-pass video reader and delivery pitching-point processor.

Scans scene cuts and coarse pitch boxes on Pass 1, computes per-segment
baselines, and streams Pass 2 for stabilized pitch geometry and corridor ball
detection without holding all decoded video frames in RAM.
"""

from __future__ import annotations

import bisect
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.ball_detection import BallDetection, BallDetector
from backend.ball_tracking import CameraCutDetector, InternalBallTracker
from backend.pitch_detection import PitchDetector, PitchGeometry
from backend.pitching_point import PitchingPointEstimator, PitchingPointResult

_KERNEL_CLOSE_9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
_KERNEL_DILATE_5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


def downscale_frame(frame: np.ndarray, max_side: int = 960) -> np.ndarray:
    height, width = frame.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_side:
        return frame
    scale = float(max_side) / float(longest_side)
    return cv2.resize(
        frame,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def clean_annotated_frame(frame: np.ndarray) -> np.ndarray:
    """Strip pre-drawn yellow pitch or red ball debug bounding boxes from frames."""
    h, w = frame.shape[:2]
    y_top_yellow = int(0.18 * h)
    y_top_red = int(0.24 * h)
    y_bot_cut = int(0.87 * h)
    if y_bot_cut <= y_top_yellow:
        return frame.copy()

    band = frame[y_top_yellow:y_bot_cut].astype(np.int16)
    b, g, r = band[:, :, 0], band[:, :, 1], band[:, :, 2]

    yellow_band = (
        (r > 175) & (g > 175) & (b < 95) & ((r - b) > 95) & ((g - b) > 95)
    ).astype(np.uint8) * 255
    red_band = ((r > 165) & (g < 75) & (b < 75) & ((r - g) > 95)).astype(np.uint8) * 255
    if y_top_red > y_top_yellow:
        red_band[: y_top_red - y_top_yellow, :] = 0

    has_yellow = bool(np.any(yellow_band))
    has_red = bool(np.any(red_band))
    if not has_yellow and not has_red:
        return frame.copy()

    mask = np.zeros((h, w), dtype=np.uint8)
    if has_yellow:
        yellow_closed = cv2.morphologyEx(yellow_band, cv2.MORPH_CLOSE, _KERNEL_CLOSE_9, iterations=2)
        mask[y_top_yellow:y_bot_cut] = cv2.dilate(yellow_closed, _KERNEL_DILATE_5, iterations=1)
    if has_red:
        red_dilated = cv2.dilate(red_band, _KERNEL_DILATE_5, iterations=1)
        mask[y_top_yellow:y_bot_cut] = cv2.bitwise_or(mask[y_top_yellow:y_bot_cut], red_dilated)

    return cv2.inpaint(frame, mask, 5, cv2.INPAINT_TELEA)


class VideoDeliveryProcessor:
    """Executes streaming pitch/ball detection, internal tracking, bounce detection, and estimation."""

    def __init__(
        self,
        pitch_detector: PitchDetector,
        ball_detector: BallDetector,
        estimator: PitchingPointEstimator,
    ) -> None:
        self.pitch_detector = pitch_detector
        self.ball_detector = ball_detector
        self.estimator = estimator

    @staticmethod
    def _compute_segment_baselines(
        n_frames: int,
        camera_cuts: List[int],
        sampled_boxes: Dict[int, np.ndarray],
        sampled_visible: Dict[int, bool],
    ) -> List[Tuple[int, int, Optional[float], Optional[float]]]:
        seg_bounds = [0] + [c for c in camera_cuts if 0 < c < n_frames] + [n_frames]
        sampled_keys = sorted(sampled_boxes)
        seg_baselines: List[Tuple[int, int, Optional[float], Optional[float]]] = []

        for s_start, s_end in zip(seg_bounds[:-1], seg_bounds[1:]):
            vis_boxes = [
                sampled_boxes[k]
                for k in sampled_keys
                if s_start <= k < s_end and sampled_visible.get(k, False)
            ]
            if not vis_boxes:
                seg_baselines.append((s_start, s_end, None, None))
                continue

            widths = sorted(float(b[2] - b[0]) for b in vis_boxes)
            w0 = float(np.median(widths[: max(1, min(3, len(widths)))]))
            h0_list = [float(b[3] - b[1]) for b in vis_boxes if float(b[2] - b[0]) <= w0 * 1.15]
            h0 = float(np.median(h0_list)) if h0_list else float(vis_boxes[0][3] - vis_boxes[0][1])
            seg_baselines.append((s_start, s_end, w0, h0))

        return seg_baselines

    @staticmethod
    def _interpolate_box(
        idx: int,
        sampled_keys: List[int],
        sampled_boxes: Dict[int, np.ndarray],
        sampled_visible: Dict[int, bool],
    ) -> Tuple[np.ndarray, bool]:
        if idx in sampled_boxes:
            return sampled_boxes[idx], sampled_visible[idx]
        pos = bisect.bisect_left(sampled_keys, idx)
        prev_k = sampled_keys[max(0, pos - 1)]
        next_k = sampled_keys[min(len(sampled_keys) - 1, pos)]
        alpha = (idx - prev_k) / max(1.0, float(next_k - prev_k))
        rbox = (1.0 - alpha) * sampled_boxes[prev_k] + alpha * sampled_boxes[next_k]
        return rbox, (sampled_visible[prev_k] or sampled_visible[next_k])

    def _estimate_frame_geometry(
        self,
        frame: np.ndarray,
        raw_box: np.ndarray,
        w0: Optional[float],
        h0: Optional[float],
    ) -> PitchGeometry:
        try:
            return self.pitch_detector.estimate_geometry(
                frame, raw_box=raw_box, baseline_width=w0, baseline_height=h0
            )
        except TypeError:
            return self.pitch_detector.estimate_geometry(frame, raw_box=raw_box)

    @staticmethod
    def _build_stats(
        video_path: str,
        results: List[Tuple[List[BallDetection], PitchingPointResult]],
    ) -> Tuple[Dict[str, object], Optional[PitchingPointResult]]:
        primary = max(results, key=lambda item: len(item[0])) if results else None
        primary_result = primary[1] if primary else None

        stats: Dict[str, object] = {
            "video_path": video_path,
            "pitching_distance_m": round(primary_result.pitching_distance_m, 2) if primary_result else None,
            "pitching_length_zone": primary_result.pitching_length_zone if primary_result else None,
            "pitching_line": primary_result.pitching_line if primary_result else None,
            "corridor_of_uncertainty": primary_result.corridor_of_uncertainty if primary_result else None,
            "matrix_18_cell": primary_result.matrix_18_cell if primary_result else None,
            "bowler_type": primary_result.bowler_type if primary_result else None,
            "bounce_point": primary_result.bounce_pt if primary_result else None,
            "end_point": primary_result.end_pt if primary_result else None,
            "lbw_pitching_in_line": primary_result.lbw_pitching_in_line if primary_result else None,
            "lbw_pitching_eligible": primary_result.lbw_pitching_eligible if primary_result else None,
            "is_full_toss": primary_result.is_full_toss if primary_result else None,
            "delivery_count": len(results),
            "delivery_summaries": [
                {
                    "pitching_distance_m": round(item.pitching_distance_m, 2),
                    "pitching_length_zone": item.pitching_length_zone,
                    "pitching_line": item.pitching_line,
                    "corridor_of_uncertainty": item.corridor_of_uncertainty,
                    "matrix_18_cell": item.matrix_18_cell,
                    "bowler_type": item.bowler_type,
                    "batter_hand": item.batter_hand,
                    "lbw_pitching_in_line": item.lbw_pitching_in_line,
                    "lbw_pitching_eligible": item.lbw_pitching_eligible,
                    "is_full_toss": item.is_full_toss,
                }
                for _, item in results
            ],
            "_trajectories": [item for _, item in results],
        }
        return stats, primary_result

    def process_video(
        self,
        video_path: str,
        output_dir: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[Dict[str, object], Optional[PitchingPointResult]]:
        del output_dir

        def report(fraction: float, stage: str) -> None:
            if progress_callback is not None:
                progress_callback(float(np.clip(fraction, 0.0, 1.0)), stage)

        report(0.0, "Opening video")
        self.pitch_detector.reset()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")

        expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if hasattr(cap, "get") else 0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) if hasattr(cap, "get") else 25.0
        if fps <= 1.0 or fps > 240.0:
            fps = 25.0

        pitch_stride = 4 if self.pitch_detector.np_model is not None else 2
        cut_detector = CameraCutDetector()
        sampled_boxes: Dict[int, np.ndarray] = {}
        sampled_visible: Dict[int, bool] = {}
        progress_step1 = max(1, expected_frames // 50) if expected_frames > 0 else 1
        n_frames = 0
        last_frame: Optional[np.ndarray] = None

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = downscale_frame(frame)
                cut_detector.update(frame, n_frames)
                if n_frames % pitch_stride == 0:
                    box, visible = self.pitch_detector.detect_raw_box_with_status(frame)
                    sampled_boxes[n_frames] = box
                    sampled_visible[n_frames] = visible
                last_frame = frame
                n_frames += 1
                if expected_frames > 0 and n_frames % progress_step1 == 0:
                    report(0.25 * min(1.0, n_frames / expected_frames), "Scanning pitch and scene cuts")
        finally:
            cap.release()

        if n_frames == 0:
            raise RuntimeError(f"No frames decoded from {video_path}")
        if (n_frames - 1) not in sampled_boxes and last_frame is not None:
            box, visible = self.pitch_detector.detect_raw_box_with_status(last_frame)
            sampled_boxes[n_frames - 1] = box
            sampled_visible[n_frames - 1] = visible
        last_frame = None

        report(0.28, "Stabilizing pitch baseline")
        camera_cuts = cut_detector.cuts
        seg_baselines = self._compute_segment_baselines(
            n_frames, camera_cuts, sampled_boxes, sampled_visible
        )
        sampled_keys = sorted(sampled_boxes)

        pitch_geoms: List[PitchGeometry] = []
        all_dets: List[BallDetection] = []
        self.pitch_detector.reset()
        seg_idx = 0

        cap2 = cv2.VideoCapture(video_path)
        if not cap2.isOpened():
            raise RuntimeError(f"Could not reopen video file for ball tracking: {video_path}")

        try:
            progress_step2 = max(1, n_frames // 50)
            idx = 0
            while idx < n_frames:
                ret, frame = cap2.read()
                if not ret:
                    break
                frame = downscale_frame(frame)
                rbox, vis_flag = self._interpolate_box(
                    idx, sampled_keys, sampled_boxes, sampled_visible
                )
                while seg_idx + 1 < len(seg_baselines) and idx >= seg_baselines[seg_idx][1]:
                    seg_idx += 1
                _, _, w0, h0 = seg_baselines[seg_idx] if seg_baselines else (0, 0, None, None)

                geom = self._estimate_frame_geometry(frame, rbox, w0, h0)
                pitch_geoms.append(geom)
                if vis_flag:
                    all_dets.extend(self.ball_detector.detect_in_pitch_corridor(frame, idx, geom))

                idx += 1
                if idx % progress_step2 == 0:
                    report(0.28 + 0.62 * (idx / n_frames), "Tracking ball within pitch corridor")
        finally:
            cap2.release()

        effective_frames = len(pitch_geoms)
        report(0.92, "Identifying bounce event and pitching point")
        delivery_chains = InternalBallTracker.segment_all_deliveries_in_video(
            all_dets,
            min_chain_len=5,
            min_frame_gap=12,
            camera_cut_frames=camera_cuts,
        )
        results: List[Tuple[List[BallDetection], PitchingPointResult]] = []
        for chain in delivery_chains:
            ref_geom = pitch_geoms[min(effective_frames - 1, chain[-1].frame_idx)]
            estimated = self.estimator.estimate_from_chain(
                chain, ref_geom, pitch_geoms=pitch_geoms, fps=fps
            )
            if estimated is not None:
                results.append((chain, estimated))

        report(1.0, "Delivery analysis complete")
        return self._build_stats(video_path, results)
