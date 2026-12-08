#!/usr/bin/env python3
"""Cricket ball-pitching analytics pipeline facade and CLI entrypoint.

Delegates cleanly to modular packages under `backend/`:
  - `backend.config`: centralized pitch dimensions, zone rules, and model/path resolution
  - `backend.pitch_detection`: pitch detection and planar homography geometry
  - `backend.ball_detection`: pitch-corridor ball detection
  - `backend.ball_tracking`: internal temporal ball tracking, cut detection, and bounce identification
  - `backend.length_classification`: pace/spin length zone, line, and 18-cell matrix classification
  - `backend.pitching_point`: pitching-point coordinate estimation
  - `backend.heatmap`: broadcast KDE heatmap, top-down map, dual-view board, and HTML coach report
  - `backend.video_processing`: streaming 2-pass video reader and orchestration
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ball_detection import BallDetection, BallDetector
from backend.ball_tracking import BounceDetector, CameraCutDetector, InternalBallTracker
from backend.config import (
    BALL_RADIUS_M,
    HALFWAY_M,
    LBW_IN_LINE_HALF_WIDTH_M,
    LENGTH_ZONE_BOUNDARIES,
    LENGTH_ZONE_NAMES,
    LENGTH_ZONE_STYLES,
    PITCH_HALF_WIDTH_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    POPPING_CREASE_M,
    RETURN_CREASE_HALF_WIDTH_M,
    STUMPS_HALF_WIDTH_M,
    STUMPS_HEIGHT_M,
    STUMPS_WIDTH_M,
    WIDE_GUIDELINE_HALF_WIDTH_M,
    resolve_model_path,
)
from backend.heatmap import (
    PitchingDetailsRenderer,
    build_broadcast_heatmap_lut,
    draw_dashed_line,
    draw_royal_blue_pitch_strip,
    render_broadcast_pitch_heatmap,
    render_topdown_pitch_length_map,
)
from backend.inference import NumpyYOLOModel
from backend.length_classification import (
    classify_length_zone,
    classify_line_and_matrix,
    is_lbw_pitching_in_line,
    length_zones,
)
from backend.pitch_detection import PitchDetector, PitchGeometry
from backend.pitching_point import PitchingPointEstimator, PitchingPointResult, TrajectoryModel
from backend.video_processing import VideoDeliveryProcessor, clean_annotated_frame


class PitchBallTracker:
    """Unified ball detection, internal tracking, bounce identification, and pitching estimation."""

    def __init__(
        self,
        model_path: str,
        imgsz: int = 960,
        conf: float = 0.12,
        iou: float = 0.5,
        device: Optional[str] = None,
        bowler_type: str = "auto",
        batter_hand: str = "RHB",
    ):
        self.detector = BallDetector(
            model_path=model_path,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
        )
        self.estimator = PitchingPointEstimator(
            bowler_type=bowler_type,
            batter_hand=batter_hand,
        )
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.bowler_type = bowler_type
        self.batter_hand = (batter_hand or "RHB").upper()
        self.ultra_model = self.detector.ultra_model
        self.np_model = self.detector.np_model

    def detect_in_pitch_corridor(
        self, frame: np.ndarray, frame_idx: int, pitch_geom: PitchGeometry
    ) -> List[BallDetection]:
        return self.detector.detect_in_pitch_corridor(frame, frame_idx, pitch_geom)

    @staticmethod
    def select_clean_delivery_chain(all_detections: List[BallDetection]) -> List[BallDetection]:
        return InternalBallTracker.select_clean_delivery_chain(all_detections)

    @classmethod
    def segment_all_deliveries_in_video(
        cls,
        all_detections: List[BallDetection],
        min_chain_len: int = 5,
        min_frame_gap: int = 12,
        camera_cut_frames: Sequence[int] = (),
    ) -> List[List[BallDetection]]:
        return InternalBallTracker.segment_all_deliveries_in_video(
            all_detections,
            min_chain_len=min_chain_len,
            min_frame_gap=min_frame_gap,
            camera_cut_frames=camera_cut_frames,
        )

    @staticmethod
    def detect_camera_cuts(frames: Sequence[np.ndarray]) -> List[int]:
        return CameraCutDetector.detect_sequence(frames)

    @staticmethod
    def classify_length_zone(dist_m: float, bowler_type: str = "pace") -> str:
        return classify_length_zone(dist_m, bowler_type=bowler_type)

    @staticmethod
    def is_lbw_pitching_in_line(lateral_offset_m: float) -> bool:
        return is_lbw_pitching_in_line(lateral_offset_m)

    @staticmethod
    def classify_line_and_matrix(
        xb: float,
        yb: float,
        ref_geom: PitchGeometry,
        length_zone: str,
        batter_hand: str = "RHB",
    ) -> Tuple[str, bool, str, float]:
        return classify_line_and_matrix(xb, yb, ref_geom, length_zone, batter_hand=batter_hand)

    def estimate_pitching_point(
        self,
        chain: List[BallDetection],
        ref_geom: PitchGeometry,
        pitch_geoms: Optional[Sequence[PitchGeometry]] = None,
        fps: float = 25.0,
    ) -> Optional[PitchingPointResult]:
        return self.estimator.estimate_from_chain(
            chain, ref_geom, pitch_geoms=pitch_geoms, fps=fps
        )

    # Backward-compatible method name kept for callers expecting fit_trajectory.
    def fit_trajectory(
        self,
        chain: List[BallDetection],
        ref_geom: PitchGeometry,
        pitch_geoms: Optional[Sequence[PitchGeometry]] = None,
        fps: float = 25.0,
        **_ignored,
    ) -> Optional[PitchingPointResult]:
        return self.estimate_pitching_point(chain, ref_geom, pitch_geoms=pitch_geoms, fps=fps)


class CricketTrajectoryPipeline:
    """High-level pitching analytics pipeline for individual or extracted delivery clips."""

    def __init__(
        self,
        ball_model_path: str = "ball_detector.pt",
        pitch_model_path: str = "pitch_detector.pt",
        ball_conf: float = 0.12,
        pitch_conf: float = 0.25,
        device: Optional[str] = None,
        bowler_type: str = "auto",
        batter_hand: str = "RHB",
    ):
        self.pitch_detector = PitchDetector(
            model_path=pitch_model_path,
            imgsz=640,
            conf=pitch_conf,
            device=device,
        )
        self.ball_tracker = PitchBallTracker(
            model_path=ball_model_path,
            imgsz=960,
            conf=ball_conf,
            device=device,
            bowler_type=bowler_type,
            batter_hand=batter_hand,
        )
        self.pitching_renderer = PitchingDetailsRenderer()
        self.processor = VideoDeliveryProcessor(
            pitch_detector=self.pitch_detector,
            ball_detector=self.ball_tracker.detector,
            estimator=self.ball_tracker.estimator,
        )

    @staticmethod
    def clean_annotated_frame(frame: np.ndarray) -> np.ndarray:
        return clean_annotated_frame(frame)

    def process_video(
        self,
        video_path: str,
        output_dir: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[Dict[str, object], Optional[PitchingPointResult]]:
        return self.processor.process_video(
            video_path, output_dir, progress_callback=progress_callback
        )


def run_self_test() -> None:
    """Validate pitch-plane projection and line/length classification without model weights."""
    geometry = PitchGeometry(
        bbox=(220.0, 100.0, 780.0, 900.0),
        raw_py1=100.0,
        top_y=145.0,
        bottom_y=900.0,
        top_left_x=390.0,
        top_right_x=610.0,
        bottom_left_x=220.0,
        bottom_right_x=780.0,
        stumps_center_top_x=512.0,
        stumps_center_bottom_x=500.0,
        inline_half_width_top=8.2,
        inline_half_width_bottom=25.0,
    )
    pitch_points = [
        (-PITCH_HALF_WIDTH_M, 0.0),
        (PITCH_HALF_WIDTH_M, 0.0),
        (-PITCH_HALF_WIDTH_M, PITCH_LENGTH_M),
        (PITCH_HALF_WIDTH_M, PITCH_LENGTH_M),
        (0.0, POPPING_CREASE_M),
        (-STUMPS_HALF_WIDTH_M, 0.0),
        (STUMPS_HALF_WIDTH_M, 0.0),
        (-STUMPS_HALF_WIDTH_M, PITCH_LENGTH_M),
        (STUMPS_HALF_WIDTH_M, PITCH_LENGTH_M),
    ]
    errors = []
    for x_m, y_m in pitch_points:
        image_x, image_y = geometry.pitch_to_image(x_m, y_m)
        recovered_x, recovered_y = geometry.image_to_pitch(image_x, image_y)
        errors.append(math.hypot(recovered_x - x_m, recovered_y - y_m))
    max_error = max(errors)
    if max_error >= 0.01:
        raise AssertionError(f"Homography round-trip error is {max_error:.6f} m (limit 0.01 m).")

    tracker = PitchBallTracker(model_path="")
    expected_zones = {
        0.8: "Full Toss",
        1.6: "Yorker",
        6.2: {"pace": "Good", "spin": "Short"},
        9.5: "Short",
    }
    for mode in ("pace", "spin"):
        for distance, expected in expected_zones.items():
            wanted = expected[mode] if isinstance(expected, dict) else expected
            actual = tracker.classify_length_zone(distance, mode)
            if actual != wanted:
                raise AssertionError(
                    f"{mode} at {distance:.1f} m classified as {actual}, expected {wanted}."
                )
        for hand, off_sign in (("RHB", -1.0), ("LHB", 1.0)):
            good_distance = 6.2
            x, y = geometry.pitch_to_image(off_sign * 0.20, good_distance)
            zone = tracker.classify_length_zone(good_distance, mode)
            line, corridor, _, lateral = tracker.classify_line_and_matrix(
                x, y, geometry, zone, batter_hand=hand
            )
            if line != "OUTSIDE OFF" or not corridor or abs(lateral - off_sign * 0.20) >= 0.01:
                raise AssertionError(
                    f"{hand} off-side corridor check failed for {mode}: "
                    f"line={line}, corridor={corridor}, offset={lateral:.3f} m."
                )

    for offset in (STUMPS_HALF_WIDTH_M, LBW_IN_LINE_HALF_WIDTH_M):
        if not tracker.is_lbw_pitching_in_line(offset):
            raise AssertionError(f"LBW in-line check rejected valid edge offset {offset:.4f} m.")
    if tracker.is_lbw_pitching_in_line(LBW_IN_LINE_HALF_WIDTH_M + 0.001):
        raise AssertionError("LBW in-line check accepted a ball wholly outside the line.")
    print(f"Self-test passed (max homography round-trip error {max_error:.6f} m).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="WicketTracker Ball Pitching-Point & Heatmap Analytics Pipeline"
    )
    parser.add_argument("--ball-model", type=str, default=resolve_model_path("ball_detector.pt"))
    parser.add_argument("--pitch-model", type=str, default=resolve_model_path("pitch_detector.pt"))
    parser.add_argument("--source", type=str, default="", help="Path to a cricket video file or directory of clips.")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--ball-conf", type=float, default=0.12)
    parser.add_argument("--pitch-conf", type=float, default=0.25)
    parser.add_argument("--bowler-type", type=str, default="auto", choices=["auto", "pace", "spin"])
    parser.add_argument("--batter-hand", type=str, default="RHB", choices=["RHB", "LHB"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--self-test", action="store_true", help="Run geometry and classification checks.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.source:
        parser.error("--source is required (unless --self-test is specified).")
    if os.path.isdir(args.source):
        video_files = []
        for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm"):
            video_files.extend(glob.glob(os.path.join(args.source, ext)))
        video_files = sorted(video_files)
    else:
        video_files = [args.source]

    if not video_files:
        print(f"[WARN] No video files found for source: {args.source}")
        sys.exit(1)

    pipeline = CricketTrajectoryPipeline(
        ball_model_path=args.ball_model,
        pitch_model_path=args.pitch_model,
        ball_conf=args.ball_conf,
        pitch_conf=args.pitch_conf,
        device=args.device,
        bowler_type=args.bowler_type,
        batter_hand=args.batter_hand,
    )

    session_deliveries: List[Tuple[str, PitchingPointResult]] = []
    for vid in video_files:
        stats, primary = pipeline.process_video(vid, args.output_dir)
        items = stats.get("_trajectories")
        if not isinstance(items, list):
            items = [primary] if primary is not None else []
        for index, item in enumerate(items, start=1):
            stem = Path(vid).stem
            delivery_name = stem if len(items) == 1 else f"{stem}_delivery_{index}"
            session_deliveries.append((delivery_name, item))
        printable_stats = {key: value for key, value in stats.items() if not key.startswith("_")}
        print(f"[ANALYSIS] {vid} -> {printable_stats}")

    if session_deliveries:
        pipeline.pitching_renderer.render_heatmap_analytics_dashboard(
            session_deliveries, args.output_dir
        )


__all__ = [
    "BALL_RADIUS_M",
    "BallDetection",
    "BounceDetector",
    "CricketTrajectoryPipeline",
    "HALFWAY_M",
    "LBW_IN_LINE_HALF_WIDTH_M",
    "LENGTH_ZONE_BOUNDARIES",
    "LENGTH_ZONE_NAMES",
    "LENGTH_ZONE_STYLES",
    "NumpyYOLOModel",
    "PITCH_HALF_WIDTH_M",
    "PITCH_LENGTH_M",
    "PITCH_WIDTH_M",
    "POPPING_CREASE_M",
    "PitchBallTracker",
    "PitchDetector",
    "PitchGeometry",
    "PitchingDetailsRenderer",
    "PitchingPointEstimator",
    "PitchingPointResult",
    "RETURN_CREASE_HALF_WIDTH_M",
    "STUMPS_HALF_WIDTH_M",
    "STUMPS_HEIGHT_M",
    "STUMPS_WIDTH_M",
    "TrajectoryModel",
    "WIDE_GUIDELINE_HALF_WIDTH_M",
    "build_broadcast_heatmap_lut",
    "draw_dashed_line",
    "draw_royal_blue_pitch_strip",
    "length_zones",
    "main",
    "render_broadcast_pitch_heatmap",
    "render_topdown_pitch_length_map",
    "run_self_test",
]


if __name__ == "__main__":
    main()