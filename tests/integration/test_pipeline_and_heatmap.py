"""Integration tests verifying heatmap artifact rendering and synthetic delivery pipeline wiring."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.config import OUTPUT_ARTIFACT_NAMES

try:
    import cv2
    import matplotlib  # noqa: F401
    import numpy as np

    HAS_INTEGRATION_DEPS = True
except ImportError:
    HAS_INTEGRATION_DEPS = False


@unittest.skipUnless(HAS_INTEGRATION_DEPS, "Requires numpy, opencv-python, and matplotlib")
class TestHeatmapAndPipelineIntegration(unittest.TestCase):
    def test_render_heatmap_analytics_dashboard_generates_all_artifacts_and_escapes_html(self):
        from backend.heatmap import PitchingDetailsRenderer
        from backend.pitching_point import PitchingPointResult

        renderer = PitchingDetailsRenderer()
        deliveries = [
            (
                '<script>alert(1)</script>delivery_1',
                PitchingPointResult(
                    start_frame=5,
                    bounce_frame=10,
                    impact_frame=12,
                    end_frame=12,
                    bounce_pt=(500.0, 520.0),
                    end_pt=(500.0, 480.0),
                    pitching_distance_m=6.1,
                    pitching_length_zone="Good",
                    pitching_line="OUTSIDE OFF",
                    corridor_of_uncertainty=True,
                    matrix_18_cell="Good | Outside Off",
                    lateral_offset_m=-0.22,
                    batter_hand="RHB",
                    bowler_type="Pace",
                    lbw_pitching_in_line=False,
                    lbw_pitching_eligible=False,
                    is_full_toss=False,
                ),
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            renderer.render_heatmap_analytics_dashboard(deliveries, tmp, sample_type="deliveries")
            out_dir = Path(tmp)
            for name in OUTPUT_ARTIFACT_NAMES:
                artifact = out_dir / name
                self.assertTrue(artifact.is_file(), f"Missing artifact: {name}")
                self.assertGreater(artifact.stat().st_size, 0)
            html_report = (out_dir / "coach_wicket_zone_heatmap_report.html").read_text(encoding="utf-8")
            self.assertNotIn("<script>alert(1)</script>", html_report)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_report)

    def test_video_delivery_processor_with_synthetic_clip_and_stub_detectors(self):
        from backend.ball_detection import BallDetection
        from backend.pitch_detection import PitchGeometry
        from backend.pitching_point import PitchingPointEstimator
        from backend.video_processing import VideoDeliveryProcessor

        geom = PitchGeometry(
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

        class _StubPitchDetector:
            np_model = None

            def reset(self):
                pass

            def detect_raw_box_with_status(self, _frame):
                return np.array([220.0, 100.0, 780.0, 900.0], dtype=np.float32), True

            def estimate_geometry(self, _frame, raw_box=None, **_kwargs):
                return geom

        class _StubBallDetector:
            def __init__(self):
                self._ys = [17.0, 15.0, 13.0, 11.0, 9.0, 7.2, 5.8, 4.2, 2.8, 1.4, 0.2]
                _, self._bounce_py = geom.pitch_to_image(-0.18, self._ys[6])

            def detect_in_pitch_corridor(self, _frame, frame_idx, _geom):
                if frame_idx >= len(self._ys):
                    return []
                px, py = geom.pitch_to_image(-0.18, self._ys[frame_idx])
                if frame_idx < 6:
                    y_img = self._bounce_py - (6 - frame_idx) * 12.0
                elif frame_idx == 6:
                    y_img = self._bounce_py
                else:
                    y_img = py - (frame_idx - 6) * 20.0
                return [BallDetection(frame_idx, float(px), float(y_img), 8.0, 8.0, 0.9)]

        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "synthetic_delivery.mp4"
            out_dir = Path(tmp) / "out"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25.0,
                (1000, 1000),
            )
            blank = np.zeros((1000, 1000, 3), dtype=np.uint8)
            for _ in range(14):
                writer.write(blank)
            writer.release()

            processor = VideoDeliveryProcessor(
                pitch_detector=_StubPitchDetector(),
                ball_detector=_StubBallDetector(),
                estimator=PitchingPointEstimator(bowler_type="pace", batter_hand="RHB"),
            )
            stats, primary = processor.process_video(str(video_path), str(out_dir))
            self.assertIsNotNone(primary)
            self.assertGreaterEqual(stats["delivery_count"], 1)
            self.assertIn(stats["pitching_length_zone"], ("Good", "Full", "Yorker", "Short", "Full Toss"))


if __name__ == "__main__":
    unittest.main()
