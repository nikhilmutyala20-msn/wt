"""Unit tests for pitch geometry, internal ball tracking, bounce detection, and pitching point estimation."""

from __future__ import annotations

import unittest

try:
    import cv2  # noqa: F401
    import numpy as np

    HAS_CV_DEPS = True
except ImportError:
    HAS_CV_DEPS = False


@unittest.skipUnless(HAS_CV_DEPS, "Requires numpy and opencv-python")
class TestPitchAndTracking(unittest.TestCase):
    def _sample_geometry(self):
        from backend.pitch_detection import PitchGeometry

        return PitchGeometry(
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

    def test_pitch_homography_round_trip(self):
        from backend.config import PITCH_HALF_WIDTH_M, PITCH_LENGTH_M, POPPING_CREASE_M

        geom = self._sample_geometry()
        for x_m, y_m in [
            (-PITCH_HALF_WIDTH_M, 0.0),
            (PITCH_HALF_WIDTH_M, 0.0),
            (-PITCH_HALF_WIDTH_M, PITCH_LENGTH_M),
            (PITCH_HALF_WIDTH_M, PITCH_LENGTH_M),
            (0.0, POPPING_CREASE_M),
            (-0.20, 6.20),
        ]:
            px, py = geom.pitch_to_image(x_m, y_m)
            rx, ry = geom.image_to_pitch(px, py)
            self.assertLess(abs(rx - x_m), 1e-3)
            self.assertLess(abs(ry - y_m), 1e-3)

    def test_pitch_box_validation(self):
        from backend.pitch_detection import PitchDetector

        self.assertTrue(PitchDetector.is_valid_pitch_box((400, 180, 880, 680), 1280, 720))
        self.assertFalse(PitchDetector.is_valid_pitch_box((10, 10, 30, 30), 1280, 720))
        self.assertFalse(PitchDetector.is_valid_pitch_box((0, 0, 1280, 720), 1280, 720))

    def test_internal_tracking_and_bounce_estimation(self):
        from backend.ball_detection import BallDetection
        from backend.ball_tracking import BounceDetector, InternalBallTracker
        from backend.pitching_point import PitchingPointEstimator

        geom = self._sample_geometry()
        target_pitch_m = 6.20
        target_lat_m = -0.20
        bounce_px, bounce_py = geom.pitch_to_image(target_lat_m, target_pitch_m)
        # Construct realistic 11-frame delivery approaching striker at y_m=0 and bouncing at target_pitch_m=6.20
        pitch_y_seq = [17.0, 15.2, 13.4, 11.6, 9.8, 8.0, target_pitch_m, 4.6, 3.0, 1.5, 0.2]
        dets = []
        for idx, ym in enumerate(pitch_y_seq):
            px, py = geom.pitch_to_image(target_lat_m, ym)
            # In image Y, ball descends down toward bounce_py before bounce, hits bounce_py at idx=6, then rebounds upward.
            if idx < 6:
                y_img = bounce_py - (6 - idx) * 12.0
            elif idx == 6:
                y_img = bounce_py
            else:
                y_img = py - (idx - 6) * 20.0
            dets.append(
                BallDetection(
                    frame_idx=idx,
                    x=float(px),
                    y=float(y_img),
                    w=8.0,
                    h=8.0,
                    conf=0.85,
                )
            )
        # Inject one obvious spatial outlier
        dets.append(BallDetection(frame_idx=5, x=980.0, y=250.0, w=8.0, h=8.0, conf=0.30))

        chain = InternalBallTracker.select_clean_delivery_chain(dets)
        self.assertGreaterEqual(len(chain), 8)
        self.assertTrue(all(d.x < 800.0 for d in chain))

        bounce = BounceDetector.detect_bounce(chain, geom)
        self.assertIsNotNone(bounce)
        self.assertFalse(bounce.is_full_toss)
        _, pitching_y_m = geom.image_to_pitch(bounce.bounce_x, bounce.bounce_y)
        self.assertLessEqual(abs(pitching_y_m - target_pitch_m), 1.0)

        est = PitchingPointEstimator(bowler_type="pace", batter_hand="RHB").estimate_from_chain(
            chain, geom, fps=25.0
        )
        self.assertIsNotNone(est)
        self.assertEqual(est.pitching_line, "OUTSIDE OFF")
        self.assertTrue(est.corridor_of_uncertainty)
        self.assertFalse(hasattr(est, "pre_bounce_pts"))
        self.assertFalse(hasattr(est, "post_bounce_pts"))

    def test_camera_cut_segmentation(self):
        from backend.ball_detection import BallDetection
        from backend.ball_tracking import InternalBallTracker

        dets = [
            BallDetection(frame_idx=i, x=500.0, y=300.0 + i * 10.0, w=8.0, h=8.0, conf=0.8)
            for i in range(0, 8)
        ] + [
            BallDetection(frame_idx=i, x=500.0, y=300.0 + (i - 30) * 10.0, w=8.0, h=8.0, conf=0.8)
            for i in range(30, 38)
        ]
        chains = InternalBallTracker.segment_all_deliveries_in_video(
            dets, min_chain_len=5, min_frame_gap=10, camera_cut_frames=[20]
        )
        self.assertEqual(len(chains), 2)


if __name__ == "__main__":
    unittest.main()
