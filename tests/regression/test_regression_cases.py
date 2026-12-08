"""Regression tests locking critical fixes identified during the codebase audit."""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from pathlib import Path

from backend.length_classification import classify_length_zone
from backend.ocr.backend.full_match.chronology_engine import ChronologyEngine

try:
    import cv2  # noqa: F401
    import numpy as np  # noqa: F401

    HAS_CV_DEPS = True
except ImportError:
    HAS_CV_DEPS = False


@dataclass
class _Obs:
    score: tuple[int, int]
    over_ball: tuple[int, int]
    team: str = "IND"
    confidence: float = 0.92
    first_seen: float = 0.0
    text: str = ""
    score_alt: tuple[int, int] | None = None
    repaired: str | None = None


class TestRegressionCases(unittest.TestCase):
    def test_regression_pace_vs_spin_cutoff_divergence(self):
        self.assertEqual(classify_length_zone(4.5, "pace"), "Full")
        self.assertEqual(classify_length_zone(4.5, "spin"), "Good")
        self.assertEqual(classify_length_zone(6.2, "pace"), "Good")
        self.assertEqual(classify_length_zone(6.2, "spin"), "Short")

    def test_regression_first_ball_opening_wicket_synthesizes_zero_ball_anchor(self):
        eng = ChronologyEngine()
        cl = eng.classify(_Obs((0, 1), (0, 1), first_seen=42.0), 42.0)
        self.assertIn("first_ball_opening_wicket", cl.flags)
        b_state, w_state = cl.flags["first_ball_opening_wicket"]
        self.assertEqual((b_state.runs, b_state.wickets, b_state.over, b_state.ball), (0, 0, 0, 0))
        self.assertEqual((w_state.runs, w_state.wickets, w_state.over, w_state.ball), (0, 1, 0, 1))

    def test_regression_no_hawkeye_renderer_or_trajectory_curve_exports(self):
        import ast

        root = Path(__file__).resolve().parents[2]
        for rel in (
            "backend/ball_tracking_pipeline.py",
            "backend/heatmap/renderer.py",
            "backend/pitching_point/estimator.py",
        ):
            src = (root / rel).read_text(encoding="utf-8")
            tree = ast.parse(src)
            defined = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.ClassDef, ast.FunctionDef))
            }
            self.assertNotIn("HawkEyeRenderer", defined, rel)
            self.assertNotIn("_draw_3d_pearl_white_tube", defined, rel)
            self.assertNotIn("pre_bounce_pts", src, rel)

    @unittest.skipUnless(HAS_CV_DEPS, "Requires numpy and opencv-python")
    def test_regression_full_toss_and_lhb_symmetry(self):
        from backend.ball_detection import BallDetection
        from backend.ball_tracking import BounceDetector
        from backend.length_classification import classify_line_and_matrix
        from backend.pitch_detection import PitchGeometry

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
        # Monotonically decreasing y_m approaching < 1.22m without bounce peak -> full toss
        chain = [
            BallDetection(i, *geom.pitch_to_image(0.0, max(0.3, 14.0 - i * 2.0)), 8.0, 8.0, 0.9)
            for i in range(8)
        ]
        bounce = BounceDetector.detect_bounce(chain, geom)
        self.assertIsNotNone(bounce)
        self.assertTrue(bounce.is_full_toss)
        _, pitching_y_m = geom.image_to_pitch(bounce.bounce_x, bounce.bounce_y)
        self.assertLessEqual(pitching_y_m, 1.22)

        # RHB off side (-0.25m) vs LHB off side (+0.25m) mirror check
        px_rhb, py_rhb = geom.pitch_to_image(-0.25, 6.0)
        px_lhb, py_lhb = geom.pitch_to_image(0.25, 6.0)
        line_r, corr_r, _, _ = classify_line_and_matrix(px_rhb, py_rhb, geom, "Good", batter_hand="RHB")
        line_l, corr_l, _, _ = classify_line_and_matrix(px_lhb, py_lhb, geom, "Good", batter_hand="LHB")
        self.assertEqual(line_r, "OUTSIDE OFF")
        self.assertEqual(line_l, "OUTSIDE OFF")
        self.assertTrue(corr_r and corr_l)


if __name__ == "__main__":
    unittest.main()
