"""Unit tests for centralized configuration and pitching length/LBW classification."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from backend.config import settings
from backend.length_classification import (
    classify_length_zone,
    is_lbw_pitching_in_line,
    length_zones,
)


class TestConfigSettings(unittest.TestCase):
    def test_mcc_pitch_constants_consistent(self):
        self.assertAlmostEqual(settings.PITCH_LENGTH_M, 20.12, places=6)
        self.assertAlmostEqual(settings.PITCH_WIDTH_M, 3.05, places=6)
        self.assertAlmostEqual(settings.PITCH_HALF_WIDTH_M, 1.525, places=6)
        self.assertAlmostEqual(settings.POPPING_CREASE_M, 1.22, places=6)
        self.assertAlmostEqual(
            settings.LBW_IN_LINE_HALF_WIDTH_M,
            settings.STUMPS_HALF_WIDTH_M + settings.BALL_RADIUS_M,
            places=6,
        )

    def test_resolve_model_path_prefers_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            weight_file = Path(tmp) / "custom_detector.pt"
            weight_file.write_bytes(b"stub")
            old_env = os.environ.get("WICKETTRACKER_MODEL_DIR")
            try:
                os.environ["WICKETTRACKER_MODEL_DIR"] = tmp
                resolved = settings.resolve_model_path("custom_detector.pt")
                self.assertEqual(Path(resolved), weight_file)
            finally:
                if old_env is None:
                    os.environ.pop("WICKETTRACKER_MODEL_DIR", None)
                else:
                    os.environ["WICKETTRACKER_MODEL_DIR"] = old_env

    def test_pitch_detector_weights_exist_on_disk(self):
        pitch_model = Path(settings.resolve_model_path("pitch_detector.pt"))
        self.assertTrue(pitch_model.is_file(), f"Missing {pitch_model}")
        self.assertGreater(pitch_model.stat().st_size, 1_000_000)


class TestLengthClassification(unittest.TestCase):
    def test_pace_vs_spin_zone_boundaries(self):
        pace = dict((name, (lo, hi)) for name, lo, hi, *_ in length_zones("pace"))
        spin = dict((name, (lo, hi)) for name, lo, hi, *_ in length_zones("spin"))
        self.assertEqual(pace["Full Toss"], (0.0, 1.22))
        self.assertEqual(pace["Yorker"], (1.22, 2.2))
        self.assertEqual(pace["Full"], (2.2, 5.0))
        self.assertEqual(pace["Good"], (5.0, 8.0))
        self.assertEqual(pace["Short"], (8.0, 20.12))

        self.assertEqual(spin["Full"], (2.2, 3.0))
        self.assertEqual(spin["Good"], (3.0, 5.2))
        self.assertEqual(spin["Short"], (5.2, 20.12))

    def test_classify_length_zone_valid_ranges(self):
        cases = [
            (0.0, "pace", "Full Toss"),
            (1.21, "pace", "Full Toss"),
            (1.22, "pace", "Yorker"),
            (2.19, "spin", "Yorker"),
            (2.2, "pace", "Full"),
            (4.99, "pace", "Full"),
            (5.0, "pace", "Good"),
            (6.2, "pace", "Good"),
            (6.2, "spin", "Short"),
            (4.5, "spin", "Good"),
            (4.5, "pace", "Full"),
            (8.0, "pace", "Short"),
            (20.12, "pace", "Short"),
            (25.0, "spin", "Short"),
        ]
        for dist, bowler, expected in cases:
            with self.subTest(dist=dist, bowler=bowler):
                self.assertEqual(classify_length_zone(dist, bowler), expected)

    def test_classify_length_zone_invalid_inputs(self):
        for bad in (-0.1, float("nan"), float("inf"), float("-inf"), None, "abc"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    classify_length_zone(bad, "pace")

    def test_is_lbw_pitching_in_line(self):
        limit = settings.LBW_IN_LINE_HALF_WIDTH_M
        self.assertTrue(is_lbw_pitching_in_line(0.0))
        self.assertTrue(is_lbw_pitching_in_line(settings.STUMPS_HALF_WIDTH_M))
        self.assertTrue(is_lbw_pitching_in_line(-limit))
        self.assertFalse(is_lbw_pitching_in_line(limit + 0.001))
        self.assertFalse(is_lbw_pitching_in_line(-(limit + 0.001)))
        self.assertFalse(is_lbw_pitching_in_line(float("nan")))


if __name__ == "__main__":
    unittest.main()
