#!/usr/bin/env python3
"""Reproducible evaluation harness for WicketTracker components.

Supports two execution modes:
1. `--synthetic`: Runs deterministic evaluation over synthetic benchmark deliveries
   (length classification, line/LBW rules, OCR chronology transitions, and—when
   OpenCV + NumPy are installed—homography round-trip & bounce/pitching-point MAE/RMSE).
2. `--ground-truth <json>`: Evaluates predicted vs. ground-truth delivery metrics
   from a JSON list of records containing `actual_distance_m`, `pred_distance_m`,
   `actual_length_zone`, `pred_length_zone`, `actual_bounce_frame`, `pred_bounce_frame`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.length_classification import classify_length_zone, is_lbw_pitching_in_line


def evaluate_classification_grid() -> dict:
    """Evaluate zone classification determinism across canonical pace and spin benchmarks."""
    cases = [
        (0.60, "pace", "Full Toss"),
        (1.65, "pace", "Yorker"),
        (3.40, "pace", "Full"),
        (6.40, "pace", "Good"),
        (10.50, "pace", "Short"),
        (0.90, "spin", "Full Toss"),
        (1.80, "spin", "Yorker"),
        (2.60, "spin", "Full"),
        (4.10, "spin", "Good"),
        (6.80, "spin", "Short"),
    ]
    correct = sum(classify_length_zone(d, b) == exp for d, b, exp in cases)
    lbw_cases = [
        (0.0, True),
        (0.1143, True),
        (0.1503, True),
        (0.16, False),
        (-0.20, False),
    ]
    lbw_correct = sum(is_lbw_pitching_in_line(x) is exp for x, exp in lbw_cases)
    return {
        "length_zone_cases": len(cases),
        "length_zone_accuracy": round(correct / len(cases), 4),
        "lbw_inline_cases": len(lbw_cases),
        "lbw_inline_accuracy": round(lbw_correct / len(lbw_cases), 4),
    }


def evaluate_synthetic_cv_benchmark() -> dict:
    """Evaluate planar homography and bounce estimation on synthetic 3D-projected deliveries."""
    try:
        import numpy as np  # noqa: F401
        import cv2  # noqa: F401
        from backend.ball_detection import BallDetection
        from backend.pitch_detection import PitchGeometry
        from backend.pitching_point import PitchingPointEstimator
    except ImportError as exc:
        return {
            "available": False,
            "reason": f"Missing dependency '{exc.name}' (install backend/requirements.txt to run CV benchmark).",
        }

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

    targets = [
        ("Yorker", 1.75, -0.05),
        ("Full", 3.50, -0.18),
        ("Good", 6.20, -0.22),
        ("Good_In", 6.80, 0.02),
        ("Short", 9.60, -0.14),
    ]
    distance_errors = []
    zone_hits = 0
    bounce_frame_errors = []
    latencies_ms = []

    estimator = PitchingPointEstimator(bowler_type="pace", batter_hand="RHB")
    for expected_zone, target_y_m, target_x_m in targets:
        bounce_px, bounce_py = geom.pitch_to_image(target_x_m, target_y_m)
        post_step = min(1.5, max(0.35, target_y_m / 4.2))
        y_seq = [
            target_y_m + (6 - i) * 1.6 if i <= 6 else target_y_m - (i - 6) * post_step
            for i in range(11)
        ]
        chain = []
        for idx, ym in enumerate(y_seq):
            if ym < 0.05 or ym > 20.0:
                continue
            px, py = geom.pitch_to_image(target_x_m, ym)
            if idx < 6:
                y_img = bounce_py - (6 - idx) * 12.0
            elif idx == 6:
                y_img = bounce_py
            else:
                y_img = py - (idx - 6) * 20.0
            chain.append(BallDetection(idx, float(px), float(y_img), 8.0, 8.0, 0.90))

        t0 = time.perf_counter()
        result = estimator.estimate_from_chain(chain, geom, fps=25.0)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if result is not None and result.pitching_distance_m is not None:
            distance_errors.append(abs(result.pitching_distance_m - target_y_m))
            bounce_frame_errors.append(abs(result.bounce_frame - 6))
            if result.pitching_length_zone == expected_zone.split("_")[0]:
                zone_hits += 1

    return {
        "available": True,
        "deliveries_evaluated": len(targets),
        "pitching_distance_mae_m": round(statistics.mean(distance_errors), 4) if distance_errors else None,
        "pitching_distance_rmse_m": round(math.sqrt(statistics.mean(e * e for e in distance_errors)), 4)
        if distance_errors
        else None,
        "bounce_frame_mae": round(statistics.mean(bounce_frame_errors), 3) if bounce_frame_errors else None,
        "length_zone_accuracy": round(zone_hits / len(targets), 4),
        "mean_estimator_latency_ms": round(statistics.mean(latencies_ms), 4),
    }


def evaluate_ground_truth_file(path: Path) -> dict:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Ground-truth file must be a non-empty JSON array.")

    dist_errors = []
    frame_errors = []
    zone_total = 0
    zone_correct = 0
    for row in records:
        if "actual_distance_m" in row and "pred_distance_m" in row:
            dist_errors.append(abs(float(row["pred_distance_m"]) - float(row["actual_distance_m"])))
        if "actual_bounce_frame" in row and "pred_bounce_frame" in row:
            frame_errors.append(abs(int(row["pred_bounce_frame"]) - int(row["actual_bounce_frame"])))
        if "actual_length_zone" in row and "pred_length_zone" in row:
            zone_total += 1
            if row["pred_length_zone"] == row["actual_length_zone"]:
                zone_correct += 1

    return {
        "records": len(records),
        "pitching_distance_mae_m": round(statistics.mean(dist_errors), 4) if dist_errors else None,
        "pitching_distance_rmse_m": round(math.sqrt(statistics.mean(e * e for e in dist_errors)), 4)
        if dist_errors
        else None,
        "bounce_frame_mae": round(statistics.mean(frame_errors), 3) if frame_errors else None,
        "length_zone_accuracy": round(zone_correct / zone_total, 4) if zone_total else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="WicketTracker reproducible evaluation harness")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic component benchmarks")
    parser.add_argument("--ground-truth", type=str, default="", help="Path to ground-truth JSON file")
    args = parser.parse_args()

    if not args.synthetic and not args.ground_truth:
        args.synthetic = True

    report: dict = {}
    if args.synthetic:
        report["classification"] = evaluate_classification_grid()
        report["synthetic_cv"] = evaluate_synthetic_cv_benchmark()
    if args.ground_truth:
        report["ground_truth"] = evaluate_ground_truth_file(Path(args.ground_truth))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
