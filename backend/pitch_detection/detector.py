"""Cricket pitch detection and perspective geometry stabilization."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from backend.config import PITCH_LENGTH_M, PITCH_WIDTH_M, POPPING_CREASE_M, STUMPS_HALF_WIDTH_M
from backend.inference import load_yolo_backend
from backend.pitch_detection.geometry import PitchGeometry


class PitchDetector:
    """Executes `pitch_detector.pt` (`Cricket_pitch`) and stabilizes pitch geometry."""

    def __init__(
        self,
        model_path: str,
        imgsz: int = 640,
        conf: float = 0.25,
        device: Optional[str] = None,
        ema_alpha: float = 0.22,
    ):
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.ema_alpha = ema_alpha
        self.ultra_model, self.np_model = load_yolo_backend(model_path)
        self._smoothed_box: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._smoothed_box = None

    @staticmethod
    def _detect_scoreboard_top_y(frame: np.ndarray) -> float:
        h, _ = frame.shape[:2]
        gray = cv2.cvtColor(frame[int(0.80 * h) :, :], cv2.COLOR_BGR2GRAY)
        row_means = np.mean(gray, axis=1)
        dark_rows = np.where(row_means < 38.0)[0]
        if len(dark_rows) > 8:
            return float(int(0.80 * h) + int(dark_rows[0]) - 3)
        return float(h - 4)

    @staticmethod
    def is_valid_pitch_box(box: np.ndarray, w: int, h: int) -> bool:
        """Reject false pitch detections on close-up player shots or crowd banners."""
        px1, py1, px2, py2 = box
        pw, ph = px2 - px1, py2 - py1
        if pw < 0.14 * w or pw > 0.82 * w:
            return False
        if ph < 0.22 * h or py1 < 0.12 * h or py2 < 0.55 * h:
            return False
        return True

    def detect_raw_box_with_status(self, frame: np.ndarray) -> Tuple[np.ndarray, bool]:
        h, w = frame.shape[:2]
        box = None
        if self.ultra_model is not None:
            res = self.ultra_model.predict(
                frame, imgsz=self.imgsz, conf=self.conf, verbose=False, device=self.device
            )
            if len(res) > 0 and res[0].boxes is not None and len(res[0].boxes) > 0:
                confs = res[0].boxes.conf.cpu().numpy()
                xyxy = res[0].boxes.xyxy.cpu().numpy()
                for idx in np.argsort(-confs):
                    cand = xyxy[int(idx)].astype(np.float64)
                    if self.is_valid_pitch_box(cand, w, h):
                        box = cand
                        break
        elif self.np_model is not None:
            np_imgsz = min(self.imgsz, 416)
            xyxy, confs = self.np_model.predict(
                frame, imgsz=np_imgsz, conf=min(self.conf, 0.20), auto_rect=True
            )
            if len(xyxy) > 0:
                for idx in np.argsort(-confs):
                    cand = xyxy[int(idx)].astype(np.float64)
                    if self.is_valid_pitch_box(cand, w, h):
                        box = cand
                        break

        if box is not None:
            return box, True
        if self._smoothed_box is not None:
            return self._smoothed_box.copy(), False
        return np.array([0.28 * w, 0.36 * h, 0.72 * w, 0.86 * h], dtype=np.float64), (
            self.ultra_model is None and self.np_model is None
        )

    def detect_raw_box(self, frame: np.ndarray) -> np.ndarray:
        box, _ = self.detect_raw_box_with_status(frame)
        return box

    @staticmethod
    def detect_crease_and_stump_anchor(
        frame: np.ndarray,
        box: np.ndarray,
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Find the popping crease and stump center/base anchors inside the pitch ROI."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = np.asarray(box, dtype=np.float64)
        x1, x2 = int(np.clip(x1, 0, w - 1)), int(np.clip(x2, 0, w))
        y1, y2 = int(np.clip(y1, 0, h - 1)), int(np.clip(y2, 0, h))
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None, None, None

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 130)
        roi_h, roi_w = gray.shape
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180.0,
            threshold=max(20, int(0.12 * roi_w)),
            minLineLength=max(24, int(0.35 * roi_w)),
            maxLineGap=max(8, int(0.04 * roi_w)),
        )

        crease_y = None
        stump_x = None
        horizontal = []
        vertical = []
        if lines is not None:
            for xa, ya, xb, yb in np.asarray(lines).reshape(-1, 4):
                xa, ya, xb, yb = map(float, (xa, ya, xb, yb))
                dx, dy = xb - xa, yb - ya
                length = float(np.hypot(dx, dy))
                if length <= 0:
                    continue
                angle = abs(np.degrees(np.arctan2(dy, dx)))
                if min(angle, 180.0 - angle) <= 5.0 and ya <= 0.48 * roi_h:
                    horizontal.append((length, 0.5 * (ya + yb)))
                if angle >= 82.0 and abs(0.5 * (xa + xb) - roi_w / 2.0) <= 0.16 * roi_w:
                    if min(ya, yb) <= 0.20 * roi_h and max(ya, yb) <= 0.48 * roi_h:
                        vertical.append((length, 0.5 * (xa + xb), max(ya, yb)))

        if horizontal:
            crease_candidates = [item for item in horizontal if item[0] >= 0.45 * roi_w]
            if crease_candidates:
                crease_y = y1 + max(crease_candidates, key=lambda item: item[0])[1]
        if vertical:
            strongest = sorted(vertical, reverse=True)[:6]
            stump_x = x1 + float(np.median([item[1] for item in strongest]))
            stump_base_y = y1 + float(np.median([item[2] for item in strongest]))
        else:
            stump_base_y = None
        return crease_y, stump_x, stump_base_y

    def estimate_geometry(
        self,
        frame: np.ndarray,
        raw_box: Optional[np.ndarray] = None,
        baseline_width: Optional[float] = None,
        baseline_height: Optional[float] = None,
    ) -> PitchGeometry:
        if raw_box is None:
            raw_box = self.detect_raw_box(frame)

        if self._smoothed_box is None:
            self._smoothed_box = raw_box.copy()
        else:
            self._smoothed_box = (
                self.ema_alpha * raw_box + (1.0 - self.ema_alpha) * self._smoothed_box
            )

        px1, py1, px2, py2 = self._smoothed_box
        scoreboard_y = self._detect_scoreboard_top_y(frame)
        py2_clamped = min(float(py2), scoreboard_y)
        pw = max(40.0, float(px2 - px1))
        ph_vis = max(40.0, float(py2_clamped - py1))

        zoom = 1.0
        if baseline_width is not None and baseline_width > 40.0:
            zoom = max(1.0, pw / float(baseline_width))
        if zoom > 1.05 and baseline_height is not None and baseline_height > 40.0:
            ph_full = max(ph_vis, float(baseline_height) * zoom)
            bot_w = float(baseline_width) * zoom
        else:
            ph_full = ph_vis
            bot_w = pw

        crease_y, detected_stumps_x, detected_stump_base_y = self.detect_crease_and_stump_anchor(
            frame,
            np.array([px1, py1, px2, py2_clamped], dtype=np.float64),
        )
        stumps_base_y = float(
            detected_stump_base_y
            if detected_stump_base_y is not None and py1 <= detected_stump_base_y <= py1 + 0.25 * ph_full
            else (
                crease_y - POPPING_CREASE_M * ph_full / PITCH_LENGTH_M
                if crease_y is not None and py1 <= crease_y <= py1 + 0.25 * ph_full
                else py1 + 0.055 * ph_full
            )
        )
        center_top_x = (
            float(detected_stumps_x) if detected_stumps_x is not None else 0.5 * (px1 + px2)
        )
        top_width = 0.84 * bot_w
        top_left_x = center_top_x - top_width / 2.0
        top_right_x = center_top_x + top_width / 2.0
        center_bottom_x = 0.5 * (px1 + px2)
        bottom_y_virtual = max(float(py2_clamped), float(py1) + ph_full)

        return PitchGeometry(
            bbox=(float(px1), float(py1), float(px2), float(py2_clamped)),
            raw_py1=float(py1),
            top_y=stumps_base_y,
            bottom_y=bottom_y_virtual,
            top_left_x=float(top_left_x),
            top_right_x=float(top_right_x),
            bottom_left_x=float(center_bottom_x - bot_w / 2.0),
            bottom_right_x=float(center_bottom_x + bot_w / 2.0),
            stumps_center_top_x=center_top_x,
            stumps_center_bottom_x=center_bottom_x,
            inline_half_width_top=float((STUMPS_HALF_WIDTH_M / PITCH_WIDTH_M) * top_width),
            inline_half_width_bottom=float((STUMPS_HALF_WIDTH_M / PITCH_WIDTH_M) * bot_w),
            visible_length_m=PITCH_LENGTH_M,
        )
