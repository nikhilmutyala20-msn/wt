"""Pitch-corridor cricket ball detector using YOLO weights or NumPy fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from backend.inference import load_yolo_backend
from backend.pitch_detection import PitchGeometry


@dataclass
class BallDetection:
    frame_idx: int
    x: float
    y: float
    w: float
    h: float
    conf: float


class BallDetector:
    """Detects cricket ball candidates inside the active pitch corridor ROI."""

    def __init__(
        self,
        model_path: str,
        imgsz: int = 960,
        conf: float = 0.12,
        iou: float = 0.5,
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.ultra_model, self.np_model = load_yolo_backend(model_path)

    def detect_in_pitch_corridor(
        self,
        frame: np.ndarray,
        frame_idx: int,
        pitch_geom: PitchGeometry,
    ) -> List[BallDetection]:
        h, w = frame.shape[:2]
        px1, py1, px2, py2 = pitch_geom.bbox
        pw = max(40.0, px2 - px1)
        ph = max(40.0, py2 - py1)
        cx = 0.5 * (px1 + px2)

        rx1 = max(0, int(cx - 0.36 * pw))
        rx2 = min(w, int(cx + 0.36 * pw))
        ry1 = max(0, int(py1 - 0.25 * ph))
        ry2 = min(h, int(py2 + 0.05 * ph))

        roi = frame[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            return []

        dets: List[BallDetection] = []
        if self.ultra_model is not None:
            res = self.ultra_model.predict(
                roi, imgsz=640, conf=self.conf, iou=self.iou, verbose=False, device=self.device
            )
            if len(res) > 0 and res[0].boxes is not None:
                xywh = res[0].boxes.xywh.cpu().numpy()
                confs = res[0].boxes.conf.cpu().numpy()
                for (bx, by, bw, bh), c in zip(xywh, confs):
                    dets.append(
                        BallDetection(
                            frame_idx=frame_idx,
                            x=float(bx) + rx1,
                            y=float(by) + ry1,
                            w=float(bw),
                            h=float(bh),
                            conf=float(c),
                        )
                    )
        elif self.np_model is not None:
            xyxy, confs = self.np_model.predict(
                roi, imgsz=640, conf=self.conf, iou=self.iou, auto_rect=True
            )
            for (x1, y1, x2, y2), c in zip(xyxy, confs):
                bw, bh = float(x2 - x1), float(y2 - y1)
                dets.append(
                    BallDetection(
                        frame_idx=frame_idx,
                        x=float(0.5 * (x1 + x2)) + rx1,
                        y=float(0.5 * (y1 + y2)) + ry1,
                        w=bw,
                        h=bh,
                        conf=float(c),
                    )
                )
        return dets
