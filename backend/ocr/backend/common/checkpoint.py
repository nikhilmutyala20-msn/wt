"""Crash-safe progress checkpoints for long full-match runs.

A checkpoint records the last safely processed timestamp and immutable video
metadata. It is deliberately small and atomic. Full model/state serialization
is not attempted here; callers should resume with a configurable warm-up
window so the temporal fusion/chronology layers rebuild context from footage.
"""
from __future__ import annotations
import json, os, tempfile, time
from pathlib import Path

class CheckpointManager:
    def __init__(self, output_dir: str, every_seconds: float = 60.0, warmup_seconds: float = 60.0):
        self.path = Path(output_dir) / "checkpoint.json"
        self.every_seconds = max(10.0, float(every_seconds))
        self.warmup_seconds = max(0.0, float(warmup_seconds))
        self.last_written_video_ts = -1e9

    def should_write(self, video_ts: float) -> bool:
        return video_ts - self.last_written_video_ts >= self.every_seconds

    def write(self, *, video_path: str, video_ts: float, frame_no: int, video_duration: float,
              stats: dict, config: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "created_unix": time.time(),
            "video_path": os.path.abspath(video_path),
            "video_timestamp": round(float(video_ts), 3),
            "frame_no": int(frame_no),
            "video_duration": float(video_duration),
            "resume_from": max(0.0, float(video_ts) - self.warmup_seconds),
            "stats": stats,
            "config": config,
        }
        fd, tmp = tempfile.mkstemp(prefix="checkpoint_", suffix=".json", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, default=str)
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp, self.path)
            self.last_written_video_ts = float(video_ts)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def load(self) -> dict | None:
        if not self.path.exists():
            return None
        with self.path.open("r", encoding="utf-8") as f:
            return json.load(f)
