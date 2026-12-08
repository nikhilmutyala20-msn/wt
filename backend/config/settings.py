"""Environment settings, filesystem paths, and cricket pitch constants."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(
    os.environ.get("WICKETTRACKER_DATA_DIR") or (PROJECT_ROOT / "backend" / "data")
).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
ANALYSIS_DIR = DATA_DIR / "analyses"
MODEL_DIR = Path(
    os.environ.get("WICKETTRACKER_MODEL_DIR") or (PROJECT_ROOT / "backend" / "models")
).resolve()
WORK_DIR = Path(
    os.environ.get("WICKETTRACKER_WORK_DIR") or (Path(tempfile.gettempdir()) / "wickettracker_work")
).resolve()

DEFAULT_HOST = os.environ.get("WICKETTRACKER_HOST", "127.0.0.1")
DEFAULT_PORT = int(
    os.environ.get("WICKETTRACKER_PORT")
    or os.environ.get("DEFAULT_APP_PORT")
    or "3000"
)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
UPLOAD_MODES = {"single_clip", "full_match"}
MAX_CLIPS_PER_ANALYSIS = 20

MAX_UPLOAD_BYTES = int(os.environ.get("WICKETTRACKER_MAX_UPLOAD_BYTES") or str(5 * 1024**3))
FULL_MATCH_TIMEOUT_SECONDS = int(
    os.environ.get("WICKETTRACKER_FULL_MATCH_TIMEOUT_SECONDS") or str(4 * 60 * 60)
)
STALE_UPLOAD_MAX_AGE_SECONDS = (
    int(os.environ.get("WICKETTRACKER_STALE_UPLOAD_HOURS") or "24") * 3600
)

if MAX_UPLOAD_BYTES <= 0:
    raise ValueError("WICKETTRACKER_MAX_UPLOAD_BYTES must be positive.")
if FULL_MATCH_TIMEOUT_SECONDS <= 0:
    raise ValueError("WICKETTRACKER_FULL_MATCH_TIMEOUT_SECONDS must be positive.")

OUTPUT_ARTIFACT_NAMES = {
    "pitch_kde_heatmap_12_wickets.png",
    "output_2_topdown_pitch_length_map.png",
    "output_3_broadcast_and_length_zone_pitch_map.png",
    "line_length_matrix_heatmap.png",
    "coach_wicket_zone_heatmap_report.html",
}

# MCC standard pitch dimensions in meters.
PITCH_LENGTH_M = 20.12
PITCH_WIDTH_M = 3.05
PITCH_HALF_WIDTH_M = PITCH_WIDTH_M / 2.0
POPPING_CREASE_M = 1.22
RETURN_CREASE_HALF_WIDTH_M = 1.32
WIDE_GUIDELINE_HALF_WIDTH_M = 0.89
HALFWAY_M = PITCH_LENGTH_M / 2.0
STUMPS_WIDTH_M = 0.2286
STUMPS_HALF_WIDTH_M = STUMPS_WIDTH_M / 2.0
STUMPS_HEIGHT_M = 0.7112
BALL_RADIUS_M = 0.036
LBW_IN_LINE_HALF_WIDTH_M = STUMPS_HALF_WIDTH_M + BALL_RADIUS_M

# Shared pace/spin coaching pitching-length boundaries in meters from striker stumps.
LENGTH_ZONE_BOUNDARIES = {
    "pace": (0.0, POPPING_CREASE_M, 2.2, 5.0, 8.0, PITCH_LENGTH_M),
    "spin": (0.0, POPPING_CREASE_M, 2.2, 3.0, 5.2, PITCH_LENGTH_M),
}
LENGTH_ZONE_NAMES = ("Full Toss", "Yorker", "Full", "Good", "Short")
LENGTH_ZONE_STYLES = {
    "Full Toss": ((165, 195, 205), (30, 30, 30)),
    "Yorker": ((95, 220, 235), (20, 215, 240)),
    "Full": ((115, 205, 125), (50, 205, 70)),
    "Good": ((105, 130, 215), (45, 55, 220)),
    "Short": ((175, 125, 115), (185, 45, 25)),
}


def resolve_model_path(filename: str) -> str:
    """Resolve a detector weight file via WICKETTRACKER_MODEL_DIR or backend/models."""
    candidates = []
    env_dir = os.environ.get("WICKETTRACKER_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir) / filename)
    candidates.append(PROJECT_ROOT / "backend" / "models" / filename)
    candidates.append(Path(filename))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return str(candidates[0])
