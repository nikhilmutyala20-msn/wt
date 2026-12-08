"""Session, upload, analysis artifact, and storage management helpers."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from urllib.parse import quote

from backend.config import settings

UPLOAD_DIR: Path = settings.UPLOAD_DIR
ANALYSIS_DIR: Path = settings.ANALYSIS_DIR


def configure_data_dir(data_dir: str | Path) -> None:
    """Update the upload and analysis root directories (useful in tests and isolated runs)."""
    global UPLOAD_DIR, ANALYSIS_DIR
    root = Path(data_dir).resolve()
    UPLOAD_DIR = root / "uploads"
    ANALYSIS_DIR = root / "analyses"


class APIError(Exception):
    """Structured HTTP error raised during request validation or pipeline execution."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = int(status)


def is_output_artifact(filename: str) -> bool:
    return filename in settings.OUTPUT_ARTIFACT_NAMES


def artifact_links(analysis_id: str, output_dir: Path) -> dict[str, str]:
    if not output_dir.is_dir():
        return {}
    return {
        path.name: f"/api/analyses/{analysis_id}/artifacts/{quote(path.name, safe='')}"
        for path in sorted(output_dir.iterdir(), key=lambda item: item.name.lower())
        if path.is_file() and is_output_artifact(path.name)
    }


def session_directory(mode: str, session_id: str) -> Path:
    if mode not in settings.UPLOAD_MODES:
        raise APIError(400, "Choose a valid upload mode.")
    try:
        normalized_id = uuid.UUID(session_id).hex
    except (ValueError, TypeError, AttributeError) as exc:
        raise APIError(400, "A valid upload session ID is required.") from exc
    return UPLOAD_DIR / mode / normalized_id


def create_upload_session(mode: str) -> dict[str, str]:
    if mode not in settings.UPLOAD_MODES:
        raise APIError(400, "Choose a valid upload mode.")
    session_id = uuid.uuid4().hex
    session_dir = session_directory(mode, session_id)
    session_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "session_id": session_id,
        "mode": mode,
        "created_at": time.time(),
    }
    (session_dir / "session.json").write_text(json.dumps(metadata), encoding="utf-8")
    return {"session_id": session_id, "mode": mode}


def read_session_metadata(mode: str, session_id: str) -> tuple[Path, dict]:
    session_dir = session_directory(mode, session_id)
    metadata_path = session_dir / "session.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise APIError(404, "Upload session not found. Start a new session and retry.") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise APIError(500, "Upload session metadata is invalid.") from exc
    if metadata.get("session_id") != session_dir.name or metadata.get("mode") != mode:
        raise APIError(404, "Upload session not found. Start a new session and retry.")
    return session_dir, metadata


def list_session_uploads(mode: str, session_id: str) -> list[dict[str, str | int]]:
    session_dir, _ = read_session_metadata(mode, session_id)
    listed: list[dict[str, str | int]] = []
    for path in session_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in settings.VIDEO_EXTENSIONS:
            continue
        try:
            upload_id = uuid.UUID(path.stem).hex
            metadata = json.loads((session_dir / f"{upload_id}.json").read_text(encoding="utf-8"))
        except (ValueError, OSError, json.JSONDecodeError):
            continue
        filename = metadata.get("filename")
        if not isinstance(filename, str) or not filename:
            continue
        if (
            metadata.get("upload_id") != upload_id
            or metadata.get("mode") != mode
            or metadata.get("session_id") != session_dir.name
        ):
            continue
        listed.append({
            "upload_id": upload_id,
            "filename": filename,
            "size_bytes": path.stat().st_size,
        })
    return sorted(listed, key=lambda upload: (str(upload["filename"]).lower(), str(upload["upload_id"])))


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def cleanup_session_uploads(mode: str, session_id: str) -> int:
    """Remove uploaded video files for a session after analysis completes."""
    try:
        session_dir = session_directory(mode, session_id)
    except APIError:
        return 0
    if not session_dir.is_dir():
        return 0
    freed = dir_size_bytes(session_dir)
    shutil.rmtree(session_dir, ignore_errors=True)
    return freed


def purge_stale_uploads(max_age_seconds: int | None = None) -> dict[str, int]:
    """Delete abandoned upload sessions older than max_age_seconds."""
    max_age = settings.STALE_UPLOAD_MAX_AGE_SECONDS if max_age_seconds is None else int(max_age_seconds)
    now = time.time()
    removed_sessions = 0
    freed_bytes = 0
    if not UPLOAD_DIR.is_dir():
        return {"removed_sessions": 0, "freed_bytes": 0}
    for mode_dir in UPLOAD_DIR.iterdir():
        if not mode_dir.is_dir():
            continue
        for session_dir in mode_dir.iterdir():
            if not session_dir.is_dir():
                continue
            try:
                mtime = session_dir.stat().st_mtime
                if now - mtime >= max_age:
                    freed_bytes += dir_size_bytes(session_dir)
                    shutil.rmtree(session_dir, ignore_errors=True)
                    removed_sessions += 1
            except OSError:
                continue
    return {"removed_sessions": removed_sessions, "freed_bytes": freed_bytes}


def storage_summary() -> dict[str, int]:
    analysis_count = 0
    if ANALYSIS_DIR.is_dir():
        analysis_count = sum(
            1
            for d in ANALYSIS_DIR.iterdir()
            if d.is_dir() and (d / "analysis_summary.json").is_file()
        )
    upload_sessions = 0
    if UPLOAD_DIR.is_dir():
        for mode_dir in UPLOAD_DIR.iterdir():
            if mode_dir.is_dir():
                upload_sessions += sum(1 for d in mode_dir.iterdir() if d.is_dir())
    return {
        "uploads_bytes": dir_size_bytes(UPLOAD_DIR),
        "analyses_bytes": dir_size_bytes(ANALYSIS_DIR),
        "upload_sessions": upload_sessions,
        "analysis_count": analysis_count,
    }


def list_saved_analyses() -> list[dict]:
    analyses: list[dict] = []
    if not ANALYSIS_DIR.is_dir():
        return analyses
    for output_dir in sorted(
        (item for item in ANALYSIS_DIR.iterdir() if item.is_dir()),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    ):
        summary_path = output_dir / "analysis_summary.json"
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            continue
        if not isinstance(summary, dict):
            continue
        try:
            uuid.UUID(str(summary.get("analysis_id")))
        except (ValueError, AttributeError, TypeError):
            continue
        analyses.append({
            "analysis_id": summary["analysis_id"],
            "mode": summary.get("mode"),
            "created_at": summary.get("created_at"),
            "delivery_count": summary.get("delivery_count", 0),
            "skipped_count": summary.get("skipped_count", 0),
            "artifacts": summary.get("artifacts", {}),
        })
    return analyses


def delete_analysis_dir(raw_analysis_id: str) -> str:
    try:
        analysis_id = uuid.UUID(raw_analysis_id).hex
    except ValueError as exc:
        raise APIError(404, "Analysis not found.") from exc
    base = ANALYSIS_DIR.resolve()
    target = (base / analysis_id).resolve()
    if target.parent != base or not target.is_dir():
        raise APIError(404, "Analysis not found.")
    shutil.rmtree(target, ignore_errors=True)
    return analysis_id
