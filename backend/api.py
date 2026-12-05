#!/usr/bin/env python3
"""Local HTTP API for uploading clips and running the cricket tracking pipeline."""

from __future__ import annotations

import json
import gc
import logging
import math
import mimetypes
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("WICKETTRACKER_DATA_DIR", PROJECT_ROOT / "backend" / "data")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
ANALYSIS_DIR = DATA_DIR / "analyses"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
UPLOAD_MODES = {"single_clip", "full_match"}
MAX_UPLOAD_BYTES = int(os.environ.get("WICKETTRACKER_MAX_UPLOAD_BYTES", str(5 * 1024**3)))
FULL_MATCH_TIMEOUT_SECONDS = int(
    os.environ.get("WICKETTRACKER_FULL_MATCH_TIMEOUT_SECONDS", str(4 * 60 * 60))
)
if MAX_UPLOAD_BYTES <= 0:
    raise ValueError("WICKETTRACKER_MAX_UPLOAD_BYTES must be positive.")
if FULL_MATCH_TIMEOUT_SECONDS <= 0:
    raise ValueError("WICKETTRACKER_FULL_MATCH_TIMEOUT_SECONDS must be positive.")
MAX_CLIPS_PER_ANALYSIS = 20
OUTPUT_ARTIFACT_NAMES = {
    "pitch_kde_heatmap_12_wickets.png",
    "output_2_topdown_pitch_length_map.png",
    "output_3_broadcast_and_length_zone_pitch_map.png",
    "line_length_matrix_heatmap.png",
    "coach_wicket_zone_heatmap_report.html",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("wickettracker.api")
ANALYSIS_LOCK = threading.Lock()
ANALYSIS_JOBS_LOCK = threading.Lock()
ANALYSIS_JOBS: dict[str, dict] = {}
PIPELINE = None
STALE_UPLOAD_MAX_AGE_SECONDS = int(
    os.environ.get("WICKETTRACKER_STALE_UPLOAD_HOURS", "24")
) * 3600


def _release_pipeline_memory() -> None:
    global PIPELINE
    PIPELINE = None
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class APIError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status


def _full_match_ocr_command(
    ocr_root: Path,
    video_path: str,
    output_dir: Path,
    use_gpu: bool,
    progress_file: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(ocr_root / "main.py"),
        "--video", video_path,
        "--output-dir", str(output_dir),
    ]
    command.append("--require-gpu" if use_gpu else "--cpu")
    if progress_file is not None:
        command.extend(["--progress-file", str(progress_file)])
    return command


def _read_pipeline():
    global PIPELINE
    if PIPELINE is None:
        model_dir = Path(
            os.environ.get(
                "WICKETTRACKER_MODEL_DIR",
                PROJECT_ROOT / "backend" / "models",
            )
        ).resolve()
        pitch_weights = model_dir / "pitch_detector.pt"
        ball_weights = model_dir / "ball_detector.pt"
        missing = [path for path in (pitch_weights, ball_weights) if not path.is_file()]
        if missing:
            names = ", ".join(str(path) for path in missing)
            raise APIError(503, f"Required model weights are missing: {names}")

        sys.path.insert(0, str(PROJECT_ROOT))
        try:
            from backend.ball_tracking_pipeline import CricketTrajectoryPipeline
        except ModuleNotFoundError as exc:
            raise APIError(
                503,
                f"Backend dependency '{exc.name}' is not installed. Run pip install -r backend/requirements.txt.",
            ) from exc

        PIPELINE = CricketTrajectoryPipeline(
            pitch_model_path=str(pitch_weights),
            ball_model_path=str(ball_weights),
        )
    return PIPELINE


def _optional_text(value) -> str | None:
    return None if value is None else str(value)


def _optional_float(value) -> float | None:
    if value is None:
        return None
    try:
        converted = float(value)
        if not math.isfinite(converted):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return converted


def _persist_ocr_diagnostics(ocr_dir: Path, output_dir: Path, manifest: list) -> dict:
    diagnostics_dir = output_dir / "ocr_diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_filenames = (
        "clip_manifest.json",
        "events.json",
        "run_report.json",
        "review_queue.json",
        "chronology.json",
        "runtime.json",
    )
    copied = []
    for filename in diagnostic_filenames:
        source = ocr_dir / filename
        if source.is_file():
            shutil.copy2(source, diagnostics_dir / filename)
            copied.append(filename)

    rows = [row for row in manifest if isinstance(row, dict)]
    accepted_count = sum(
        row.get("clip_kind") == "confirmed" and row.get("validation") == "VERIFIED"
        for row in rows
    )
    confirmed_count = sum(row.get("clip_kind") == "confirmed" for row in rows)
    validation_counts = {}
    for row in rows:
        validation = str(row.get("validation") or "MISSING")
        validation_counts[validation] = validation_counts.get(validation, 0) + 1

    reasons = []
    for row in rows:
        for reason in row.get("reasons", []) if isinstance(row.get("reasons"), list) else []:
            if isinstance(reason, str) and reason and reason not in reasons:
                reasons.append(reason)
    report_path = ocr_dir / "run_report.json"
    report = {}
    if report_path.is_file():
        try:
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(report_data, dict):
                report = {
                    key: report_data[key]
                    for key in ("trust", "reasons", "innings", "clips_by_validation", "scoreboard_visible_fraction")
                    if key in report_data
                }
        except (OSError, json.JSONDecodeError):
            logger.warning("Could not read OCR run report at %s", report_path)

    try:
        events = json.loads((ocr_dir / "events.json").read_text(encoding="utf-8"))
        event_count = len(events) if isinstance(events, list) else None
    except (OSError, json.JSONDecodeError):
        event_count = None

    summary = {
        "event_count": event_count,
        "manifest_count": len(rows),
        "confirmed_clip_count": confirmed_count,
        "confirmed_verified_clip_count": accepted_count,
        "clip_validation_counts": validation_counts,
        "reasons": reasons[:10],
        "run_report": report,
        "copied_reports": copied,
    }
    (diagnostics_dir / "ocr_diagnostics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return {**summary, "directory": str(diagnostics_dir)}


def _track_deliveries(
    pipeline,
    video_path: str,
    output_dir: Path,
    clip_name: str,
    progress_callback=None,
):
    if progress_callback is None:
        stats, trajectory = pipeline.process_video(video_path, str(output_dir))
    else:
        stats, trajectory = pipeline.process_video(
            video_path,
            str(output_dir),
            progress_callback=progress_callback,
        )
    trajectories = stats.get("_trajectories")
    if not isinstance(trajectories, list):
        trajectories = [trajectory] if trajectory is not None else []
    results = []
    for index, item in enumerate(trajectories, start=1):
        delivery_name = clip_name if len(trajectories) == 1 else f"{clip_name} - delivery {index}"
        delivery = {
            "clip_name": delivery_name,
            "pitching_distance_m": (
                round(_optional_float(getattr(item, "pitching_distance_m", stats.get("pitching_distance_m"))), 2)
                if _optional_float(getattr(item, "pitching_distance_m", stats.get("pitching_distance_m"))) is not None
                else None
            ),
            "length_zone": _optional_text(getattr(item, "pitching_length_zone", stats.get("pitching_length_zone"))),
            "line_zone": _optional_text(getattr(item, "pitching_line", stats.get("pitching_line"))),
            "lateral_offset_m": _optional_float(getattr(item, "lateral_offset_m", 0.0)) or 0.0,
            "corridor_of_uncertainty": bool(getattr(
                item, "corridor_of_uncertainty", stats.get("corridor_of_uncertainty")
            ) or False),
            "matrix_18_cell": _optional_text(getattr(item, "matrix_18_cell", stats.get("matrix_18_cell"))),
            "bowler_type": _optional_text(getattr(item, "bowler_type", stats.get("bowler_type"))),
        }
        for field in ("batter_hand", "lbw_pitching_in_line", "is_full_toss"):
            if hasattr(item, field):
                value = getattr(item, field)
                if field == "batter_hand":
                    delivery[field] = _optional_text(value)
                else:
                    delivery[field] = bool(value) if value is not None else None
        results.append((delivery, item))
    return results


def _track_delivery(pipeline, video_path: str, output_dir: Path, clip_name: str):
    results = _track_deliveries(pipeline, video_path, output_dir, clip_name)
    return results[0] if results else None


def _update_analysis_job(analysis_id: str, **changes) -> None:
    with ANALYSIS_JOBS_LOCK:
        job = ANALYSIS_JOBS.get(analysis_id)
        if job is None:
            return
        if "progress" in changes and job["status"] in ("queued", "running"):
            maximum = 100.0 if changes.get("status") == "complete" else 99.0
            changes["progress"] = max(job["progress"], min(maximum, float(changes["progress"])))
        job.update(changes)
        job["updated_at"] = time.time()


def _get_analysis_job(analysis_id: str) -> dict | None:
    with ANALYSIS_JOBS_LOCK:
        job = ANALYSIS_JOBS.get(analysis_id)
        return dict(job) if job is not None else None


def _register_analysis_job(analysis_id: str) -> None:
    now = time.time()
    with ANALYSIS_JOBS_LOCK:
        expired = [
            job_id for job_id, job in ANALYSIS_JOBS.items()
            if job["status"] in ("complete", "failed") and now - job["updated_at"] > 86400
        ]
        for job_id in expired:
            del ANALYSIS_JOBS[job_id]
        ANALYSIS_JOBS[analysis_id] = {
            "analysis_id": analysis_id,
            "status": "queued",
            "progress": 0.0,
            "stage": "Queued",
            "message": "Waiting to start analysis",
            "created_at": now,
            "updated_at": now,
        }


def _execute_analysis_job(handler, analysis_id: str, prepared: dict) -> None:
    _update_analysis_job(
        analysis_id,
        status="running",
        stage="Preparing",
        message="Preparing the selected videos",
    )

    def report_progress(progress: float, message: str) -> None:
        _update_analysis_job(
            analysis_id,
            progress=progress,
            stage=message,
            message=message,
        )

    try:
        result = handler._run_analysis(
            prepared=prepared,
            progress_callback=report_progress,
            analysis_id=analysis_id,
        )
        if prepared.get("mode") and prepared.get("session_id"):
            freed_bytes = _cleanup_session_uploads(prepared["mode"], prepared["session_id"])
            result["uploads_cleaned"] = True
            result["freed_bytes"] = freed_bytes
        try:
            output_dir = ANALYSIS_DIR / analysis_id
            output_dir.mkdir(parents=True, exist_ok=True)
            summary = {
                "analysis_id": analysis_id,
                "session_id": result.get("session_id"),
                "mode": result.get("mode"),
                "created_at": time.time(),
                "delivery_count": len(result.get("deliveries") or []),
                "skipped_count": len(result.get("skipped") or []),
                "deliveries": result.get("deliveries") or [],
                "skipped": result.get("skipped") or [],
                "artifacts": result.get("artifacts") or {},
            }
            (output_dir / "analysis_summary.json").write_text(
                json.dumps(summary),
                encoding="utf-8",
            )
        except OSError:
            logger.exception("Could not persist analysis summary for %s", analysis_id)
        _update_analysis_job(
            analysis_id,
            status="complete",
            progress=100.0,
            stage="Complete",
            message="Analysis complete",
            result=result,
        )
    except APIError as exc:
        _update_analysis_job(
            analysis_id,
            status="failed",
            stage="Failed",
            message=str(exc),
            error={"status": exc.status, "detail": str(exc)},
        )
    except Exception as exc:
        logger.exception("Analysis job %s failed", analysis_id)
        _update_analysis_job(
            analysis_id,
            status="failed",
            stage="Failed",
            message="Analysis failed unexpectedly",
            error={"status": 500, "detail": f"Analysis request failed: {exc}"},
        )


def _render_aggregate_analytics(pipeline, deliveries, output_dir: Path, sample_type: str = "wickets") -> None:
    pipeline.pitching_renderer.render_heatmap_analytics_dashboard(
        deliveries,
        str(output_dir),
        sample_type=sample_type,
    )


def _artifact_links(analysis_id: str, output_dir: Path) -> dict[str, str]:
    return {
        path.name: f"/api/analyses/{analysis_id}/artifacts/{quote(path.name, safe='')}"
        for path in sorted(output_dir.iterdir(), key=lambda item: item.name.lower())
        if path.is_file() and _is_output_artifact(path.name)
    }


def _is_output_artifact(filename: str) -> bool:
    return filename in OUTPUT_ARTIFACT_NAMES


def _session_directory(mode: str, session_id: str) -> Path:
    if mode not in UPLOAD_MODES:
        raise APIError(400, "Choose a valid upload mode.")
    try:
        normalized_id = uuid.UUID(session_id).hex
    except (ValueError, TypeError, AttributeError) as exc:
        raise APIError(400, "A valid upload session ID is required.") from exc
    return UPLOAD_DIR / mode / normalized_id


def _create_upload_session(mode: str) -> dict[str, str]:
    if mode not in UPLOAD_MODES:
        raise APIError(400, "Choose a valid upload mode.")
    session_id = uuid.uuid4().hex
    session_dir = _session_directory(mode, session_id)
    session_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "session_id": session_id,
        "mode": mode,
        "created_at": time.time(),
    }
    (session_dir / "session.json").write_text(json.dumps(metadata), encoding="utf-8")
    return {"session_id": session_id, "mode": mode}


def _read_session_metadata(mode: str, session_id: str) -> tuple[Path, dict]:
    session_dir = _session_directory(mode, session_id)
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


def _list_session_uploads(mode: str, session_id: str) -> list[dict[str, str | int]]:
    session_dir, _ = _read_session_metadata(mode, session_id)
    listed = []
    for path in session_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        try:
            upload_id = uuid.UUID(path.stem).hex
            metadata = json.loads((session_dir / f"{upload_id}.json").read_text(encoding="utf-8"))
        except (ValueError, OSError, json.JSONDecodeError):
            continue
        filename = metadata.get("filename")
        if not isinstance(filename, str) or not filename:
            continue
        if metadata.get("upload_id") != upload_id or metadata.get("mode") != mode \
                or metadata.get("session_id") != session_dir.name:
            continue
        listed.append({
            "upload_id": upload_id,
            "filename": filename,
            "size_bytes": path.stat().st_size,
        })
    return sorted(listed, key=lambda upload: (str(upload["filename"]).lower(), str(upload["upload_id"])))


def _dir_size_bytes(path: Path) -> int:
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


def _cleanup_session_uploads(mode: str, session_id: str) -> int:
    """Remove uploaded video files for a session after analysis completes."""
    try:
        session_dir = _session_directory(mode, session_id)
    except APIError:
        return 0
    if not session_dir.is_dir():
        return 0
    freed = _dir_size_bytes(session_dir)
    shutil.rmtree(session_dir, ignore_errors=True)
    return freed


def _purge_stale_uploads(max_age_seconds: int = STALE_UPLOAD_MAX_AGE_SECONDS) -> dict[str, int]:
    """Delete abandoned upload sessions older than max_age_seconds."""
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
                if now - mtime >= max_age_seconds:
                    freed_bytes += _dir_size_bytes(session_dir)
                    shutil.rmtree(session_dir, ignore_errors=True)
                    removed_sessions += 1
            except OSError:
                continue
    return {"removed_sessions": removed_sessions, "freed_bytes": freed_bytes}


def _storage_summary() -> dict[str, int]:
    analysis_count = 0
    if ANALYSIS_DIR.is_dir():
        analysis_count = sum(
            1 for d in ANALYSIS_DIR.iterdir()
            if d.is_dir() and (d / "analysis_summary.json").is_file()
        )
    upload_sessions = 0
    if UPLOAD_DIR.is_dir():
        for mode_dir in UPLOAD_DIR.iterdir():
            if mode_dir.is_dir():
                upload_sessions += sum(1 for d in mode_dir.iterdir() if d.is_dir())
    return {
        "uploads_bytes": _dir_size_bytes(UPLOAD_DIR),
        "analyses_bytes": _dir_size_bytes(ANALYSIS_DIR),
        "upload_sessions": upload_sessions,
        "analysis_count": analysis_count,
    }


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "WicketTrackerAPI/1.0"

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise APIError(400, "Invalid Content-Length header.") from exc
        if length <= 0 or length > 1024 * 1024:
            raise APIError(400, "Request body must be between 1 byte and 1 MB.")
        try:
            data = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise APIError(400, "Request body must contain valid JSON.") from exc
        if not isinstance(data, dict):
            raise APIError(400, "Request body must be a JSON object.")
        return data

    def _read_upload(self) -> dict[str, str | int]:
        query = parse_qs(urlparse(self.path).query)
        raw_filename = query.get("filename", [""])[0]
        filename = raw_filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
        suffix = Path(filename).suffix.lower()
        if not filename or suffix not in VIDEO_EXTENSIONS:
            raise APIError(400, "Choose a supported video file: MP4, AVI, MOV, MKV or WEBM.")
        mode = query.get("mode", [""])[0]
        session_id = query.get("session_id", [""])[0]
        session_dir, _ = _read_session_metadata(mode, session_id)

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise APIError(400, "Invalid Content-Length header.") from exc
        if length <= 0:
            raise APIError(400, "The uploaded video is empty.")
        if length > MAX_UPLOAD_BYTES:
            limit_gib = MAX_UPLOAD_BYTES / (1024 ** 3)
            raise APIError(413, f"Video files must be {limit_gib:g} GiB or smaller.")

        upload_id = uuid.uuid4().hex
        destination = session_dir / f"{upload_id}{suffix}"
        remaining = length
        try:
            with destination.open("wb") as target:
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise APIError(400, "Upload ended before the full video was received.")
                    target.write(chunk)
                    remaining -= len(chunk)
        except (APIError, OSError):
            destination.unlink(missing_ok=True)
            raise

        metadata_path = session_dir / f"{upload_id}.json"
        try:
            metadata_path.write_text(json.dumps({
                "upload_id": upload_id,
                "filename": filename,
                "mode": mode,
                "session_id": session_dir.name,
                "size_bytes": length,
                "created_at": time.time(),
            }), encoding="utf-8")
        except OSError as exc:
            destination.unlink(missing_ok=True)
            raise APIError(500, "Could not save uploaded video metadata.") from exc

        return {"upload_id": upload_id, "filename": filename, "size_bytes": length}

    def _run_full_match(
        self,
        analysis_id: str,
        output_dir: Path,
        selected: list[dict[str, str | int]],
        session_id: str,
        progress_callback=None,
    ) -> dict:
        if len(selected) != 1:
            raise APIError(400, "Full Match mode accepts exactly one complete-match video.")

        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="wickettracker-ocr-") as temp_dir:
            return self._run_full_match_in_workspace(
                analysis_id,
                output_dir,
                selected[0],
                session_id,
                Path(temp_dir),
                progress_callback,
            )

    def _run_full_match_in_workspace(
        self,
        analysis_id: str,
        output_dir: Path,
        video: dict[str, str | int],
        session_id: str,
        ocr_dir: Path,
        progress_callback=None,
    ) -> dict:
        ocr_root = PROJECT_ROOT / "backend" / "ocr"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ocr_root) + os.pathsep + env.get("PYTHONPATH", "")
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"

        try:
            import torch
        except ModuleNotFoundError as exc:
            raise APIError(
                503,
                "PyTorch is required for full-match analysis. Run pip install -r requirements.txt.",
            ) from exc
        progress_path = ocr_dir / "progress.json"
        command = _full_match_ocr_command(
            ocr_root,
            str(video["path"]),
            ocr_dir,
            torch.cuda.is_available(),
            progress_path,
        )
        manifest_path = ocr_dir / "clip_manifest.json"
        ocr_log_path = ocr_dir / "ocr.log"
        tracking_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wicket-clip-tracker")
        tracking_futures = {}
        submitted_clips = set()
        if progress_callback is not None:
            progress_callback(3.0, "Starting full-match scoreboard analysis")
        stop_progress_monitor = threading.Event()

        def track_verified_clip(resolved: Path, row: dict):
            event_id = row.get("event_id")
            clip_name = f"Wicket {event_id}: {resolved.stem}"

            def clip_progress(_fraction: float, stage: str) -> None:
                if progress_callback is not None:
                    progress_callback(64.0, f"{clip_name}: {stage}")

            try:
                pipeline = _read_pipeline()
                tracked = _track_deliveries(
                    pipeline,
                    str(resolved),
                    output_dir,
                    clip_name,
                    progress_callback=clip_progress if progress_callback is not None else None,
                )
            except Exception as exc:
                logger.exception("Could not track extracted wicket clip %s", resolved)
                detail = str(exc).strip()
                reason = (
                    "The clip requires more memory than available. "
                    "Try a shorter clip or reduce its resolution."
                    if isinstance(exc, (MemoryError, SystemError)) or "MemoryError" in detail
                    else detail or "The extracted clip could not be processed."
                )
                return {"deliveries": [], "reason": reason}
            if not tracked:
                return {
                    "deliveries": [],
                    "reason": "Could not confirm a bounce or full-toss flight in the extracted wicket clip.",
                }
            return {"deliveries": tracked, "reason": None}

        def submit_verified_clips(rows=None) -> None:
            if rows is None:
                try:
                    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (FileNotFoundError, OSError, json.JSONDecodeError):
                    return
            if not isinstance(rows, list):
                return
            for row in rows:
                if not isinstance(row, dict):
                    continue
                if row.get("clip_kind") != "confirmed" or row.get("validation") != "VERIFIED":
                    continue
                clip_path = row.get("path")
                if not isinstance(clip_path, str):
                    continue
                resolved = Path(clip_path)
                if not resolved.is_absolute():
                    resolved = ocr_dir / resolved
                resolved = resolved.resolve()
                try:
                    resolved.relative_to(ocr_dir.resolve())
                except ValueError:
                    continue
                if not resolved.is_file():
                    continue
                key = (str(row.get("event_id")), str(resolved))
                if key in submitted_clips:
                    continue
                submitted_clips.add(key)
                tracking_futures[key] = tracking_executor.submit(track_verified_clip, resolved, row)

        def monitor_ocr_progress() -> None:
            last_progress = -1.0
            while not stop_progress_monitor.wait(0.5):
                submit_verified_clips()
                try:
                    payload = json.loads(progress_path.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    continue
                except (OSError, json.JSONDecodeError):
                    continue
                fraction = payload.get("progress")
                if not isinstance(fraction, (int, float)):
                    continue
                fraction = min(1.0, max(0.0, float(fraction)))
                if fraction <= last_progress:
                    continue
                last_progress = fraction
                if progress_callback is not None:
                    progress_callback(
                        5.0 + fraction * 55.0,
                        str(payload.get("message") or "Scanning the match"),
                    )

        progress_monitor = threading.Thread(target=monitor_ocr_progress, daemon=True)
        progress_monitor.start()
        try:
            try:
                with ocr_log_path.open("w", encoding="utf-8") as ocr_log:
                    completed = subprocess.run(
                        command,
                        cwd=str(ocr_root),
                        env=env,
                        stdout=ocr_log,
                        stderr=subprocess.STDOUT,
                        timeout=FULL_MATCH_TIMEOUT_SECONDS,
                    )
            except OSError as exc:
                raise APIError(500, f"Could not start the full-match OCR process: {exc}") from exc
            except subprocess.TimeoutExpired as exc:
                timeout_hours = FULL_MATCH_TIMEOUT_SECONDS / 3600
                raise APIError(
                    504,
                    f"Full-match OCR exceeded the {timeout_hours:g}-hour processing limit.",
                ) from exc
            finally:
                stop_progress_monitor.set()
                progress_monitor.join()
            if completed.returncode != 0:
                detail = ""
                if ocr_log_path.is_file():
                    with ocr_log_path.open("rb") as ocr_log:
                        ocr_log.seek(0, os.SEEK_END)
                        log_size = ocr_log.tell()
                        ocr_log.seek(max(0, log_size - 4000))
                        detail = ocr_log.read().decode("utf-8", errors="replace").strip()
                logger.error("Full-match OCR failed: %s", detail[-4000:])
                raise APIError(
                    422,
                    "The full-match OCR stage could not process this video."
                    + (f" {detail[-500:]}" if detail else ""),
                )
            submit_verified_clips()

            if progress_callback is not None:
                progress_callback(62.0, "Scoreboard scan complete; preparing wicket clips")

            if not manifest_path.is_file():
                raise APIError(422, "Full-match OCR completed without a wicket clip manifest.")
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise APIError(422, "Full-match OCR produced an invalid wicket clip manifest.") from exc
            if not isinstance(manifest, list):
                raise APIError(422, "Full-match OCR produced an invalid wicket clip manifest.")
            submit_verified_clips(manifest)
        finally:
            stop_progress_monitor.set()
            progress_monitor.join()
            tracking_executor.shutdown(wait=True)

        deliveries = []
        session_deliveries = []
        skipped = []
        wicket_clips = []
        verified_clips = []
        ocr_root_resolved = ocr_dir.resolve()
        for index, row in enumerate(manifest, start=1):
            if not isinstance(row, dict):
                skipped.append({
                    "filename": f"manifest row {index}",
                    "reason": "OCR returned an invalid wicket clip entry.",
                })
                continue
            clip_path = row.get("path")
            if not isinstance(clip_path, str):
                skipped.append({
                    "filename": f"Wicket {row.get('event_id', index)}",
                    "reason": "OCR did not produce a verified wicket clip.",
                })
                continue
            if row.get("clip_kind") != "confirmed" or row.get("validation") != "VERIFIED":
                skipped.append({
                    "filename": Path(clip_path).stem,
                    "reason": "OCR did not confirm and verify this wicket clip.",
                })
                continue
            resolved = Path(clip_path)
            if not resolved.is_absolute():
                resolved = ocr_dir / resolved
            resolved = resolved.resolve()
            try:
                resolved.relative_to(ocr_root_resolved)
            except ValueError:
                skipped.append({
                    "filename": resolved.stem,
                    "reason": "OCR returned a wicket clip outside its temporary workspace.",
                })
                continue
            if not resolved.is_file():
                skipped.append({
                    "filename": resolved.stem,
                    "reason": "The OCR wicket clip was not created.",
                })
                continue
            wicket_clips.append({
                "event_id": row.get("event_id"),
                "filename": resolved.stem,
                "validation": row.get("validation"),
            })
            verified_clips.append((resolved, row))

        if not verified_clips:
            diagnostics = _persist_ocr_diagnostics(ocr_dir, output_dir, manifest)
            reason_details = diagnostics["reasons"][:3] or diagnostics["run_report"].get("reasons", [])[:3]
            reason_text = f" Validation notes: {'; '.join(reason_details)}." if reason_details else ""
            event_count = diagnostics["event_count"]
            event_text = "unknown" if event_count is None else str(event_count)
            raise APIError(
                422,
                "Full-match OCR produced no clips that were both confirmed and VERIFIED. "
                f"Detected events: {event_text}; clip records: {diagnostics['manifest_count']}; "
                f"confirmed clip records: {diagnostics['confirmed_clip_count']}; "
                f"confirmed and verified clips: {diagnostics['confirmed_verified_clip_count']}. "
                f"Diagnostic reports were saved to {diagnostics['directory']}."
                f"{reason_text}",
            )

        tracked_by_clip = {
            key: future.result()
            for key, future in tracking_futures.items()
        }
        pipeline = _read_pipeline()
        for resolved, row in verified_clips:
            key = (str(row.get("event_id")), str(resolved))
            tracked_result = tracked_by_clip.get(key)
            if tracked_result is None:
                skipped.append({
                    "filename": resolved.name,
                    "reason": "The verified wicket clip was not queued for tracking.",
                })
                continue
            if tracked_result["reason"]:
                skipped.append({"filename": resolved.name, "reason": tracked_result["reason"]})
                continue
            for delivery, trajectory in tracked_result["deliveries"]:
                deliveries.append(delivery)
                session_deliveries.append((delivery["clip_name"], trajectory))

        if deliveries:
            if progress_callback is not None:
                progress_callback(92.0, "Rendering the approved pitch maps and report")
            _render_aggregate_analytics(pipeline, session_deliveries, output_dir)
        else:
            raise APIError(
                422,
                "OCR detected wicket clips, but no clip produced a confirmed ball trajectory.",
            )

        return {
            "analysis_id": analysis_id,
            "session_id": session_id,
            "mode": "full_match",
            "deliveries": deliveries,
            "skipped": skipped,
            "wicket_clips": wicket_clips,
            "artifacts": _artifact_links(analysis_id, output_dir),
        }

    def _prepare_analysis_request(self, request: dict) -> dict:
        mode = request.get("mode")
        if mode not in ("single_clip", "full_match"):
            raise APIError(400, "Choose Individual Wicket Clip or Full Match analysis.")
        session_id = request.get("session_id")
        if not isinstance(session_id, str):
            raise APIError(400, "A valid upload session ID is required.")
        session_dir, _ = _read_session_metadata(mode, session_id)

        upload_ids = request.get("upload_ids")
        if not isinstance(upload_ids, list) or not upload_ids:
            raise APIError(400, "Upload at least one clip before running analysis.")
        if len(upload_ids) > MAX_CLIPS_PER_ANALYSIS:
            raise APIError(400, f"Analyze no more than {MAX_CLIPS_PER_ANALYSIS} clips at a time.")
        if any(not isinstance(item, str) for item in upload_ids):
            raise APIError(400, "Each upload ID must be a string.")
        if len(set(upload_ids)) != len(upload_ids):
            raise APIError(400, "The same uploaded clip cannot be selected more than once.")
        if mode == "full_match" and len(upload_ids) != 1:
            raise APIError(400, "Full Match mode accepts exactly one complete-match video.")

        session_uploads = {
            upload["upload_id"]: upload
            for upload in _list_session_uploads(mode, session_id)
        }
        selected = []
        for upload_id in upload_ids:
            upload = session_uploads.get(upload_id)
            if upload is None:
                raise APIError(404, "An uploaded clip was not found in this mode and session.")
            selected.append({
                **upload,
                "path": str(session_dir / f"{upload_id}{Path(upload['filename']).suffix.lower()}"),
            })
        if any(not Path(item["path"]).is_file() for item in selected):
            raise APIError(404, "An uploaded clip was not found. Upload the clips again and retry.")

        return {"mode": mode, "session_id": session_id, "selected": selected}

    def _run_analysis(
        self,
        request: Optional[dict] = None,
        progress_callback=None,
        analysis_id: Optional[str] = None,
        prepared: Optional[dict] = None,
    ) -> dict:
        if prepared is None:
            prepared = self._prepare_analysis_request(request or self._read_json())
        mode = prepared["mode"]
        session_id = prepared["session_id"]
        selected = prepared["selected"]
        analysis_id = analysis_id or uuid.uuid4().hex
        output_dir = ANALYSIS_DIR / analysis_id
        if mode == "full_match":
            with ANALYSIS_LOCK:
                _release_pipeline_memory()
                return self._run_full_match(
                    analysis_id,
                    output_dir,
                    selected,
                    session_id,
                    progress_callback=progress_callback,
                )
        output_dir.mkdir(parents=True, exist_ok=True)
        deliveries = []
        session_deliveries = []
        skipped = []

        if progress_callback is not None:
            progress_callback(3.0, "Loading ball and pitch models")
        with ANALYSIS_LOCK:
            pipeline = _read_pipeline()
            clip_count = len(selected)
            for clip_index, item in enumerate(selected):
                def clip_progress(fraction: float, stage: str) -> None:
                    if progress_callback is not None:
                        progress_callback(
                            5.0 + 84.0 * (clip_index + fraction) / clip_count,
                            f"Clip {clip_index + 1}/{clip_count}: {stage}",
                        )

                try:
                    tracked_deliveries = _track_deliveries(
                        pipeline,
                        item["path"],
                        output_dir,
                        Path(item["filename"]).stem,
                        progress_callback=clip_progress if progress_callback is not None else None,
                    )
                except Exception as exc:
                    logger.exception("Could not process uploaded clip %s", item["filename"])
                    cause = exc.__cause__
                    memory_detail = str(cause or exc).strip()
                    reason = (
                        "The clip requires more memory than available. "
                        "Try a shorter clip or reduce its resolution."
                        if isinstance(exc, MemoryError) or "MemoryError" in memory_detail or isinstance(cause, MemoryError)
                        else memory_detail or "The clip could not be decoded safely."
                    )
                    skipped.append({"filename": item["filename"], "reason": reason})
                    clip_progress(1.0, "Could not analyze clip")
                    continue
                if not tracked_deliveries:
                    skipped.append({
                        "filename": item["filename"],
                        "reason": "Could not confirm a bounce or a full-toss flight from the visible trajectory.",
                    })
                    clip_progress(1.0, "No delivery could be confirmed")
                    continue
                for delivery, trajectory in tracked_deliveries:
                    deliveries.append(delivery)
                    session_deliveries.append((delivery["clip_name"], trajectory))
                gc.collect()

            if not deliveries:
                raise APIError(
                    422,
                    "No delivery could be confirmed. Use a clip that shows the ball's flight and pitch clearly.",
                )

            if progress_callback is not None:
                progress_callback(92.0, "Rendering the approved pitch maps and report")
            _render_aggregate_analytics(
                pipeline,
                session_deliveries,
                output_dir,
                sample_type="deliveries",
            )

        return {
            "analysis_id": analysis_id,
            "session_id": session_id,
            "mode": mode,
            "deliveries": deliveries,
            "skipped": skipped,
            "artifacts": _artifact_links(analysis_id, output_dir),
        }

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(200, {"status": "ok"})
            return
        if parsed.path == "/api/storage":
            self._send_json(200, _storage_summary())
            return
        if parsed.path == "/api/analyses":
            analyses = []
            if ANALYSIS_DIR.is_dir():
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
            self._send_json(200, {"analyses": analyses})
            return
        if parsed.path == "/api/uploads":
            query = parse_qs(parsed.query)
            mode = query.get("mode", [""])[0]
            session_id = query.get("session_id", [""])[0]
            try:
                uploads = _list_session_uploads(mode, session_id)
            except APIError as exc:
                self._send_json(exc.status, {"detail": str(exc)})
                return
            self._send_json(200, {"uploads": uploads, "mode": mode, "session_id": uuid.UUID(session_id).hex})
            return

        parts = parsed.path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "analyses"] and parts[3] == "status":
            try:
                analysis_id = uuid.UUID(parts[2]).hex
            except ValueError:
                self._send_json(404, {"detail": "Analysis not found."})
                return
            job = _get_analysis_job(analysis_id)
            if job is None:
                self._send_json(404, {"detail": "Analysis not found."})
                return
            self._send_json(200, job)
            return

        if len(parts) == 5 and parts[:2] == ["api", "analyses"] and parts[3] == "artifacts":
            analysis_id, artifact_name = parts[2], unquote(parts[4])
            try:
                analysis_id = uuid.UUID(analysis_id).hex
            except ValueError:
                self._send_json(404, {"detail": "Analysis artifact not found."})
                return
            analysis_dir = (ANALYSIS_DIR / analysis_id).resolve()
            artifact = (analysis_dir / artifact_name).resolve()
            if (
                not artifact_name
                or Path(artifact_name).name != artifact_name
                or artifact.parent != analysis_dir
                or not _is_output_artifact(artifact_name)
                or not artifact.is_file()
            ):
                self._send_json(404, {"detail": "Analysis artifact not found."})
                return
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(artifact.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(artifact.stat().st_size))
            self.send_header("Content-Disposition", f'inline; filename="{artifact.name}"')
            self.end_headers()
            with artifact.open("rb") as source:
                shutil.copyfileobj(source, self.wfile)
            return

        dist_dir = (PROJECT_ROOT / "frontend" / "dist").resolve()
        if not parsed.path.startswith("/api/") and (dist_dir / "index.html").is_file():
            rel = parsed.path.lstrip("/") or "index.html"
            candidate = (dist_dir / rel).resolve()
            if candidate.parent == dist_dir or dist_dir in candidate.parents:
                if candidate.is_file():
                    self.send_response(200)
                    self.send_header("Content-Type", mimetypes.guess_type(candidate.name)[0] or "application/octet-stream")
                    self.send_header("Content-Length", str(candidate.stat().st_size))
                    self.end_headers()
                    with candidate.open("rb") as src:
                        shutil.copyfileobj(src, self.wfile)
                    return
            index_file = dist_dir / "index.html"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(index_file.stat().st_size))
            self.end_headers()
            with index_file.open("rb") as src:
                shutil.copyfileobj(src, self.wfile)
            return

        self._send_json(404, {"detail": "Endpoint not found."})

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        try:
            if route == "/api/sessions":
                request = self._read_json()
                self._send_json(201, _create_upload_session(request.get("mode")))
            elif route == "/api/uploads":
                self._send_json(201, self._read_upload())
            elif route == "/api/analysis":
                prepared = self._prepare_analysis_request(self._read_json())
                analysis_id = uuid.uuid4().hex
                _register_analysis_job(analysis_id)
                worker = threading.Thread(
                    target=_execute_analysis_job,
                    args=(self, analysis_id, prepared),
                    daemon=True,
                )
                worker.start()
                self._send_json(202, {
                    "analysis_id": analysis_id,
                    "status_url": f"/api/analyses/{analysis_id}/status",
                })
            elif route == "/api/storage/cleanup":
                body = self._read_json() if int(self.headers.get("Content-Length", "0") or "0") > 0 else {}
                purged = _purge_stale_uploads(max_age_seconds=0)
                removed_analyses = 0
                if body.get("clear_analyses") and ANALYSIS_DIR.is_dir():
                    for item in list(ANALYSIS_DIR.iterdir()):
                        if item.is_dir():
                            shutil.rmtree(item, ignore_errors=True)
                            removed_analyses += 1
                self._send_json(200, {**purged, "removed_analyses": removed_analyses, **_storage_summary()})
            else:
                self._send_json(404, {"detail": "Endpoint not found."})
        except APIError as exc:
            self._send_json(exc.status, {"detail": str(exc)})
        except Exception as exc:
            logger.exception("Request failed")
            self._send_json(500, {"detail": f"Analysis request failed: {exc}"})

    def do_DELETE(self) -> None:
        parts = urlparse(self.path).path.strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["api", "analyses"]:
            try:
                analysis_id = uuid.UUID(parts[2]).hex
            except ValueError:
                self._send_json(404, {"detail": "Analysis not found."})
                return
            target = (ANALYSIS_DIR / analysis_id).resolve()
            if target.parent != ANALYSIS_DIR.resolve() or not target.is_dir():
                self._send_json(404, {"detail": "Analysis not found."})
                return
            shutil.rmtree(target, ignore_errors=True)
            self._send_json(200, {"deleted": analysis_id, **_storage_summary()})
            return
        self._send_json(404, {"detail": "Endpoint not found."})

    def log_message(self, format: str, *args) -> None:
        logger.info("%s - %s", self.address_string(), format % args)


def main() -> None:
    purged = _purge_stale_uploads()
    if purged["removed_sessions"]:
        logger.info(
            "Purged %d stale upload session(s) (%d bytes)",
            purged["removed_sessions"],
            purged["freed_bytes"],
        )
    host = os.environ.get("WICKETTRACKER_HOST", "127.0.0.1")
    port = int(os.environ.get("WICKETTRACKER_PORT", "8000"))
    server = ThreadingHTTPServer((host, port), RequestHandler)
    logger.info("WicketTracker API listening on http://%s:%s", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopping WicketTracker API")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
