"""Pipeline execution, OCR subprocess coordination, and asynchronous job runner."""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from backend.api_server import jobs, storage
from backend.api_server.storage import APIError
from backend.config import settings

logger = logging.getLogger("wickettracker.api")
ANALYSIS_LOCK = threading.Lock()
PIPELINE = None

_MEMORY_ERROR_MSG = (
    "The clip requires more memory than available. "
    "Try a shorter clip or reduce its resolution."
)


def release_pipeline_memory() -> None:
    global PIPELINE
    PIPELINE = None
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def full_match_ocr_command(
    ocr_root: Path,
    video_path: str,
    output_dir: Path,
    use_gpu: bool,
    progress_file: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(ocr_root / "main.py"),
        "--video",
        video_path,
        "--output-dir",
        str(output_dir),
        "--require-gpu" if use_gpu else "--cpu",
    ]
    if progress_file is not None:
        command.extend(["--progress-file", str(progress_file)])
    return command


def load_pipeline():
    global PIPELINE
    if PIPELINE is None:
        model_dir = Path(
            os.environ.get("WICKETTRACKER_MODEL_DIR") or settings.MODEL_DIR
        ).resolve()
        pitch_weights = model_dir / "pitch_detector.pt"
        ball_weights = model_dir / "ball_detector.pt"
        missing = [path.name for path in (pitch_weights, ball_weights) if not path.is_file()]
        if missing:
            raise APIError(503, f"Required model weights are missing: {', '.join(missing)}")

        if str(settings.PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(settings.PROJECT_ROOT))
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
        return converted if math.isfinite(converted) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _clip_error_reason(exc: Exception, default_message: str) -> str:
    cause = exc.__cause__
    detail = str(cause or exc).strip()
    is_memory_error = (
        isinstance(exc, (MemoryError, SystemError))
        or isinstance(cause, MemoryError)
        or "MemoryError" in detail
    )
    if is_memory_error:
        return _MEMORY_ERROR_MSG
    return detail or default_message


def _resolve_verified_clip(
    row: object,
    index: int,
    ocr_dir: Path,
    ocr_root_resolved: Path,
) -> tuple[Path | None, str, str | None]:
    """Validate a clip_manifest entry and return (resolved_path, label, skip_reason)."""
    if not isinstance(row, dict):
        return None, f"manifest row {index}", "OCR returned an invalid wicket clip entry."

    clip_path = row.get("path")
    if not isinstance(clip_path, str):
        return None, f"Wicket {row.get('event_id', index)}", "OCR did not produce a verified wicket clip."

    if row.get("clip_kind") != "confirmed" or row.get("validation") != "VERIFIED":
        return None, Path(clip_path).stem, "OCR did not confirm and verify this wicket clip."

    resolved = Path(clip_path)
    if not resolved.is_absolute():
        resolved = ocr_dir / resolved
    resolved = resolved.resolve()
    try:
        resolved.relative_to(ocr_root_resolved)
    except ValueError:
        return None, resolved.stem, "OCR returned a wicket clip outside its temporary workspace."

    if not resolved.is_file():
        return None, resolved.stem, "The OCR wicket clip was not created."

    return resolved, resolved.stem, None


def persist_ocr_diagnostics(ocr_dir: Path, output_dir: Path, manifest: list) -> dict:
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
    validation_counts: dict[str, int] = {}
    reasons: list[str] = []
    for row in rows:
        validation = str(row.get("validation") or "MISSING")
        validation_counts[validation] = validation_counts.get(validation, 0) + 1
        row_reasons = row.get("reasons", [])
        if isinstance(row_reasons, list):
            for reason in row_reasons:
                if isinstance(reason, str) and reason and reason not in reasons:
                    reasons.append(reason)

    report = {}
    report_path = ocr_dir / "run_report.json"
    if report_path.is_file():
        try:
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(report_data, dict):
                report = {
                    key: report_data[key]
                    for key in (
                        "trust",
                        "reasons",
                        "innings",
                        "clips_by_validation",
                        "scoreboard_visible_fraction",
                    )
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
    logger.warning("Saved OCR diagnostics to %s", diagnostics_dir)
    return summary


def track_deliveries(
    pipeline,
    video_path: str,
    output_dir: Path,
    clip_name: str,
    progress_callback=None,
):
    kwargs = {"progress_callback": progress_callback} if progress_callback is not None else {}
    stats, primary = pipeline.process_video(video_path, str(output_dir), **kwargs)

    trajectories = stats.get("_trajectories")
    if not isinstance(trajectories, list):
        trajectories = [primary] if primary is not None else []

    results = []
    for index, item in enumerate(trajectories, start=1):
        delivery_name = clip_name if len(trajectories) == 1 else f"{clip_name} - delivery {index}"
        dist = _optional_float(getattr(item, "pitching_distance_m", stats.get("pitching_distance_m")))
        delivery = {
            "clip_name": delivery_name,
            "pitching_distance_m": round(dist, 2) if dist is not None else None,
            "length_zone": _optional_text(getattr(item, "pitching_length_zone", stats.get("pitching_length_zone"))),
            "line_zone": _optional_text(getattr(item, "pitching_line", stats.get("pitching_line"))),
            "lateral_offset_m": _optional_float(getattr(item, "lateral_offset_m", 0.0)) or 0.0,
            "corridor_of_uncertainty": bool(
                getattr(item, "corridor_of_uncertainty", stats.get("corridor_of_uncertainty")) or False
            ),
            "matrix_18_cell": _optional_text(getattr(item, "matrix_18_cell", stats.get("matrix_18_cell"))),
            "bowler_type": _optional_text(getattr(item, "bowler_type", stats.get("bowler_type"))),
        }
        for field in ("batter_hand", "lbw_pitching_in_line", "is_full_toss"):
            if hasattr(item, field):
                value = getattr(item, field)
                delivery[field] = (
                    _optional_text(value)
                    if field == "batter_hand"
                    else (bool(value) if value is not None else None)
                )
        results.append((delivery, item))
    return results


def render_aggregate_analytics(pipeline, deliveries, output_dir: Path, sample_type: str = "wickets") -> None:
    pipeline.pitching_renderer.render_heatmap_analytics_dashboard(
        deliveries,
        str(output_dir),
        sample_type=sample_type,
    )


def prepare_analysis_request(request: dict) -> dict:
    mode = request.get("mode")
    if mode not in ("single_clip", "full_match"):
        raise APIError(400, "Choose Individual Wicket Clip or Full Match analysis.")
    session_id = request.get("session_id")
    if not isinstance(session_id, str):
        raise APIError(400, "A valid upload session ID is required.")
    session_dir, _ = storage.read_session_metadata(mode, session_id)

    upload_ids = request.get("upload_ids")
    if not isinstance(upload_ids, list) or not upload_ids:
        raise APIError(400, "Upload at least one clip before running analysis.")
    if len(upload_ids) > settings.MAX_CLIPS_PER_ANALYSIS:
        raise APIError(400, f"Analyze no more than {settings.MAX_CLIPS_PER_ANALYSIS} clips at a time.")
    if any(not isinstance(item, str) for item in upload_ids):
        raise APIError(400, "Each upload ID must be a string.")
    if len(set(upload_ids)) != len(upload_ids):
        raise APIError(400, "The same uploaded clip cannot be selected more than once.")
    if mode == "full_match" and len(upload_ids) != 1:
        raise APIError(400, "Full Match mode accepts exactly one complete-match video.")

    session_uploads = {
        upload["upload_id"]: upload
        for upload in storage.list_session_uploads(mode, session_id)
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


def run_full_match(
    analysis_id: str,
    output_dir: Path,
    selected: list[dict[str, str | int]],
    session_id: str,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict:
    if len(selected) != 1:
        raise APIError(400, "Full Match mode accepts exactly one complete-match video.")

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wickettracker-ocr-") as temp_dir:
        return _run_full_match_in_workspace(
            analysis_id=analysis_id,
            output_dir=output_dir,
            video=selected[0],
            session_id=session_id,
            ocr_dir=Path(temp_dir),
            progress_callback=progress_callback,
        )


def _track_single_verified_clip(
    resolved: Path,
    row: dict,
    output_dir: Path,
    progress_callback: Callable[[float, str], None] | None,
) -> dict:
    clip_name = f"Wicket {row.get('event_id')}: {resolved.stem}"

    def clip_progress(_fraction: float, stage: str) -> None:
        if progress_callback is not None:
            progress_callback(64.0, f"{clip_name}: {stage}")

    try:
        pipeline = load_pipeline()
        tracked = track_deliveries(
            pipeline,
            str(resolved),
            output_dir,
            clip_name,
            progress_callback=clip_progress if progress_callback is not None else None,
        )
    except Exception as exc:
        logger.exception("Could not track extracted wicket clip %s", resolved)
        return {
            "deliveries": [],
            "reason": _clip_error_reason(exc, "The extracted clip could not be processed."),
        }

    if not tracked:
        return {
            "deliveries": [],
            "reason": "Could not confirm a bounce or full-toss delivery in the extracted wicket clip.",
        }
    return {"deliveries": tracked, "reason": None}


def _read_tail(path: Path, max_bytes: int = 4000) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as log_file:
        log_file.seek(0, os.SEEK_END)
        size = log_file.tell()
        log_file.seek(max(0, size - max_bytes))
        return log_file.read().decode("utf-8", errors="replace").strip()


def _run_full_match_in_workspace(
    analysis_id: str,
    output_dir: Path,
    video: dict[str, str | int],
    session_id: str,
    ocr_dir: Path,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict:
    ocr_root = settings.PROJECT_ROOT / "backend" / "ocr"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ocr_root) + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    try:
        import torch
    except ModuleNotFoundError as exc:
        raise APIError(
            503,
            "PyTorch is required for full-match analysis. Run pip install -r backend/requirements.txt.",
        ) from exc

    progress_path = ocr_dir / "progress.json"
    manifest_path = ocr_dir / "clip_manifest.json"
    ocr_log_path = ocr_dir / "ocr.log"
    ocr_root_resolved = ocr_dir.resolve()
    command = full_match_ocr_command(
        ocr_root,
        str(video["path"]),
        ocr_dir,
        torch.cuda.is_available(),
        progress_path,
    )

    tracking_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wicket-clip-tracker")
    tracking_futures: dict[tuple[str, str], object] = {}
    submitted_clips: set[tuple[str, str]] = set()
    stop_progress_monitor = threading.Event()

    if progress_callback is not None:
        progress_callback(3.0, "Starting full-match scoreboard analysis")

    def submit_verified_clips(rows=None) -> None:
        if rows is None:
            try:
                rows = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, OSError, json.JSONDecodeError):
                return
        if not isinstance(rows, list):
            return
        for index, row in enumerate(rows, start=1):
            resolved, _, _ = _resolve_verified_clip(row, index, ocr_dir, ocr_root_resolved)
            if resolved is None:
                continue
            key = (str(row.get("event_id")), str(resolved))
            if key in submitted_clips:
                continue
            submitted_clips.add(key)
            tracking_futures[key] = tracking_executor.submit(
                _track_single_verified_clip, resolved, row, output_dir, progress_callback
            )

    def monitor_ocr_progress() -> None:
        last_progress = -1.0
        while not stop_progress_monitor.wait(0.5):
            submit_verified_clips()
            try:
                payload = json.loads(progress_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, OSError, json.JSONDecodeError):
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
                    timeout=settings.FULL_MATCH_TIMEOUT_SECONDS,
                )
        except OSError as exc:
            raise APIError(500, f"Could not start the full-match OCR process: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            timeout_hours = settings.FULL_MATCH_TIMEOUT_SECONDS / 3600
            raise APIError(
                504,
                f"Full-match OCR exceeded the {timeout_hours:g}-hour processing limit.",
            ) from exc
        finally:
            stop_progress_monitor.set()
            progress_monitor.join()

        if completed.returncode != 0:
            detail = _read_tail(ocr_log_path)
            logger.error("Full-match OCR failed: %s", detail)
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
    for index, row in enumerate(manifest, start=1):
        resolved, label, skip_reason = _resolve_verified_clip(row, index, ocr_dir, ocr_root_resolved)
        if resolved is None:
            skipped.append({"filename": label, "reason": skip_reason})
            continue
        wicket_clips.append({
            "event_id": row.get("event_id"),
            "filename": label,
            "validation": row.get("validation"),
        })
        verified_clips.append((resolved, row))

    if not verified_clips:
        diagnostics = persist_ocr_diagnostics(ocr_dir, output_dir, manifest)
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
            "Diagnostic reports were saved in the analysis ocr_diagnostics folder."
            f"{reason_text}",
        )

    tracked_by_clip = {key: future.result() for key, future in tracking_futures.items()}
    pipeline = load_pipeline()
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
        for delivery, pitching_result in tracked_result["deliveries"]:
            deliveries.append(delivery)
            session_deliveries.append((delivery["clip_name"], pitching_result))

    if not deliveries:
        raise APIError(
            422,
            "OCR detected wicket clips, but no clip yielded a confirmed pitching point.",
        )

    if progress_callback is not None:
        progress_callback(92.0, "Rendering the approved pitch maps and report")
    render_aggregate_analytics(pipeline, session_deliveries, output_dir)

    return {
        "analysis_id": analysis_id,
        "session_id": session_id,
        "mode": "full_match",
        "deliveries": deliveries,
        "skipped": skipped,
        "wicket_clips": wicket_clips,
        "artifacts": storage.artifact_links(analysis_id, output_dir),
    }


def run_analysis(
    prepared: dict,
    progress_callback: Callable[[float, str], None] | None = None,
    analysis_id: str | None = None,
) -> dict:
    mode = prepared["mode"]
    session_id = prepared["session_id"]
    selected = prepared["selected"]
    analysis_id = analysis_id or uuid.uuid4().hex
    output_dir = storage.ANALYSIS_DIR / analysis_id
    if mode == "full_match":
        with ANALYSIS_LOCK:
            release_pipeline_memory()
            return run_full_match(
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
        pipeline = load_pipeline()
        clip_count = len(selected)
        for clip_index, item in enumerate(selected):
            def clip_progress(fraction: float, stage: str) -> None:
                if progress_callback is not None:
                    progress_callback(
                        5.0 + 84.0 * (clip_index + fraction) / clip_count,
                        f"Clip {clip_index + 1}/{clip_count}: {stage}",
                    )

            try:
                tracked_deliveries = track_deliveries(
                    pipeline,
                    item["path"],
                    output_dir,
                    Path(item["filename"]).stem,
                    progress_callback=clip_progress if progress_callback is not None else None,
                )
            except Exception as exc:
                logger.exception("Could not process uploaded clip %s", item["filename"])
                skipped.append({
                    "filename": item["filename"],
                    "reason": _clip_error_reason(exc, "The clip could not be decoded safely."),
                })
                clip_progress(1.0, "Could not analyze clip")
                continue

            if not tracked_deliveries:
                skipped.append({
                    "filename": item["filename"],
                    "reason": "Could not confirm a bounce or full-toss pitching location from the clip.",
                })
                clip_progress(1.0, "No delivery could be confirmed")
                continue

            for delivery, pitching_result in tracked_deliveries:
                deliveries.append(delivery)
                session_deliveries.append((delivery["clip_name"], pitching_result))
            gc.collect()

        if not deliveries:
            raise APIError(
                422,
                "No delivery could be confirmed. Use a clip that shows the ball flight and pitch clearly.",
            )

        if progress_callback is not None:
            progress_callback(92.0, "Rendering the approved pitch maps and report")
        render_aggregate_analytics(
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
        "artifacts": storage.artifact_links(analysis_id, output_dir),
    }


def execute_analysis_job(analysis_id: str, prepared: dict) -> None:
    jobs.update_analysis_job(
        analysis_id,
        status="running",
        stage="Preparing",
        message="Preparing the selected videos",
    )

    def report_progress(progress: float, message: str) -> None:
        jobs.update_analysis_job(
            analysis_id,
            progress=progress,
            stage=message,
            message=message,
        )

    try:
        result = run_analysis(
            prepared=prepared,
            progress_callback=report_progress,
            analysis_id=analysis_id,
        )
        if prepared.get("mode") and prepared.get("session_id"):
            freed_bytes = storage.cleanup_session_uploads(prepared["mode"], prepared["session_id"])
            result["uploads_cleaned"] = True
            result["freed_bytes"] = freed_bytes
        try:
            output_dir = storage.ANALYSIS_DIR / analysis_id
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
        jobs.update_analysis_job(
            analysis_id,
            status="complete",
            progress=100.0,
            stage="Complete",
            message="Analysis complete",
            result=result,
        )
    except APIError as exc:
        jobs.update_analysis_job(
            analysis_id,
            status="failed",
            stage="Failed",
            message=str(exc),
            error={"status": exc.status, "detail": str(exc)},
        )
    except Exception as exc:
        logger.exception("Analysis job %s failed", analysis_id)
        jobs.update_analysis_job(
            analysis_id,
            status="failed",
            stage="Failed",
            message="Analysis failed unexpectedly",
            error={"status": 500, "detail": f"Analysis request failed: {exc}"},
        )
