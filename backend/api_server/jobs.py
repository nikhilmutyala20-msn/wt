"""In-memory asynchronous analysis job status tracking."""

from __future__ import annotations

import threading
import time

ANALYSIS_JOBS_LOCK = threading.Lock()
ANALYSIS_JOBS: dict[str, dict] = {}
JOB_RETENTION_SECONDS = 86400


def register_analysis_job(analysis_id: str) -> None:
    now = time.time()
    with ANALYSIS_JOBS_LOCK:
        expired = [
            job_id
            for job_id, job in ANALYSIS_JOBS.items()
            if job["status"] in ("complete", "failed") and now - job["updated_at"] > JOB_RETENTION_SECONDS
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


def update_analysis_job(analysis_id: str, **changes) -> None:
    with ANALYSIS_JOBS_LOCK:
        job = ANALYSIS_JOBS.get(analysis_id)
        if job is None:
            return
        if "progress" in changes and job["status"] in ("queued", "running"):
            maximum = 100.0 if changes.get("status") == "complete" else 99.0
            changes["progress"] = max(job["progress"], min(maximum, float(changes["progress"])))
        job.update(changes)
        job["updated_at"] = time.time()


def get_analysis_job(analysis_id: str) -> dict | None:
    with ANALYSIS_JOBS_LOCK:
        job = ANALYSIS_JOBS.get(analysis_id)
        return dict(job) if job is not None else None
