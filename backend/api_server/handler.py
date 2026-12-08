"""HTTP request handler and server entrypoint for the WicketTracker API."""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from backend.api_server import jobs, runner, storage
from backend.api_server.storage import APIError
from backend.config import settings

logger = logging.getLogger("wickettracker.api")


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "WicketTrackerAPI/1.0"

    def _send_json(self, status: int, payload: dict, *, send_body: bool = True) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if send_body:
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
        if not filename or suffix not in settings.VIDEO_EXTENSIONS:
            raise APIError(400, "Choose a supported video file: MP4, AVI, MOV, MKV or WEBM.")
        mode = query.get("mode", [""])[0]
        session_id = query.get("session_id", [""])[0]
        session_dir, _ = storage.read_session_metadata(mode, session_id)

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise APIError(400, "Invalid Content-Length header.") from exc
        if length <= 0:
            raise APIError(400, "The uploaded video is empty.")
        if length > settings.MAX_UPLOAD_BYTES:
            limit_gib = settings.MAX_UPLOAD_BYTES / (1024 ** 3)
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
            metadata_path.write_text(
                json.dumps({
                    "upload_id": upload_id,
                    "filename": filename,
                    "mode": mode,
                    "session_id": session_dir.name,
                    "size_bytes": length,
                    "created_at": time.time(),
                }),
                encoding="utf-8",
            )
        except OSError as exc:
            destination.unlink(missing_ok=True)
            raise APIError(500, "Could not save uploaded video metadata.") from exc

        return {"upload_id": upload_id, "filename": filename, "size_bytes": length}

    def _serve_file(
        self,
        path: Path,
        content_type: str | None = None,
        inline_name: str | None = None,
        *,
        send_body: bool = True,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(path.stat().st_size))
        if inline_name:
            self.send_header("Content-Disposition", f'inline; filename="{inline_name}"')
        self.end_headers()
        if send_body:
            with path.open("rb") as source:
                shutil.copyfileobj(source, self.wfile)

    def _handle_get(self, *, send_body: bool = True) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(200, {"status": "ok"}, send_body=send_body)
            return
        if parsed.path == "/api/storage":
            self._send_json(200, storage.storage_summary(), send_body=send_body)
            return
        if parsed.path == "/api/analyses":
            self._send_json(200, {"analyses": storage.list_saved_analyses()}, send_body=send_body)
            return
        if parsed.path == "/api/uploads":
            query = parse_qs(parsed.query)
            mode = query.get("mode", [""])[0]
            session_id = query.get("session_id", [""])[0]
            try:
                uploads = storage.list_session_uploads(mode, session_id)
            except APIError as exc:
                self._send_json(exc.status, {"detail": str(exc)}, send_body=send_body)
                return
            self._send_json(
                200,
                {"uploads": uploads, "mode": mode, "session_id": uuid.UUID(session_id).hex},
                send_body=send_body,
            )
            return

        parts = parsed.path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "analyses"] and parts[3] == "status":
            try:
                analysis_id = uuid.UUID(parts[2]).hex
            except ValueError:
                self._send_json(404, {"detail": "Analysis not found."}, send_body=send_body)
                return
            job = jobs.get_analysis_job(analysis_id)
            if job is None:
                self._send_json(404, {"detail": "Analysis not found."}, send_body=send_body)
                return
            self._send_json(200, job, send_body=send_body)
            return

        if len(parts) == 5 and parts[:2] == ["api", "analyses"] and parts[3] == "artifacts":
            raw_id, artifact_name = parts[2], unquote(parts[4])
            try:
                analysis_id = uuid.UUID(raw_id).hex
            except ValueError:
                self._send_json(404, {"detail": "Analysis artifact not found."}, send_body=send_body)
                return
            analysis_dir = (storage.ANALYSIS_DIR / analysis_id).resolve()
            artifact = (analysis_dir / artifact_name).resolve()
            if (
                not artifact_name
                or Path(artifact_name).name != artifact_name
                or artifact.parent != analysis_dir
                or not storage.is_output_artifact(artifact_name)
                or not artifact.is_file()
            ):
                self._send_json(404, {"detail": "Analysis artifact not found."}, send_body=send_body)
                return
            self._serve_file(artifact, inline_name=artifact.name, send_body=send_body)
            return

        dist_dir = (settings.PROJECT_ROOT / "frontend" / "dist").resolve()
        if not parsed.path.startswith("/api/"):
            if (dist_dir / "index.html").is_file():
                rel = parsed.path.lstrip("/") or "index.html"
                candidate = (dist_dir / rel).resolve()
                if (candidate.parent == dist_dir or dist_dir in candidate.parents) and candidate.is_file():
                    self._serve_file(candidate, send_body=send_body)
                    return
                self._serve_file(
                    dist_dir / "index.html",
                    content_type="text/html; charset=utf-8",
                    send_body=send_body,
                )
                return
            if _FRONTEND_BUILD_IN_PROGRESS:
                self._send_json(
                    503,
                    {"detail": "Frontend assets are building; retry shortly."},
                    send_body=send_body,
                )
                return

        self._send_json(404, {"detail": "Endpoint not found."}, send_body=send_body)

    def do_GET(self) -> None:
        self._handle_get(send_body=True)

    def do_HEAD(self) -> None:
        self._handle_get(send_body=False)

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        try:
            if route == "/api/sessions":
                request = self._read_json()
                self._send_json(201, storage.create_upload_session(request.get("mode")))
            elif route == "/api/uploads":
                self._send_json(201, self._read_upload())
            elif route == "/api/analysis":
                prepared = runner.prepare_analysis_request(self._read_json())
                analysis_id = uuid.uuid4().hex
                jobs.register_analysis_job(analysis_id)
                worker = threading.Thread(
                    target=runner.execute_analysis_job,
                    args=(analysis_id, prepared),
                    daemon=True,
                )
                worker.start()
                self._send_json(
                    202,
                    {
                        "analysis_id": analysis_id,
                        "status_url": f"/api/analyses/{analysis_id}/status",
                    },
                )
            elif route == "/api/storage/cleanup":
                body = self._read_json() if int(self.headers.get("Content-Length", "0") or "0") > 0 else {}
                purged = storage.purge_stale_uploads(max_age_seconds=0)
                removed_analyses = 0
                if body.get("clear_analyses") and storage.ANALYSIS_DIR.is_dir():
                    for item in list(storage.ANALYSIS_DIR.iterdir()):
                        if item.is_dir():
                            shutil.rmtree(item, ignore_errors=True)
                            removed_analyses += 1
                self._send_json(
                    200,
                    {**purged, "removed_analyses": removed_analyses, **storage.storage_summary()},
                )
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
                analysis_id = storage.delete_analysis_dir(parts[2])
            except APIError as exc:
                self._send_json(exc.status, {"detail": str(exc)})
                return
            self._send_json(200, {"deleted": analysis_id, **storage.storage_summary()})
            return
        self._send_json(404, {"detail": "Endpoint not found."})

    def log_message(self, format: str, *args) -> None:
        logger.info("%s - %s", self.address_string(), format % args)


_FRONTEND_BUILD_IN_PROGRESS = False


def _ensure_frontend_dist_async() -> None:
    """Build frontend/dist in the background only when missing so HTTP binds immediately."""
    global _FRONTEND_BUILD_IN_PROGRESS
    dist_index = settings.PROJECT_ROOT / "frontend" / "dist" / "index.html"
    frontend_pkg = settings.PROJECT_ROOT / "frontend" / "package.json"
    npm_bin = shutil.which("npm")
    if dist_index.is_file() or not frontend_pkg.is_file() or npm_bin is None:
        return

    _FRONTEND_BUILD_IN_PROGRESS = True

    def _build() -> None:
        global _FRONTEND_BUILD_IN_PROGRESS
        try:
            logger.info("Building missing frontend bundle in background...")
            subprocess.run(
                [npm_bin, "--prefix", "frontend", "run", "build"],
                cwd=str(settings.PROJECT_ROOT),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            logger.info("Frontend bundle build completed")
        except Exception as exc:
            logger.warning("Background frontend build failed: %s", exc)
        finally:
            _FRONTEND_BUILD_IN_PROGRESS = False

    threading.Thread(target=_build, daemon=True).start()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    purged = storage.purge_stale_uploads()
    if purged["removed_sessions"]:
        logger.info(
            "Purged %d stale upload session(s) (%d bytes)",
            purged["removed_sessions"],
            purged["freed_bytes"],
        )
    host = os.environ.get("WICKETTRACKER_HOST", settings.DEFAULT_HOST)
    port = int(
        os.environ.get("WICKETTRACKER_PORT")
        or os.environ.get("DEFAULT_APP_PORT")
        or str(settings.DEFAULT_PORT)
    )
    server = ReusableThreadingHTTPServer((host, port), RequestHandler)
    _ensure_frontend_dist_async()

    shutting_down = False

    def _handle_sigterm(_signum: int, _frame: object) -> None:
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        threading.Thread(target=server.shutdown, daemon=True).start()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _handle_sigterm)

    logger.info("WicketTracker API listening on http://%s:%s", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        logger.info("Stopping WicketTracker API")
        server.server_close()
