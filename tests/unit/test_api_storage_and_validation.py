"""Integration and unit tests for HTTP API validation, upload sessions, storage cleanup, and job tracking."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from backend.api_server import RequestHandler, jobs, runner, storage


class TestAPIStorageAndHTTP(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        storage.configure_data_dir(self._tmp.name)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), RequestHandler)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)
        self._tmp.cleanup()

    def _request(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            method=method,
            headers=headers or {},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_health_and_initial_storage(self):
        status, payload = self._request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"status": "ok"})

        status, summary = self._request("GET", "/api/storage")
        self.assertEqual(status, 200)
        self.assertEqual(summary["analysis_count"], 0)
        self.assertEqual(summary["upload_sessions"], 0)

    def test_session_and_upload_validation(self):
        status, err = self._request(
            "POST",
            "/api/sessions",
            body=json.dumps({"mode": "invalid_mode"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        self.assertIn("valid upload mode", err["detail"])

        status, sess = self._request(
            "POST",
            "/api/sessions",
            body=json.dumps({"mode": "single_clip"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 201)
        sid = sess["session_id"]

        # Reject unsupported extension
        status, err = self._request(
            "POST",
            f"/api/uploads?mode=single_clip&session_id={sid}&filename=notes.txt",
            body=b"hello",
        )
        self.assertEqual(status, 400)

        # Reject empty upload
        status, err = self._request(
            "POST",
            f"/api/uploads?mode=single_clip&session_id={sid}&filename=clip.mp4",
            body=b"",
        )
        self.assertEqual(status, 400)

        # Valid upload with path-traversal prefix stripped cleanly
        video_bytes = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
        status, uploaded = self._request(
            "POST",
            f"/api/uploads?mode=single_clip&session_id={sid}&filename=../../match_delivery.mp4",
            body=video_bytes,
        )
        self.assertEqual(status, 201)
        self.assertEqual(uploaded["filename"], "match_delivery.mp4")
        self.assertEqual(uploaded["size_bytes"], len(video_bytes))

        status, listed = self._request("GET", f"/api/uploads?mode=single_clip&session_id={sid}")
        self.assertEqual(status, 200)
        self.assertEqual(len(listed["uploads"]), 1)
        self.assertEqual(listed["uploads"][0]["upload_id"], uploaded["upload_id"])

        # Reject duplicate upload_id in analysis request
        status, err = self._request(
            "POST",
            "/api/analysis",
            body=json.dumps({
                "mode": "single_clip",
                "session_id": sid,
                "upload_ids": [uploaded["upload_id"], uploaded["upload_id"]],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        self.assertIn("more than once", err["detail"])

        # Cleanup endpoint removes session directory
        status, cleaned = self._request("POST", "/api/storage/cleanup", body=b"{}")
        self.assertEqual(status, 200)
        self.assertEqual(cleaned["removed_sessions"], 1)
        self.assertEqual(cleaned["upload_sessions"], 0)

    def test_artifact_and_analysis_delete_guards(self):
        status, _ = self._request("GET", "/api/analyses/not-a-uuid/status")
        self.assertEqual(status, 404)

        aid = "0123456789abcdef0123456789abcdef"
        analysis_dir = storage.ANALYSIS_DIR / aid
        analysis_dir.mkdir(parents=True, exist_ok=True)
        (analysis_dir / "analysis_summary.json").write_text(
            json.dumps({"analysis_id": aid, "mode": "single_clip", "created_at": time.time()}),
            encoding="utf-8",
        )
        (analysis_dir / "secret.txt").write_text("hidden", encoding="utf-8")

        # Non-allowlisted artifact cannot be downloaded
        status, _ = self._request("GET", f"/api/analyses/{aid}/artifacts/secret.txt")
        self.assertEqual(status, 404)

        status, listed = self._request("GET", "/api/analyses")
        self.assertEqual(status, 200)
        self.assertEqual(len(listed["analyses"]), 1)

        status, deleted = self._request("DELETE", f"/api/analyses/{aid}")
        self.assertEqual(status, 200)
        self.assertEqual(deleted["deleted"], aid)
        self.assertFalse(analysis_dir.exists())

    def test_job_tracker_lifecycle(self):
        aid = "abcdef0123456789abcdef0123456789"
        jobs.register_analysis_job(aid)
        self.assertEqual(jobs.get_analysis_job(aid)["status"], "queued")
        jobs.update_analysis_job(aid, status="running", progress=45.0, stage="Tracking")
        self.assertEqual(jobs.get_analysis_job(aid)["progress"], 45.0)
        # Monotonic progress clamp before completion
        jobs.update_analysis_job(aid, progress=10.0)
        self.assertEqual(jobs.get_analysis_job(aid)["progress"], 45.0)
        jobs.update_analysis_job(aid, status="complete", progress=100.0)
        self.assertEqual(jobs.get_analysis_job(aid)["status"], "complete")
        self.assertEqual(jobs.get_analysis_job(aid)["progress"], 100.0)

    def test_persist_ocr_diagnostics_omits_directory_from_public_summary(self):
        with tempfile.TemporaryDirectory() as ocr_tmp, tempfile.TemporaryDirectory() as out_tmp:
            ocr_dir = Path(ocr_tmp)
            out_dir = Path(out_tmp)
            (ocr_dir / "events.json").write_text("[]", encoding="utf-8")
            (ocr_dir / "run_report.json").write_text(
                json.dumps({"trust": "REVIEW", "reasons": ["no scoreboard"], "scoreboard_visible_fraction": 0.1}),
                encoding="utf-8",
            )
            summary = runner.persist_ocr_diagnostics(ocr_dir, out_dir, [])
            self.assertNotIn("directory", summary)
            self.assertTrue((out_dir / "ocr_diagnostics" / "ocr_diagnostics.json").is_file())


if __name__ == "__main__":
    unittest.main()
