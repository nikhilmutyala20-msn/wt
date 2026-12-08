# API Reference

Served by `backend/api.py` (`backend/api_server/handler.py`). All `/api/*` endpoints return JSON except binary uploads on `POST /api/uploads` and artifact downloads.

## Health & Storage

- `GET /api/health` → `200 { "status": "ok" }`
- `GET /api/storage` → `200 { "uploads_bytes", "analyses_bytes", "upload_sessions", "analysis_count" }`
- `POST /api/storage/cleanup` — Optional body `{ "clear_analyses": false }`. Purges upload sessions (and saved analyses when `clear_analyses` is `true`).

## Sessions & Uploads

- `POST /api/sessions` — Body `{ "mode": "single_clip" | "full_match" }` → `201 { "session_id", "mode" }`
- `POST /api/uploads?mode=<mode>&session_id=<id>&filename=<name>` — Streams raw video bytes (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, max `WICKETTRACKER_MAX_UPLOAD_BYTES`, default 5 GiB) → `201 { "upload_id", "filename", "size_bytes" }`
- `GET /api/uploads?mode=<mode>&session_id=<id>` → `200 { "uploads": [...], "mode", "session_id" }`

## Analysis & Artifacts

- `POST /api/analysis` — Body `{ "mode", "session_id", "upload_ids": [...] }` (1–20 unique IDs; `full_match` requires 1) → `202 { "analysis_id", "status_url" }`
- `GET /api/analyses/<analysis_id>/status` → `200` job status (`queued`, `running`, `complete`, `failed`) with `progress`, `stage`, and `result` when complete.
- `GET /api/analyses` → `200 { "analyses": [...] }` (saved analyses ordered newest first)
- `GET /api/analyses/<analysis_id>/artifacts/<filename>` — Serves an allowlisted output artifact (`pitch_kde_heatmap_12_wickets.png`, `output_2_topdown_pitch_length_map.png`, `output_3_broadcast_and_length_zone_pitch_map.png`, `line_length_matrix_heatmap.png`, `coach_wicket_zone_heatmap_report.html`).
- `DELETE /api/analyses/<analysis_id>` → `200 { "deleted", ...storage_summary }`
