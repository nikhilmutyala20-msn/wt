# WicketTracker API

The API listens on `127.0.0.1:8000` by default.

## Health

- `GET /api/health`

## Upload sessions

- `POST /api/sessions` - JSON body: `{"mode":"single_clip"}` or `{"mode":"full_match"}`
- `POST /api/uploads?filename=<name>&mode=<mode>&session_id=<id>` - raw video request body
- `GET /api/uploads?mode=<mode>&session_id=<id>`

## Analyses

- `POST /api/analysis` - JSON body:

```json
{
  "mode": "single_clip",
  "session_id": "<upload-session-id>",
  "upload_ids": ["<upload-id>"]
}
```

This returns HTTP 202 with `analysis_id` and `status_url`.

- `GET /api/analyses` - list completed analyses retained on the server
- `GET /api/analyses/<analysis-id>/status`
- `GET /api/analyses/<analysis-id>/artifacts/<artifact-name>`

Supported artifact names are the generated pitch heatmaps, top-down pitch map,
broadcast/length-zone map, line-length matrix, and coaching HTML report.
