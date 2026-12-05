# WicketTracker

WicketTracker is an end-to-end cricket broadcast OCR, automatic wicket-clip extraction, and ball-pitching analytics application.

## Features

- **Full Match Mode (Universal Scoreboard OCR v15)**: Reads T20, ODI, and Test scoreboards across top/bottom and light/dark scorebugs (`RUNS/WICKETS` and `WICKETS-RUNS`), filters replays and DRS reviews, extracts verified wicket-taking delivery clips, and runs ball/pitch tracking on each confirmed wicket.
- **Individual Clips Mode**: Processes pre-cut delivery clips (up to 20 per batch) for fast ball detection, camera-cut rejection, perspective homography, trajectory bounce estimation, and line-and-length classification.
- **Automatic Storage Management**: Uploaded source videos are automatically deleted right after analysis completes, keeping only lightweight PNG pitch maps, the interactive HTML coach report, and `analysis_summary.json`. Stale abandoned upload sessions older than 24 hours are purged on server startup.
- **Outputs**:
  - `pitch_kde_heatmap_12_wickets.png`
  - `output_2_topdown_pitch_length_map.png`
  - `output_3_broadcast_and_length_zone_pitch_map.png`
  - `line_length_matrix_heatmap.png`
  - `coach_wicket_zone_heatmap_report.html`

## Project Structure

```text
WicketTracker/
├── backend/
│   ├── api.py                      # HTTP API, static frontend serving, and storage cleanup
│   ├── ball_tracking_pipeline.py   # Pitch/ball tracking, homography, and heatmap rendering
│   ├── models/                     # ball_detector.pt and pitch_detector.pt
│   └── ocr/                        # Full-match OCR v15 (T20/ODI/Test, EasyOCR + Tesseract)
├── frontend/                       # React + Tailwind + Vite web UI
└── frontend/dist/                  # Built production frontend assets
```

## Quick Start (Local PC)

1. Install Python dependencies (and `ffmpeg` + `tesseract-ocr`):

```bash
python -m pip install -r requirements.txt
```

2. Run the backend self-test:

```bash
python backend/ball_tracking_pipeline.py --self-test
```

3. Build the frontend and start the server:

```bash
cd frontend
npm ci
npm run build
cd ..
python backend/api.py
```

Open `http://127.0.0.1:8000` in your browser. (For development with hot reload, run `npm run dev` in `frontend/` alongside `python backend/api.py`.)

## Docker

```bash
docker compose up --build -d
```

Open `http://127.0.0.1:8000` in your browser. The Compose deployment binds only
to localhost and persists uploads and analysis results in the
`wickettracker-data` named volume.

Useful commands:

```bash
docker compose ps
docker compose logs -f wickettracker
docker compose down
```
