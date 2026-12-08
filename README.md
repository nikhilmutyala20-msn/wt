# WicketTracker

WicketTracker analyses cricket broadcast footage and delivery clips to find where the ball pitched, classify line and length on a standard 20.12 m × 3.05 m MCC pitch, and generate pitch maps and an HTML coaching report.

Internal ball tracking is used strictly to preserve temporal continuity across frames so the bounce frame and ground pitching coordinates can be estimated—not to reconstruct or draw full ball-flight curves.

## Modes

1. **Full Match (`full_match`)** — Upload a full match video. The OCR pipeline scans the scoreboard, filters replays and overturned DRS reviews, extracts verified wicket-taking delivery clips, and runs pitching-point analysis on each clip.
2. **Individual Clips (`single_clip`)** — Upload up to 20 delivery clips directly. Each clip runs through pitch detection, pitch-corridor ball tracking, bounce identification, length/line classification, and heatmap generation.

Uploaded source videos are cleaned up automatically after an analysis completes.

## Quick Start

### Local Setup

```bash
# Python runtime (required for CV/OCR video analysis)
pip install -r backend/requirements.txt

# Frontend build
npm --prefix frontend install
npm run build

# Start API + built frontend (http://127.0.0.1:3000)
npm start
```

Place `pitch_detector.pt` and `ball_detector.pt` inside `backend/models/` (or point `WICKETTRACKER_MODEL_DIR` to your weights directory).

### Docker

```bash
docker compose up --build
```

### CLI & Tests

```bash
# Run unit, integration, and regression tests
npm test

# Pipeline CLI self-test (homography + zone/line checks)
python3 backend/ball_tracking_pipeline.py --self-test

# Analyze a video or folder of clips directly
python3 backend/ball_tracking_pipeline.py --source path/to/clips --output-dir ./outputs

# Synthetic benchmark & optional ground-truth evaluation
python3 scripts/evaluate_pipeline.py --synthetic
```

## Project Layout

```text
backend/
  api.py                    # HTTP entrypoint (re-exports backend.api_server)
  api_server/               # Request handler, upload sessions, job tracking, runner
  ball_detection/           # Pitch-corridor ball detector
  ball_tracking/            # Camera-cut detector, DP ball linker, bounce detector
  ball_tracking_pipeline.py # Pipeline facade + CLI
  config/                   # Environment settings & MCC pitch constants
  heatmap/                  # Broadcast KDE, top-down/dual maps, matrix & HTML report
  inference/                # Ultralytics YOLO loader + pure-NumPy .pt fallback
  length_classification/    # Pace/spin length zones, line, corridor & LBW rules
  models/                   # Detector weights
  ocr/                      # Full-match scoreboard OCR, chronology & clip extraction
  pitch_detection/          # Pitch detector & planar homography geometry
  pitching_point/           # Pitching-point estimation
  video_processing/         # Streaming two-pass video processor
frontend/                   # React + Vite + Tailwind web interface
scripts/                    # Evaluation harness
tests/                      # Unit, integration, and regression tests
```

## Further Docs

- [Architecture](ARCHITECTURE.md)
- [API Reference](API.md)
