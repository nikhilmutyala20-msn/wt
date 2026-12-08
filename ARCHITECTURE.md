# Architecture

WicketTracker splits broadcast event extraction (`backend/ocr/`), computer-vision pitching analysis (`backend/*`), HTTP orchestration (`backend/api_server/`), and the React client (`frontend/`).

## End-to-End Flow

```text
Frontend (React SPA)
   │  REST JSON + binary uploads (/api/*)
   ▼
HTTP Server (backend/api_server)
   ├── Mode A (full_match) ──► backend/ocr (scoreboard OCR, replay/DRS filtering, wicket clips)
   │                                │
   │                                ▼
   └── Mode B (single_clip) ────► VideoDeliveryProcessor (streaming 2-pass decode)
                                    ├── PitchDetector -> PitchGeometry (20.12m x 3.05m homography)
                                    ├── BallDetector (pitch corridor ROI)
                                    ├── InternalBallTracker (camera cuts + temporal chain)
                                    ├── BounceDetector (bounce frame / full-toss fallback)
                                    ├── PitchingPointEstimator + length_classification
                                    └── PitchingDetailsRenderer (4 PNGs + HTML coach report)
```

## Design Notes

- **Streaming Two-Pass Video Reading (`backend/video_processing/processor.py`)**: Scans coarse pitch boxes and camera cuts on Pass 1, stabilizes per-segment baselines, then runs frame-by-frame geometry and ball detection on Pass 2 without holding all decoded BGR frames in memory.
- **Closed-Form Planar Homography (`backend/pitch_detection/geometry.py`)**: Maps pixels to physical pitch coordinates (lateral offset from centre stump, distance from striker's stumps in meters) using MCC dimensions (`20.12 m × 3.05 m`, popping crease at `1.22 m`).
- **Internal Tracking Scope (`backend/ball_tracking/tracker.py`)**: Links ball candidates across up to 8 frames inside each camera segment solely to identify the bounce frame and ground coordinates; full flight-curve reconstruction is intentionally excluded.
- **Pace vs. Spin Classification (`backend/length_classification/classifier.py`)**: Uses flight duration (`>= 0.72 s` for spin when set to `auto`) to switch between pace (`5.0–8.0 m` Good) and spin (`3.0–5.2 m` Good) length thresholds, plus RHB/LHB symmetry for off-side corridor (`0–30.5 cm`) and LBW in-line eligibility.
- **Storage Hygiene (`backend/api_server/storage.py`)**: Uploads are stored in isolated UUID session folders and deleted automatically once analysis finishes; stale upload sessions are purged at startup and on `/api/storage/cleanup`.
