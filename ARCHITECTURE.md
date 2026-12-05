# WicketTracker architecture

## Components

- React/Vite frontend: upload UI, progress polling, result cards, history, and themes.
- Python HTTP API: sessions, upload validation, job orchestration, artifact serving.
- OCR pipeline: scoreboard observation, cricket chronology, wicket validation, and clip extraction.
- Tracking pipeline: pitch and ball detection, temporal association, bounce estimation, and line/length analytics.
- Local storage: uploaded videos and generated analyses under `backend/data/` or `WICKETTRACKER_DATA_DIR`.
- Optional Modal worker: on-demand A10G GPU analysis with temporary input/output storage.

## Processing flow

For Full Match mode:

1. The API saves one complete match video.
2. The OCR pipeline processes scoreboard evidence and extracts verified wicket clips.
3. Verified clips are tracked independently.
4. Aggregate maps and an HTML report are generated.

For Individual Clips mode:

1. The API saves each selected clip.
2. Each clip is decoded and processed by the shared tracking pipeline.
3. Confirmed trajectories are combined for aggregate analytics.

The API does not simulate outputs: every response is based on processed video frames.

When `WICKETTRACKER_EXECUTION_BACKEND=modal`, the local API uploads selected videos
to a temporary Modal Volume, starts a GPU job, polls its progress, and retrieves
approved report artifacts for the existing UI. The per-job cloud files are removed
after retrieval; local mode remains the default.
