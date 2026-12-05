# WicketTracker — Full-Match Wicket Delivery Clips (v13)

Reads the scoreboard of a full cricket match video with OCR, finds every wicket, and cuts one validated MP4 clip of the
**delivery that took the wicket** (run-up, delivery, dismissal, short aftermath).

Runs on Colab GPU, Colab TPU runtime, or local CPU/GPU (with EasyOCR or automatic Tesseract fallback).

## Run on GitHub Release Matches (`v1.0` & `v2.0`)

To automatically download, run, and verify both full T20I matches from the GitHub releases against their 15-wicket ground truths:

* **v1.0** (`https://github.com/nikhilmutyala20-msn/datasets/releases/tag/v1.0` — West Indies vs India, 2nd T20I, Aug 6, 2023, Guyana — IND 152/7, WI 155/8, 15 wickets)
* **v2.0** (`https://github.com/nikhilmutyala20-msn/datasets/releases/tag/v2.0` — West Indies vs India, 2nd T20I, Aug 1, 2022, St Kitts — IND 138/10, WI 141/5, 15 wickets)

```bash
pip install -r requirements.txt
python tools/run_github_releases.py --match all --work-dir /content/wickettracker_releases
```

## Standard CLI & Colab Run

Colab: open `notebooks/WicketTracker_FullMatch_Colab.ipynb` (GPU) or `notebooks/WicketTracker_FullMatch_Colab_TPU.ipynb`
(TPU), point it at your video or run the built-in GitHub Release (`v1.0` / `v2.0`) cell, and run all cells.

CLI:

```bash
pip install -r requirements.txt
python main.py --video match.mp4 --output-dir output          # add --cpu if there is no GPU
python main.py --video match.mp4 --output-dir output --start 0 --end 300 --no-clips   # smoke test
python tools/audit_clips.py output                              # contact sheet + verdict per clip
python -m pytest -q                                             # unit/integration tests (337 tests)
```

## Output

```
output/
├── clips/
│   ├── verified/             one validated MP4 per eligible confirmed wicket
│   ├── review/                confirmed wicket clips that failed one or more automated checks
│   └── candidates/            unconfirmed/candidate clips, never labelled verified
├── run_report.json           START HERE: trust OK/REVIEW, wickets found vs. what the scoreboard reached, clip statuses
├── clip_manifest.json        per wicket: anchor_reason, validation (VERIFIED / UNRESOLVED / REVIEW_REQUIRED) and the reasons
├── review_queue.json         wickets with NO clip (unreliable scoreboard evidence): T, L, R, search window, reasons
├── events.json               every wicket event with its evidence
├── rejected_events.json      duplicates, DRS-overturned wickets, wickets the scoreboard took back
├── match_timeline.json, innings.json, chronology.json, drs.json, replay_segments.json
└── scoreboard_observations.json, tracker.json, runtime.json, checkpoint.json
```

`run_report.json` compares the wickets with a confirmed event against the highest wicket count the scoreboard reached in
each innings. `trust: REVIEW` lists exactly what to look at (missing wicket number, duplicate, unresolved clip,
scoreboard rarely readable).

## How a clip is placed

1. A wicket event exists only when the scoreboard wicket count goes up by one (or a dismissal graphic appears after the
   last readable scoreboard of an innings). A wicket the scoreboard takes back (DRS) is retracted.
2. The scoreboard lags the ball by ~7 s (caught) to 15–180 s (DRS, stumping, run-out), so the wicket-count change is only
   a **signal `T`**, never the delivery time. The delivery is bounded on the scoreboard timeline
   (`backend/full_match/wicket_localizer.py`):
   * `L` = change time of the previous confirmed delivery (when over.ball changes together with the wicket, the ball-change
     immediately before it);
   * `R` = first strong replay start at/after `T − 2 s`; if no replay is detected, `T + 12 s`;
   * the wicket delivery is the **last reliable pre-`T` live-wide (bowler-end) shot inside `[L, R]`**
     (`backend/common/delivery_shot.py` finds shots; replays, DRS/HawkEye overlays, slow motion, close-ups are rejected),
     with automatic extended lookback up to `240 s` before `R` for lengthy 3rd-umpire reviews;
   * Normal wicket clip = `live_wide.start − 1 s` (never before `L`) to `live_wide.end + 7 s` (never after `R`).
   * **First ball of an innings (`0.1`):** When a wicket falls on `0.1` (even if `0.0` was never shown before the dismissal),
     the `0/0 (0.0) -> 0/1 (0.1)` transition is synthesized automatically and receives a 12-second clip starting up to 4 seconds
     before the localized live-wide shot.
3. **No guessing.** If the scoreboard / over.ball evidence is unreliable or missing or no reliable live-wide shot exists in
   `[L, R]`, **no clip is cut**. The wicket is listed in `review_queue.json` / `clip_manifest.json` (`REVIEW_REQUIRED`) with its
   search window and reasons, and `run_report.json` shows `trust: REVIEW`.
4. Each innings+wicket number is emitted at most once. Each fresh run rebuilds the generated `clips/` directory to
   avoid stale duplicates. The cut clip is re-scanned and the event-specific localized source shot must be fully inside
   the clip; otherwise it is placed in `clips/review/` as `UNRESOLVED`, never silently `VERIFIED`.
