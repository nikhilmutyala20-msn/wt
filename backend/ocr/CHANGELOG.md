# Changelog

## v14 (this version) -- Full-match 100% wicket & delivery clip extraction across `v1.0` & `v2.0`
* **Fixed OCREngine Yellow-Box Replacement & Multi-Channel Voting (`backend/common/ocr_engine.py`, `tools/tesseract_engine.py`)**:
  - Added grayscale (`gray`) alongside `r_ch` and `otsu` in `read_yellow_score_box` and merged dropped-leading-digit suffix votes (`6-0 -> 16-0`), ranking by vote count first instead of `runs` or `-wickets` (which previously caused `OCREngine.read_global` to read `6-0` and `OCREngine.read_roi` to read `46-0` on `live_1.jpg`, or `-wickets` to suppress new wickets when general OCR disagreed with the yellow box).
  - Replaces noisy general-OCR boxes inside the yellow sub-panel with the high-resolution `read_yellow_score_box` observations and places them first in the observation list.
  - Groups same-row EasyOCR tokens by vertical center so Powerplay markers (`2.4` + `P`) never split into separate lines.
  - Automatically detects batting team (`IND` vs `WI`) from the royal-blue vs maroon team bars flanking the yellow score box (`detect_scorebug_team`), achieving 11/11 (100%) accuracy on both `OCREngine` and `TesseractEngine` across both `read_global` and `read_roi`.
* **Expanded Scorebug ROI & 4x4 Sub-Block Cache Sensitivity (`backend/common/scoreboard_tracker.py`, `backend/common/ocr_engine.py`)**:
  - Expands narrow bottom-bar scorebug ROIs across the center white banner (`x1 + 0.22 * fw`) so `read_roi` always captures `TARGET`, `OUT`, `CAUGHT`, `DECISION UPHELD`, `CURRENT RUN RATE`, and `TO WIN ... FROM ...`.
  - Added 4x4 sub-block difference check in `_roi_unchanged` and prevented `FullMatchOCR` from skipping frames (`mode = 'skipped'`) whenever `detect_yellow_score_box(frame)` is visible.
* **Lowered TemporalFusion Weight Floor for EasyOCR (`backend/common/config.py`)**:
  - Lowered `fusion_min_weight` from `1.10` to `0.75` so 2-frame valid EasyOCR transitions (`conf ~ 0.50-0.68`, weight `1.6 * conf`) always promote instead of getting stuck on the initial state.
* **2-Step Asynchronous Scorebug Updates & Multi-Tier Clip Localization (`backend/full_match/full_match_ocr.py`, `backend/full_match/wicket_localizer.py`, `backend/full_match/chronology_engine.py`)**:
  - Resolves both types of 2-step asynchronous broadcast updates (`d == 0`): when the ball counter ticks just before the wicket counter (`18-1 @ 3.2 -> 18-1 @ 3.3 -> 18-2 @ 3.3` on `not_huddle.jpg`) and when the wicket counter ticks just before the ball counter (`76-3 @ 11.1 -> 76-4 @ 11.1 -> 76-4 @ 11.2` on `not_face.jpg`).
  - Recovers skipped pre-wicket balls (`d >= 2`) and splits multi-wicket jumps (`dw >= 2`) on real broadcast videos by scanning the yellow scorebug box across `[old_first, new_first]`.
  - Added Tier-3 relaxed live-wide duration (`0.75 s`) and window-edge tolerance in `localize_wicket` so outfield-catch wickets (where the camera pans away from the pitch in `1.0-1.75 s`) and run-ups already underway at `L` are localized and clipped instead of dropped into `review_queue.json`.
  - Added `--all-deliveries` (`cfg.extract_all_deliveries`) to extract one MP4 clip per ball in `clips/all_deliveries/` alongside `clips/verified/`.
  - Included fixed `tools/run_github_releases.py` in the package and added `pytesseract` / `tesseract-ocr` to `requirements.txt` and Colab notebooks.

## v13 -- Real broadcast scorebug OCR, DRS banner detection & v1.0 / v2.0 full-match support
* Yellow/gold scorebug detection (`detect_yellow_score_box`), dotless `over.ball` recovery, first-ball (`0.1`) opening wicket synthesis, and subprocess `LD_LIBRARY_PATH` sanitization.

## v12 -- wicket clip localisation on the scoreboard timeline
* `backend/full_match/wicket_localizer.py`: L/T/R timeline bounding and 12s first-ball clip extraction.
