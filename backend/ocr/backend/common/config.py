"""Single configuration object used by every stage of the pipeline.

(v5 defined a Config that nothing imported; every module hard-coded its own
constants.  All tunables now live here and are passed explicitly.)
"""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # --- sampling -----------------------------------------------------
    sample_seconds: float = 1.0          # base OCR cadence
    dense_sample_seconds: float = 0.5    # used around scoreboard changes / OUT / REVIEW
    dense_window_seconds: float = 12.0
    flip_dense_seconds: float = 6.0      # dense sampling after a reading disagrees with the stable score
    # --- OCR / discovery ----------------------------------------------
    min_ocr_confidence: float = 0.20     # per-box floor (EasyOCR conf is often low on small digits)
    global_scan_max_width: int = 1280    # downscale for full-frame discovery scans
    rediscover_every_seconds: float = 20.0   # periodic global scan even while tracking
    trigger_global_interval: float = 1.0     # min spacing of global scans inside a trigger window (OUT/REVIEW/wicket)
    roi_pad_frac: float = 0.35           # padding of tracked ROI (fraction of its size)
    roi_upscale_min_height: int = 96     # ROI crops shorter than this are upscaled
    roi_fail_before_global: int = 3      # consecutive ROI failures before a global scan
    ocr_cache_diff: float = 2.0          # mean abs pixel diff below which ROI OCR is reused
    ocr_cache_block_diff: float = 6.0    # ...and no 8x8px block may differ by more than this (single flipped digit)
    scoreboard_accept_threshold: float = 0.55
    enhanced_roi_retry: bool = True      # retry a failed ROI read once on a contrast-enhanced crop
    drop_bowler_figures: bool = True     # strip bowler 'W-R (O.B)' panel from score/over candidates
    max_bowler_overs: int = 10           # parenthesised overs <= this next to a W-R pair are bowler figures
    # --- temporal fusion ----------------------------------------------
    fusion_window: int = 7
    fusion_min_support: int = 2          # observations needed to promote a new stable value
    fusion_min_weight: float = 0.75      # accommodates EasyOCR confidence while requiring >=2 agreeing observations
    # --- chronology ---------------------------------------------------
    max_over: int = 250
    max_wickets: int = 10
    max_runs_per_ball: int = 7
    replay_regress_runs: int = 3         # regress of >= this many runs => not primary
    reanchor_seconds: float = 150.0      # non-primary chain persisting this long is re-anchored
    reset_confirm_seconds: float = 25.0  # start-like state must persist this long to be a new innings
    # --- delivery window / clip --------------------------------------
    max_delivery_window: float = 45.0
    wide_window_threshold: float = 30.0
    # Final wicket clip extraction. These are used only after the event has been
    # confirmed; the extractor localises an anchor first, then applies this padding.
    preroll_seconds: float = 5.0
    postroll_seconds: float = 6.0
    min_clip_seconds: float = 10.0
    max_clip_seconds: float = 15.0
    clip_anchor_offset_from_transition: float = 2.5
    attribution_slack: float = 15.0      # evidence ending within this of the new scoreboard belongs to THIS wicket
    package_gap: float = 20.0            # replay/DRS/OUT blocks closer than this form one package (one wicket)
    min_ball_gap: float = 8.0            # a delivery cannot occur sooner than this after the previous state appeared
    out_link_seconds: float = 90.0       # OUT text -> scoreboard transition association
    # --- v10: delivery localisation by picture, revert handling, extra clips -------------
    use_shot_anchor: bool = True         # anchor the clip on the live bowler-end shot instead of the scoreboard change
    shot_lookback_seconds: float = 120.0 # how far before the scoreboard change to look for the delivery
    shot_preroll_seconds: float = 4.0    # run-up included before the shot start
    shot_min_clip_seconds: float = 12.0
    shot_max_clip_seconds: float = 22.0
    shot_postroll_seconds: float = 3.0   # kept after the scoreboard change (when it is inside the max length)
    fallback_lookback_seconds: float = 20.0   # no live shot found: clip = [flip-20, flip+3] flagged delivery_not_located
    revert_window_seconds: float = 180.0 # a wicket that the scoreboard takes back within this long is a DRS revert
    revert_confirm_obs: int = 2
    revert_confirm_seconds: float = 1.0
    backfill_innings_start_wickets: bool = True   # wickets already down when an innings is first read are not lost
    backfill_lookback_seconds: float = 420.0
    terminal_out_text_window: float = 240.0       # OUT text after the last readable scoreboard of an innings
    terminal_out_text_overlap: float = 6.0        # ...or at most this long before it (board still up while the graphic shows)
    candidate_clips: bool = True         # also cut clips (clips/candidates/) for unconfirmed wicket events
    candidate_clip_sources: tuple = ('scoreboard_transition',)   # only wickets PROVEN by a scoreboard count change get a candidate clip;
                                                                  # OUT-text-only and multi-wicket guesses never do (they were ~40% false)
    wicket_persist_seconds: float = 90.0 # a scoreboard wicket that the scoreboard keeps this long beats a DRS/label doubt -> CONFIRMED
    learn_ad_markers: bool = True        # learn LED-hoarding / sponsor text automatically (see ad_marker_* below)
    ad_marker_min_repeats: int = 3       # the same OUT-bearing text seen in this many separate episodes ...
    ad_marker_min_gap: float = 120.0     # ... at least this many seconds apart is advertising, not a dismissal
    ad_board_markers: tuple = ()         # optional extra LED-hoarding strings; normally LEARNED from the video (learn_ad_markers)
    # --- v12: wicket clip localisation on the scoreboard timeline (L / T / R) ----------
    # T = when the wicket COUNT first rose on the scoreboard (a signal, NOT the delivery time).
    # L = change time of the previous confirmed delivery (lower bound).  R = first replay start at/after T-lead
    # (upper bound), or T + wicket_no_replay_r_seconds when no replay is detected.  The clip is built around the
    # LAST reliable live-wide shot inside [L, R] (the FIRST one for a wicket on the first ball of an innings).
    wicket_replay_lead_seconds: float = 2.0         # replay search starts at T - this
    wicket_replay_search_ahead_seconds: float = 15.0   # ... and ends at T + this
    wicket_replay_min_seconds: float = 2.0          # a replay segment shorter than this is a blip, not a reliable R
    wicket_no_replay_r_seconds: float = 12.0        # R fallback when no replay is detected (spec: T + 10-15 s)
    wicket_min_live_wide_seconds: float = 2.0       # a live-wide shot shorter than this is not a delivery
    wicket_relaxed_min_live_wide_seconds: float = 0.75  # fallback min live-wide length when camera pans early to outfield catch
    wicket_replay_overlap_tolerance: float = 1.0    # a shot overlapping a replay/DRS block by more than this is not live
    wicket_search_max_seconds: float = 120.0        # never scan further back than this before R (bounds decode cost)
    wicket_min_scoreboard_confidence: float = 0.55  # fused confidence of the post-wicket state (== accept threshold)
    wicket_clip_pre_seconds: float = 1.0            # normal clip starts live_wide.start - this (never before L)
    wicket_clip_post_seconds: float = 7.0           # normal clip ends live_wide.end + this (never after R)
    wicket_first_ball_clip_seconds: float = 12.0    # first-ball-of-innings wicket: fixed 12-second clip
    wicket_first_ball_clip_pre_seconds: float = 4.0 # include run-up before the selected first delivery shot
    wicket_min_clip_seconds: float = 3.0            # a localised clip shorter than this is flagged for review
    extract_all_deliveries: bool = False            # optional: also extract a clip for every detected delivery in clips/all_deliveries/
    # --- replay -------------------------------------------------------
    replay_merge_gap: float = 6.0
    phash_history_seconds: float = 900.0
    phash_hamming: int = 4
    scene_cut_threshold: float = 38.0
    # --- misc ---------------------------------------------------------
    write_raw_observations: bool = True
    debug: bool = False
    # --- execution / long-run safety --------------------------------
    require_gpu: bool = False
    enable_tpu_runtime: bool = True
    checkpoint_seconds: float = 60.0
    checkpoint_warmup_seconds: float = 60.0

    def to_dict(self):
        return asdict(self)
