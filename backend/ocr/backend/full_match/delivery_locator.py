"""Primary delivery localisation.

The scoreboard transition timestamp is NOT the ball timestamp.  Scoreboards lag the action, replays and
DRS graphics follow it, and fusion adds latency.  We bound the delivery from PRIMARY-timeline evidence:

  lower bound : first sighting of the previous stable state (or the moment live play resumed after a
                replay).  The wicket ball happens after that.
  upper bound : first sighting of the NEW state.
  cap         : at most cfg.max_delivery_window before the upper bound.

Tightening evidence (replay / DRS / OUT text) is applied ONLY when it is unambiguously attributable to THIS
delivery, because evidence belonging to the PREVIOUS ball (its replay, its review) would otherwise cut the
window off before the real ball -- a failure found on the real-OCR synthetic run (window [112,114], ball at 136):

  * attribution by recency: an activity block that ends within ``attribution_slack`` of the new scoreboard
    belongs to this wicket  -> its START is an upper bound;
    a block that ended earlier belongs to a previous delivery -> its END is a lower bound;
  * a DRS episode that ended NOT OUT / OVERTURNED cannot belong to a ball that produced a wicket
    -> always a lower bound;
  * plausibility: no delivery can occur sooner than ``min_ball_gap`` after the lower bound, so any
    tightening producing a narrower window is discarded (evidence is then marked ignored);
  * weak visual-only replay segments (slow-mo / pHash) never bound a window.

A wide window that CONTAINS the ball is preferred over a tight one that excludes it; a later YOLO
ball/pitch stage refines it.  Chronology anchors everything, so a later replay (with stronger OCR) can
never move the selection.
"""


def _clusters(times, gap=20.0):
    out = []
    for t in sorted(times):
        if out and t - out[-1][1] <= gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out


def _merge_packages(blocks, gap):
    """Consecutive replay / slow-mo / alternate-angle segments (or DRS / OUT blocks) of the same kind that
    are within `gap` seconds form ONE package for a single wicket."""
    out = []
    for a, b, tag, prev in sorted(blocks):
        m = next((x for x in reversed(out) if x[2] == tag and x[3] == prev and a - x[1] <= gap), None)
        if m is not None:
            m[1] = max(m[1], b)
        else:
            out.append([a, b, tag, prev])
    return [tuple(x) for x in sorted(out)]


def locate_delivery(prev, new, replay_detector, out_times, drs_episodes, cfg, prev_run_start=None):
    """Localise a wicket delivery using L/R bounds around the scoreboard transition."""
    lower = prev.first_seen if prev.first_seen is not None else prev.timestamp
    if prev_run_start is not None:
        lower = max(lower, prev_run_start)

    new_first = new.first_seen if new.first_seen is not None else new.timestamp
    upper = max(new_first, lower)
    slack, gap = cfg.attribution_slack, cfg.min_ball_gap
    ev = []

    if isinstance(drs_episodes, dict):
        drs_episodes = [drs_episodes]

    blocks = []
    if replay_detector is not None:
        for seg in replay_detector.strong_segments_in(lower, upper):
            blocks.append((seg['start'], seg['end'], 'replay', False))

    for e in (drs_episodes or []):
        if e is None or e.get('end') is None:
            continue
        if e['end'] < lower - 1 or e['start'] > upper + slack:
            continue
        blocks.append((e['start'], e['end'], 'drs',
                       e.get('state') in ('OVERTURNED', 'CONFIRMED_NOT_OUT')))

    rep = replay_detector.strong_segments_in(lower - 5, upper + 5)         if replay_detector is not None else []
    live_outs = [
        t for t in (out_times or [])
        if not any(r['start'] - 1.5 <= t <= r['end'] + 1.5 for r in rep)
    ]
    for a, b in _clusters(live_outs):
        if lower <= a <= upper:
            blocks.append((a, b, 'out_text', False))
    blocks = _merge_packages(blocks, gap=cfg.package_gap)

    # L = previous primary delivery boundary.
    start = lower
    end = upper
    upper_cands = []

    for a, b, tag, definitely_prev in blocks:
        belongs_to_this = (not definitely_prev) and (b >= upper - slack)
        if belongs_to_this:
            upper_cands.append((a, tag))
        elif upper - b >= gap:
            if b > start:
                start = b
                ev.append(f'start_after_previous_{tag}_block')
        else:
            ev.append(f'ignored_{tag}_block_too_close_to_new_scoreboard')

    # R = first strong replay beginning around the scoreboard transition.
    # Search from T-2s through T+15s so scoreboard delay does not cause us
    # to miss the replay boundary.
    replay_after = []
    if replay_detector is not None:
        replay_after = [
            r for r in replay_detector.strong_segments_in(
                max(lower, new_first - 2.0), new_first + 15.0
            )
            if r.get('start') is not None and r['start'] >= new_first - 2.0
        ]

    if replay_after:
        replay_after.sort(key=lambda r: r['start'])
        replay_r = replay_after[0]['start']
        if replay_r > start:
            end = min(replay_r, new_first + 15.0)
            ev.append('upper_bound_first_replay_after_wicket_signal')
    else:
        end = max(end, new_first)
        ev.append('upper_bound_scoreboard_transition_fallback')

    # Tighten R when a confirmed non-replay evidence block belongs to this
    # transition, but never extend beyond the replay/fallback boundary.
    for a, tag in sorted(upper_cands):
        if a - start >= gap and a < end:
            end = a
            ev.append(f'end_before_{tag}_block_start')
            break
        elif a - start < gap:
            ev.append(f'ignored_{tag}_bound_window_too_narrow')

    if end - start > cfg.max_delivery_window:
        start = end - cfg.max_delivery_window
        ev.append('capped_to_max_delivery_window')
    if start >= end:
        start = max(0.0, end - 2.0)
        ev.append('degenerate_window_widened')

    width = end - start
    quality = 'TIGHT' if width <= 15 else (
        'NORMAL' if width <= cfg.wide_window_threshold else 'WIDE'
    )
    return {
        'start': start,
        'end': end,
        'width': width,
        'quality': quality,
        'evidence': ev,
        'old_state_first_seen': lower,
        'new_state_first_seen': new_first,
    }
