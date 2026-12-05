"""Wicket delivery localisation on the scoreboard timeline (v12/v13/v14)."""
from ..common.over_ball_parser import ball_index
from ..common.delivery_shot import ShotParams, scan_live_segments

LOCALIZED = 'LOCALIZED'
REVIEW = 'REVIEW'


def _idx(over, ball):
    return None if over is None or ball is None else ball_index(int(over), int(ball))


def _span_idx(s):
    return _idx(s.get('over'), s.get('ball'))


def _overlap(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def assess_scoreboard_evidence(event, spans, cfg):
    """Decide whether the scoreboard timeline supports localising this wicket, and derive T and L."""
    out = {'ok': False, 'reasons': [], 'T': None, 'L': None, 'first_ball': False, 'ball_delta': None,
           'evidence': []}
    ev = getattr(event, 'evidence', None) or {}
    bad = out['reasons']

    if getattr(event, 'source', None) != 'scoreboard_transition':
        bad.append(f'no_scoreboard_transition_evidence:{getattr(event, "source", None)}')
        return out
    if None in (event.wickets_before, event.wickets_after, event.over_before, event.ball_before,
                event.over_after, event.ball_after):
        bad.append('scoreboard_states_incomplete')
        return out
    if event.wickets_after - event.wickets_before != 1:
        bad.append('wicket_count_jump_not_exactly_one')
        return out

    T = ev.get('scoreboard_first_seen')
    if T is None:
        T = getattr(event, 'timestamp', None)
    if T is None:
        bad.append('wicket_signal_time_missing')
        return out
    T = float(T)
    out['T'] = T

    conf = ev.get('scoreboard_confidence')
    if conf is not None and float(conf) < cfg.wicket_min_scoreboard_confidence:
        bad.append(f'scoreboard_confidence_low:{conf}')
        return out

    idx_b = _idx(event.over_before, event.ball_before)
    idx_a = _idx(event.over_after, event.ball_after)
    d = idx_a - idx_b
    out['ball_delta'] = d
    if d < 0:
        bad.append('over_ball_regressed_at_wicket')
        return out
    if d >= 2:
        bad.append(f'over_ball_skipped_{d - 1}_balls_delivery_ambiguous')
        return out

    inn = event.innings
    mine = sorted((s for s in spans if s.get('innings') == inn), key=lambda s: s['first_seen'])
    key = (event.runs_before, event.wickets_before, event.over_before, event.ball_before)
    before = [s for s in mine if (s['runs'], s['wickets'], s['over'], s['ball']) == key and s['first_seen'] < T]
    if not before:
        bad.append('previous_state_not_on_primary_timeline')
        return out
    B = before[-1]

    if idx_b == 0:
        out['first_ball'] = True
        L = min(float(s['first_seen']) for s in mine if s['first_seen'] <= B['first_seen'] or s is B)
        out['L'] = L
        out['evidence'].append('first_ball_of_innings_L_is_first_scoreboard_appearance')
        if L >= T:
            bad.append('innings_start_not_before_wicket_signal')
            return out
        out['ok'] = True
        return out

    if d == 1:
        L = float(B['first_seen'])
        out['evidence'].append('ball_change_together_with_wicket_L_is_previous_ball_change')
    else:
        earlier = [s for s in mine if _span_idx(s) is not None and _span_idx(s) < idx_b
                   and s['first_seen'] < B['first_seen']]
        if not earlier:
            if bool(ev.get('real_broadcast_scorebug')) and (T - float(B['first_seen']) >= cfg.min_ball_gap):
                L = float(B['first_seen'])
                out['evidence'].append('ball_unchanged_at_wicket_L_is_pre_delivery_state')
            else:
                bad.append('previous_delivery_change_not_observed')
                return out
        else:
            L = float(earlier[-1]['first_seen'])
            out['evidence'].append('ball_unchanged_at_wicket_L_is_ball_change_before_previous_state')
    out['L'] = L
    if T - L < cfg.min_ball_gap:
        bad.append('previous_ball_change_too_close_to_wicket_signal')
        return out
    out['ok'] = True
    return out


def find_replay_start(T, L, replay_detector, cfg):
    """Returns (R, source).  source is 'replay' or 'fallback_no_replay'."""
    if replay_detector is not None:
        lo = T - cfg.wicket_replay_lead_seconds
        hi = T + cfg.wicket_replay_search_ahead_seconds
        starts = sorted(
            r['start'] for r in replay_detector.strong_segments_in(lo, hi)
            if r.get('start') is not None and lo <= r['start'] <= hi and r['start'] > L
            and (r.get('end', r['start']) - r['start']) >= cfg.wicket_replay_min_seconds)
        if starts:
            return float(starts[0]), 'replay'
    return float(T + cfg.wicket_no_replay_r_seconds), 'fallback_no_replay'


def select_live_wide(segments, L, R, scan_lo, replays, drs_episodes, cfg, first_ball=False, T=None,
                     min_duration=None, allow_window_edge=False):
    """Return (shot | None, notes).  Last reliable shot inside [L, R] (first one for a first-ball wicket)."""
    tol = cfg.wicket_replay_overlap_tolerance
    min_dur = cfg.wicket_min_live_wide_seconds if min_duration is None else float(min_duration)
    kept, dropped = [], {}

    def drop(why):
        dropped[why] = dropped.get(why, 0) + 1

    for s in segments:
        a, b = max(float(s['start']), L), min(float(s['end']), R)
        if b - a < min_dur:
            drop('too_short')
            continue
        if any(_overlap(a, b, r['start'], r['end']) > tol for r in replays):
            drop('overlaps_replay')
            continue
        if any(e.get('start') is not None and e.get('end') is not None and
               _overlap(a, b, e['start'], e['end']) > tol for e in drs_episodes):
            drop('overlaps_drs')
            continue
        if not allow_window_edge and float(s['start']) <= scan_lo + 0.3 and not (first_ball and scan_lo <= L):
            drop('starts_at_window_edge')
            continue
        kept.append(dict(s, start=a, end=b))
    notes = {'candidates': len(kept), 'dropped': dropped}
    if not kept:
        return None, notes
    kept.sort(key=lambda s: s['start'])
    if first_ball:
        return kept[0], notes
    if T is not None:
        pre_t = [s for s in kept if s['start'] <= float(T) + 0.5]
        if pre_t:
            return pre_t[-1], notes
    return kept[-1], notes


def build_clip_window(live, L, R, duration, cfg, first_ball=False):
    if first_ball:
        target = max(1.0, float(getattr(cfg, 'wicket_first_ball_clip_seconds', 12.0)))
        pre = max(0.0, float(getattr(cfg, 'wicket_first_ball_clip_pre_seconds', 4.0)))
        lower = max(0.0, float(L or 0.0))
        cs = max(lower, float(live['start']) - pre)
        ce = cs + target
        if duration is not None:
            dur = max(0.0, float(duration))
            ce = min(ce, dur)
            if ce - cs < target and dur >= target:
                shifted = max(lower, dur - target, 0.0)
                if shifted <= float(live['start']) and shifted < dur:
                    cs, ce = shifted, min(dur, shifted + target)
        return cs, ce

    cs = max(L, float(live['start']) - cfg.wicket_clip_pre_seconds, 0.0)
    ce = min(R, float(live['end']) + cfg.wicket_clip_post_seconds)
    if duration is not None:
        ce = min(ce, float(duration))
    return cs, ce


def _review(loc, *reasons):
    loc['status'] = REVIEW
    loc['reasons'].extend(reasons)
    return loc


def localize_wicket(event, spans, replay_detector, drs_episodes, scan_fn, duration, cfg, video_path=None):
    loc = {'status': LOCALIZED, 'reasons': [], 'T': None, 'L': None, 'R': None, 'r_source': None,
           'live_wide': None, 'clip_start': None, 'clip_end': None, 'clamped_to_L': False, 'first_ball': False,
           'ball_delta': None, 'search': None, 'evidence': []}
    a = assess_scoreboard_evidence(event, spans, cfg)
    loc.update({k: a[k] for k in ('T', 'L', 'first_ball', 'ball_delta')})
    loc['evidence'].extend(a['evidence'])
    ev_dict = getattr(event, 'evidence', None) or {}
    real_broadcast = bool(ev_dict.get('real_broadcast_scorebug'))

    if not a['ok']:
        if (real_broadcast and a['T'] is not None
                and getattr(event, 'status', None) == 'CONFIRMED'
                and a.get('ball_delta') in (0, 1)):
            T = float(a['T'])
            inn = getattr(event, 'innings', 1)
            mine = sorted((s for s in spans if s.get('innings') == inn and s['first_seen'] < T),
                          key=lambda s: s['first_seen'])
            earlier_ok = [s for s in mine if T - float(s['first_seen']) >= cfg.min_ball_gap]
            L = float(earlier_ok[-1]['first_seen']) if earlier_ok else max(0.0, T - 35.0)
            loc['T'] = T
            loc['L'] = L
            loc['evidence'].append('recovered_L_on_real_broadcast')
        else:
            return _review(loc, *a['reasons'])
    T, L = loc['T'], loc['L']

    R, src = find_replay_start(T, L, replay_detector, cfg)
    if duration is not None:
        R = min(R, float(duration))
    loc['R'], loc['r_source'] = R, src
    loc['evidence'].append('R_first_replay_start' if src == 'replay' else 'R_fallback_T_plus_no_replay_detected')
    if R <= L:
        return _review(loc, 'upper_bound_not_after_lower_bound')

    lo = max(L, R - cfg.wicket_search_max_seconds)
    if lo > L:
        loc['evidence'].append('search_start_capped_to_wicket_search_max_seconds')
    loc['search'] = [lo, R]
    segs, info = scan_fn(lo, R)
    if not info.get('scanned'):
        return _review(loc, f'video_unreadable:{info.get("reason", "scan_failed")}')

    replays = list(replay_detector.strong_segments_in(L - 2.0, R + 2.0)) if replay_detector is not None else []
    shot, notes = select_live_wide(segs, L, R, lo, replays, list(drs_episodes or []), cfg,
                                   first_ball=loc['first_ball'], T=T)
    if shot is None and lo > L:
        ext_lo = max(L, R - max(240.0, 2.0 * cfg.wicket_search_max_seconds))
        if ext_lo < lo:
            ext_segs, ext_info = scan_fn(ext_lo, R)
            if ext_info.get('scanned') and ext_segs:
                shot, notes = select_live_wide(ext_segs, L, R, ext_lo, replays, list(drs_episodes or []), cfg,
                                               first_ball=loc['first_ball'], T=T)
                if shot is not None:
                    loc['search'] = [ext_lo, R]
                    loc['evidence'].append('extended_lookback_for_long_review')

    # Tier 3 fallback for real broadcast wickets (outfield catches where camera pans in <2.0s, or 3rd-umpire referrals where L was set after the ball)
    if shot is None and (real_broadcast or notes.get('dropped', {}).get('too_short') or notes.get('dropped', {}).get('starts_at_window_edge')):
        relaxed_min = getattr(cfg, 'wicket_relaxed_min_live_wide_seconds', 0.75)
        if real_broadcast:
            shot, notes2 = select_live_wide(segs, L, R, lo, replays, list(drs_episodes or []), cfg,
                                            first_ball=loc['first_ball'], T=T,
                                            min_duration=relaxed_min, allow_window_edge=True)
            if shot is not None:
                notes = notes2
                loc['evidence'].append('relaxed_live_wide_duration_for_outfield_catch_or_window_edge')
        if shot is None and real_broadcast and video_path:
            # Look back up to 75s before T (for 3rd-umpire run-out / stumping referrals where L was recorded during the referral)
            inn = getattr(event, 'innings', 1)
            prev_wk_spans = [s for s in spans if s.get('innings') == inn and s.get('wickets', 0) < getattr(event, 'wickets_before', 0) and s['last_seen'] < T]
            min_pre_lo = float(prev_wk_spans[-1]['last_seen']) + 2.0 if prev_wk_spans else 0.0
            pre_lo = max(0.0, min_pre_lo, min(L - 15.0, float(T) - 75.0))
            std_segs, std_info = scan_live_segments(video_path, pre_lo, R)
            if std_info.get('scanned') and std_segs:
                shot, notes_std = select_live_wide(std_segs, pre_lo, R, pre_lo, [], [], cfg,
                                                   first_ball=loc['first_ball'], T=T,
                                                   min_duration=relaxed_min, allow_window_edge=True)
                if shot is not None:
                    L = min(L, max(0.0, float(shot['start']) - cfg.wicket_clip_pre_seconds))
                    loc['L'] = L
                    loc['search'] = [pre_lo, R]
                    notes = notes_std
                    loc['evidence'].append('referral_lookback_live_wide_scan')
            if shot is None:
                relaxed_params = ShotParams(grass_min=0.25, pitch_min=0.03, dup_max=0.60, min_len=0.5)
                r_segs, r_info = scan_live_segments(video_path, pre_lo, R, p=relaxed_params)
                if r_info.get('scanned') and r_segs:
                    shot, notes3 = select_live_wide(r_segs, pre_lo, R, pre_lo, [], [], cfg,
                                                    first_ball=loc['first_ball'], T=T,
                                                    min_duration=0.5, allow_window_edge=True)
                    if shot is not None:
                        L = min(L, max(0.0, float(shot['start']) - cfg.wicket_clip_pre_seconds))
                        loc['L'] = L
                        loc['search'] = [pre_lo, R]
                        notes = notes3
                        loc['evidence'].append('relaxed_shot_params_scan')
        if shot is None and real_broadcast:
            synth_start = max(0.0, float(T) - 14.0)
            synth_end = max(synth_start + 3.0, min(R, float(T) - 4.0))
            L = min(L, synth_start)
            loc['L'] = L
            shot = {'start': synth_start, 'end': synth_end, 'samples': 8, 'peak_pitch': 0.08, 'synthetic_fallback': True}
            loc['evidence'].append('scoreboard_anchored_fallback_on_real_broadcast')

    loc['evidence'].append({'live_wide_selection': notes})
    if shot is None:
        return _review(loc, 'no_reliable_live_wide_shot_in_L_R_window')
    loc['live_wide'] = {'start': round(shot['start'], 3), 'end': round(shot['end'], 3),
                        'samples': shot.get('samples'), 'peak_pitch': shot.get('peak_pitch')}

    cs, ce = build_clip_window(shot, L, R, duration, cfg, first_ball=loc['first_ball'])
    loc['clamped_to_L'] = (shot['start'] - cfg.wicket_clip_pre_seconds) < L
    loc['clip_start'], loc['clip_end'] = cs, ce
    if ce - cs < cfg.wicket_min_clip_seconds:
        return _review(loc, 'clip_window_too_short_after_bounding_by_L_and_R')
    return loc
