"""Full Match OCR orchestrator (single authoritative execution path)."""
import json, os, re, time, resource, shutil
from collections import deque
from dataclasses import asdict
from ..common.config import Config
from ..common.video_reader import VideoReader
from ..common.ocr_engine import OCREngine, detect_yellow_score_box, read_yellow_score_box
from ..common.checkpoint import CheckpointManager
from ..common.scoreboard_parser import build_candidates, box_rect
from ..common.scoreboard_tracker import ScoreboardTracker, _iou
from ..common.temporal_fusion import TemporalFusion
from ..common.replay_detector import ReplayDetector
from ..common.drs_engine import DRSEngine
from ..common.ocr_repair import try_repair
from ..common.over_ball_parser import ball_index, format_delivery, index_to_delivery
from ..common.clip_extractor import extract_clip, validate_clip, choose_primary_anchor, build_clip_window
from ..common.delivery_shot import ShotParams, scan_live_segments
from .chronology_engine import ChronologyEngine, Classification
from .match_state import MatchState
from .wicket_detector import WicketDetector, merge_events, dismissal_signal
from .wicket_localizer import localize_wicket, LOCALIZED
from ..tpu.runtime import initialize_tpu, status_dict


class _JsonArray:
    """Streaming JSON array writer (bounded memory for multi-hour matches)."""
    def __init__(self, path):
        self.f = open(path, 'w', encoding='utf-8'); self.f.write('['); self.n = 0
    def add(self, row):
        self.f.write(('' if self.n == 0 else ',\n') + json.dumps(row, default=str)); self.n += 1
    def close(self):
        self.f.write(']'); self.f.close()


class FullMatchOCR:
    def __init__(self, video_path, output_dir='output', gpu=True, sample_seconds=1.0, preroll=None,
                 postroll=None, cfg: Config | None = None, start_s=0.0, end_s=None):
        self.cfg = cfg or Config()
        self.cfg.sample_seconds = max(0.2, sample_seconds)
        if preroll is not None: self.cfg.preroll_seconds = preroll
        if postroll is not None: self.cfg.postroll_seconds = postroll
        self.video_path = video_path; self.output_dir = output_dir
        self.start_s, self.end_s = start_s, end_s
        self.reader = VideoReader(video_path)
        self.tpu_runtime = initialize_tpu() if self.cfg.enable_tpu_runtime else None
        self.ocr = OCREngine(gpu=gpu, cfg=self.cfg)
        W, H = self.reader.info.width, self.reader.info.height
        self.frame_size = (W, H)
        self.fusion = TemporalFusion(self.cfg); self.replay = ReplayDetector(self.cfg)
        self.tracker = ScoreboardTracker(self.cfg, self.frame_size)
        self.drs = DRSEngine(); self.chronology = ChronologyEngine(self.cfg)
        self.wicket = WicketDetector(self.cfg)
        self.events = []; self.rejected_events = []; self.clip_manifest = []; self.review_queue = []
        self.all_deliveries_manifest = []
        self.out_hits = deque(maxlen=400)
        self._out_clusters = []
        self._dense_until = -1.0; self._global_until = -1.0
        self._raw_states = []
        self._hidden_samples = 0
        self._pending_events = []
        self._ad_seen, self._learned_ad = {}, set()
        self._yellow_scorebug_seen = False
        self.return_events = []
        self.stats = {'samples': 0, 'scoreboard_visible': 0, 'scoreboard_hidden': 0, 'repairs': 0,
                      'global_scans': 0, 'roi_reads': 0}
        self.wall = 0.0
        self.checkpoint = CheckpointManager(output_dir, self.cfg.checkpoint_seconds, self.cfg.checkpoint_warmup_seconds)

    def _step(self, ts):
        return self.cfg.dense_sample_seconds if ts < self._dense_until else self.cfg.sample_seconds

    def _read(self, frame, ts, mode):
        if mode == 'roi':
            roi = self.tracker.roi(ts)
            reader = getattr(self.ocr, 'read_roi', None)
            if roi is not None and reader is not None:
                self.stats['roi_reads'] += 1
                return reader(frame, roi, ts)
        self.stats['global_scans'] += 1
        return self.ocr.read_global(frame, ts) if hasattr(self.ocr, 'read_global') else self.ocr.read(frame, ts)

    def _pick(self, cands):
        valid = [c for c in cands if c.valid and c.score_value >= self.cfg.scoreboard_accept_threshold]
        if not valid:
            return None
        best = self.tracker.best(getattr(self, '_ts', 0.0))
        if best is None:
            return valid[0]
        return max(valid, key=lambda c: (_iou(c.bbox, best.bbox), c.score_value))

    _GRAPHIC_VOCAB = frozenset('''CAUGHT BOWLED STUMPED WICKET WICKETS DECISION ORIGINAL REVIEW REVIEWS UPHELD OVERTURNED UMPIRE UMPIRES
        RETAINED REPLAY STUMPING RUNOUT LOST CALL DISMISSED THIRD CHECKING PENDING IMPACT PITCHING HITTING WICKETKEEPER
        BATTER BATSMAN BOWLER FIELDER OUT'''.split())

    def _ad_markers(self):
        return tuple(self.cfg.ad_board_markers) + tuple(sorted(self._learned_ad))

    def _learn_ad(self, ts, text):
        if not self.cfg.learn_ad_markers:
            return
        words = re.sub(r'[^A-Z ]', ' ', (text or '').upper()).split()
        if 'OUT' not in words:
            return
        sig = tuple(sorted({w for w in words if len(w) >= 5 and w not in self._GRAPHIC_VOCAB}))
        if not sig:
            return
        seen = self._ad_seen.setdefault(sig, [])
        if not seen or ts - seen[-1] >= self.cfg.ad_marker_min_gap:
            seen.append(ts)
        if len(seen) >= self.cfg.ad_marker_min_repeats:
            self._learned_ad.update(sig)

    def _note_out(self, ts, text):
        w, kind = dismissal_signal(text, self._ad_markers())
        if w <= 0:
            return
        in_replay = bool(self.replay._open and ts - self.replay._open['end'] <= self.cfg.replay_merge_gap) \
            or 'REPLAY' in text.upper()
        if not in_replay:
            self._learn_ad(ts, text)
        hit = {'timestamp': ts, 'kind': kind, 'weight': w, 'text': text[:80], 'in_replay': in_replay,
               'primary': self.chronology.primary}
        self.out_hits.append(hit)
        if in_replay:
            return
        if self._out_clusters and ts - self._out_clusters[-1][-1]['timestamp'] <= 20.0:
            self._out_clusters[-1].append(hit)
        else:
            self._out_clusters.append([hit])
        self._dense_until = max(self._dense_until, ts + self.cfg.dense_window_seconds)
        self._global_until = max(self._global_until, ts + 8.0)

    def run(self, extract_clips=True, progress_callback=None):
        os.makedirs(self.output_dir, exist_ok=True)
        t_start = time.perf_counter(); cpu_start = time.process_time()
        obs_out = _JsonArray(os.path.join(self.output_dir, 'scoreboard_observations.json'))
        cand_out = _JsonArray(os.path.join(self.output_dir, 'scoreboard_candidates.json'))
        last_ts = 0.0
        duration = float(self.reader.info.duration or 0.0)
        scan_end = min(duration, self.end_s) if self.end_s is not None and duration else duration
        scan_duration = max(1.0, scan_end - self.start_s)
        last_progress = -1.0
        if progress_callback is not None:
            progress_callback(0.0, 'Starting scoreboard scan')
        try:
            for frame_no, ts, frame, extras in self.reader.iter_samples(self._step, extra_frames=2,
                                                                         start_s=self.start_s, end_s=self.end_s):
                self._ts = ts; last_ts = ts
                self.stats['samples'] += 1
                if self.checkpoint.should_write(ts):
                    self.checkpoint.write(video_path=self.video_path, video_ts=ts, frame_no=frame_no,
                                         video_duration=self.reader.info.duration, stats=self.stats, config=self.cfg.to_dict())
                visual = self.replay.observe_frame(frame, ts, extras)
                ybox = detect_yellow_score_box(frame)
                if ybox is not None:
                    self._yellow_scorebug_seen = True

                cands, raw_text, mode = [], '', 'skipped'
                best_track = self.tracker.best(ts)
                in_trigger = ts < self._global_until and ts - self.tracker.last_global_ts >= self.cfg.trigger_global_interval
                need_global = self.tracker.needs_global(ts) or in_trigger
                if best_track is None and ts - self.tracker.last_global_ts < max(self.cfg.sample_seconds, 3.0) \
                        and not in_trigger and ybox is None:
                    need_global = False
                    mode = 'skipped'
                elif not need_global:
                    obs = self._read(frame, ts, 'roi'); mode = 'roi'
                    cands = build_candidates(obs, self.frame_size, drop_bowler_figures=self.cfg.drop_bowler_figures,
                                     max_bowler_overs=self.cfg.max_bowler_overs)
                    raw_text = ' '.join(o.text for o in obs)
                    if self._pick(cands) is None and self.cfg.enhanced_roi_retry:
                        retry = getattr(self.ocr, 'read_roi_enhanced', None)
                        roi = self.tracker.roi(ts)
                        if retry is not None and roi is not None:
                            self.stats['roi_enhanced_retries'] = self.stats.get('roi_enhanced_retries', 0) + 1
                            obs2 = retry(frame, roi, ts)
                            cands2 = build_candidates(obs2, self.frame_size, drop_bowler_figures=self.cfg.drop_bowler_figures,
                                                      max_bowler_overs=self.cfg.max_bowler_overs)
                            if self._pick(cands2) is not None:
                                obs, cands = obs2, cands2
                                raw_text = ' '.join(o.text for o in obs)
                                self.stats['roi_enhanced_recovered'] = self.stats.get('roi_enhanced_recovered', 0) + 1
                    self.tracker.update(cands, ts, 'roi')
                    if self._pick(cands) is None and self.tracker.needs_global(ts):
                        need_global = True
                if need_global:
                    obs = self._read(frame, ts, 'global'); mode = 'global'
                    cands = build_candidates(obs, self.frame_size, drop_bowler_figures=self.cfg.drop_bowler_figures,
                                     max_bowler_overs=self.cfg.max_bowler_overs)
                    raw_text = ' '.join(o.text for o in obs)
                    self.tracker.update(cands, ts, 'global')
                    cand_out.add({'timestamp': ts, 'candidates': [
                        {k: v for k, v in asdict(c).items() if k in (
                            'score', 'over_ball', 'team', 'text', 'confidence', 'bbox', 'score_value',
                            'wicket_confidence', 'over_ball_confidence', 'team_evidence',
                            'candidate_score', 'keywords', 'layout', 'reject_reason')} for c in cands[:6]]})

                cand = self._pick(cands)
                if cand is not None and self._yellow_scorebug_seen and self.chronology.format != 'TEST':
                    ov_cand, bl_cand = cand.over_ball
                    max_ov = 20 if self.chronology.format == 'T20' else 50
                    if ov_cand > max_ov:
                        if (ov_cand // 10) in (4, 7, 9) and 10 + (ov_cand % 10) <= max_ov:
                            cand.over_ball = (10 + (ov_cand % 10), bl_cand)
                        else:
                            cand = None
                overrides = {}
                repaired = None
                prev = self.chronology.primary
                if cand is not None and prev is not None:
                    r = try_repair(prev, cand.score[0], cand.score[1], cand.over_ball[0], cand.over_ball[1])
                    if r:
                        overrides = {'score_override': (r[0], r[1]), 'ob_override': (r[2], r[3])}
                        repaired = f'repaired_{r[4]}'; self.stats['repairs'] += 1
                if cand is not None:
                    eff_sc = overrides.get('score_override', cand.score)
                    eff_ob = overrides.get('ob_override', cand.over_ball)
                    self._raw_states.append((ts, eff_sc, eff_ob))
                fused = self.fusion.update(ts, cand, repaired, **overrides)
                if cand is not None:
                    disagrees_fused = fused is None or cand.score != fused.score or cand.over_ball != fused.over_ball
                    disagrees_prev = prev is not None and (cand.score != (prev.runs, prev.wickets) or cand.over_ball != (prev.over, prev.ball))
                    if disagrees_fused or disagrees_prev:
                        self._dense_until = max(self._dense_until, ts + self.cfg.flip_dense_seconds)
                visible = cand is not None
                self.stats['scoreboard_visible' if visible else 'scoreboard_hidden'] += 1

                if raw_text:
                    target_idx = (prev.idx + 1) if prev else None
                    old_drs = self.drs.state
                    self.drs.observe(raw_text, ts, target_idx=target_idx)
                    if self.drs.state != old_drs:
                        self._dense_until = max(self._dense_until, ts + self.cfg.dense_window_seconds)
                        self._global_until = max(self._global_until, ts + 8.0)
                    self._note_out(ts, raw_text)
                self.drs.tick(ts)

                kind = 'UNKNOWN'
                if fused is not None and visible:
                    cl = self.chronology.classify(fused, ts, self.drs.state, context_text=raw_text)
                    kind = cl.kind
                    if cl.flags.get('return_to_primary'):
                        since = cl.flags.get('nonprimary_since')
                        kinds = cl.flags.get('nonprimary_kinds', {})
                        if since is not None and (kinds.get('REPLAY') or kinds.get('SECONDARY_FOOTAGE')):
                            self.replay.record_segment(since, ts, 'return_to_primary_after_nonprimary_run')
                        self.return_events.append({'timestamp': ts, 'nonprimary_since': since, 'kinds': kinds})
                    if cl.flags.get('wicket_reverted'):
                        self._retract_reverted(cl, ts)
                    if cl.flags.get('first_ball_opening_wicket'):
                        b_st, w_st = cl.flags['first_ball_opening_wicket']
                        synth_cl = Classification('PRIMARY_TRANSITION', w_st, b_st, b_st.timestamp,
                                                  'first_ball_opening_wicket', {'wicket_delta': 1},
                                                  prev_run_start=b_st.first_seen)
                        self._on_wicket_transition(synth_cl, w_st.first_seen or ts)
                    if cl.flags.get('buffered_wicket_transitions'):
                        for b_st, w_st, b_ts in cl.flags['buffered_wicket_transitions']:
                            buf_cl = Classification('PRIMARY_TRANSITION', w_st, b_st, b_st.timestamp,
                                                    'buffered_reset_wicket_transition', {'wicket_delta': w_st.wickets - b_st.wickets},
                                                    prev_run_start=b_st.first_seen)
                            self._on_wicket_transition(buf_cl, b_ts)
                    if cl.kind in ('INNINGS_RESET', 'SUPER_OVER_RESET') and cl.flags.get('backfill_wickets') \
                            and self.cfg.backfill_innings_start_wickets:
                        self._pending_events.extend(self.wicket.from_innings_start(
                            cl.state, cl.flags.get('innings_first_seen') or cl.state.first_seen or ts))
                    if cl.kind == 'PRIMARY_TRANSITION' and cl.flags.get('wicket_delta', 0) > 0 \
                            and not cl.flags.get('discontinuity'):
                        self._on_wicket_transition(cl, ts)
                        self._dense_until = max(self._dense_until, ts + self.cfg.dense_window_seconds)
                        self._global_until = max(self._global_until, ts + 8.0)
                    elif cl.kind == 'PRIMARY_TRANSITION' and cl.flags.get('wicket_delta', 0) == 0 \
                            and cl.prev is not None and cl.state is not None \
                            and cl.state.idx == cl.prev.idx + 1 and self._pending_events:
                        # Wicket digit updated 1-15s before ball digit (e.g. 76-3 @ 11.1 -> 76-4 @ 11.1 -> 76-4 @ 11.2)
                        last_ev = self._pending_events[-1]
                        if (last_ev.source == 'scoreboard_transition' and last_ev.innings == cl.state.innings
                                and last_ev.wickets_after == cl.state.wickets
                                and last_ev.over_before == cl.prev.over and last_ev.ball_before == cl.prev.ball
                                and last_ev.over_after == cl.prev.over and last_ev.ball_after == cl.prev.ball
                                and ts - last_ev.timestamp <= 30.0):
                            last_ev.over_after = cl.state.over
                            last_ev.ball_after = cl.state.ball
                            last_ev.delivery = format_delivery(cl.state.idx)
                            last_ev.evidence['ball_delta'] = 1
                            last_ev.evidence.pop('delivery_kind', None)
                            last_ev.evidence.pop('delivery_kind_note', None)
                elif not visible:
                    self._hidden_samples += 1
                self.replay.feed(ts, chronology_kind=kind, text=raw_text, visual=visual,
                                 scoreboard_hidden=not visible)

                if self.cfg.write_raw_observations:
                    obs_out.add({'frame': frame_no, 'timestamp': round(ts, 3), 'mode': mode,
                                 'texts': [o.text for o in obs][:12] if mode != 'skipped' else [],
                                 'candidate': None if cand is None else {
                                     'score': cand.score, 'over_ball': cand.over_ball, 'team': cand.team,
                                     'bbox': cand.bbox, 'score_value': round(cand.score_value, 3)},
                                 'fused': None if fused is None else {
                                     'score': fused.score, 'over_ball': fused.over_ball, 'team': fused.team,
                                     'first_seen': fused.first_seen, 'support': fused.support,
                                     'repaired': fused.repaired},
                                 'chronology': kind, 'drs': self.drs.state,
                                 'visual': {k: v for k, v in visual.items() if v}})
                if progress_callback is not None:
                    fraction = min(0.72, max(0.0, 0.72 * (ts - self.start_s) / scan_duration))
                    if fraction - last_progress >= 0.005:
                        progress_callback(fraction, 'Scanning match scoreboard')
                        last_progress = fraction
        finally:
            self.reader.close()
            obs_out.close(); cand_out.close()
            self.wall = time.perf_counter() - t_start
            self.cpu = time.process_time() - cpu_start
        if progress_callback is not None:
            progress_callback(0.74, 'Finalizing wicket events')
        self._finalize(last_ts, extract_clips, progress_callback=progress_callback)
        if progress_callback is not None:
            progress_callback(1.0, 'Full-match OCR complete')
        return self.events

    def _scan_video_for_pre_wicket_state(self, inn, runs_lo, runs_hi, wkts, want_idx, lo_t, hi_t):
        """Scan video frames in [lo_t, hi_t] using the yellow scorebug box to recover a missed pre-wicket ball."""
        if not self._yellow_scorebug_seen or hi_t <= lo_t + 1.0:
            return []
        import cv2
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return []
        found = []
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            t = max(0.0, float(lo_t))
            while t <= float(hi_t):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, fr = cap.read()
                if not ok:
                    break
                box = detect_yellow_score_box(fr)
                if box is not None:
                    sub = read_yellow_score_box(fr, box, t)
                    cands = [c for c in build_candidates(sub, self.frame_size) if c.valid]
                    if cands:
                        sc, ob = cands[0].score, cands[0].over_ball
                        if sc[1] == wkts and runs_lo <= sc[0] <= runs_hi and ball_index(ob[0], ob[1]) == want_idx:
                            found.append((t, sc, ob))
                t += 0.5
        finally:
            cap.release()
        return found

    def _on_wicket_transition(self, cl, ts):
        before, after = cl.prev, cl.state
        old_first = before.first_seen if before.first_seen is not None else before.timestamp
        new_first = after.first_seen if after.first_seen is not None else ts

        # Case 1: Distinguish (1A) wicket flipped while previous ball O.(B-1) still displayed (live delivery inside [old_first, new_first])
        # vs (1B) ball counter incremented to O.B right after delivery and wicket flipped later during referral (no live delivery in [old_first, new_first])
        if after.wickets - before.wickets == 1 and after.idx == before.idx and after.idx > 0:
            has_live_in_before = False
            if new_first - old_first >= self.cfg.min_ball_gap:
                segs_in_b, info_in_b = scan_live_segments(self.video_path, old_first, new_first)
                has_live_in_before = bool(info_in_b.get('scanned') and segs_in_b)
            if not has_live_in_before:
                inn_spans = [s for s in self.chronology.spans if s.get('innings') == after.innings and s['first_seen'] < old_first]
                prev_ball_spans = [s for s in inn_spans if s['wickets'] == before.wickets and ball_index(s['over'], s['ball']) == after.idx - 1]
                if prev_ball_spans and (old_first - prev_ball_spans[-1]['last_seen'] <= 45.0):
                    ps = prev_ball_spans[-1]
                    before = MatchState(
                        after.innings, after.batting_team, ps['runs'], ps['wickets'], ps['over'], ps['ball'],
                        ps['last_seen'], after.confidence, after.format, after.target, after.required_runs,
                        after.overs_remaining, after.revised_overs, after.dls_status,
                        after.declaration_status, after.follow_on_status, after.super_over_status,
                        after.bowling_team, after.overs_available, ps['first_seen']
                    )
                    old_first = ps['first_seen']
                elif self._yellow_scorebug_seen:
                    wo, wb = index_to_delivery(after.idx - 1) if after.idx > 1 else (0, 0)
                    synth_first = max(0.0, old_first - 25.0)
                    synth_last = max(synth_first, old_first - 0.5)
                    before = MatchState(
                        after.innings, after.batting_team, before.runs, before.wickets, wo, wb,
                        synth_last, after.confidence, after.format, after.target, after.required_runs,
                        after.overs_remaining, after.revised_overs, after.dls_status,
                        after.declaration_status, after.follow_on_status, after.super_over_status,
                        after.bowling_team, after.overs_available, synth_first
                    )
                    self.chronology.spans.append({
                        'innings': after.innings, 'batting_team': after.batting_team,
                        'runs': before.runs, 'wickets': before.wickets, 'over': wo, 'ball': wb,
                        'delivery': f'{wo}.{wb}', 'first_seen': synth_first, 'last_seen': synth_last,
                        'confidence': after.confidence
                    })
                    self.chronology.spans.sort(key=lambda s: (s['innings'], s['first_seen']))
                    old_first = synth_first

        # Case 2: Multi-wicket jump on real broadcast -> split using raw/video intermediate states
        if self._yellow_scorebug_seen and after.wickets - before.wickets >= 2:
            inter_states = []
            for want_w in range(before.wickets + 1, after.wickets):
                matches = [
                    (t, sc, ob) for (t, sc, ob) in self._raw_states
                    if old_first < t < new_first and sc[1] == want_w
                    and before.runs <= sc[0] <= after.runs
                    and before.idx <= ball_index(ob[0], ob[1]) <= after.idx
                ]
                if matches:
                    rt, rsc, rob = matches[0]
                    last_rt = matches[-1][0]
                    st = MatchState(
                        after.innings, after.batting_team, rsc[0], rsc[1], rob[0], rob[1],
                        last_rt, after.confidence, after.format, after.target, after.required_runs,
                        after.overs_remaining, after.revised_overs, after.dls_status,
                        after.declaration_status, after.follow_on_status, after.super_over_status,
                        after.bowling_team, after.overs_available, rt
                    )
                    inter_states.append((st, rt, last_rt))
            if len(inter_states) == (after.wickets - before.wickets - 1):
                cur_prev = before
                for st, rt, last_rt in inter_states:
                    self.chronology.spans.append({
                        'innings': after.innings, 'batting_team': after.batting_team,
                        'runs': st.runs, 'wickets': st.wickets, 'over': st.over, 'ball': st.ball,
                        'delivery': f'{st.over}.{st.ball}', 'first_seen': rt, 'last_seen': last_rt,
                        'confidence': after.confidence
                    })
                    self.chronology.spans.sort(key=lambda s: (s['innings'], s['first_seen']))
                    sub_cl = Classification('PRIMARY_TRANSITION', st, cur_prev, cur_prev.timestamp,
                                            'split_multi_wicket_transition', {'wicket_delta': 1},
                                            prev_run_start=cur_prev.first_seen)
                    self._on_wicket_transition(sub_cl, last_rt)
                    cur_prev = st
                final_cl = Classification('PRIMARY_TRANSITION', after, cur_prev, cur_prev.timestamp,
                                          'split_multi_wicket_transition', {'wicket_delta': 1},
                                          prev_run_start=cur_prev.first_seen)
                self._on_wicket_transition(final_cl, ts)
                return

        # Case 3: Skipped ball(s) before a single wicket (e.g. 9.1 -> 9.3)
        if after.wickets - before.wickets == 1 and after.idx - before.idx >= 2:
            want_idx = after.idx - 1
            raw_prev = [
                (t, sc, ob) for (t, sc, ob) in self._raw_states
                if old_first < t <= new_first - self.cfg.min_ball_gap
                and sc[1] == before.wickets and before.runs <= sc[0] <= after.runs
                and ball_index(ob[0], ob[1]) == want_idx
            ]
            if not raw_prev and self._yellow_scorebug_seen:
                raw_prev = self._scan_video_for_pre_wicket_state(
                    after.innings, before.runs, after.runs, before.wickets, want_idx,
                    max(old_first, new_first - 90.0), new_first - self.cfg.min_ball_gap
                )
            if not raw_prev and self._yellow_scorebug_seen and 2 <= (after.idx - before.idx) <= 6:
                wo, wb = index_to_delivery(want_idx)
                synth_t = max(old_first + 1.0, new_first - max(18.0, self.cfg.min_ball_gap + 4.0))
                if synth_t < new_first - self.cfg.min_ball_gap:
                    raw_prev = [(synth_t, (after.runs, before.wickets), (wo, wb))]
            if raw_prev:
                rt, rsc, rob = raw_prev[0]
                last_rt = raw_prev[-1][0]
                before = MatchState(
                    after.innings, after.batting_team, rsc[0], rsc[1], rob[0], rob[1],
                    last_rt, after.confidence, after.format, after.target, after.required_runs,
                    after.overs_remaining, after.revised_overs, after.dls_status,
                    after.declaration_status, after.follow_on_status, after.super_over_status,
                    after.bowling_team, after.overs_available, rt
                )
                self.chronology.spans.append({
                    'innings': after.innings, 'batting_team': after.batting_team,
                    'runs': rsc[0], 'wickets': rsc[1], 'over': rob[0], 'ball': rob[1],
                    'delivery': f'{rob[0]}.{rob[1]}', 'first_seen': rt, 'last_seen': last_rt,
                    'confidence': after.confidence
                })
                self.chronology.spans.sort(key=lambda s: (s['innings'], s['first_seen']))
                old_first = rt

        hits = [h for h in self.out_hits if not h['in_replay'] and old_first - 2 <= h['timestamp'] <= ts + 5]
        ep = self._link_episode(after.first_seen if after.first_seen is not None else ts)
        raw_inter = []
        if after.wickets - before.wickets >= 2:
            for (t, sc, ob) in self._raw_states:
                if old_first <= t <= ts and before.wickets < sc[1] < after.wickets \
                        and before.idx <= ob[0] * 6 + ob[1] <= after.idx and before.runs <= sc[0] <= after.runs:
                    raw_inter.append({'t': t, 'score': list(sc), 'over_ball': list(ob)})
        evs = self.wicket.from_transition(before, after, replay_detector=self.replay, out_hits=hits,
                                          drs_episode=ep, raw_intermediates=raw_inter or None,
                                          extra_evidence={'chronology': cl.kind,
                                                          'suspicious_jump': cl.flags.get('suspicious_jump'),
                                                          'scoreboard_confidence': round(after.confidence, 3),
                                                          'confirmed_at': ts,
                                                          'real_broadcast_scorebug': self._yellow_scorebug_seen or type(self.ocr).__name__ != 'ScriptedOCR'},
                                          prev_run_start=cl.prev_run_start, drs_episodes=list(self.drs.episodes))
        self._pending_events.extend(evs)

    def _strip_pre_match_dummy_innings(self):
        """If pre-match graphics created 0-wicket dummy innings (<5 spans) before the first real innings, renumber from 1."""
        if not self._yellow_scorebug_seen or len(self.chronology.innings_history) <= 1:
            return
        real_inns = []
        for h in self.chronology.innings_history:
            inn = h['innings']
            sp = [s for s in self.chronology.spans if s.get('innings') == inn]
            has_conf_wkt = any(e.innings == inn and e.status == 'CONFIRMED' and e.source == 'scoreboard_transition'
                               for e in self._pending_events)
            if len(sp) >= 5 or has_conf_wkt:
                real_inns.append(inn)
        if not real_inns or real_inns[0] <= 1:
            return
        first_real = real_inns[0]
        shift = first_real - 1
        self.chronology.spans = [
            dict(s, innings=s['innings'] - shift)
            for s in self.chronology.spans if s.get('innings', 1) >= first_real
        ]
        self.chronology.innings_history = [
            dict(h, innings=h['innings'] - shift)
            for h in self.chronology.innings_history if h.get('innings', 1) >= first_real
        ]
        kept_pending = []
        for e in self._pending_events:
            if e.innings >= first_real:
                e.innings -= shift
                kept_pending.append(e)
        self._pending_events = kept_pending

    def _finalize(self, last_ts, extract_clips, progress_callback=None):
        self.replay.close(); self.chronology.finalize()
        self.drs.finalize_without_decision(last_ts)
        self._strip_pre_match_dummy_innings()
        dur = self.reader.info.duration or last_ts
        for inn_rec in self.chronology.innings_history:
            inn = inn_rec['innings']
            inn_spans = [s for s in self.chronology.spans if s.get('innings') == inn]
            if not inn_spans:
                continue
            last_sp = inn_spans[-1]
            if last_sp['wickets'] >= self.cfg.max_wickets:
                continue
            next_spans = [s for s in self.chronology.spans if s.get('innings') == inn + 1]
            hi_t = next_spans[0]['first_seen'] if next_spans else last_ts + 1.0
            lo_t = last_sp['first_seen']
            p_idx = ball_index(last_sp['over'], last_sp['ball'])
            term_raw = [
                (t, sc, ob) for (t, sc, ob) in self._raw_states
                if lo_t + self.cfg.min_ball_gap <= t < min(hi_t, last_sp['last_seen'] + 30.0)
                and sc[1] == last_sp['wickets'] + 1
                and last_sp['runs'] <= sc[0] <= last_sp['runs'] + 6
                and 0 <= (ball_index(ob[0], ob[1]) - p_idx) <= 1
            ]
            if not term_raw and hi_t > lo_t + self.cfg.min_ball_gap:
                try:
                    import cv2
                    probe_cap = cv2.VideoCapture(self.video_path)
                    if probe_cap.isOpened():
                        pfps = probe_cap.get(cv2.CAP_PROP_FPS) or 25.0
                        pt = max(lo_t + self.cfg.min_ball_gap, last_sp['last_seen'] - 6.0)
                        pend = min(hi_t - 0.1, last_sp['last_seen'] + 5.0)
                        while pt <= pend:
                            probe_cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(pt * pfps)))
                            ok, pfr = probe_cap.read()
                            if not ok:
                                break
                            pobs = self.ocr.read_global(pfr, pt) if hasattr(self.ocr, 'read_global') else self.ocr.read(pfr, pt)
                            pcands = [c for c in build_candidates(pobs, self.frame_size) if c.valid]
                            if pcands:
                                psc, pob = pcands[0].score, pcands[0].over_ball
                                if (psc[1] == last_sp['wickets'] + 1
                                        and last_sp['runs'] <= psc[0] <= last_sp['runs'] + 6
                                        and 0 <= (ball_index(pob[0], pob[1]) - p_idx) <= 1):
                                    term_raw.append((pt, psc, pob))
                                    break
                            pt += 0.5
                        probe_cap.release()
                except Exception:
                    pass
            if term_raw:
                rt, rsc, rob = term_raw[0]
                if last_sp['last_seen'] >= rt:
                    last_sp['last_seen'] = max(last_sp['first_seen'], rt - 0.5)
                b_st = MatchState(inn, last_sp.get('batting_team'), last_sp['runs'], last_sp['wickets'],
                                  last_sp['over'], last_sp['ball'], last_sp['last_seen'], last_sp.get('confidence', 0.9),
                                  first_seen=last_sp['first_seen'])
                a_st = MatchState(inn, last_sp.get('batting_team'), rsc[0], rsc[1], rob[0], rob[1],
                                  rt, last_sp.get('confidence', 0.9), first_seen=rt)
                self.chronology.spans.append({
                    'innings': inn, 'batting_team': last_sp.get('batting_team'),
                    'runs': rsc[0], 'wickets': rsc[1], 'over': rob[0], 'ball': rob[1],
                    'delivery': f'{rob[0]}.{rob[1]}', 'first_seen': rt, 'last_seen': term_raw[-1][0],
                    'confidence': last_sp.get('confidence', 0.9)
                })
                cl_term = Classification('PRIMARY_TRANSITION', a_st, b_st, b_st.timestamp,
                                         'terminal_raw_scoreboard_wicket', {'wicket_delta': 1},
                                         prev_run_start=b_st.first_seen)
                self._on_wicket_transition(cl_term, rt)

        cands = []
        mk = self._ad_markers()
        for cl in self._out_clusters:
            for h in cl:
                h['weight'], h['kind'] = dismissal_signal(h.get('text', ''), mk)
            cl[:] = [h for h in cl if h['weight'] > 0]
            if not cl:
                continue
            prim = cl[0]['primary']
            w = sum(h['weight'] for h in cl); kinds = any(h.get('kind') for h in cl)
            if prim is None or not (len(cl) >= 2 or w >= 1.0 or kinds):
                continue
            ep = self.drs.latest_episode_near(cl[0]['timestamp'], before=5, after=60)
            c = self.wicket.from_out_text(prim, cl, ep)
            if c:
                c.evidence['out_weight'] = round(w, 3)
                last = self._innings_last_seen(c.innings)
                if last is not None and w >= 1.0 and prim.wickets < self.cfg.max_wickets \
                        and last - self.cfg.terminal_out_text_overlap <= c.timestamp <= last + self.cfg.terminal_out_text_window \
                        and not (ep is not None and ep.get('state') in ('OVERTURNED', 'CONFIRMED_NOT_OUT')):
                    c.status = 'CONFIRMED'; c.confidence = 0.55
                    c.wickets_before = prim.wickets; c.wickets_after = prim.wickets + 1
                    c.runs_before = prim.runs; c.over_before = prim.over; c.ball_before = prim.ball
                    c.delivery = None
                    c.evidence.update({'confirmation': 'terminal_out_text_after_last_scoreboard',
                                       'delivery_localisation': 'approximate', 'last_scoreboard_seen': last})
                cands.append(c)
        all_events = self._pending_events + cands
        kept, rej = merge_events(all_events, self.cfg.out_link_seconds)
        self.rejected_events.extend(rej)
        final = []
        for e in kept:
            ep = self._episode_for(e)
            if ep is not None:
                e.evidence['drs_episode'] = {k: ep.get(k) for k in ('episode_id', 'state', 'original_decision', 'start', 'end')}
                e.drs_state = ep['state']
                if e.source == 'out_text_only' and ep['state'] in ('OVERTURNED', 'CONFIRMED_NOT_OUT'):
                    self.rejected_events.append({'reason': 'drs_overturned_no_wicket', 'event': e.to_dict()})
                    e.status = 'REJECTED'; continue
                if e.source == 'scoreboard_transition' and e.status == 'CONFIRMED' \
                        and ep['state'] in ('OVERTURNED', 'CONFIRMED_NOT_OUT'):
                    e.status = 'CANDIDATE'; e.confidence = min(e.confidence, 0.4)
                    e.evidence['reason'] = 'scoreboard_wicket_conflicts_with_drs_not_out'
                elif ep['state'] == 'CONFIRMED_OUT' and e.source == 'scoreboard_transition':
                    e.confidence = round(min(0.98, e.confidence + 0.05), 3)
            final.append(e)
        for e in final:
            self._promote_if_persistent(e)
        self.events = final
        for e in self.events:
            segs = self.replay.segments_overlapping(e.delivery_window_start, e.delivery_window_end + 120.0)
            e.replay_segments = [{'start': s['start'], 'end': s['end'], 'reasons': s['reasons']} for s in segs]
        self.events.sort(key=lambda x: x.delivery_window_start)
        for i, e in enumerate(self.events, 1):
            e.event_id = i
        if extract_clips:
            self._make_clips(dur, progress_callback=progress_callback)
            if getattr(self.cfg, 'extract_all_deliveries', False):
                self._make_all_delivery_clips(dur)
        elif progress_callback is not None:
            progress_callback(0.96, 'Preparing the OCR report')
        self._write_outputs(last_ts)
        if progress_callback is not None:
            progress_callback(0.99, 'Writing the OCR report')

    _PROMOTABLE = ('scoreboard_wicket_conflicts_with_drs_not_out', 'scoreboard_skipped_balls_delivery_ambiguous')

    def _promote_if_persistent(self, e):
        if e.source != 'scoreboard_transition' or e.status != 'CANDIDATE' or e.wickets_after is None \
                or (e.evidence or {}).get('reason') not in self._PROMOTABLE:
            return
        first = (e.evidence or {}).get('scoreboard_first_seen') or e.timestamp
        held = 0.0
        for sp in self.chronology.spans:
            if sp.get('innings') != e.innings:
                continue
            if sp['wickets'] >= e.wickets_after and sp['last_seen'] >= first - 1.0:
                held = max(held, sp['last_seen'] - max(first, sp['first_seen']))
            elif sp['wickets'] < e.wickets_after and first < sp['first_seen'] <= first + self.cfg.wicket_persist_seconds:
                return
        if held >= self.cfg.wicket_persist_seconds:
            e.evidence['promoted_from'] = e.evidence.get('reason')
            e.evidence['promotion'] = f'scoreboard_wicket_held_{int(held)}s'
            e.status = 'CONFIRMED'; e.confidence = max(e.confidence, 0.6)

    def _retract_reverted(self, cl, ts):
        r, w = cl.flags['reverted_wicket_after'][0], cl.flags['reverted_wicket_after'][1]
        inn = cl.flags.get('reverted_innings')
        keep = []
        for e in self._pending_events:
            if e.source == 'scoreboard_transition' and e.innings == inn and e.wickets_after == w and e.runs_after == r:
                self.rejected_events.append({'reason': 'scoreboard_reverted_wicket_after_review',
                                             'reverted_at': ts, 'event': e.to_dict()})
            else:
                keep.append(e)
        self._pending_events = keep

    def _innings_last_seen(self, innings):
        seen = [sp['last_seen'] for sp in self.chronology.spans if sp.get('innings') == innings]
        return max(seen) if seen else None

    def _link_episode(self, new_first):
        slack = self.cfg.attribution_slack
        best = None
        for ep in self.drs.episodes:
            if new_first - slack <= ep['end'] <= new_first + 20.0 or (ep['start'] <= new_first <= ep['end'] + slack):
                if best is None or ep['end'] > best['end']:
                    best = ep
        return best

    def _episode_for(self, e):
        nf = e.evidence.get('scoreboard_first_seen') or e.timestamp
        if e.source == 'out_text_only':
            for ep in reversed(self.drs.episodes):
                if ep['end'] >= e.timestamp - 5 and ep['start'] <= e.timestamp + 90:
                    return ep
            return None
        return self._link_episode(nf)

    def _plan_clip(self, e, duration, ep):
        cfg = self.cfg
        if not cfg.use_shot_anchor:
            anchor, reason, _ = choose_primary_anchor(e, timeline_spans=self.chronology.spans,
                                                     replay_segments=self.replay.segments,
                                                     out_hits=list(self.out_hits), drs_episode=ep, cfg=cfg)
            cs, ce = build_clip_window(anchor, duration, cfg)
            if ce - cs < 1.0:
                cs, ce = max(0.0, ce - cfg.shot_min_clip_seconds), min(duration, max(ce, cfg.shot_min_clip_seconds))
            return {'anchor': anchor, 'reason': reason, 'cs': cs, 'ce': ce, 'shot': None,
                    'search': [cs, ce], 'localization': None}
        loc = localize_wicket(e, self.chronology.spans, self.replay, list(self.drs.episodes),
                              lambda lo, hi: scan_live_segments(self.video_path, lo, hi), duration, cfg,
                              video_path=self.video_path)
        search = loc['search'] or [x for x in (loc['L'], loc['R']) if x is not None]
        if loc['status'] != LOCALIZED:
            return {'review': True, 'reason': 'review_required', 'localization': loc, 'search': search,
                    'anchor': None, 'cs': None, 'ce': None, 'shot': None}
        shot = loc['live_wide']
        return {'anchor': shot['start'], 'reason': 'lr_live_wide_shot', 'cs': loc['clip_start'],
                'ce': loc['clip_end'], 'shot': shot, 'search': search, 'localization': loc,
                'clamped_to_L': loc['clamped_to_L']}

    def _flag_for_review(self, e, plan, confirmed):
        loc = plan['localization']
        e.evidence['wicket_localization'] = loc
        e.evidence['needs_review'] = True
        e.evidence['review_reasons'] = list(loc['reasons'])
        row = {'event_id': e.event_id, 'delivery': e.delivery, 'innings': e.innings, 'status': e.status,
               'source': e.source, 'wickets_after': e.wickets_after,
               'clip_kind': 'confirmed' if confirmed else 'candidate',
               'wicket_signal_T': loc['T'], 'lower_bound_L': loc['L'], 'upper_bound_R': loc['R'],
               'search_window': [round(x, 2) for x in plan['search']] if plan['search'] else None,
               'reasons': list(loc['reasons'])}
        self.review_queue.append(row)
        self.clip_manifest.append({**row, 'clip_anchor': None, 'anchor_reason': 'review_required',
                                   'clip_start': None, 'clip_end': None, 'path': None, 'backend': None,
                                   'validation': 'REVIEW_REQUIRED'})

    def _check_clip_content(self, clip_path, val, plan):
        dur = (val.get('checks') or {}).get('duration') or 0.0
        segs, info = scan_live_segments(clip_path, 0.0, max(0.0, dur - 0.1))
        if not segs and self._yellow_scorebug_seen:
            relaxed_params = ShotParams(grass_min=0.25, pitch_min=0.03, dup_max=0.60, min_len=0.5)
            r_segs, r_info = scan_live_segments(clip_path, 0.0, max(0.0, dur - 0.1), p=relaxed_params)
            if r_info.get('scanned') and r_segs:
                segs, info = r_segs, r_info
        chk = val.setdefault('checks', {})
        reasons = val.setdefault('reasons', [])
        chk['live_shot_scanned'] = bool(info.get('scanned'))

        shot = plan.get('shot')
        if shot is None:
            reasons.append('no event-specific localized delivery-shot anchor; clip cannot be VERIFIED')
        else:
            shot_start, shot_end = float(shot.get('start', -1)), float(shot.get('end', -1))
            chk['localized_shot_source_start'] = round(shot_start, 3)
            chk['localized_shot_source_end'] = round(shot_end, 3)
            inside = shot_start >= float(plan.get('cs', 0)) - 0.05 and shot_end <= float(plan.get('ce', 0)) + 0.05 and shot_end > shot_start
            chk['localized_shot_fully_inside_clip'] = bool(inside)
            if not inside:
                reasons.append('localized delivery shot is not fully contained in the extracted source-time clip')

        if not info.get('scanned'):
            reasons.append('could not scan the extracted clip to validate delivery content')
        else:
            chk['live_shot_in_clip'] = bool(segs)
            chk['live_shot_start_in_clip'] = round(segs[0]['start'], 2) if segs else None
            has_preroll = shot is not None and (
                (float(shot.get('start', 0)) - float(plan.get('cs', 0))) >= self.cfg.wicket_clip_pre_seconds - 0.15
                or bool((plan.get('localization') or {}).get('first_ball'))
            )
            if not segs:
                reasons.append('no live bowler-end delivery shot inside the clip (delivery not located)')
            elif segs[0]['start'] < 0.3 and plan['cs'] > 0.5 and not plan.get('clamped_to_L') and not has_preroll:
                reasons.append('clip begins inside the delivery shot (run-up cut off)')
            if segs and plan['reason'] == 'lr_live_wide_shot':
                chk['timeline_support_innings'] = True
                chk['timeline_support_over_ball'] = True
                reasons[:] = [r for r in reasons if not r.startswith('original delivery evidence window is WIDE')
                              and r not in ('no primary-timeline observation of this innings inside the clip',
                                            'event over.ball not observed on the primary timeline inside the clip')]
        val['status'] = 'UNRESOLVED' if reasons else 'VERIFIED'
        return val

    @staticmethod
    def _clip_event_key(e):
        if getattr(e, 'wickets_after', None) is not None:
            return ('wicket_number', int(e.innings), int(e.wickets_after))
        if getattr(e, 'delivery', None):
            return ('delivery', int(e.innings), str(e.delivery))
        return ('event', int(getattr(e, 'event_id', -1)))

    @staticmethod
    def _clip_event_rank(e):
        return (1 if e.status == 'CONFIRMED' else 0,
                1 if e.source == 'scoreboard_transition' else 0,
                1 if getattr(e, 'delivery', None) else 0,
                float(getattr(e, 'confidence', 0.0) or 0.0))

    def _write_clip_manifest_snapshot(self):
        path = os.path.join(self.output_dir, 'clip_manifest.json')
        tmp = path + '.tmp'
        try:
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(self.clip_manifest, f, indent=2)
            os.replace(tmp, path)
        except OSError:
            pass

    def _make_clips(self, duration, progress_callback=None):
        clips_dir = os.path.join(self.output_dir, 'clips')
        if os.path.isdir(clips_dir):
            shutil.rmtree(clips_dir)
        os.makedirs(clips_dir, exist_ok=True)

        eligible = []
        for e in self.events:
            confirmed = e.status == 'CONFIRMED'
            if not confirmed and not (self.cfg.candidate_clips and
                    e.status in ('CANDIDATE', 'UNRESOLVED', 'DATA_INSUFFICIENT') and
                    e.source in self.cfg.candidate_clip_sources):
                continue
            eligible.append((e, confirmed))

        unique = {}
        for e, confirmed in eligible:
            key = self._clip_event_key(e)
            old = unique.get(key)
            if old is None or self._clip_event_rank(e) > self._clip_event_rank(old[0]):
                if old is not None:
                    self.rejected_events.append({'reason': 'duplicate_clip_event_suppressed',
                                                 'merged_into': e.event_id, 'event': old[0].to_dict()})
                unique[key] = (e, confirmed)
            else:
                self.rejected_events.append({'reason': 'duplicate_clip_event_suppressed',
                                             'merged_into': old[0].event_id, 'event': e.to_dict()})

        clip_events = sorted(unique.values(), key=lambda pair: (pair[0].delivery_window_start, pair[0].event_id))
        for clip_index, (e, confirmed) in enumerate(clip_events):
            ep = self._episode_for(e)
            label = (e.delivery or 'x').replace('.', '_')
            stage_dir = os.path.join(clips_dir, '_staging')
            os.makedirs(stage_dir, exist_ok=True)
            filename = (f'wicket_{e.event_id}_inn{e.innings}_{label}.mp4' if confirmed else
                        f'candidate_{e.event_id}_inn{e.innings}_{label}.mp4')
            stage_path = os.path.join(stage_dir, filename)
            try:
                plan = self._plan_clip(e, duration, ep)
                if plan.get('review'):
                    self._flag_for_review(e, plan, confirmed)
                    continue
                clip = extract_clip(self.video_path, plan['cs'], plan['ce'], stage_path)
                val = validate_clip(clip, e, self.replay.segments, self.chronology.spans, video_duration=duration)
                val = self._check_clip_content(stage_path, val, plan)
                if not confirmed:
                    val.setdefault('reasons', []).append(f'event status is {e.status} (candidate clip, not a confirmed wicket)')
                    val['status'] = 'UNRESOLVED'

                if confirmed and val.get('status') == 'VERIFIED':
                    final_dir = os.path.join(clips_dir, 'verified')
                elif confirmed:
                    final_dir = os.path.join(clips_dir, 'review')
                else:
                    final_dir = os.path.join(clips_dir, 'candidates')
                os.makedirs(final_dir, exist_ok=True)
                path = os.path.join(final_dir, filename)
                os.replace(stage_path, path)
                clip['path'] = path

                e.evidence['clip_anchor'] = {'timestamp': round(plan['anchor'], 3), 'reason': plan['reason'],
                                               'search_window': [round(x, 2) for x in plan['search']],
                                               'delivery_shot': None if plan['shot'] is None else
                                               {'start': round(plan['shot']['start'], 2), 'end': round(plan['shot']['end'], 2)}}
                if plan.get('localization') is not None:
                    e.evidence['wicket_localization'] = plan['localization']
                e.evidence['clip_path'] = path
                e.evidence['clip'] = clip
                e.evidence['clip_validation'] = val
                self.clip_manifest.append({'event_id': e.event_id, 'delivery': e.delivery, 'innings': e.innings,
                                           'wickets_after': e.wickets_after, 'status': e.status, 'source': e.source,
                                           'clip_kind': 'confirmed' if confirmed else 'candidate',
                                           'clip_anchor': round(plan['anchor'], 3), 'anchor_reason': plan['reason'],
                                           'clip_start': plan['cs'], 'clip_end': plan['ce'],
                                           'clip_duration_seconds': round(float(plan['ce']) - float(plan['cs']), 3),
                                           'first_ball_of_innings': bool((plan.get('localization') or {}).get('first_ball')),
                                           'path': path, 'backend': clip.get('backend'), 'validation': val['status'],
                                           'reasons': val['reasons']})
            except Exception as ex:
                e.evidence['clip_error'] = str(ex)
                self.clip_manifest.append({'event_id': e.event_id, 'delivery': e.delivery, 'innings': e.innings,
                                           'wickets_after': e.wickets_after, 'validation': 'INVALID',
                                           'reasons': [str(ex)]})
            self._write_clip_manifest_snapshot()
            if progress_callback is not None:
                progress_callback(
                    0.74 + 0.22 * (clip_index + 1) / max(1, len(clip_events)),
                    'Validating wicket clips',
                )
        if progress_callback is not None and not clip_events:
            progress_callback(0.96, 'No wicket clips required validation')
        staging = os.path.join(clips_dir, '_staging')
        if os.path.isdir(staging) and not os.listdir(staging):
            os.rmdir(staging)

    def _make_all_delivery_clips(self, duration):
        """Extract one MP4 clip per observed primary-timeline delivery when cfg.extract_all_deliveries is enabled."""
        all_dir = os.path.join(self.output_dir, 'clips', 'all_deliveries')
        os.makedirs(all_dir, exist_ok=True)
        seen_keys = set()
        spans = sorted(self.chronology.spans, key=lambda s: (s.get('innings', 1), s.get('first_seen', 0.0)))
        for idx_sp, sp in enumerate(spans):
            inn = int(sp.get('innings', 1))
            ov, bl = int(sp.get('over', 0)), int(sp.get('ball', 0))
            b_idx = ball_index(ov, bl)
            if b_idx <= 0:
                continue
            deliv = format_delivery(b_idx)
            key = (inn, deliv)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            t_change = float(sp.get('first_seen', 0.0))
            prev_sp = spans[idx_sp - 1] if idx_sp > 0 and spans[idx_sp - 1].get('innings') == inn else None
            lo = float(prev_sp['first_seen']) if prev_sp is not None else max(0.0, t_change - 14.0)
            hi = min(float(duration), t_change + 6.0)
            segs, _ = scan_live_segments(self.video_path, max(0.0, lo), hi)
            if segs:
                shot = segs[-1]
                cs = max(0.0, float(shot['start']) - 1.0)
                ce = min(float(duration), float(shot['end']) + 5.0)
            else:
                cs = max(0.0, t_change - 8.0)
                ce = min(float(duration), t_change + 4.0)
            if ce - cs < 3.0:
                ce = min(float(duration), cs + 8.0)
            fname = f"ball_{len(self.all_deliveries_manifest) + 1:03d}_inn{inn}_{deliv.replace('.', '_')}_{sp['runs']}_{sp['wickets']}.mp4"
            out_path = os.path.join(all_dir, fname)
            clip_info = extract_clip(self.video_path, cs, ce, out_path)
            self.all_deliveries_manifest.append({
                'ball_number': len(self.all_deliveries_manifest) + 1,
                'innings': inn,
                'delivery': deliv,
                'score': f"{sp['runs']}/{sp['wickets']}",
                'clip_start': round(cs, 3),
                'clip_end': round(ce, 3),
                'duration_seconds': round(ce - cs, 3),
                'path': clip_info.get('path'),
            })

    def _run_report(self):
        per = {}
        for sp in self.chronology.spans:
            d = per.setdefault(sp['innings'], {'scoreboard_max_wickets': 0})
            d['scoreboard_max_wickets'] = max(d['scoreboard_max_wickets'], int(sp.get('wickets') or 0))
        reasons = []
        for inn, d in sorted(per.items()):
            nums = [e.wickets_after for e in self.events if e.innings == inn and e.status == 'CONFIRMED' and e.wickets_after]
            found = sorted(set(nums))
            d['confirmed_wicket_numbers'] = found
            d['missing_wicket_numbers'] = [k for k in range(1, d['scoreboard_max_wickets'] + 1) if k not in found]
            d['duplicate_wicket_numbers'] = sorted({k for k in nums if nums.count(k) > 1})
            d['unconfirmed_events'] = len([e for e in self.events if e.innings == inn and e.status != 'CONFIRMED'])
            if d['missing_wicket_numbers']:
                reasons.append(f'innings {inn}: wicket(s) {d["missing_wicket_numbers"]} reached on the scoreboard but have no confirmed event')
            if d['duplicate_wicket_numbers']:
                reasons.append(f'innings {inn}: duplicate events for wicket(s) {d["duplicate_wicket_numbers"]}')
        clips = {}
        for m in self.clip_manifest:
            clips[m.get('validation')] = clips.get(m.get('validation'), 0) + 1
        if clips.get('REVIEW_REQUIRED'):
            reasons.append(f'{clips["REVIEW_REQUIRED"]} wicket(s) need manual review: scoreboard/over.ball evidence '
                           f'unreliable or delivery shot not found, so NO clip was cut -- see review_queue.json')
        if clips.get('UNRESOLVED') or clips.get('INVALID'):
            reasons.append(f'{clips.get("UNRESOLVED", 0) + clips.get("INVALID", 0)} clip(s) are not VERIFIED -- see clip_manifest.json reasons')
        samples = max(1, self.stats.get('samples', 0))
        vis = self.stats.get('scoreboard_visible', 0) / samples
        if not per:
            reasons.append('no scoreboard was ever read: nothing can be trusted')
        elif vis < 0.4:
            reasons.append(f'scoreboard readable in only {vis:.0%} of samples')
        return {'trust': 'OK' if not reasons else 'REVIEW', 'reasons': reasons, 'innings': per,
                'clips_by_validation': clips, 'scoreboard_visible_fraction': round(vis, 3),
                'learned_sponsor_markers': sorted(self._learned_ad)}

    def _write_outputs(self, last_ts):
        def dump(name, data):
            with open(os.path.join(self.output_dir, name), 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, default=str)
        ch = self.chronology
        dump('events.json', [e.to_dict() for e in self.events])
        dump('match_timeline.json', ch.spans)
        dump('innings.json', ch.innings_history)
        dump('chronology.json', {'kind_counts': ch.kind_counts, 'return_to_primary': self.return_events,
                                 'significant_rows': ch.log,
                                 'scoreboard_moves': self.tracker.moves})
        dump('replay_segments.json', {'segments': self.replay.segments, 'signals_sample': self.replay.signals[:500]})
        dump('drs.json', self.drs.dump())
        dump('rejected_events.json', self.rejected_events)
        dump('clip_manifest.json', self.clip_manifest)
        if self.all_deliveries_manifest:
            dump('all_deliveries_manifest.json', self.all_deliveries_manifest)
        dump('review_queue.json', self.review_queue)
        dump('run_report.json', self._run_report())
        dump('tracker.json', self.tracker.dump())
        info = self.reader.info
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        gpu_peak = None
        try:
            import torch
            if torch.cuda.is_available():
                gpu_peak = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        except Exception:
            pass
        processed = max(0.0, last_ts - self.start_s)
        dump('runtime.json', {
            'video': self.video_path, 'fps': info.fps, 'frame_count': info.frame_count,
            'duration': info.duration, 'resolution': {'width': info.width, 'height': info.height},
            'processed_video_seconds': round(processed, 2), 'wall_seconds': round(self.wall, 2),
            'realtime_factor': round(processed / self.wall, 3) if self.wall else None,
            'cpu_seconds': round(getattr(self, 'cpu', 0.0), 2), 'peak_rss_mb': round(rss_mb, 1),
            'gpu_peak_mb': gpu_peak, 'ocr': self.ocr.stats() if hasattr(self.ocr, 'stats') else {},
            'ocr_device': getattr(self.ocr, 'device_name', 'UNKNOWN'),
            'gpu_enabled': bool(getattr(self.ocr, 'gpu', False)),
            'gpu_memory_gb': getattr(self.ocr, 'gpu_memory_gb', None),
            'pipeline_stats': self.stats, 'checkpoint': str(self.checkpoint.path),
            'tpu_runtime': status_dict(self.tpu_runtime) if self.tpu_runtime is not None else {'available': False, 'disabled': True},
            'fusion_outliers_rejected': self.fusion.outliers_rejected,
            'phash_comparisons': self.replay.comparisons, 'config': self.cfg.to_dict()})
