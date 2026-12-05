"""Wicket event construction from the PRIMARY timeline.

Strongest evidence: wickets_before -> wickets_after on consecutive primary
states.  Text (OUT/WICKET/HOWZAT/dismissal) and DRS refine confidence but OUT
ALONE never yields CONFIRMED.
"""
import re
from ..common.event_model import WicketEvent
from ..common.over_ball_parser import format_delivery, ball_index
from .match_state import MatchState
from .delivery_locator import locate_delivery

_DISMISSAL = re.compile(r'\b(CAUGHT\s+BEHIND|BOWLED|CAUGHT|LBW|STUMPED|RUN[\s\-]OUT|HIT[\s\-]WICKET)\b')
_OUT_WORD = re.compile(r'(?<![A-Z])(OUT|WICKET|HOWZAT+|HOWZ\s*THAT)(?![A-Z])')
_NOT_OUT = re.compile(r'\bNOT[\s\-]OUT\b')
# "LAST WICKET  BRANDON KING 0 (1)" is a persistent stats banner that stays up for overs after a wicket;
# it describes a PREVIOUS dismissal and must never count as live OUT evidence for the current ball.
_LAST_WICKET = re.compile(r"\bLAST\s+WICKET\b(?:\s*[:\-]?\s*[A-Z][A-Z .'\-]{1,30}?\s*\d{1,3}\s*[\(\[]\s*\d{1,3}\s*[\)\]]?)?")


# v10: DRS graphics say "ORIGINAL DECISION OUT" for the whole review (30-60 s AFTER the ball) -- that is the umpire's
# first call being reviewed, not a live dismissal -- and the ground's LED hoardings flash a sponsored "OUT".
_DRS_GRAPHIC = re.compile(r"\bORIGINAL\s+DECISION\s*[:\-]?\s*(?:NOT\s+)?OUT\b|\bDECISION\s*[:\-]?\s*(?:UPHELD|OVERTURNED|STANDS)\b"
                          r"|\bUMPIRE'?S\s+CALL\b|\bREVIEW\s+(?:RETAINED|LOST)\b")
DEFAULT_AD_MARKERS = ()


def dismissal_signal(text, ad_markers=DEFAULT_AD_MARKERS):
    """Returns (weight, kind) for OUT-like evidence in one OCR text, or (0, None)."""
    t = re.sub(r'(?<![A-Z0-9])[0Q]UT(?![A-Z0-9])', 'OUT', re.sub(r'\s+', ' ', (text or '').upper()))
    t = _DRS_GRAPHIC.sub(' ', t)
    if any(m and m in t for m in ad_markers):
        # LED hoarding: its bare "OUT" is advertising-board content; real dismissal words may still count
        t = re.sub(r'(?<![A-Z])OUT(?![A-Z])', ' ', t)
    t = _NOT_OUT.sub(' ', t)
    t = _LAST_WICKET.sub(' ', t)
    t = re.sub(r'\bOUT\s+OF\b|\bWATCH\s+OUT\b|\bLOOK\s+OUT\b', ' ', t)
    w, kind = 0.0, None
    d = _DISMISSAL.search(t)
    if d:
        w += 0.5; kind = d.group(1)
    m = _OUT_WORD.search(t)
    if m:
        w += 0.6 if m.group(1) == 'OUT' else 0.4
        kind = kind or m.group(1)
    return w, kind


class WicketDetector:
    def __init__(self, cfg=None):
        from ..common.config import Config
        self.cfg = cfg or Config()
        self.counter = 0

    def _next_id(self):
        self.counter += 1
        return self.counter

    # ------------------------------------------------------------------
    def from_transition(self, before: MatchState, after: MatchState, *, replay_detector=None,
                        out_hits=None, drs_episode=None, raw_intermediates=None, extra_evidence=None,
                        prev_run_start=None, drs_episodes=None):
        """Return a list of WicketEvents for a primary transition (usually 0 or 1)."""
        if not before or not after or after.innings != before.innings:
            return []
        dw = after.wickets - before.wickets
        if dw <= 0:
            return []
        out_hits = out_hits or []
        out_times = [h['timestamp'] for h in out_hits]
        loc = locate_delivery(before, after, replay_detector, out_times,
                              drs_episodes if drs_episodes is not None else drs_episode, self.cfg, prev_run_start)
        d = after.idx - before.idx
        ev = dict(extra_evidence or {})
        ev.update({'transition': {'before': [before.runs, before.wickets, before.over, before.ball],
                                  'after': [after.runs, after.wickets, after.over, after.ball]},
                   'ball_delta': d, 'window_quality': loc['quality'], 'window_evidence': loc['evidence'],
                   'scoreboard_first_seen': loc['new_state_first_seen'], 'old_state_first_seen': loc['old_state_first_seen'],
                   'out_text_hits': [{'t': h['timestamp'], 'kind': h.get('kind')} for h in out_hits[:6]]})
        base = dict(innings=after.innings, batting_team=after.batting_team,
                    runs_before=before.runs, wickets_before=before.wickets, over_before=before.over,
                    ball_before=before.ball, runs_after=after.runs, wickets_after=after.wickets,
                    over_after=after.over, ball_after=after.ball,
                    delivery_window_start=loc['start'], delivery_window_end=loc['end'],
                    replay_segments=[], source='scoreboard_transition')
        drs_state = (drs_episode or {}).get('state', 'NO_REVIEW')

        # ---------------- more than one wicket at once: never fabricate two wickets
        if dw >= 2:
            if raw_intermediates:
                evs = []
                for k in range(1, dw + 1):
                    e = dict(ev); e['reason'] = 'multi_wicket_jump_with_raw_intermediate'
                    e['intermediate_states'] = raw_intermediates
                    evs.append(WicketEvent(self._next_id(), loc['new_state_first_seen'], delivery=None, confidence=0.35,
                                           status='CANDIDATE', evidence=e, drs_state=drs_state,
                                           **{**base, 'wickets_after': before.wickets + k,
                                              'wickets_before': before.wickets + k - 1}))
                return evs
            e = dict(ev); e.update({'reason': 'double_or_multiple_wicket_jump', 'delta': dw})
            return [WicketEvent(self._next_id(), loc['new_state_first_seen'], delivery=None, confidence=0.0,
                                status='UNRESOLVED', evidence=e, drs_state=drs_state, **base)]

        # ---------------- exactly one wicket
        conf = 0.55
        status = 'CONFIRMED'
        delivery = None
        if d == 1:
            delivery = format_delivery(after.idx); conf += 0.20
        elif d == 0:
            # over.ball did not advance: wicket on an extra delivery (wide / no-ball run-out)
            delivery = format_delivery(after.idx + 1); conf += 0.05
            ev['delivery_kind'] = 'EXTRA_DELIVERY_NO_BALL_ADVANCE'
            ev['delivery_kind_note'] = ('over.ball unchanged at the wicket: either an extra delivery OR a scorebug that '
                                        'only advances the ball count after the wicket graphic (common) -- label is idx+1')
        elif 2 <= d <= 6:
            status = 'CANDIDATE'
            ev['delivery_candidates'] = [format_delivery(i) for i in range(before.idx + 1, after.idx + 1)]
            ev['reason'] = 'scoreboard_skipped_balls_delivery_ambiguous'
        else:
            status = 'DATA_INSUFFICIENT'
            ev['reason'] = 'scoreboard_gap_too_large_to_localise_delivery'
        if after.confidence >= 0.7: conf += 0.05
        w_out = sum(dismissal_signal(h.get('text', ''))[0] for h in out_hits[:3])
        if out_hits: conf += 0.05 + min(0.05, 0.02 * len(out_hits))
        kinds = sorted({h.get('kind') for h in out_hits if h.get('kind')})
        if kinds: ev['dismissal_text'] = kinds
        if loc['quality'] == 'WIDE': conf -= 0.10; ev['note'] = 'delivery window wider than threshold'

        if drs_episode:
            ev['drs_episode'] = {k: drs_episode.get(k) for k in ('episode_id', 'state', 'original_decision', 'start', 'end')}
            if drs_state in ('OVERTURNED', 'CONFIRMED_NOT_OUT'):
                status = 'CANDIDATE'; conf = min(conf, 0.4)
                ev['reason'] = 'scoreboard_wicket_conflicts_with_drs_not_out'
            elif drs_state == 'CONFIRMED_OUT':
                conf += 0.05
            elif drs_state in ('REVIEW_PENDING', 'UNRESOLVED', 'REVIEW_CANDIDATE'):
                conf -= 0.10; ev['note_drs'] = 'review outcome not read; scoreboard transition used as verdict'
        return [WicketEvent(self._next_id(), loc['new_state_first_seen'], delivery=delivery,
                            confidence=round(max(0.0, min(0.98, conf)), 3), status=status, evidence=ev,
                            drs_state=drs_state, **base)]

    # ------------------------------------------------------------------
    def from_innings_start(self, state: MatchState, first_seen, prev_first_seen=None):
        """Create review candidates when the first readable scoreboard already shows wickets down.

        The score proves that wickets had fallen by this point, but it does NOT prove the exact event
        timestamp, delivery, or that the event can be localized to a valid clip. Therefore these backfills
        must never be marked CONFIRMED solely from the first readable scorebug.
        """
        n = int(state.wickets or 0)
        if n <= 0:
            return []
        evs = []
        for k in range(1, n + 1):
            ev = {'reason': 'wicket_already_down_when_innings_first_read', 'backfill': True,
                  'first_read_state': [state.runs, state.wickets, state.over, state.ball],
                  'window_quality': 'WIDE', 'window_evidence': ['innings_start_backfill'],
                  'delivery_localisation': 'unknown_until_review', 'scoreboard_first_seen': first_seen,
                  'confirmation_blocker': 'no_observed_wicket_transition_or_delivery_evidence',
                  'wicket_number': k, 'of_wickets_down': n}
            evs.append(WicketEvent(
                self._next_id(), first_seen, state.innings, state.batting_team, None, k - 1, None, None,
                state.runs if n == 1 else None, k, state.over if n == 1 else None, state.ball if n == 1 else None,
                None, max(0.0, first_seen - self.cfg.backfill_lookback_seconds), first_seen,
                0.3, 'CANDIDATE', ev, [], 'NO_REVIEW',
                'innings_start_backfill'))
        return evs

    def from_out_text(self, primary: MatchState, hits, drs_episode=None):
        """OUT/WICKET text with no scoreboard transition -> CANDIDATE (never CONFIRMED)."""
        if not primary or not hits:
            return None
        t0 = hits[0]['timestamp']; t1 = hits[-1]['timestamp']
        start = max(primary.first_seen or 0.0, t0 - self.cfg.max_delivery_window)
        drs_state = (drs_episode or {}).get('state', 'NO_REVIEW')
        kinds = sorted({h.get('kind') for h in hits if h.get('kind')})
        ev = {'reason': 'out_text_without_scoreboard_transition', 'hits': len(hits),
              'dismissal_text': kinds, 'delivery_estimate': format_delivery(primary.idx + 1),
              'window_quality': 'WIDE', 'window_evidence': ['bounded_by_first_out_text']}
        return WicketEvent(self._next_id(), t0, primary.innings, primary.batting_team, primary.runs, primary.wickets,
                           primary.over, primary.ball, None, None, None, None, None, start, t0, 0.3, 'CANDIDATE',
                           ev, [], drs_state, 'out_text_only')


# ----------------------------------------------------------------------
def merge_events(events, link_seconds=90.0):
    """Collapse duplicates into one logical event per (innings, wicket number).

    Live / replay / slow-motion / alternate-angle sightings of the same wicket all
    map to the same scoreboard transition (innings, wickets_after) and therefore
    merge.  Text-only candidates inside a transition event's link window merge
    into it.  Returns (kept, rejected)."""
    kept, rejected = [], []
    by_key = {}
    _TRANS = ('scoreboard_transition', 'innings_start_backfill')
    trans = [e for e in events if e.source in _TRANS]
    others = [e for e in events if e.source not in _TRANS]
    for e in sorted(trans, key=lambda x: x.delivery_window_start):
        key = (e.innings, e.wickets_after, e.status == 'UNRESOLVED')
        if key in by_key and e.wickets_after is not None:
            first = by_key[key]
            first.evidence.setdefault('merged_duplicates', []).append(
                {'timestamp': e.timestamp, 'delivery': e.delivery, 'source': e.source})
            rejected.append({'reason': 'duplicate_wicket_merged', 'merged_into': first.event_id,
                             'event': e.to_dict()})
            continue
        by_key[key] = e
        kept.append(e)
    for c in others:
        host = next((k for k in kept if k.innings == c.innings and
                     k.delivery_window_start - 10 <= c.timestamp <= k.delivery_window_end + link_seconds), None)
        if host:
            host.evidence.setdefault('merged_text_candidates', []).append({'timestamp': c.timestamp})
            rejected.append({'reason': 'text_candidate_merged_into_transition', 'merged_into': host.event_id,
                             'event': c.to_dict()})
        else:
            kept.append(c)
    kept.sort(key=lambda x: x.delivery_window_start)
    for i, e in enumerate(kept, 1):
        e.event_id = i
    return kept, rejected
