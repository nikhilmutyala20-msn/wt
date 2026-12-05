"""Chronology engine: the single authority on the primary match timeline."""
import re
from dataclasses import dataclass, field
from .match_state import MatchState
from ..common.over_ball_parser import ball_index
from ..common.ocr_repair import plausible

KINDS = ('PRIMARY_CONTINUATION', 'PRIMARY_TRANSITION', 'SECONDARY_FOOTAGE', 'REPLAY',
         'HIGHLIGHT_PACKAGE', 'INNINGS_RESET', 'SUPER_OVER_RESET', 'UNKNOWN')

_DECL = re.compile(r'\b(DEC|DECL|DECLARED|DECLARATION)\b|\d{1,4}\s*[/\-]\s*\d{1,2}\s*D\b')
_FOLLOW = re.compile(r'\bFOLLOW[\s\-]?ON\b|\bENFORCING\s+THE\s+FOLLOW\b|\bF/O\b')
_SUPER = re.compile(r'\bSUPER[\s\-]?OVER\b')
_SUPER_N = re.compile(r'\b(SECOND|2ND|THIRD|3RD|FOURTH|4TH)\s+SUPER[\s\-]?OVER\b')
_BREAK = re.compile(r'\b(INNINGS\s+BREAK|END\s+OF\s+(?:THE\s+)?INNINGS|INNINGS\s+COMPLETE|INNINGS\s+OVER)\b')
_HIGHLIGHT = re.compile(r'\bHIGHLIGHTS?\b|\bMATCH\s+SO\s+FAR\b|\bKEY\s+MOMENTS?\b')
_FIRST_BALL_LAST_WKT = re.compile(r'\bLAST\s+WICKET\b.*?\b0\s*[\(\[]\s*1\s*[\)\]]')
_ORD = {'SECOND': 2, '2ND': 2, 'THIRD': 3, '3RD': 3, 'FOURTH': 4, '4TH': 4}


@dataclass
class Classification:
    kind: str
    state: MatchState | None = None
    prev: MatchState | None = None
    prev_last_seen: float | None = None
    reason: str = ''
    flags: dict = field(default_factory=dict)
    prev_run_start: float | None = None

    def __iter__(self):
        yield self.kind
        yield self.state

    @property
    def is_primary(self):
        return self.kind in ('PRIMARY_CONTINUATION', 'PRIMARY_TRANSITION', 'INNINGS_RESET', 'SUPER_OVER_RESET')


class ChronologyEngine:
    def __init__(self, cfg=None):
        from ..common.config import Config
        self.cfg = cfg or Config()
        self.primary: MatchState | None = None
        self.primary_last_seen: float | None = None
        self.innings = 1
        self.history: list[MatchState] = []
        self.innings_history: list[dict] = []
        self._seen = set()
        self._seen_any_innings = set()
        self.format = 'UNKNOWN'
        self.target = None; self.required_runs = None; self.overs_remaining = None
        self.revised_overs = None; self.dls_status = None; self.overs_available = None
        self.follow_on = False
        self.super_over_number = 0
        self.declared_now = False
        self.innings_break_seen = False
        self._pending = None
        self._nonprimary_since = None
        self._alt_chain = None
        self.log: list[dict] = []
        self.kind_counts: dict = {}
        self.spans: list[dict] = []
        self.keep_all_rows = False
        self.in_nonprimary = False
        self.primary_run_start = None
        self._np_counts = {}
        self.bowling_team_guess = None
        self.target_innings = None
        self._super_hint = 0
        self._last_wicket = None

    def _make_state(self, obs, ts, innings=None, first_seen=None):
        r, w = obs.score
        o, b = obs.over_ball
        team = getattr(obs, 'team', None) or (self.primary.batting_team if self.primary else None)
        inn = innings if innings is not None else self.innings
        bowling = self.bowling_team_guess if (self.bowling_team_guess and self.bowling_team_guess != team) else None
        return MatchState(
            inn, team, r, w, o, b, ts, float(getattr(obs, 'confidence', 0.8)),
            self.format,
            self.target if self.target_innings == inn else None,
            self.required_runs if self.target_innings == inn else None,
            self.overs_remaining, self.revised_overs, self.dls_status,
            'DECLARED' if self.declared_now else None,
            'FOLLOW_ON' if self.follow_on else None,
            f'SUPER_OVER_{self.super_over_number}' if self.super_over_number else None,
            bowling, self.overs_available, first_seen if first_seen is not None else getattr(obs, 'first_seen', ts))

    def _text(self, obs, context_text):
        return re.sub(r'\s+', ' ', f'{getattr(obs, "text", "") or ""} {context_text or ""}'.upper())

    def _terminal_evidence(self, p: MatchState):
        if p is None:
            return []
        rs = []
        if p.wickets >= self.cfg.max_wickets or (p.super_over_status and p.wickets >= 2):
            rs.append('all_out')
        if p.declaration_status == 'DECLARED' or self.declared_now:
            rs.append('declared')
        if self.innings_break_seen:
            rs.append('innings_break_text')
        if p.super_over_status and p.idx >= 6:
            rs.append('super_over_balls_exhausted')
        if p.target and p.runs >= p.target:
            rs.append('target_reached')
        if self.overs_available and p.idx >= int(self.overs_available * 6):
            rs.append('overs_exhausted')
        if self.target is not None and self.innings == 1 and abs(self.target - (p.runs + 1)) <= 6:
            rs.append('target_matches_first_innings_score')
        return rs

    def _start_like(self, runs, wickets, idx):
        return idx <= 12 and runs <= 25 and wickets <= 2

    def _seen_key(self, s: MatchState):
        return (s.innings, s.runs, s.wickets, s.idx)

    def _record(self, ts, cl: Classification, obs=None):
        self.kind_counts[cl.kind] = self.kind_counts.get(cl.kind, 0) + 1
        if not self.keep_all_rows and cl.kind == 'PRIMARY_CONTINUATION' and not cl.flags:
            return cl
        self.log.append({'timestamp': ts, 'kind': cl.kind, 'reason': cl.reason, 'flags': dict(cl.flags),
                         'observed': None if obs is None else {
                             'score': list(obs.score), 'over_ball': list(obs.over_ball),
                             'team': getattr(obs, 'team', None), 'repaired': getattr(obs, 'repaired', None)},
                         'primary': None if self.primary is None else {
                             'innings': self.primary.innings, 'team': self.primary.batting_team,
                             'runs': self.primary.runs,
                             'wickets': self.primary.wickets, 'delivery': f'{self.primary.over}.{self.primary.ball}'}})
        return cl

    def _absorb_text(self, text):
        if _SUPER.search(text):
            m = _SUPER_N.search(text)
            self._super_hint = _ORD.get(m.group(1), 1) if m else max(1, self.super_over_number or 1)
        else:
            self._super_hint = 0
        if _DECL.search(text):
            self.declared_now = True
        if _FOLLOW.search(text):
            self.follow_on = True
        if _BREAK.search(text):
            self.innings_break_seen = True
        self._parse_dls(text)
        if re.search(r'\bTEST\s+MATCH\b|\bDAY\s+[1-5]\b|\b1ST\s+INNINGS\b|\b2ND\s+INNINGS\b|\bTRAIL\s+BY\b|\bLEAD\s+BY\b', text) \
                or self.follow_on or self.declared_now:
            self.format = 'TEST'
        elif re.search(r'\bODI\b|\b50\s+OVERS\b', text):
            self.format = 'ODI'
        elif re.search(r'\bT20I?\b|\b20\s+OVERS\b', text):
            self.format = 'T20'

    def _parse_total_overs(self, text):
        m = re.search(r'(?<![\d.])(\d{1,3})[\s\-]?OVERS?\s+(?:MATCH|GAME|A\s*SIDE|PER\s*SIDE|EACH)\b', text) \
            or re.search(r'\bMATCH\s+OF\s+(\d{1,3})\s+OVERS\b', text)
        if m:
            self.overs_available = float(m.group(1))

    def _parse_dls(self, text):
        self._parse_total_overs(text)
        if not re.search(r'\bDLS\b|REVISED TARGET|TARGET|OVERS REDUCED|REDUCED TO|TO WIN', text):
            return
        m = re.search(r'(?:REVISED\s+TARGET|TARGET)\s*[:=]?\s*(\d{1,4})', text)
        if m:
            self.target = int(m.group(1)); self.target_innings = self.innings
        m = re.search(r'(?:REQUIRED|NEED|NEEDS|TO\s+WIN)\s*(?:RUNS\s*)?[:=]?\s*(\d{1,4})', text)
        if m: self.required_runs = int(m.group(1))
        m = re.search(r'(?:FROM|IN|FOR|TO)\s*(\d{1,3}(?:\.\d)?)\s*OVERS', text)
        if m:
            v = float(m.group(1))
            if 'REDUCED' in text or 'REVISED' in text or 'DLS' in text:
                self.revised_overs = v; self.overs_available = v
            else:
                self.overs_remaining = v
        if re.search(r'\bDLS\b|REVISED TARGET|OVERS REDUCED|REDUCED TO', text):
            self.dls_status = 'ACTIVE'

    def _is_first_ball_opening_wicket(self, s: MatchState, text: str):
        if s.wickets != 1 or s.over != 0:
            return False
        if s.ball == 1:
            return True
        if 1 <= s.ball <= 3 and _FIRST_BALL_LAST_WKT.search(text or ''):
            return True
        return False

    def _synthesize_first_ball_transition(self, s: MatchState, first_seen: float, min_lower: float = 0.0):
        l_start = max(float(min_lower), 0.0, float(first_seen) - 14.0)
        if l_start >= float(first_seen):
            l_start = max(0.0, float(first_seen) - 1.0)
        b_state = MatchState(
            s.innings, s.batting_team, 0, 0, 0, 0, l_start, s.confidence,
            s.format, s.target, s.required_runs, s.overs_remaining, s.revised_overs,
            s.dls_status, s.declaration_status, s.follow_on_status, s.super_over_status,
            s.bowling_team, s.overs_available, l_start
        )
        w_state = s if (s.over == 0 and s.ball == 1) else MatchState(
            s.innings, s.batting_team, 0, 1, 0, 1, first_seen, s.confidence,
            s.format, s.target, s.required_runs, s.overs_remaining, s.revised_overs,
            s.dls_status, s.declaration_status, s.follow_on_status, s.super_over_status,
            s.bowling_team, s.overs_available, first_seen
        )
        span_0 = {'innings': s.innings, 'batting_team': s.batting_team, 'runs': 0, 'wickets': 0,
                  'over': 0, 'ball': 0, 'delivery': '0.0', 'first_seen': l_start,
                  'last_seen': max(l_start, float(first_seen) - 0.5), 'confidence': s.confidence}
        if self.spans and self.spans[-1]['innings'] == s.innings:
            last_sp = self.spans.pop()
            self.spans.append(span_0)
            if w_state is not s:
                self.spans.append({'innings': s.innings, 'batting_team': s.batting_team, 'runs': 0, 'wickets': 1,
                                   'over': 0, 'ball': 1, 'delivery': '0.1', 'first_seen': float(first_seen),
                                   'last_seen': float(first_seen), 'confidence': s.confidence})
            self.spans.append(last_sp)
        else:
            self.spans.append(span_0)
        self._seen.add(self._seen_key(b_state))
        self._seen_any_innings.add((0, 0, 0))
        self._last_wicket = {'before': b_state, 'after': w_state, 'ts': float(first_seen)}
        return b_state, w_state

    def classify(self, obs, timestamp, drs_state='NO_REVIEW', context_text=''):
        if obs is None or not getattr(obs, 'score', None) or not getattr(obs, 'over_ball', None):
            return self._record(timestamp, Classification('UNKNOWN', reason='no_reading', prev=self.primary))
        runs, wickets = obs.score
        over, ball = obs.over_ball
        if wickets > self.cfg.max_wickets or runs < 0 or ball < 0 or ball > 6 or over < 0 or over > self.cfg.max_over:
            return self._record(timestamp, Classification('UNKNOWN', reason='invalid_reading', prev=self.primary))
        text = self._text(obs, context_text)
        self._absorb_text(text)
        if (self.format == 'T20' or (self.overs_available and self.overs_available <= 20)) and over > 20:
            return self._record(timestamp, Classification('UNKNOWN', reason='over_exceeds_t20_max', prev=self.primary))
        idx = ball_index(over, ball)
        first_seen = getattr(obs, 'first_seen', timestamp)

        if _HIGHLIGHT.search(text):
            return self._nonprimary(obs, timestamp, 'HIGHLIGHT_PACKAGE', 'highlight_text')

        if self.primary is None:
            s = self._make_state(obs, timestamp)
            self._adopt(s, timestamp)
            self.innings_history.append({'innings': self.innings, 'team': s.batting_team, 'start': first_seen,
                                         'start_reason': 'initial', 'end': None, 'end_reason': None})
            flags = {}
            if self._is_first_ball_opening_wicket(s, text):
                b_state, w_state = self._synthesize_first_ball_transition(s, first_seen, min_lower=0.0)
                flags['first_ball_opening_wicket'] = (b_state, w_state)
            return self._record(timestamp, Classification('PRIMARY_CONTINUATION', s, None, None, 'initial_anchor', flags), obs)

        p = self.primary
        d = idx - p.idx; dr = runs - p.runs; dw = wickets - p.wickets
        team = getattr(obs, 'team', None)
        team_changed = bool(team and p.batting_team and team != p.batting_team)

        if d == 0 and dr == 0 and dw == 0:
            return self._continuation(obs, timestamp)

        alt = getattr(obs, 'score_alt', None)
        if alt and d >= 0 and not plausible(p, runs, wickets, over, ball) and plausible(p, alt[0], alt[1], over, ball):
            runs, wickets = alt; dr = runs - p.runs; dw = wickets - p.wickets
            obs = _Override(obs, (runs, wickets))

        regress = d < 0 or dr < 0 or dw < 0
        if regress:
            if self._revert_candidate(runs, wickets, idx, timestamp):
                return self._pend_revert(obs, timestamp, first_seen, (runs, wickets, idx))
            score_text = self._text(obs, context_text)
            exact_score = re.search(
                rf'(?<!\d){re.escape(str(runs))}\s*[-/–—]\s*{re.escape(str(wickets))}(?!\d)',
                score_text
            )
            same_delivery = abs(d) <= 1
            stale_primary_correction = (
                p.wickets >= 5 and wickets == 0 and runs >= p.runs and
                same_delivery and (p.innings, runs, wickets, idx) not in self._seen and
                exact_score is not None and getattr(obs, 'confidence', 0.0) >= 0.50
            )
            if stale_primary_correction:
                prev = self.primary
                prev_last = self.primary_last_seen
                prev_run_start = self.primary_run_start
                s = self._make_state(obs, timestamp)
                self._adopt(s, timestamp)
                self._pending = None; self._alt_chain = None; self._nonprimary_since = None
                self.in_nonprimary = False
                flags = {
                    'scoreboard_correction': True,
                    'corrupt_primary': [prev.runs, prev.wickets, prev.over, prev.ball],
                    'correction_reason': 'high_wicket_stale_primary_to_zero_wickets'
                }
                return self._record(timestamp, Classification(
                    'PRIMARY_TRANSITION', s, prev, self.primary_last_seen,
                    'stale_primary_scoreboard_correction', flags,
                    prev_run_start=prev_run_start
                ), obs)

            terminal_now = self._terminal_evidence(p)
            if terminal_now and team_changed and not self._start_like(runs, wickets, idx):
                return self._new_innings(obs, timestamp, 'INNINGS_RESET',
                                         ','.join(terminal_now) + '+team_change', first_seen, text=text)
            if self._start_like(runs, wickets, idx):
                terminal = self._terminal_evidence(p)
                if self._super_hint and self._super_hint > self.super_over_number:
                    return self._new_innings(obs, timestamp, 'SUPER_OVER_RESET', 'super_over_text', first_seen, text=text)
                if self._start_like(p.runs, p.wickets, p.idx) and not terminal and not self._super_hint:
                    return self._nonprimary(obs, timestamp, 'SECONDARY_FOOTAGE', 'regress_within_opening_overs')
                if terminal or team_changed:
                    return self._new_innings(obs, timestamp, 'INNINGS_RESET',
                                             ','.join(terminal) or 'team_change_with_start_state', first_seen, text=text)
                same_team = bool(team and p.batting_team and team == p.batting_team)
                if not same_team and p.idx >= 119 and self.format in ('UNKNOWN', 'T20') and (
                        self.target is not None or self.required_runs is not None or _FIRST_BALL_LAST_WKT.search(text)):
                    return self._new_innings(obs, timestamp, 'INNINGS_RESET', 't20_overs_completed_with_chase_start', first_seen, text=text)
                return self._pend_reset(obs, timestamp, first_seen, text=text)
            if True:
                seen = (p.innings, runs, wickets, idx) in self._seen or (runs, wickets, idx) in self._seen_any_innings
                earlier = d < 0 and dr <= 0 and dw <= 0
                kind = 'REPLAY' if (seen or earlier) else 'SECONDARY_FOOTAGE'
                return self._nonprimary(obs, timestamp, kind,
                                        'state_seen_earlier_on_primary_timeline' if seen else
                                        ('regressed_to_earlier_state' if earlier else 'inconsistent_state_not_on_timeline'))

        suspicious = []
        if dr > max(8, self.cfg.max_runs_per_ball * (d + 1)) + 6:
            suspicious.append('runs_spike')
        if dw >= 2:
            suspicious.append('multi_wicket_jump')
        if d > 300:
            suspicious.append('huge_over_jump')
        if suspicious:
            return self._pend_jump(obs, timestamp, suspicious, first_seen)

        self._pending = None
        return self._advance(obs, timestamp)

    def _adopt(self, s, ts):
        self.primary = s
        self.primary_last_seen = ts
        self.primary_run_start = s.first_seen if s.first_seen is not None else ts
        self.history.append(s)
        self.spans.append({'innings': s.innings, 'batting_team': s.batting_team, 'runs': s.runs, 'wickets': s.wickets,
                           'over': s.over, 'ball': s.ball, 'delivery': f'{s.over}.{s.ball}',
                           'first_seen': s.first_seen if s.first_seen is not None else ts, 'last_seen': ts,
                           'confidence': s.confidence})
        self._seen.add(self._seen_key(s)); self._seen_any_innings.add((s.runs, s.wickets, s.idx))

    def _continuation(self, obs, ts):
        flags = {}
        if self.in_nonprimary:
            self._mark_return(flags, ts)
        self._pending = None; self._alt_chain = None; self._nonprimary_since = None
        prev_last = self.primary_last_seen
        self.primary_last_seen = ts
        if self.spans: self.spans[-1]['last_seen'] = ts
        return self._record(ts, Classification('PRIMARY_CONTINUATION', self.primary, self.primary, prev_last,
                                               'same_state', flags, prev_run_start=self.primary_run_start), obs)

    def _advance(self, obs, ts, extra_flags=None):
        p = self.primary
        flags = dict(extra_flags or {})
        prev_run_start = self.primary_run_start
        if self.in_nonprimary:
            self._mark_return(flags, ts)
            prev_run_start = self.primary_run_start
        prev_last = self.primary_last_seen
        s = self._make_state(obs, ts)
        self._adopt(s, ts)
        self._pending = None; self._alt_chain = None; self._nonprimary_since = None
        flags['wicket_delta'] = s.wickets - p.wickets
        self._last_wicket = {'before': p, 'after': s, 'ts': ts} if s.wickets > p.wickets else None
        return self._record(ts, Classification('PRIMARY_TRANSITION', s, p, prev_last, 'forward_transition', flags,
                                               prev_run_start=prev_run_start), obs)

    def _mark_return(self, flags, ts):
        flags['return_to_primary'] = True
        flags['nonprimary_since'] = self._nonprimary_since
        flags['nonprimary_kinds'] = dict(self._np_counts)
        self.in_nonprimary = False
        self._np_counts = {}
        self.primary_run_start = ts

    def _nonprimary(self, obs, ts, kind, reason):
        if not self.in_nonprimary:
            self.in_nonprimary = True
            self._nonprimary_since = ts
            self._np_counts = {}
        self._np_counts[kind] = self._np_counts.get(kind, 0) + 1
        if kind != 'HIGHLIGHT_PACKAGE' and obs is not None:
            ch = self._alt_chain
            idx = ball_index(*obs.over_ball)
            if ch is None or idx < ch['last_idx'] - 12 or obs.score[0] < ch['last_runs'] - 10:
                self._alt_chain = {'start': ts, 'last_idx': idx, 'last_runs': obs.score[0], 'n': 1}
            else:
                ch['last_idx'] = max(ch['last_idx'], idx); ch['last_runs'] = max(ch['last_runs'], obs.score[0]); ch['n'] += 1
            ch = self._alt_chain
            if ts - ch['start'] >= self.cfg.reanchor_seconds and ch['n'] >= 20:
                s = self._make_state(obs, ts)
                prev = self.primary
                self._adopt(s, ts)
                self._alt_chain = None; self._nonprimary_since = None; self.in_nonprimary = False
                return self._record(ts, Classification('PRIMARY_TRANSITION', s, prev, self.primary_last_seen,
                                                       'reanchor_after_persistent_chain',
                                                       {'discontinuity': True, 'reanchored': True}), obs)
        return self._record(ts, Classification(kind, None, self.primary, self.primary_last_seen, reason,
                                               {'non_primary_since': self._nonprimary_since}), obs)

    def _revert_candidate(self, runs, wickets, idx, ts):
        lw, p = self._last_wicket, self.primary
        if not lw or lw['after'] is not p or p is None:
            return False
        b = lw['before']
        if ts - lw['ts'] > self.cfg.revert_window_seconds:
            return False
        return wickets == b.wickets and b.runs <= runs <= p.runs and b.idx <= idx <= p.idx + 1 and abs(idx - p.idx) <= 1

    def _pend_revert(self, obs, ts, first_seen, key):
        pend = self._pending
        if pend and pend['type'] == 'REVERT' and pend['key'][:2] == key[:2] and abs(pend['key'][2] - key[2]) <= 1:
            pend['n'] += 1; pend['key'] = key
        else:
            pend = {'type': 'REVERT', 'first_ts': first_seen, 'n': 1, 'key': key}
            self._pending = pend
        if pend['n'] >= self.cfg.revert_confirm_obs and ts - pend['first_ts'] >= self.cfg.revert_confirm_seconds:
            bad = self._last_wicket['after']
            self._last_wicket = None; self._pending = None; self._alt_chain = None
            self.in_nonprimary = False; self._nonprimary_since = None; self._np_counts = {}
            self._seen.discard(self._seen_key(bad))
            s = self._make_state(obs, ts)
            self._adopt(s, ts)
            run_start = next((sp['first_seen'] for sp in reversed(self.spans[:-1])
                              if sp['innings'] == s.innings and sp['wickets'] == s.wickets), s.first_seen)
            self.primary_run_start = run_start
            return self._record(ts, Classification(
                'PRIMARY_TRANSITION', s, bad, self.primary_last_seen, 'wicket_reverted_by_scoreboard',
                {'wicket_delta': s.wickets - bad.wickets, 'wicket_reverted': True,
                 'reverted_wicket_after': [bad.runs, bad.wickets, bad.over, bad.ball],
                 'reverted_innings': bad.innings}, prev_run_start=run_start), obs)
        return self._nonprimary(obs, ts, 'SECONDARY_FOOTAGE', 'wicket_revert_awaiting_confirmation')

    def _pend_reset(self, obs, ts, first_seen, text=''):
        pend = self._pending
        idx = ball_index(*obs.over_ball)
        if pend and pend['type'] == 'RESET' and idx >= pend['last_idx'] - 1 and obs.score[0] >= pend['last_runs'] \
                and obs.score[1] >= pend['last_wkts']:
            pend['n'] += 1; pend['last_idx'] = idx; pend['last_runs'] = obs.score[0]; pend['last_wkts'] = obs.score[1]
            pend['last_obs'] = obs
            if not pend['history'] or (obs.score, obs.over_ball) != (pend['history'][-1][0].score, pend['history'][-1][0].over_ball):
                pend['history'].append((obs, first_seen, ts, text))
            else:
                old_o, old_fs, _, old_tx = pend['history'][-1]
                pend['history'][-1] = (obs, old_fs, ts, old_tx or text)
        else:
            pend = {'type': 'RESET', 'first_ts': first_seen, 'n': 1, 'last_idx': idx,
                    'last_runs': obs.score[0], 'last_wkts': obs.score[1], 'last_obs': obs,
                    'history': [(obs, first_seen, ts, text)]}
            self._pending = pend
        if ts - pend['first_ts'] >= self.cfg.reset_confirm_seconds and pend['n'] >= 3:
            hist = list(pend.get('history') or [])
            self._pending = None
            kind = 'SUPER_OVER_RESET' if self._super_hint else 'INNINGS_RESET'
            if len(hist) >= 2 and (hist[0][0].score[1] < hist[-1][0].score[1] or
                                   self._is_first_ball_opening_wicket(self._make_state(hist[0][0], hist[0][2], innings=self.innings + 1, first_seen=hist[0][1]), hist[0][3])):
                first_obs, f_seen, f_last, f_txt = hist[0]
                cl = self._new_innings(first_obs, f_last, kind, 'persistent_start_state_no_terminal_evidence', f_seen, text=f_txt)
                cl.flags['low_context'] = True
                buffered = []
                for h_obs, h_fs, h_last, _ in hist[1:]:
                    prev_s = self.primary
                    next_s = self._make_state(h_obs, h_last, first_seen=h_fs)
                    self._adopt(next_s, h_last)
                    if next_s.wickets > prev_s.wickets:
                        buffered.append((prev_s, next_s, h_last))
                cl.state = self.primary
                if buffered:
                    cl.flags['buffered_wicket_transitions'] = buffered
                    cl.flags.pop('backfill_wickets', None)
                return cl
            cl = self._new_innings(obs, ts, kind, 'persistent_start_state_no_terminal_evidence', pend['first_ts'], text=text)
            cl.flags['low_context'] = True
            return cl
        return self._nonprimary(obs, ts, 'SECONDARY_FOOTAGE', 'start_like_state_awaiting_persistence')

    def _pend_jump(self, obs, ts, why, first_seen):
        pend = self._pending
        key = (obs.score, obs.over_ball)
        if pend and pend['type'] == 'JUMP' and pend['key'][0][1] == key[0][1] and abs(pend['key'][0][0] - key[0][0]) <= 8:
            pend['n'] += 1; pend['key'] = key
        else:
            pend = {'type': 'JUMP', 'first_ts': first_seen, 'n': 1, 'key': key, 'why': why}
            self._pending = pend
        req_n = 15 if 'huge_over_jump' in why else 2
        req_dt = 30.0 if 'huge_over_jump' in why else 0.0
        if pend['n'] >= req_n and (ts - pend['first_ts']) >= req_dt:
            self._pending = None
            return self._advance(obs, ts, {'suspicious_jump': why})
        return self._nonprimary(obs, ts, 'SECONDARY_FOOTAGE', 'unconfirmed_' + '+'.join(why))

    def _new_innings(self, obs, ts, kind, reason, first_seen, text=''):
        old = self.primary
        if self.innings_history:
            h = self.innings_history[-1]
            h['end'] = old.timestamp if old else ts
            h['end_reason'] = reason
            h['final_score'] = [old.runs, old.wickets] if old else None
            h['final_over'] = f'{old.over}.{old.ball}' if old else None
            h['declared'] = bool(old and old.declaration_status == 'DECLARED') or self.declared_now
        self.innings += 1
        if kind == 'SUPER_OVER_RESET':
            self.super_over_number = max(self.super_over_number + 1, self._super_hint or 1)
        self.declared_now = False; self.innings_break_seen = False
        self._pending = None; self._alt_chain = None; self.in_nonprimary = False; self._nonprimary_since = None
        if old and old.batting_team:
            self.bowling_team_guess = old.batting_team
        prev_last = self.primary_last_seen
        s = self._make_state(obs, ts, first_seen=first_seen)
        self._adopt(s, ts)
        self.innings_history.append({'innings': self.innings, 'team': s.batting_team, 'start': first_seen,
                                     'start_reason': reason, 'end': None, 'end_reason': None,
                                     'follow_on': self.follow_on, 'super_over_number': self.super_over_number,
                                     'kind': kind, 'start_state': [s.runs, s.wickets, s.over, s.ball]})
        flags = {'innings_change': True, 'discontinuity': True}
        if self._is_first_ball_opening_wicket(s, text):
            min_lo = float(prev_last) + 1.0 if prev_last is not None else 0.0
            b_state, w_state = self._synthesize_first_ball_transition(s, first_seen, min_lower=min_lo)
            flags['first_ball_opening_wicket'] = (b_state, w_state)
        elif s.wickets > 0:
            flags['backfill_wickets'] = s.wickets
            flags['innings_first_seen'] = first_seen
        return self._record(ts, Classification(kind, s, old, prev_last, reason, flags), obs)

    def finalize(self):
        if self.innings_history and self.primary and self.innings_history[-1].get('end') is None:
            h = self.innings_history[-1]
            h['end'] = self.primary_last_seen; h['end_reason'] = 'end_of_video'
            h['final_score'] = [self.primary.runs, self.primary.wickets]
            h['final_over'] = f'{self.primary.over}.{self.primary.ball}'
            h['declared'] = bool(self.primary.declaration_status == 'DECLARED')

    def innings_ended(self):
        return bool(self._terminal_evidence(self.primary))

    def new_innings(self, team=None):
        self.innings += 1
        self.primary = None
        return self.innings


class _Override:
    def __init__(self, base, score):
        self._b = base; self.score = score
    def __getattr__(self, n):
        return getattr(self._b, n)
