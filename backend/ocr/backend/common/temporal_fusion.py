"""Temporal OCR fusion: the match state is NEVER updated from a single OCR frame.

Per-field weighted voting (score, over.ball, team) over a sliding window:
 * weight = OCR confidence x recency decay
 * a new value replaces the incumbent only with >= min_support agreeing
   observations AND more accumulated weight than the incumbent
 * fields vote independently, so a team-OCR failure (None) cannot block a
   good score/over reading, and an over.ball glitch cannot discard a good score
 * observations older than gap_reset_seconds are dropped (scoreboard vanished)
The output records when the *current stable value first appeared*
(first_seen) -- needed for delivery localisation, because fusion lag would
otherwise make the transition look later than it was.
"""
from collections import deque
from dataclasses import dataclass, field


@dataclass
class FusedObservation:
    score: tuple
    over_ball: tuple
    team: str | None
    confidence: float
    first_seen: float                # first raw sighting of this (score, over_ball)
    last_seen: float
    support: int
    text: str = ''
    score_alt: tuple | None = None
    repaired: str | None = None
    bbox: list | None = None

    @property
    def key(self):
        return (self.score, self.over_ball, self.team)

    # duck-typing used by chronology / wicket code
    @property
    def confidence_(self):
        return self.confidence


@dataclass
class _Obs:
    ts: float
    score: tuple | None
    over_ball: tuple | None
    team: str | None
    conf: float
    text: str
    score_alt: tuple | None
    repaired: str | None
    bbox: list | None


class TemporalFusion:
    def __init__(self, cfg=None, maxlen=None, decay=0.6):
        self.window = maxlen or (cfg.fusion_window if cfg else 7)
        self.min_support = cfg.fusion_min_support if cfg else 2
        self.min_weight = cfg.fusion_min_weight if cfg else 1.1
        self.gap_reset = 8.0
        self.decay = decay
        self.hist: deque[_Obs] = deque(maxlen=self.window)
        self._stable = {'score': None, 'over_ball': None, 'team': None}
        self._first = {'score': None, 'over_ball': None}
        self.outliers_rejected = 0
        self.outlier_log = []

    # -------------------------------------------------------------
    def reset(self):
        self.hist.clear(); self._stable = {'score': None, 'over_ball': None, 'team': None}
        self._first = {'score': None, 'over_ball': None}

    def _vote(self, field_name):
        w, sup, last = {}, {}, {}
        for rank, o in enumerate(reversed(self.hist)):     # rank 0 = newest
            v = getattr(o, field_name)
            if v is None:
                continue
            w[v] = w.get(v, 0.0) + max(o.conf, 0.05) * (self.decay ** rank)
            sup[v] = sup.get(v, 0) + 1
            last.setdefault(v, o)
        return w, sup, last

    def _resolve(self, field_name):
        w, sup, last = self._vote(field_name)
        inc = self._stable[field_name]
        if not w:
            return inc
        top = max(w, key=w.get)
        if inc is None:
            # first stable value: needs min_support agreeing observations
            if sup[top] >= self.min_support:
                self._stable[field_name] = top
                return top
            return None
        if top != inc:
            if sup[top] >= self.min_support and w[top] >= self.min_weight and w[top] > w.get(inc, 0.0):
                self._stable[field_name] = top
                return top
        return inc

    def update(self, timestamp, cand, repaired=None, score_override=None, ob_override=None):
        """cand: ScoreboardCandidate or None (scoreboard absent in this sample)."""
        if self.hist and timestamp - self.hist[-1].ts > self.gap_reset:
            self.hist.clear()          # scoreboard was gone: do not blend old and new evidence
        if cand is None or not cand.valid:
            return self.current(timestamp)
        sc = score_override if score_override is not None else cand.score
        ob = ob_override if ob_override is not None else cand.over_ball
        conf = 0.5 * cand.confidence + 0.5 * cand.score_value
        if repaired:
            conf *= 0.75
        self.hist.append(_Obs(timestamp, sc, ob, cand.team, conf, cand.text,
                              cand.score_alt, repaired, cand.bbox))
        s = self._resolve('score'); o = self._resolve('over_ball'); t = self._resolve('team')
        # outlier bookkeeping: newest reading disagrees with a well-supported incumbent
        newest = self.hist[-1]
        if s is not None and newest.score != s:
            self.outliers_rejected += 1
            if len(self.outlier_log) < 200:
                self.outlier_log.append({'timestamp': timestamp, 'rejected_score': newest.score, 'kept': s})
        return self.current(timestamp)

    def current(self, timestamp=None):
        s, o, t = self._stable['score'], self._stable['over_ball'], self._stable['team']
        if s is None or o is None:
            return None
        sup_o = [x for x in self.hist if x.score == s and x.over_ball == o]
        if not sup_o:
            # Never fabricate a Chimera state pairing an old vanished score with a new over_ball after gap_reset
            if not any(x.score == s for x in self.hist) or not any(x.over_ball == o for x in self.hist):
                return None
            sup_o = [x for x in self.hist if x.score == s or x.over_ball == o]
        if not sup_o:
            return None
        # first raw sighting of this composite state within the CONTIGUOUS run ending now
        first = sup_o[0].ts
        run, skipped = [], 0
        for x in reversed(self.hist):             # contiguous run ending now, tolerating one glitch frame
            if x.score == s and x.over_ball == o:
                run.append(x.ts); skipped = 0
            else:
                skipped += 1
                if skipped > 1:
                    break
        if run:
            first = min(run)
        last = sup_o[-1]
        conf = sum(x.conf for x in sup_o) / len(sup_o) * min(1.0, len(sup_o) / max(2, self.min_support + 1))
        return FusedObservation(s, o, t, conf, first, last.ts, len(sup_o), last.text, last.score_alt,
                                last.repaired, last.bbox)
