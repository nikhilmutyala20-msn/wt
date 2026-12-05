"""Multi-hypothesis scoreboard tracker with rediscovery.

Keeps several tracked candidates.  A candidate that stops producing valid
cricket readings decays; a new location found by a global scan takes over.
The tracker also decides *what to OCR next*: the padded ROI of the best track
(cheap) or the whole frame (rediscovery).
"""
from dataclasses import dataclass, field, asdict
from .scoreboard_parser import box_rect


@dataclass
class TrackedCandidate:
    track_id: int
    bbox: list                       # [x0,y0,x1,y1]
    first_seen: float
    last_seen: float
    last_valid: float | None = None
    text: str = ''
    hits: int = 0                    # valid cricket readings
    misses: int = 0                  # ROI reads with no valid reading
    ema_score: float = 0.0
    confidence: float = 0.0
    wicket_confidence: float = 0.0
    over_ball_confidence: float = 0.0
    team_evidence: float = 0.0
    consecutive_misses: int = 0

    @property
    def temporal_stability(self):
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    @property
    def candidate_score(self):
        return 0.6 * self.ema_score + 0.25 * self.temporal_stability + 0.15 * min(1.0, self.hits / 10.0)

    def to_dict(self):
        d = asdict(self)
        d['temporal_stability'] = self.temporal_stability
        d['candidate_score'] = self.candidate_score
        return d


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a; bx0, by0, bx1, by1 = b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0)); ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


class ScoreboardTracker:
    def __init__(self, cfg, frame_size, max_tracks=8):
        self.cfg = cfg
        self.fw, self.fh = frame_size
        self.max_tracks = max_tracks
        self.tracks: list[TrackedCandidate] = []
        self._next_id = 1
        self.last_global_ts = -1e9
        self.moves = []                      # audit trail of scoreboard relocations
        self._active_id = None

    # ---- matching
    def _match(self, bbox):
        best, bs = None, 0.0
        cx = (bbox[0] + bbox[2]) / 2; cy = (bbox[1] + bbox[3]) / 2
        for t in self.tracks:
            iou = _iou(bbox, t.bbox)
            tcx = (t.bbox[0] + t.bbox[2]) / 2; tcy = (t.bbox[1] + t.bbox[3]) / 2
            size = max(t.bbox[2] - t.bbox[0], t.bbox[3] - t.bbox[1], 1)
            near = ((cx - tcx) ** 2 + (cy - tcy) ** 2) ** 0.5 <= 0.6 * size
            s = iou + (0.3 if near else 0.0)
            if s > 0.3 and s > bs:
                best, bs = t, s
        return best

    def update(self, candidates, ts, source='global'):
        """Feed candidates from one OCR pass.  Returns the (possibly new) best valid candidate."""
        if source == 'global':
            self.last_global_ts = ts
        touched = set()
        for c in candidates:
            if not c.valid:
                continue
            t = self._match(c.bbox)
            if t is None:
                t = TrackedCandidate(self._next_id, list(c.bbox), ts, ts)
                self._next_id += 1
                self.tracks.append(t)
            t.bbox = [int(0.5 * a + 0.5 * b) for a, b in zip(t.bbox, c.bbox)]
            t.last_seen = t.last_valid = ts
            t.text = c.text
            t.hits += 1
            t.consecutive_misses = 0
            t.ema_score = c.score_value if t.hits == 1 else 0.7 * t.ema_score + 0.3 * c.score_value
            t.confidence = c.confidence
            t.wicket_confidence = c.wicket_confidence
            t.over_ball_confidence = c.over_ball_confidence
            t.team_evidence = c.team_evidence
            touched.add(t.track_id)
            c.temporal_stability = t.temporal_stability
            c.last_seen = ts
            c.candidate_score = 0.5 * c.score_value + 0.5 * t.candidate_score
        if source == 'roi':
            # ROI reads only observe the tracked box; a failed read is a miss for it
            bt = self.best(ts)
            if bt is not None and bt.track_id not in touched:
                bt.misses += 1; bt.consecutive_misses += 1
        elif source == 'global':
            # global scan is authoritative for every track that should have been visible
            for t in self.tracks:
                if t.track_id not in touched:
                    t.misses += 1; t.consecutive_misses += 1
        self.tracks.sort(key=lambda t: t.candidate_score, reverse=True)
        self.tracks = self.tracks[:self.max_tracks]
        best = self.best(ts)
        bid = best.track_id if best else None
        if bid != self._active_id and self._active_id is not None and bid is not None:
            self.moves.append({'timestamp': ts, 'from_track': self._active_id, 'to_track': bid,
                               'bbox': list(best.bbox)})
        if bid is not None:
            self._active_id = bid
        return best

    # ---- queries
    def max_age(self):
        return max(8.0, 6 * self.cfg.sample_seconds)

    def active(self, ts):
        return [t for t in self.tracks if t.last_valid is not None and ts - t.last_valid <= self.max_age()
                and t.consecutive_misses <= 6]

    def best(self, ts):
        act = self.active(ts)
        return max(act, key=lambda t: (t.candidate_score, t.last_valid)) if act else None

    def needs_global(self, ts):
        b = self.best(ts)
        if b is None:
            return True
        if b.consecutive_misses >= self.cfg.roi_fail_before_global:
            return True
        return ts - self.last_global_ts >= self.cfg.rediscover_every_seconds

    def roi(self, ts):
        """Padded ROI (x0,y0,x1,y1) of the best track, clipped to the frame.
        When tracking a narrow bottom-bar scorebug sub-panel (e.g. yellow score box),
        extend the right bound across the center status banner so OUT / TARGET / CRR
        text is captured during ROI reads without reaching the right-side bowler figures."""
        b = self.best(ts)
        if b is None:
            return None
        x0, y0, x1, y1 = b.bbox
        pw = (x1 - x0) * self.cfg.roi_pad_frac; ph = max((y1 - y0) * self.cfg.roi_pad_frac, 8)
        rx0 = max(0, int(x0 - pw))
        ry0 = max(0, int(y0 - ph))
        rx1 = min(self.fw, int(x1 + pw))
        ry1 = min(self.fh, int(y1 + ph))
        if y0 >= int(self.fh * 0.80) and int(self.fw * 0.25) <= x0 <= int(self.fw * 0.45) and (x1 - x0) <= int(self.fw * 0.16):
            rx1 = max(rx1, min(int(self.fw * 0.66), int(x1 + self.fw * 0.22)))
        return (rx0, ry0, rx1, ry1)

    def dump(self):
        return {'tracks': [t.to_dict() for t in self.tracks], 'moves': self.moves}
