"""Replay evidence collection + segment building.

Chronology (score/over regression) is the strongest signal, but scoreboards are
usually HIDDEN during replays, so independent evidence is needed:

  text        'REPLAY', 'SLOW MO', 'ACTION REPLAY' in OCR text
  chronology  scoreboard state regressed / seen earlier on primary timeline
  visual_repeat  64-bit DCT pHash matches an earlier frame, *sequentially*
                 (constant time offset over consecutive samples).  Buckets via
                 LSH bands => O(1) per frame, no O(n^2) scan.  Frames that match
                 many earlier frames (static wide shot) are non-discriminative
                 and ignored -- the v5 detector flagged 16/20 static frames.
  slowmo      duplicated consecutive native frames (slow-motion characteristic)
  scene_cut   hard cut between samples (weak; only used to annotate)

Segments are runs of evidence merged across ``replay_merge_gap`` seconds.
"""
from collections import deque, defaultdict
import cv2
import numpy as np

_REPLAY_WORDS = ('REPLAY', 'SLOW MO', 'SLO MO', 'SLOW-MO', 'SLOWMO', 'ACTION REPLAY', 'INSTANT REPLAY')


def phash64(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(g)[:8, :8]
    med = np.median(dct.flatten()[1:])
    bits = (dct.flatten() > med)
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming(a, b):
    return bin(a ^ b).count('1')


def slowmo_score(frames):
    """Fraction of near-identical consecutive frame pairs in ``frames`` (list of BGR)."""
    if len(frames) < 2:
        return 0.0
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
             for f in frames]
    dup = sum(1 for a, b in zip(small, small[1:]) if float(np.mean(np.abs(a - b))) < 0.35)
    return dup / (len(small) - 1)


class ReplayDetector:
    def __init__(self, cfg=None):
        self.cfg = cfg
        self.merge_gap = cfg.replay_merge_gap if cfg else 6.0
        self.history_s = cfg.phash_history_seconds if cfg else 900.0
        self.ham = cfg.phash_hamming if cfg else 4
        self.cut_thr = cfg.scene_cut_threshold if cfg else 38.0
        self.buckets = defaultdict(deque)           # band-key -> deque[(ts, hash)]
        self.order = deque()                        # (ts, hash) for eviction
        self._prev_gray = None
        self._prev_hash_match = None                # (ts_now, ts_match) of previous sample
        self._run_offsets = 0
        self.signals = []                           # per-sample evidence rows (bounded)
        self._open = None
        self.segments = []
        self.comparisons = 0                        # instrumentation: proves no O(n^2)

    # ------------------------------------------------------------- visual
    def _evict(self, ts):
        while self.order and ts - self.order[0][0] > self.history_s:
            old_ts, h = self.order.popleft()
            for band in range(4):
                key = (band, (h >> (16 * band)) & 0xFFFF)
                bucket = self.buckets.get(key)
                if bucket:
                    if bucket[0][0] == old_ts:
                        bucket.popleft()
                    if not bucket:
                        del self.buckets[key]

    def observe_frame(self, frame, ts, extra_frames=None):
        """Returns dict of visual evidence for this sample."""
        ev = {'scene_cut': False, 'visual_repeat': False, 'slowmo': False, 'repeat_of': None}
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._prev_gray is not None and float(np.mean(np.abs(small - self._prev_gray))) > self.cut_thr:
            ev['scene_cut'] = True
        self._prev_gray = small
        h = phash64(frame)
        self._evict(ts)
        seen = {}
        for band in range(4):
            for (t0, h0) in self.buckets.get((band, (h >> (16 * band)) & 0xFFFF), ()):
                self.comparisons += 1
                if ts - t0 > 6.0 and hamming(h, h0) <= self.ham:
                    seen[t0] = h0
        static = bool(self.order and hamming(h, self.order[-1][1]) <= self.ham)   # camera not moving
        if seen and static:
            self._run_offsets = 0; self._prev_hash_match = None
        elif seen:
            if len(seen) > 6:
                pass                                   # non-discriminative (common view) -> ignore
            else:
                t0 = max(seen)
                # sequential repeat: consecutive samples matching at a consistent offset
                if self._prev_hash_match and abs((ts - t0) - (self._prev_hash_match[0] - self._prev_hash_match[1])) <= 1.5:
                    self._run_offsets += 1
                else:
                    self._run_offsets = 1
                self._prev_hash_match = (ts, t0)
                if self._run_offsets >= 2:
                    ev['visual_repeat'] = True; ev['repeat_of'] = t0
        else:
            self._run_offsets = 0; self._prev_hash_match = None
        for band in range(4):
            self.buckets[(band, (h >> (16 * band)) & 0xFFFF)].append((ts, h))
        self.order.append((ts, h))
        if extra_frames:
            ev['slowmo'] = slowmo_score([frame] + list(extra_frames)) >= 0.6
        return ev

    # ------------------------------------------------------------ segments
    def feed(self, ts, *, chronology_kind=None, text=None, visual=None, scoreboard_hidden=False):
        """Feed all evidence for one sample; builds merged replay segments."""
        reasons = []
        if chronology_kind in ('REPLAY',):
            reasons.append('chronology_replay')
        if chronology_kind == 'HIGHLIGHT_PACKAGE':
            reasons.append('highlight_package')
        if text and any(w in text.upper() for w in _REPLAY_WORDS):
            reasons.append('replay_text')
        if visual:
            if visual.get('visual_repeat'): reasons.append('visual_repeat')
            if visual.get('slowmo'): reasons.append('slowmo')
        strong = any(r in reasons for r in ('chronology_replay', 'replay_text', 'highlight_package'))
        # weak signals only count when they come in pairs or with a hidden scoreboard
        weak = [r for r in reasons if r in ('visual_repeat', 'slowmo')]
        counted = strong or len(weak) >= 2 or (weak and scoreboard_hidden)
        if len(self.signals) < 5000:
            self.signals.append({'timestamp': ts, 'reasons': reasons, 'counted': bool(counted)})
        if counted:
            if self._open and ts - self._open['end'] <= self.merge_gap:
                if strong and not self._open.get('had_strong') and not self._open.get('had_hidden'):
                    self._open['start'] = ts
                self._open['end'] = ts
                self._open['had_strong'] = bool(self._open.get('had_strong') or strong)
                self._open['had_hidden'] = bool(self._open.get('had_hidden') or scoreboard_hidden)
                for r in reasons:
                    if r not in self._open['reasons']: self._open['reasons'].append(r)
            else:
                self._close_open()
                self._open = {'start': ts, 'end': ts, 'reasons': list(reasons),
                              'had_strong': bool(strong), 'had_hidden': bool(scoreboard_hidden)}
        elif self._open and ts - self._open['end'] > self.merge_gap:
            self._close_open()
        return counted

    def _close_open(self):
        if self._open:
            seg = self._open
            strong = any(r in seg['reasons'] for r in ('chronology_replay', 'replay_text', 'highlight_package'))
            seg['strong'] = strong
            seg['confidence'] = 0.9 if strong else 0.3
            seg['duration'] = seg['end'] - seg['start']
            self.segments.append(seg)
            self._open = None

    def close(self):
        self._close_open()
        self.segments = self._merge(self.segments)

    def _merge(self, segs):
        out = []
        for sg in sorted(segs, key=lambda x: x['start']):
            if out and sg['start'] <= out[-1]['end'] + self.merge_gap:
                m = out[-1]
                m['end'] = max(m['end'], sg['end'])
                for r in sg['reasons']:
                    if r not in m['reasons']: m['reasons'].append(r)
                m['confidence'] = max(m.get('confidence', 0), sg.get('confidence', 0))
                m['strong'] = bool(m.get('strong') or sg.get('strong'))
                m['duration'] = m['end'] - m['start']
            else:
                out.append(dict(sg, reasons=list(sg['reasons'])))
        return out

    def segments_overlapping(self, a, b):
        out = list(self.segments)
        if self._open: out.append(dict(self._open))
        return [s for s in out if s['end'] >= a and s['start'] <= b]

    def strong_segments_in(self, a, b):
        """Replay segments backed by STRONG evidence (chronology / REPLAY text / return-to-primary).
        Weak visual-only segments (slow-mo / pHash) must never bound a delivery window."""
        out = [s for s in self.segments_overlapping(a, b) if s.get('strong') or
               any(r in s['reasons'] for r in ('chronology_replay', 'replay_text', 'highlight_package',
                                                'return_to_primary_after_nonprimary_run'))]
        return sorted(out, key=lambda s: s['start'])

    def record_segment(self, start, end, reason):          # legacy/testing hook
        self.segments.append({'start': start, 'end': end, 'reasons': [reason], 'confidence': 0.9,
                              'duration': end - start, 'strong': True})
