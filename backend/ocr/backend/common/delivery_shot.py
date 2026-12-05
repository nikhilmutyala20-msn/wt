"""Live-delivery (bowler-end wide camera) shot detection.

WHY THIS EXISTS (v10)
---------------------
Scoreboards lag the action: caught balls update ~6-8 s after the ball, DRS reviews / stumpings / run-outs
tens of seconds later.  v8.1/v9 anchored the clip on the *scoreboard change* (minus 2.5 s), so every
clip with a lag longer than ~7 s missed the delivery entirely (replay, DRS graphics, celebrations).

Instead of guessing from the scoreboard we look at the pictures: the delivery is shown by the main
"bowler's end" camera -- a wide grass view with the tan pitch strip -- and is NOT any of:

  * a DRS / HawkEye frame        (red label boxes down the left edge: ORIGINAL DECISION / IMPACT / ...)
  * a frozen frame               (consecutive frames identical: stump-cam freeze, pause on a replay)
  * a slow-motion replay         (every 2nd-4th frame duplicated)
  * a close-up / crowd / fielder (little grass, no connected pitch strip)

Everything here is plain OpenCV/NumPy (CPU, no model) and was calibrated on the 13 clips of an
India-v-West-Indies T20 broadcast; thresholds live in ``ShotParams`` so another broadcaster can retune.
"""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class ShotParams:
    grass_min: float = 0.35         # fraction of (non-scorebug) pixels that are grass
    pitch_min: float = 0.05         # largest connected tan blob, as a fraction of the frame
    overlay_red_min: float = 0.004  # red DRS label boxes in the left 20% => DRS graphic, not live play
    dup_max: float = 0.45           # >= this fraction of identical consecutive frames => frozen / slow-mo
    step_seconds: float = 0.25      # sampling cadence while scanning
    merge_gap: float = 0.8          # samples closer than this belong to one shot
    min_len: float = 0.5            # shorter blips are not a delivery
    scorebug_frac: float = 0.12     # bottom band ignored (scoreboard overlay)
    cluster_gap: float = 30.0       # shots farther apart than this belong to different deliveries


def frame_features(frame, p: ShotParams = None):
    """Return (grass_fraction, pitch_blob_fraction, drs_overlay_fraction) for one BGR frame."""
    p = p or ShotParams()
    h, w = frame.shape[:2]
    roi = frame[: int(h * (1 - p.scorebug_frac))]
    small = cv2.resize(roi, (320, max(1, int(320 * roi.shape[0] / max(1, roi.shape[1])))))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    grass = float(((H >= 33) & (H <= 75) & (S >= 50) & (V >= 60)).mean())
    tan = ((H >= 8) & (H <= 26) & (S >= 25) & (S <= 140) & (V >= 120)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(tan, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    pitch = max([st[i, cv2.CC_STAT_AREA] for i in range(1, n)] or [0]) / float(tan.size)
    left = frame[int(h * 0.12): int(h * 0.85), : max(1, int(w * 0.2))]
    lh = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
    red = float((((lh[..., 0] < 8) | (lh[..., 0] > 172)) & (lh[..., 1] > 170) & (lh[..., 2] > 110)).mean())
    return grass, pitch, red


def duplicate_fraction(frames):
    """Fraction of consecutive frame pairs that are (nearly) identical.  Live play ~0-0.2, frozen 1.0,
    slow-motion >= 0.5."""
    if len(frames) < 2:
        return 0.0
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
         for f in frames]
    d = [float(np.mean(np.abs(a - b))) for a, b in zip(g, g[1:])]
    return sum(x < 0.35 for x in d) / len(d)


def is_live_pitch_view(grass, pitch, red, dup, p: ShotParams = None):
    p = p or ShotParams()
    return grass >= p.grass_min and pitch >= p.pitch_min and red < p.overlay_red_min and dup < p.dup_max


def scan_live_segments(video_path, t0, t1, p: ShotParams = None):
    """Scan [t0, t1] sequentially and return live bowler-end shots as
    ``[{'start', 'end', 'samples', 'peak_pitch'}]``.  Returns ``(segments, info)``; ``info['scanned']`` is
    False when the video could not be read (callers must then fall back, never crash)."""
    p = p or ShotParams()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], {'scanned': False, 'reason': 'cannot_open'}
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps != fps or fps <= 1e-3 or fps > 240:
            fps = 25.0
        t0 = max(0.0, float(t0))
        stride = max(1, int(round(p.step_seconds * fps)))
        i0 = int(t0 * fps)
        # position at/before i0 (decode forward to the exact frame: avoids keyframe-seek drift)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
        i = i0
        end_i = int(float(t1) * fps)
        live = []                                     # (timestamp, pitch)
        pending = None                                # frames collected for the current sample
        n_samples = 0
        need = min(3, stride - 1)                     # extra consecutive frames used for the duplicate test
        while i <= end_i:
            ok, fr = cap.read()
            if not ok:
                break
            k = (i - i0) % stride
            if k == 0:
                pending = [fr]
            elif pending is not None and k <= need:
                pending.append(fr)
            if pending is not None and k == need:
                g, pt, red = frame_features(pending[0], p)
                dup = duplicate_fraction(pending)
                n_samples += 1
                if is_live_pitch_view(g, pt, red, dup, p):
                    live.append(((i - need) / fps, pt))
                pending = None
            i += 1
    finally:
        cap.release()
    segs = []
    for ts, pt in live:
        if segs and ts - segs[-1]['end'] <= p.merge_gap:
            s = segs[-1]
            s['end'] = ts; s['samples'] += 1; s['peak_pitch'] = max(s['peak_pitch'], pt)
        else:
            segs.append({'start': ts, 'end': ts, 'samples': 1, 'peak_pitch': pt})
    for s in segs:
        s['end'] += p.step_seconds                      # a sample represents one step of footage
    segs = [s for s in segs if s['end'] - s['start'] >= p.min_len]
    return segs, {'scanned': True, 'samples': n_samples}


def _overlaps(a0, a1, b0, b1, pad=0.0):
    return min(a1, b1 + pad) - max(a0, b0 - pad) > 0


def pick_delivery_segment(segments, replay_segments=(), drs_episodes=(), hi=None, p: ShotParams = None, mode='group'):
    """Choose the live shot that is THE wicket delivery.

    Between the previous scoreboard state and the wicket there is exactly one new delivery, but replays of
    the previous ball can sit before it and replays of this ball after it.  Replays that the replay
    detector knows about (text / pHash-repeat / slow-mo / return-to-primary) and DRS episodes are removed;
    of what remains, shots closer than ``cluster_gap`` form one group.  We take the LAST group (the wicket
    ball is the last ball before the scoreboard changed) and, inside it, its FIRST shot (live play precedes
    any un-flagged normal-speed replay of the same ball)."""
    p = p or ShotParams()
    cands = []
    for s in segments:
        if hi is not None and s['start'] > hi:
            continue
        if any(_overlaps(s['start'], s['end'], r['start'], r['end'], 0.5) for r in replay_segments):
            continue
        if any(e.get('start') is not None and e.get('end') is not None and
               _overlaps(s['start'], s['end'], e['start'], e['end']) for e in drs_episodes):
            continue
        cands.append(s)
    if not cands:
        return None
    cands.sort(key=lambda s: s['start'])
    if mode == 'last':                      # approximate localisation (no usable lower bound): nearest shot before the event
        return cands[-1]
    groups = [[cands[0]]]
    for s in cands[1:]:
        if s['start'] - groups[-1][-1]['end'] > p.cluster_gap:
            groups.append([s])
        else:
            groups[-1].append(s)
    return groups[-1][0]
