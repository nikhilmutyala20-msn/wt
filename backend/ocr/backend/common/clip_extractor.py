"""Final wicket-clip extraction and validation.

V8.1 deliberately keeps V7 event detection/chronology intact and changes only
how a confirmed event is turned into a final MP4.  A wide evidence window is
NOT itself a clip.  The extractor first chooses a primary-play anchor, avoids
known replay/DRS-review segments where possible, and then applies short
adaptive padding.
"""
import os
import shutil
import subprocess
import cv2
from .over_ball_parser import ball_index, format_delivery


def _clean_env():
    """Return environment without OpenCV's trailing-colon/NFS LD_LIBRARY_PATH pollution."""
    env = dict(os.environ)
    ld = env.get('LD_LIBRARY_PATH', '')
    if ld:
        parts = [p for p in ld.split(':') if p and '/cv2/' not in p and os.path.isdir(p)]
        if parts:
            env['LD_LIBRARY_PATH'] = ':'.join(parts)
        else:
            env.pop('LD_LIBRARY_PATH', None)
    return env


def _ffmpeg():
    return shutil.which('ffmpeg')


def probe_duration(path):
    if not os.path.exists(path):
        return None
    cap = cv2.VideoCapture(path)
    try:
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            if fps > 0 and n > 0:
                return float(n / fps)
    finally:
        cap.release()
    fp = shutil.which('ffprobe')
    if fp:
        try:
            out = subprocess.run([fp, '-v', 'error', '-show_entries', 'format=duration', '-of',
                                  'default=nw=1:nk=1', path], capture_output=True, text=True,
                                 timeout=15, stdin=subprocess.DEVNULL, env=_clean_env())
            return float(out.stdout.strip())
        except Exception:
            pass
    return None


def extract_clip(video_path, start, end, output_path):
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    start = max(0.0, float(start)); dur = max(0.0, float(end) - start)
    ff = _ffmpeg()
    if ff and dur > 0:
        cmd = [ff, '-nostdin', '-y', '-loglevel', 'error', '-ss', f'{start:.3f}', '-i', video_path, '-t', f'{dur:.3f}',
               '-map', '0:v:0', '-map', '0:a:0?', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
               '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-movflags', '+faststart', output_path]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                               stdin=subprocess.DEVNULL, env=_clean_env())
            if r.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                return {'path': output_path, 'backend': 'ffmpeg', 'start': start, 'end': start + dur}
        except Exception:
            pass
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {video_path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    n = 0
    while cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 <= start + dur:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame); n += 1
    cap.release(); writer.release()
    return {'path': output_path, 'backend': 'cv2_mp4v_no_audio', 'start': start, 'end': start + dur, 'frames': n}


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def _replay_fraction(start, end, replay_segments):
    total = max(end - start, 1e-6)
    overlap = sum(_overlap(s['start'], s['end'], start, end) for s in replay_segments)
    return overlap / total


def choose_primary_anchor(event, timeline_spans=None, replay_segments=None, out_hits=None,
                          drs_episode=None, cfg=None):
    """Choose the timestamp around which the final clip should be centred."""
    cfg = cfg or type('Cfg', (), {'clip_anchor_offset_from_transition': 2.5})()
    ws = float(event.delivery_window_start or event.timestamp or 0.0)
    we = float(event.delivery_window_end or event.timestamp or ws)
    replay_segments = replay_segments or []
    out_hits = out_hits or []
    timeline_spans = timeline_spans or []
    candidates = []

    def add(t, reason, score):
        if t is None:
            return
        t = float(t)
        if t < ws - 8 or t > we + 12:
            return
        penalty = _replay_fraction(t - 1.5, t + 1.5, replay_segments)
        candidates.append((score - 3.0 * penalty, t, reason, penalty))

    for h in out_hits:
        if h.get('in_replay'):
            continue
        t = h.get('timestamp')
        if t is None:
            continue
        if ws - 2 <= t <= we + 5:
            add(t, 'non_replay_out_text', 10.0 - min(3.0, abs(we - t) * 0.15))

    want = {getattr(event, 'delivery', None)}
    for s in timeline_spans:
        if s.get('innings') != event.innings:
            continue
        if s.get('delivery') in want and s.get('last_seen') is not None:
            add(float(s['last_seen']) - cfg.clip_anchor_offset_from_transition,
                'matching_primary_delivery_span', 8.5)

    if drs_episode and drs_episode.get('start') is not None:
        review_start = float(drs_episode['start'])
        if ws - 2 <= review_start <= we + 45:
            add(min(we, review_start - 2.0), 'before_drs_review', 7.5)

    add(we - cfg.clip_anchor_offset_from_transition, 'scoreboard_transition_backoff', 6.0)

    if not candidates:
        return max(ws, we - cfg.clip_anchor_offset_from_transition), 'scoreboard_transition_backoff', 0.0
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, anchor, reason, rep = candidates[0]
    return anchor, reason, rep


def build_clip_window(anchor, duration, cfg=None):
    cfg = cfg or type('Cfg', (), {'preroll_seconds': 5.0, 'postroll_seconds': 6.0,
                                  'min_clip_seconds': 10.0, 'max_clip_seconds': 15.0})()
    pre = float(cfg.preroll_seconds)
    post = float(cfg.postroll_seconds)
    total = pre + post
    if total < cfg.min_clip_seconds:
        post += cfg.min_clip_seconds - total
    elif total > cfg.max_clip_seconds:
        post = max(1.0, cfg.max_clip_seconds - pre)
    cs = max(0.0, float(anchor) - pre)
    ce = min(float(duration), float(anchor) + post)
    if ce - cs < cfg.min_clip_seconds and duration >= cfg.min_clip_seconds:
        if cs <= 0:
            ce = min(duration, cfg.min_clip_seconds)
        elif ce >= duration:
            cs = max(0.0, duration - cfg.min_clip_seconds)
    return cs, ce


def validate_clip(clip, event, replay_segments, timeline_spans, tol=1.5, video_duration=None):
    checks, reasons = {}, []
    path = clip.get('path') if clip else None
    checks['file_exists'] = bool(path and os.path.exists(path) and os.path.getsize(path) > 0)
    dur = probe_duration(path) if checks['file_exists'] else None
    checks['opens'] = bool(dur and dur > 0)
    checks['duration'] = dur
    if not (checks['file_exists'] and checks['opens']):
        return {'status': 'INVALID', 'checks': checks, 'reasons': ['file missing / unreadable / zero duration']}
    cs, ce = clip['start'], clip['end']
    ws, we = event.delivery_window_start, event.delivery_window_end
    expected = ce - cs
    checks['duration_matches_request'] = abs(dur - expected) <= max(tol, 0.1 * expected) or \
        (video_duration is not None and ce >= video_duration - 0.5 and dur <= expected + tol)
    checks['clip_duration_seconds'] = round(expected, 3)
    checks['window_inside_clip'] = bool(ws is not None and we is not None and cs <= we + 1e-6 and ws <= ce + 1e-6)
    checks['delivery_window_overlaps_clip'] = checks['window_inside_clip']
    lo, hi = cs - 2, ce + 2
    sup = [s for s in timeline_spans if s['innings'] == event.innings and
           s['last_seen'] >= lo and s['first_seen'] <= hi]
    checks['timeline_support_innings'] = bool(sup)
    want = {event.delivery, f'{event.over_before}.{event.ball_before}', f'{event.over_after}.{event.ball_after}'}
    if event.over_before is not None and event.ball_before is not None:
        idx_b = ball_index(int(event.over_before), int(event.ball_before))
        want.add(format_delivery(idx_b))
        if idx_b > 0:
            want.add(format_delivery(idx_b - 1))
    checks['timeline_support_over_ball'] = any(s['delivery'] in want for s in sup)
    segs = [s for s in replay_segments if s['end'] >= cs and s['start'] <= ce]
    rep_in_clip = sum(_overlap(s['start'], s['end'], cs, ce) for s in segs)
    checks['replay_fraction_of_clip'] = round(rep_in_clip / max(expected, 1e-6), 3)
    checks['not_replay_only'] = checks['replay_fraction_of_clip'] < 0.75
    if not checks['duration_matches_request']:
        reasons.append('clip duration differs from requested range')
    if not checks['timeline_support_innings']:
        reasons.append('no primary-timeline observation of this innings inside the clip')
    elif not checks['timeline_support_over_ball']:
        reasons.append('event over.ball not observed on the primary timeline inside the clip')
    if not checks['not_replay_only']:
        reasons.append('clip overlaps replay segments heavily')
    if (event.evidence or {}).get('window_quality') == 'WIDE':
        reasons.append('original delivery evidence window is WIDE; clip anchor is a short localisation, not proof of exact ball timing')
    if event.status != 'CONFIRMED':
        reasons.append(f'event status is {event.status}')
    status = 'VERIFIED' if not reasons else 'UNRESOLVED'
    return {'status': status, 'checks': checks, 'reasons': reasons}
