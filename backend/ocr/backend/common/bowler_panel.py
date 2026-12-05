"""Bowler-figures panel suppression.

Many broadcast scorebugs show the current bowler as ``W-R (O.B)`` -- wickets-runs and
overs bowled, e.g. ``0-7 (0.4)`` or ``2-26 (2.4)``.  That text is *structurally identical*
to a team score + over.ball, so without special handling the pipeline locks onto the bowler
panel as "the scoreboard" (seen on real clips: team 16-0 @ 2.4 was replaced by bowler 0-7 @ 0.4,
team 128-5 @ 15.1 by bowler 0-18 @ 2.1).
"""
import re

_PAIR = re.compile(r'^\s*(\d{1,2})\s*[-\u2013\u2014/]\s*(\d{1,3})\s*$')
_PAREN_OVER_BOX = re.compile(r'^\s*(?:[\(\[\{]\s*(\d{1,2})\s*[.,]\s*(\d)\s*[\)\]\}]?|(\d{1,2})\s*[.,]\s*(\d)\s*[\)\]\}])\s*$')
_FIG_INLINE = re.compile(r'(?<![\d.])(\d{1,2})\s*[-\u2013\u2014/]\s*(\d{1,3})\s*[\(\[\{]\s*(\d{1,2})\s*[.,]\s*(\d)\s*[\)\]\}]?')
_FIG_4PART = re.compile(r'(?<![\d.])\d{1,2}(?:\.\d)?\s*[-/]\s*\d{1,2}\s*[-/]\s*\d{1,3}\s*[-/]\s*\d{1,2}(?![\d.])')
_THIS_OVER = re.compile(r'TH[I1L]?S\s*[O0]VE[RN]|THE?S\s*[O0]VE[RN]|T[HO0]E?S\s*[O0]VE[RN]', re.I)


def _rect(b):
    if b and isinstance(b[0], (list, tuple)):
        xs = [p[0] for p in b]; ys = [p[1] for p in b]
        return min(xs), min(ys), max(xs), max(ys)
    return tuple(b)


def _over_ok(over, ball, max_bowler_overs):
    return over <= max_bowler_overs and ball <= 6


def split_bowler_figures(obs, max_bowler_overs=10):
    """obs: list of OCRObservation.  Returns (kept_obs, bowler_obs)."""
    rects = [_rect(o.bbox) for o in obs]
    texts = [str(o.text) for o in obs]
    drop = set()
    label_indices = [i for i, t in enumerate(texts) if _THIS_OVER.search(t) or t.strip().upper() in ('THS', 'THES', 'TOES')]
    has_label = bool(label_indices)

    # (1) standalone "(O.B)" box + W-R companion to its left on the same row
    for i, t in enumerate(texts):
        if _FIG_4PART.search(t):
            drop.add(i)
            continue
        m = _PAREN_OVER_BOX.match(t)
        if not m:
            continue
        over, ball = int(m.group(1) or m.group(3)), int(m.group(2) or m.group(4))
        if not _over_ok(over, ball, max_bowler_overs):
            continue
        r = rects[i]; h = max(r[3] - r[1], 1)
        best, bgap = None, None
        for j, tj in enumerate(texts):
            if j == i or j in drop:
                continue
            pm = _PAIR.match(tj)
            if not pm or int(pm.group(1)) > 10:
                continue
            rj = rects[j]
            if abs((rj[1] + rj[3]) / 2 - (r[1] + r[3]) / 2) > 0.7 * max(h, rj[3] - rj[1]):
                continue
            gap = r[0] - rj[2]
            if -h <= gap <= 8 * h and (bgap is None or gap < bgap):
                best, bgap = j, gap
        bracketed = t.strip()[:1] in '([{' or t.strip()[-1:] in ')]}'
        if best is not None:
            drop.update((i, best))
        elif bracketed and has_label:
            drop.add(i)                      # corroborated by a THIS OVER label

    # (1b) When "(O.B)" was missed by OCR on the bowler panel, a W-R pair (first number <= 10)
    # sitting to the right of another score pair on the same scorebug band (or near a THIS OVER label)
    # is still bowler figures.
    pair_indices = [i for i, t in enumerate(texts) if i not in drop and _PAIR.match(t)]
    if len(pair_indices) >= 2:
        pair_indices.sort(key=lambda idx: rects[idx][0])
        left_i = pair_indices[0]
        rl = rects[left_i]; hl = max(rl[3] - rl[1], 1)
        for right_i in pair_indices[1:]:
            rr = rects[right_i]
            pm = _PAIR.match(texts[right_i])
            if pm and int(pm.group(1)) <= 10 and (rr[0] - rl[2]) >= 3 * hl and abs((rr[1] + rr[3]) / 2 - (rl[1] + rl[3]) / 2) <= 2.0 * hl:
                drop.add(right_i)
    elif len(pair_indices) == 1 and has_label:
        idx = pair_indices[0]
        pm = _PAIR.match(texts[idx])
        r = rects[idx]; h = max(r[3] - r[1], 1)
        if pm and int(pm.group(1)) <= 10:
            for li in label_indices:
                rl = rects[li]
                if abs(r[0] - rl[0]) <= 12 * h and abs((r[1] + r[3]) / 2 - (rl[1] + rl[3]) / 2) <= 2.5 * h and r[0] >= rl[0] - h:
                    drop.add(idx)
                    break

    # (2) inline "0-7 (0.4)" inside one box
    kept, bowler = [], []
    for i, o in enumerate(obs):
        if i in drop:
            bowler.append(o); continue
        t = texts[i]
        m = _FIG_INLINE.search(t)
        if m and int(m.group(1)) <= 10 and _over_ok(int(m.group(3)), int(m.group(4)), max_bowler_overs):
            rest = (t[:m.start()] + ' ' + t[m.end():]).strip()
            if len(rest) >= 3:
                r = rects[i]; n = max(len(t), 1)
                x0, x1 = r[0], r[2]
                if m.start() == 0:
                    x0 = r[0] + (r[2] - r[0]) * m.end() / n
                elif m.end() >= len(t.rstrip()):
                    x1 = r[0] + (r[2] - r[0]) * m.start() / n
                kept.append(type(o)(rest, o.confidence, [[x0, r[1]], [x1, r[1]], [x1, r[3]], [x0, r[3]]], o.timestamp))
            else:
                bowler.append(o)
            continue
        kept.append(o)
    return kept, bowler
