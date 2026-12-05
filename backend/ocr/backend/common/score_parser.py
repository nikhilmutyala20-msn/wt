"""Score parsing for many broadcaster layouts.

Supported:  140/4  140-4  4/140  4-140  ("IND 140/4")  and
vertically separated layouts (INDIA / 140 / 4 / 15.3), plus labelled layouts
(RUNS 140 WKTS 4, "W 4", "140 FOR 4").  Decimal numbers (142.8) never match.

parse_score() keeps the old (runs, wickets) tuple API.  parse_score_ex() returns a
ScoreReading that records how the reading was obtained and whether the
orientation is ambiguous (both numbers <= 10).
"""
import re
from dataclasses import dataclass

_SLASH = re.compile(r'(?<![\d.])(\d{1,4})\s*[/\-\u2013\u2014|\u00a6]\s*(\d{1,4})(?![\d.])')
_FOR_SCORE = re.compile(r'(?<![\d.])(\d{1,4})\s+FOR\s+(\d{1,2})(?![\d.])')
_LABEL_W = re.compile(r'\b(?:WKTS?|WICKETS?|W)\s*[:=]?\s*(\d{1,2})\b')
_LABEL_R = re.compile(r'\b(?:RUNS?|R)\s*[:=]?\s*(\d{1,4})\b')
_INT = re.compile(r'^\d{1,4}$')
_OVER = re.compile(r'^\d{1,3}\.\d$')
_CLOCK = re.compile(r'\d{1,2}\s*:\s*\d{2}')
_STATS_CTX = re.compile(r'\b(KM/?H|KPH|MPH|BOWLER|BATTER|BATSMAN|STRIKE\s*RATE|S/?R|ECON|ECONOMY|AVG|AVERAGE|AGE)\b')
_DATE = re.compile(r'\b\d{1,2}\s*[/\-]\s*\d{1,2}\s*[/\-]\s*\d{2,4}\b')
_BOWLER_4PART = re.compile(r'(?<![\d.])\d{1,2}(?:\.\d)?\s*[/\-]\s*\d{1,2}\s*[/\-]\s*\d{1,3}\s*[/\-]\s*\d{1,2}(?![\d.])')
_OVERS_RATIO = re.compile(r'\b\d{1,2}\s*/\s*(?:20|50)\s*(?:OVERS?|OV)\b')


@dataclass(frozen=True)
class ScoreReading:
    runs: int
    wickets: int
    source: str            # 'slash' | 'vertical' | 'labelled'
    ambiguous: bool = False
    alt: tuple | None = None   # (runs, wickets) if orientation is ambiguous


def _orient(a, b):
    """(a,b) -> reading or None.  wickets can never exceed 10."""
    if a <= 10 < b:
        return ScoreReading(b, a, 'slash')          # wickets/runs
    if b <= 10 < a:
        return ScoreReading(a, b, 'slash')          # runs/wickets
    if a <= 10 and b <= 10:
        return ScoreReading(a, b, 'slash', True, (b, a))
    return None


def _mask_noise(s):
    s = _DATE.sub(' ', s)
    s = _CLOCK.sub(' ', s)
    s = _BOWLER_4PART.sub(' ', s)
    s = _OVERS_RATIO.sub(' ', s)
    return s


def parse_scores(text: str, max_wickets: int = 10):
    """All plausible score readings in *text* (order of appearance)."""
    s = _mask_noise((text or '').upper())
    if _STATS_CTX.search(s) and not re.search(r'\b(OVERS?|OV|WKTS?|CRR|RRR|TARGET|TRAIL|LEAD)\b', s):
        # a stats panel (bowler figures, speed gun) -- not a scoreboard reading
        return []
    out = []
    for m in _SLASH.finditer(s):
        r = _orient(int(m.group(1)), int(m.group(2)))
        if r and r.wickets <= max_wickets:
            out.append(r)
    if out:
        return out
    for m in _FOR_SCORE.finditer(s):
        runs, wkts = int(m.group(1)), int(m.group(2))
        if wkts <= max_wickets:
            out.append(ScoreReading(runs, wkts, 'slash'))
    if out:
        return out
    # labelled: RUNS 140 ... WKTS 4
    mw, mr = _LABEL_W.search(s), _LABEL_R.search(s)
    if mw and mr and int(mw.group(1)) <= max_wickets:
        return [ScoreReading(int(mr.group(1)), int(mw.group(1)), 'labelled')]
    return out


def parse_score(text: str):
    r = parse_scores(text)
    return (r[0].runs, r[0].wickets) if r else None


def parse_vertical(lines, max_wickets: int = 10, max_over: int = 250):
    """Vertical layout: a run of OCR *lines* in reading order containing
    ... <runs> <wickets> <over.ball> ...   Returns (ScoreReading, (over, ball)) or None.

    Requires the over.ball token to anchor the sequence, so stray numbers
    (jerseys, ads) do not become scores.
    """
    toks = [str(t).strip().upper() for t in lines]
    for i, t in enumerate(toks):
        if not _OVER.match(t.replace(',', '.')):
            continue
        ov, bl = t.replace(',', '.').split('.')
        ov, bl = int(ov), int(bl)
        if bl > 6 or ov > max_over:
            continue
        # look immediately before the over token: runs then wickets (or wickets then runs)
        if i >= 2 and _INT.match(toks[i - 1]) and _INT.match(toks[i - 2]):
            a, b = int(toks[i - 2]), int(toks[i - 1])
            if b <= max_wickets and (a > b or a <= 10):
                return ScoreReading(a, b, 'vertical', a <= 10 and b <= 10, (b, a) if (a <= 10 and b <= 10) else None), (ov, bl)
            if a <= max_wickets < b:
                return ScoreReading(b, a, 'vertical'), (ov, bl)
        # over token first, then runs / wickets after it
        if i + 2 < len(toks) and _INT.match(toks[i + 1]) and _INT.match(toks[i + 2]):
            a, b = int(toks[i + 1]), int(toks[i + 2])
            if b <= max_wickets and a > b:
                return ScoreReading(a, b, 'vertical'), (ov, bl)
    return None
