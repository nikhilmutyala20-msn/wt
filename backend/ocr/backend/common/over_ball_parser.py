"""Strict over.ball parsing.  "15.3" is over 15, ball 3 -- never the decimal 15.3.

Ball 0 is accepted only in the ``N.0`` form that many broadcasters show at an
over boundary (``16.0`` == 15 complete overs) and for the innings start (``0.0``).
Balls 7-9 are always rejected (``15.7`` is impossible; ``142.8`` is a speed).
"""
import re

_TOKEN = re.compile(r'(?<![\d.])(\d{1,3})\s*[.,]\s*(\d)(?![\d])')
_SPEED_CTX = re.compile(r'\b(KM/?H|KPH|MPH|KMPH|SPEED|MPS)\b')


def parse_over_ball(text: str, max_over: int = 250):
    s = (text or '').strip().replace(',', '.')
    m = re.fullmatch(r'(\d{1,3})\s*\.\s*(\d)', s)
    if not m:
        return None
    over, ball = int(m.group(1)), int(m.group(2))
    return _validate(over, ball, max_over)


def _validate(over, ball, max_over):
    if ball > 6 or over > max_over:
        return None
    return over, ball


def find_over_balls(text: str, max_over: int = 250):
    """All valid over.ball tokens in *text*; tokens followed by a speed unit are skipped."""
    up = (text or '').upper()
    out = []
    for m in _TOKEN.finditer(up):
        tail = up[m.end():m.end() + 6]
        head = up[max(0, m.start() - 8):m.start()]
        if _SPEED_CTX.search(tail) or _SPEED_CTX.search(head):
            continue
        r = _validate(int(m.group(1)), int(m.group(2)), max_over)
        if r:
            out.append(r)
    return out


def ball_index(over: int, ball: int) -> int:
    """Legal balls bowled.  (16,0) == (15,6) == 96: over-boundary representation safe."""
    return over * 6 + ball


def index_to_delivery(idx: int):
    """Ball index -> (over, ball) of the *delivery just bowled* (1-based ball)."""
    if idx <= 0:
        return 0, 0
    return (idx - 1) // 6, (idx - 1) % 6 + 1


def format_delivery(idx: int) -> str:
    o, b = index_to_delivery(idx)
    return f'{o}.{b}'
