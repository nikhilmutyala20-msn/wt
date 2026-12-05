"""Context-aware OCR digit repair.

NEVER an unconditional substitution.  A repair is attempted only when the raw
reading is *implausible* with respect to the current primary state, and it is
accepted only if exactly ONE single-digit substitution (from a confusion
table) yields a plausible reading.  Ambiguity => no repair.
"""
_PAIRS = {
    '8': ('3', '0', '6', '9'), '3': ('8',), '5': ('6',), '6': ('5', '8', '0'),
    '1': ('7', '4', '9'), '7': ('1',), '0': ('8', '6'),
    '4': ('1', '9'), '9': ('4', '8', '1'),      # 1<->4 / 4<->9 / 1<->9 are common on small scorebug digits
}
LETTER_TO_DIGIT = {'O': '0', 'D': '0', 'Q': '0', 'I': '1', 'L': '1', 'S': '5', 'B': '8', 'Z': '2'}


def normalise_numeric_token(tok: str):
    """Letter->digit mapping *only* inside tokens that are already mostly digits
    (e.g. '1O5' -> '105').  Words such as 'INDIA' are untouched."""
    t = tok.strip().upper()
    digits = sum(c.isdigit() for c in t)
    seps = sum(c in './-:' for c in t)
    letters = [c for c in t if c.isalpha()]
    if not letters or digits < 2 or digits < 0.6 * (len(t) - seps):
        return tok
    if any(c not in LETTER_TO_DIGIT for c in letters):
        return tok
    return ''.join(LETTER_TO_DIGIT.get(c, c) for c in t)


def _variants(n: int):
    s = str(n)
    for i, ch in enumerate(s):
        for alt in _PAIRS.get(ch, ()):
            v = s[:i] + alt + s[i + 1:]
            if i == 0 and len(s) > 1 and v[0] == '0':
                continue
            yield int(v)


def plausible(prev, runs, wickets, over, ball, max_rpb=7, max_gap_balls=60):
    """Is (runs,wickets,over.ball) a plausible forward continuation of *prev*?"""
    if prev is None:
        return True
    pidx = prev.over * 6 + prev.ball
    idx = over * 6 + ball
    d = idx - pidx
    if d < 0 or d > max_gap_balls:
        return False
    if wickets < prev.wickets or wickets > prev.wickets + 1 + d // 6:
        return False
    if runs < prev.runs or runs - prev.runs > max(8, max_rpb * (d + 1)):
        return False
    return True


def try_repair(prev, runs, wickets, over, ball):
    """Return (runs, wickets, over, ball, note) or None.

    Only when the raw reading is not plausible and exactly one single-digit
    confusion repair (in exactly one field) is plausible."""
    if prev is None or plausible(prev, runs, wickets, over, ball):
        return None
    cands = set()
    # a field is only a repair candidate if it is the *culprit*: restoring the previous
    # state's value for that field makes the reading plausible
    culprit = {
        'runs': plausible(prev, prev.runs, wickets, over, ball),
        'wickets': plausible(prev, runs, prev.wickets, over, ball),
        'over': (plausible(prev, runs, wickets, prev.over, ball)
                 or plausible(prev, runs, wickets, prev.over + 1, ball)
                 or (over > 20 and plausible(prev, runs, wickets, 10 + (over % 10), ball))),
        'ball': any(plausible(prev, runs, wickets, over, b) for b in range(0, 7)),
    }
    if culprit['runs']:
        for r in _variants(runs):
            if plausible(prev, r, wickets, over, ball):
                cands.add((r, wickets, over, ball, 'runs'))
    if culprit['wickets']:
        for w in _variants(wickets):
            if w <= 10 and plausible(prev, runs, w, over, ball):
                cands.add((runs, w, over, ball, 'wickets'))
    if culprit['over']:
        for o in _variants(over):
            if plausible(prev, runs, wickets, o, ball):
                cands.add((runs, wickets, o, ball, 'over'))
    if culprit['ball']:
        for b in _variants(ball):
            if 0 <= b <= 6 and plausible(prev, runs, wickets, over, b):
                cands.add((runs, wickets, over, b, 'ball'))
    if len(cands) == 1:
        return next(iter(cands))
    return None
