"""Turn raw OCR boxes into scoreboard *candidates* using cricket semantics.

A number is never a scoreboard merely because it is a number.  Candidates are
scored on several independent signals (runs/wkts, valid over.ball, team, cricket
keywords, internal coherence) and false-scoreboard classes (speed gun, player
stats, clock, dates, jersey numbers) are rejected with an explicit reason.
"""
import re
from dataclasses import dataclass, field
from .score_parser import parse_scores, parse_vertical
from .over_ball_parser import find_over_balls, ball_index
from .team_parser import parse_team, extract_scorebug_team
from .ocr_repair import normalise_numeric_token
from .bowler_panel import split_bowler_figures

KEYWORDS = ('OVERS', 'OVER', 'OV', 'WKTS', 'WKT', 'WICKETS', 'WICKET', 'RUNS', 'TARGET', 'CRR', 'RRR', 'RR',
            'NEED', 'REQ', 'TRAIL', 'TRAILS', 'LEAD', 'LEADS', 'DLS', 'INNINGS', 'PARTNERSHIP',
            'TOSS', 'BOUNDARIES', 'FOURS', 'SIXES', 'RATE', 'WIN')
_KW_RE = {k: re.compile(rf'(?<![A-Z]){k}(?![A-Z])') for k in KEYWORDS}
_FORBIDDEN = re.compile(r'(?<![A-Z])(KM/?H|KPH|MPH|KMPH|SPEED|SPONSOR|ADVERT|BOWLER|BATTER|BATSMAN|'
                        r'STRIKE\s*RATE|ECON|ECONOMY|CAREER|AVERAGE|PLAYER)(?![A-Z])')
_SPEED_BOX = re.compile(r'\b(?:KM/?H|KPH|MPH|KMPH)\b|\d\s*(?:KM/?H|KPH|MPH)\b')
_SPEED_PREFIX = re.compile(r'^\s*\d{2,3}\s*[.,]\s*\d\s*(?:KM/?H?|KPH|MPH|KMPH)\s*/?', re.I)   # unit REQUIRED: '15.3' is never stripped
_CLOCK = re.compile(r'\d{1,2}\s*:\s*\d{2}')
_PP_DOTLESS = re.compile(r'(?<![\d.])([0-5])([0-6])\s*P(?![A-Z])')
_PP_WHOLE_ZERO = re.compile(r'(?<![\d.])0\s*P(?![A-Z])')
_CRR_RE = re.compile(r'(?:CURRENT\s+RUN\s+RATE|CRR)\s*[:=]?\s*(\d{1,2}\.\d{1,2})\b')
_TO_WIN_BALLS_RE = re.compile(r'(?:TO\s+WIN|NEED|NEEDS)\s+\d{1,3}\s+FROM\s+(\d{1,3})(?!\s*OVERS)\b')


@dataclass
class ScoreboardCandidate:
    score: tuple | None
    over_ball: tuple | None
    team: str | None
    text: str
    confidence: float                      # mean OCR confidence of the cluster
    bbox: list                             # [x0, y0, x1, y1] full-frame pixels
    score_value: float                     # overall cricket-semantics score
    wicket_confidence: float = 0.0
    over_ball_confidence: float = 0.0
    team_evidence: float = 0.0
    spatial_stability: float = 0.0
    temporal_stability: float = 0.0
    last_seen: float | None = None
    candidate_score: float = 0.0
    score_confidence: float = 0.0
    keywords: list = field(default_factory=list)
    layout: str | None = None
    score_alt: tuple | None = None         # alternative orientation when ambiguous
    reject_reason: str | None = None
    n_boxes: int = 1

    @property
    def key(self):
        return (self.score, self.over_ball, self.team)

    @property
    def valid(self):
        return self.score is not None and self.over_ball is not None and self.reject_reason is None


# ---------------------------------------------------------------- geometry
def box_rect(b):
    """4-point polygon or [x0,y0,x1,y1] -> (x0,y0,x1,y1)."""
    if b and isinstance(b[0], (list, tuple)):
        xs = [p[0] for p in b]; ys = [p[1] for p in b]
        return min(xs), min(ys), max(xs), max(ys)
    return tuple(b)


def _cluster(obs, frame_w, frame_h):
    rects = [box_rect(o.bbox) for o in obs]
    parent = list(range(len(obs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    for i in range(len(obs)):
        for j in range(i + 1, len(obs)):
            a, b = rects[i], rects[j]
            ha, hb = max(a[3] - a[1], 1), max(b[3] - b[1], 1)
            hh = max(min(ha, hb), 0.5 * max(ha, hb))
            gx = max(0, b[0] - a[2], a[0] - b[2])
            gy = max(0, b[1] - a[3], a[1] - b[3])
            if gx <= 6 * hh + 0.05 * (frame_w or 0) and gy <= 1.6 * hh:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(obs)):
        groups.setdefault(find(i), []).append(i)
    return [[(obs[i], rects[i]) for i in g] for g in groups.values()]


def _reading_order(items):
    """Sort boxes into rows (by vertical centre) then left->right."""
    items = sorted(items, key=lambda t: (t[1][1] + t[1][3]) / 2)
    rows, cur, cur_c = [], [], None
    for it in items:
        c = (it[1][1] + it[1][3]) / 2
        h = max(it[1][3] - it[1][1], 1)
        if cur and abs(c - cur_c) <= 0.6 * h:
            cur.append(it)
        else:
            if cur: rows.append(cur)
            cur, cur_c = [it], c
    if cur: rows.append(cur)
    return [sorted(r, key=lambda t: t[1][0]) for r in rows]


# ------------------------------------------------------------------ scoring
def _sane(runs, wickets, ob):
    """Cheap cricket sanity: cannot have scored absurdly more than balls allow."""
    if wickets > 10:
        return False
    if ob is None:
        return True
    idx = ball_index(*ob)
    return runs <= 8 * idx + 15


def _recover_dotless_over_ball(group, sc, upper, frame_h=0):
    """Recover over.ball when a 1px decimal point was dropped by OCR or whole over is shown without .0."""
    if sc is None:
        return None
    runs, wickets = sc
    if _PP_WHOLE_ZERO.search(upper):
        if _sane(runs, wickets, (0, 0)):
            return (0, 0)
    # (1) Powerplay marker e.g. '24 P', '03 P', '34 P'
    m = _PP_DOTLESS.search(upper)
    if m:
        ob = (int(m.group(1)), int(m.group(2)))
        if _sane(runs, wickets, ob):
            return ob
    # (2) Vertically aligned box directly above/below the score box in the same narrow column
    score_rects = [r for o, r in group if parse_scores(normalise_numeric_token(o.text).upper())]
    for sr in score_rects:
        sh = max(sr[3] - sr[1], 10)
        for o, r in group:
            if r is sr:
                continue
            if abs(r[0] - sr[0]) <= 1.2 * sh and r[2] <= sr[2] + 1.5 * sh and 0.3 * sh <= abs((r[1] + r[3]) / 2 - (sr[1] + sr[3]) / 2) <= 2.4 * sh:
                tok = re.sub(r'\s*[Pp]+\s*$', '', str(o.text).strip())
                if tok == '0' and _sane(runs, wickets, (0, 0)):
                    return (0, 0)
                if re.fullmatch(r'0[0-6]', tok):
                    ob = (0, int(tok[1]))
                    if _sane(runs, wickets, ob):
                        return ob
                if frame_h >= 500 and re.fullmatch(r'\d{1,2}', tok) and 1 <= int(tok) <= 250:
                    ob = (int(tok), 0)
                    if _sane(runs, wickets, ob):
                        return ob
                dm = re.match(r'^(\d{1,2})(\d)$', tok)
                if dm and int(dm.group(2)) <= 6 and int(dm.group(1)) <= 50:
                    ob = (int(dm.group(1)), int(dm.group(2)))
                    if _sane(runs, wickets, ob):
                        return ob
    # (3) Banner math: CURRENT RUN RATE <crr> or TO WIN <req> FROM <balls>
    cm = _CRR_RE.search(upper)
    if cm and runs > 0:
        crr = float(cm.group(1))
        if crr > 0.5:
            idx = int(round(runs * 6.0 / crr))
            if 1 <= idx <= 300 and abs(runs * 6.0 / idx - crr) <= 0.08:
                ob = (idx // 6, idx % 6)
                if _sane(runs, wickets, ob):
                    return ob
    wm = _TO_WIN_BALLS_RE.search(upper)
    if wm:
        rem = int(wm.group(1))
        if 1 <= rem < 120:
            idx = 120 - rem
            ob = (idx // 6, idx % 6)
            if _sane(runs, wickets, ob):
                return ob
    return None


def build_candidates(observations, frame_size=None, min_conf=0.0, drop_bowler_figures=True, max_bowler_overs=10):
    """observations: list of OCRObservation.  frame_size: (w, h) or None."""
    fw, fh = frame_size or (0, 0)
    obs = [o for o in observations if o.confidence >= min_conf and str(o.text).strip()]
    bowler_boxes = []
    if drop_bowler_figures:
        obs, bowler_boxes = split_bowler_figures(obs, max_bowler_overs)
    speed_only, cleaned = [], []
    for o in obs:
        t = str(o.text)
        m = _SPEED_PREFIX.match(t)
        if m or _SPEED_BOX.search(t.upper()):
            rest = t[m.end():].strip() if m else ''
            if m and len(rest) >= 3:
                r = box_rect(o.bbox)
                frac = m.end() / max(len(t), 1)
                nb = [r[0] + (r[2] - r[0]) * frac, r[1], r[2], r[3]]
                o = type(o)(rest, o.confidence, [[nb[0], nb[1]], [nb[2], nb[1]], [nb[2], nb[3]], [nb[0], nb[3]]],
                            o.timestamp)
                cleaned.append(o)
            else:
                speed_only.append(o)
        else:
            cleaned.append(o)
    obs = cleaned
    out = []
    for group in _cluster(obs, fw, fh):
        rows = _reading_order(group)
        line_texts = []
        for row in rows:
            line_texts.append(' '.join(normalise_numeric_token(o.text) for o, _ in row))
        flat_tokens = [normalise_numeric_token(o.text) for row in rows for o, _ in row]
        text = ' '.join(line_texts)
        upper = text.upper()
        avg = sum(o.confidence for o, _ in group) / len(group)

        reject = None
        if _FORBIDDEN.search(upper) and not any(_KW_RE[k].search(upper) for k in ('OVERS', 'WKTS', 'CRR', 'RRR', 'TARGET')):
            reject = 'stats_or_speed_panel'

        scores = parse_scores(upper) if not reject else []
        overs = find_over_balls(upper)
        layout = 'slash' if scores else None
        ob = None
        sc = None
        alt = None
        if scores:
            sc_r = scores[0]
            if len(scores) > 1:
                sc_r = max(scores, key=lambda r: (r.runs, -r.wickets))
            sc = (sc_r.runs, sc_r.wickets)
            alt = sc_r.alt
            layout = sc_r.source
            if overs:
                ob = overs[0]
            else:
                ob = _recover_dotless_over_ball(group, sc, upper, frame_h=fh)
        elif not reject:
            v = parse_vertical(flat_tokens)
            if v:
                sc_r, ob = v
                sc = (sc_r.runs, sc_r.wickets); alt = sc_r.alt; layout = 'vertical'
            elif overs:
                ob = overs[0]

        # Prefer team token directly attached to the score/over box over status banner mentions
        direct_team = None
        for o, _ in group:
            ot = normalise_numeric_token(o.text).upper()
            if find_over_balls(ot) or parse_scores(ot):
                dt = parse_team(ot)
                if dt:
                    direct_team = dt
                    break
        team = direct_team or parse_team(upper)
        if team is None and sc is not None and ob is not None:
            adj = [o.text for o, _ in group if parse_scores(normalise_numeric_token(o.text).upper()) or find_over_balls(normalise_numeric_token(o.text).upper())]
            team = extract_scorebug_team(adj or flat_tokens)
        kws = [k for k in KEYWORDS if _KW_RE[k].search(upper)]

        if not reject and sc and _CLOCK.search(upper) and ob is None and not kws:
            reject = 'clock_or_timestamp'
        if not reject and sc and not _sane(sc[0], sc[1], ob):
            reject = 'implausible_score_for_overs'
        if not reject and sc and ob is None and not (team or kws):
            reject = 'score_without_cricket_context'
        if not reject and ob and sc is None and not (team or kws):
            reject = 'over_without_score_or_context'

        def participates(o):
            t = normalise_numeric_token(o.text).upper()
            if parse_scores(t) or find_over_balls(t) or parse_team(t) or any(_KW_RE[k].search(t) for k in KEYWORDS):
                return True
            return layout == 'vertical' and bool(re.fullmatch(r'\d{1,4}(\.\d)?', t.strip()))
        parts = [(o, r) for o, r in group if participates(o)] or group
        rects = [r for _, r in parts]
        bbox = [min(r[0] for r in rects), min(r[1] for r in rects),
                max(r[2] for r in rects), max(r[3] for r in rects)]

        def conf_of(substr):
            cs = [o.confidence for o, _ in group if substr and substr in str(o.text)]
            return sum(cs) / len(cs) if cs else avg
        score_conf = conf_of(str(sc[0])) if sc else 0.0
        ob_conf = conf_of(f'{ob[0]}.{ob[1]}') if ob else 0.0
        wk_conf = conf_of(str(sc[1])) if sc else 0.0
        feats = 0.0
        if sc: feats += 0.30
        if ob: feats += 0.25
        if sc and ob: feats += 0.15
        if team: feats += 0.10
        feats += min(0.15, 0.05 * len(kws))
        if len(group) >= 2: feats += 0.05
        score_value = min(1.0, 0.7 * feats + 0.3 * avg)
        if reject:
            score_value *= 0.3
        out.append(ScoreboardCandidate(
            sc, ob, team, text, avg, bbox, score_value,
            wicket_confidence=(wk_conf if sc else 0.0),
            over_ball_confidence=ob_conf, team_evidence=(0.9 if team else 0.0),
            candidate_score=score_value, score_confidence=score_conf,
            keywords=kws, layout=layout, score_alt=alt, reject_reason=reject, n_boxes=len(group)))
    for o in speed_only:
        r = box_rect(o.bbox)
        out.append(ScoreboardCandidate(None, None, None, str(o.text), o.confidence, list(r), 0.0,
                                       reject_reason='speed_gun_panel', candidate_score=0.0))
    for o in bowler_boxes:
        r = box_rect(o.bbox)
        out.append(ScoreboardCandidate(None, None, None, str(o.text), o.confidence, list(r), 0.0,
                                       reject_reason='bowler_figures_panel', candidate_score=0.0))
    return sorted(out, key=lambda c: c.candidate_score, reverse=True)
