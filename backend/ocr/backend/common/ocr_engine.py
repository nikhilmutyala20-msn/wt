"""EasyOCR wrapper: global (rediscovery) scans + cached ROI reads + scorebug sub-panel enhancement."""
from collections import Counter
from dataclasses import dataclass
from typing import List
import os
import re
import time
import cv2
import numpy as np
from .config import Config
from .delivery_shot import frame_features
from .over_ball_parser import parse_over_ball
from .score_parser import parse_score

if 'LD_LIBRARY_PATH' in os.environ:
    _clean_parts = [p for p in os.environ['LD_LIBRARY_PATH'].split(':') if p and '/cv2/' not in p and os.path.isdir(p)]
    if _clean_parts:
        os.environ['LD_LIBRARY_PATH'] = ':'.join(_clean_parts)
    else:
        os.environ.pop('LD_LIBRARY_PATH', None)


@dataclass
class OCRObservation:
    text: str
    confidence: float
    bbox: list                       # [[x,y]x4] in FULL-FRAME pixel coordinates
    timestamp: float


def detect_yellow_score_box(frame):
    """Detect a contiguous yellow/gold scorebug sub-panel (over.ball above runs-wickets) in the bottom band."""
    if frame is None or frame.ndim != 3:
        return None
    h, w = frame.shape[:2]
    y0, y1 = int(round(h * 0.878)), int(round(h * 0.946))
    if y1 <= y0 + 6 or w < 100:
        return None
    bar = frame[y0:y1, :]
    hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    ymask = ((hsv[..., 0] >= 16) & (hsv[..., 0] <= 28) & (hsv[..., 1] >= 80) & (hsv[..., 2] >= 140))
    col_yellow = ymask.mean(axis=0)
    valid_cols = (col_yellow >= 0.25).astype(np.uint8)
    valid_cols[:int(w * 0.15)] = 0
    valid_cols[int(w * 0.85):] = 0
    valid_cols = cv2.morphologyEx(valid_cols.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8)).flatten()
    runs, cur = [], None
    for x in range(w):
        if valid_cols[x]:
            cur = [x, x] if cur is None else [cur[0], x]
        elif cur is not None:
            runs.append(cur); cur = None
    if cur is not None:
        runs.append(cur)
    runs = [r for r in runs if int(w * 0.05) <= (r[1] - r[0] + 1) <= int(w * 0.20)]
    if not runs:
        return None
    return (int(runs[0][0]), int(y0), int(runs[0][1] + 1), int(y1))


def detect_scorebug_team(frame, box):
    """Infer batting team (IND vs WI) from the royal-blue vs maroon team panel immediately left of the yellow score box."""
    if frame is None or box is None or frame.ndim != 3:
        return None
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    lx0, lx1 = int(w * 0.15), max(int(w * 0.16), x0 - 4)
    if lx1 <= lx0 + 4 or y1 <= y0 + 4:
        return None
    left_bar = frame[y0:y1, lx0:lx1]
    if left_bar.size == 0:
        return None
    lb, lg, lr = left_bar.mean(axis=(0, 1))
    if (lb - lr) > 25:
        return 'IND'
    if (lr - lb) > 18:
        return 'WI'
    rx0, rx1 = int(w * 0.65), int(w * 0.86)
    if rx1 > rx0 + 4:
        right_bar = frame[y0:y1, rx0:rx1]
        if right_bar.size > 0:
            rb, rg, rr = right_bar.mean(axis=(0, 1))
            if (lb - lr) > 15 and (rr - rb) > 15:
                return 'IND'
            if (lr - lb) > 12 and (rb - rr) > 15:
                return 'WI'
    return None


_ZERO_PAT = re.compile(r'^(?:0|O|Q|D|6\)|0\)|\(0\)|@)$', re.I)
_SCORE_CHAR_MAP = str.maketrans({'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'l': '1', 'S': '5', 'B': '8', 'Z': '2'})


def _parse_ob_token(text: str, is_hd: bool = True, max_over: int = 50):
    raw = re.sub(r'\s*[Pp]+\s*$', '', (text or '').strip()).strip()
    if _ZERO_PAT.fullmatch(raw):
        return (0, 0), True
    t = raw.strip('|():;_ ').translate(_SCORE_CHAR_MAP)
    if t == '0':
        return (0, 0), True
    ob = parse_over_ball(t)
    if ob is not None:
        o_val, b_val = ob
        if o_val > max_over and (o_val // 10) in (4, 7, 9) and 10 + (o_val % 10) <= max_over:
            o_val = 10 + (o_val % 10)
        if o_val <= max_over:
            return (o_val, b_val), True
        return None, False
    if re.fullmatch(r'0[0-6]', t):
        return (0, int(t[1])), False
    if is_hd and re.fullmatch(r'\d{1,2}', t) and 1 <= int(t) <= max_over:
        return (int(t), 0), False
    m = re.match(r'^(\d{1,2})(\d)$', t)
    if m:
        o_val, b_val = int(m.group(1)), int(m.group(2))
        if o_val > max_over and (o_val // 10) in (4, 7, 9) and 10 + (o_val % 10) <= max_over:
            o_val = 10 + (o_val % 10)
        if 1 <= o_val <= max_over and b_val <= 6:
            return (o_val, b_val), False
    return None, False


def _parse_yellow_score_line(ln: str):
    sc = parse_score(ln)
    if sc is not None:
        return sc
    norm = re.sub(r'[|_]+', '', (ln or '').strip()).translate(_SCORE_CHAR_MAP)
    return parse_score(norm)


def read_yellow_score_box(frame, box, timestamp: float, line_reader=None, allow_color_team: bool = True, max_over: int = 50) -> List[OCRObservation]:
    """Extract over.ball and runs-wickets from a detected yellow/gold scorebug panel."""
    x0, y0, x1, y1 = box
    h, w = frame.shape[:2]
    cx0 = max(0, x0 - 2)
    crop = frame[y0:y1, cx0:x1]
    if crop.size == 0:
        return []
    is_hd = crop.shape[0] >= 35
    ob_votes = Counter()
    sc_votes = Counter()
    explicit_dot_obs = set()

    if line_reader is None:
        try:
            import pytesseract
            def line_reader(img_gray):
                return pytesseract.image_to_string(img_gray, config='--psm 6').strip().splitlines()
        except Exception:
            return []

    def _eval_img(img, pad_val):
        pad = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=pad_val)
        lines = [str(l).strip() for l in (line_reader(pad) or []) if str(l).strip()]
        if not lines:
            return
        found_ob = False
        for idx_line, ln in enumerate(lines):
            if not found_ob and idx_line <= max(1, len(lines) - 2):
                ob, has_dot = _parse_ob_token(ln, is_hd=is_hd, max_over=max_over)
                if ob is not None:
                    ob_votes[ob] += (3 if has_dot else 1)
                    if has_dot and ob[1] > 0:
                        explicit_dot_obs.add(ob)
                    found_ob = True
                    continue
            sc = _parse_yellow_score_line(ln)
            if sc is not None and idx_line >= 1:
                sc_votes[sc] += 1

    scaled = {}
    for fx in (4.0, 5.5):
        big = cv2.resize(crop, None, fx=fx, fy=4.0, interpolation=cv2.INTER_CUBIC)
        r_ch = big[..., 2]
        scaled[fx] = (big, r_ch)
        _eval_img(r_ch, int(np.percentile(r_ch, 85)))

    need_more = not (
        is_hd and ob_votes and sc_votes
        and len(ob_votes) == 1 and len(sc_votes) == 1
    )
    if need_more:
        for fx in (4.0, 5.5):
            big, r_ch = scaled[fx]
            gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
            _, otsu = cv2.threshold(r_ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            _eval_img(gray, int(np.percentile(gray, 85)))
            _eval_img(otsu, 255)

    # Fold truncated whole-over votes (o, 0) into explicit decimal (o, b>0) when both appear
    for o_dot, b_dot in list(explicit_dot_obs):
        if (o_dot, 0) in ob_votes:
            ob_votes[(o_dot, b_dot)] += ob_votes.pop((o_dot, 0), 0)

    # Merge dropped-leading-digit suffix votes (e.g. '6-0' into '16-0')
    if len(sc_votes) > 1:
        keys = list(sc_votes.keys())
        for r_short, w_short in keys:
            for r_full, w_full in keys:
                if (r_short, w_short) != (r_full, w_full) and w_short == w_full and r_short < r_full:
                    if str(r_full).endswith(str(r_short)):
                        sc_votes[(r_full, w_full)] += sc_votes.pop((r_short, w_short), 0)
                        break

    team = detect_scorebug_team(frame, box) if allow_color_team else None
    out = []
    if ob_votes:
        best_ob = max(ob_votes.items(), key=lambda kv: (kv[1], kv[0][0], 1 if kv[0][1] > 0 else 0))[0]
        ob_text = f"{team} {best_ob[0]}.{best_ob[1]}" if team else f"{best_ob[0]}.{best_ob[1]}"
        out.append(OCRObservation(ob_text, 0.92,
                                  [[float(x0), float(y0)], [float(x1), float(y0)],
                                   [float(x1), float(y1)], [float(x0), float(y1)]],
                                  timestamp))
    if sc_votes:
        best_sc = max(sc_votes.items(), key=lambda kv: (kv[1], kv[0][0], -kv[0][1]))[0]
        out.append(OCRObservation(f"{best_sc[0]}-{best_sc[1]}", 0.92,
                                  [[float(x0), float(y0)], [float(x1), float(y0)],
                                   [float(x1), float(y1)], [float(x0), float(y1)]],
                                  timestamp))
    return out


def _filter_replaced_yellow_obs(obs_list: List[OCRObservation], box, sub_obs: List[OCRObservation]) -> List[OCRObservation]:
    """When the dedicated yellow-box reader produced a full reading (over.ball + score), drop lower-res general-OCR boxes inside it."""
    if not sub_obs or len(sub_obs) < 2 or box is None:
        return list(sub_obs) + list(obs_list)
    bx0, by0, bx1, by1 = box
    kept = []
    for o in obs_list:
        xs = [p[0] for p in o.bbox]
        ys = [p[1] for p in o.bbox]
        cx = (min(xs) + max(xs)) * 0.5
        cy = (min(ys) + max(ys)) * 0.5
        if (bx0 - 4) <= cx <= (bx1 + 4) and (by0 - 4) <= cy <= (by1 + 4):
            continue
        kept.append(o)
    return list(sub_obs) + kept


_filter_Replaced_yellow_obs = _filter_replaced_yellow_obs


def _has_valid_candidate(obs_list, frame_size):
    if not obs_list:
        return False
    from .scoreboard_parser import build_candidates
    return any(c.valid and c.score_value >= 0.55 for c in build_candidates(obs_list, frame_size))


def _ocr_has_non_ind_wi_team(obs_list, frame_size=(1280, 720)):
    if not obs_list:
        return False
    from .scoreboard_parser import build_candidates
    for c in build_candidates(obs_list, frame_size):
        if c.valid and c.team and c.team not in ('IND', 'WI') and len(c.team) >= 3:
            return True
    return False


class _TesseractFallbackReader:
    def readtext(self, img, detail=1, paragraph=False):
        import pytesseract
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        thresh = cv2.threshold(gray, 175, 255, cv2.THRESH_BINARY_INV)[1]
        psm = '--psm 11' if gray.shape[0] > 180 else '--psm 6'
        out = []
        for variant, cfg_str in ((thresh, psm), (255 - gray, '--psm 6')):
            d = pytesseract.image_to_data(variant, output_type=pytesseract.Output.DICT, config=cfg_str)
            lines = {}
            for i, txt in enumerate(d['text']):
                txt = (txt or '').strip().rstrip('.')
                conf = float(d['conf'][i]) if str(d['conf'][i]) != '-1' else 0.0
                if not txt or conf < 25:
                    continue
                x, y, w, h = d['left'][i], d['top'][i], d['width'][i], d['height'][i]
                m_km = re.match(r'^(?:km/?|kmh)([A-Z]{2,4})$', txt)
                if m_km:
                    txt = m_km.group(1)
                    x = int(x + w * 0.55)
                    w = int(w * 0.45)
                key = (d['block_num'][i], d['par_num'][i], d['line_num'][i]) if cfg_str == '--psm 6' else (y // 24,)
                lines.setdefault(key, []).append((x, y, x + w, y + h, txt, max(0.60, conf / 100.0)))
            for words in lines.values():
                words.sort(key=lambda w: w[0])
                clusters = [[words[0]]]
                for w in words[1:]:
                    if 0 <= (w[0] - clusters[-1][-1][2]) < 16 and abs(((w[1]+w[3]) - (clusters[-1][-1][1]+clusters[-1][-1][3])) * 0.5) < 24:
                        clusters[-1].append(w)
                    else:
                        clusters.append([w])
                for cl in clusters:
                    x0 = min(w[0] for w in cl); y0 = min(w[1] for w in cl)
                    x1 = max(w[2] for w in cl); y1 = max(w[3] for w in cl)
                    text = ' '.join(w[4] for w in cl)
                    conf = sum(w[5] for w in cl) / len(cl)
                    bbox = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                    out.append((bbox, text, conf))
            if any('/' in t for _, t, _ in out) and any('.' in t for _, t, _ in out):
                break
        return out


class OCREngine:
    def __init__(self, gpu=True, cfg: Config | None = None, require_gpu: bool | None = None):
        self.cfg = cfg or Config()
        self.requested_gpu = bool(gpu)
        self.require_gpu = self.cfg.require_gpu if require_gpu is None else bool(require_gpu)
        self.gpu = False
        self.device_name = 'CPU'
        self.gpu_memory_gb = None
        try:
            import torch
            if torch.cuda.is_available() and gpu:
                self.gpu = True
                self.device_name = torch.cuda.get_device_name(0)
                self.gpu_memory_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        except Exception:
            self.gpu = False
        if self.requested_gpu and self.require_gpu and not self.gpu:
            raise RuntimeError('GPU was required but CUDA is unavailable. Refusing silent CPU fallback. Verify the Colab runtime is GPU-backed and PyTorch has CUDA support.')
        try:
            import easyocr
            self.reader = easyocr.Reader(['en'], gpu=self.gpu, verbose=False)
        except ImportError as e:
            try:
                import pytesseract
                self.reader = _TesseractFallbackReader()
                self.device_name = 'CPU-Tesseract'
            except ImportError:
                raise RuntimeError("EasyOCR is not installed. Run: pip install -r requirements.txt") from e
        self.calls_global = 0; self.calls_roi = 0; self.cache_hits = 0
        self.time_global = 0.0; self.time_roi = 0.0
        self._roi_cache = None
        self._yellow_cache = None
        self._allow_color_team = True

    def _roi_unchanged(self, small, c_small):
        diff = np.abs(small - c_small)
        if float(np.mean(diff)) >= self.cfg.ocr_cache_diff:
            return False
        blocks8 = diff.reshape(3, 8, 12, 8).mean(axis=(1, 3))
        if float(blocks8.max()) >= self.cfg.ocr_cache_block_diff:
            return False
        blocks4 = diff.reshape(6, 4, 24, 4).mean(axis=(1, 3))
        return float(blocks4.max()) < (self.cfg.ocr_cache_block_diff * 1.35)

    def _run(self, img, ox, oy, scale, ts, min_conf):
        out = []
        for bbox, text, conf in self.reader.readtext(img, detail=1, paragraph=False):
            text = (text or '').strip()
            if not text or float(conf) < min_conf:
                continue
            pts = [[float(p[0]) / scale + ox, float(p[1]) / scale + oy] for p in bbox]
            out.append(OCRObservation(str(text), float(conf), pts, ts))
        return out

    def _subpanel_obs(self, frame, ts, roi=None, existing_obs=None):
        box = detect_yellow_score_box(frame)
        if box is None:
            return None, []
        if roi is not None:
            rx0, ry0, rx1, ry1 = roi
            bx0, by0, bx1, by1 = box
            if min(rx1, bx1) <= max(rx0, bx0) or min(ry1, by1) <= max(ry0, by0):
                return box, []
        if self._yellow_cache is not None:
            cbox = self._yellow_cache[0]
            if abs(box[0] - cbox[0]) <= 6 and abs(box[2] - cbox[2]) <= 6 and abs(box[1] - cbox[1]) <= 4:
                box = cbox
        bx0, by0, bx1, by1 = box
        pad_y = max(2, int((by1 - by0) * 0.08))
        pad_x = max(4, int((bx1 - bx0) * 0.07))
        icrop = frame[by0 + pad_y:by1 - pad_y, bx0 + pad_x:bx1 - pad_x, 2]
        ysmall = None
        if icrop.size > 0:
            ysmall = cv2.resize(icrop, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
            if self._yellow_cache is not None and self._yellow_cache[0] == box:
                ydiff = np.abs(ysmall - self._yellow_cache[1])
                if float(np.mean(ydiff)) < 4.8 and float(ydiff.reshape(6, 4, 8, 4).mean(axis=(1, 3)).max()) < 14.0:
                    return box, [OCRObservation(o.text, o.confidence, o.bbox, ts) for o in self._yellow_cache[2]]

        def _easy_lines(img_gray):
            bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR) if img_gray.ndim == 2 else img_gray
            res = self.reader.readtext(bgr, detail=1, paragraph=False)
            items = []
            for bbox, text, conf in res:
                if float(conf) < self.cfg.min_ocr_confidence or not str(text).strip():
                    continue
                ys = [p[1] for p in bbox]; xs = [p[0] for p in bbox]
                items.append(((min(ys) + max(ys)) * 0.5, min(xs), max(ys) - min(ys), str(text).strip()))
            if not items:
                return []
            items.sort(key=lambda it: it[0])
            rows = [[items[0]]]
            for it in items[1:]:
                prev_cy = sum(x[0] for x in rows[-1]) / len(rows[-1])
                prev_h = max(sum(x[2] for x in rows[-1]) / len(rows[-1]), 10.0)
                if abs(it[0] - prev_cy) <= 0.55 * prev_h:
                    rows[-1].append(it)
                else:
                    rows.append([it])
            return [' '.join(x[3] for x in sorted(r, key=lambda z: z[1])) for r in rows]

        sub_obs = []
        try:
            import pytesseract
            if existing_obs and _ocr_has_non_ind_wi_team(existing_obs):
                self._allow_color_team = False
            pyt_obs = read_yellow_score_box(frame, box, ts, allow_color_team=self._allow_color_team)
            if len(pyt_obs) == 2:
                sub_obs = pyt_obs
        except Exception:
            pass
        if len(sub_obs) < 2:
            easy_obs = read_yellow_score_box(frame, box, ts, line_reader=_easy_lines, allow_color_team=self._allow_color_team)
            if len(easy_obs) >= len(sub_obs):
                sub_obs = easy_obs
        if ysmall is not None and len(sub_obs) == 2:
            self._yellow_cache = (box, ysmall, sub_obs)
        return box, sub_obs

    def _drs_banner_obs(self, frame, ts):
        if frame is None or frame.ndim != 3:
            return []
        _, _, red = frame_features(frame)
        if red < 0.004:
            return []
        h, w = frame.shape[:2]
        dy0, dy1, dx1 = int(h * 0.15), int(h * 0.85), int(w * 0.25)
        crop = frame[dy0:dy1, 0:dx1]
        if crop.size == 0:
            return []
        return self._run(crop, 0, dy0, 1.0, ts, self.cfg.min_ocr_confidence)

    def _scan_bands_fallback(self, frame, timestamp: float) -> List[OCRObservation]:
        h, w = frame.shape[:2]
        bands = [
            (0, int(h * 0.78), w, h),
            (0, 0, w, int(h * 0.22)),
        ]
        for bx0, by0, bx1, by1 in bands:
            crop = frame[by0:by1, bx0:bx1]
            if crop.size == 0:
                continue
            ch = crop.shape[0]
            scale = min(3.0, max(1.5, 160.0 / max(ch, 1)))
            up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
            inv = cv2.cvtColor(255 - g, cv2.COLOR_GRAY2BGR)
            for variant in (up, self.enhance(up), inv):
                obs = self._run(variant, bx0, by0, scale, timestamp, self.cfg.min_ocr_confidence)
                if _has_valid_candidate(obs, (w, h)):
                    return obs
        return []

    def read_global(self, frame, timestamp: float) -> List[OCRObservation]:
        t = time.perf_counter()
        h, w = frame.shape[:2]
        scale = min(1.0, self.cfg.global_scan_max_width / float(w))
        img = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
        out = self._run(img, 0, 0, scale, timestamp, self.cfg.min_ocr_confidence)
        box, sub_obs = self._subpanel_obs(frame, timestamp, existing_obs=out)
        out = _filter_replaced_yellow_obs(out, box, sub_obs)
        if not _has_valid_candidate(out, (w, h)):
            band_obs = self._scan_bands_fallback(frame, timestamp)
            if band_obs:
                out.extend(band_obs)
        out.extend(self._drs_banner_obs(frame, timestamp))
        self.calls_global += 1; self.time_global += time.perf_counter() - t
        return out

    def read_roi(self, frame, roi, timestamp: float) -> List[OCRObservation]:
        x0, y0, x1, y1 = roi
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return []
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (96, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._roi_cache is not None and self._roi_cache[0] == tuple(roi):
            if self._roi_unchanged(small, self._roi_cache[1]):
                self.cache_hits += 1
                return [OCRObservation(o.text, o.confidence, o.bbox, timestamp) for o in self._roi_cache[2]]
        t = time.perf_counter()
        ch, cw = crop.shape[:2]
        scale = 1.0
        if ch < self.cfg.roi_upscale_min_height:
            scale = min(4.0, self.cfg.roi_upscale_min_height / max(ch, 1))
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        out = self._run(crop, x0, y0, scale, timestamp, self.cfg.min_ocr_confidence)
        box, sub_obs = self._subpanel_obs(frame, timestamp, roi=roi, existing_obs=out)
        out = _filter_replaced_yellow_obs(out, box, sub_obs)
        out.extend(self._drs_banner_obs(frame, timestamp))
        self.calls_roi += 1; self.time_roi += time.perf_counter() - t
        self._roi_cache = (tuple(roi), small, out)
        return out

    @staticmethod
    def enhance(crop):
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(2, 4)).apply(g)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    def read_roi_enhanced(self, frame, roi, timestamp: float) -> List[OCRObservation]:
        x0, y0, x1, y1 = roi
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return []
        t = time.perf_counter()
        scale = min(4.0, max(2.0, self.cfg.roi_upscale_min_height / max(y1 - y0, 1)))
        base = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        clahe = self.enhance(base)
        gray = cv2.cvtColor(clahe, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
        sharp_gray = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)
        sharp = cv2.cvtColor(sharp_gray, cv2.COLOR_GRAY2BGR)
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 31, 9)
        binary = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        r_ch = cv2.cvtColor(base[..., 2], cv2.COLOR_GRAY2BGR)
        inv = cv2.cvtColor(255 - gray, cv2.COLOR_GRAY2BGR)
        inv_binary = cv2.cvtColor(255 - cv2.cvtColor(binary, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        variants = [base, clahe, sharp, binary, inv_binary, r_ch, inv]
        merged = []
        def rect(o):
            xs = [q[0] for q in o.bbox]; ys = [q[1] for q in o.bbox]
            return min(xs), min(ys), max(xs), max(ys)
        def iou(a, b):
            ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
            ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter <= 0: return 0.0
            ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
            return inter / ua
        frame_size = (frame.shape[1], frame.shape[0])
        variants_run = 0
        for variant in variants:
            variants_run += 1
            for obs in self._run(variant, x0, y0, scale, timestamp, self.cfg.min_ocr_confidence):
                r = rect(obs)
                match = None
                for i, prev in enumerate(merged):
                    if prev.text.strip().upper() == obs.text.strip().upper() and iou(r, rect(prev)) > 0.35:
                        match = i; break
                if match is None: merged.append(obs)
                elif obs.confidence > merged[match].confidence: merged[match] = obs
            if _has_valid_candidate(merged, frame_size):
                break
        box, sub_obs = self._subpanel_obs(frame, timestamp, roi=roi, existing_obs=merged)
        merged = _filter_replaced_yellow_obs(merged, box, sub_obs)
        merged.extend(self._drs_banner_obs(frame, timestamp))
        self.calls_roi += variants_run
        self.calls_enhanced = getattr(self, 'calls_enhanced', 0) + 1
        self.time_roi += time.perf_counter() - t
        return merged

    read = read_global

    def stats(self):
        return {'device': self.device_name, 'gpu': self.gpu, 'calls_global': self.calls_global,
                'calls_roi': self.calls_roi, 'calls_enhanced': getattr(self, 'calls_enhanced', 0),
                'cache_hits': self.cache_hits,
                'time_global_s': round(self.time_global, 3), 'time_roi_s': round(self.time_roi, 3)}
