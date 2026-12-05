"""Authoritative DRS state machine (the only one).

States: NO_REVIEW, REVIEW_CANDIDATE, REVIEW_PENDING, CONFIRMED_OUT,
        CONFIRMED_NOT_OUT, OVERTURNED, UNRESOLVED
"""
import re

STATES = {'NO_REVIEW', 'REVIEW_CANDIDATE', 'REVIEW_PENDING', 'CONFIRMED_OUT',
          'CONFIRMED_NOT_OUT', 'OVERTURNED', 'UNRESOLVED'}
TERMINAL = {'CONFIRMED_OUT', 'CONFIRMED_NOT_OUT', 'OVERTURNED', 'UNRESOLVED'}

_COUNTER = re.compile(r'\bREVIEWS?\s+(?:REMAINING|REMAINS|LEFT|AVAILABLE|USED)\b|'
                      r'\b(?:REMAINING|LEFT|AVAILABLE)\s+REVIEWS?\b|'
                      r'\bREVIEWS\s*[:=]?\s*\d\b|\bREVIEW\s*[:=]\s*\d\b|\b\d\s+REVIEWS\b|\bREVIEWS\b')
_REVIEW = re.compile(r'\b(?:DRS(?:\s+REVIEW)?|REVIEW(?:\s+(?:TAKEN|IN\s+PROGRESS|REQUESTED|BY|UNDERWAY|FOR))?|'
                     r'DECISION\s+REVIEW|UMPIRE\s+REVIEW|REFERRAL|REFERRED|TV\s+UMPIRE|THIRD\s+UMPIRE|CHECKING|'
                     r'ULTRA\s*EDGE|BALL\s+TRACKING|FAIR\s+CATCH|DECISION\s+PENDING)\b')
_NOT_OUT = re.compile(r'\bNOT[\s\-]OUT\b')
_OUT = re.compile(r'(?<![A-Z])OUT(?![A-Z])')
_OVERTURN = re.compile(r'\b(?:OVERTURNED|OVER[\s\-]?RULED|DECISION\s+(?:CHANGED|REVERSED)|REVERSED)\b')
_UMP_CALL = re.compile(r"\bUMPIRE'?S?\s+CALL\b|\bUMPIRES\s+CALL\b")
_UPHELD = re.compile(r'\b(?:DECISION\s+(?:UPHELD|STANDS)|STAY\s+WITH\s+(?:YOUR\s+)?ORIGINAL\s+DECISION)\b')
_ORIG = re.compile(r"\b(?:ORIGINAL|ON[\s\-]?FIELD|UMPIRE'?S?|SOFT)\s+(?:DECISION|SIGNAL)\s*[:\-]?\s*(NOT[\s\-]OUT|OUT)\b")

_OUT_MISREAD = re.compile(r'(?<![A-Z0-9])[0Q]UT(?![A-Z0-9])')


def normalise(text):
    t = re.sub(r'\s+', ' ', re.sub(r"[^A-Z0-9' /:\-]", ' ', (text or '').upper())).strip()
    return _OUT_MISREAD.sub('OUT', t)


def extract_signals(text):
    t = normalise(text)
    if not t:
        return {}
    orig = _ORIG.search(t)
    t_wo_counter = _COUNTER.sub(' ', t)
    sig = {
        'review': bool(_REVIEW.search(t_wo_counter)),
        'counter_only': bool(_COUNTER.search(t)) and not _REVIEW.search(t_wo_counter),
        'overturned': bool(_OVERTURN.search(t)),
        'umpires_call': bool(_UMP_CALL.search(t)),
        'upheld': bool(_UPHELD.search(t)),
        'original': None if not orig else ('NOT_OUT' if 'NOT' in orig.group(1) else 'OUT'),
    }
    t_dec = _ORIG.sub(' ', t_wo_counter)
    sig['not_out'] = bool(_NOT_OUT.search(t_dec))
    sig['out'] = bool(_OUT.search(_NOT_OUT.sub(' ', t_dec)))
    return sig


class DRSEngine:
    STATES = STATES
    def __init__(self, pending_timeout=45.0, candidate_timeout=30.0):
        self.state = 'NO_REVIEW'
        self.events = []
        self.episodes = []
        self._ep = None
        self.pending_timeout = pending_timeout
        self.candidate_timeout = candidate_timeout
        self.original = None
        self._review_seen = False

    def _set(self, new, ts, text):
        if new == self.state:
            return
        self.events.append({'timestamp': ts, 'from': self.state, 'to': new, 'text': text})
        if self._ep is not None:
            self._ep['timeline'].append({'timestamp': ts, 'from': self.state, 'to': new, 'text': text})
            self._ep['state'] = new
            self._ep['end'] = ts
        self.state = new

    def _open(self, ts, target_idx=None):
        self._ep = {'episode_id': len(self.episodes) + 1, 'start': ts, 'end': ts, 'state': self.state,
                    'timeline': [], 'target_idx': target_idx, 'original_decision': None,
                    'decision_changed': False, 'wicket_confirmed': None}
        self.episodes.append(self._ep)

    def tick(self, ts):
        if self._ep is None:
            return self.state
        if self.state == 'REVIEW_PENDING' and ts - self._ep['end'] > self.pending_timeout:
            self._finish_unresolved(ts, 'review_pending_timeout')
        elif self.state == 'REVIEW_CANDIDATE' and ts - self._ep['start'] > self.candidate_timeout:
            self._drop_candidate(ts)
        return self.state

    def _drop_candidate(self, ts):
        self.events.append({'timestamp': ts, 'from': 'REVIEW_CANDIDATE', 'to': 'NO_REVIEW', 'text': 'out_without_review'})
        if self._ep in self.episodes:
            self.episodes.remove(self._ep)
        self._ep = None; self.state = 'NO_REVIEW'; self.original = None; self._review_seen = False

    def _finish_unresolved(self, ts, why):
        self._set('UNRESOLVED', ts, why)
        self._close(ts)

    def _close(self, ts):
        if self._ep is not None:
            ep = self._ep
            ep['end'] = ts
            ep['wicket_confirmed'] = True if ep['state'] == 'CONFIRMED_OUT' else (
                False if ep['state'] in ('OVERTURNED', 'CONFIRMED_NOT_OUT') else None)
            self._ep = None

    def observe(self, text: str, timestamp=None, target_idx=None):
        ts = timestamp
        sig = extract_signals(text)
        if ts is not None:
            self.tick(ts)
        if not sig:
            return self.state
        raw = normalise(text)

        if sig.get('counter_only') and not (sig['out'] or sig['not_out'] or sig['overturned'] or sig['upheld']):
            return self.state

        if self.state in TERMINAL:
            if sig['out'] or sig['review'] or sig['overturned']:
                if self._ep is None:
                    self.state = 'NO_REVIEW'; self.original = None; self._review_seen = False
                else:
                    return self.state
            else:
                return self.state

        if sig.get('original'):
            self.original = sig['original']

        if self.state == 'NO_REVIEW':
            if sig['review']:
                self._open(ts, target_idx); self._review_seen = True
                self._set('REVIEW_PENDING', ts, raw)
                if self._ep: self._ep['original_decision'] = self.original
            elif sig['out']:
                self.original = self.original or 'OUT'
                self._open(ts, target_idx)
                self._set('REVIEW_CANDIDATE', ts, raw)
                self._ep['original_decision'] = 'OUT'
            return self.state

        if self.state == 'REVIEW_CANDIDATE':
            if sig['review']:
                self._review_seen = True
                self._set('REVIEW_PENDING', ts, raw)
            elif sig['upheld']:
                self._review_seen = True
                self._set('CONFIRMED_OUT', ts, raw + ' | decision upheld keeps OUT')
                self._close(ts)
            elif sig['not_out'] or sig['overturned']:
                self._set('UNRESOLVED', ts, raw + ' | reversal_without_review_evidence')
                self._close(ts)
            return self.state

        if self.state == 'REVIEW_PENDING':
            orig = self.original or (self._ep or {}).get('original_decision')
            if sig['umpires_call'] or sig['upheld']:
                tag = "umpire's call" if sig['umpires_call'] else 'decision upheld'
                if orig == 'OUT' or (orig is None and sig['out'] and not sig['not_out']):
                    self._set('CONFIRMED_OUT', ts, f"{raw} | {tag} keeps OUT")
                elif orig == 'NOT_OUT' or (orig is None and sig['not_out']):
                    self._set('CONFIRMED_NOT_OUT', ts, f"{raw} | {tag} keeps NOT OUT")
                else:
                    self._set('UNRESOLVED', ts, f"{raw} | {tag}, original decision unknown")
                self._close(ts)
            elif sig['overturned']:
                if orig == 'OUT' or (orig is None and sig['not_out']):
                    self._set('OVERTURNED', ts, raw); self._ep_flag_changed()
                elif orig == 'NOT_OUT' or (orig is None and sig['out'] and not sig['not_out']):
                    self._set('CONFIRMED_OUT', ts, raw + ' | on-field not-out overturned to OUT'); self._ep_flag_changed()
                else:
                    self._set('UNRESOLVED', ts, raw + ' | overturned, direction unknown')
                self._close(ts)
            elif sig['not_out']:
                if orig == 'OUT':
                    self._set('OVERTURNED', ts, raw); self._ep_flag_changed()
                else:
                    self._set('CONFIRMED_NOT_OUT', ts, raw)
                self._close(ts)
            elif sig['out']:
                if orig == 'NOT_OUT':
                    self._set('CONFIRMED_OUT', ts, raw + ' | on-field not-out overturned to OUT'); self._ep_flag_changed()
                else:
                    self._set('CONFIRMED_OUT', ts, raw)
                self._close(ts)
            elif sig['review'] and self._ep:
                self._ep['end'] = ts
            return self.state
        return self.state

    def _ep_flag_changed(self):
        if self._ep is not None:
            self._ep['decision_changed'] = True

    def finalize_without_decision(self, ts=None):
        if self.state == 'REVIEW_PENDING':
            self._finish_unresolved(ts, 'review ended without decision')
        elif self.state == 'REVIEW_CANDIDATE':
            self._drop_candidate(ts)
        return self.state

    def reset(self, timestamp=None):
        if self.state == 'REVIEW_PENDING':
            self._finish_unresolved(timestamp, 'delivery finalized while review pending')
        if self.state != 'NO_REVIEW':
            self.events.append({'timestamp': timestamp, 'from': self.state, 'to': 'NO_REVIEW', 'text': 'delivery finalized'})
        self._ep = None
        self.state = 'NO_REVIEW'; self.original = None; self._review_seen = False

    def latest_episode_near(self, ts, before=10.0, after=None, target_idx=None):
        best = None
        for ep in reversed(self.episodes):
            if target_idx is not None and ep.get('target_idx') is not None and ep['target_idx'] != target_idx:
                continue
            if ts is not None and ep['end'] >= ts - before and (after is None or ep['start'] <= ts + after):
                best = ep; break
        return best

    def dump(self):
        eps = []
        for e in self.episodes:
            e = dict(e); e.setdefault('wicket_confirmed', None); eps.append(e)
        return {'state': self.state, 'events': self.events, 'episodes': eps}
