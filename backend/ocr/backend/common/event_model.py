from dataclasses import dataclass, field, asdict
from typing import Any

@dataclass
class WicketEvent:
    event_id: int
    timestamp: float
    innings: int | None
    batting_team: str | None
    runs_before: int | None
    wickets_before: int | None
    over_before: int | None
    ball_before: int | None
    runs_after: int | None
    wickets_after: int | None
    over_after: int | None
    ball_after: int | None
    delivery: str | None
    delivery_window_start: float | None
    delivery_window_end: float | None
    confidence: float
    status: str
    evidence: dict = field(default_factory=dict)
    replay_segments: list = field(default_factory=list)
    drs_state: str = 'NO_REVIEW'
    source: str = 'full_match_ocr'

    def to_dict(self):
        return asdict(self)
