from dataclasses import dataclass
from ..common.over_ball_parser import ball_index


@dataclass(frozen=True)
class MatchState:
    """The ONE authoritative primary-timeline state.  Only ChronologyEngine creates these."""
    innings: int | None
    batting_team: str | None
    runs: int
    wickets: int
    over: int
    ball: int
    timestamp: float                       # sample time at which state was promoted
    confidence: float
    format: str = "UNKNOWN"
    target: int | None = None
    required_runs: int | None = None
    overs_remaining: float | None = None
    revised_overs: float | None = None
    dls_status: str | None = None
    declaration_status: str | None = None
    follow_on_status: str | None = None
    super_over_status: str | None = None
    bowling_team: str | None = None
    overs_available: float | None = None
    first_seen: float | None = None        # first raw sighting of this exact score/over state

    @property
    def idx(self):
        return ball_index(self.over, self.ball)

    @property
    def key(self):
        """Team is deliberately excluded: team OCR is supporting evidence only."""
        return (self.innings, self.runs, self.wickets, self.over, self.ball)
