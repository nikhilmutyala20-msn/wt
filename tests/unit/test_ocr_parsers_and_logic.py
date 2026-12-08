"""Unit tests for OCR text parsers, bowler panel filter, repair, DRS FSM, chronology, and checkpoints."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass

from backend.ocr.backend.common.bowler_panel import split_bowler_figures
from backend.ocr.backend.common.checkpoint import CheckpointManager
from backend.ocr.backend.common.drs_engine import DRSEngine
from backend.ocr.backend.common.intervals import overlap_duration
from backend.ocr.backend.common.ocr_repair import normalise_numeric_token, plausible, try_repair
from backend.ocr.backend.common.over_ball_parser import (
    ball_index,
    find_over_balls,
    format_delivery,
    index_to_delivery,
    parse_over_ball,
)
from backend.ocr.backend.common.score_parser import parse_score, parse_scores, parse_vertical
from backend.ocr.backend.common.team_parser import extract_scorebug_team, parse_team
from backend.ocr.backend.full_match.chronology_engine import ChronologyEngine
from backend.ocr.backend.full_match.match_state import MatchState
from backend.ocr.backend.full_match.wicket_detector import WicketDetector, dismissal_signal, merge_events


@dataclass
class _StubObs:
    text: str
    confidence: float
    bbox: list
    timestamp: float = 0.0


@dataclass
class _StubFused:
    score: tuple[int, int]
    over_ball: tuple[int, int]
    team: str | None = "IND"
    confidence: float = 0.90
    first_seen: float | None = None
    score_alt: tuple[int, int] | None = None
    text: str = ""
    repaired: str | None = None


class TestOCRParsersAndStateLogic(unittest.TestCase):
    def test_over_ball_parser_and_speed_exclusion(self):
        self.assertEqual(parse_over_ball("15.3"), (15, 3))
        self.assertEqual(parse_over_ball("16,0"), (16, 0))
        self.assertIsNone(parse_over_ball("15.7"))
        self.assertIsNone(parse_over_ball("142.8"))
        self.assertEqual(find_over_balls("SPEED 142.3 KPH | OVER 15.2"), [(15, 2)])
        self.assertEqual(ball_index(15, 6), 96)
        self.assertEqual(ball_index(16, 0), 96)
        self.assertEqual(index_to_delivery(96), (15, 6))
        self.assertEqual(format_delivery(1), "0.1")

    def test_score_and_team_parsers(self):
        self.assertEqual(parse_score("IND 140/4 15.3"), (140, 4))
        self.assertEqual(parse_score("4-140"), (140, 4))
        self.assertEqual(parse_score("140 FOR 4"), (140, 4))
        self.assertEqual(parse_scores("SPEED 142.8 KPH"), [])
        reading, ob = parse_vertical(["INDIA", "185", "6", "18.4"])
        self.assertEqual((reading.runs, reading.wickets), (185, 6))
        self.assertEqual(ob, (18, 4))

        self.assertEqual(parse_team("INDIA 185/6"), "IND")
        self.assertEqual(parse_team("AUSTRALIA 210/3"), "AUS")
        self.assertEqual(extract_scorebug_team(["OVERS", "140/3", "CSK"]), "CSK")

    def test_bowler_panel_suppression(self):
        obs = [
            _StubObs("128-5", 0.92, [[20, 620], [110, 620], [110, 650], [20, 650]]),
            _StubObs("15.1", 0.90, [[120, 620], [170, 620], [170, 650], [120, 650]]),
            _StubObs("0-18", 0.88, [[460, 620], [520, 620], [520, 650], [460, 650]]),
            _StubObs("(2.1)", 0.88, [[530, 620], [590, 620], [590, 650], [530, 650]]),
        ]
        kept, bowler = split_bowler_figures(obs)
        kept_texts = [o.text for o in kept]
        bowler_texts = [o.text for o in bowler]
        self.assertIn("128-5", kept_texts)
        self.assertIn("15.1", kept_texts)
        self.assertEqual(set(bowler_texts), {"0-18", "(2.1)"})

    def test_ocr_repair_and_intervals(self):
        self.assertEqual(normalise_numeric_token("1O5"), "105")
        self.assertEqual(normalise_numeric_token("INDIA"), "INDIA")
        prev = MatchState(1, "IND", 100, 2, 12, 3, 100.0, 0.9)
        self.assertTrue(plausible(prev, 101, 2, 12, 4))
        self.assertFalse(plausible(prev, 80, 2, 12, 4))
        repaired = try_repair(prev, 181, 2, 12, 4)  # 8 -> 0 single digit repair -> 101 runs
        self.assertEqual(repaired, (101, 2, 12, 4, "runs"))
        self.assertAlmostEqual(overlap_duration(10.0, 20.0, 15.0, 25.0), 5.0)
        self.assertAlmostEqual(overlap_duration(0.0, 5.0, 10.0, 15.0), 0.0)

    def test_drs_engine_transitions(self):
        drs = DRSEngine(pending_timeout=45.0)
        self.assertEqual(drs.observe("REVIEWS REMAINING 2", 10.0), "NO_REVIEW")
        self.assertEqual(drs.observe("DRS REVIEW", 20.0), "REVIEW_PENDING")
        self.assertEqual(drs.observe("ORIGINAL DECISION OUT", 21.0), "REVIEW_PENDING")
        self.assertEqual(drs.observe("NOT OUT", 32.0), "OVERTURNED")
        self.assertTrue(drs.episodes[-1]["decision_changed"])

        drs2 = DRSEngine()
        self.assertEqual(drs2.observe("TV UMPIRE CHECKING", 50.0), "REVIEW_PENDING")
        drs2.tick(100.0)
        self.assertEqual(drs2.state, "UNRESOLVED")

    def test_chronology_wicket_replay_and_revert(self):
        eng = ChronologyEngine()
        cl_prev = eng.classify(_StubFused((40, 0), (4, 5), first_seen=80.0), 80.0)
        self.assertEqual(cl_prev.kind, "PRIMARY_CONTINUATION")
        cl0 = eng.classify(_StubFused((45, 0), (5, 2), first_seen=100.0), 100.0)
        self.assertEqual(cl0.kind, "PRIMARY_TRANSITION")

        # Forward wicket transition
        cl_w = eng.classify(_StubFused((45, 1), (5, 3), first_seen=120.0), 120.0)
        self.assertEqual(cl_w.kind, "PRIMARY_TRANSITION")
        self.assertEqual(cl_w.flags["wicket_delta"], 1)

        # Replay of earlier state (4.5, further back than revert window tolerance) -> REPLAY
        cl_rep = eng.classify(_StubFused((40, 0), (4, 5), first_seen=130.0), 130.0)
        self.assertEqual(cl_rep.kind, "REPLAY")
        self.assertEqual((eng.primary.runs, eng.primary.wickets), (45, 1))

        # Wicket reverted after review -> requires revert_confirm_obs=2 and >=1s span
        cl_rev1 = eng.classify(_StubFused((45, 0), (5, 3), first_seen=145.0), 145.0)
        self.assertEqual(cl_rev1.kind, "SECONDARY_FOOTAGE")
        cl_rev2 = eng.classify(_StubFused((45, 0), (5, 3), first_seen=147.0), 147.0)
        self.assertEqual(cl_rev2.kind, "PRIMARY_TRANSITION")
        self.assertTrue(cl_rev2.flags.get("wicket_reverted"))
        self.assertEqual(eng.primary.wickets, 0)

    def test_wicket_detector_and_checkpoint(self):
        w_out, kind = dismissal_signal("BOWLED OUT! WHAT A DELIVERY")
        self.assertGreaterEqual(w_out, 1.0)
        self.assertIsNotNone(kind)
        w_ignore, _ = dismissal_signal("LAST WICKET BRANDON KING 0 (1)")
        self.assertEqual(w_ignore, 0.0)

        wd = WicketDetector()
        b = MatchState(1, "IND", 80, 1, 10, 2, 100.0, 0.9, first_seen=92.0)
        a = MatchState(1, "IND", 80, 2, 10, 3, 114.0, 0.9, first_seen=112.0)
        evs = wd.from_transition(b, a)
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0].status, "CONFIRMED")
        self.assertEqual(evs[0].delivery, "10.3")

        out_cand = wd.from_out_text(b, [{"timestamp": 111.0, "kind": "OUT"}])
        kept, rej = merge_events([evs[0], out_cand])
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(rej), 1)

        with tempfile.TemporaryDirectory() as tmp:
            cp = CheckpointManager(tmp, every_seconds=30.0, warmup_seconds=10.0)
            self.assertTrue(cp.should_write(30.0))
            cp.write(video_path="match.mp4", video_ts=30.0, frame_no=750, video_duration=120.0, stats={"samples": 30}, config={})
            loaded = cp.load()
            self.assertEqual(loaded["resume_from"], 20.0)
            self.assertEqual(loaded["frame_no"], 750)


if __name__ == "__main__":
    unittest.main()
