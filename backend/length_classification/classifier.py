"""Pitching length, line, corridor of uncertainty, and 18-cell matrix classification."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, List, Tuple

from backend.config import (
    LBW_IN_LINE_HALF_WIDTH_M,
    LENGTH_ZONE_BOUNDARIES,
    LENGTH_ZONE_NAMES,
    STUMPS_HALF_WIDTH_M,
)

if TYPE_CHECKING:
    from backend.pitch_detection import PitchGeometry


def length_zones(bowler_type: str = "pace") -> List[Tuple[str, float, float]]:
    """Return configurable coaching length zone intervals in meters."""
    key = (bowler_type or "pace").strip().lower()
    boundaries = LENGTH_ZONE_BOUNDARIES.get(key, LENGTH_ZONE_BOUNDARIES["pace"])
    return [
        (name, boundaries[index], boundaries[index + 1])
        for index, name in enumerate(LENGTH_ZONE_NAMES)
    ]


def classify_length_zone(dist_m: float, bowler_type: str = "pace") -> str:
    """Classify pitching distance into Full Toss, Yorker, Full, Good, or Short."""
    zones = length_zones(bowler_type)
    if dist_m is None:
        raise ValueError("Pitching distance must be a finite non-negative value.")
    try:
        numeric_distance = float(dist_m)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Pitching distance must be a finite non-negative value.") from exc
    if not math.isfinite(numeric_distance) or numeric_distance < 0:
        raise ValueError("Pitching distance must be a finite non-negative value.")
    for name, lower, upper in zones:
        if lower <= numeric_distance < upper:
            return name
    return "Short"


def is_lbw_pitching_in_line(lateral_offset_m: float) -> bool:
    """MCC Law 36.1.3: any part of the ball may pitch within the wicket width."""
    return abs(float(lateral_offset_m)) <= LBW_IN_LINE_HALF_WIDTH_M


def classify_line_and_matrix(
    xb: float,
    yb: float,
    ref_geom: "PitchGeometry",
    length_zone: str,
    batter_hand: str = "RHB",
) -> Tuple[str, bool, str, float]:
    """Compute pitching line, corridor of uncertainty, matrix cell, and lateral offset (m)."""
    offset_m, _ = ref_geom.image_to_pitch(xb, yb)
    is_lhb = (batter_hand or "RHB").strip().upper() == "LHB"
    if abs(offset_m) <= STUMPS_HALF_WIDTH_M:
        p_line = "IN-LINE"
        corridor = False
        line_code = "Stumps"
    else:
        off_side_sign = 1.0 if is_lhb else -1.0
        signed_off_distance = offset_m * off_side_sign
        is_off_side = signed_off_distance > STUMPS_HALF_WIDTH_M
        dist_from_off_stump_m = signed_off_distance - STUMPS_HALF_WIDTH_M
        if is_off_side:
            p_line = "OUTSIDE OFF"
            corridor = 0.0 < dist_from_off_stump_m <= 0.305
            line_code = "CorridorOff" if corridor else "WideOff"
        else:
            p_line = "OUTSIDE LEG"
            corridor = False
            line_code = "OutsideLeg"

    z_short = {
        "Full Toss": "FT",
        "Yorker": "Y",
        "Full": "F",
        "Good": "G",
        "Short": "S",
    }.get(length_zone, "G")
    matrix_cell = f"{z_short}-{line_code}"
    return p_line, corridor, matrix_cell, float(offset_m)
