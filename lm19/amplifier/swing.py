"""The swing of a signal around the bias: how wide the crossings of a stage hold
it, and which of them stand inside.

One set of rules for every method, for its diagnosis and for the sweeps.

Pure logic; no Qt.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from lm19.amplifier.constants import (
    MIN_CURVES_IN_SWING,
    MIN_SWING_V,
    SWING_END_SHARE,
    SWING_HOLD_TOLERANCE_V,
)
from lm19.amplifier.stage_points import interp_intersection
from lm19.constants import GRID_LEVEL_SPREAD_V


# Samples of a cycle the mean current is taken over, and those of one read
# between crossings: a step of a degree and a half.
_MEAN_SAMPLES = 64
_CYCLE_SAMPLES = 256


def _swing_wave(samples: int) -> np.ndarray:
    """One cycle of a single tone at even steps of its phase, half a step
    off its peaks, as a share of the half-swing."""
    return np.cos(2.0 * np.pi * (np.arange(samples) + 0.5) / samples)


def _swing_too_small(half_swing: Optional[float]) -> bool:
    """A swing that is set, and too small to read: every method refuses it
    (``DIST_ERR_MANUAL_SWING_SMALL``) — it is no unset one."""
    return half_swing is not None and 0 < half_swing < MIN_SWING_V


def _swing_held(
    half_swing: Optional[float], widest: float,
) -> Tuple[float, bool]:
    """The swing a stage is read at, and whether the one set was cut to it:
    the ``widest`` the measured levels leave around the bias where none is
    set, or a wider one (``SWING_HOLD_TOLERANCE_V``) — one rule for every
    method."""
    if half_swing is None or half_swing < MIN_SWING_V:
        return widest, False
    if half_swing - widest > SWING_HOLD_TOLERANCE_V:
        return widest, True
    return half_swing, False


def _five_ordinate_window(
    pts: List[Dict],
    ug1_bias: Optional[float],
    half_swing: Optional[float],
) -> Optional[Tuple[Dict, float, bool]]:
    """Where five ordinates are taken: ``(centre, half swing, cut)``,
    or None when the crossings leave no swing around the centre.

    The centre is the bias itself — not the measured level nearest to
    it — read between the crossings where it falls there (the middle of
    the crossings when no bias is given). A level taken for an ordinate
    it only stands near is another operating point; with three levels
    in the swing it makes the third harmonic exactly one half. The
    swing is the one asked for, held to the widest symmetric one the
    crossings leave around the centre (``cut`` — it was held); an unset
    swing IS that widest one. ``pts`` are sorted by drive voltage.
    """
    target = (ug1_bias if ug1_bias is not None
              else (pts[0]["ug1"] + pts[-1]["ug1"]) / 2.0)
    center = interp_intersection(pts, target)
    if center is None:
        return None
    widest = min(center["ug1"] - pts[0]["ug1"],
                 pts[-1]["ug1"] - center["ug1"])
    if widest < MIN_SWING_V:
        return None
    return (center, *_swing_held(half_swing, widest))


def _widest_within(
    pts: List[Dict], ug1_bias: float, half_swing: Optional[float],
) -> float:
    """The swing the crossings ``pts`` (sorted by drive voltage) hold around the
    bias: the widest they leave, up to ``half_swing`` where one is set; 0 — they
    leave none."""
    window = (_five_ordinate_window(pts, ug1_bias, half_swing)
              if len(pts) >= 2 else None)
    return window[1] if window is not None else 0.0


def _levels_in_the_swing(
    drives: List[float], ug1_bias: float, half_swing: float,
) -> List[float]:
    """The measured points that stand inside a swing, its ends included;
    none of them where they are too few to read it. Without three, one of
    them between the ends, every ordinate lies on the same straight line:
    the distortion read there is next to none, whatever the tube."""
    room = min(SWING_HOLD_TOLERANCE_V, SWING_END_SHARE * half_swing)
    inside = [u for u in drives if abs(u - ug1_bias) <= half_swing + room]
    if (len(inside) < MIN_CURVES_IN_SWING
            or not any(abs(u - ug1_bias) < half_swing - room for u in inside)):
        return []
    return inside


def _level_between_bias_and_ends(
    drives: List[float], ug1_bias: float, half_swing: float,
) -> bool:
    """Whether a measured point stands between the bias and an end of the
    swing — the only place a characteristic read by straight lines
    between its points can bend.

    The 5-point method reads the third harmonic as the departure of the
    characteristic at half the swing from the chord between the bias and
    the end. With nothing measured in between, the departure is zero by
    construction: bias and swing ends on three measured levels read
    HD3 = 0 whatever the tube. A single tube still reads its second
    harmonic (the bend across the three); a pair cancels that one too. A
    point nearer the bias or an end than the readings of one grid level
    spread is that point, not one between.
    """
    return any(
        GRID_LEVEL_SPREAD_V < abs(u - ug1_bias)
        < half_swing - GRID_LEVEL_SPREAD_V
        for u in drives)


def stage_auto_drive_swing(
    intersections: List[Dict], ug1_bias: float,
) -> Optional[float]:
    """Drive half-swing of a single-ended stage driven "as far as the
    tube was measured" — what an unset swing means to a method that
    computes the stage from a model.

    Twin of :func:`pair_auto_drive_swing`. ``intersections`` are the
    points of the stage at the measured grid levels, on the drive axis:
    the methods that work on them take the widest symmetric swing those
    levels leave around the bias, and a model — which has no such edge —
    is given the same one. ``None`` — the bias leaves no room inside
    the measured levels.
    """
    drives = [point["ug1"] for point in intersections]
    if not drives:
        return None
    reach = min(ug1_bias - min(drives), max(drives) - ug1_bias)
    return reach if reach >= MIN_SWING_V else None
