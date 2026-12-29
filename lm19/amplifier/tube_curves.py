"""One tube as it was measured: its curves Ia(Ua), one for a grid level, at one
level of its screen.

What a stage reads of a scan it reads through here: which of the points are of
the screen level asked for, the levels their grid readings stand at, how the
curves run along the anode, and what the load of a stage carries for a
milliampere of the anode.

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
from functools import cached_property
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from lm19.amplifier.constants import BIAS_MATCH_TOLERANCE_V
from lm19.amplifier.measured_surface import CurvesOnOneGrid, MeasuredCurve
from lm19.amplifier.stage_points import KEY_LOAD_CURRENT
from lm19.analysis import snap_grid_levels
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE_CONNECTED,
    UG1_ROUND,
    UG2_ZONE_TOLERANCE,
)
from lm19.measurements import connection_shown_by, is_ug2_track_mode
from lm19.plotting.grids import has_screen, reads_a_screen, recorded_mode_of

log = logging.getLogger(__name__)


# ─── The points of one screen level ──────────────────────────────────────

def screen_slice(points: List[Dict],
                 ug2_filter: Optional[float]) -> List[Dict]:
    """The points measured at the screen level ``ug2_filter`` — all of
    them without one — as they were read: no levels gathered, and an
    empty list where the level holds none (what that means is the
    caller's to say)."""
    if ug2_filter is None:
        return points
    return [p for p in points
            if abs(p.get("ug2", 0.0) - ug2_filter) <= UG2_ZONE_TOLERANCE]


def ug2_filter_matches_any(
    points: List[Dict], ug2_filter: Optional[float],
) -> bool:
    """True when the Ug2 filter keeps at least one point (:func:`screen_slice`).

    ``False`` means the filter is about to fall back
    LOUDLY to the unfiltered set — callers with a user-warning channel
    (the optimizer) surface it as ``ug2_filter_no_match``.
    """
    return ug2_filter is None or bool(screen_slice(points, ug2_filter))


def ug2_filter_mixes_levels(
    points: List[Dict], ug2_filter: Optional[float],
) -> bool:
    """True when the Ug2 filter keeps none of ``points`` while they were
    read at screen voltages: the analysis then falls back to all of them
    and their screen levels mix (:func:`_apply_ug2_filter`) — the one
    condition the engine (``ug2_filter_empty``), the optimizer
    (``ug2_filter_no_match``) and the log warn of.

    Points that read no screen at all have no levels to mix: they are the
    curves of the series at whatever voltage the stage is asked (one the
    user gave, the level of a model), and a warning there is a false
    alarm."""
    if (ug2_filter is None or not points
            or ug2_filter_matches_any(points, ug2_filter)):
        return False
    return any(reads_a_screen(point) for point in points)


def _apply_ug2_filter(
    points: List[Dict], ug2_filter: Optional[float], caller: str,
) -> List[Dict]:
    """Filter points by screen voltage, falling back LOUDLY when empty.

    The full set of a pentode scanned at several screen voltages mixes its
    screen levels: intersections, composite, Q-point and THD read off it are
    physically meaningless, and that must not pass without a word.

    What comes back carries grid LEVELS: the readings of one level
    gathered into one value (:func:`snap_grid_levels`), so that every
    grouping downstream sees one curve where one was measured — also
    when a caller hands in a scan as it was read.
    """
    if ug2_filter is None:
        return snap_grid_levels(points)
    of_the_level = screen_slice(points, ug2_filter)
    if of_the_level:
        return snap_grid_levels(of_the_level)
    if ug2_filter_mixes_levels(points, ug2_filter):
        log.warning(
            "%s: Ug2 filter %.1f V removed all points — falling back to the "
            "UNFILTERED set (Ug2 levels will mix; results are suspect)",
            caller, ug2_filter)
    else:
        log.debug("%s: the points read no screen — all of them are taken "
                  "at Ug2 %.1f V", caller, ug2_filter)
    return snap_grid_levels(points)


def highest_measured_level(
    points: List[Dict], ug2_filter: Optional[float] = None,
) -> Optional[float]:
    """The highest grid level of the curves at that screen level; ``None``
    without a curve."""
    levels = {p["ug1"] for p in _apply_ug2_filter(
        points or [], ug2_filter, "highest_measured_level")}
    return max(levels, default=None)


# ─── The curves ──────────────────────────────────────────────────────────

def group_curves_by_ug1(
    points: List[Dict],
    ug2_filter: Optional[float] = None,
    min_points: int = 2,
) -> List[Tuple[float, np.ndarray, np.ndarray]]:
    """Pre-group measurement points into per-Ug1 sorted (ua, ia) curves.

    The curves of :class:`CurvesOfATube` and of a pair: the points of one
    screen level (all of them where none has it), levels to 0.1 V, each by
    its anode voltage.

    ``min_points`` — the fewest readings a level needs to be kept. A
    load line can only cross a curve of two or more; a measured surface
    also keeps a level with a single reading (a hot curve the scan left
    after its first point): it is all that is known there.
    """
    ug1_map: Dict[float, List[Dict]] = {}
    for p in _apply_ug2_filter(points, ug2_filter, "group_curves_by_ug1"):
        ug1 = round(p.get("ug1", 0.0), UG1_ROUND)
        ug1_map.setdefault(ug1, []).append(p)

    curves: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for ug1, pts in ug1_map.items():
        if len(pts) < min_points:
            continue
        pts_sorted = sorted(pts, key=lambda p: p["ua"])
        ua_arr = np.array([p["ua"] for p in pts_sorted], dtype=float)
        ia_arr = np.array([p["ia"] for p in pts_sorted], dtype=float)
        curves.append((ug1, ua_arr, ia_arr))
    return curves


def anode_curves_bend(points: List[Dict],
                      recorded_mode: Optional[str] = None) -> bool:
    """Whether the anode curves of ``points`` bend along the anode the
    way they do along the grid — those of a triode, and of a pentode
    whose screen follows the anode — or run nearly straight above the
    knee: those of a pentode whose screen stands at a supply of its own.

    Read off the data, as whether there is a screen at all is: the mode
    the run recorded (``recorded_mode``, else the points' own record),
    else the readings — no screen, or a screen standing a steady offset
    off the anode at every point."""
    mode = recorded_mode or recorded_mode_of(points)
    if mode:
        return mode != TOPOLOGY_PENTODE
    return not has_screen(points) or is_ug2_track_mode({}, points)


def load_per_anode(points: List[Dict]) -> float:
    """What the load of a stage carries for a milliampere of the anode of a
    tube measured like this: 1, and with the screen on the anode the current
    of the screen as well - it comes through the same winding.

    One figure tells the two apart all over the curves of a tube: the share of
    the screen in a triode connection hardly changes along them (on the scans
    of fifteen tubes by a tenth of itself, with 6 to 24 % of the anode's
    current)."""
    if connection_shown_by(points) != TOPOLOGY_TRIODE_CONNECTED:
        return 1.0
    anode = sum(max(p["ia"], 0.0) for p in points)
    return 1.0 + sum(map(_screen_current, points)) / anode if anode > 0.0 else 1.0


def _screen_current(point: Dict) -> float:
    return max(point.get("ig2") or 0.0, 0.0)


def _of_the_load(points: List[Dict], per_anode: float) -> List[Dict]:
    """The readings of a tube with the current its load would carry
    (``load_per_anode`` of them) for that of the anode."""
    if per_anode == 1.0:
        return points
    return [{**p, "ia": p["ia"] + _screen_current(p)} for p in points]


def _with_the_anode(points: List[Dict], per_anode: float) -> List[Dict]:
    """Points read off curves of the current of the load: that is their
    ``KEY_LOAD_CURRENT`` where the anode draws another."""
    if per_anode != 1.0:
        for point in points:
            point[KEY_LOAD_CURRENT] = point["ia"]
            point["ia"] /= per_anode
    return points


def _met_between_readings(
    ua: np.ndarray, ia: np.ndarray, on_the_line: np.ndarray,
) -> Optional[Tuple[float, float]]:
    """``(ua, ia)`` where a load line first crosses a measured curve between
    two of its readings (by anode voltage); ``on_the_line`` — the current of
    the line at each of them. ``None`` — it does not. The current is as read,
    not floored."""
    over = ia - on_the_line
    crossed = (over[:-1] * over[1:] <= 0) & ((over[:-1] != 0.0) | (over[1:] != 0.0))
    if not crossed.any():
        return None
    i = int(np.argmax(crossed))
    d0, d1 = float(over[i]), float(over[i + 1])
    t = 0.5 if d0 == d1 else d0 / (d0 - d1)
    ua0, ua1 = float(ua[i]), float(ua[i + 1])
    ia0, ia1 = float(ia[i]), float(ia[i + 1])
    return ua0 + t * (ua1 - ua0), ia0 + t * (ia1 - ia0)


class CurvesOfATube:
    """The curves of one tube at one level of its screen, put together once: a
    sweep reads them at every step. They are those of the current the load of
    a stage carries (:func:`load_per_anode`)."""

    def __init__(self, points: List[Dict],
                 ug2_filter: Optional[float] = None) -> None:
        read = _apply_ug2_filter(points, ug2_filter, "CurvesOfATube")
        self.load_per_anode = load_per_anode(read)
        self.points = _of_the_load(read, self.load_per_anode)
        self.curves = group_curves_by_ug1(self.points)

    @classmethod
    def of(cls, points: "PointsOrCurves",
           ug2_filter: Optional[float] = None) -> "CurvesOfATube":
        """The ones given, or those of the points at that screen level."""
        return points if isinstance(points, cls) else cls(points, ug2_filter)

    @cached_property
    def _whole(self) -> List[Tuple[float, MeasuredCurve]]:
        """Each curve with what is known of it past its scan."""
        return MeasuredCurve.family(self.curves, anode_curves_bend(self.points))

    def met_by(self, load_current: Callable) -> List[Dict]:
        """Where a line of the current of the LOAD over the anode voltage meets
        the curves, within their scans."""
        found = []
        for level, ua, ia in self.curves:
            met = _met_between_readings(ua, ia, np.broadcast_to(
                np.asarray(load_current(ua), dtype=float), ua.shape))
            if met is not None:
                found.append({"ug1": level, "ua": met[0], "ia": met[1]})
        found.sort(key=lambda p: p["ug1"])
        return _with_the_anode(found, self.load_per_anode)

    def whole_at(self, level: float) -> Optional[MeasuredCurve]:
        """The one of that grid level; ``None`` - it has no two readings."""
        return next((curve for own, curve in self._whole
                     if abs(own - level) < BIAS_MATCH_TOLERANCE_V), None)

    @cached_property
    def on_one_grid(self) -> CurvesOnOneGrid:
        return CurvesOnOneGrid(self._whole)


# What a tube was measured at, or its curves at one level put together already.
PointsOrCurves = Union[List[Dict], CurvesOfATube]
