"""Where the screen grid of a measured tube takes more than it may.

The power of a screen is its voltage by its current, and the plane of Ia over Ua
says neither: a point of it that is within the limit on a curve taken at 150 V on
the screen is over it on one taken at 250 V. So a reading is judged by itself, and
a region over the limit is that of the curves of ONE screen level, or of a screen
that follows the anode.

Pure logic; no Qt.
"""
from __future__ import annotations

import math
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from lm19.constants import MW_PER_W, SPACE_CHARGE_EXPONENT, UA_CLUSTER_THR
from lm19.plotting.grids import anode_levels, curve_point_at
from lm19.protocol import UA_RESOLUTION_V

# ── module local constants ──
# A reading tells how the current of its tube parts between the anode and the
# screen from this share of the limit up: the current of a screen that takes less
# is mostly noise.
_PARTING_READ_FROM = 0.1
# The anode current grows as this power of what the screen takes, where no two
# curves say another: the current of the tube parts alike on both. A lower one
# they may say - a hotter curve leaves more to the screen -, a higher one only
# where they cross, at the knee.
_PARTS_ALIKE = 1.0
# Two curves say it when the screen of one takes so many times what that of the
# other does: nearer to each other they tell of the noise of their readings.
_APART = 1.2
# Past its ends a line that bends is drawn in so many steps, and no farther up
# than so many times the current it ends at.
_STEPS_PAST_THE_END = 16
_TIMES_UP = 10.0


class BoundaryPoint(NamedTuple):
    """The anode current at which the screen takes just its limit, at an anode
    voltage. ``measured`` - a curve within the limit and one over it are known
    there, or a curve goes over it there; else it is an estimate."""

    ua: float
    ia: float
    measured: bool


class _Column(NamedTuple):
    """The curves at an anode voltage: what they read there, the anode current of
    the limit where it is measured, and - where two curves with the limit between
    them say it - the power of what the screen takes that current grows as."""

    ua: float
    readings: List[Dict]
    at_the_limit: Optional[float]
    grows_as: Optional[float]


def pg2_w(point: Dict) -> float:
    """What the screen takes at a measured point, watts."""
    return point.get("ug2", 0.0) * point.get("ig2", 0.0) / MW_PER_W


def over_the_limit(points: Sequence[Dict], limit_w: float) -> List[Dict]:
    """The points at which the screen takes more than ``limit_w``."""
    return [point for point in points if pg2_w(point) > limit_w]


def _nearest_to_the_limit(readings: Sequence[Dict], limit_w: float) -> Tuple[Optional[Dict], Optional[Dict]]:
    """The reading of the hottest screen within the limit and that of the coolest
    one over it."""
    return (max((p for p in readings if pg2_w(p) <= limit_w), key=pg2_w, default=None),
            min((p for p in readings if pg2_w(p) > limit_w), key=pg2_w, default=None))


def _at_the_limit(within: Dict, over: Dict, limit_w: float) -> Tuple[float, float]:
    """The anode voltage and current of the limit on the straight line between two
    readings."""
    share = (limit_w - pg2_w(within)) / (pg2_w(over) - pg2_w(within))
    return (within["ua"] + share * (over["ua"] - within["ua"]),
            within["ia"] + share * (over["ia"] - within["ia"]))


def _grows_as(readings: Sequence[Dict], over: Dict, limit_w: float) -> Optional[float]:
    """By the reading ``over`` the limit and the hottest one far enough under it.
    ``None`` - they do not say."""
    under = max((p for p in readings if _PARTING_READ_FROM * limit_w <= pg2_w(p) <= pg2_w(over) / _APART),
                key=pg2_w, default=None)
    # (with nothing on its anode a tube gives it next to nothing, whatever its
    # screen takes)
    if under is None or over["ua"] < UA_RESOLUTION_V or not 0.0 < under["ia"] < over["ia"]:
        return None
    return min(math.log(over["ia"] / under["ia"]) / math.log(pg2_w(over) / pg2_w(under)), _PARTS_ALIKE)


def _columns(curves: Sequence[Sequence[Dict]], limit_w: float, ua_threshold: float) -> List[_Column]:
    """The curves at the anode voltages they were measured at, and at those one of
    them goes over the limit at."""
    points = [point for curve in curves for point in curve]
    if not points:
        return []
    columns = []
    anodes = anode_levels(points, ua_threshold)
    # (a level is the mean of its readings: the line goes to the last of them)
    anodes[0], anodes[-1] = min(p["ua"] for p in points), max(p["ua"] for p in points)
    for ua in anodes:
        readings = [point for curve in curves
                    if (point := curve_point_at(curve, ua, ua_threshold)) is not None]
        within, over = _nearest_to_the_limit(readings, limit_w)
        if within is None or over is None:
            columns.append(_Column(ua, readings, None, None))
        else:
            columns.append(_Column(ua, readings, _at_the_limit(within, over, limit_w)[1],
                                   _grows_as(readings, over, limit_w)))
    for curve in curves:
        for one, following in zip(curve, curve[1:]):
            if (pg2_w(one) > limit_w) != (pg2_w(following) > limit_w):
                ua, ia = _at_the_limit(one, following, limit_w)
                columns.append(_Column(ua, [], ia, None))
    return sorted(columns, key=lambda column: column.ua)


def _foretold(column: _Column, limit_w: float, grows_as: float) -> Optional[float]:
    """The anode current of the limit at a voltage it was not met at, from the
    reading nearest to it there. ``None`` - none of them tells."""
    within, over = _nearest_to_the_limit(column.readings, limit_w)
    nearest = within or over
    if nearest is None or nearest["ia"] <= 0.0 or pg2_w(nearest) < _PARTING_READ_FROM * limit_w:
        return None
    return nearest["ia"] * (limit_w / pg2_w(nearest)) ** grows_as


def limit_boundary(curves: Sequence[Sequence[Dict]], limit_w: float,
                   ua_threshold: float = UA_CLUSTER_THR) -> List[BoundaryPoint]:
    """The line over which the screen of these ``curves`` - of one screen level,
    each in the order of its anode voltages - takes more than ``limit_w``, from the
    lowest anode voltage up. Empty - none of them goes over it.

    It is measured where a reading within the limit and one over it stand at one
    anode voltage, and where a curve goes from one side to the other. At the other
    voltages it is foretold from the reading nearest to the limit: from curve to
    curve the anode current grows as a power of what the screen takes - close to
    the first, for the current of a tube parts between them nearly alike -, and
    that power is read at the nearest voltages where the limit was met. So the
    estimate leaves the reading it is made from on its own side. (Below the knee
    the curves of some tubes cross each other: there no line parts their
    readings.)"""
    if not any(over_the_limit(curve, limit_w) for curve in curves):
        return []
    columns = _columns(curves, limit_w, ua_threshold)
    told = [column for column in columns if column.grows_as is not None]
    line = []
    for column in columns:
        ia = column.at_the_limit
        if ia is None:
            ia = _foretold(column, limit_w, float(np.interp(
                column.ua, [beside.ua for beside in told], [beside.grows_as for beside in told]))
                if told else _PARTS_ALIKE)
        if ia is not None:
            line.append(BoundaryPoint(column.ua, ia, column.at_the_limit is not None))
    return line


def to_the_walls(line: Sequence[BoundaryPoint], left: float, right: float,
                 offset: Optional[float] = None) -> List[BoundaryPoint]:
    """The ``line`` prolonged to the anode voltages ``left`` and ``right``, which
    its curves do not go to: an estimate that errs to the safe side, or what is
    over the limit would look as if it were allowed.

    At a fixed screen the anode current of the limit falls to nothing with the
    anode voltage, no faster than one a space charge holds, and grows on past the
    last curve, where the line is drawn level. With a screen that stands
    ``offset`` from the anode the current of the tube parts alike all along, and
    that of the anode goes as one over the screen voltage."""
    if not line:
        return []
    first, last = line[0], line[-1]
    if offset is None:
        before = np.linspace(left, first.ua, _STEPS_PAST_THE_END).tolist()[:-1] if left < first.ua else []
        return [*(BoundaryPoint(ua, first.ia * (ua / first.ua) ** SPACE_CHARGE_EXPONENT, False) for ua in before),
                *line, *([BoundaryPoint(right, last.ia, False)] if right > last.ua else [])]

    def bent(end: BoundaryPoint, ua: float) -> List[BoundaryPoint]:
        """From an end of the line to this anode voltage."""
        screen = end.ua + offset
        far = max(ua + offset, screen / _TIMES_UP)
        return [BoundaryPoint(float(volts) - offset, end.ia * screen / float(volts), False)
                for volts in np.geomspace(screen, far, _STEPS_PAST_THE_END)[1:]]

    return [*(bent(first, left)[::-1] if left < first.ua else []), *line,
            *(bent(last, right) if right > last.ua else [])]
