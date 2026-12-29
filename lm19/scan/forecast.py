"""Forecast of the next point of a sweep: will the step about to be taken
cross a limit?

A sweep measures a point, compares it with the limits and stops — after
the tube has been at that point. With a coarse anode step the first point
over a limit can sit far over it, and it is reached on every curve. So
before a step is commanded the next point is estimated from what has been
measured already, and a step forecast to cross a limit is not taken: the
curve ends with a shorter step to just below the limit instead.

The estimates, each from measurements only:

- along the curve, by ratio: the last two points of this curve that stand
  far enough apart, continued to the next anode voltage by their ratio —
  what a current that follows a power law does not exceed;
- from the curve before: its shape between the two anode voltages, scaled
  to the last point of this curve (adjacent grid curves are close to
  scaled copies of each other);
- along the curve, by difference: a line or a parabola through its last
  points. On a convex characteristic this one reads low, so it is counted
  in beside the two above and never stands alone;
- for a curve that has no point yet: the curves before it at that anode
  voltage, continued to the grid voltage of the new one — by their
  difference and by their ratio.

An estimate that errs high ends a curve a little early; one that errs low
sends the tube over the limit — so the largest of the estimates is taken,
and none of them is below what the curve has already measured. A step
for which no estimate that does not read low can be made — a curve of one
point with no curve before it reaching that far, a curve still at cut-off
— is not a step that "crosses nothing": the sweep walks it in sub-steps
instead. The measured check stays in place behind the forecast: an
estimate can miss.

The limits are those of the run — the anode and the screen power, the
screen current — and the anode current the instrument measures up to: a
tube driven past it trips the instrument and ends the run.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from lm19.protocol import UA_RESOLUTION_V
from lm19.scan.settings import (
    _PREDICT_MAX_OVER_LIMIT,
    _QUADRATIC_MIN_BASELINE_V,
    _UA_DELTA_MIN,
)
from lm19.constants import MW_PER_W, PERCENT

# ── module local constants ──

# Which limit an estimated point crosses.
CROSSES_PA = "pa"
CROSSES_PG2 = "pg2"
CROSSES_IG2 = "ig2"
CROSSES_IA = "ia"


# How close to a limit a walk, and the shorter step that ends a curve, aim:
# what is left is the room for the estimate to err. The screen has the least
# power to spare and its current the steepest rise, so it keeps the wider
# margin; an anode survives a brief excess.
ANODE_AIM_SHARE = 0.95
SCREEN_AIM_SHARE = 0.90

# A shorter step is taken only when it moves the anode by at least this
# much; closer than that the last grid point is the end of the curve.
APPROACH_MIN_STEP_V = 2.0

# Halvings of the interval when the shorter step is looked for: the last
# of them is far finer than the anode resolution.
_BISECTIONS = 12

# Below this the ratio of two currents is noise over noise.
RATIO_FLOOR_MA = 0.1

# Two points an estimate along a curve is made from stand at least this
# share of the step ahead apart: with a quarter, noise in a ratio is
# raised to the fourth power at most.
_BASELINE_SHARE = 0.25

# What a sweep steps along, and what one curve differs from the next in.
_ABSCISSA = "ua"
_GRID = "ug1"


@dataclass(frozen=True)
class Limits:
    """The limits of a sweep; zero means the limit is not set."""
    pa_w: float = 0.0
    pg2_w: float = 0.0
    ig2_ma: float = 0.0
    # The anode current the instrument measures up to. Not a rating of
    # the tube: past it the instrument trips, drops the anode and the
    # screen supply, and the run is over.
    ia_ma: float = 0.0

    def aimed_at(self) -> "Limits":
        """What the tube is led to under each of them."""
        return Limits(pa_w=self.pa_w * ANODE_AIM_SHARE, pg2_w=self.pg2_w * SCREEN_AIM_SHARE,
                      ig2_ma=self.ig2_ma * SCREEN_AIM_SHARE, ia_ma=self.ia_ma * ANODE_AIM_SHARE)

    def times(self, share: float) -> "Limits":
        """That share of every one of them."""
        return Limits(**{limit.name: share * getattr(self, limit.name) for limit in fields(self)})

    def any_set(self) -> bool:
        """Whether a limit is set at all. Asked of the fields themselves:
        a list of limits kept by hand at the place that asks goes on
        saying "none" of a limit added after it was written."""
        return any(getattr(self, limit.name) > 0 for limit in fields(self))


def run_limits(pa_max_w: float, pa_over_pct: float, pig2_max_w: float,
               pig2_over_pct: float, ig2_max_ma: float,
               ia_max_ma: float = 0.0) -> Limits:
    """The limits of a run from what is set for it: each catalogue power
    with its allowance over it, and the two currents as they stand.

    An allowance of zero is the catalogue figure itself, not "no limit";
    a limit is absent only where its power (or current) is not set.
    """
    pa_w = pa_max_w * (1.0 + pa_over_pct / PERCENT) if pa_max_w > 0 else 0.0
    pg2_w = (pig2_max_w * (1.0 + pig2_over_pct / PERCENT)
             if pig2_max_w > 0 else 0.0)
    return Limits(pa_w=pa_w, pg2_w=pg2_w, ig2_ma=max(ig2_max_ma, 0.0),
                  ia_ma=max(ia_max_ma, 0.0))


def extrapolated(points: Sequence[Dict], key: str, at: float,
                 limit: float = 0.0, abscissa: str = _ABSCISSA,
                 ) -> Optional[float]:
    """``key`` continued to ``at`` from the last points of a sweep: a line
    through the last two, a parabola through the last three.

    Guards against an estimate made of noise: abscissas too close to
    divide by give no estimate; a parabola over too narrow a span, or one
    that comes out negative, falls back to the line (never below zero);
    with ``limit`` given, an estimate many times over it is dropped — a
    reading does not overshoot a limit that far in one step, an
    extrapolation gone wrong does.
    """
    if len(points) < 2:
        return None
    x2, y2 = points[-1][abscissa], points[-1][key]
    x1, y1 = points[-2][abscissa], points[-2][key]
    step = x2 - x1
    if abs(step) < _UA_DELTA_MIN:
        return None
    slope = (y2 - y1) / step
    line = y2 + slope * (at - x2)
    if len(points) >= 3:
        x0, y0 = points[-3][abscissa], points[-3][key]
        first, span = x1 - x0, x2 - x0
        if (abs(first) >= _UA_DELTA_MIN
                and abs(span) >= _QUADRATIC_MIN_BASELINE_V):
            # The parabola through the three points, in Newton's form:
            # ``slope`` is the slope of the last chord, not of the curve at
            # its end, hence the factor (ahead + step) and not ahead alone.
            bend = (slope - (y1 - y0) / first) / span
            ahead = at - x2
            parabola = y2 + slope * ahead + bend * ahead * (ahead + step)
            if parabola < 0:
                return max(line, 0.0)
            if limit > 0 and parabola > _PREDICT_MAX_OVER_LIMIT * limit:
                return None
            return parabola
    return max(line, 0.0)


def value_at(points: Sequence[Dict], key: str, ua: float) -> Optional[float]:
    """``key`` of a measured curve at ``ua``, between its points; nothing
    outside what was measured."""
    ordered = sorted(points, key=lambda point: point[_ABSCISSA])
    for low, high in zip(ordered, ordered[1:]):
        if low[_ABSCISSA] <= ua <= high[_ABSCISSA]:
            span = high[_ABSCISSA] - low[_ABSCISSA]
            if span < _UA_DELTA_MIN:
                return float(low[key])
            share = (ua - low[_ABSCISSA]) / span
            return low[key] + share * (high[key] - low[key])
    if len(ordered) == 1 and abs(ordered[0][_ABSCISSA] - ua) < _UA_DELTA_MIN:
        return float(ordered[0][key])
    return None


def scaled_from(previous: Sequence[Dict], last: Dict, key: str,
                next_ua: float) -> Optional[float]:
    """The curve before, from the anode voltage of ``last`` to ``next_ua``,
    scaled to this curve at ``last``."""
    before = value_at(previous, key, last[_ABSCISSA])
    ahead = value_at(previous, key, next_ua)
    if before is None or ahead is None or before < RATIO_FLOOR_MA:
        return None
    return ahead * last[key] / before


def _baseline(points: Sequence[Dict], at: float,
              abscissa: str = _ABSCISSA) -> List[Dict]:
    """The points an estimate along a sweep is made from: the last one,
    and before it only points far enough apart to tell a slope by.

    A curve brought up to a limit ends on points a couple of volts apart.
    A slope taken between two of them is noise, and continued over a
    whole step of the grid it decides the forecast either way — so each
    point counted stands at least ``_BASELINE_SHARE`` of the step ahead
    from the one counted after it. Where no point stands that far, the
    farthest one there is serves.
    """
    if not points:
        return []
    last = points[-1]
    need = abs(at - last[abscissa]) * _BASELINE_SHARE
    picked = [last]
    for point in reversed(points[:-1]):
        if abs(picked[-1][abscissa] - point[abscissa]) >= need:
            picked.append(point)
            if len(picked) == 3:
                break
    if len(picked) == 1 and len(points) > 1:
        picked.append(points[0])
    return list(reversed(picked))


def _grown(x1: float, y1: float, x2: float, y2: float,
           at: float) -> Optional[float]:
    """Two values continued to ``at`` by their RATIO: what a quantity
    that follows a power law above a cut-off does not exceed. None when
    the lower value is too close to that cut-off for a ratio to mean
    anything."""
    step = x2 - x1
    if abs(step) < _UA_DELTA_MIN or y1 < RATIO_FLOOR_MA:
        return None
    if y2 <= y1:
        return float(y2)
    return y2 * (y2 / y1) ** ((at - x2) / step)


def grown_along(points: Sequence[Dict], key: str, at: float,
                abscissa: str = _ABSCISSA) -> Optional[float]:
    """An upper estimate of ``key`` at ``at`` from the last two points of
    a sweep that stand far enough apart: continued by their ratio."""
    spaced = _baseline(points, at, abscissa)
    if len(spaced) < 2:
        return None
    before, last = spaced[-2], spaced[-1]
    return _grown(before[abscissa], before[key], last[abscissa], last[key],
                  at)


def predicted(points: Sequence[Dict], key: str, next_ua: float,
              previous: Optional[Sequence[Dict]] = None) -> Optional[float]:
    """``key`` at the next point of a curve climbed upwards — an estimate
    that does not read low — or None when no such estimate can be made.

    Two estimates can stand for the next point without reading it low on
    a convex characteristic: the last points of this curve continued by
    their ratio, and the shape of the curve before scaled to the last
    point of this one. Where neither can be made — a curve of one point
    with no curve before it reaching that far, a curve still at cut-off —
    nothing is returned, and the step is not one to take on a forecast.
    The line or parabola through the last points is counted in beside
    them, never alone; and no estimate is below what the curve has
    already measured: along a climb the currents do not fall.
    """
    if not points:
        return None
    estimates: List[float] = []
    grown = grown_along(points, key, next_ua)
    if grown is not None:
        estimates.append(grown)
    if previous:
        shaped = scaled_from(previous, points[-1], key, next_ua)
        if shaped is not None:
            estimates.append(shaped)
    if not estimates:
        return None
    along = extrapolated(_baseline(points, next_ua), key, next_ua)
    if along is not None:
        estimates.append(along)
    return max(max(estimates), float(points[-1][key]))


def over_grid(curves: Sequence[Tuple[float, Sequence[Dict]]], key: str,
              ua: float, ug1: float) -> Optional[float]:
    """``key`` at ``ua`` on a curve at ``ug1`` that has no point yet, from
    the curves measured before it (each with its grid voltage): the last
    two or three of them that reach that anode voltage."""
    known = []
    for grid, points in curves:
        value = value_at(points, key, ua)
        if value is not None:
            known.append({_GRID: grid, key: value})
    return extrapolated(known, key, ug1, abscissa=_GRID)


def grown_over_grid(curves: Sequence[Tuple[float, Sequence[Dict]]], key: str,
                    ua: float, ug1: float) -> Optional[float]:
    """An upper estimate of ``key`` at ``ua`` on a curve at ``ug1`` that
    has no point yet: the last two curves that reach that anode voltage,
    continued by their RATIO rather than by their difference.

    A current that follows a power law above its cut-off grows by a
    smaller ratio over each next equal step of grid, so the ratio of the
    last step, applied again, is not below it — where a line through the
    same two curves can read several times low. None when the lower of
    the two curves is too close to cut-off for a ratio to mean anything:
    that is exactly where nothing may be assumed.
    """
    known = []
    for grid, points in curves:
        value = value_at(points, key, ua)
        if value is not None:
            known.append((grid, value))
    if len(known) < 2:
        return None
    (grid_1, value_1), (grid_2, value_2) = known[-2], known[-1]
    return _grown(grid_1, value_1, grid_2, value_2, ug1)


def crossing(ia_ma: Optional[float], ig2_ma: Optional[float], ua: float,
             ug2: float, limits: Limits) -> Optional[str]:
    """The limit an estimated point crosses, or None. A quantity that
    could not be estimated crosses nothing."""
    if ia_ma is not None:
        if (limits.pa_w > 0
                and ua * ia_ma / MW_PER_W > limits.pa_w):
            return CROSSES_PA
        if limits.ia_ma > 0 and ia_ma > limits.ia_ma:
            return CROSSES_IA
    if ig2_ma is not None:
        if limits.ig2_ma > 0 and ig2_ma > limits.ig2_ma:
            return CROSSES_IG2
        if (limits.pg2_w > 0 and ug2 > 0
                and ug2 * ig2_ma / MW_PER_W > limits.pg2_w):
            return CROSSES_PG2
    return None


def shorter_step(crosses_at: Callable[[float], bool], ua_from: float,
                 ua_to: float) -> Optional[float]:
    """The longest step from ``ua_from`` towards ``ua_to`` that the
    forecast lets through, on the grid of the anode supply; None when it
    would move the anode by less than the smallest step worth taking."""
    reached, refused = ua_from, ua_to
    for _ in range(_BISECTIONS):
        middle = (reached + refused) / 2.0
        if crosses_at(middle):
            refused = middle
        else:
            reached = middle
    rising = ua_to > ua_from
    steps = reached / UA_RESOLUTION_V
    ua = (math.floor(steps) if rising else math.ceil(steps)) * UA_RESOLUTION_V
    if abs(ua - ua_from) < APPROACH_MIN_STEP_V:
        return None
    return float(ua)
