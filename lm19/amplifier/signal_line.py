"""The line of a stage under a signal that lasts.

A winding lets no direct voltage stand across it but the drop on its own
resistance: a stage with a transformer swings around the point of the DC line
with the MEAN current of the cycle, not around its rest point. The line is moved
there before any power or distortion is read off it.

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Callable, Optional, Tuple

import numpy as np

from lm19.amplifier.circuit_solver import (
    _DFT_NEWTON_MAX_ITER_SE,
    _NEWTON_DERIV_MIN,
    _NEWTON_PROBE_STEP_V,
    CurrentFn,
    _load_current_of,
    _newton_solve_vec,
)
from lm19.amplifier.loadlines import (
    LoadLine,
    PushPullLoadLine,
    TransformerLoadLine,
    line_through,
)
from lm19.amplifier.rest_point import _find_model_dc_q_point
from lm19.amplifier.roots import root_between
from lm19.amplifier.swing import _MEAN_SAMPLES, _swing_wave

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)


# ─── Through the point of the mean current ───────────────────────────────

# The mean is found to this share of the rest current, never closer than
# the floor (mA): a hundredth of a percent of the figures read on its line.
_MEAN_FOUND_SHARE = 1e-4
_MEAN_FOUND_MA = 1e-6
# Steps away from the rest point until the mean is enclosed, and from there.
_MEAN_STEPS_OUT = 20
_MEAN_STEPS_IN = 60
# A step that does not enclose it is made half as long again.
_MEAN_STEP_GROWS = 1.5
# Newton steps on the whole cycle at once before that: a smooth tube is there
# in five or six.
_MEAN_NEWTON_STEPS = 12


def _found_to(rest_ma: float) -> float:
    """How closely the mean current of a stage is looked for, mA."""
    return max(rest_ma * _MEAN_FOUND_SHARE, _MEAN_FOUND_MA)


def _line_of_the_mean(
    load_line: TransformerLoadLine, rest_ma: float,
    mean_on: Callable[[LoadLine], Optional[float]],
    near_ma: Optional[float] = None,
) -> TransformerLoadLine:
    """``load_line`` through the point of the mean load current of a signal
    that lasts. ``mean_on`` — the mean current of the cycle on a line of the
    stage, ``None`` where the stage gives none there.

    The mean looked for is the one its own line gives back. Raising the line
    by a milliampere raises the current of every sample by less than that (by
    the share of the load in the load and the tube together), so the
    difference of the two rises with the mean and has one zero.

    A line that carries its mean already comes back as it is, and so does one
    every mean leaves where it stands (a follower without an external load) or
    whose load is zero. One whose mean was not found stays that of the rest
    point, with a WARNING. ``near_ma`` — where to look first (at the rest
    current).
    """
    if (load_line.mean_ma is not None or load_line.ra_ac <= 0
            or load_line.ra_ac == load_line.ra_dc):
        return load_line

    def excess(mean_ma: float) -> Optional[float]:
        given = mean_on(load_line.under_signal(mean_ma))
        if given is None or not math.isfinite(given):
            return None
        return mean_ma - given

    mean = _root_above_or_below(
        excess, rest_ma if near_ma is None else near_ma, _found_to(rest_ma))
    if mean is None:
        log.warning(
            "the mean current of a stage under signal was not found (at rest "
            "%.3g mA, load %.3g kOhm) — its figures are read around the rest "
            "point", rest_ma, load_line.ra_ac)
        return load_line
    return load_line.under_signal(mean)


def _root_above_or_below(
    excess: Callable[[float], Optional[float]], start: float, tolerance: float,
) -> Optional[float]:
    """The root of a rising ``excess`` near ``start``, not below zero: steps
    along its chord, each half as long again, until the root is enclosed."""
    at, f_at = start, excess(start)
    if f_at is None or abs(f_at) <= tolerance:
        return None if f_at is None else at
    step = -f_at
    for _ in range(_MEAN_STEPS_OUT):
        there = max(at + step, 0.0)
        f_there = excess(there)
        if f_there is None:
            return None
        if abs(f_there) <= tolerance:
            return there
        if (f_there > 0.0) != (f_at > 0.0):
            ends = ((at, f_at, there, f_there) if f_at < 0.0
                    else (there, f_there, at, f_at))
            return root_between(excess, *ends, tolerance=tolerance,
                                width=tolerance, max_steps=_MEAN_STEPS_IN)
        slope = (f_there - f_at) / (there - at)
        at, f_at = there, f_there
        step = _MEAN_STEP_GROWS * (-f_at / slope if slope > 0.0 else step)
    return None


def line_under_signal(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    ug1_bias: float,
    drive: np.ndarray,
    ug2: float = 0.0,
    ua_start: Optional[np.ndarray] = None,
) -> LoadLine:
    """The line of a single-ended stage under a signal that lasts, by its
    model: ``drive`` — the grid voltage over one cycle at even steps.

    The line of a stage with a transformer runs through the point of its mean
    current ("Radiotron Designer's Handbook, 4th ed.", Ch. 13 Sect. 2(ii)D and
    3(v), see SOURCES_INDEX.md): a pentode at a load too high for it draws a
    fraction of its rest current under signal, and on the line of the rest
    point it gave twice the power its supply delivers.

    ``ua_start`` — an anode voltage to start the solve of each sample from;
    without them it starts where that of :func:`_signal_line` does. Any other
    line, one that carries its mean already, and one whose mean was not found
    come back as they are.
    """
    if not isinstance(load_line, TransformerLoadLine):
        return load_line
    rest = _find_model_dc_q_point(
        model, load_line.ub, load_line.ra_dc, ug1_bias, ug2)
    if rest is None:
        return load_line
    current = _load_current_of(model, ug2)
    if ua_start is None:
        ua_start = _near_the_samples(current, rest, load_line.ra_ac, ug1_bias)(drive)
    near_ma, ua = _mean_and_samples(load_line, rest, current, drive, ua_start)
    cycle = _SamplesOfACycle(current, drive, ua)
    return _line_of_the_mean(load_line, rest[1], cycle.mean_on, near_ma)


def line_under_a_tone(
    model: "TubeModelProtocol", load_line: LoadLine, ug1_bias: float,
    half_swing: float, ug2: float,
) -> LoadLine:
    """... of a single tone of ``half_swing``."""
    return line_under_signal(
        model, load_line, ug1_bias,
        ug1_bias + half_swing * _swing_wave(_MEAN_SAMPLES), ug2)


class _SamplesOfACycle:
    """The samples of a cycle solved on one line after another, each solve
    from where the last one left them (``ua``, V)."""

    def __init__(self, current: CurrentFn, drive: np.ndarray,
                 ua: np.ndarray) -> None:
        self._current = current
        self._drive = drive
        self._ua = ua

    def mean_on(self, line: LoadLine) -> float:
        """The mean load current of the cycle on ``line``, mA."""
        self._ua, _open, _worst = _newton_solve_vec(
            self._current, line_through(line.signal_point(), line.ra_ac),
            self._drive, self._ua, _DFT_NEWTON_MAX_ITER_SE)
        return float(np.mean(np.maximum(0.0, self._current(self._ua, self._drive))))


def _mean_and_samples(
    load_line: TransformerLoadLine,
    rest: Tuple[float, float],
    load_current: CurrentFn,
    drive: np.ndarray,
    ua: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """A first answer for the mean load current of a cycle and the anode
    voltages of its samples: Newton on the mean and on every sample at once,
    from the rest point and from ``ua``. It may stop short of them (the knee
    of a pentode): whoever asks looks on from there."""
    mean = rest[1]
    if load_line.ra_ac <= 0:
        return mean, ua
    per_volt = 1.0 / load_line.ra_ac
    # by how much the line rises where it stands when its mean does
    rises = 1.0 - load_line.ra_dc * per_volt
    for _ in range(_MEAN_NEWTON_STEPS):
        il = load_current(ua, drive)
        slope = np.maximum(
            load_current(ua + _NEWTON_PROBE_STEP_V, drive) - il,
            0.0) / _NEWTON_PROBE_STEP_V
        left = il - (mean - (ua - load_line.ub) * per_volt
                     - load_line.ra_dc * mean * per_volt)
        share = slope / (slope + per_volt)
        d_mean = (float(np.mean(il)) - mean - float(np.mean(share * left))) / (
            1.0 - rises * float(np.mean(share)))
        step = (rises * d_mean - left) / (slope + per_volt)
        if not (math.isfinite(d_mean) and np.all(np.isfinite(step))):
            return rest[1], np.full(drive.shape, rest[0])
        mean = max(mean + d_mean, 0.0)
        ua = np.maximum(ua + step, 0.0)
        if (abs(d_mean) <= _found_to(rest[1])
                and float(np.max(np.abs(step))) <= _NEWTON_PROBE_STEP_V):
            break
    return mean, ua


# ─── What a stage is solved on ───────────────────────────────────────────

def _signal_point(
    model: "TubeModelProtocol", load_line: LoadLine, ug1_bias: float,
    ug2: float,
) -> Optional[Tuple[float, float]]:
    """The point (anode voltage, load current) the signal line of a stage
    with a transformer runs through, by its model: that of the mean current
    the line carries, else the rest point."""
    if getattr(load_line, "mean_ma", None) is not None:
        return load_line.signal_point()
    return _find_model_dc_q_point(
        model, load_line.ub, load_line.ra_dc, ug1_bias, ug2)


def _signal_line(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    ug1_bias: float,
    ug2: float,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """``(load current of the line at an anode voltage, anode voltages to
    start a solve from at these drives)`` for a stage solved sample by sample
    on its model — the one line a single tone and two tones are solved on.

    A stage with a transformer swings along its signal line through the
    point of its mean current, for a small signal through the rest point the
    model itself has on the line of the winding. A solve starts where a small
    signal would put each sample: the tube of a follower sees little of its
    drive, and from anywhere else on the line its grid stands tens of volts off
    - where a model that takes the grid current off that of the anode has a
    second crossing. Without such a point it starts from the middle of the line.
    """
    if isinstance(load_line, (TransformerLoadLine, PushPullLoadLine)):
        point = _signal_point(model, load_line, ug1_bias, ug2)
        if point is not None:
            load = (load_line.ra_ac if isinstance(load_line, TransformerLoadLine)
                    else load_line.ra_per_tube)
            return line_through(point, load), _near_the_samples(
                _load_current_of(model, ug2), point, load, ug1_bias)
    (from_v, _), (to_v, _) = load_line.endpoints()
    return load_line.ia_at_ua, lambda drive: np.full(drive.shape, (from_v + to_v) / 2.0)


def _near_the_samples(
    current: CurrentFn, point: Tuple[float, float], load_kohm: float, ug1_bias: float,
) -> Callable[[np.ndarray], np.ndarray]:
    """The anode voltages a small signal would take a stage to at the drives
    asked for, by its slopes at the ``point`` (anode voltage, load current) its
    line runs through."""
    ua, step = point[0], _NEWTON_PROBE_STEP_V
    here, above, driven = (float(ma) for ma in current(
        np.array([ua, ua + step, ua]), np.array([ug1_bias, ug1_bias, ug1_bias + step])))
    # (what the tube gains on the line in a step up the anode)
    parting = above - here + (step / load_kohm if load_kohm > 0 else 0.0)
    gain = (here - driven) / parting if parting > _NEWTON_DERIV_MIN else 0.0
    return lambda drive: np.maximum(0.0, ua + gain * (drive - ug1_bias))
