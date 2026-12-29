"""Roots of a function between two points where its sign differs: of one that is
asked a point at a time, and those a bisection of many at once left in brackets."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from lm19.constants import BISECT_MAX_ITER, BISECT_TOLERANCE_V


def root_between(
    excess: Callable[[float], Optional[float]],
    low: float,
    f_low: float,
    high: float,
    f_high: float,
    *,
    tolerance: float,
    max_steps: int,
    width: float = 0.0,
) -> Optional[float]:
    """The root of ``excess`` between ``low``, where it is not above zero,
    and ``high``, where it is not below: regula falsi, with the Illinois
    step against an end that stays where it is.

    Found where ``excess`` is within ``tolerance`` of zero, or the two
    ends are within ``width``. ``None`` - ``excess`` gave no value on the
    way (its own ``None``), the ends enclose no root, or ``max_steps`` were
    not enough.
    """
    if f_low > 0.0 or f_high < 0.0:
        return None
    kept = 0
    for _ in range(max_steps):
        span = f_high - f_low
        at = (low + high) / 2.0 if span <= 0.0 else low - f_low * (high - low) / span
        value = excess(at)
        if value is None:
            return None
        if abs(value) <= tolerance or abs(high - low) <= width:
            return at
        if value > 0.0:
            if kept == 1:
                f_low /= 2.0
            high, f_high, kept = at, value, 1
        else:
            if kept == -1:
                f_high /= 2.0
            low, f_low, kept = at, value, -1
    return None


def _bisected(
    residual: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lo: np.ndarray, hi: np.ndarray, d_lo: np.ndarray, d_hi: np.ndarray,
) -> np.ndarray:
    """The roots of many functions at once, each between its ``lo`` and ``hi``
    where it comes to ``d_lo`` and ``d_hi`` (volts, mA): halved to within
    ``BISECT_TOLERANCE_V``, and read on the chord there. ``residual(at,
    which)`` — of the functions ``which`` at these voltages."""
    lo, hi, d_lo, d_hi = (
        np.array(end, dtype=float) for end in (lo, hi, d_lo, d_hi))
    is_open = np.ones(lo.size, dtype=bool)
    for _ in range(BISECT_MAX_ITER):
        which = np.nonzero(is_open)[0]
        if not which.size:
            break
        middle = (lo[which] + hi[which]) / 2.0
        d_middle = residual(middle, which)
        below = d_lo[which] * d_middle <= 0     # the root lies below the middle
        hi[which[below]], d_hi[which[below]] = middle[below], d_middle[below]
        lo[which[~below]], d_lo[which[~below]] = middle[~below], d_middle[~below]
        is_open[which[hi[which] - lo[which] < BISECT_TOLERANCE_V]] = False
    return _chord_root(lo, hi, d_lo, d_hi)


def _chord_root(
    lo: np.ndarray, hi: np.ndarray, d_lo: np.ndarray, d_hi: np.ndarray,
) -> np.ndarray:
    """Roots inside the final brackets of a bisection, on the chord.

    The middle of a bracket is off by up to half its width, and the
    current read off the model there is off by that times the model's
    slope along the anode voltage. A stage that feeds its output back to
    the grid is steep there (a follower: its whole transconductance), so
    the middles scatter the points by microamps — a noise floor of the
    same order as the distortion such a stage has. Over a bracket this
    narrow the residual is a straight line; its zero is the root.
    """
    span = d_hi - d_lo
    flat = span == 0.0
    share = np.where(flat, 0.5, -d_lo / np.where(flat, 1.0, span))
    return lo + np.clip(share, 0.0, 1.0) * (hi - lo)
