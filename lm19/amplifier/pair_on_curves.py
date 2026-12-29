"""The distortion of a push-pull pair read off its measured composite: five
ordinates and a Chebyshev polynomial.

Even harmonics are cancelled in a pair, and HD3 dominates ("Rod Elliott (ESP) —
Valves: Distortion and Intermodulation", see SOURCES_INDEX.md).

Pure logic; no Qt.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from lm19.amplifier.constants import (
    BALANCE_SWING_NEAR_ZERO,
    B_EXTRAP_WARN_EDGE_FRACTION,
    CHEBYSHEV_BOUNDARY,
    CHEBYSHEV_MIN_LEVELS,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV_PP,
    KEY_FEW_LEVELS,
    KEY_GUESSED_SHARE,
    KEY_SWING_REACH,
    MAX_HARMONIC,
    MIN_B1_MA,
    MIN_CHEBYSHEV_HARMONIC,
    MIN_SWING_V,
    PAIR_MIN_LEVELS,
    SWING_HOLD_TOLERANCE_V,
)
from lm19.amplifier.chebyshev import (
    _CHEBYSHEV_NODES,
    _chebyshev_decompose,
    _harmonics_allowed,
    _swing_of_a_fit,
)
from lm19.amplifier.figures import (
    KEY_CUT_OFF_SHARE,
    KEY_CYCLE,
    KEY_CYCLE_TUBE_B,
    KEY_IA_MEAN_TUBE_B,
    KEY_IQ_TUBE_B,
    KEY_I_MIN_TUBE_B,
    KEY_PA_AVG_TUBE_B,
    KEY_REST_OUTSIDE_SCAN_V,
    KEY_TAIL_SHAPES_RESULT,
    KEY_TAIL_SHARE,
    KEY_TAIL_SPAN_V,
    Cycle,
    StageFigures,
    _power_into,
    cut_off_share,
)
from lm19.amplifier.five_ordinates import FiveOrdinates
from lm19.amplifier.loadlines import PushPullLoadLine
from lm19.amplifier.pair_composite import (
    Composite,
    PairSurfaces,
    _composite_half_swing,
    composite_on_load,
)
from lm19.amplifier.stage_points import KEY_GRID_CATHODE, _between_the_crossings
from lm19.amplifier.swing import (
    _CYCLE_SAMPLES,
    _level_between_bias_and_ends,
    _levels_in_the_swing,
    _swing_too_small,
    _swing_wave,
)

# The points a composite has to have to be read by five ordinates.
LEAST_POINTS = 5
# A signal of less than this, mA, is taken for so much where something is told
# as a share of it.
LEAST_SIGNAL_MA = 1e-9


# ─── Five ordinates ──────────────────────────────────────────────────────

def pp_distortion(
    points_a: List[Dict],
    load_line: PushPullLoadLine,
    ug1_bias: float,
    points_b: Optional[List[Dict]] = None,
    half_swing: Optional[float] = None,
    ug2_filter: Optional[float] = None,
    surfaces: Optional[PairSurfaces] = None,
) -> Optional[StageFigures]:
    """The 5-point figures of a pair on its load.

    The composite characteristic of the pair (:func:`composite_on_load`)
    already includes the cancellation of the even harmonics; ``surfaces``
    forwards a pre-built :func:`build_pair_surfaces` pair.
    """
    composite = composite_on_load(
        points_a, points_b, load_line, ug1_bias=ug1_bias, ug2_filter=ug2_filter,
        surfaces=surfaces, half_swing=half_swing)
    return None if composite is None else five_point_on_composite(
        composite, load_line, ug1_bias, half_swing)


def five_point_on_composite(
    composite: Composite,
    load_line: PushPullLoadLine,
    ug1_bias: float,
    half_swing: Optional[float] = None,
) -> Optional[StageFigures]:
    """The 5-point numbers of a pair from its composite characteristic — for a
    caller that reads many swings off ONE composite."""
    points = composite.points
    if len(points) < LEAST_POINTS or _swing_too_small(half_swing):
        return None
    drives = [p["ug1"] for p in points]
    asked = half_swing
    # A swing set beyond the composite is held to it, with the flag of one tube
    # (the panel says so): past its last point there is nothing to read.
    half_swing, cut = _composite_half_swing(
        drives[0], drives[-1], ug1_bias, half_swing)
    if half_swing < MIN_SWING_V:
        return None
    inside = _levels_in_the_swing(drives, ug1_bias, half_swing)
    # Three levels are enough for that, and they give a single tube its
    # second harmonic — not a pair, which cancels it: with no level
    # between the bias and the ends, the odd ones read zero as well.
    if not inside or not _level_between_bias_and_ends(inside, ug1_bias, half_swing):
        return None

    signal = FiveOrdinates(*(_signal_at(points, drives, at) for at in (
        ug1_bias - half_swing, ug1_bias - half_swing / 2, ug1_bias,
        ug1_bias + half_swing / 2, ug1_bias + half_swing)))
    b1 = signal.fundamental
    if abs(signal.swing) < BALANCE_SWING_NEAR_ZERO or b1 <= MIN_B1_MA:
        return None
    hd2 = abs(signal.second / b1) * 100.0
    hd3 = abs(signal.third / b1) * 100.0
    return {
        "hd2": hd2,
        "hd3": hd3,
        "thd": math.sqrt(hd2 ** 2 + hd3 ** 2),
        "pout_mw": _power_into(signal.swing, load_line.ra_per_tube),
        "balance_error": hd2,
        "ug1_0": ug1_bias,
        "ia_0": signal.rest,
        **_what_the_tubes_do(composite, ug1_bias, half_swing),
        # SE convention — the panel shows a clamp notice
        "manual_swing_clamped": cut,
        "requested_half_swing": asked,
        "half_swing": half_swing,
        # the widest these curves hold
        KEY_SWING_REACH: _composite_half_swing(
            drives[0], drives[-1], ug1_bias, None)[0],
        "i_max": signal.high,
        "i_min": signal.low,
        "method": HD_METHOD_5POINT,
        **_what_was_not_measured(
            composite, ug1_bias, half_swing, signal.high, signal.low),
    }


def _signal_at(points: List[Dict], drives: List[float], at: float) -> float:
    """The current of the composite at a drive, between its points; an end of
    the swing a little past the last of them is read on along the last two."""
    i = min(max(int(np.searchsorted(drives, at)) - 1, 0), len(drives) - 2)
    here, there = points[i]["ia_composite"], points[i + 1]["ia_composite"]
    span = drives[i + 1] - drives[i]
    return here if span == 0 else here + (at - drives[i]) / span * (there - here)


# ─── A Chebyshev polynomial ──────────────────────────────────────────────

def compute_distortion_chebyshev_pp(
    points_a: List[Dict],
    load_line: PushPullLoadLine,
    ug1_bias: float,
    points_b: Optional[List[Dict]] = None,
    half_swing: Optional[float] = None,
    ug2_filter: Optional[float] = None,
    surfaces: Optional[PairSurfaces] = None,
) -> Optional[StageFigures]:
    """Chebyshev polynomial harmonic distortion for push-pull composite.

    Same idea as compute_distortion_chebyshev (SE) but operates on the
    composite Ia(Ug1) characteristic of the pair on its load
    (:func:`composite_on_load`).

    For matched pairs the composite is odd-symmetric → even Chebyshev
    coefficients (c0, c2, c4, ...) ≈ 0 → HD2, HD4 ≈ 0. Odd coefficients
    (c1, c3, c5, c7, c9) carry the actual harmonic content. Off a few
    measured levels they are read between them (``PAIR_MIN_LEVELS``); a
    swing with next to none says how few there are (``KEY_FEW_LEVELS``).
    ``surfaces`` forwards a pre-built :func:`build_pair_surfaces` pair.
    """
    composite = composite_on_load(
        points_a, points_b, load_line, ug1_bias=ug1_bias, ug2_filter=ug2_filter,
        surfaces=surfaces, half_swing=half_swing)
    return None if composite is None else chebyshev_on_composite(
        composite, load_line, ug1_bias, half_swing)


def chebyshev_on_composite(
    composite: Composite,
    load_line: PushPullLoadLine,
    ug1_bias: float,
    half_swing: Optional[float] = None,
) -> Optional[StageFigures]:
    """The Chebyshev numbers of a pair from its composite characteristic — for a
    caller that reads many swings off ONE composite."""
    if len(composite.points) < MIN_CHEBYSHEV_HARMONIC + 1:
        return None
    drives = np.array([p["ug1"] for p in composite.points])
    signal = np.array([p["ia_composite"] for p in composite.points])
    swing = _swing_of_a_fit(drives, ug1_bias, half_swing)
    if swing is None:
        return None
    levels = sum(bool(p["on_level"]) for p, share in zip(composite.points, swing.shares)
                 if abs(share) <= CHEBYSHEV_BOUNDARY)
    if CHEBYSHEV_MIN_LEVELS <= levels < PAIR_MIN_LEVELS:
        max_harmonic, at = MAX_HARMONIC, _CHEBYSHEV_NODES
        read = _between_the_crossings(swing.shares, signal)(at)
    else:
        max_harmonic = _harmonics_allowed(int(np.count_nonzero(swing.taken)))
        at, read = swing.shares[swing.taken], signal[swing.taken]
    fit = _chebyshev_decompose(at, read, max_harmonic, MIN_B1_MA)
    if fit is None:
        return None
    i_max, i_min = fit.at(1.0), fit.at(-1.0)
    if abs(i_max - i_min) < BALANCE_SWING_NEAR_ZERO:
        return None
    return {
        **fit.harmonics,
        "thd": fit.thd,
        "pout_mw": _power_into(i_max - i_min, load_line.ra_per_tube),
        "balance_error": fit.harmonics["hd2"],
        "ug1_0": swing.bias,
        "ia_0": fit.at(0.0),
        **_what_the_tubes_do(composite, swing.bias, swing.half_swing),
        "half_swing": swing.half_swing,
        KEY_SWING_REACH: min(swing.bias - drives[0], drives[-1] - swing.bias),
        "i_max": i_max,
        "i_min": i_min,
        "method": HD_METHOD_CHEBYSHEV_PP,
        **({KEY_FEW_LEVELS: levels} if levels < CHEBYSHEV_MIN_LEVELS else {}),
        **_what_was_not_measured(
            composite, swing.bias, swing.half_swing, i_max, i_min),
        "manual_swing_clamped": swing.cut,
        "requested_half_swing": swing.asked,
        "max_harmonic": max_harmonic,
    }


# ─── What the tubes do meanwhile ─────────────────────────────────────────

def _what_the_tubes_do(
    composite: Composite, ug1_bias: float, half_swing: float,
) -> StageFigures:
    """What each tube of a pair does under a signal, read along the composite:
    its rest current and its lowest, the share of the cycle it is cut off for
    (of the one cut off for longer), the mean current and dissipation of its
    anode and its ``KEY_CYCLE``; those of tube B where the two are different.

    The lowest current is of ONE tube, at its most negative grid: that of the
    composite is about minus the highest of a matched pair, and by it every
    pair would be of class B.
    """
    drives = [p["ug1"] for p in composite.points]
    at = ug1_bias + half_swing * _swing_wave(_CYCLE_SAMPLES)
    ends = (ug1_bias - half_swing, ug1_bias + half_swing)

    def along(key: str, where: object) -> np.ndarray:
        return np.interp(where, drives, [p[key] for p in composite.points])

    def of(tube: str, iq_ma: float) -> Tuple[float, float, float, Cycle]:
        """``(share cut off, mean current, mean dissipation, cycle)``"""
        ia, ua, ugk = (along(f"{name}_{tube}", at)
                       for name in ("ia", "ua", KEY_GRID_CATHODE))
        lowest = min(float(along(f"ia_{tube}", end)) for end in ends)
        return (cut_off_share(ia, iq_ma, lowest), float(np.mean(ia)),
                float(np.mean(ua * ia)),
                {KEY_GRID_CATHODE: ugk.tolist(), "ua": ua.tolist()})

    share, ia_mean, pa_avg_mw, cycle = of("a", composite.iq_ma)
    of_b: StageFigures = {}
    if composite.iq_b_ma is not None:
        share_b, ia_mean_b, pa_avg_b_mw, cycle_b = of("b", composite.iq_b_ma)
        share = max(share, share_b)
        of_b = {KEY_IA_MEAN_TUBE_B: ia_mean_b, KEY_PA_AVG_TUBE_B: pa_avg_b_mw,
                KEY_CYCLE_TUBE_B: cycle_b}
    return {
        "iq_per_tube": composite.iq_ma,
        KEY_IQ_TUBE_B: composite.iq_b_ma,
        # B is lowest where A is highest
        KEY_I_MIN_TUBE_B: (None if composite.iq_b_ma is None
                           else float(along("ia_b", ends[1]))),
        KEY_REST_OUTSIDE_SCAN_V: composite.rest_outside_scan_v,
        "i_min_per_tube": float(along("ia_a", ends[0])),
        "ia_mean": ia_mean, "pa_avg_mw": pa_avg_mw, KEY_CYCLE: cycle, **of_b,
        KEY_CUT_OFF_SHARE: share,
    }


def _what_was_not_measured(
    composite: Composite, ug1_bias: float, half_swing: float, i_max: float,
    i_min: float,
) -> StageFigures:
    """How much of what a pair was read by stands outside its scans, as shares
    of the fundamental — about ``(i_max − i_min)/2``: by the signal, and not by
    the highest current scanned, which depends on how far up the scan went."""
    fundamental = max(float(i_max - i_min) / 2.0, LEAST_SIGNAL_MA)
    return {**_below_the_lowest_level(composite, half_swing, fundamental),
            **_beyond_the_anode_voltages(
                composite.points, ug1_bias, half_swing, fundamental)}


def _below_the_lowest_level(
    composite: Composite, half_swing: float, fundamental: float,
) -> StageFigures:
    """The current read below the lowest measured level of a tube, on its way
    to cut-off (``KEY_TAIL_SPAN_V`` and the keys beside it). Of the two tubes
    the one that says more."""
    told = max(((tail.ia_ma / fundamental, half_swing - tail.reach_v)
                for tail in composite.tails
                if half_swing - tail.reach_v > SWING_HOLD_TOLERANCE_V),
               default=(0.0, 0.0))
    share, span = told
    return {KEY_TAIL_SPAN_V: span, KEY_TAIL_SHARE: share,
            KEY_TAIL_SHAPES_RESULT: share > B_EXTRAP_WARN_EDGE_FRACTION}


def _beyond_the_anode_voltages(
    points: List[Dict], ug1_bias: float, half_swing: float, fundamental: float,
) -> StageFigures:
    """How far the analysed swing took the anodes of the pair past the
    measured anode voltages, and how much of the signal was read there.

    Outside its scan a curve is continued (:class:`MeasuredSurface`). Above
    the scan what the continuation adds to the current it ended with was not
    measured there. Below it the
    whole current of the tube counts: a pentode has its knee there. So
    it does above the scan past what anything tells: what is held there
    is not a reading.
    ``significant`` — the current read that way is a visible share of
    the fundamental (the threshold of the current below the lowest level): the
    result then rests on the continuation, not on the measurement.
    ``KEY_GUESSED_SHARE`` — the share of it that no reading of any curve
    tells: that which the next curve of a triode does is out by a few
    percent of itself, that along a slope by any part of it.

    The swing usually ends between two measured levels. The margin to
    the end of the scan is read there with its sign and only then cut at
    zero: an end still inside the scan reports nothing, however far the
    next level beyond it would go.
    """
    drive = np.array([p["ug1"] for p in points])
    ends = np.array([ug1_bias - half_swing, ug1_bias + half_swing])
    inside = (drive >= ends[0]) & (drive <= ends[1])

    def reached(volts_key: str, weight_key: str) -> Tuple[np.ndarray, np.ndarray]:
        """The volts past the scan, not below zero, at the ends of the swing
        and at the points inside it, and what goes with them."""
        excess, weight = (np.array([p[key] for p in points])
                          for key in (volts_key, weight_key))
        return (np.concatenate((np.maximum(np.interp(ends, drive, excess), 0.0),
                                np.maximum(excess[inside], 0.0))),
                np.concatenate((np.interp(ends, drive, weight), weight[inside])))

    above_v, per_volt = reached("scan_above_v", "scan_above_slope")
    below_v, below = reached("scan_below_v", "scan_below_ma")
    guessed_v, guessed = reached("scan_guessed_v", "scan_guessed_ma")
    above_ma = float((above_v * per_volt).max())
    below_ma = float(np.where(below_v > 0.0, below, 0.0).max())
    guessed_ma = float(np.where(guessed_v > 0.0, guessed, 0.0).max())
    reach_v = max(float(above_v.max()), float(below_v.max()))
    fraction = (above_ma + below_ma) / fundamental
    return {
        "anode_beyond_scan_v": reach_v,
        "anode_beyond_scan_fraction": fraction,
        KEY_GUESSED_SHARE: (guessed_ma + below_ma) / fundamental,
        "anode_beyond_scan_significant": bool(
            reach_v > 0.0 and fraction > B_EXTRAP_WARN_EDGE_FRACTION),
    }
