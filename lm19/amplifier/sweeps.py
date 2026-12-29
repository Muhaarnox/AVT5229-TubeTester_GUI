"""Parameter sweeps + headroom/Pa/Ig2 helpers.

Public functions:
  - ``compute_headroom``     — max symmetric swing limited by cut-off / grid
  - ``compute_pa_avg``       — true Pa over signal cycle (numerical)
  - ``compute_pg2``          — Pg2 = Ug2 × Ig2 (mW)
  - ``TubeScreen``           — what the screen takes at rest and over a cycle
  - ``sweep_amplitude``      — THD vs Pout at varying half-swing
  - ``sweep_ra``             — THD/Pout vs Ra (resistive or transformer)
  - ``sweep_pp_amplitude``   — push-pull amplitude sweep on composite
  - ``sweep_pp_amplitude_model`` — ... on the tube model
  - ``sweep_ra_pp``          — THD/Pout of a pair vs Raa
"""

from __future__ import annotations

import logging
import math
from typing import (
    TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple, TypedDict,
)

import numpy as np

from lm19.amplifier.constants import (
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    KEY_HD3_NOT_READ,
    KEY_SWING_REACH,
    LIMIT_CURVE_ENDS,
    LIMIT_CUTOFF,
    LIMIT_DATA,
    LIMIT_GRID_CURRENT,
    MIN_SWEEP_SWING_V,
    MIN_SWING_V,
    N_PA_SAMPLES,
    Q_WINDOW_UG1_V,
    Q_WINDOW_UG2_V,
    SWEEP_FEW_LEVELS,
    SWEEP_SWING_HELD,
    SWING_HOLD_TOLERANCE_V,
)
from lm19.amplifier.circuit_solver import (
    _DFT_NEWTON_MAX_ITER_SE,
    _load_and_anode_current,
    _newton_solve_vec,
)
from lm19.amplifier.crossings import (
    MeasuredStage,
    find_intersections,
    find_stage_intersections,
    with_the_rest_point,
)
from lm19.amplifier.distortion import single_ended_figures
from lm19.amplifier.figures import (
    KEY_PA_AVG_TUBE_B,
    KEY_PG2_AVG,
    KEY_PG2_AVG_TUBE_B,
    cut_off_below,
    figures_not_to_trust,
)
from lm19.amplifier.pair_composite import (
    Composite,
    build_pair_surfaces,
    composite_on_load,
)
from lm19.amplifier.pair_on_curves import (
    LEAST_POINTS,
    chebyshev_on_composite,
    compute_distortion_chebyshev_pp,
    five_point_on_composite,
    pp_distortion,
)
from lm19.amplifier.pair_on_model import (
    compute_distortion_chebyshev_pp_model,
    compute_distortion_dft_pp,
)
from lm19.amplifier.signal_line import _signal_line, line_under_signal
from lm19.amplifier.stage_points import (
    KEY_GRID_CATHODE,
    KEY_SCREEN_CATHODE,
    _grid_voltage_array,
    grid_cathode_voltage,
    interp_intersection,
)
from lm19.amplifier.swing import stage_auto_drive_swing
from lm19.amplifier.tube_curves import CurvesOfATube, PointsOrCurves, _apply_ug2_filter
from lm19.amplifier.loadlines import (
    LoadLine,
    PushPullLoadLine,
    TransformerLoadLine,
)
from lm19.amplifier.stage_params import (
    StageCoupling,
    _current_at,
    build_stage_load_line,
    compute_stage_params,
    stage_at_rest,
)
from lm19.tube_model_base import model_ig2_array, model_load_current_array
from lm19.analysis import grid_levels, snap_grid_levels
from lm19.constants import (
    GRID_LEVEL_SPREAD_V,
    MODEL_UA_MAX_DEFAULT_V,
    MODEL_UA_MIN_V,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.measurements import connection_shown_by
from lm19.plotting.grids import tracking_offset
from lm19.amplifier.measured_surface import MeasuredSurface
from lm19.amplifier.roots import root_between

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

# Half-swing -> the model of a stage settled under a signal of that
# swing, ``None`` where it has no such state (see ``sweep_amplitude``).
SettleFn = Callable[[float], Optional["TubeModelProtocol"]]


# ─── Headroom (max swing) ────────────────────────────────────────────

# Grid-to-cathode voltage from which the positive swing counts as
# limited by grid current.
_GRID_CURRENT_ONSET_V = -0.1
# The drive at which a tube is cut off is found to within so little current.
_CUTOFF_FOUND_MA = 1e-4
_CUTOFF_SEARCH_STEPS = 40

# Drive voltage -> the stage at it, ``None`` where it has no such state.
CrossingFn = Callable[[float], Optional[Dict]]


def _drive_at_grid_zero(pts: List[Dict]) -> float:
    """Drive voltage at which the grid reaches the cathode potential.

    ``pts`` are intersection points sorted by drive voltage. Without a
    cathode winding the drive voltage IS the grid-to-cathode voltage and
    the answer is 0 V exactly. With one, the crossing is interpolated on
    the grid-to-cathode voltages the points carry (extrapolated from the
    last two points when the data stops just short of it).
    """
    if not any(KEY_GRID_CATHODE in p for p in pts):
        return 0.0
    for lo, hi in zip(pts, pts[1:]):
        g_lo, g_hi = grid_cathode_voltage(lo), grid_cathode_voltage(hi)
        if g_lo <= 0.0 <= g_hi and g_hi != g_lo:
            t = (0.0 - g_lo) / (g_hi - g_lo)
            return lo["ug1"] + t * (hi["ug1"] - lo["ug1"])
    lo, hi = pts[-2], pts[-1]
    g_lo, g_hi = grid_cathode_voltage(lo), grid_cathode_voltage(hi)
    if g_hi == g_lo:
        return hi["ug1"]
    t = (0.0 - g_lo) / (g_hi - g_lo)
    return lo["ug1"] + t * (hi["ug1"] - lo["ug1"])


def _drive_at_cutoff(
    pts: List[Dict], ug1_bias: float, i_rest: float, crossing: CrossingFn,
) -> Optional[float]:
    """The drive below the bias at which the tube is cut off
    (:func:`cut_off_below`), read by ``crossing`` between two of the
    crossings ``pts`` (sorted by drive); ``None`` — it conducts at every one
    of them."""
    limit = cut_off_below(i_rest)
    cut_off = [k for k, p in enumerate(pts)
               if p["ug1"] < ug1_bias and p["ia"] < limit]
    if not cut_off:
        return None
    # Those under the highest of them are cut off as well and say nothing
    # of how far it is.
    last = cut_off[-1]
    if last + 1 >= len(pts):
        return pts[last]["ug1"]
    below, above = pts[last], pts[last + 1]

    def left(drive: float) -> Optional[float]:
        at = crossing(drive)
        return None if at is None else at["ia"] - limit

    found = root_between(
        left, below["ug1"], below["ia"] - limit, above["ug1"], above["ia"] - limit,
        tolerance=_CUTOFF_FOUND_MA, max_steps=_CUTOFF_SEARCH_STEPS)
    return below["ug1"] if found is None else found


class Headroom(TypedDict, total=False):
    """How far a stage is driven before it clips (:func:`compute_headroom`): the
    drive from the bias, V, and what limits it on either side (``LIMIT_*``)."""

    max_swing: float
    swing_neg: float
    clip_neg: str
    swing_pos: float
    clip_pos: str
    swing_reach: float          # how far a sweep may go
    ia_max: float               # the anode current at the ends of ``max_swing``, mA
    ia_min: float


def compute_headroom(
    intersections: List[Dict],
    ug1_bias: float,
    crossing: Optional[CrossingFn] = None,
    levels: Sequence[float] = (),
) -> Optional[Headroom]:
    """Compute maximum symmetric swing before clipping.

    Determines maximum signal amplitude limited by:
    - cutoff: Ia -> 0 (negative swing limit)
    - grid_current: Ug1 -> 0 (positive swing limit)
    - data_limit: the measured levels end
    - curve_ends: there is a level beyond (``levels``), and its curve ends
      before the line

    The dissipation of the anode ends no swing: its limit holds for the mean
    of the cycle, not for a moment of it, and that mean is told apart (at
    rest and under signal). The product of the moment passes the limit at
    once in any stage that rests near it.

    ``max_swing`` is the swing before any of them. ``KEY_SWING_REACH`` is the
    one a sweep may go over: the cutoff does not end it -- a stage driven
    past its cutoff distorts, and the sweep is there to show how.

    Args:
        crossing: how the stage is read between the crossings: on its model.
            Without one, along the straight lines between them — the last of
            the current of a tube goes by shares, and between two levels
            a volt or two apart a line finds the cut-off too far down.
        levels: every grid level that was measured, where the crossings are
            those of the measured curves.
    """
    if len(intersections) < 3:
        return None
    pts = sorted(intersections, key=lambda p: p["ug1"])
    q = interp_intersection(pts, ug1_bias)
    if q is None:
        return None

    # (a level is a grid-to-cathode voltage, and so are those crossed)
    crossed = [grid_cathode_voltage(p) for p in pts]
    reach_neg = swing_neg = abs(ug1_bias - pts[0]["ug1"])
    clip_neg = _limit_of_the_curves(any(
        level < min(crossed) - GRID_LEVEL_SPREAD_V for level in levels))
    cutoff = _drive_at_cutoff(
        pts, ug1_bias, q["ia"], crossing or (lambda drive: interp_intersection(pts, drive)))
    if cutoff is not None:
        swing_neg, clip_neg = ug1_bias - cutoff, LIMIT_CUTOFF

    swing_pos = abs(pts[-1]["ug1"] - ug1_bias)
    clip_pos = _limit_of_the_curves(any(
        level > max(crossed) + GRID_LEVEL_SPREAD_V for level in levels))
    # Grid current starts where the grid reaches the CATHODE potential.
    # In a stage with a cathode winding that is not where the drive
    # voltage reaches zero: the cathode rides up with the signal.
    if max(crossed) >= _GRID_CURRENT_ONSET_V:
        swing_pos = abs(_drive_at_grid_zero(pts) - ug1_bias)
        clip_pos = LIMIT_GRID_CURRENT

    max_swing = min(swing_neg, swing_pos)
    at_neg, at_pos = (interp_intersection(pts, at) for at in (
        ug1_bias - max_swing, ug1_bias + max_swing))
    return {
        "max_swing": max_swing,
        "clip_neg": clip_neg,
        "clip_pos": clip_pos,
        "swing_neg": swing_neg,
        "swing_pos": swing_pos,
        KEY_SWING_REACH: min(reach_neg, swing_pos),
        "ia_max": at_pos["ia"] if at_pos else 0.0,
        "ia_min": at_neg["ia"] if at_neg else 0.0,
    }


def _limit_of_the_curves(level_beyond: bool) -> str:
    """What ends the crossings on a side: the curve of a level beyond them, which
    ends before the line does, or the levels themselves."""
    return LIMIT_CURVE_ENDS if level_beyond else LIMIT_DATA


def headroom_of_a_pair(
    headroom: Optional[Headroom], reach: float, highest_level: float,
) -> Optional[Headroom]:
    """``headroom`` of ONE tube of a pair, its positive side as wide as the
    pair is read on its curves (``reach``). Solved together the two go past the
    last curve the line of one tube meets, up to the highest level measured
    (``highest_level``): the limit told is not below a swing they are read at."""
    if headroom is None or reach <= headroom["swing_pos"]:
        return headroom
    return {**headroom, "swing_pos": reach, "clip_pos": (
        LIMIT_GRID_CURRENT if highest_level >= _GRID_CURRENT_ONSET_V else LIMIT_DATA)}


# ─── Pa / Pg2 / Ig2 helpers ──────────────────────────────────────────

def compute_pa_avg(
    model: "TubeModelProtocol",
    load_line: "LoadLine",
    ug1_bias: float,
    half_swing: float,
    ug2: float = 0.0,
    ub: Optional[float] = None,
) -> Optional[Dict]:
    """Compute average plate dissipation over one signal cycle.

    Numerically integrates Pa = Ua × Ia over a sinusoidal Ug1 sweep
    using the tube model + load line of one tube (the methods of a pair go
    over its cycle themselves).

    For Class A:  Pa_avg ≈ Pdc − Pout  (DC current constant).
    For Class AB/B: Pa_avg differs from Pdc − Pout because average
    DC current increases with signal level.
    """
    if half_swing < MIN_SWING_V:
        return None

    ug1_t = np.array([
        ug1_bias + half_swing * math.sin(2.0 * math.pi * i / N_PA_SAMPLES)
        for i in range(N_PA_SAMPLES)
    ])
    ll_fn, near = _signal_line(
        model, line_under_signal(model, load_line, ug1_bias, ug1_t, ug2),
        ug1_bias, ug2)

    ua_t, not_converged, max_residual_ma = _newton_solve_vec(
        lambda ua_arr, g_arr: model_load_current_array(
            model, ua_arr, g_arr, ug2),
        ll_fn, ug1_t, near(ug1_t), _DFT_NEWTON_MAX_ITER_SE,
    )
    # The circuit is solved with the load current; dissipation is an
    # anode quantity, so it is integrated with the anode current.
    _il_t, ia_t = _load_and_anode_current(model, ua_t, ug1_t, ug2)

    pa_avg_mw = float(np.mean(ua_t * ia_t))
    ia_avg = float(np.mean(ia_t))

    if not_converged:
        # Pa_avg is checked against Pa_max when picking the operating point:
        # a value from non-converged samples must carry a signal, as the
        # figures of a spectrum do.
        log.warning("compute_pa_avg: %d/%d samples did not converge "
                    "(max residual %.3g mA) — Pa_avg may be inaccurate",
                    not_converged, N_PA_SAMPLES, max_residual_ma)

    result: Dict = {
        "pa_avg_mw": pa_avg_mw,
        "ia_avg": ia_avg,
        "pa_peak_mw": float(np.max(ua_t * ia_t)),
        "ia_peak": float(np.max(ia_t)),
        "n_not_converged": not_converged,
    }

    if ub is not None and ub > 0 and ia_avg > 0:
        result["pdc_avg_mw"] = ub * ia_avg

    return result


def screen_current_curves(
    points: List[Dict], ug2_filter: Optional[float] = None,
) -> Dict[float, List[Dict]]:
    """The curves a screen current is read off at this level of the screen
    (``Q_WINDOW_UG2_V``), by their grid level."""
    read = [p for p in points if p.get("ig2") is not None
            and (ug2_filter is None
                 or abs((p.get("ug2") or 0.0) - ug2_filter) <= Q_WINDOW_UG2_V)]
    curves: Dict[float, List[Dict]] = {}
    for p in snap_grid_levels(read):
        curves.setdefault(p["ug1"], []).append(p)
    return curves


def screen_current_on(
    curves: Dict[float, List[Dict]], ug1_q: float, ua_q: float,
    past_the_end: bool = False,
) -> Optional[float]:
    """The screen current at a rest point, mA, read off the curves of the screen
    (:func:`screen_current_curves`) the way the anode current there is: along
    the curve of each grid level at the rest anode voltage, then between the two
    levels around the bias, or on along the last two for a bias just outside
    them. (The readings within a volt of the bias are no answer: the levels of a
    scan stand a volt apart, give or take the noise of the reading, and the
    hotter neighbour then raises the figure by a fifth.)

    ``None`` where nothing was read near the rest point: no curve that comes
    within ``Q_WINDOW_UA_V`` of it, a bias farther than ``Q_WINDOW_UG1_V``
    outside the levels. ``past_the_end``: a curve that ends farther short of
    the rest point is carried on to it, at no less than its last reading."""
    at_rest = []
    for level, curve in curves.items():
        current = _current_at(curve, ua_q, "ig2")
        if current is None and past_the_end:
            last = max(curve, key=lambda p: p["ua"])
            if ua_q > last["ua"]:
                current = max(last["ig2"],
                              _current_at(curve, ua_q, "ig2", math.inf) or 0.0)
        if current is not None:
            at_rest.append({"ug1": level, "ua": ua_q, "ia": current})
    levels = [p["ug1"] for p in at_rest]
    if not levels or not (
            min(levels) - Q_WINDOW_UG1_V <= ug1_q <= max(levels) + Q_WINDOW_UG1_V):
        return None
    return max(0.0, interp_intersection(at_rest, ug1_q)["ia"])


def compute_pg2(ug2: float, ig2_ma: float) -> float:
    """Screen grid dissipation: Pg2 = Ug2 × Ig2 (mW)."""
    return ug2 * ig2_ma


# So much of the way of a cycle has to lie between the grid voltages of the
# measured curves for a model to be compared with them.
_LEAST_OF_THE_WAY = 0.25


class TubeScreen:
    """What the screen of a measured tube takes at the rest points asked of
    it, and over a cycle of a signal, by its own curves: one answer for the
    panel, for "Auto Q" and for the optimizer, which asks it thousands of
    times.

    A screen on a supply of its own stands at the level the stage is computed
    at. One that was tied to its anode has no level: it goes where the anode
    goes, and the median of its readings is the voltage of no stage. A stage
    with a resistor in the lead of the screen, or a winding, holds it elsewhere
    than it was measured: there only the model of that stage knows its current.
    Past the end of the scan its figure is an estimate, as that of the anode is,
    and no lower than the last reading."""

    def __init__(self, points: Optional[List[Dict]]) -> None:
        self._points = points or []
        self._offset: Optional[float] = None
        if connection_shown_by(self._points) == TOPOLOGY_TRIODE_CONNECTED:
            self._offset = tracking_offset(self._points)
        self._curves: Dict[Optional[float], Dict[float, List[Dict]]] = {}
        self._surfaces: Dict[Optional[float], Optional[MeasuredSurface]] = {}

    def _curves_at(self, level: Optional[float]) -> Dict[float, List[Dict]]:
        key = level or None
        if key not in self._curves:
            self._curves[key] = screen_current_curves(self._points, key)
        return self._curves[key]

    def _surface_at(self, level: Optional[float]) -> Optional[MeasuredSurface]:
        """The current of the screen between its curves; ``None`` - it was not
        read."""
        key = level or None
        if key not in self._surfaces:
            self._surfaces[key] = MeasuredSurface.from_curves(
                [(grid, np.array([p["ua"] for p in curve]),
                  np.array([p["ig2"] for p in curve]))
                 for grid, curve in self._curves_at(level).items()])
        return self._surfaces[key]

    def beside_a_model(self, model: "TubeModelProtocol", cycle: Dict[str, List[float]],
                       level: float) -> Optional[Tuple[float, float]]:
        """Its current over the way of a cycle by its curves, and by the *model*
        of the tube: the mean of each, mA, at the voltage it was measured at,
        wherever the stage holds it. Where the curves end the anode is taken to
        stand at the end of them: over the knee it hardly tells on the screen.
        ``None`` - under a quarter of the way lies between their grids."""
        surface = self._surface_at(level)
        if surface is None:
            return None
        ua, grid = (np.asarray(cycle[name], dtype=float) for name in ("ua", KEY_GRID_CATHODE))
        between = (surface.levels[0] <= grid) & (grid <= surface.levels[-1])
        if np.mean(between) < _LEAST_OF_THE_WAY:
            return None
        grid = grid[between]
        ua = np.clip(ua[between], *surface.scan_span_at(grid))
        return (float(np.mean(surface.current(ua, grid))),
                float(np.mean(np.maximum(model_ig2_array(model, ua, grid, level), 0.0))))

    def volts(self, ua: float, level: Optional[float]) -> float:
        """Where it stands with the anode at ``ua``; 0 — the tube has no
        screen, or the stage none of its own."""
        if level:
            return level
        return 0.0 if self._offset is None else max(ua + self._offset, 0.0)

    def _held_at(self, ug1: float, ua: float, level: Optional[float],
                 model: Optional["TubeModelProtocol"]) -> Tuple[float, bool]:
        """Where the stage of the ``model`` holds it at this drive, and whether
        that is away from where its curves are of."""
        volts = self.volts(ua, level)
        held = getattr(model, "screen_voltage", None)
        if held is None or volts <= 0.0:
            return volts, False
        there = float(held(ua, ug1))
        # (0 - the stage has no supply for it: a screen on its anode goes with
        # it whatever holds the cathode. Taken for a voltage, that of a follower
        # drew nothing at rest, and the resistor of its bias was without it)
        elsewhere = there > 0.0 and abs(there - volts) > Q_WINDOW_UG2_V
        return (there, True) if elsewhere else (volts, False)

    def takes(self, ug1: float, ua: float, level: Optional[float],
              model: Optional["TubeModelProtocol"] = None) -> Optional[float]:
        """Its dissipation there, mW (0 — there is no screen); off the
        ``model`` where the curves give no current. ``None`` — neither of
        them tells."""
        current = self.current(ug1, ua, level, model)
        return None if current is None else compute_pg2(
            self._held_at(ug1, ua, level, model)[0], current)

    def current(self, ug1: float, ua: float, level: Optional[float],
                model: Optional["TubeModelProtocol"] = None) -> Optional[float]:
        """... its current, mA."""
        volts, elsewhere = self._held_at(ug1, ua, level, model)
        if volts <= 0.0:
            return 0.0
        # (its curves are of a voltage between grid and cathode; a winding in
        # the cathode puts the drive elsewhere)
        grid = ug1 if model is None else float(
            _grid_voltage_array(model, np.array([ua]), np.array([ug1]))[0])
        current = None if elsewhere else screen_current_on(
            self._curves_at(level), grid, ua, past_the_end=True)
        if current is None and model is not None:
            # (a model that knows no screen current gives none at a grid that
            # lets the tube conduct)
            current = max(float(model.ig2(ua, ug1, volts)), 0.0)
            if current <= 0.0 and float(model.ig2(ua, 0.0, volts)) <= 0.0:
                return None
        return current

    def takes_over(self, cycle: Dict[str, List[float]],
                   level: Optional[float]) -> Optional[float]:
        """Its dissipation averaged over a cycle (``KEY_CYCLE`` of the figures
        of the stage), mW: the current its curves give along the way of the
        tube, and that of the model the cycle was solved on where they give
        none: with no curves, past them, or where the screen leaves the level
        they were measured at. 0 — there is no screen, ``None`` — neither
        tells."""
        ua = np.asarray(cycle["ua"], dtype=float)
        volts = np.array([self.volts(float(u), level) for u in ua])
        moves = cycle.get(KEY_SCREEN_CATHODE)
        if moves is not None and np.max(np.abs(moves - volts)) > Q_WINDOW_UG2_V:
            return float(np.mean(np.multiply(moves, cycle["ig2"])))
        if not np.any(volts > 0.0):
            return 0.0
        surface = self._surface_at(level)
        of_the_model = np.asarray(cycle["ig2"], dtype=float) if "ig2" in cycle else None
        if surface is None:
            return None if of_the_model is None else float(np.mean(volts * of_the_model))
        grid = np.asarray(cycle[KEY_GRID_CATHODE], dtype=float)
        current = surface.current(ua, grid)
        if of_the_model is not None:
            # Below its first reading a curve has its knee, where the screen
            # takes what the anode no longer does, and over the highest grid
            # voltage there is no curve. Held there at the last reading, the
            # screen of a 6P1P in a pair was told 1.1 W of the 2.2 it took.
            first, _last = surface.scan_span_at(grid)
            unread = (ua < first) | (grid > surface.levels[-1])
            current = np.where(unread, np.maximum(current, of_the_model), current)
        return float(np.mean(volts * current))


# ─── Anode-voltage range of a model search ───────────────────────────

def model_ua_ceiling(points: List[Dict], ub: float) -> float:
    """Upper anode voltage for a search on a tube MODEL.

    The measured range — but never less than the supply voltage: the
    rest point of a transformer stage sits at the supply whether or not
    the scan went that far, and a model can be evaluated there. Stopping
    at the last measured anode voltage hides the rest point, and the
    search then falls back to a line that does not pass through it.
    """
    measured = max((p["ua"] for p in points), default=MODEL_UA_MAX_DEFAULT_V)
    return max(measured, ub)


# ─── HD method dispatcher ────────────────────────────────────────────

def _compute_hd(
    method: str,
    isects: List[Dict],
    model: Optional["TubeModelProtocol"],
    load_line: LoadLine,
    ug1_bias: Optional[float],
    half_swing: Optional[float] = None,
    ug2: float = 0.0,
    ub: Optional[float] = None,
    ua_max: Optional[float] = None,
    points: Optional[PointsOrCurves] = None,
    ug2_filter: Optional[float] = None,
) -> Optional[Dict]:
    """The figures of a swept point (:func:`single_ended_figures`), of a
    stage whose bias may not be given."""
    if method == HD_METHOD_DFT and model is None:
        # never in silence: the figures are not of the method asked for
        log.warning("_compute_hd: 'dft' requested without a model — "
                    "falling back to 5-point")
        method = HD_METHOD_5POINT
    if method == HD_METHOD_DFT and ug1_bias is None:
        # A model has no bias of its own, and at 0 V of the grid the tube is
        # fully open: the bias is derived the way the methods on the crossings
        # do it (the middle of their range).
        ug1s = [p["ug1"] for p in isects if "ug1" in p]
        if not ug1s:
            return None
        ug1_bias = (min(ug1s) + max(ug1s)) / 2.0
        log.warning("_compute_hd: dft without ug1_bias — derived "
                    "mid-range bias %.2f V from intersections",
                    ug1_bias)
    return single_ended_figures(
        method, isects, load_line, ug1_bias, half_swing, ub=ub, model=model,
        ug2=ug2, ua_max=ua_max, points=points, ug2_filter=ug2_filter)


class _LeftOut:
    """The swept points whose figures are not those of a working stage
    (:func:`figures_not_to_trust`) or not those of the swing the point
    asks for (the measured curves hold a smaller one there —
    ``SWEEP_SWING_HELD``): they are no rows of the sweep — a plot would
    draw them as a curve, a search would pick them as its best — and the
    sweep tells how many it left out and why (``LEFT_OUT_REASONS``): to
    the log, and to the caller that gave a list for the reasons."""

    def __init__(self, sweep: str, report_to: Optional[List[str]], *, read_by_nothing: str = "") -> None:
        """``read_by_nothing`` — why the method gives nothing at a point where
        the sweep has no other reason. Told beside the points that have figures:
        a sweep without one has the reason of its stage."""
        self._sweep = sweep
        self._report_to = report_to
        self._read_by_nothing = read_by_nothing
        self._unexplained = 0
        self._reasons: List[str] = []

    def takes(self, dist: Optional[Dict], *, unread: str = "") -> bool:
        """True when ``dist`` is no row of the sweep: nothing was
        computed, what was computed is not to be trusted, or it was
        computed at a smaller swing than the point asks for. ``unread`` —
        why nothing could be, where the sweep knows: over a swing the measured
        curves do not hold one method reads what they hold and says so, another
        reads nothing at all, and either way the point is left out for that."""
        if dist is None:
            if unread:
                self._reasons.append(unread)
            else:
                self._unexplained += 1
            return True
        reason = figures_not_to_trust(dist)
        if not reason and dist.get("manual_swing_clamped"):
            reason = SWEEP_SWING_HELD
        if not reason:
            return False
        self._reasons.append(reason)
        return True

    def told(self, rows: List[Dict]) -> List[Dict]:
        """``rows`` of the sweep, after telling what is not in them."""
        if rows and self._read_by_nothing:
            self._reasons += [self._read_by_nothing] * self._unexplained
        if self._reasons:
            log.warning(
                "%s: %d point(s) left out (%s); %d kept",
                self._sweep, len(self._reasons),
                ", ".join(sorted(set(self._reasons))), len(rows))
            if self._report_to is not None:
                self._report_to.extend(self._reasons)
        return rows


def _curves_hold(crossings: List[Dict], ug1_bias: Optional[float],
                 half_swing: Optional[float]) -> bool:
    """Whether the levels a stage crosses reach a swing of ``half_swing``
    around its bias, both ways."""
    if half_swing is None or ug1_bias is None:
        return True
    widest = stage_auto_drive_swing(crossings, ug1_bias) or 0.0
    return half_swing - widest <= SWING_HOLD_TOLERANCE_V


def _method_of_sweep(method: str,
                     model: Optional["TubeModelProtocol"]) -> str:
    """The method a whole sweep runs with. DFT needs a model; without
    one the sweep is a 5-point one, and that is said once a sweep — not
    once a point, a hundred times an analysis."""
    if method == HD_METHOD_DFT and model is None:
        log.warning("sweep: 'dft' requested without a model — the "
                    "sweep runs 5-point")
        return HD_METHOD_5POINT
    return method


def _evenly(first: float, last: float, steps: int) -> List[float]:
    """``steps`` values at even steps from ``first`` to ``last``."""
    return [first + (last - first) * i / max(steps - 1, 1) for i in range(steps)]


def _figures_of_a_row(dist: Dict) -> Dict:
    """What a row of a sweep shows of the figures read there. HD4 and HD5 are
    ``None`` where they were not read: five ordinates give neither, a polynomial
    none past those the levels in its swing allow."""
    return {
        "hd2": dist["hd2"],
        "hd3": dist["hd3"],
        "hd4": dist.get("hd4"),
        "hd5": dist.get("hd5"),
        "thd": dist["thd"],
        "pout_mw": dist["pout_mw"],
    }


# A row this near a point, as a share of the point, stands at it.
_AT_THE_ROW_SHARE = 1e-9
# The places after the point the field of a load holds, kOhm: of a load found
# between two of its steps the panel shows the figures of another one.
LOAD_DECIMALS = 2


def _swing_held_from(
    half_swing: Optional[float], swing_at: Optional[float],
    read: Callable[[float], Optional[Dict]],
) -> Tuple[Optional[float], bool]:
    """``(swing, there is one)`` — the swing a load sweep reads every load
    at: the swing set (one too small to read has no rows anywhere), else —
    with the load of the swept stage given (``swing_at``) — the swing
    ``read`` takes at that load when none is set (the widest it allows).
    One swing for every load: left to its own
    widest at each load, every load is read at another swing, and the
    rows are those of different stages; held to one, a load that does not
    hold it is left out (``SWEEP_SWING_HELD``). A stage with no figures at
    its own load has no swing to hold: ``(None, False)`` — the sweep has
    no rows, and the reason is the one the stage gives at its load."""
    if half_swing or swing_at is None:
        return half_swing, True
    swing = (read(swing_at) or {}).get("half_swing")
    if swing is None:
        log.warning("load sweep: the stage has no figures at its own load "
                    "%.3g kΩ — no swing of the stage to hold, no rows",
                    swing_at)
        return None, False
    return float(swing), True


def swept_loads(ra_min: float, ra_max: float, steps: int,
                include: Sequence[float] = ()) -> List[float]:
    """The loads a load sweep reads: ``steps`` of them evenly from
    ``ra_min`` to ``ra_max``, each where the field of a load can stand
    (``LOAD_DECIMALS``) and each once — a range of one load is that load, not
    a hundred of it — and every load of ``include`` among them in
    its order, wherever it lies — unless a load already stands at it (an
    ulp off is at it). Which loads a sweep must hold is the caller's to
    decide: a range bounded by absolute limits still holds the load of the
    stage, a range set by its factors to look elsewhere does not."""
    scale = 10 ** LOAD_DECIMALS
    lowest = math.ceil(ra_min * scale * (1.0 - _AT_THE_ROW_SHARE))
    highest = math.floor(ra_max * scale * (1.0 + _AT_THE_ROW_SHARE))
    # (a range that lies between two steps of the field: its own end)
    loads = [ra_min] if lowest > highest else list(dict.fromkeys(
        min(max(round(load * scale), lowest), highest) / scale
        for load in _evenly(ra_min, ra_max, steps)))
    for load in include:
        near = _AT_THE_ROW_SHARE * max(1.0, abs(load))
        if not any(abs(ra - load) <= near for ra in loads):
            loads.append(load)
    return sorted(loads)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def read_sweep_at(rows: List[Dict], axis: str, at: float) -> Optional[Dict]:
    """The figures of a sweep at ``at`` of its ``axis`` (``"half_swing"``,
    ``"ra"``): the row standing there, else the two rows around it read
    straight between them — as the curves of the sweep are drawn. None
    outside the rows: the nearest row is the figure of another point.

    A figure one of the two rows lacks (None: a third harmonic not read)
    is not read between them, and a THD of the second harmonic alone in
    either row (``KEY_HD3_NOT_READ``) is that between them too.
    """
    ordered = sorted((row for row in rows if _is_number(row.get(axis))),
                     key=lambda row: row[axis])
    # a row an ulp off the point stands at it: the last swing of a sweep,
    # start + span × 1.0, is the swing of the panel but for rounding
    near = _AT_THE_ROW_SHARE * max(1.0, abs(at))
    for row in ordered:
        if abs(row[axis] - at) <= near:
            return dict(row)
    for left, right in zip(ordered, ordered[1:]):
        if left[axis] < at < right[axis]:
            share = (at - left[axis]) / (right[axis] - left[axis])
            between = {key: low + (right[key] - low) * share
                       for key, low in left.items()
                       if _is_number(low) and _is_number(right.get(key))}
            between[KEY_HD3_NOT_READ] = bool(
                left.get(KEY_HD3_NOT_READ) or right.get(KEY_HD3_NOT_READ))
            return between
    return None


# ─── Sweeps ───────────────────────────────────────────────────────────

def sweep_amplitude(
    points: List[Dict],
    load_line: LoadLine,
    ug1_bias: float,
    ug2_filter: Optional[float] = None,
    steps: int = 40,
    model: Optional["TubeModelProtocol"] = None,
    model_ug2: float = 0.0,
    hd_method: str = HD_METHOD_5POINT,
    settle: Optional[SettleFn] = None,
    left_out: Optional[List[str]] = None,
    at_least: float = 0.0,
) -> List[Dict]:
    """THD vs Pout — sweep signal amplitude.

    Sweep half_swing from MIN_SWEEP_SWING_V as far as the levels of the
    scan reach (``KEY_SWING_REACH`` of the headroom; on measured curves whose
    line a signal moves — as far as they hold it there), on a model no less
    far than ``at_least`` — the swing the figures of the stage are read at:
    a model is computed past the last level, and has figures at a bias that
    leaves the levels no room.
    At each step computes HD2, HD3, THD, Pout.

    ``settle`` — the stage is taken as SETTLED under each swing (a
    bypassed screen resistor under a signal that lasts): called with
    the half-swing, it returns the stage model of that state, ``None``
    where there is none (the swing is left out). The swings themselves
    stay those of ``model``, so the two sweeps share an axis.

    ``left_out`` — a list the sweep adds to: why each point it computed
    is not among the rows (``UNTRUSTED_REASONS``). Every sweep of this
    module takes it.
    """
    def crossings(stage: "TubeModelProtocol") -> List[Dict]:
        return find_stage_intersections(
            stage, load_line, ug1_values, ug2=model_ug2,
            ua_range=(MODEL_UA_MIN_V, ua_max),
            ug1_bias=ug1_bias,
        )

    ua_max: Optional[float] = None
    curves: Optional[CurvesOfATube] = None
    if model is not None:
        ug1_values = grid_levels(points)
        ua_max = model_ua_ceiling(points, load_line.ub)
        isects = crossings(model)
    else:
        curves = CurvesOfATube(points, ug2_filter)
        isects = find_intersections(curves, load_line, ug1_bias=ug1_bias)
    if len(isects) < 3:
        return []

    if model is None and isinstance(load_line, TransformerLoadLine):
        max_sw = MeasuredStage(curves, load_line, ug1_bias).widest_swing()
    else:
        headroom = compute_headroom(isects, ug1_bias)
        max_sw = headroom[KEY_SWING_REACH] if headroom else 0.0
    if model is not None:
        max_sw = max(max_sw, at_least)
    if max_sw < MIN_SWEEP_SWING_V:
        return []

    results: List[Dict] = []
    out = _LeftOut("amplitude sweep", left_out)
    settled = settle is not None and model is not None
    hd_method = _method_of_sweep(hd_method, model)

    for hs in _evenly(MIN_SWEEP_SWING_V, max_sw, steps):
        stage, stage_isects = model, isects
        if settled:
            stage = settle(hs)
            if stage is None:
                continue
            stage_isects = crossings(stage)
        dist = _compute_hd(
            hd_method, stage_isects, stage, load_line, ug1_bias,
            half_swing=hs, ug2=model_ug2, ub=None, ua_max=ua_max,
            points=curves,
        )
        if out.takes(dist):
            continue
        results.append({
            "half_swing": hs,
            **_figures_of_a_row(dist),
            # the readout of a row says what its THD is made of
            KEY_HD3_NOT_READ: bool(dist.get(KEY_HD3_NOT_READ)),
        })

    return out.told(results)


def sweep_ra(
    points: List[Dict],
    ub: float,
    ra_min: float = 0.5,
    ra_max: float = 50.0,
    ug1_bias: Optional[float] = None,
    half_swing: Optional[float] = None,
    ug2_filter: Optional[float] = None,
    steps: int = 60,
    model: Optional["TubeModelProtocol"] = None,
    model_ug2: float = 0.0,
    transformer: bool = False,
    ra_dc: float = 0.05,
    hd_method: str = HD_METHOD_5POINT,
    coupling: Optional[StageCoupling] = None,
    left_out: Optional[List[str]] = None,
    recorded_mode: Optional[str] = None,
    swing_at: Optional[float] = None,
    include: Sequence[float] = (),
) -> List[Dict]:
    """HD/Pout vs Ra — sweep load resistance.

    Args:
        transformer: if True, sweep with TransformerLoadLine (AC through
            Q-point) instead of ResistiveLoadLine. Requires ``ug1_bias``.
        ra_dc: DC winding resistance for transformer mode (kOhm).
        hd_method: "5point", "chebyshev", or "dft".
        coupling: windings of a transformer stage. ``model`` must be the
            stage model built from the SAME coupling: the swept ``ra``
            stays the impedance of the anode winding, and every load
            line is the one the tube sees through that coupling.
        recorded_mode: the mode the run of ``points`` recorded, where the
            caller keeps it — the gain and Zout of every row are read off
            the curves as those of the stage are
            (``compute_stage_params``).
        swing_at: the load of the stage being swept. With no swing set,
            the swing it reads there is held at every load
            (:func:`_swing_held_from`).
        include: loads the swept loads must hold (:func:`swept_loads`)
            — the stage's own, for a tool that picks the best of them
            (left between two nodes, a pick moves off a load no swept
            load beats), and the loads of another sweep whose least it
            must not fall behind.
    """
    results: List[Dict] = []
    # (with fewer than three measured levels inside the swing there is nothing
    # to read; a model has as many as it is asked for)
    out = _LeftOut("load sweep", left_out, read_by_nothing="" if model is not None else SWEEP_FEW_LEVELS)
    hd_method = _method_of_sweep(hd_method, model)
    circuit = CIRCUIT_SE_XFMR if transformer else CIRCUIT_SE
    # the gain and Zout of a row are read off the screen level its
    # crossings stand on: the curves of several levels, gathered by their
    # grid voltage, make no curve
    stage_points = _apply_ug2_filter(points, ug2_filter, "sweep_ra")
    ua_max: Optional[float] = None
    ug1_values: List[float] = []
    curves = CurvesOfATube(points, ug2_filter) if model is None else None
    if model is not None:
        ug1_values = grid_levels(points)
        ua_max = model_ua_ceiling(points, ub)

    def stage_at(ra: float, swing: Optional[float]) -> Tuple[
            LoadLine, Optional["TubeModelProtocol"], List[Dict],
            Optional[Dict]]:
        """The line, the model, the crossings and the figures at ``ra``."""
        ll: LoadLine = build_stage_load_line(
            circuit, ub, ra, ra_dc=ra_dc, coupling=coupling)
        # a bypassed screen resistor holds the drop of the rest current,
        # and the rest point moves with the load
        at_rest = (stage_at_rest(model, ll, ug1_bias)
                   if ug1_bias is not None else model)
        if at_rest is not None:
            isects = find_stage_intersections(
                at_rest, ll, ug1_values, ug2=model_ug2,
                ua_range=(MODEL_UA_MIN_V, ua_max),
                ug1_bias=ug1_bias,
            )
        else:
            isects = find_intersections(curves, ll, ug1_bias=ug1_bias)
        return ll, at_rest, isects, _compute_hd(
            hd_method, isects, at_rest, ll, ug1_bias,
            half_swing=swing, ug2=model_ug2, ub=ub, ua_max=ua_max,
            points=curves)

    half_swing, has_swing = _swing_held_from(
        half_swing, swing_at, lambda ra: stage_at(ra, None)[3])
    if not has_swing:
        return out.told(results)
    for ra in swept_loads(ra_min, ra_max, steps, include):
        ll, at_rest, isects, dist = stage_at(ra, half_swing)
        held = model is not None or _curves_hold(isects, ug1_bias, half_swing)
        if out.takes(dist, unread="" if held else SWEEP_SWING_HELD):
            continue
        stage = compute_stage_params(
            with_the_rest_point(isects, at_rest, ll, ug1_bias, model_ug2),
            ll, ug1_bias=ug1_bias, points=stage_points,
            model=at_rest, model_ug2=model_ug2, coupling=coupling,
            recorded_mode=recorded_mode)
        results.append({
            "ra": ra,
            # the swing the row was read at: one for the whole sweep
            "half_swing": dist["half_swing"],
            **_figures_of_a_row(dist),
            KEY_HD3_NOT_READ: bool(dist.get(KEY_HD3_NOT_READ)),
            # (None: the curves did not give the slopes of the tube there)
            "gain": stage["gain"] if stage else None,
            "zout": stage["zout"] if stage else None,
            "pa_mw": dist["ua_0"] * dist["ia_0"],
        })
    return out.told(results)


def sweep_ra_pp(
    points: List[Dict],
    ub: float,
    raa_min: float,
    raa_max: float,
    ug1_bias: float,
    half_swing: Optional[float] = None,
    ug2_filter: Optional[float] = None,
    steps: int = 60,
    points_b: Optional[List[Dict]] = None,
    left_out: Optional[List[str]] = None,
    swing_at: Optional[float] = None,
    ra_dc: float = PushPullLoadLine.ra_dc,
    hd_method: str = HD_METHOD_5POINT,
) -> List[Dict]:
    """THD/Pout vs Ra_aa for PP, on the measured composite: ``hd_method`` -
    one of those that read it.

    ``swing_at`` — the Ra_aa of the
    swept stage: with no swing set, the swing read there is held at
    every load (:func:`_swing_held_from`). ``ra_dc`` — the resistance of
    one half of its winding, kOhm: it moves the rest point of both tubes.
    """
    figures = compute_distortion_chebyshev_pp if hd_method == HD_METHOD_CHEBYSHEV else pp_distortion
    rows: List[Dict] = []
    out = _LeftOut("load sweep of a pair", left_out, read_by_nothing=SWEEP_FEW_LEVELS)
    # the measured surfaces do not depend on the load: one pair for all
    surfaces = build_pair_surfaces(points, points_b, ug2_filter)

    def pair_at(raa: float, swing: Optional[float]) -> Optional[Dict]:
        return figures(points, PushPullLoadLine(ub, ra_aa=raa, ra_dc=ra_dc),
                       ug1_bias, points_b=points_b, half_swing=swing,
                       ug2_filter=ug2_filter, surfaces=surfaces)

    half_swing, has_swing = _swing_held_from(
        half_swing, swing_at, lambda raa: pair_at(raa, None))
    if not has_swing:
        return out.told(rows)
    for raa in _evenly(raa_min, raa_max, steps):
        d = pair_at(raa, half_swing)
        if out.takes(d):
            continue
        rows.append({"ra": raa, "hd2": d["hd2"], "hd3": d["hd3"],
                     "thd": d["thd"], "pout_mw": d["pout_mw"],
                     "half_swing": d["half_swing"]})
    return out.told(rows)


# What the screens of the tubes of a pair take over the cycle of its figures, mW:
# of tube A and of tube B; ``None`` - nobody knows, or there is no such tube.
ScreensFn = Callable[[Dict], Tuple[Optional[float], Optional[float]]]


def _swing_of_a_pair(half_swing: float, dist: Dict, screens: Optional[ScreensFn]) -> Dict:
    """A row of the amplitude sweep of a pair: the figures of the pair, and
    what the anode and the screen of each of its tubes take at that swing - in
    class AB the more the wider it is."""
    pg2_a, pg2_b = (None, None) if screens is None else screens(dist)
    return {
        "half_swing": half_swing,
        **_figures_of_a_row(dist),
        "balance_error": dist["balance_error"],
        "pa_avg_mw": dist["pa_avg_mw"],
        KEY_PA_AVG_TUBE_B: dist.get(KEY_PA_AVG_TUBE_B),
        KEY_PG2_AVG: pg2_a,
        KEY_PG2_AVG_TUBE_B: pg2_b,
    }


# The columns of such rows an electrode of the two tubes has.
ANODES_OF_A_PAIR = ("pa_avg_mw", KEY_PA_AVG_TUBE_B)
SCREENS_OF_A_PAIR = (KEY_PG2_AVG, KEY_PG2_AVG_TUBE_B)


def swing_over_the_card(
    rows: List[Dict], limits_mw: Tuple[float, float], electrodes: Tuple[str, str] = ANODES_OF_A_PAIR,
    at_rest_mw: Tuple[Optional[float], Optional[float]] = (None, None),
) -> Optional[float]:
    """The swing from which on a tube of a pair takes more than its card
    allows, off the ``rows`` of its amplitude sweep: 0 - at rest already (a stage
    over its card before there is any signal looked cleaner than one a wide swing
    takes there), ``None`` - at none. Of the two values: tube A, tube B.
    ``limits_mw`` - 0, not known; ``electrodes`` - whose power it is, by its
    columns; ``at_rest_mw`` - what they take at rest, ``None`` where nobody
    knows (the first swing of the rows is the least one that can be told)."""
    found = []
    for key, limit, rest_mw in zip(electrodes, limits_mw, at_rest_mw):
        taken = [(row["half_swing"], row[key]) for row in rows if row.get(key) is not None]
        if rest_mw is not None:
            taken.insert(0, (0.0, rest_mw))
        if limit <= 0.0 or not taken:
            continue
        if taken[0][1] > limit:
            found.append(taken[0][0])
        found += [at + (to - at) * (limit - below) / (above - below)
                  for (at, below), (to, above) in zip(taken, taken[1:]) if below <= limit < above]
    return min(found, default=None)


def sweep_pp_amplitude_model(
    model: "TubeModelProtocol",
    load_line: PushPullLoadLine,
    ug1_bias: float,
    ug2: float = 0.0,
    max_swing: float = 0.0,
    steps: int = 40,
    hd_method: str = HD_METHOD_DFT,
    settle: Optional[SettleFn] = None,
    left_out: Optional[List[str]] = None,
    screens: Optional[ScreensFn] = None,
) -> List[Dict]:
    """THD vs Pout sweep of a push-pull stage computed from the model.

    Twin of :func:`sweep_pp_amplitude` for a stage the measured
    composite cannot describe: with a screen tap or a cathode winding
    the electrodes follow the anode, and only the joint solve of the
    stage model reproduces that. ``max_swing`` is the largest drive to
    sweep to (the caller's headroom). Same row format as the data twin.
    ``settle`` — as in :func:`sweep_amplitude`; ``screens`` — what tells the power
    of the screens of a row (none — it has none).
    """
    if max_swing < MIN_SWEEP_SWING_V:
        return []
    solver = (compute_distortion_chebyshev_pp_model
              if hd_method == HD_METHOD_CHEBYSHEV
              else compute_distortion_dft_pp)
    results: List[Dict] = []
    out = _LeftOut("amplitude sweep of a pair on its model", left_out)
    for hs in _evenly(MIN_SWEEP_SWING_V, max_swing, steps):
        stage = model if settle is None else settle(hs)
        if stage is None:
            continue
        dist = solver(stage, load_line, ug1_bias, half_swing=hs, ug2=ug2)
        if out.takes(dist):
            continue
        results.append(_swing_of_a_pair(hs, dist, screens))
    return out.told(results)


def sweep_pp_amplitude(
    points_a: List[Dict],
    load_line: PushPullLoadLine,
    ug1_bias: float,
    points_b: Optional[List[Dict]] = None,
    ug2_filter: Optional[float] = None,
    steps: int = 40,
    left_out: Optional[List[str]] = None,
    hd_method: str = HD_METHOD_5POINT,
    screens: Optional[ScreensFn] = None,
) -> List[Dict]:
    """THD vs Pout sweep for push-pull stage, its rows as
    :func:`_swing_of_a_pair` gives them.
    Two tubes alike are solved once, and every swing is read off that one
    composite; two different ones come to stand by the swing, and are solved
    at each. ``hd_method`` — the one the figures of the stage are read by: five
    ordinates know nothing of the fifth harmonic, which a pair may have the most
    of. ``screens`` — as of :func:`sweep_pp_amplitude_model`.
    """
    surfaces = build_pair_surfaces(points_a, points_b, ug2_filter)
    figures = chebyshev_on_composite if hd_method == HD_METHOD_CHEBYSHEV else five_point_on_composite

    def composite(half_swing: Optional[float] = None,
                  near_ma: Optional[float] = None) -> Optional[Composite]:
        return composite_on_load(
            points_a, points_b, load_line, ug1_bias=ug1_bias, ug2_filter=ug2_filter,
            surfaces=surfaces, half_swing=half_swing, near_ma=near_ma)

    pair = composite()
    if pair is None or len(pair.points) < LEAST_POINTS:
        return []
    max_swing = min(abs(ug1_bias - pair.points[0]["ug1"]),
                    abs(pair.points[-1]["ug1"] - ug1_bias))
    if max_swing < MIN_SWEEP_SWING_V:
        return []

    results: List[Dict] = []
    direct: List[float] = []
    out = _LeftOut("amplitude sweep of a pair on its curves", left_out)
    for hs in _evenly(MIN_SWEEP_SWING_V, max_swing, steps):
        if points_b is not None:
            # (the direct current goes smoothly from one swing to the next)
            pair = composite(hs, (
                2.0 * direct[-1] - direct[-2] if len(direct) > 1 else None))
            direct.append(0.0 if pair is None else pair.direct_ma)
        dist = None if pair is None else figures(pair, load_line, ug1_bias, hs)
        if out.takes(dist):
            continue
        results.append(_swing_of_a_pair(hs, dist, screens))
    return out.told(results)
