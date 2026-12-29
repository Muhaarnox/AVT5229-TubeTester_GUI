"""Where the tube of a stage rests: on its measured curves, and on its model.

Pure logic; no Qt.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

from lm19.amplifier.constants import (
    BIAS_MATCH_TOLERANCE_V,
    BISECT_CONVERGENCE_V,
    RA_DC_NEAR_ZERO_KOHM,
    REST_AT_LAST_READING_V,
)
from lm19.amplifier.loadlines import LoadLine, TransformerLoadLine
from lm19.amplifier.measured_surface import MeasuredCurve
from lm19.amplifier.roots import _chord_root
from lm19.amplifier.stage_points import _leaned_on, _refer_to_drive, interp_intersection
from lm19.amplifier.tube_curves import (
    CurvesOfATube,
    PointsOrCurves,
    _met_between_readings,
)
from lm19.constants import (
    BISECT_MAX_ITER,
    BISECT_TOLERANCE_V,
    MODEL_UA_MIN_V,
    UG1_ROUND,
)
from lm19.tube_model_base import model_load_current, model_load_current_array

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol


# ─── On measured curves ──────────────────────────────────────────────────

@dataclass(frozen=True)
class RestOnCurves:
    """The rest point of a transformer stage as read off measured curves.

    Attributes:
        ua, ia: The rest point, V and mA.
        outside_v: Volts by which the reading lies outside the anode
            voltages the curve it leans on was scanned at (the farther
            of two, when the bias is read between two levels); 0 inside
            the scan.
    """

    ua: float
    ia: float
    outside_v: float = 0.0

    @property
    def beyond_scan(self) -> bool:
        """Read off the continuation of a curve: an estimate."""
        return self.outside_v > REST_AT_LAST_READING_V


def data_rest_point(
    points: PointsOrCurves,
    load_line: LoadLine,
    ug1_bias: float,
    ug2_filter: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Rest point ``(ua, ia)`` of a transformer stage read off the
    MEASURED curves — the one place the data methods get it from (see
    :func:`rest_on_curves`)."""
    rest = rest_on_curves(points, load_line, ug1_bias, ug2_filter)
    return None if rest is None else (rest.ua, rest.ia)


def rest_on_curves(
    points: PointsOrCurves,
    load_line: LoadLine,
    ug1_bias: float,
    ug2_filter: Optional[float] = None,
) -> Optional[RestOnCurves]:
    """Rest point of a transformer stage read off the MEASURED curves,
    with how far outside their scan it was read; ``None`` when the
    curves give none.

    Without cathode feedback it is the DC line crossed with the curve
    of the bias — read between the two levels that enclose it
    (``_dc_rest``). With feedback
    the grid at rest sits below the bias by the DC voltage of the
    cathode winding, so no single curve is the right one: every curve is
    crossed with the DC line, the crossings are referred to the drive
    axis, and the rest point is read at the bias. A cathode follower
    (``feedback_at_rest``) is biased by its grid-to-cathode voltage: its
    rest point is read between the measured levels themselves.

    Either way a curve the scan cut short is crossed on its
    continuation (:func:`_dc_crossing_on_curve`). The winding carries the
    current of the load; the point is handed out with that of the anode.
    """
    tube = CurvesOfATube.of(points, ug2_filter)
    rest = _rest_of_the_load(tube, load_line, ug1_bias)
    if rest is None or tube.load_per_anode == 1.0:
        return rest
    return replace(rest, ia=rest.ia / tube.load_per_anode)


# Where a crossing of the DC line keeps how it was read (its curve's
# scan against the crossing) on its way through the drive axis.
_KEY_READ = "_dc_read"


def _rest_of_the_load(
    tube: CurvesOfATube, load_line: LoadLine, ug1_bias: float,
) -> Optional[RestOnCurves]:
    """... with the current of the load."""
    ub, ra_dc = load_line.ub, load_line.ra_dc
    if not load_line.feedback or ra_dc < RA_DC_NEAR_ZERO_KOHM:
        return _dc_rest(tube, ub, ra_dc, ug1_bias)
    crossings: List[Dict] = []
    for level, ua_arr, ia_arr in tube.curves:
        found = _dc_crossing_on_curve(ua_arr, ia_arr, ub, ra_dc, tube.whole_at(level))
        if found is not None:
            crossings.append({"ug1": level, "ua": found.ua, "ia": found.ia,
                              _KEY_READ: found})
    crossings.sort(key=lambda p: p["ug1"])
    if not load_line.feedback_at_rest:
        # the drive is grid to ground: the bias is not a measured level
        _refer_to_drive(crossings, load_line)
    # else: the bias IS the grid-to-cathode voltage at rest — the rest
    # point lies between the two curves that enclose it
    if len(crossings) < 2:
        return None
    rest = interp_intersection(crossings, ug1_bias)
    if rest is None:
        return None
    leaned = max((p[_KEY_READ] for p in _leaned_on(crossings, ug1_bias)),
                 key=lambda q: q.outside_v)
    return RestOnCurves(rest["ua"], max(rest["ia"], 0.0),
                        leaned.outside_v)


def _dc_rest(
    tube: CurvesOfATube, ub: float, ra_dc: float, ug1_bias: float,
) -> Optional[RestOnCurves]:
    """DC rest point of a transformer-coupled stage off measured curves.

    The DC load line has very low slope (Ra_dc is winding resistance).
    The Q-point is where the tube curve at ug1_bias intersects this line.
    For very low Ra_dc, Ua_q ≈ Ub.

    A bias that stands on a measured level is read off that curve. A
    bias between two levels — off the curves of BOTH: the two crossings
    joined by a straight line in the grid voltage. The curve of the
    nearer level alone is the rest point of another bias (half a step
    of the scan away at worst). Outside the measured levels the nearest
    one is all there is.
    """
    # a scan holds hundreds of points on a dozen levels: round each once
    ug1_levels = sorted({round(u, UG1_ROUND)
                         for u in {p["ug1"] for p in tube.points}})
    if not ug1_levels:
        return None
    ug1_near = min(ug1_levels, key=lambda u: abs(u - ug1_bias))
    below = [u for u in ug1_levels if u <= ug1_bias]
    above = [u for u in ug1_levels if u >= ug1_bias]
    if (abs(ug1_near - ug1_bias) < BIAS_MATCH_TOLERANCE_V
            or not below or not above):
        return _dc_rest_on_level(tube, ug1_near, ub, ra_dc)
    low, high = below[-1], above[0]
    q_low = _dc_rest_on_level(tube, low, ub, ra_dc)
    q_high = _dc_rest_on_level(tube, high, ub, ra_dc)
    if q_low is None or q_high is None:
        return _dc_rest_on_level(tube, ug1_near, ub, ra_dc)
    share = (ug1_bias - low) / (high - low)
    leaned = max((q_low, q_high), key=lambda q: q.outside_v)
    return RestOnCurves(q_low.ua + share * (q_high.ua - q_low.ua),
                        q_low.ia + share * (q_high.ia - q_low.ia),
                        leaned.outside_v)


def _dc_rest_on_level(
    tube: CurvesOfATube, level: float, ub: float, ra_dc: float,
) -> Optional[RestOnCurves]:
    """Where the DC line of a transformer stage crosses the measured
    curve of one grid ``level`` — beyond the scan of the curve along its
    continuation (:func:`_dc_crossing_on_curve`); the current floored at
    zero."""
    of_the_level = {
        u for u in {p["ug1"] for p in tube.points}
        if abs(round(u, UG1_ROUND) - level) < BIAS_MATCH_TOLERANCE_V}
    bias_pts = sorted((p for p in tube.points if p["ug1"] in of_the_level),
                      key=lambda p: p["ua"])
    if len(bias_pts) < 2:
        return None
    if ra_dc < RA_DC_NEAR_ZERO_KOHM:
        return _at_the_supply(bias_pts, ub, tube.whole_at(level))
    found = _dc_crossing_on_curve(
        np.array([p["ua"] for p in bias_pts], dtype=float),
        np.array([p["ia"] for p in bias_pts], dtype=float),
        ub, ra_dc, tube.whole_at(level))
    if found is None:
        return None
    return RestOnCurves(found.ua, max(found.ia, 0.0), found.outside_v)


def _at_the_supply(
    curve: List[Dict], ub: float, whole: Optional[MeasuredCurve],
) -> Optional[RestOnCurves]:
    """The rest point on a winding of no resistance: a measured curve (its
    readings by anode voltage) read at the supply voltage — outside its scan
    along its continuation (``whole``), as a pair is."""
    for one, next_one in zip(curve, curve[1:]):
        ua0, ia0 = one["ua"], one["ia"]
        ua1, ia1 = next_one["ua"], next_one["ia"]
        if ua0 <= ub <= ua1:
            t = (ub - ua0) / (ua1 - ua0) if ua1 != ua0 else 0.5
            return RestOnCurves(ub, max(ia0 + t * (ia1 - ia0), 0.0))
    if whole is None:
        return None
    return RestOnCurves(ub, whole.current(ub), max(whole.outside_scan(ub), 0.0))


def _dc_crossing_on_curve(
    ua_arr: np.ndarray, ia_arr: np.ndarray, ub: float, ra_dc: float,
    whole: Optional[MeasuredCurve],
) -> Optional[RestOnCurves]:
    """Where the DC line of a transformer stage meets ONE measured curve
    (readings sorted by anode voltage); the current is as read, not
    floored.

    The first crossing between readings — as any load line is crossed.
    None there: the crossing on the continuation of the curve beyond its
    scan (``whole``, the rule a pair's surfaces follow). A
    hot curve the scan cut short at its dissipation limit still has its
    rest point where the winding puts it — at the supply voltage less a
    small drop — and the stage would otherwise have none.
    """
    met = _met_between_readings(ua_arr, ia_arr, (ub - ua_arr) / ra_dc)
    if met is not None:
        return RestOnCurves(*met)
    ua = None if whole is None else _dc_root_beyond(whole, ub, ra_dc)
    if ua is None:
        return None
    return RestOnCurves(ua, whole.current(ua),
                        max(whole.outside_scan(ua), 0.0))


def _dc_root_beyond(
    curve: MeasuredCurve, ub: float, ra_dc: float,
) -> Optional[float]:
    """Anode voltage where the DC line ``(ub - ua) / ra_dc`` meets the
    continuation of ``curve`` beyond its scan; ``None`` when the line
    meets the curve inside the scan or at no positive voltage.

    Outside the scan the curve never falls with the anode voltage and the
    line always does, so the crossing is bracketed and unique.
    """
    def excess(ua: float) -> float:
        return curve.current(ua) - (ub - ua) / ra_dc

    first, last = float(curve.ua[0]), curve.scanned_to
    if excess(last) < 0.0:
        # the curve stays under the line to the end of its scan; at the
        # supply voltage the line carries no current
        lo, hi = last, ub
    elif excess(first) > 0.0:
        # ...over it from the start: the line rises to the current of
        # the first reading below it
        lo, hi = ub - ra_dc * float(curve.ia[0]), first
    else:
        return None
    f_lo, f_hi = excess(lo), excess(hi)
    for _ in range(BISECT_MAX_ITER):
        if hi - lo < BISECT_TOLERANCE_V:
            break
        mid = (lo + hi) / 2.0
        f_mid = excess(mid)
        if f_mid > 0.0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    ua = float(_chord_root(np.array([lo]), np.array([hi]),
                           np.array([f_lo]), np.array([f_hi]))[0])
    return ua if ua >= 0.0 else None


# ─── On a tube model ─────────────────────────────────────────────────────

# Anode voltages up to the supply the rest point is first looked for between.
_REST_SEARCH_POINTS = 200


def _find_model_dc_q_point(
    model: "TubeModelProtocol",
    ub: float,
    ra_dc: float,
    ug1_bias: float,
    ug2: float,
) -> Optional[Tuple[float, float]]:
    """Find DC Q-point using tube model (not measurement data).

    For low Ra_dc, Ua_q ≈ Ub; for higher Ra_dc, bisects to find crossing.
    The tube rests at the supply or below it: that is the range searched,
    wherever its curves were measured.

    Returns ``(ua_q, i_q)`` where ``i_q`` is the LOAD current at rest —
    the current the winding carries, hence the one the AC line of the
    stage passes through. For a bare model it is the anode current; a
    caller that needs the anode current of a coupled model (a plotted Q
    marker, dissipation) asks the model for it at ``ua_q``.
    """
    def current(ua: float) -> float:
        return model_load_current(model, ua, ug1_bias, ug2)

    if ra_dc < RA_DC_NEAR_ZERO_KOHM:
        return ub, max(current(ub), 0.0)

    # One vectorized pass over the anode voltages brackets the crossing
    # (this search runs for every load of a sweep and every grid point
    # of the optimizer); the bisection inside the bracket is scalar.
    ua_arr = np.linspace(min(MODEL_UA_MIN_V, ub), ub, _REST_SEARCH_POINTS)
    resid = (np.asarray(model_load_current_array(
        model, ua_arr, ug1_bias, ug2), dtype=float)
        - (ub - ua_arr) / ra_dc)
    crossing = np.nonzero(
        (resid[:-1] * resid[1:] <= 0)
        & ((resid[:-1] != 0) | (resid[1:] != 0)))[0]
    if crossing.size == 0:
        return None
    first = int(crossing[0])
    lo, hi = float(ua_arr[first]), float(ua_arr[first + 1])
    d_lo = current(lo) - (ub - lo) / ra_dc
    for _ in range(BISECT_MAX_ITER):
        mid = (lo + hi) / 2
        d_mid = current(mid) - (ub - mid) / ra_dc
        if d_lo * d_mid <= 0:
            hi = mid
        else:
            lo, d_lo = mid, d_mid
        if hi - lo < BISECT_CONVERGENCE_V:
            break
    ua_q = (lo + hi) / 2
    return ua_q, max(current(ua_q), 0.0)


def _model_at_rest(
    model: "TubeModelProtocol", load_line: LoadLine, ug1_bias: float,
    ug2: float,
) -> Optional[Dict]:
    """The rest point of a transformer stage by its model, with the anode
    current; ``None`` for any other line (the tube rests on it) and for a
    model that gives none."""
    if not isinstance(load_line, TransformerLoadLine):
        return None
    rest = _find_model_dc_q_point(
        model, load_line.ub, load_line.ra_dc, ug1_bias, ug2)
    if rest is None:
        return None
    return {"ug1": ug1_bias, "ua": rest[0],
            "ia": max(float(model.ia(rest[0], ug1_bias, ug2)), 0.0)}
