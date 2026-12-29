"""Stage parameters: gain, Zout, gm/ra estimation + winding coupling.

Public functions:
  - ``model_gm_ra``         — finite-difference gm/ra from a tube model
  - ``slopes_at_zone_centre`` — S and R of a scan at the centre of an
    S/R/K zone, read off its curves; ``uncertainty_at_zone_centre`` — how
    sure they are
  - ``compute_stage_params`` — gain/Zout/DF of a stage (resistive,
    transformer, push-pull, cathode follower)
  - ``follower_rest_voltage`` — rest point of a cathode follower, the
    origin of its drive
  - ``ul_screen_voltage``   — VG2K = Ug2_nom·(1−tap) + Ua·tap
  - ``StageCoupling``       — screen tap and cathode winding of a stage
  - ``CoupledStageModel``   — a tube model seen through those windings
  - ``wrap_model_for_stage`` / ``build_stage_load_line`` — the pair that
    gives stage code a model and a load built from the same coupling

``_compare_srk`` and ``_numerical_gm_ra`` are offered by ``lm19.amplifier``
as well.

Priority for gm/ra inside ``compute_stage_params``:
  1. model (``model_gm_ra``) — most accurate, works with UL wrapper
  2. numerical (``_numerical_gm_ra``) — from raw measurement points
  3. SRK — fallback from manual measurements (cross-checked via
     ``_compare_srk``)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING, Callable, Dict, FrozenSet, List, NamedTuple, Optional, Tuple,
    TypedDict, Union,
)

import numpy as np

from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    DB_MULTIPLIER,
    MODEL_GM_DELTA_V,
    MODEL_RA_CEILING_KOHM,
    MODEL_RA_DELTA_V,
    Q_WINDOW_UA_V,
    SLOPE_NEAR_ZERO,
    SRK_DIVERGENCE_THRESHOLD_PCT,
    UG1_MATCH_TOLERANCE_V,
    SRK_CHECK_DIVERGENCE,
    SRK_CHECK_OK,
)
from lm19.amplifier.curve_slopes import by_one_law, by_one_shape, read_once_more
from lm19.amplifier.rest_point import _find_model_dc_q_point
from lm19.amplifier.stage_points import grid_cathode_voltage, interp_intersection
from lm19.amplifier.tube_curves import anode_curves_bend, load_per_anode
from lm19.tube_model_base import (
    has_load_current_hook,
    model_ia_array,
    model_ig2_array,
    model_load_current,
    model_load_current_array,
)
from lm19.amplifier.loadlines import (
    CathodeFollowerLoadLine,
    LoadLine,
    PushPullLoadLine,
    ResistiveLoadLine,
    TransformerLoadLine,
)
from lm19.analysis import (
    SRK_UNCERTAINTY_KEYS,
    _r_from_slope,
    on_zone_screen,
    snap_grid_levels,
    zone_centre,
)
from lm19.constants import EPS, EPS_COARSE, MAX_RA_KOHM, TOPOLOGY_TRIODE, UA_CLUSTER_THR
from lm19.amplifier.measured_surface import MeasuredCurve
from lm19.amplifier.roots import root_between

if TYPE_CHECKING:
    from lm19.analysis import Zone
    from lm19.tube_model_base import TubeModelProtocol
    from lm19.tube_sim import ScanGrid

log = logging.getLogger(__name__)

# A voltage or a current: at one point, or at each of many.
Reading = Union[float, np.ndarray]


# ─── gm / ra estimators ──────────────────────────────────────────────

# Key of the stage parameters: True when the internal resistance was
# read off measured curves too flat to give it — ``ra`` is then the
# resolution limit, and the gain a lower bound.
KEY_RA_UNRESOLVED = "ra_unresolved"
# The transconductance was read off levels on ONE side of the rest grid
# voltage (the curves of the other side do not reach the rest anode
# voltage): it is the slope of a neighbouring region, not of the rest
# point.
KEY_GM_ONE_SIDED = "gm_one_sided"
# Levels taken from each side of the rest grid voltage for the slope across
# them, and from the one side that has any when the other has none. The current
# against the grid voltage is a bent curve, and the slope wanted is that of the
# rest point, not of a wide stretch: two - and up to four of those whose
# current is still about that of the point, where a cubic holds the curve. (The
# anode reads up to a volt off its setting, at each level by itself, and that
# is 3 mA of a 6S19P: of two levels to a side its S wandered by 13 %.)
GM_LEVELS_PER_SIDE = 2
GM_LEVELS_PER_SIDE_MOST = 4
GM_ABOUT_THE_CURRENT = (0.6, 1.5)
GM_LEVELS_ONE_SIDE = 3
# Fewer levels than this are a straight line.
_LEVELS_OF_A_CURVE = 3


def model_gm_ra(
    model: "TubeModelProtocol",
    ua_q: float,
    ug1_q: float,
    ug2: float = 0.0,
) -> Optional[Dict]:
    """Compute gm, ra, mu from a tube model at a specific operating point.

    Uses central finite differences on the LOAD current of the model:
        gm = ΔI/ΔUg1  at constant Ua, Ug2   (mA/V)
        ra = ΔUa/ΔI   at constant Ug1, Ug2  (kΩ)
        mu = gm × ra

    For a bare model the load current is the anode current. For a model
    coupled through transformer windings (screen tap, cathode winding)
    it is what the load actually receives, ``ug1`` is the drive voltage
    and the screen follows the anode — so gm and ra come out as the
    stage's effective values, local feedback included.

    The internal resistance is the model's own, however large: a
    small-signal pentode has megohms, and a screen that follows its
    current multiplies them. Only a curve flat within rounding gets
    ``MODEL_RA_CEILING_KOHM``. It is negative, and ``mu`` with it, where a
    screen winding in anti-phase (``kappa`` below zero) has the load current
    fall as the anode rises.
    """
    dg = MODEL_GM_DELTA_V
    da = MODEL_RA_DELTA_V

    ia_gp = model_load_current(model, ua_q, ug1_q + dg, ug2)
    ia_gm = model_load_current(model, ua_q, ug1_q - dg, ug2)
    d_ia_g = ia_gp - ia_gm
    if abs(d_ia_g) < EPS:
        return None
    gm = d_ia_g / (2.0 * dg)
    if gm <= 0:
        return None

    ia_ap = model_load_current(model, ua_q + da, ug1_q, ug2)
    ia_am = model_load_current(model, ua_q - da, ug1_q, ug2)
    d_ia_a = ia_ap - ia_am
    if abs(d_ia_a) < EPS:
        ra = MODEL_RA_CEILING_KOHM
    else:
        ra = (2.0 * da) / d_ia_a
        if ra <= 0 and getattr(model, "kappa", 0.0) >= 0.0:
            return None
        ra = min(ra, MODEL_RA_CEILING_KOHM)

    mu = gm * ra
    return {"gm": gm, "ra": ra, "mu": mu, "method": "model"}


def _compare_srk(
    srk: Optional[Dict],
    gm_numerical: float,
    ra_numerical: float,
) -> Tuple[Optional[str], Optional[float]]:
    """Compare SRK data with numerical gm/ra estimates.

    Returns:
        (srk_check, srk_divergence_pct):
        - (None, None) if SRK absent
        - (SRK_CHECK_OK, max_pct) if within threshold
        - (SRK_CHECK_DIVERGENCE, max_pct) if exceeds threshold
    """
    if not srk or not srk.get("s") or not srk.get("r"):
        return None, None

    gm_srk = srk["s"]
    ra_srk = srk["r"]

    pct_gm = abs(gm_srk - gm_numerical) / max(abs(gm_srk), abs(gm_numerical), EPS) * 100.0
    pct_ra = abs(ra_srk - ra_numerical) / max(abs(ra_srk), abs(ra_numerical), EPS) * 100.0
    max_pct = round(max(pct_gm, pct_ra), 1)

    if max_pct > SRK_DIVERGENCE_THRESHOLD_PCT:
        log.warning(
            "SRK divergence: gm %.1f%%, ra %.1f%% (threshold %.0f%%)",
            pct_gm, pct_ra, SRK_DIVERGENCE_THRESHOLD_PCT,
        )
        return SRK_CHECK_DIVERGENCE, max_pct

    return SRK_CHECK_OK, max_pct


def _extract_ra(load_line: LoadLine) -> Optional[float]:
    """The load of a small signal, kOhm. Of a pair both tubes conduct at rest
    (``ra_class_a``, and not the ``ra_per_tube`` of one left alone)."""
    if isinstance(load_line, ResistiveLoadLine):
        return load_line.ra
    if isinstance(load_line, TransformerLoadLine):
        # includes the cathode follower: its signal load is Rk || Rl
        return load_line.ra_ac
    if isinstance(load_line, PushPullLoadLine):
        return load_line.ra_class_a
    if hasattr(load_line, "ra"):
        return load_line.ra
    return None


def _numerical_gm_ra(
    points: Optional[List[Dict]],
    intersections: List[Dict],
    ug1_bias: float,
    recorded_mode: Optional[str] = None,
) -> Optional[Dict]:
    """gm and ra of measured curves AT the rest point of a stage.

    The rest point is read off the crossings of the load line at the
    bias. The measured levels are grid-to-cathode voltages, so the curves
    around it are picked by the tube's own grid voltage there: the bias
    itself in a plain stage, lower by the DC voltage of a cathode winding
    behind one.

    gm — the slope of the current across the levels there, ra — the inverse
    of that along the anode, both read as the S/R/K of a scan are
    (``_slopes_of_the_curves``). Levels on one side of the rest point give
    both slopes extrapolated, and the figures are flagged
    ``KEY_GM_ONE_SIDED``.

    ``recorded_mode`` — the mode the run of ``points`` recorded, where
    the caller keeps it: it decides the shape their anode curves are
    read with (``anode_curves_bend``) before their readings do.
    """
    if not points or len(points) < 2:
        return None
    # the readings of one grid level are one curve
    points = snap_grid_levels(points)

    q = interp_intersection(intersections, ug1_bias)
    if q is None:
        return None
    ua_q = q["ua"]
    grid_q = grid_cathode_voltage(q)

    by_curve: Dict[float, List[Dict]] = {}
    for p in points:
        by_curve.setdefault(p["ug1"], []).append(p)

    slopes = _slopes_of_the_curves(by_curve, ua_q, grid_q, anode_curves_bend(points, recorded_mode))
    slope = slopes.along
    if slopes.across is None or abs(slopes.across) < EPS_COARSE or slope is None:
        return None
    gm = abs(slopes.across)
    # A slope the measured currents cannot resolve leaves the internal
    # resistance unknown above MAX_RA_KOHM: the figure is then a lower
    # bound, and so is the gain computed with it — flagged for the user.
    # A slope reading negative is the noise of such a flat curve.
    if slope < SLOPE_NEAR_ZERO:
        if slope < 0.0:
            log.warning("gm/ra of the measured curves: the anode slope at "
                        "Ua %.1f V, Ug1 %.2f V reads negative (%.3g mA/V) "
                        "— taken as too flat to resolve", ua_q, grid_q,
                        slope)
        ra = MAX_RA_KOHM
    else:
        ra = min(MAX_RA_KOHM, 1.0 / slope)

    mu = gm * ra
    return {"gm": gm, "ra": ra, "mu": mu, "method": "numerical",
            KEY_RA_UNRESOLVED: ra >= MAX_RA_KOHM,
            KEY_GM_ONE_SIDED: slopes.one_sided}


# Degree of the polynomial the slope across the levels is read from.
_SLOPE_FIT_DEGREE = 3


def _slope_at(levels: List[float], currents: List[float],
              grid: float) -> float:
    """Slope of the current against the grid voltage AT ``grid``: the
    derivative, there, of the polynomial through the levels given — a
    cubic where there are four of them or more, of a lower degree with
    fewer (two levels: their straight line).

    The current of a tube against its grid voltage is a bent curve
    whose bend itself changes toward cut-off. A straight line through
    the levels gives the slope of their middle, a parabola misses the
    change of the bend: on a square-law-and-softer characteristic the
    first is a tenth off the slope at the rest point, the second a
    twentieth, the cubic a few thousandths."""
    degree = min(_SLOPE_FIT_DEGREE, len(levels) - 1)
    fitted = np.polyfit(levels, currents, degree)
    return float(np.polyval(np.polyder(fitted), grid))


def _currents_at(
    curves: Dict[float, List[Dict]], ua: float, curved: bool,
) -> Tuple[Dict[float, float], FrozenSet[float]]:
    """The anode current of every level at the anode voltage ``ua``, and the
    levels of a triode (``curved``) whose current there no reading tells, nor
    one of the next curve: the slope of its end does, and that of a pentode
    alone goes on straight.

    Inside a curve it is read between the two readings around ``ua``. A curve
    that ends short of it by no more than ``Q_WINDOW_UA_V`` - a hot one, ended
    by the power of the anode a step or two before the point - is taken on the
    way a pair of tubes takes it on (``MeasuredCurve``): of a triode
    (``curved``) as its hotter neighbour goes on from the same current, of a
    pentode along its end. By its last two readings alone, which short steps
    leave a volt or two apart and the tester reads to a whole volt, one ECC88
    read an S of 88 to 120 % of its own from scan to scan. Farther from the
    voltage than that a curve says nothing of it, and its level is left out."""
    family = MeasuredCurve.family(
        [(level, [float(p["ua"]) for p in curve], [float(p["ia"]) for p in curve])
         for level, curve in curves.items()], curved, fewest_readings=1)
    near = {level: curve for level, curve in family if curve.outside_scan(ua) <= Q_WINDOW_UA_V}
    return ({level: curve.current(ua) for level, curve in near.items()},
            frozenset(level for level, curve in near.items()
                      if curved and ua > float(curve.ua[-1]) + UA_CLUSTER_THR))


def _current_at(curve: List[Dict], ua: float, key: str = "ia",
                reach_v: float = Q_WINDOW_UA_V) -> Optional[float]:
    """A current of one measured curve -- of the anode, or of the electrode
    ``key`` names -- at the anode voltage ``ua``.

    Inside the curve — read between the two readings around ``ua``. A
    curve that ends short of it by no more than ``reach_v`` (a
    hot curve cut by the dissipation limit a step or two before the
    rest point) is continued along the slope of its end: the current AT
    its end is the current of another anode voltage, and taken as it is
    it bends the slope across the levels. Farther than that the curve
    says nothing of the rest point — ``None``."""
    readings = sorted(curve, key=lambda p: p["ua"])
    voltages = [float(p["ua"]) for p in readings]
    currents = [float(p[key]) for p in readings]
    if voltages[0] <= ua <= voltages[-1]:
        return float(np.interp(ua, voltages, currents))
    end = 0 if ua < voltages[0] else -1
    if abs(ua - voltages[end]) > reach_v:
        return None
    if len(readings) == 1:
        return currents[0]
    inner = 1 if end == 0 else -2
    span = voltages[inner] - voltages[end]
    if abs(span) < EPS_COARSE:
        return currents[end]
    slope = (currents[inner] - currents[end]) / span
    return max(0.0, currents[end] + slope * (ua - voltages[end]))


def _levels_across(at_point: Dict[float, float], grid: float) -> Tuple[List[float], bool]:
    """The grid levels S is read across (``_levels_around``), given with their
    currents at the anode voltage of the point: more than two to a side where
    more of them draw about the current of the point
    (``GM_ABOUT_THE_CURRENT``)."""
    levels = sorted(at_point)
    if len(levels) < 2:
        return _levels_around(levels, grid)
    there = float(np.interp(grid, levels, [at_point[u] for u in levels]))
    least, most = (share * there for share in GM_ABOUT_THE_CURRENT)
    alike = [u for u in levels if least <= at_point[u] <= most]
    close = min(sum(u < grid for u in alike), sum(u > grid for u in alike))
    return _levels_around(levels, grid, max(GM_LEVELS_PER_SIDE, min(close, GM_LEVELS_PER_SIDE_MOST)))


def _levels_around(levels: List[float], grid: float,
                   per_side: int = GM_LEVELS_PER_SIDE) -> Tuple[List[float], bool]:
    """The grid levels a slope at ``grid`` is read from, and whether
    they stand on one side of it alone.

    As many below as above (``per_side`` at most), with the
    level the grid voltage stands on: a current-against-grid curve is
    bent, and levels taken from one side give the slope of that side.
    Two levels are a straight line, though, and its slope is that of
    their middle: between the outermost of a scan and the one before it
    the S of an ECC83 read a tenth high. The next level, the nearer of
    the two there may be, makes a curve of them.
    Only where one side has none are the nearest levels of the other
    taken — and the slope flagged."""
    on = [u for u in levels if abs(u - grid) <= UG1_MATCH_TOLERANCE_V]
    below = [u for u in levels if u < grid - UG1_MATCH_TOLERANCE_V]
    above = [u for u in levels if u > grid + UG1_MATCH_TOLERANCE_V]
    count = min(len(below), len(above), per_side)
    if count:
        taken = below[-count:] + on + above[:count]
        if len(taken) < _LEVELS_OF_A_CURVE:
            more = [*below[:-count][-1:], *above[count:][:1]]
            taken += sorted(more, key=lambda u: abs(u - grid))[:1]
        return sorted(taken), False
    side = below[-GM_LEVELS_ONE_SIDE:] or above[:GM_LEVELS_ONE_SIDE]
    return sorted(on + side), bool(side)


# ─── S and R of a scan at an operating point ──────────────────────────

# How far beyond the outermost level of a scan an operating point is still
# read off it: a level is read back with the offset of the instrument's
# setting (hundredths of a volt, up to a tenth), and a zone is set to a
# tenth of a volt.
SCAN_LEVEL_REACH_V = 0.1
# So many times the curves are read again to see how sure a slope is, always with
# the same noise: a figure shown twice is to have one error. The middle two
# thirds of what comes out, in per cent, are a standard deviation to either side.
_READ_AGAIN, _NOISE_SEED = 40, 19
_MIDDLE_TWO_THIRDS = (16.0, 84.0)


class _Slopes(NamedTuple):
    """The slopes of measured curves at a point, mA/V: across the levels of the
    grid and along the anode, ``None`` where the curves do not give one."""

    across: Optional[float]
    along: Optional[float]
    # the levels lie on one side of the point, or the readings of the anode do
    one_sided: bool
    # the levels around it whose current at its anode voltage is known
    levels: List[float]
    # how many times the noise of the tester the readings stand off the curves
    off_by: float


def _slopes_of_the_curves(curves: Dict[float, List[Dict]], ua: float, grid: float, curved: bool) -> _Slopes:
    """One reading for the S/R/K of a scan and for a stage on measured curves.

    Of a tube without a screen on a supply of its own (``curved``: its current
    bends along the anode as it does along the grid) both slopes are those of one
    law for all its curves (``by_one_law``). Of a pentode the slope across the
    levels is that of their currents at the anode voltage of the point, and the
    one along the anode that of the one shape of its curves (``by_one_shape``);
    so are those of a triode with too few readings for a law.

    The current of a level is that AT the voltage of the point, or none: the end
    of a curve cut short stands at a lower anode voltage, and its current taken
    for that at the point bends the slope across the levels."""
    at_point, guessed = _currents_at(curves, ua, curved)
    levels, one_sided = _levels_across(at_point, grid)
    one_sided = one_sided or not guessed.isdisjoint(levels)
    law = by_one_law(curves, ua, grid) if curved and len(levels) >= 2 else None
    if law is not None:
        return _Slopes(law.across, law.along, one_sided or not law.held, levels, law.off_by)
    across = _slope_at(levels, [at_point[u] for u in levels], grid) if len(levels) >= 2 else None
    shape = by_one_shape(curves, at_point, ua, grid)
    if shape is None:
        return _Slopes(across, None, one_sided, levels, 1.0)
    return _Slopes(across, shape.along, one_sided or not shape.held, levels, shape.off_by)


@dataclass(frozen=True)
class SlopesAtPoint:
    """S (mA/V) and R (kΩ) of measured curves at one operating point,
    ``None`` where the curves do not give it. ``one_sided`` — the point
    lies on the outermost level the curves reach it with, or at the end of
    the curves: the slope is that of one side of it."""

    s: Optional[float]
    r: Optional[float]
    one_sided: bool


def _holds(levels: List[float], grid: float) -> bool:
    """Whether the levels stand on both sides of the grid voltage, or one
    of them within ``SCAN_LEVEL_REACH_V`` of it."""
    return bool(levels) and (min(levels) - SCAN_LEVEL_REACH_V <= grid
                             <= max(levels) + SCAN_LEVEL_REACH_V)


def slopes_at_zone_centre(points: List[Dict], zone: "Zone") -> SlopesAtPoint:
    """S and R of a scan at the centre of an S/R/K zone, read off its
    curves the way the amplifier analysis reads them at a rest point
    (``_slopes_of_the_curves``).

    A regression over the readings inside a zone gives the slope of
    wherever they stand: the same tube reads a different S and R as the
    scan spreads its readings differently — an even grid, the short
    steps under the dissipation limit, refinement, a 10 V grid: S 6.54 to
    6.93, R 1.84 to 2.02. Read at one point, the figures do not move with
    the spread. A point the levels do not hold (beyond the outermost by
    more than ``SCAN_LEVEL_REACH_V``) or no curve reaches gives none."""
    ua, grid = zone_centre(zone)
    slopes = _slopes_of_the_curves(_curves_of_the_zone(points, zone), ua, grid, _bends(zone))
    if not _holds(slopes.levels, grid):
        return SlopesAtPoint(None, None, False)
    s = slopes.across
    if s is not None and s <= 0.0:
        log.warning("S/R/K of the scan: the current falls with the grid "
                    "voltage at Ua %.1f V, Ug1 %.2f V (slope %.3g) — "
                    "noisy data, S not computed", ua, grid, s)
        s = None
    r = None if slopes.along is None else _r_from_slope(slopes.along, "slopes_at_zone_centre")
    return SlopesAtPoint(s, r, slopes.one_sided)


def _curves_of_the_zone(points: List[Dict], zone: "Zone") -> Dict[float, List[Dict]]:
    curves: Dict[float, List[Dict]] = {}
    for p in snap_grid_levels([p for p in points if on_zone_screen(p, zone)]):
        curves.setdefault(p["ug1"], []).append(p)
    return curves


def _bends(zone: "Zone") -> bool:
    return zone.is_triode or zone.ug2_track_ua


def uncertainty_at_zone_centre(points: List[Dict], zone: "Zone", read: SlopesAtPoint) -> Dict[str, float]:
    """How sure S and R of ``slopes_at_zone_centre`` (``read``) and their product
    are, as shares of them, by the names of ``SRK_UNCERTAINTY_KEYS``: how far
    they go apart over readings of the same curves with the noise of the tester in
    them once more - or as many times that as the readings stand off the curves
    they are taken for. Of a figure that was not read nothing is told."""
    ua, grid = zone_centre(zone)
    curves, noise = _curves_of_the_zone(points, zone), np.random.default_rng(_NOISE_SEED)
    times = max(1.0, _slopes_of_the_curves(curves, ua, grid, _bends(zone)).off_by)
    again = [_slopes_of_the_curves(read_once_more(curves, noise, times), ua, grid, _bends(zone))
             for _ in range(_READ_AGAIN)]
    figures: Dict[str, Tuple[Optional[float], List[Optional[float]]]] = {
        "s": (read.s, [slopes.across for slopes in again]),
        # (1/R is what is read: R of a curve next to flat is without a bound)
        "r": (read.r and 1.0 / read.r, [slopes.along for slopes in again]),
        "k": (read.s and read.r and 1.0 / (read.s * read.r),
              [slopes.along and slopes.across and slopes.along / slopes.across for slopes in again])}
    told: Dict[str, float] = {}
    for name, (value, values) in figures.items():
        known = [one for one in values if one is not None]
        if value and 2 * len(known) > _READ_AGAIN:
            low, high = np.percentile(known, _MIDDLE_TWO_THIRDS)
            told[SRK_UNCERTAINTY_KEYS[name]] = float(high - low) / 2.0 / abs(value)
    return told


# ─── Stage parameter calculators ──────────────────────────────────────

def _resolve_tube_params(
    intersections: List[Dict],
    ug1_bias: Optional[float],
    srk: Optional[Dict],
    points: Optional[List[Dict]],
    model: Optional["TubeModelProtocol"],
    model_ug2: float,
    recorded_mode: Optional[str] = None,
) -> Optional[Dict]:
    """Resolve gm/ra/mu via the model → numerical → SRK priority chain.

    THE resolver of ``compute_stage_params``, for every kind of stage.
    Returns ``{gm, ra, mu, tube, method, srk_check, srk_divergence_pct}``
    or ``None`` when no source is available. ``gm``/``ra``/``mu`` are
    what the source gives: the stage's own for a stage model (local
    feedback included, of the current its load carries), the tube's for
    measured curves and SRK; ``tube`` is always the tube alone, its anode.
    """
    if ug1_bias is None:
        pts = sorted(intersections, key=lambda p: p["ug1"])
        ug1_bias = (pts[0]["ug1"] + pts[-1]["ug1"]) / 2.0

    q = interp_intersection(intersections, ug1_bias)
    ua_q = q["ua"] if q else None

    tube_params = None
    if model is not None and ua_q is not None:
        tube_params = model_gm_ra(model, ua_q, ug1_bias, model_ug2)

    if tube_params is not None:
        method = "model"
    else:
        tube_params = _numerical_gm_ra(points, intersections, ug1_bias,
                                       recorded_mode)
        if tube_params is not None:
            method = "numerical"
        elif srk and srk.get("s") and srk.get("r"):
            gm = srk["s"]
            ra = srk["r"]
            # SRK is itself the source here — no cross-check against it.
            mu = srk.get("k", gm * ra)
            return {"gm": gm, "ra": ra, "mu": mu,
                    "tube": {"gm": gm, "ra": ra, "mu": mu},
                    "method": "srk", "srk_check": None,
                    "srk_divergence_pct": None}
        else:
            return None

    gm = tube_params["gm"]
    ra = tube_params["ra"]
    mu = tube_params["mu"]
    # SRK is a measurement of the tube alone. A model seen through
    # transformer windings yields the parameters of the STAGE, local
    # feedback included, one of a triode connection those of both its
    # currents — compare SRK with the anode of the tube inside it instead.
    tube_alone = tube_params
    if method == "model" and has_load_current_hook(model):
        at, base = (ug1_bias, model_ug2), model
        if isinstance(model, CoupledStageModel):
            base = model.base_model
            at = (model.grid_voltage(ua_q, ug1_bias), model.screen_voltage(ua_q, ug1_bias))
        if isinstance(base, TriodeConnectedTube):
            base = base.anode_model
        tube_alone = model_gm_ra(base, ua_q, *at) or tube_params
    srk_check, srk_divergence_pct = _compare_srk(
        srk, tube_alone["gm"], tube_alone["ra"])
    return {"gm": gm, "ra": ra, "mu": mu, "method": method,
            "tube": {key: tube_alone[key] for key in ("gm", "ra", "mu")},
            KEY_RA_UNRESOLVED: bool(tube_params.get(KEY_RA_UNRESOLVED)),
            KEY_GM_ONE_SIDED: bool(tube_params.get(KEY_GM_ONE_SIDED)),
            "srk_check": srk_check,
            "srk_divergence_pct": srk_divergence_pct}


def _as_the_load_sees_it(slopes: Dict, per_anode: float) -> Dict:
    """Slopes of the current of an anode as those of what the load carries for
    it (``load_per_anode``): both steeper by as much, the amplification
    factor the same."""
    return {**slopes, "gm": slopes["gm"] * per_anode, "ra": slopes["ra"] / per_anode}


def _latches(ra: float, load: float) -> bool:
    """A stage of the internal resistance ``ra`` holds no point on ``load``:
    it is negative, and what the stage feeds back to itself is more than the
    load takes of it."""
    return ra < 0.0 and load >= -ra


def stage_latches(
    model: "TubeModelProtocol", intersections: List[Dict], load_line: LoadLine,
    ug1_bias: float, ug2: float,
) -> bool:
    """The stage of ``model`` on that line latches at its rest point, and has
    no parameters for it (:func:`compute_stage_params`)."""
    rest = interp_intersection(intersections, ug1_bias)
    slopes = None if rest is None else model_gm_ra(model, rest["ua"], ug1_bias, ug2)
    load = _extract_ra(load_line)
    return slopes is not None and load is not None and _latches(slopes["ra"], load)


def damping_factor(load: Optional[float], zout: float) -> Optional[float]:
    """``load`` over the output impedance that drives it; ``None`` where
    there is no load to damp."""
    return load / zout if load is not None and zout > 0 else None


class StageParameters(TypedDict, total=False):
    """What :func:`compute_stage_params` tells of a stage, seen from the anode
    winding of one that has it; mA/V and kOhm."""

    gain: float
    gain_db: float
    zout: float                 # what the external load sees
    load: Optional[float]       # that load; None - the panel knows of none
    df: Optional[float]         # the damping factor: the load over ``zout``
    gm: float                   # of the stage; of a follower - of its tube
    ra: float
    mu: float
    tube: Dict[str, float]      # gm, ra and mu of the tube alone where it rests
    method: str                 # where the slopes come from: model, numerical, srk
    ra_unresolved: bool
    gm_one_sided: bool
    srk_check: Optional[str]    # against the S/R/K measured (SRK_CHECK_*)
    srk_divergence_pct: Optional[float]


def compute_stage_params(
    intersections: List[Dict],
    load_line: LoadLine,
    ug1_bias: Optional[float] = None,
    srk: Optional[Dict] = None,
    points: Optional[List[Dict]] = None,
    model: Optional["TubeModelProtocol"] = None,
    model_ug2: float = 0.0,
    coupling: Optional["StageCoupling"] = None,
    recorded_mode: Optional[str] = None,
) -> Optional[StageParameters]:
    """Compute voltage gain, output impedance and other stage parameters.

    Gain/Zout follow "Valley & Wallman — Vacuum Tube Amplifiers",
    see SOURCES_INDEX.md.

    Priority for gm/ra estimation:
      1. model (model_gm_ra) — most accurate, works with UL wrapper
      2. numerical (_numerical_gm_ra) — from raw measurement points
      3. SRK — fallback from manual measurements

    If SRK data is available, cross-checks against the primary result.

    ``coupling`` — windings of a transformer stage (``model`` and
    ``load_line`` built from the same). The solve runs in the tube's own
    coordinates; the result is handed out referred to the ANODE winding,
    the way the load is specified: gain is the anode-winding voltage per
    volt of drive, ``zout``, ``load`` and ``ra`` are seen from the anode
    winding.

    ``zout`` is what the external load sees, ``load`` that load itself
    (``None`` — the panel knows of none) and ``df``, the damping factor,
    the second over the first. A transformer hands the load straight to
    the anode, so the tube alone drives and damps it ("Radiotron
    Designer's Handbook, 4th ed.", Ch. 20 Sect. 2(x), see
    SOURCES_INDEX.md): with the load counted into the resistance that
    damps it the factor could never fall below one.
    A resistor in the anode belongs to the stage — its load is the grid
    of the next one, which is not entered.

    ``tube`` of the result is the tube alone — its gm, ra and mu at the
    rest point, without the feedback of the windings: what S/R/K measured
    on it stand beside.

    ``recorded_mode`` — the mode the run of ``points`` recorded, where
    the caller keeps it (the measured curves are read with the shape it
    gives them, see ``_numerical_gm_ra``); without it their own record
    and readings decide.

    A screen winding in anti-phase may leave the stage a negative internal
    resistance: ``zout`` is negative then, and on a load no smaller than it
    the stage latches — it has no parameters (``None``).

    A cathode follower is the same stage with ALL of its output fed
    back: gain = mu*R / (ra + (mu + 1)*R) on the signal load
    R = Rk || Rl. The follower formulas follow
    "TubeCad — Cathode Follower Output Stage", see SOURCES_INDEX.md.
    Its ``zout`` is ra/(mu + 1) in parallel with the cathode resistor,
    its load the external one beside that resistor. ``gm``, ``ra`` and
    ``mu`` of a follower are those of its TUBE at the rest point: the
    feedback is in the gain and in ``zout`` already.
    """
    if len(intersections) < 2:
        return None
    ra_load = _extract_ra(load_line)
    if ra_load is None or ra_load <= 0:
        return None
    resolved = _resolve_tube_params(
        intersections, ug1_bias, srk, points, model, model_ug2,
        recorded_mode)
    if resolved is None:
        return None
    of_the_stage = resolved["method"] == "model"
    if of_the_stage:
        # (its slopes are those of the current of the load already)
        per_anode = _load_per_anode_of(model)
    else:
        per_anode = load_per_anode(points or [])
        resolved = _as_the_load_sees_it(resolved, per_anode)
    if isinstance(load_line, CathodeFollowerLoadLine):
        return _follower_stage_params(
            load_line, ra_load, resolved, _as_the_load_sees_it(resolved["tube"], per_anode))

    if coupling is None:
        coupling = NO_COUPLING
    slopes = _behind_the_windings(
        resolved, coupling,
        fed_back=of_the_stage and isinstance(model, CoupledStageModel))
    if coupling.total_turns != 1.0:
        ra_load /= coupling.total_turns ** 2
    ra = slopes["ra"]
    if _latches(ra, ra_load):
        log.warning("the stage latches: its internal resistance is %.3g kOhm "
                    "and its load %.3g kOhm", ra, ra_load)
        return None
    if isinstance(load_line, (TransformerLoadLine, PushPullLoadLine)):
        zout, load = ra, ra_load
    else:
        zout, load = ra * ra_load / (ra + ra_load), None
    return _parameters(
        slopes["mu"] * ra_load / (ra + ra_load), zout, load, slopes, resolved)


def _behind_the_windings(
    slopes: Dict, coupling: "StageCoupling", *, fed_back: bool,
) -> Dict[str, float]:
    """``slopes`` of a stage as they are seen from the anode winding alone.
    ``fed_back`` — a stage model has the feedback of the cathode winding in its
    own slopes; those of a tube alone (measured curves or SRK) have not: the
    winding feeds the share ``beta`` of the anode swing back to the grid, which
    lowers the internal resistance and the amplification factor and leaves the
    slope."""
    gm, ra, mu = slopes["gm"], slopes["ra"], slopes["mu"]
    if coupling.beta and not fed_back:
        loop = 1.0 + coupling.beta * mu
        ra /= loop
        mu /= loop
    turns = coupling.total_turns
    if turns != 1.0:
        # anode-to-cathode quantities -> the anode winding alone
        gm *= turns
        ra /= turns ** 2
        mu /= turns
    return {"gm": gm, "ra": ra, "mu": mu}


def _parameters(
    gain: float, zout: float, load: Optional[float], slopes: Dict, resolved: Dict,
) -> StageParameters:
    """The parameters of a stage as they are handed out: ``slopes`` are those
    shown with its gain, ``resolved`` — where they come from
    (:func:`_resolve_tube_params`)."""
    return {
        "gain": gain,
        "gain_db": DB_MULTIPLIER * math.log10(max(gain, EPS_COARSE)),
        "zout": zout,
        "load": load,
        "df": damping_factor(load, zout),
        "gm": slopes["gm"],
        "ra": slopes["ra"],
        "mu": slopes["mu"],
        "tube": resolved["tube"],
        "method": resolved["method"],
        KEY_RA_UNRESOLVED: bool(resolved.get(KEY_RA_UNRESOLVED)),
        KEY_GM_ONE_SIDED: bool(resolved.get(KEY_GM_ONE_SIDED)),
        "srk_check": resolved["srk_check"],
        "srk_divergence_pct": resolved["srk_divergence_pct"],
    }


def _follower_stage_params(
    load_line: CathodeFollowerLoadLine,
    signal_load: float,
    resolved: Dict,
    cathode: Dict,
) -> StageParameters:
    """Gain and output resistance of a cathode follower from the
    parameters of its tube — ``cathode``, those of the current its load
    carries.

    All of the output is fed back to the grid, so the tube works as one
    with the internal resistance ra/(mu + 1) and the amplification
    factor mu/(mu + 1) into the signal load. The cathode resistor is
    part of the stage, the external load is not: ``zout`` is what that
    load sees.
    """
    loop = 1.0 + cathode["mu"]
    ra_stage = cathode["ra"] / loop
    gain = (cathode["mu"] / loop) * signal_load / (ra_stage + signal_load)
    inner = load_line.rk
    load = load_line.rl if load_line.rl > 0 else None
    zout = (ra_stage * inner / (ra_stage + inner)
            if (ra_stage + inner) > 0 else 0.0)
    return _parameters(gain, zout, load, resolved["tube"], resolved)


# ─── Ultralinear screen voltage + wrapper ────────────────────────────

def ul_screen_voltage(ua: float, ug2_nom: float, tap: float) -> float:
    """Compute effective screen voltage in ultralinear mode.

    VG2K = Ug2_nom * (1 - tap) + Ua * tap

    At tap=0 → pure pentode (VG2K = Ug2_nom, screen fixed).
    At tap=1 → triode-connected (VG2K = Ua, screen tied to plate).

    Sources: Hafler & Keroes 1951, Dempwolf model §5.1.
    """
    return ug2_nom * (1.0 - tap) + ua * tap


# ─── Stage coupling through the output-transformer windings ──────────

@dataclass(frozen=True)
class StageCoupling:
    """How the screen and the cathode are tied to the output transformer.

    Both fractions are turns relative to the ANODE winding — the
    convention of the general coupling model in "Special Coupling
    Techniques Between the Valves and the Transformer",
    see SOURCES_INDEX.md:

      ``screen_tap``       screen winding / anode winding. Positive:
                           the screen follows the anode (ultralinear).
                           Negative: positive screen feedback.
      ``cathode_winding``  cathode winding / anode winding, >= 0.

    In the tube's own coordinates (everything relative to the cathode,
    ``d`` = anode-to-cathode voltage minus the supply voltage) the same
    stage is described by three numbers:

      ``beta``        share of ``d`` that reaches the grid;
      ``kappa``       share of ``d`` that reaches the screen, and the
                      share of the screen current that drives the load;
      ``load_scale``  how much larger the load seen by the tube is than
                      the impedance of the anode winding alone.

    Winding resistance is taken proportional to turns, hence
    ``dc_scale``: the cathode winding adds its share to the DC path.

    ``follower`` — the limit of the same model, a cathode follower: the
    whole load sits in the cathode, so ALL of the swing reaches the grid
    (``beta`` = 1) and the load is given as it is (no winding to refer
    it to). The screen of a follower is taken as held on the cathode,
    the way the tube was measured: ``kappa`` = 0, the screen current
    returns to the cathode without passing the load.

    ``screen_resistor`` (kOhm) — a resistor in series with the screen:
    the screen sits below what feeds it by the drop of its own current.
    It is no winding, but it is part of how the tube is coupled to its
    stage. Without a capacitor across it the drop follows the current
    of the moment, and the screen moves just as with a tap. With one
    (``screen_bypassed``) the resistor acts on the rest point alone:
    under signal the screen keeps the drop it has at rest.
    """

    screen_tap: float = 0.0
    cathode_winding: float = 0.0
    follower: bool = False
    screen_resistor: float = 0.0
    screen_bypassed: bool = False

    def __post_init__(self) -> None:
        if self.cathode_winding < 0.0:
            raise ValueError(
                "cathode_winding must be >= 0 (the sign of the cathode "
                f"winding is fixed by its purpose), got {self.cathode_winding}")
        if self.screen_resistor < 0.0:
            raise ValueError(
                f"screen_resistor must be >= 0, got {self.screen_resistor}")
        if self.follower and (self.screen_tap or self.cathode_winding
                              or self.screen_resistor):
            raise ValueError(
                "a cathode follower has no transformer windings")

    @property
    def beta(self) -> float:
        if self.follower:
            return 1.0
        return self.cathode_winding / (1.0 + self.cathode_winding)

    @property
    def kappa(self) -> float:
        if self.follower:
            return 0.0
        return ((self.screen_tap + self.cathode_winding)
                / (1.0 + self.cathode_winding))

    @property
    def total_turns(self) -> float:
        """Anode-plus-cathode turns per anode turn: how much larger the
        anode-to-cathode swing is than the swing of the anode winding.
        One for a follower: its output IS the anode-to-cathode swing."""
        if self.follower:
            return 1.0
        return 1.0 + self.cathode_winding

    @property
    def load_scale(self) -> float:
        return self.total_turns ** 2

    @property
    def dc_scale(self) -> float:
        return self.total_turns

    @property
    def is_identity(self) -> bool:
        """True for a plain stage: screen straight on its own supply,
        no cathode winding. Such a stage needs no model wrapper at all."""
        return (not self.follower and self.screen_tap == 0.0
                and self.cathode_winding == 0.0
                and self.screen_resistor == 0.0)

    @property
    def has_windings(self) -> bool:
        """A screen tap or a cathode winding: something only an output
        transformer can carry (a screen resistor is not)."""
        return self.screen_tap != 0.0 or self.cathode_winding != 0.0


NO_COUPLING = StageCoupling()
FOLLOWER_COUPLING = StageCoupling(follower=True)

# Circuits whose load is a transformer winding: the only ones a screen
# tap or a cathode winding can exist in.
TRANSFORMER_CIRCUITS = frozenset({CIRCUIT_SE_XFMR, CIRCUIT_PP})
# Circuits a resistor in series with the screen is computed in: every
# one but the cathode follower, whose screen is taken as held on the
# cathode.
SCREEN_RESISTOR_CIRCUITS = frozenset({
    CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_PP})


class TriodeConnectedTube:
    """A model of the ANODE current of a pentode measured with its screen on
    the anode, as the load of a stage sees the tube: the current of the screen
    comes through the load as well, ``load_per_anode`` milliamperes for one
    of the anode (``tube_curves.load_per_anode``).

    Everything else — the current of the anode, what the model is called, its
    parameters — is the model's own.
    """

    def __init__(self, anode_model: "TubeModelProtocol", per_anode: float) -> None:
        self.anode_model = anode_model
        self.load_per_anode = float(per_anode)

    def __getattr__(self, name: str) -> object:
        if name == "anode_model":       # (asked before it is there: by a copy)
            raise AttributeError(name)
        return getattr(self.anode_model, name)

    def load_current(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        """Current that drives the load, mA."""
        return self.load_per_anode * float(self.anode_model.ia(ua, ug1, ug2))

    def load_current_array(
        self, ua: Reading, ug1: Reading, ug2: Reading = 0.0,
    ) -> np.ndarray:
        """... at each of these."""
        return self.load_per_anode * model_ia_array(self.anode_model, ua, ug1, ug2)


def _load_per_anode_of(model: Optional["TubeModelProtocol"]) -> float:
    tube = model.base_model if isinstance(model, CoupledStageModel) else model
    return tube.load_per_anode if isinstance(tube, TriodeConnectedTube) else 1.0


class CoupledStageModel:
    """A tube model seen through the windings of the output transformer.

    Coordinates are the tube's own: ``ua`` is the anode-to-cathode
    voltage, while ``ug1`` is the DRIVE voltage — grid to ground, what
    the previous stage has to deliver. With ``d = ua - ub``:

        grid to cathode      ugk  = ug1 + beta * d
        screen to cathode    ug2k = ug2_supply + kappa * d - Rg2 * ig2
        current in the load  il   = ia + kappa * ig2

    ``Rg2`` (``screen_resistor``, kOhm) is a resistor in series with the
    screen. Not bypassed: the screen current of the moment drops on it,
    so the screen voltage depends on that current and is solved for at
    every point (:meth:`_behind_the_resistor`). Bypassed
    (``screen_bypassed``): the capacitor holds the drop the resistor
    has at rest (``screen_drop``, volts) — the model then describes ONE
    rest point, and whatever moves that point builds the model anew
    (:func:`stage_at_rest`).

    ``ia()`` / ``ig2()`` return the TRUE electrode currents at those
    voltages (anode dissipation, plotted points); the circuit equation
    of the stage uses ``load_current*()``. The ``ug2`` argument of every
    method is ignored — the screen voltage is the wrapper's own.

    ``ub`` is the point where the windings carry no voltage; at rest the
    anode sits a winding-resistance drop below it, and the same law then
    yields the matching DC shifts of grid and screen.

    Stateless after construction, like every tube model. Build it with
    :func:`wrap_model_for_stage`, which pairs it with the stage load.
    """

    def __init__(
        self,
        model: "TubeModelProtocol",
        *,
        ub: float,
        ug2_supply: float,
        beta: float = 0.0,
        kappa: float = 0.0,
        screen_resistor: float = 0.0,
        screen_bypassed: bool = False,
        screen_drop: float = 0.0,
    ) -> None:
        self._model = model
        self._ub = float(ub)
        self._ug2_supply = float(ug2_supply)
        self._beta = float(beta)
        self._kappa = float(kappa)
        self._screen_resistor = float(screen_resistor)
        self._screen_bypassed = bool(screen_bypassed)
        self._screen_drop = float(screen_drop)
        self._load_is_the_anode = (
            self._kappa == 0.0 and not has_load_current_hook(model))
        # the resistance the screen current of the MOMENT drops on
        self._series_resistor = (
            0.0 if self._screen_bypassed else self._screen_resistor)

    # -- identity of the underlying tube ---------------------------------

    @property
    def model_type(self) -> str:
        return self._model.model_type

    @property
    def name(self) -> str:
        return self._model.name

    @property
    def topology(self) -> str:
        return self._model.topology

    @property
    def pa_max(self) -> float:
        return self._model.pa_max

    @property
    def uh(self) -> float:
        return self._model.uh

    @property
    def ih(self) -> float:
        return self._model.ih

    # -- the coupling ------------------------------------------------------

    @property
    def base_model(self) -> "TubeModelProtocol":
        """The tube model itself, with every electrode on its own supply."""
        return self._model

    @property
    def ub(self) -> float:
        return self._ub

    @property
    def ug2_supply(self) -> float:
        return self._ug2_supply

    @property
    def beta(self) -> float:
        return self._beta

    @property
    def kappa(self) -> float:
        return self._kappa

    @property
    def screen_resistor(self) -> float:
        """Resistor in series with the screen, kOhm (0 — none)."""
        return self._screen_resistor

    @property
    def screen_bypassed(self) -> bool:
        """A capacitor across the screen resistor holds its drop."""
        return self._screen_bypassed and self._screen_resistor > 0.0

    @property
    def screen_drop(self) -> float:
        """Volts a bypassed screen resistor holds between what feeds
        the screen and the screen itself (0 without one)."""
        return self._screen_drop

    @property
    def screen_follows_current(self) -> bool:
        """The screen voltage depends on the screen current of the
        moment: a series resistor with no capacitor across it."""
        return self._series_resistor > 0.0

    def grid_voltage(self, ua: Reading, ug1: Reading) -> Reading:
        """Grid-to-cathode voltage for a drive voltage ``ug1`` (array-safe)."""
        if self._beta == 0.0:
            return ug1
        return ug1 + self._beta * (ua - self._ub)

    def screen_feed_voltage(self, ua: Reading) -> Reading:
        """Voltage the screen is FED from, against the cathode
        (array-safe): the screen voltage itself when nothing stands in
        series with it.

        Written through :func:`ul_screen_voltage` so that a screen fed
        from a tap of the supply-referenced winding (``ug2_supply ==
        ub``) reproduces that law bit for bit.
        """
        return (ul_screen_voltage(ua, self._ub, self._kappa)
                + (self._ug2_supply - self._ub))

    def screen_voltage(self, ua: Reading, ug1: Optional[Reading] = None) -> Reading:
        """Screen-to-cathode voltage (array-safe).

        Behind a series resistor it depends on the screen current, and
        with it on the drive: ``ug1`` is then required.
        """
        feed = self.screen_feed_voltage(ua)
        if self._series_resistor == 0.0:
            if self._screen_drop == 0.0:
                return feed
            return feed - self._screen_drop
        if ug1 is None:
            raise TypeError(
                "behind a series resistor the screen voltage depends on "
                "the drive: pass ug1")
        return self._behind_the_resistor(
            ua, self.grid_voltage(ua, ug1), feed)

    def _behind_the_resistor(
        self, ua: Reading, ugk: Reading, feed: Reading,
    ) -> Reading:
        """Screen voltage ``s`` with the resistor carrying the screen
        current of the moment:

            s = feed - Rg2 * Ig2(ua, ugk, s)

        The screen current rises with the screen voltage, so the excess
        of the left side over the right rises with ``s`` — by a volt per
        volt at least — and has its one zero between "the whole current
        of the unloaded screen dropped" and "nothing dropped".

        Arrays (every point is solved on its own): Newton down from the
        feed voltage, the excess and its slope read in ONE call of the
        model — this is the inner loop of every solver of the stage.
        Should it not settle, regula falsi inside the bracket, with the
        Illinois step against a stalled end, takes over; a single point
        is solved that way from the start.

        Unlike the circuit equation of the stage this one is the model's
        own business: the solvers of the stage keep their one unknown.
        """
        if np.ndim(ua) == 0 and np.ndim(ugk) == 0 and np.ndim(feed) == 0:
            return self._behind_the_resistor_at(
                float(ua), float(ugk), float(feed))
        at = tuple(np.array(a, dtype=float) for a in np.broadcast_arrays(
            np.atleast_1d(ua), np.atleast_1d(ugk), np.atleast_1d(feed)))
        found = self._screens_by_newton(*at)
        return self._screens_in_a_bracket(*at) if found is None else found

    def _screens_by_newton(
        self, ua: np.ndarray, ugk: np.ndarray, feed: np.ndarray,
    ) -> Optional[np.ndarray]:
        """... down from the feed voltage; ``None`` — not every point settled."""
        resistor = self._series_resistor
        count = feed.size
        ua_twice, ugk_twice = np.tile(ua.ravel(), 2), np.tile(ugk.ravel(), 2)
        feed_flat = feed.ravel()
        # no screen current without screen voltage: the screen does not
        # go below the cathode because of its own resistor
        floor = np.minimum(feed_flat, 0.0)
        s = feed_flat.copy()
        for _ in range(_SCREEN_NEWTON_MAX_ITER):
            current = np.maximum(model_ig2_array(
                self._model, ua_twice, ugk_twice,
                np.concatenate([s, s + _SCREEN_SLOPE_STEP_V])), 0.0)
            here = current[:count]
            slope = 1.0 + resistor * (
                current[count:] - here) / _SCREEN_SLOPE_STEP_V
            step = (s - feed_flat + resistor * here) / np.maximum(slope, 1.0)
            s = np.maximum(s - step, floor)
            if not np.any(np.abs(step) > _SCREEN_NEWTON_SETTLED_V):
                return s.reshape(feed.shape)
        return None

    def _screens_in_a_bracket(
        self, ua: np.ndarray, ugk: np.ndarray, feed: np.ndarray,
    ) -> np.ndarray:
        """... inside the bracket of each point."""
        def excess(s: np.ndarray) -> np.ndarray:
            current = np.maximum(
                model_ig2_array(self._model, ua, ugk, s), 0.0)
            return s - feed + self._series_resistor * current

        hi = feed.copy()
        f_hi = excess(hi)
        lo = np.maximum(feed - f_hi, np.minimum(feed, 0.0))
        f_lo = excess(lo)
        s = hi.copy()
        kept = np.zeros(feed.shape, dtype=int)
        for _ in range(_SCREEN_SOLVE_MAX_ITER):
            span = f_hi - f_lo
            level = span <= 0.0
            s = np.where(level, (lo + hi) / 2.0,
                         lo - f_lo * (hi - lo) / np.where(level, 1.0, span))
            f_s = excess(s)
            if not np.any(np.abs(f_s) > _SCREEN_SOLVE_TOLERANCE_V):
                break
            above = f_s > 0.0
            f_lo = np.where(above & (kept == 1), f_lo / 2.0, f_lo)
            f_hi = np.where(~above & (kept == -1), f_hi / 2.0, f_hi)
            hi = np.where(above, s, hi)
            f_hi = np.where(above, f_s, f_hi)
            lo = np.where(above, lo, s)
            f_lo = np.where(above, f_lo, f_s)
            kept = np.where(above, 1, -1)
        return s

    def _behind_the_resistor_at(
        self, ua: float, ugk: float, top: float,
    ) -> float:
        """One point of :meth:`_behind_the_resistor`, in plain floats:
        the solvers of a stage read a model point by point as often as
        in arrays, and an array of one is slow. Regula falsi inside the
        bracket, with the Illinois step against a stalled end."""
        resistor = self._series_resistor
        screen_current = self._model.ig2

        def excess(s: float) -> float:
            return s - top + resistor * max(screen_current(ua, ugk, s), 0.0)

        hi = top
        f_hi = excess(hi)
        lo = max(top - f_hi, min(top, 0.0))
        f_lo = excess(lo)
        s = hi
        kept = 0
        for _ in range(_SCREEN_SOLVE_MAX_ITER):
            span = f_hi - f_lo
            s = ((lo + hi) / 2.0 if span <= 0.0
                 else lo - f_lo * (hi - lo) / span)
            f_s = excess(s)
            if abs(f_s) <= _SCREEN_SOLVE_TOLERANCE_V:
                break
            if f_s > 0.0:
                if kept == 1:
                    f_lo /= 2.0
                hi, f_hi, kept = s, f_s, 1
            else:
                if kept == -1:
                    f_hi /= 2.0
                lo, f_lo, kept = s, f_s, -1
        return s

    # -- electrode currents ------------------------------------------------

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        """Anode current (mA) at the coupled electrode voltages."""
        return self._model.ia(ua, self.grid_voltage(ua, ug1),
                              self.screen_voltage(ua, ug1))

    def ia_array(self, ua: Reading, ug1: Reading, ug2: Reading = 0.0) -> np.ndarray:
        """Vectorized anode current: grid and screen follow ``ua``
        element-wise, exactly as in the scalar path."""
        ua_arr = np.asarray(ua, dtype=float)
        return model_ia_array(self._model, ua_arr,
                              self.grid_voltage(ua_arr, ug1),
                              self.screen_voltage(ua_arr, ug1))

    def ig2(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        """Screen current (mA) at the coupled electrode voltages."""
        return self._model.ig2(ua, self.grid_voltage(ua, ug1),
                               self.screen_voltage(ua, ug1))

    def ig2_array(self, ua: Reading, ug1: Reading, ug2: Reading = 0.0) -> np.ndarray:
        """Vectorized screen current."""
        ua_arr = np.asarray(ua, dtype=float)
        return model_ig2_array(self._model, ua_arr,
                               self.grid_voltage(ua_arr, ug1),
                               self.screen_voltage(ua_arr, ug1))

    def load_current(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        """Current that drives the load (mA): the anode current plus the
        share of the screen current that flows through the windings."""
        if self._load_is_the_anode:
            return self.ia(ua, ug1)
        return float(self.load_current_array(ua, ug1))

    def load_current_array(
        self, ua: Reading, ug1: Reading, ug2: Reading = 0.0,
    ) -> np.ndarray:
        """Vectorized load current. Both currents are read at ONE screen
        voltage, solved once: behind a series resistor it is the costly
        part of a reading."""
        if self._load_is_the_anode:
            return self.ia_array(ua, ug1)
        ua_arr = np.asarray(ua, dtype=float)
        ugk = self.grid_voltage(ua_arr, ug1)
        screen = self.screen_voltage(ua_arr, ug1)
        through_the_load = model_load_current_array(self._model, ua_arr, ugk, screen)
        if self._kappa == 0.0:
            return through_the_load
        return through_the_load + self._kappa * model_ig2_array(self._model, ua_arr, ugk, screen)

    # -- protocol plumbing -------------------------------------------------

    def generate_scan(self, grid: "ScanGrid") -> List[Dict]:
        """Forward to the underlying model: a scan is taken with every
        electrode on its own supply, the windings play no part in it."""
        return self._model.generate_scan(grid)

    def params_dict(self) -> Dict:
        """Model parameters plus the coupling."""
        d = self._model.params_dict()
        d["stage_ub"] = self._ub
        d["stage_ug2_supply"] = self._ug2_supply
        d["stage_beta"] = self._beta
        d["stage_kappa"] = self._kappa
        d["stage_screen_resistor"] = self._screen_resistor
        d["stage_screen_bypassed"] = self.screen_bypassed
        d["stage_screen_drop"] = self._screen_drop
        return d

    def __getattr__(self, name: str) -> object:
        """Forward unknown attributes to the underlying model."""
        return getattr(self._model, name)


# A screen whose voltage against the cathode moves by less than this
# share of the anode swing counts as standing still: a volt in a
# thousand.
_SCREEN_SHARE_NEGLIGIBLE = 1e-3
# The screen voltage behind a series resistor is solved for at every
# point a stage model is read at: to a tenth of a microvolt (the drop is
# volts to hundreds of volts), in a handful of steps for a smooth tube.
_SCREEN_SOLVE_TOLERANCE_V = 1e-7
_SCREEN_SOLVE_MAX_ITER = 60
# Newton steps before the bracketed search takes over (a smooth tube
# needs three or four), and the screen-voltage step its slope is read
# over.
_SCREEN_NEWTON_MAX_ITER = 8
_SCREEN_SLOPE_STEP_V = 1e-3
# A Newton step this short leaves an error of its square times the
# curvature of the screen current — far inside the tolerance above.
_SCREEN_NEWTON_SETTLED_V = 1e-4
# The drop a bypassed screen resistor settles on under a lasting signal
# is found to a millivolt (it is volts to tens of volts), in a few
# walks of the swing; the cap is there for a screen current that jumps.
_SETTLE_TOLERANCE_V = 1e-3
_SETTLE_MAX_ITER = 40


def windings_need_model(
    coupling: Optional[StageCoupling], *, is_triode: bool,
) -> bool:
    """True when a stage with these windings can only be computed
    through a tube model.

    Measured curves hold every electrode at a fixed voltage against the
    cathode. They stay valid in a stage with windings as long as the
    SCREEN does not move against the cathode: a triode has none, one on
    the anode was measured moving with that (``is_triode`` too), and a
    screen winding equal and opposite to the cathode winding holds it
    still. The windings then do two things only, and both can be applied
    to the measured curves: the tube sees a larger load, and the drive
    that puts the grid at a measured level is higher by the cathode
    voltage. Any other arrangement moves the screen, and the curves the
    tube then follows were never measured — a model is the only way. A
    resistor in series with the screen moves it too: by the drop of its
    own current.

    ONE rule for the analysis and for the optimizer.
    """
    if coupling is None or coupling.is_identity:
        return False
    if is_triode:
        return False
    return (abs(coupling.kappa) > _SCREEN_SHARE_NEGLIGIBLE
            or coupling.screen_resistor > 0.0)


def wrap_model_for_stage(
    model: Optional["TubeModelProtocol"],
    coupling: Optional[StageCoupling],
    *,
    ub: float,
    ug2_supply: float,
    rest: Optional[Tuple[LoadLine, float]] = None,
) -> Optional["TubeModelProtocol"]:
    """Return ``model`` as the stage sees it — THE place stage code gets
    a coupled model from.

    A plain stage gets the model back untouched, so its numbers stay bit
    for bit those of the bare model. A triode has no screen: only the
    cathode winding acts on it.

    ``ub`` is where the laws of the windings are counted from: the
    supply voltage. For a cathode follower pass its rest point
    (:func:`follower_rest_voltage`): its drive is counted from there.

    ``rest`` — the load line of the stage and its bias. A bypassed
    screen resistor needs them: the capacitor holds the drop of the
    REST current, so the model belongs to that rest point. Asking for
    such a stage without them is an error, not a stage without the
    resistor.
    """
    if model is None or coupling is None or coupling.is_identity:
        return model
    has_screen = model.topology != TOPOLOGY_TRIODE
    kappa = coupling.kappa if has_screen else 0.0
    resistor = coupling.screen_resistor if has_screen else 0.0
    beta = coupling.beta
    if kappa == 0.0 and beta == 0.0 and resistor == 0.0:
        return model
    stage = CoupledStageModel(model, ub=ub, ug2_supply=ug2_supply,
                              beta=beta, kappa=kappa,
                              screen_resistor=resistor)
    if resistor == 0.0 or not coupling.screen_bypassed:
        return stage
    if rest is None:
        raise ValueError(
            "a bypassed screen resistor holds the drop of the rest "
            "current: pass the load line and the bias of the stage")
    return _hold_screen(stage, rest[0], rest[1])


def _dc_resistance(load_line: LoadLine) -> float:
    """Resistance the rest current of a stage flows through, kOhm: the
    load itself in a resistive stage, the winding in a transformer one."""
    if isinstance(load_line, ResistiveLoadLine):
        return load_line.ra
    return load_line.ra_dc


def stage_rest_voltage(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    ug1_bias: float,
    ug2: float = 0.0,
) -> float:
    """Anode-to-cathode voltage of a stage at rest, by its model: where
    the curve of the bias crosses the DC line. No crossing (the tube is
    cut off): the supply."""
    rest = _find_model_dc_q_point(
        model, load_line.ub, _dc_resistance(load_line), ug1_bias, ug2)
    return rest[0] if rest is not None else load_line.ub


def _hold_screen(
    stage: CoupledStageModel, load_line: LoadLine, ug1_bias: float,
) -> CoupledStageModel:
    """``stage`` — its screen resistor carrying the current of the
    moment — with a capacitor across that resistor.

    At rest nothing differs: the capacitor carries no current, so the
    rest point is that of the stage without it. Under signal the
    capacitor keeps the drop found there.
    """
    ua = stage_rest_voltage(stage, load_line, ug1_bias)
    drop = float(stage.screen_feed_voltage(ua)
                 - stage.screen_voltage(ua, ug1_bias))
    return stage_holding_drop(stage, drop)


def stage_holding_drop(
    stage: CoupledStageModel, drop: float,
) -> CoupledStageModel:
    """``stage`` with a capacitor across its screen resistor that holds
    ``drop`` volts — whatever the stage held before, if anything."""
    return CoupledStageModel(
        stage.base_model, ub=stage.ub, ug2_supply=stage.ug2_supply,
        beta=stage.beta, kappa=stage.kappa,
        screen_resistor=stage.screen_resistor,
        screen_bypassed=True, screen_drop=drop)


def settle_held_screen(
    stage: CoupledStageModel,
    mean_screen_current: Callable[[CoupledStageModel], Optional[float]],
) -> Optional[CoupledStageModel]:
    """``stage`` — its bypassed screen resistor holding the drop of the
    rest current — as it settles under a signal that lasts.

    The capacitor then holds the drop of the screen current averaged
    over the cycle, and that current depends on the screen voltage the
    drop leaves. The settled drop is the root of

        drop - Rg2 * mean_screen_current(stage holding drop) = 0

    ``mean_screen_current`` walks the swing of the stage it is given and
    returns the mean screen current (mA) — ``None`` where the stage
    cannot be solved all the way.

    The mean falls as the screen sags, so the left side rises with the
    drop and has one zero, between the drop held now and the drop of
    the mean current found with it. It is searched inside that bracket
    (regula falsi, with the Illinois step against a stalled end):
    stepping "the drop of the mean current of the last drop" runs away
    once the resistor times the slope of the screen current exceeds
    one, which a dropping resistor of a hundred kilohms does.

    ``None`` — a walk failed, or the two ends do not bracket a root.
    """
    resistor = stage.screen_resistor

    def excess(drop: float) -> Optional[float]:
        mean = mean_screen_current(stage_holding_drop(stage, drop))
        return None if mean is None else drop - resistor * mean

    held = stage.screen_drop
    f_held = excess(held)
    if f_held is None:
        return None
    if abs(f_held) <= _SETTLE_TOLERANCE_V:
        return stage
    # the drop of the mean current found with the held one
    other = held - f_held
    f_other = excess(other)
    if f_other is None:
        return None
    ends = ((held, f_held, other, f_other) if f_held < 0.0
            else (other, f_other, held, f_held))
    drop = root_between(
        excess, *ends, tolerance=_SETTLE_TOLERANCE_V,
        width=_SETTLE_TOLERANCE_V, max_steps=_SETTLE_MAX_ITER)
    return None if drop is None else stage_holding_drop(stage, drop)


def stage_at_rest(
    model: Optional["TubeModelProtocol"],
    load_line: LoadLine,
    ug1_bias: float,
) -> Optional["TubeModelProtocol"]:
    """``model`` as the stage has it around the rest point set by
    ``load_line`` and ``ug1_bias``.

    Every model but one describes its stage at any rest point and comes
    back as it is. A bypassed screen resistor is the exception: the
    drop it holds is that of ONE rest current. Whatever moves the rest
    point — a sweep of the bias, of a resistive load — asks here for
    the model of each point it visits.
    """
    if not (isinstance(model, CoupledStageModel) and model.screen_bypassed):
        return model
    following = CoupledStageModel(
        model.base_model, ub=model.ub, ug2_supply=model.ug2_supply,
        beta=model.beta, kappa=model.kappa,
        screen_resistor=model.screen_resistor)
    return _hold_screen(following, load_line, ug1_bias)


def follower_rest_voltage(
    model: "TubeModelProtocol",
    load_line: CathodeFollowerLoadLine,
    ugk_bias: float,
    ug2: float,
) -> float:
    """Anode-to-cathode voltage of a cathode follower at rest.

    The bias of a follower is its grid-to-cathode voltage, so the rest
    point is where the curve of that voltage crosses the line of the
    cathode resistor — found on the tube alone. It is the origin of the
    follower's drive (see :func:`wrap_model_for_stage`). No crossing
    (the tube is cut off, or the resistor is absent): the supply.
    """
    rest = _find_model_dc_q_point(
        model, load_line.ub, load_line.ra_dc, ugk_bias, ug2)
    return rest[0] if rest is not None else load_line.ub


def build_stage_load_line(
    circuit: str,
    ub: float,
    ra: float,
    *,
    ra_dc: float = 0.0,
    cf_rk: float = 0.0,
    cf_rl: float = 0.0,
    coupling: Optional[StageCoupling] = None,
) -> LoadLine:
    """Load line of a stage in the tube's own coordinates.

    ``ra`` is what the circuit calls its load: the anode resistor (SE),
    the reflected impedance of the ANODE winding (SE transformer), the
    anode-to-anode impedance of the anode winding (push-pull). ``ra_dc``
    is the DC resistance of that winding (per half for push-pull).

    A cathode winding makes the tube see more than the anode winding
    alone: the AC load grows by ``coupling.load_scale``, the DC
    resistance by ``coupling.dc_scale``. Pairing this function with
    :func:`wrap_model_for_stage` on the same ``coupling`` and ``ub`` is
    what keeps the load and the model consistent. The line also carries
    the share of the swing the cathode winding feeds back to the grid —
    for the methods that work on measured curves, which have no model
    to tell them (see :func:`windings_need_model`).
    """
    if coupling is None:
        coupling = NO_COUPLING
    if circuit == CIRCUIT_CF:
        if coupling.screen_tap or coupling.cathode_winding:
            raise ValueError(
                "a cathode follower has no transformer windings")
        # carries its own feedback: the whole output, counted from rest
        return CathodeFollowerLoadLine(ub, cf_rk, cf_rl)
    if circuit not in TRANSFORMER_CIRCUITS and coupling.has_windings:
        raise ValueError(
            f"winding coupling is defined for transformer stages only, "
            f"not for circuit {circuit!r}")
    if circuit == CIRCUIT_SE_XFMR:
        return TransformerLoadLine(
            ub, ra_dc=ra_dc * coupling.dc_scale,
            ra_ac=ra * coupling.load_scale,
            feedback=coupling.beta)
    if circuit == CIRCUIT_PP:
        return PushPullLoadLine(
            ub, ra * coupling.load_scale,
            ra_dc=ra_dc * coupling.dc_scale,
            feedback=coupling.beta)
    return ResistiveLoadLine(ub, ra)
