"""Tube quality scoring, matching, aging analysis, and dead-data detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from lm19.curve_data import _cluster_nominal, _nominal_key
from lm19.curve_family import (
    NO_SCREEN,
    CurveSet,
    current_between,
    curve_set,
    shared_curves,
)
from lm19.constants import (
    GRID_STANDS_WITHIN_V,
    HEATER_NEAR_ZERO_A,
    HEATER_NEAR_ZERO_V,
    IA_HW_SCALE,
    PERCENT,
    SCREEN_ON_ANODE_TOLERANCE_V,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    UA_CLUSTER_THR,
    UG1_CLUSTER_THR,
    UG2_CLUSTER_THR,
    VERDICT_GOOD,
    VERDICT_NA,
    VERDICT_REPLACE,
    VERDICT_STRONG,
    VERDICT_WEAK,
)
from lm19.protocol import PARAM_UG1, WIRE_STEP
from lm19.plotting.grids import (
    BETWEEN_KEY,
    curve_point_at,
    curves_of,
    screen_levels,
    tracking_offset,
)

if TYPE_CHECKING:
    from lm19.config import LampConfig, LampNominal

# ── The reading at the catalogue point ──────────────────────────────
# A curve stands at the catalogue grid voltage itself when the wire tells no
# difference. One that is a few hundredths of a volt off was set to it - the
# grid of a tester stands a little below what it is told -, and its current
# is brought to it: at the slope of a tube of small bias those hundredths are
# several per cent.
_AT_THE_GRID_VOLTAGE_V = WIRE_STEP[PARAM_UG1] / 2.0
# A point "at the catalogue anode voltage": the readings of one anode
# setpoint wander about a volt around it.
AT_THE_ANODE_VOLTAGE_V = 1.0
# What a reading between two curves (or two screen levels) is made of, and
# what of it is a current.
_READ_BETWEEN = ("ua", "ug1", "ug2", "ia", "ig2")
_CURRENTS = ("ia", "ig2")

# ── Amp class weighting for curve matching ──────────────────────────
# Controls how much weight the operating region vs knee/cutoff gets.
AMP_CLASS_A = "class_a"        # weight = Ia (operating point dominates)
AMP_CLASS_AB = "class_ab"      # weight = sqrt(Ia) (balanced)
AMP_CLASS_B = "class_b"        # weight = 1 (entire curve equal)
AMP_CLASSES = (AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B)

IA_WEIGHT_FLOOR = 0.01         # mA — avoid zero weights
# A match is a share of the mean current of the two tubes, or of this many mA
# where they draw next to nothing: and weights that add up to nothing weigh one.
_LEAST_MEAN_MA = 0.1
_NO_WEIGHT = 1e-12


# The verdict is given by the mean of the scores that could be computed
# (Ia and S against the nominal), in per cent of the nominal.
VERDICT_STRONG_MIN_PCT = 110.0
VERDICT_GOOD_MIN_PCT = 80.0
VERDICT_WEAK_MIN_PCT = 50.0
# With nothing on the heater of the tester a tube reads a count or two; one that
# comes to this much of its catalogue is heated by another supply, and is judged.
_OF_A_COLD_TUBE_PCT = 10.0
SCORE_DECIMALS = 2          # of the figure a verdict is given by


@dataclass
class QualityReport:
    """Tube health assessment relative to datasheet."""
    ia_pct: Optional[float]  # measured Ia / nominal Ia at operating point (%)
    s_pct: Optional[float]   # measured S / nominal S (%)
    r_pct: Optional[float]   # measured R / nominal R (%)
    verdict: str             # one of VERDICTS
    # What the tube reads at the nominal point: the point measured
    # there, or one read between the measured points around it (it then
    # carries ``BETWEEN_KEY``); None when no current was compared.
    point: Optional[Dict] = None
    # The measurement does not reach around the nominal point: its
    # current there is not known, and none was compared.
    point_not_measured: bool = False
    # The heater was off: the current of a cold tube tells nothing of its
    # wear, and no verdict is given.
    cold: bool = False
    # The mean the verdict was given by; None with no verdict.
    score: Optional[float] = None
    # The catalogue has no values for the mode the tube was measured in:
    # nothing was compared, and "N/A" means exactly that.
    no_nominal: bool = False
    # ... because the screen of a triode-connected measurement followed
    # the anode at this distance, V, and not on it; None otherwise.
    screen_offset_v: Optional[float] = None
    # measured S·R / nominal amplification factor (%). None for a pentode
    # with its own screen supply: its catalogue factor is that of the
    # screen against the grid, another quantity.
    k_pct: Optional[float] = None
    # measured Ig2 / nominal Ig2 at ``point`` (%); a pentode with its
    # own screen supply alone.
    ig2_pct: Optional[float] = None
    # The current compared, mA: the anode current at ``point`` — or,
    # ``cathode_current``, the anode and the screen currents together.
    current_ma: Optional[float] = None
    cathode_current: bool = False


@dataclass
class MatchResult:
    """Quantitative matching between two tube measurements."""
    mean_delta: float   # mean |delta Ia| (mA)
    max_delta: float    # max |delta Ia| (mA)
    rms_delta: float    # RMS delta Ia (mA)
    match_pct: float    # 100 = identical, 0 = completely different
    n_points: int       # number of compared points
    # By how much the first of the two draws more than the second, in per
    # cent of the mean current (less than nothing — it draws less).
    lead_pct: float = 0.0
    # How much ``match_pct`` may be off for the currents that were read
    # between two curves of a tube, in the same per cent; 0 where every
    # current was measured at the grid voltage it was compared at.
    doubt_pct: float = 0.0


@dataclass
class AgingPoint:
    """Single aging data point."""
    timestamp: str
    ia_at_op: Optional[float]  # Ia at operating point (mA)
    s: Optional[float]
    r: Optional[float]
    k: Optional[float]
    name: str = ""
    mode: Optional[str] = None  # the connection it was measured in
    # ... and how far off the anode its screen followed it (None - on it)
    screen_offset_v: Optional[float] = None
    # the section of a tube of two (None - it has one, or the record is silent)
    section: Optional[int] = None


# ------------------------------------------------------------------
# Shared helpers (used by multiple functions in this module)
# ------------------------------------------------------------------

def _read_between(below: Dict, above: Dict, share: float,
                  **at: float) -> Dict:
    """The reading the share ``share`` of the way from ``below`` to
    ``above`` — two readings at one anode voltage on neighbouring grid
    (or screen) levels — standing at the voltages ``at``. The currents are
    read as between any two curves (``current_between``): along the chord a
    good ECC83 came out at 140 % between curves two volts apart."""
    reading = dict(below)
    for key in _READ_BETWEEN:
        if key in below and key in above:
            low, high = below[key], above[key]
            reading[key] = (float(current_between(low, high, share)) if key in _CURRENTS
                            else low + share * (high - low))
    reading.update(at)
    reading[BETWEEN_KEY] = True
    return reading


def _around(levels: List[float], value: float,
            tolerance: float) -> Optional[Tuple[float, ...]]:
    """The level(s) to read ``value`` from: the one standing at it
    (within ``tolerance``), else the two around it; ``None`` when the
    value lies outside the levels."""
    at = [level for level in levels if abs(level - value) <= tolerance]
    if at:
        return (min(at, key=lambda level: abs(level - value)),)
    below = [level for level in levels if level < value]
    above = [level for level in levels if level > value]
    if below and above:
        return (max(below), min(above))
    return None


def _reading_on_screen_level(points: List[Dict], ua: float,
                             ug1: float) -> Optional[Dict]:
    """What the curves of ONE screen level read at ``(ua, ug1)``: on the
    curve of that grid voltage, or between the two curves around it - or,
    where one of the two ends short of the anode voltage or there is none, on
    the curve that was set to the grid voltage and stands a little off it."""
    curves = curves_of(points)

    def on(level: float) -> Optional[Dict]:
        return curve_point_at(curves[level], ua, AT_THE_ANODE_VOLTAGE_V)

    levels = _around(sorted(curves), ug1, _AT_THE_GRID_VOLTAGE_V)
    read = [on(level) for level in levels or ()]
    if not read or any(reading is None for reading in read):
        return _on_the_curve_of_its_setting(sorted(curves), on, ug1)
    if len(read) == 1:
        return read[0]
    share = (ug1 - levels[0]) / (levels[1] - levels[0])
    return _read_between(read[0], read[1], share, ug1=ug1)


def _on_the_curve_of_its_setting(
    levels: List[float], on: Callable[[float], Optional[Dict]], ug1: float,
) -> Optional[Dict]:
    """The reading of the curve that was set to the grid voltage ``ug1``,
    brought to it. Told -2.00 V, the grid of a tester stands at -2.07; the
    curve of -1 V, which would tell the rest, has been ended by the power of
    the anode short of the catalogue voltage. It is brought by the way it
    goes to the curve on its other side; without one it stands as it was
    read. ``None`` - no curve was set there, or it does not reach so far."""
    nearest = min(levels, key=lambda level: abs(level - ug1), default=None)
    if nearest is None or abs(nearest - ug1) > GRID_STANDS_WITHIN_V:
        return None
    own = on(nearest)
    if own is None:
        return None
    farther = [level for level in levels if (level - nearest) * (ug1 - nearest) < 0.0]
    beside = min(farther, key=lambda level: abs(level - nearest), default=None)
    other = on(beside) if beside is not None else None
    if other is None:
        return own
    return _read_between(other, own, (ug1 - beside) / (nearest - beside), ug1=ug1)


def reading_at_point(
    points: List[Dict],
    ua: float,
    ug1: float,
    ug2: float = 0.0,
    is_triode: bool = False,
) -> Optional[Dict]:
    """What a tube reads AT the point ``(ua, ug1[, ug2])``: the point
    measured there, or the one read between the measured points around
    it (marked ``BETWEEN_KEY``) — along the anode voltage on the curves
    of the grid levels around ``ug1``, between those two curves, and,
    for a tube with a screen supply of its own, between the two screen
    levels around ``ug2``. ``None`` when the measurement does not reach
    around the point.

    A point measured elsewhere is another point. Taking "the nearest
    measured one" counted a volt of the grid for a volt of the anode: a
    curve stopped short of the catalogue anode voltage by its power
    limit lent the reading of the next grid level — the current of
    another regime, and its verdict.

    ``is_triode``: the screen voltage is no coordinate of the point (a
    triode, or a screen tied to the anode).
    """
    if not points:
        return None
    screens = [] if is_triode or ug2 <= 0 else screen_levels(points)
    if not screens:
        return _reading_on_screen_level(points, ua, ug1)
    levels = _around(screens, ug2, UG2_CLUSTER_THR)
    if levels is None:
        return None
    read = [_reading_on_screen_level(
        [p for p in points
         if _nominal_key(p.get("ug2", 0.0), screens) == level], ua, ug1)
        for level in levels]
    if any(reading is None for reading in read):
        return None
    if len(read) == 1:
        return read[0]
    share = (ug2 - levels[0]) / (levels[1] - levels[0])
    return _read_between(read[0], read[1], share, ug2=ug2)


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def screen_off_the_anode(points: Optional[List[Dict]],
                         mode: Optional[str]) -> Optional[float]:
    """The volts the screen of a triode-connected measurement stood away
    from the anode, where that is more than a screen "on the anode"
    stands (``SCREEN_ON_ANODE_TOLERANCE_V``). ``None`` — the screen was
    on the anode, the measurement was taken in another mode, or its
    points carry no screen reading."""
    if mode != TOPOLOGY_TRIODE_CONNECTED or not points:
        return None
    return offset_off_the_anode(tracking_offset(points))


def offset_off_the_anode(offset: Optional[float]) -> Optional[float]:
    """``offset`` (screen minus anode, V) where it puts the screen
    farther from the anode than a screen "on the anode" stands
    (``SCREEN_ON_ANODE_TOLERANCE_V``); ``None`` where it does not, or is
    not known. One rule for an offset read off the points and one set in
    a plan."""
    if offset is None or abs(offset) <= SCREEN_ON_ANODE_TOLERANCE_V:
        return None
    return offset


def nominal_of(lamp_config: Union[LampConfig, LampNominal, None], mode: Optional[str] = None,
               points: Optional[List[Dict]] = None) -> Union[LampConfig, LampNominal, None]:
    """The catalogue values a measurement of ``lamp_config`` taken in
    ``mode`` is compared with — an object with ua, ug1, ug2, ia, s, r —
    or ``None`` where the catalogue has none for that measurement: a
    pentode with its screen tied to the anode on a card without the
    values of that connection, and — told by ``points`` — a screen that
    followed the anode at a distance. The catalogue gives the triode
    connection with the screen ON the anode; fifty volts below it the
    same tube draws a fraction of that current, and read against it a
    good tube came out "replace".
    A configuration that cannot tell modes apart is its own nominal."""
    if lamp_config is None:
        return None
    if screen_off_the_anode(points, mode) is not None:
        return None
    chooser = getattr(lamp_config, "nominal_for", None)
    return chooser(mode) if callable(chooser) else lamp_config


def verdict_of(score: float) -> str:
    """The verdict a mean of the scores, in per cent of the nominal, gives.
    (To so many decimals: a share of 110 % is 109.99999999999999 to the
    machine, and a printed figure cannot tell the two apart.)"""
    score = round(score, SCORE_DECIMALS)
    if score >= VERDICT_STRONG_MIN_PCT:
        return VERDICT_STRONG
    if score >= VERDICT_GOOD_MIN_PCT:
        return VERDICT_GOOD
    return VERDICT_WEAK if score >= VERDICT_WEAK_MIN_PCT else VERDICT_REPLACE


def _pct_of(value: Optional[float], nominal: float) -> Optional[float]:
    """Per cent of a catalogue value; None — the tube has no such figure, or
    the catalogue gives none."""
    return (value / nominal) * PERCENT if value is not None and nominal > 0 else None


def taken_cold(points: Sequence[Dict]) -> bool:
    """Whether the tube was measured with its heater off, as its own points read
    it. (Those of a file from elsewhere may read no heater: that says nothing.)"""
    read = [(p["uh"], p["ih"]) for p in points
            if p.get("uh") is not None and p.get("ih") is not None]
    return bool(read) and (median(uh for uh, _ih in read) < HEATER_NEAR_ZERO_V
                           and median(ih for _uh, ih in read) < HEATER_NEAR_ZERO_A)


def _is_hot_all_the_same(scores: Sequence[float], points: Sequence[Dict]) -> bool:
    """One that conducts with nothing on the heater of the tester has another:
    by what it is of its catalogue, or - nothing was read at its point - by its
    largest current."""
    if scores:
        return max(scores) >= _OF_A_COLD_TUBE_PCT
    return max((p.get("ia") or 0.0 for p in points), default=0.0) >= IA_DEAD_THR


def compute_quality(points: List[Dict], lamp_config: Union[LampConfig, LampNominal, None],
                    srk: Optional[Dict] = None,
                    mode: Optional[str] = None,
                    srk_points: Sequence[Dict] = ()) -> QualityReport:
    """Compute tube quality score by comparing measured data to datasheet.

    Args:
        points: scan data points
        lamp_config: LampConfig with nominal ia, s, r, k, ua, ug1
        srk: dict with measured s, r, k (optional)
        mode: the mode the points were taken in — it chooses the
            catalogue values compared with (:func:`nominal_of`)
        srk_points: what S/R/K were read at — of one saved without a
            scan they alone tell what the heater was at

    Returns:
        QualityReport with percentage scores and verdict.
    """
    if lamp_config is None:
        return QualityReport(None, None, None, VERDICT_NA)
    nominal = nominal_of(lamp_config, mode, points)
    if nominal is None:
        return QualityReport(
            None, None, None, VERDICT_NA, no_nominal=True,
            screen_offset_v=screen_off_the_anode(points, mode))

    # With the screen tied to the anode the screen voltage is no coordinate
    # of the operating point.
    true_triode = bool(getattr(lamp_config, 'is_triode', False))
    tied = mode == TOPOLOGY_TRIODE_CONNECTED and not true_triode
    is_triode = true_triode or tied
    asked = nominal.ia > 0 and bool(points)
    point = (reading_at_point(points, nominal.ua, nominal.ug1, nominal.ug2, is_triode=is_triode)
             if asked else None)
    current = None
    if point is not None:
        # A catalogue gives the current of a triode-connected tube
        # with its screen strapped to the anode: the two currents
        # together. The instrument feeds the screen from its own
        # supply and reads the two apart.
        current = point["ia"] + (point.get("ig2", 0.0) if tied else 0.0)
    ia_pct = _pct_of(current, nominal.ia)
    ig2_pct = (_pct_of(point.get("ig2"), getattr(nominal, "ig2", 0.0))
               if point is not None and not is_triode else None)

    # S/R/K percentages. Of a tube measured triode-connected the slope
    # and the internal resistance are those of the ANODE current alone,
    # the catalogue ones — of the two currents together: only their
    # product, the amplification factor, is the same quantity.
    srk = srk or {}
    s_pct = _pct_of(srk.get("s"), nominal.s) if not tied else None
    r_pct = _pct_of(srk.get("r"), nominal.r) if not tied else None
    k_pct = _pct_of(srk.get("k"), getattr(nominal, "k", 0.0)) if is_triode else None

    # The verdict is that of the figures that tell of wear
    scores = [pct for pct in (ia_pct, s_pct) if pct is not None]
    cold = taken_cold(points or srk_points) and not _is_hot_all_the_same(scores, points or srk_points)
    score = sum(scores) / len(scores) if scores and not cold else None
    return QualityReport(
        ia_pct, s_pct, r_pct, verdict_of(score) if score is not None else VERDICT_NA,
        cold=cold, score=score, point=point, k_pct=k_pct, ig2_pct=ig2_pct,
        current_ma=current, cathode_current=tied,
        point_not_measured=asked and point is None)


def compute_matching(points_a: Union[Sequence[Dict], CurveSet],
                     points_b: Union[Sequence[Dict], CurveSet],
                     amp_class: str = AMP_CLASS_AB) -> Optional[MatchResult]:
    """Compute quantitative matching between two tube measurements.

    The two are compared curve by curve, at the grid voltages of either
    inside the range of the other (``lm19.curve_family.shared_curves``) and,
    for a screen of its own, at the screen voltages both were taken at: a
    tube scanned at other grid voltages than its pair is read between its own
    curves there. Two scans of one tube are alike whatever the lattice.

    Weighting by amp_class:
    - class_a:  weight = Ia (operating point dominates, knee irrelevant)
    - class_ab: weight = sqrt(Ia) (balanced — knee and cutoff contribute)
    - class_b:  weight = 1 (entire curve equally important)

    Args:
        points_a: first measurement: its points, or its curves
        points_b: second measurement
        amp_class: weighting mode (AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B)

    Returns:
        MatchResult or None if the two have nothing in common.
    """
    shared = shared_curves(curve_set(points_a), curve_set(points_b))
    if not shared:
        return None

    deltas_arr = np.concatenate([p.ia_one - p.ia_other for p in shared])
    ia_avg_arr = np.maximum(np.concatenate(
        [(np.abs(p.ia_one) + np.abs(p.ia_other)) / 2.0 for p in shared]),
        IA_WEIGHT_FLOOR)
    doubts = np.concatenate([p.doubt for p in shared])

    # Compute weights based on amp class
    if amp_class == AMP_CLASS_A:
        weights = ia_avg_arr                  # linear: Ia dominates
    elif amp_class == AMP_CLASS_B:
        weights = np.ones_like(ia_avg_arr)    # uniform: all equal
    else:  # AMP_CLASS_AB (default)
        weights = np.sqrt(ia_avg_arr)         # sqrt: balanced

    # Unweighted statistics (for display)
    abs_deltas = np.abs(deltas_arr)
    mean_delta = float(np.mean(abs_deltas))
    max_delta = float(np.max(abs_deltas))

    # Weighted RMS and weighted mean Ia → match_pct
    w_sum = np.sum(weights)
    if w_sum < _NO_WEIGHT:
        w_sum = 1.0
    rms_delta = float(np.sqrt(np.sum(weights * deltas_arr ** 2) / w_sum))
    mean_ia = max(float(np.sum(weights * ia_avg_arr) / w_sum), _LEAST_MEAN_MA)
    match_pct = max(0.0, PERCENT * (1.0 - rms_delta / mean_ia))
    rms_doubt = float(np.sqrt(np.sum(weights * doubts ** 2) / w_sum))

    return MatchResult(
        mean_delta=mean_delta,
        max_delta=max_delta,
        rms_delta=rms_delta,
        match_pct=match_pct,
        n_points=len(deltas_arr),
        lead_pct=PERCENT * float(np.sum(weights * deltas_arr) / w_sum) / mean_ia,
        doubt_pct=PERCENT * rms_doubt / mean_ia,
    )


# The curves of a difference are drawn with a point every so many volts, and
# with this many at least.
_DRAWN_EVERY_V = 5
_DRAWN_AT_LEAST = 20


# A difference is told in per cent of a current this many steps of the reading
# large, or more: a step is then no more than this many per cent of it. Of the
# 0.1 mA at the foot of a curve one step is ten, and two tubes that read the
# same stood ten per cent apart there.
_STEPS_OF_A_SHARED_CURRENT = 50
DELTA_SHARE_STEP_PCT = PERCENT / _STEPS_OF_A_SHARED_CURRENT
DELTA_SHARE_FROM_MA = _STEPS_OF_A_SHARED_CURRENT * IA_HW_SCALE


def compute_matching_curves(points_a: Union[Sequence[Dict], CurveSet],
                            points_b: Union[Sequence[Dict], CurveSet],
                            ) -> List[Dict]:
    """Compute delta Ia curves for matching visualization.

    Returns list of dicts: {ug1, ug2, ua_values, delta_ia, delta_pct},
    one for each grid (and screen) voltage ``compute_matching`` compares
    the two at. ``delta_ia`` - the current of the first less that of the
    second; ``delta_pct`` - in per cent of their mean, NaN where that is
    under ``DELTA_SHARE_FROM_MA``.
    """
    one, other = curve_set(points_a), curve_set(points_b)
    curves = []
    for place in shared_curves(one, other):
        ua_min, ua_max = float(place.ua[0]), float(place.ua[-1])
        ua_grid = np.linspace(ua_min, ua_max, max(
            _DRAWN_AT_LEAST, int((ua_max - ua_min) / _DRAWN_EVERY_V)))
        ia_a = np.interp(ua_grid, place.ua, place.ia_one)
        ia_b = np.interp(ua_grid, place.ua, place.ia_other)
        delta = ia_a - ia_b

        mean_ia = (ia_a + ia_b) / 2.0
        mean_ia[mean_ia < DELTA_SHARE_FROM_MA] = np.nan
        delta_pct = delta / mean_ia * PERCENT

        curves.append({
            "ug1": place.level,
            "ug2": place.screen,
            "ua_values": ua_grid.tolist(),
            "delta_ia": delta.tolist(),
            "delta_pct": delta_pct.tolist(),
        })

    return curves


def mean_curves(points_a: List[Dict], points_b: List[Dict]) -> List[Dict]:
    """The mean of two families of curves — what two sections of a tube
    wired in parallel give, per section.

    At every grid voltage of either family inside the range of the other
    (and at the screen voltages both have), over the anode voltages both
    cover: at each of those the first was measured at — or, at a grid
    voltage of the second alone, the second — the currents of the two,
    halved. What only one of them covers is left out: a mean of one reading
    is not a mean. The points carry the grid voltage of the curve, and its
    screen voltage where the points given have one.
    """
    one, other = CurveSet(points_a), CurveSet(points_b)
    mean: List[Dict] = []
    for place in shared_curves(one, other):
        own = one.families[place.screen].curve_at(place.level)
        for ua, ia_one, ia_other in zip(place.ua, place.ia_one, place.ia_other):
            if own is not None and ua not in own.ua:
                continue
            both = {"ua": float(ua), "ug1": place.level,
                    "ia": float(ia_one + ia_other) / 2.0}
            if place.screen != NO_SCREEN:
                both["ug2"] = place.screen
            mean.append(both)
    return mean


def compute_aging_trend(measurements: List[Dict],
                        lamp_config: Union[LampConfig, LampNominal, None] = None,
                        modes: Optional[Sequence[Optional[str]]] = None,
                        ) -> List[AgingPoint]:
    """Extract aging trend from a list of measurements for the same tube.

    Each measurement should have: timestamp, srk{s,r,k}, points[], and of a
    tube of two its section.
    If lamp_config provided, finds Ia at the nominal operating point — of
    the connection each was measured in (``modes``, one a measurement).

    Returns list of AgingPoint sorted by timestamp.
    """
    trend = []
    for m, mode in zip(measurements, modes or [None] * len(measurements)):
        ts = m.get("timestamp", "")
        srk = m.get("srk", {}) or {}
        s = srk.get("s")
        r = srk.get("r")
        k = srk.get("k")
        name = m.get("name", "")

        ia_at_op = None
        points = m.get("points", [])
        if compute_quality(points, lamp_config, srk, mode, m.get("srk_points") or ()).cold:
            continue                # (it says nothing of how the tube has aged)
        nominal = nominal_of(lamp_config, mode, points) if points else None
        if nominal is not None:
            reading = reading_at_point(
                points, nominal.ua, nominal.ug1, nominal.ug2,
                is_triode=(getattr(lamp_config, 'is_triode', False)
                           or mode == TOPOLOGY_TRIODE_CONNECTED),
            )
            ia_at_op = None if reading is None else reading["ia"]

        trend.append(AgingPoint(
            timestamp=ts,
            ia_at_op=ia_at_op,
            s=s, r=r, k=k,
            name=name,
            mode=mode,
            screen_offset_v=screen_off_the_anode(points, mode),
            section=m.get("section"),
        ))

    trend.sort(key=lambda a: a.timestamp)
    return trend


# ------------------------------------------------------------------
# Dead-data detection & cleanup (hardware/software protection artefacts)
# ------------------------------------------------------------------

# Ia threshold (mA): points below this are considered "dead" (zero current
# from hardware protection).  Normal cutoff also produces Ia≈0 but at the
# most-negative Ug1 values, while protection zeros current at the
# least-negative Ug1 — the heuristic uses scan iteration order to
# distinguish the two cases.
IA_DEAD_THR = 0.30  # mA


@dataclass
class DeadDataReport:
    """Result of dead-data analysis on a set of measurement points."""

    total_points: int
    dead_points: int
    dead_ug2_levels: List[float] = field(default_factory=list)
    partial_ug2_levels: List[Tuple[float, float]] = field(default_factory=list)
    """(ug2, ug1_transition) — Ug1 value at which data goes dead within level."""

    @property
    def dead_pct(self) -> float:
        if self.total_points == 0:
            return 0.0
        return self.dead_points / self.total_points * PERCENT

    @property
    def has_dead_data(self) -> bool:
        return bool(self.dead_ug2_levels or self.partial_ug2_levels)


def _group_by_ug2(
    points: List[Dict],
    cluster_thr: float = UG2_CLUSTER_THR,
) -> Dict[float, List[Dict]]:
    """Group points by rounded Ug2 nominal value."""
    raw = sorted({round(p.get("ug2", 0), 0) for p in points})
    noms = _cluster_nominal(raw, threshold=cluster_thr)
    groups: Dict[float, List[Dict]] = {}
    for p in points:
        ug2 = _nominal_key(round(p.get("ug2", 0), 0), noms)
        groups.setdefault(ug2, []).append(p)
    return groups


def _is_dead_point(p: Dict, thr: float = IA_DEAD_THR) -> bool:
    return abs(p.get("ia", 0)) <= thr


def _most_ma(points: List[Dict]) -> float:
    return max(abs(p.get("ia", 0)) for p in points)


def _has_to_conduct(level: List[Dict], conducting: List[Dict]) -> bool:
    """Whether a tube that conducted at one of the *conducting* points of the
    lower screen voltages has to on this *level*: with more on its screen, and
    no less on its grid and on its anode."""
    ug1 = max(p["ug1"] for p in level) + UG1_CLUSTER_THR
    ua = max(p["ua"] for p in level) + UA_CLUSTER_THR
    return any(p["ug1"] <= ug1 and p["ua"] <= ua for p in conducting)


def _dead_from(curves: Dict[float, List[Dict]], ia_thr: float) -> Optional[float]:
    """The grid voltage of the first dead curve where every one from it on is
    dead, and the one before it is not: a protection that fired in the middle
    of the level. The scan goes from the most negative grid to the least one,
    so a normal cutoff — dead at the beginning, live later — is the opposite
    pattern. None where there is no such curve."""
    levels = sorted(curves)
    dead = len(levels)              # so many of them are dead, from the last back
    while dead > 0 and _most_ma(curves[levels[dead - 1]]) <= ia_thr:
        dead -= 1
    return levels[dead] if 0 < dead < len(levels) else None


def detect_dead_data(
    points: List[Dict],
    ia_thr: float = IA_DEAD_THR,
    topology: str = TOPOLOGY_PENTODE,
) -> DeadDataReport:
    """Analyse measurement points for hardware/software protection artefacts.

    Detection strategy (pentode scan order: Ug2 → Ug1(-8→-1) → Ua):

    1. **Dead Ug2 level**: max(Ia) across entire level <= ia_thr, and the
       tube conducted on a lower level with no more on its grid and anode.
       Hardware protection fired during _settle_ug2() — all points dead.
       Without that lower level it is a tube cut off, or one that draws
       tenths of a milliampere: its points are measured ones.

    2. **Partial Ig2 protection within a level**: Ug1 iterates from most
       negative to least negative.  Protection fires at some Ug1=X, killing
       all subsequent curves (Ug1 ≥ X).  Find the transition point where
       live data switches to dead.  Normal cutoff (Ia≈0 at very negative
       Ug1) is the opposite pattern and is not flagged.

    For triodes (and triode_connected pentodes) the Ug2 dimension is not
    independent; only per-curve dead-point counting is done (can't
    distinguish cutoff from protection without Ug2 structure).

    Args:
        topology: "triode", "triode_connected", or "pentode".

    Returns:
        DeadDataReport with dead levels, partial levels, and counts.
    """
    if not points:
        return DeadDataReport(total_points=0, dead_points=0)

    _has_independent_ug2 = topology not in (TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED)

    if not _has_independent_ug2:
        # For triodes: just count obviously dead points but don't remove
        # (can't distinguish cutoff from protection without Ug2 structure)
        dead_count = sum(1 for p in points if _is_dead_point(p, ia_thr))
        return DeadDataReport(total_points=len(points), dead_points=dead_count)

    ug2_groups = _group_by_ug2(points)
    report = DeadDataReport(total_points=len(points), dead_points=0)
    conducting: List[Dict] = []     # on the levels gone through
    for ug2_val in sorted(ug2_groups):
        level_pts = ug2_groups[ug2_val]
        if _most_ma(level_pts) <= ia_thr:
            if _has_to_conduct(level_pts, conducting):
                report.dead_ug2_levels.append(ug2_val)
                report.dead_points += len(level_pts)
            continue
        conducting += [p for p in level_pts if not _is_dead_point(p, ia_thr)]
        # Its curves, a grid level each (a small tube is stepped by less than
        # the usual spread of a level: a live curve and the dead one after it
        # passed for one live)
        curves = curves_of(level_pts)
        transition_ug1 = _dead_from(curves, ia_thr)
        if transition_ug1 is not None:
            report.partial_ug2_levels.append((ug2_val, transition_ug1))
            report.dead_points += sum(len(curve) for ug1, curve in curves.items() if ug1 >= transition_ug1)
    return report


def clean_dead_points(
    points: List[Dict],
    report: Optional[DeadDataReport] = None,
    ia_thr: float = IA_DEAD_THR,
    topology: str = TOPOLOGY_PENTODE,
) -> List[Dict]:
    """Remove dead points identified by detect_dead_data().

    Dead Ug2 levels are removed entirely.
    Partial levels: all points at Ug1 >= transition Ug1 are removed.
    Returns a new list (input is not modified).
    """
    if report is None:
        report = detect_dead_data(points, ia_thr=ia_thr, topology=topology)

    if not report.has_dead_data:
        return list(points)

    dead_ug2_set = set(report.dead_ug2_levels)
    # Build (ug2 → transition_ug1) map for partial levels
    partial_map: Dict[float, float] = {}
    for ug2_val, ug1_trans in report.partial_ug2_levels:
        partial_map[ug2_val] = ug1_trans

    ug2_groups = _group_by_ug2(points)
    result: List[Dict] = []

    for ug2_val in sorted(ug2_groups.keys()):
        if ug2_val in dead_ug2_set:
            continue  # skip entire level
        level_pts = ug2_groups[ug2_val]
        if ug2_val in partial_map:
            # the curves from the transition on are dead, whole
            dead = {id(p) for level, curve in curves_of(level_pts).items()
                    if level >= partial_map[ug2_val] for p in curve}
            result.extend(p for p in level_pts if id(p) not in dead)
        else:
            result.extend(level_pts)

    return result
