"""S, R and K off measured points: the zone of the anode and grid voltages
they are read in, the two regressions, and how sure each of them is.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from lm19.constants import (
    EPS, GRID_LEVEL_SPREAD_V, UG1_ROUND,
    UG2_ZONE_TOLERANCE, UG2_ZONE_DEFAULT,
    MIN_UG1_SPREAD, MIN_UA_SPREAD, SRK_APPROXIMATE, SRK_METHOD_MEASURED, SRK_METHOD_NONE,
)
from lm19.protocol import IA_NOISE_200MA, IA_NOISE_SHARE

log = logging.getLogger(__name__)

# Minimum |dIa/dUa| slope treated as a real anode characteristic; below
# this the regression is degenerate. Shared by every R computation path.
_R_SLOPE_EPS = 1e-12
_POINTS_OF_A_PARABOLA = 3


def _r_from_slope(slope: Optional[float], context: str) -> Optional[float]:
    """R (kΩ) from a dIa/dUa slope, one sign policy on every R path.

    Physical Rp is positive: a negative slope is measurement noise, and a
    degenerate one says nothing. Both give None, a negative one with a
    WARNING.
    """
    if slope is None or abs(slope) <= _R_SLOPE_EPS:
        return None
    if slope < 0:
        log.warning("%s: negative dIa/dUa slope (%.3g) — noisy data, "
                    "R not computed", context, slope)
        return None
    return 1.0 / slope


@dataclass
class Zone:
    ua_min: float
    ua_max: float
    ug1_min: float
    ug1_max: float
    ug2: float = UG2_ZONE_DEFAULT
    ug2_tolerance: float = UG2_ZONE_TOLERANCE
    is_triode: bool = False
    ug2_track_ua: bool = False
    ug2_offset: float = 0.0


@dataclass(frozen=True)
class MeasuredSrk:
    """S (mA/V), R (kOhm) and K of a measurement of their own — not the
    slopes of a scan — and the zone they were taken over."""

    s: float
    r: float
    k: Optional[float]
    zone: Zone


def _linear_regression(xs: List[float], ys: List[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    den = sum((x - x_mean) ** 2 for x in xs)
    if den == 0:
        return None
    return num / den


def slope_at_the_first(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """The slope of a curve at the first of its points, all the others to one
    side of it: that of the parabola laid through them (the nearest one, of
    more than three). A straight line laid through points of one side tells the
    slope of the middle of them: of a grid at zero, which cannot be taken above
    it, four fifths of the slope there. None with fewer than three voltages."""
    at = [x - xs[0] for x in xs]
    if len(set(at)) < _POINTS_OF_A_PARABOLA:
        return None
    return float(np.polyfit(at, ys, 2)[1])


# How the slope of a tube follows its anode current at constant voltages: as
# this power of it. The 3/2 law gives a third; scans of six types of tube, a
# power pentode in both its connections among them, give 0.3 to 0.6.
S_OVER_IA_POWER = 0.5


def slope_share(share_of_ia: float) -> float:
    """What share of its S a tube has at that share of the current the S was
    measured at."""
    return share_of_ia ** S_OVER_IA_POWER


def current_after(ia: float, s: float, grid_volts: float) -> float:
    """The current, mA, of a tube that draws *ia* and has a slope of *s*, mA/V,
    there, once its grid has gone by so many volts: its slope goes with its
    current (``slope_share``). On scans of 23 EL84 and two ECC82 that is within
    2.3 % of what was read, nine times of ten, as far as the current is no more
    than twice another."""
    left = 1.0 - S_OVER_IA_POWER
    root = ia ** left + left * s * ia ** -S_OVER_IA_POWER * grid_volts
    return max(root, 0.0) ** (1.0 / left)


def on_zone_screen(p: dict, zone: Zone) -> bool:
    """Whether a point was taken with the screen supply of the zone, at
    any anode and grid voltage: every point of a true triode, a point
    whose screen followed its anode by the offset of the zone, or one at
    the screen voltage of the zone."""
    if zone.is_triode:
        # True triode: no screen grid, skip Ug2 check entirely
        return True
    ug2 = p.get("ug2", 0.0)
    if zone.ug2_track_ua:
        # Triode-connected pentode: Ug2 should be ≈ Ua + offset
        return abs(ug2 - (p["ua"] + zone.ug2_offset)) <= zone.ug2_tolerance
    return abs(ug2 - zone.ug2) <= zone.ug2_tolerance


def _in_zone(p: dict, zone: Zone) -> bool:
    return (zone.ua_min <= p["ua"] <= zone.ua_max
            and zone.ug1_min <= p["ug1"] <= zone.ug1_max
            and on_zone_screen(p, zone))


def with_room(zone: Zone, *, ua: float, ug1: float) -> Zone:
    """The zone with room at its bounds for what a reading may be off by: an
    instrument that reads its grid a few hundredths of a volt low puts a
    level that was asked for on a bound just outside of it."""
    ua, ug1 = ua + EPS, ug1 + EPS
    return replace(zone, ua_min=zone.ua_min - ua, ua_max=zone.ua_max + ua,
                   ug1_min=zone.ug1_min - ug1, ug1_max=zone.ug1_max + ug1)


def count_in_zone(points: Iterable[dict], zone: Zone) -> int:
    return sum(1 for p in points if _in_zone(p, zone))


def zone_centre(zone: Zone) -> Tuple[float, float]:
    """Anode and grid voltage of the middle of the zone: the operating
    point the S/R/K read off a scan stand for."""
    return ((zone.ua_min + zone.ua_max) / 2.0,
            (zone.ug1_min + zone.ug1_max) / 2.0)


def _r_over_asked_levels(points: Sequence[dict], asked_ug1: Sequence[float]) -> Optional[float]:
    """R (kOhm) of a pentode out of a measurement that knows the grid bias
    each of its points was asked at: the slope along the anode at every
    bias, averaged.

    The levels are told apart by what was asked, not by what was read. A
    sweep of the grid goes by steps its readings wander by; gathered by
    their readings, levels lost one of their two points and gave the grid a
    say in a slope a hundred times below its own. And it is the slopes that
    are averaged, not the resistances: a level whose slope is lost in the
    noise has any resistance, or none.
    """
    levels: Dict[float, List[dict]] = {}
    for point, bias in zip(points, asked_ug1, strict=True):
        levels.setdefault(bias, []).append(point)
    rise = run = 0.0
    for level in levels.values():
        ua_mean = sum(p["ua"] for p in level) / len(level)
        ia_mean = sum(p["ia"] for p in level) / len(level)
        rise += sum((p["ua"] - ua_mean) * (p["ia"] - ia_mean) for p in level)
        run += sum((p["ua"] - ua_mean) ** 2 for p in level)
    return _r_from_slope(rise / run, "R over the levels of a measurement") if run > 0 else None


def compute_sr_zone(
    points: Iterable[dict], zone: Zone, asked_ug1: Sequence[float],
) -> Tuple[Optional[float], Optional[float]]:
    """S (mA/V) and R (kOhm) out of the readings a measurement took over a
    zone; *asked_ug1* — the grid bias each of them was asked at.

    A triode, and a pentode whose screen follows its anode: one regression
    over both voltages (Ia = a + S*Ug1 + (1/R)*Ua), which move the current
    there by comparable amounts.

    A pentode with a screen supply of its own: the anode moves its current a
    hundred times less than the grid does, and one line through all the
    readings would take the grid for the anode. S is the slope along the
    grid over the zone; R is that along the anode at the levels that were
    asked (``_r_over_asked_levels``), whatever the readings of the grid
    wander by.

    S (or R) is None where the readings do not hold it: the grid (the
    anode) moved by less than ``MIN_UG1_SPREAD`` (``MIN_UA_SPREAD``).
    """
    points_list = list(points)
    inside = [p for p in points_list if _in_zone(p, zone)]
    ug1_list = [p["ug1"] for p in inside]
    ua_list = [p["ua"] for p in inside]
    ia_list = [p["ia"] for p in inside]
    n = len(inside)
    has_ug1 = n >= 2 and max(ug1_list) - min(ug1_list) >= MIN_UG1_SPREAD
    has_ua = n >= 2 and max(ua_list) - min(ua_list) >= MIN_UA_SPREAD

    if not zone.is_triode and not zone.ug2_track_ua:
        s = _linear_regression(ug1_list, ia_list) if has_ug1 else None
        return s, _r_over_asked_levels(points_list, asked_ug1)

    return ((None, None) if n < 2 else
            _slopes_over_both(ug1_list, ua_list, ia_list, has_ug1, has_ua))


def _slopes_over_both(
    ug1_list: List[float], ua_list: List[float], ia_list: List[float],
    has_ug1: bool, has_ua: bool,
) -> Tuple[Optional[float], Optional[float]]:
    """S and R of a tube without a screen of its own, by one regression over
    both voltages; over one of them where the readings do not hold the other
    (``has_ug1``, ``has_ua``)."""
    n = len(ia_list)
    ug1_mean = sum(ug1_list) / n
    ua_mean = sum(ua_list) / n
    ia_mean = sum(ia_list) / n
    ug1_c = [v - ug1_mean for v in ug1_list]
    ua_c = [v - ua_mean for v in ua_list]
    ia_c = [v - ia_mean for v in ia_list]

    var_ug1 = sum(u * u for u in ug1_c)
    var_ua = sum(u * u for u in ua_c)
    cov_ug1_ua = sum(a * b for a, b in zip(ug1_c, ua_c))
    cov_ug1_ia = sum(u * y for u, y in zip(ug1_c, ia_c))
    cov_ua_ia = sum(u * y for u, y in zip(ua_c, ia_c))

    s = None
    r = None

    det = var_ug1 * var_ua - cov_ug1_ua ** 2
    if has_ug1 and has_ua and n >= 3 and abs(det) > 1e-12:
        b_ug1 = (var_ua * cov_ug1_ia - cov_ug1_ua * cov_ua_ia) / det
        b_ua = (var_ug1 * cov_ua_ia - cov_ug1_ua * cov_ug1_ia) / det
        s = b_ug1
        r = _r_from_slope(b_ua, "compute_sr_zone")

    if s is None and has_ug1 and var_ug1 > 0:
        s = cov_ug1_ia / var_ug1
    if r is None and has_ua and var_ua > 0:
        slope = cov_ua_ia / var_ua
        r = _r_from_slope(slope, "compute_sr_zone fallback")

    return s, r


def compute_k(s: Optional[float], r: Optional[float]) -> Optional[float]:
    if s is None or r is None:
        return None
    return r * s


# ── Direct SRK from value lists (used by health check & anywhere) ────

def compute_srk_direct(
    s_ug1: List[float],
    s_ia: List[float],
    r_ua: List[float],
    r_ia: List[float],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute S, R, K from raw voltage/current lists.

    S (gm, mA/V) via linear regression of Ia vs Ug1.
    R (Rp, kΩ) via central difference ΔUa/ΔIa (assumes 2+ points).
    K = S × R.

    Central-difference quick test from "µTracer User Manual",
    see SOURCES_INDEX.md.
    """
    s = _linear_regression(s_ug1, s_ia)
    r = None
    if len(r_ua) >= 2 and len(r_ia) >= 2:
        d_ia = r_ia[-1] - r_ia[0]
        d_ua = r_ua[-1] - r_ua[0]
        if abs(d_ia) > EPS and abs(d_ua) > EPS:
            r = _r_from_slope(d_ia / d_ua, "compute_srk_direct")
    k = compute_k(s, r)
    return s, r, k


def compute_sg2_direct(
    ug2_vals: List[float],
    ia_vals: List[float],
) -> Optional[float]:
    """Screen-grid transconductance Sg2 = ΔIa / ΔUg2 (mA/V) via central difference."""
    if len(ug2_vals) < 2 or len(ia_vals) < 2:
        return None
    d_ug2 = ug2_vals[-1] - ug2_vals[0]
    if abs(d_ug2) < EPS:
        return None
    return (ia_vals[-1] - ia_vals[0]) / d_ug2


def _errors_over_a_step(
    current_step: float, noise_ma: float, resolution_v: float, step_v: float,
) -> Tuple[float, float]:
    """The relative errors a central difference has from its two ends: of the
    step of the current (mA) by the noise of its readings - all of it where there
    is no step - and of the voltage by the resolution it is read with."""
    of_current = noise_ma / current_step if current_step > EPS else 1.0
    return of_current, resolution_v / step_v


def compute_mu_g1g2(
    s: Optional[float],
    sg2: Optional[float],
) -> Optional[float]:
    """µ(g1→g2) = S / Sg2  —  screen-to-control-grid amplification factor."""
    if s is None or sg2 is None or abs(sg2) < EPS:
        return None
    return abs(s / sg2)


def estimate_sg2_uncertainty(
    sg2: Optional[float],
    delta_ug2: float,
    n_repeats: int = 5,
    sigma_ug2: float = 1.0,
    sigma_ia: float = 0.05,
) -> Optional[float]:
    """Relative uncertainty for Sg2 (central difference). Same formula as for S."""
    if sg2 is None or abs(sg2) < EPS:
        return None
    err_ia, err_ug2 = _errors_over_a_step(
        abs(sg2 * 2 * delta_ug2), _noise_of_a_difference(sigma_ia, n_repeats),
        sigma_ug2, delta_ug2)
    return math.sqrt(err_ia ** 2 + err_ug2 ** 2)


def noise_of_a_current(ia_ma: float) -> float:
    """The noise of a reading of the anode current, mA: that of the instrument
    or, of a large one, of the tube. (By the first alone R of a KT88 at 155 mA
    was "±9 %", and five tests of it were 9 to 40 % off.)"""
    return max(IA_NOISE_200MA, IA_NOISE_SHARE * abs(ia_ma))


def _noise_of_a_difference(sigma_ia: float, n_repeats: int) -> float:
    """The noise of the difference of two readings of the current, mA, each the
    mean of so many repeats."""
    return math.sqrt(2) * (sigma_ia / math.sqrt(max(n_repeats, 1)))


# ═══════════════════════════════════════════════════════════════════════════
#  Data Source Selection
# ═══════════════════════════════════════════════════════════════════════════

def select_analysis_points(
    all_points: List[Dict],
    series_id: Optional[int] = None,
) -> List[Dict]:
    """Select points for analysis.

    Priority:
      1. Current scan (series_id == 0) -- if available and no specific series requested.
      2. Specific series (by series_id) -- if requested.
      3. All points -- fallback.
    """
    if series_id is not None:
        specific = [p for p in all_points if p.get("series_id") == series_id]
        if specific:
            return specific
    current = [p for p in all_points if p.get("series_id") == 0]
    if current:
        return current
    return list(all_points)


def grid_levels(points: List[Dict]) -> List[float]:
    """The grid levels of a scan in rising order, each named once
    (see :func:`snap_grid_levels`)."""
    return sorted(
        {p["ug1"] for p in snap_grid_levels(points) if "ug1" in p})


def grid_level_step(levels: Sequence[float]) -> Optional[float]:
    """The spacing most of the grid ``levels`` of a scan stand at (rising,
    :func:`grid_levels`); ``None`` for fewer than two. It is the step of
    whatever goes over the levels of a scan anew: the curves of a model laid
    over the measured ones, the sweep of a schematic. That of the readings is
    another: one level is read a few hundredths of a volt apart."""
    if len(levels) < 2:
        return None
    return median(above - level for level, above in zip(levels, levels[1:]))


def snap_grid_levels(points: List[Dict]) -> List[Dict]:
    """``points`` with the grid voltage of each replaced by the level
    it was measured at.

    A scan sets a grid level and reads it back with every point: the
    readings of one level differ by the noise of the reading (-7.057,
    -7.053, -7.050 V). Whatever then groups the points into curves by
    rounding each reading on its own may put those on either side of a
    rounding boundary — one measured curve becomes two "levels" a tenth
    of a volt apart that carry the same current, and a fit through them
    sees a kink the tube does not have. Here the readings of a series
    that stand within ``GRID_LEVEL_SPREAD_V`` are given one value (the
    mean of the readings, to a hundredth of a volt). The level is kept
    as it was READ: a scan steps by the setpoints of the instrument,
    which a calibrated reading puts at -9.03, -8.06, -7.05 V — rounded
    to tenths, the spacing of the levels would be off by a tenth of a
    step, and the distortion read between them by as much as its own
    size.

    Points whose reading already is its level are returned as they are;
    the others as copies — the list handed in is not changed. Points
    that all stand on their levels come back as the list handed in:
    gathering what is gathered costs one pass over it.
    """
    # how many points carry each reading, series by series
    readings: Dict[int, Dict[float, int]] = {}
    for p in points:
        if "ug1" in p:
            counts = readings.setdefault(p.get("series_id", 0), {})
            counts[p["ug1"]] = counts.get(p["ug1"], 0) + 1
    level_of: Dict[int, Dict[float, float]] = {}
    gathered = True
    for sid, counts in readings.items():
        values = sorted(counts)
        levels: Dict[float, float] = {}
        start = 0
        for end in range(1, len(values) + 1):
            if (end == len(values)
                    or values[end] - values[start] > GRID_LEVEL_SPREAD_V):
                cluster = values[start:end]
                total = sum(counts[v] for v in cluster)
                level = round(
                    sum(v * counts[v] for v in cluster) / total, UG1_ROUND)
                for reading in cluster:
                    levels[reading] = level
                    gathered = gathered and level == reading
                start = end
        level_of[sid] = levels
    if gathered:
        return points
    snapped: List[Dict] = []
    for p in points:
        if "ug1" not in p:
            snapped.append(p)
            continue
        level = level_of[p.get("series_id", 0)][p["ug1"]]
        snapped.append(p if level == p["ug1"] else {**p, "ug1": level})
    return snapped


def get_available_series(
    all_points: List[Dict],
    series_labels: Optional[Dict[int, str]] = None,
) -> List[Dict]:
    """List available data sources for analysis.

    Returns list of {series_id, label, n_points, has_ug2_sweep}.
    First entry (series_id=None) is current scan if present.
    """
    if series_labels is None:
        series_labels = {}

    sources: List[Dict] = []
    seen: Set[int] = set()
    for p in all_points:
        sid = p.get("series_id", 0)
        if sid not in seen:
            seen.add(sid)
            sp = [x for x in all_points if x.get("series_id", 0) == sid]
            label = series_labels.get(sid, "Current scan" if sid == 0 else f"#{sid}")
            sources.append({
                "series_id": sid,
                "label": label,
                "n_points": len(sp),
                "has_ug2_sweep": len({round(x.get("ug2", 0), 1) for x in sp}) > 1,
            })
    sources.sort(key=lambda s: s["series_id"])
    return sources


# ═══════════════════════════════════════════════════════════════════════════
#  SRK Uncertainty
# ═══════════════════════════════════════════════════════════════════════════

# The key of the relative uncertainty of each of S, R and K — in what
# estimate_srk_uncertainty returns and in every record that keeps it.
SRK_UNCERTAINTY_KEYS: Dict[str, str] = {"s": "s_rel", "r": "r_rel",
                                        "k": "k_rel"}


def relative_uncertainty(uncertainty: Optional[Dict],
                         value_key: str) -> Optional[float]:
    """Relative uncertainty (0..1) of S, R or K (``value_key`` "s", "r"
    or "k") in an uncertainty record; ``None`` when it has none."""
    return (uncertainty or {}).get(SRK_UNCERTAINTY_KEYS[value_key])


def average_uncertainty(results: Sequence[Dict]) -> Dict[str, float]:
    """Mean relative uncertainty across repeats (keys with data only),
    under the keys the estimate itself uses — the ± of the averaged
    S/R/K, said alike by the line and by the AVG row of the results."""
    out: Dict[str, float] = {}
    for value_key, key in SRK_UNCERTAINTY_KEYS.items():
        told = [value for value in (relative_uncertainty(r.get("uncertainty"), value_key) for r in results)
                if value is not None]
        if told:
            out[key] = sum(told) / len(told)
    return out


def average_srk(results: Sequence[Dict]) -> Optional[Dict]:
    """S, R and K of several results as of one, each over the results that
    carry it: a result where R and K were not found (S computed from the
    curves alone — the program writes such files itself) still gives its S.
    ``None`` — no result carries S.

    What is measured are the slopes of the current, S over the grid and 1/R
    over the anode, and it is the slopes that are averaged: a repeat whose
    slope over the anode was nearly lost in the noise gave a huge R, and drew
    the mean of the resistances after it. K is the one slope over the other.
    The relative uncertainty of each goes with it (``average_uncertainty``)."""
    def mean(slopes: List[float]) -> Optional[float]:
        middle = sum(slopes) / len(slopes) if slopes else 0.0
        return middle if middle > 0.0 else None

    of_the_grid = [r["s"] for r in results if r.get("s") is not None]
    if not of_the_grid:
        return None
    # (a tube that draws nothing was measured: its S is a nought)
    s = sum(of_the_grid) / len(of_the_grid)
    over_the_anode = mean([1.0 / r["r"] for r in results if r.get("r")])
    with_k = [r for r in results if r.get("s") and r.get("k")]
    s_of_k, slope_of_k = mean([r["s"] for r in with_k]), mean([r["s"] / r["k"] for r in with_k])
    averaged: Dict = {"s": s, "r": 1.0 / over_the_anode if over_the_anode else None,
                      "k": s_of_k / slope_of_k if s_of_k and slope_of_k else None}
    # (that of a figure no result has is none)
    carried = [{"uncertainty": {key: value for name, key in SRK_UNCERTAINTY_KEYS.items()
                                for value in (relative_uncertainty(r.get("uncertainty"), name),)
                                if r.get(name) is not None and value is not None}} for r in results]
    uncertainty = average_uncertainty(carried)
    if uncertainty:
        averaged["uncertainty"] = uncertainty
    if any(r.get(SRK_APPROXIMATE) for r in results):
        averaged[SRK_APPROXIMATE] = True
    return averaged


def srk_of_a_record(results: Sequence[Dict]) -> Dict:
    """What the record of a measurement keeps of its S/R/K, whoever saves it:
    the figures with how sure they are, how they were found, and each repeat."""
    average = average_srk(results) or {}
    uncertainty = average.get("uncertainty")
    return {
        # (an extra key: a record without it reads as before)
        "srk": {**{figure: average.get(figure) for figure in SRK_UNCERTAINTY_KEYS},
                **({"uncertainty": uncertainty} if uncertainty else {})},
        "srk_method": SRK_METHOD_MEASURED if average else SRK_METHOD_NONE,
        "srk_results": [{**{figure: result[figure] for figure in SRK_UNCERTAINTY_KEYS},
                         "uncertainty": result.get("uncertainty")} for result in results]}


def estimate_srk_uncertainty(
    s: Optional[float],
    r: Optional[float],
    delta_ua: float,
    delta_ug1: float,
    n_repeats: int = 5,
    sigma_ua: float = 1.0,
    sigma_ug1: float = 0.04,
    sigma_ia: float = 0.05,
    levels: int = 2,
) -> Dict[str, Optional[float]]:
    """Estimate relative uncertainty (0..1) for S, R, K.

    Accuracy bands cross-checked against "Gamma Electronics —
    Transconductance Tube Tester Test Standard", see SOURCES_INDEX.md.

    Uses error propagation on central-difference formulas:
      S = ΔIa / (2·δVg)   →  σ(S)/S = √((σ_ΔIa/ΔIa)² + (σ_Vg/δVg)²)
      R = 2·δVa / ΔIa     →  σ(R)/R = √((σ_ΔIa/ΔIa)² + (σ_Va/δVa)²)
      K = S·R              →  σ(K)/K = √((σ(S)/S)² + (σ(R)/R)²)

    With more than the two *levels* of the grid at the edges of the zone S is
    the slope of a line through n of them, and σ(S) falls as that of a
    regression over evenly spaced points: by √(6·(n−1) / (n·(n+1))). R is the
    mean of as many slopes: that averages the noise of the current, not the
    resolution of the two anode voltages, which are the same for each.

    Args:
        sigma_ua:  single-reading Ua resolution (V), default UA_RESOLUTION_V
        sigma_ug1: single-reading Ug1 resolution (V), default UG1_RESOLUTION_V
        sigma_ia:  single-reading Ia noise (mA), default IA_NOISE_200MA
        levels:    grid biases the zone was measured at, edge to edge
    """
    levels = max(levels, 2)
    of_a_line = math.sqrt(6.0 * (levels - 1) / (levels * (levels + 1)))
    of_a_mean = math.sqrt(2.0 / levels)
    noise = _noise_of_a_difference(sigma_ia, n_repeats)

    s_rel = None
    if s is not None and abs(s) > EPS:
        err_ia, err_vg = _errors_over_a_step(
            abs(s * 2 * delta_ug1), noise, sigma_ug1, delta_ug1)
        s_rel = of_a_line * math.sqrt(err_ia ** 2 + err_vg ** 2)

    r_rel = None
    if r is not None and abs(r) > EPS:
        err_ia, err_va = _errors_over_a_step(
            abs(2 * delta_ua / r), noise, sigma_ua, delta_ua)
        r_rel = math.sqrt((of_a_mean * err_ia) ** 2 + err_va ** 2)

    k_rel = None
    if s_rel is not None and r_rel is not None:
        k_rel = math.sqrt(s_rel ** 2 + r_rel ** 2)

    return {SRK_UNCERTAINTY_KEYS["s"]: s_rel, SRK_UNCERTAINTY_KEYS["r"]: r_rel,
            SRK_UNCERTAINTY_KEYS["k"]: k_rel}
