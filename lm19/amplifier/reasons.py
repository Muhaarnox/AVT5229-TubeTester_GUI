"""Why a stage has no figures (``DIST_ERR_*``), with the figures the reason names.

``diagnose_distortion`` tells it by the crossings of the load line alone: too
few of them, none on one side of the bias, too few inside the swing;
``diagnose_pp_distortion`` — by the composite of a pair. The same crossings
stand for two stages it cannot tell apart, and what it advises — a wider swing,
a finer scan — helps neither (``reason_of_the_stage``):

- the anode goes above the scan. In a stage with a transformer it swings
  around the supply voltage: on the half of the cycle that cuts the tube off
  it stands far above it, and above the highest voltage the curves were taken
  at. The grid levels of that half are in the data, and the line meets them
  only beyond their scan: a scan to a higher anode voltage helps, or a model.
  So it does with a hot curve that the dissipation limit of its scan has cut
  short, and there only a model helps, or another line;
- the levels stand too far apart whatever the scan: on the drive axis of a
  cathode follower there are ``1 / (1 - gain)`` times fewer of them to a volt
  than in the scan. A model helps.

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple

from lm19.amplifier.constants import (
    DIST_ERR_ANODE_BEYOND_SCAN,
    DIST_ERR_BIAS_AT_EDGE,
    DIST_ERR_BIAS_OUTSIDE,
    DIST_ERR_FEW_INTERSECTIONS,
    DIST_ERR_FOLLOWER_SPARSE,
    DIST_ERR_MANUAL_SWING_SMALL,
    DIST_ERR_NO_REST_POINT,
    DIST_ERR_NO_SIGNAL,
    DIST_ERR_PP_NO_COMPOSITE,
    DIST_ERR_PP_NO_LEVEL_BETWEEN,
    DIST_ERR_SPARSE_DATA,
    DIST_ERR_UNKNOWN,
    MIN_B1_MA,
    MIN_CURVES_IN_SWING,
    MIN_SWING_V,
    SWING_HOLD_TOLERANCE_V,
)
from lm19.amplifier.crossings import MeasuredStage, find_intersections
from lm19.amplifier.five_ordinates import FiveOrdinates
from lm19.amplifier.loadlines import (
    CathodeFollowerLoadLine,
    LoadLine,
    PushPullLoadLine,
    ResistiveLoadLine,
    TransformerLoadLine,
)
from lm19.amplifier.pair_composite import _composite_half_swing, stage_composite
from lm19.amplifier.pair_on_curves import LEAST_POINTS
from lm19.amplifier.rest_point import rest_on_curves
from lm19.amplifier.stage_points import (
    grid_cathode_voltage,
    interp_intersection,
    signal_current,
)
from lm19.amplifier.swing import (
    _five_ordinate_window,
    _level_between_bias_and_ends,
    _levels_in_the_swing,
    _swing_too_small,
)
from lm19.amplifier.tube_curves import CurvesOfATube, PointsOrCurves, screen_slice
from lm19.config import DEFAULT_LIMITS
from lm19.constants import GRID_STANDS_WITHIN_V
from lm19.plotting.grids import GridSteps, called_by_its_setting

log = logging.getLogger(__name__)

# ── module local constants ──
# The reasons of a stage whose line crosses too few curves, or too few on one
# side of the bias: the ones a scan that ends too low has.
_TOO_FEW_CROSSINGS = frozenset({
    DIST_ERR_FEW_INTERSECTIONS, DIST_ERR_BIAS_OUTSIDE, DIST_ERR_BIAS_AT_EDGE,
    DIST_ERR_SPARSE_DATA,
})


# ─── By the crossings of the load line ───────────────────────────────────

def diagnose_distortion(
    intersections: List[Dict],
    ug1_bias: Optional[float] = None,
    half_swing: Optional[float] = None,
) -> str:
    """Why ``compute_distortion`` gives no figures off these crossings: a
    ``DIST_ERR_*`` code. ``DIST_ERR_UNKNOWN`` — nothing here stands in the way
    of them: they are there, or were lost to something further in (a swing
    pushed into Ia < 0)."""
    if len(intersections) < 3:
        return DIST_ERR_FEW_INTERSECTIONS

    # (the levels stand by the voltage between grid and cathode: the drive of a
    # follower carries its output, and makes a volt of the 0.05 V a level is
    # read beside its setting)
    levels = [grid_cathode_voltage(p) for p in intersections]
    if ug1_bias is not None and not (
            min(levels) - GRID_STANDS_WITHIN_V <= ug1_bias <= max(levels) + GRID_STANDS_WITHIN_V):
        return DIST_ERR_BIAS_OUTSIDE
    drives = sorted(p["ug1"] for p in intersections)
    lowest, highest = drives[0], drives[-1]
    target = ug1_bias if ug1_bias is not None else (lowest + highest) / 2.0
    if _swing_too_small(half_swing):
        return DIST_ERR_MANUAL_SWING_SMALL
    bias = max(lowest, min(highest, target))
    widest = min(bias - lowest, highest - bias)
    if widest < MIN_SWING_V:
        return DIST_ERR_BIAS_AT_EDGE
    is_set = half_swing is not None and half_swing >= MIN_SWING_V
    read_at = min(half_swing, widest) if is_set else widest
    if not _levels_in_the_swing(drives, bias, read_at):
        return DIST_ERR_SPARSE_DATA

    # Crossings at nearly equal currents leave no fundamental: the line does
    # cross the curves where it should, and there is no signal all the same.
    probe = window_b1_probe(intersections, ug1_bias=ug1_bias,
                            half_swing=half_swing)
    if probe is not None and probe["b1"] <= MIN_B1_MA:
        return DIST_ERR_NO_SIGNAL

    return DIST_ERR_UNKNOWN


def window_b1_probe(
    intersections: List[Dict],
    ug1_bias: Optional[float] = None,
    half_swing: Optional[float] = None,
) -> Optional[Dict[str, float]]:
    """The window of currents and the 5-point fundamental, ``{"i_min",
    "i_max", "b1"}`` (mA) — for a reason, not for a result: read as
    ``compute_distortion`` reads them, so that a near-zero ``b1`` here is the
    one it refused, and a panel can SHOW the flat window. ``None`` — there is
    no window (such a stage has a reason of its own)."""
    if len(intersections) < 3:
        return None
    pts = sorted(intersections, key=lambda p: p["ug1"])
    window = _five_ordinate_window(pts, ug1_bias, half_swing)
    if window is None:
        return None
    center, swing, _cut = window
    ug1_0 = center["ug1"]
    low, low_half, high_half, high = (
        interp_intersection(pts, ug1_0 + away)
        for away in (-swing, -swing / 2.0, swing / 2.0, swing))
    signal = FiveOrdinates(*map(
        signal_current, (low, low_half, center, high_half, high)))
    return {"i_min": low["ia"], "i_max": high["ia"], "b1": signal.fundamental}


def diagnosis_figures(
    code: Optional[str],
    crossings: List[Dict],
    ug1_bias: Optional[float] = None,
    half_swing: Optional[float] = None,
    scanned: Optional[List[Dict]] = None,
    measured: Sequence[Dict] = (),
    run: Optional[GridSteps] = None,
) -> Optional[Dict]:
    """The figures the reason ``code`` names, read off what it was found
    on — one reading for the panel and for every window that gives the
    reason of a stage (``dist_error_params``): too few crossings — how
    many, and how far up the anode the curves were scanned (``scanned``:
    the points of the screen level, given for measured curves only); a
    bias outside or at the edge of the grid levels the load line crosses
    — their span, by what those of the ``measured`` points were set to, by their
    ``run`` where it is known (the levels, whatever drive the cathode of the
    stage makes of them); a
    signal too weak — the current window and the
    fundamental. ``None`` — the reason names no figures."""
    if code == DIST_ERR_FEW_INTERSECTIONS:
        if not scanned:
            return None
        # pre-formatted: a count is not a voltage
        return {"n": str(len(crossings)),
                "ua_max": f"{max(p['ua'] for p in scanned):.0f}"}
    if not crossings:
        return None
    if code in (DIST_ERR_BIAS_OUTSIDE, DIST_ERR_BIAS_AT_EDGE):
        # the crossings of the screen level the reason was found at, not
        # every level of the plot
        ug1s, called = [grid_cathode_voltage(p) for p in crossings], called_by_its_setting(measured, run)
        return {"lo": called(min(ug1s)), "hi": called(max(ug1s)), "bias": ug1_bias}
    if code == DIST_ERR_NO_SIGNAL:
        probe = window_b1_probe(crossings, ug1_bias=ug1_bias,
                                half_swing=half_swing)
        if probe is not None:
            return {"imin": probe["i_min"], "imax": probe["i_max"],
                    # pre-formatted: a 0.003 mA fundamental would show
                    # as "0.0" through the generic .1f formatting
                    "b1": f"{probe['b1']:.3f}"}
    return None


# ─── By the measured curves of the stage ─────────────────────────────────

def reason_on_curves(
    points: List[Dict],
    load_line: LoadLine,
    ug1_bias: float,
    half_swing: Optional[float] = None,
    ug2_filter: Optional[float] = None,
    run: Optional[GridSteps] = None,
) -> Tuple[Optional[str], Optional[Dict]]:
    """Why the measured curves give no five-ordinate figures of the
    stage of ``load_line``, with the figures the reason names — found in
    the order the analysis finds it: the rest point of a transformer
    stage (the signal line runs through it), the crossings, the window.
    ``(code, figures)``; ``DIST_ERR_UNKNOWN`` — nothing stands in the way of
    the figures. A window that diagnosed the crossings alone named "too few
    crossings" where the panel said there is no rest point."""
    if (isinstance(load_line, TransformerLoadLine)
            and rest_on_curves(points, load_line, ug1_bias,
                               ug2_filter=ug2_filter) is None):
        return DIST_ERR_NO_REST_POINT, None
    crossings = find_intersections(points, load_line, ug2_filter=ug2_filter,
                                   ug1_bias=ug1_bias)
    code = diagnose_distortion(crossings, ug1_bias=ug1_bias,
                               half_swing=half_swing)
    return code, diagnosis_figures(
        code, crossings, ug1_bias, half_swing,
        scanned=screen_slice(points, ug2_filter) or points, measured=points, run=run)


def reason_of_the_stage(
    code: Optional[str],
    figures: Optional[Dict],
    points: PointsOrCurves,
    load_line: LoadLine,
    ug1_bias: float,
    half_swing: Optional[float] = None,
    ug2_filter: Optional[float] = None,
) -> Tuple[Optional[str], Optional[Dict]]:
    """The reason ``code`` of the crossings, with the ``figures`` it names, as
    that of a single-ended stage: a follower whose levels stand too far apart
    (``DIST_ERR_FOLLOWER_SPARSE``), an anode above the scan
    (``DIST_ERR_ANODE_BEYOND_SCAN``, with how far up the curves are needed and
    were taken) — where the curves continued beyond it would give the figures;
    any other is handed back as it came."""
    if isinstance(load_line, CathodeFollowerLoadLine):
        return ((DIST_ERR_FOLLOWER_SPARSE, figures)
                if code == DIST_ERR_SPARSE_DATA else (code, figures))
    if code not in _TOO_FEW_CROSSINGS:
        return code, figures
    lacking = _curve_lacking(points, load_line, ug1_bias, half_swing, ug2_filter)
    if lacking is None:
        return code, figures
    needed, taken = math.ceil(lacking[0]), math.floor(lacking[1])
    log.warning("no figures at Ug1 = %.2f V: the anode goes up to %d V, the "
                "curves end at %d V", ug1_bias, needed, taken)
    return DIST_ERR_ANODE_BEYOND_SCAN, {
        "ua": str(needed), "ua_max": str(taken), "volts": str(needed - taken),
        "tester": f"{DEFAULT_LIMITS['ua_max']:g}"}


def _curve_lacking(
    points: PointsOrCurves, load_line: LoadLine, ug1_bias: float,
    half_swing: Optional[float], ug2_filter: Optional[float],
) -> Optional[Tuple[float, float]]:
    """``(anode voltage the line meets it at, that its scan ends at)`` of the
    curve that lacks the most, out of the fewest the stage needs beyond their
    scan to have figures; ``None`` — they would give none either."""
    tube = CurvesOfATube.of(points, ug2_filter)
    ends = {level: float(ua[-1]) for level, ua, _ia in tube.curves}
    stage = MeasuredStage(tube, load_line, ug1_bias)
    if isinstance(load_line, TransformerLoadLine) and stage.rest is not None:
        met = stage.on_every_curve(load_line)
    elif isinstance(load_line, ResistiveLoadLine):
        met = [{"ug1": level, "ua": ua, "ia": ia} for level, ua, ia
               in tube.on_one_grid.met_by(load_line.ub, load_line.ra)]
    else:
        return None

    def lack(point: Dict) -> float:
        return point["ua"] - ends[grid_cathode_voltage(point)]

    beyond = sorted((p for p in met if lack(p) > 0.0), key=lambda p: p["ua"])
    crossed = stage.crossings()
    for count in range(1, len(beyond) + 1):
        reached = crossed + beyond[:count]
        if (_gives_figures(reached, ug1_bias, half_swing)
                and (count == len(beyond)
                     or _holds(reached, ug1_bias, half_swing))):
            worst = max(beyond[:count], key=lack)
            return worst["ua"], ends[grid_cathode_voltage(worst)]
    return None


def _gives_figures(crossings: List[Dict], ug1_bias: float,
                   half_swing: Optional[float]) -> bool:
    # ("unknown" — nothing stands in the way of the figures)
    return diagnose_distortion(crossings, ug1_bias, half_swing) == DIST_ERR_UNKNOWN


def _holds(crossings: List[Dict], ug1_bias: float,
           half_swing: Optional[float]) -> bool:
    """Whether the levels reach down to where the swing asked for takes the
    grid; one left unset is any the levels give."""
    if half_swing is None:
        return True
    drives = [p["ug1"] for p in crossings]
    swing = min(half_swing, max(drives) - ug1_bias)
    return min(drives) <= ug1_bias - swing + SWING_HOLD_TOLERANCE_V


# ─── Of a pair ───────────────────────────────────────────────────────────

def diagnose_pp_distortion(
    points_a: List[Dict],
    load_line: PushPullLoadLine,
    ug1_bias: float,
    points_b: Optional[List[Dict]] = None,
    half_swing: Optional[float] = None,
    ug2_filter: Optional[float] = None,
) -> str:
    """Why ``pp_distortion`` gives no figures of the pair: a ``DIST_ERR_*``
    code."""
    comp = stage_composite(
        points_a, points_b, load_line,
        ug1_bias=ug1_bias, ug2_filter=ug2_filter, half_swing=half_swing,
    )
    drives = [c["ug1"] for c in comp]
    used = (_composite_half_swing(min(drives), max(drives), ug1_bias, half_swing)[0]
            if drives else 0.0)
    if len(comp) < LEAST_POINTS:
        # a load of zero or less gives no composite either; a bias a step from
        # the highest level gives three points of it - a finer step is wanted
        return (DIST_ERR_PP_NO_LEVEL_BETWEEN
                if len(comp) >= MIN_CURVES_IN_SWING
                and not _level_between_bias_and_ends(drives, ug1_bias, used)
                else DIST_ERR_PP_NO_COMPOSITE)

    # (the pair as one tube: its characteristic is the composite)
    code = diagnose_distortion(
        [{"ug1": c["ug1"], "ua": 0.0, "ia": c["ia_composite"]} for c in comp],
        ug1_bias=ug1_bias, half_swing=half_swing)
    if (code in (DIST_ERR_NO_SIGNAL, DIST_ERR_UNKNOWN)
            and not _level_between_bias_and_ends(drives, ug1_bias, used)):
        return DIST_ERR_PP_NO_LEVEL_BETWEEN
    return code
