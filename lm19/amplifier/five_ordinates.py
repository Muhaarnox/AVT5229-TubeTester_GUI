"""The distortion of one tube by five ordinates: HD2 and HD3.

The current is read at the bias, at both ends of the swing and half way to each
(the selected-ordinate method of "Radiotron Designer's Handbook, 4th ed.", see
SOURCES_INDEX.md).

Pure logic; no Qt.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Optional, Tuple

from lm19.amplifier.constants import (
    KEY_HD3_NOT_READ,
    MIN_B1_MA,
    MIN_SIGNAL_POWER_SHARE,
    MIN_SWING_V,
    UG1_MATCH_TOLERANCE_V,
)
from lm19.amplifier.crossings import find_intersections_model
from lm19.amplifier.figures import (
    KEY_CYCLE,
    StageFigures,
    _over_a_cycle,
    _power_of_the_peaks,
    _supply_and_efficiency,
    _with_the_screen,
    cut_off_share,
    stage_class,
)
from lm19.amplifier.loadlines import LoadLine
from lm19.amplifier.rest_point import _model_at_rest
from lm19.amplifier.signal_line import line_under_a_tone
from lm19.amplifier.stage_points import interp_intersection, signal_current
from lm19.amplifier.swing import (
    _five_ordinate_window,
    _level_between_bias_and_ends,
    _levels_in_the_swing,
    _swing_too_small,
)
from lm19.constants import MODEL_UA_MAX_DEFAULT_V, MODEL_UA_MIN_V

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

# A current read below zero by more than this, mA, is no current of a tube: the
# swing was pushed past what the crossings hold.
_BELOW_ZERO_MA = -0.01


class FiveOrdinates(NamedTuple):
    """The signal at the negative end of the swing, half way to it, at the
    bias, half way to the positive end and at it, mA."""

    low: float
    low_half: float
    rest: float
    high_half: float
    high: float

    @property
    def swing(self) -> float:
        """Peak to peak."""
        return self.high - self.low

    @property
    def fundamental(self) -> float:
        return (self.swing + (self.high_half - self.low_half)) / 3.0

    @property
    def second(self) -> float:
        return (self.high + self.low - 2.0 * self.rest) / 4.0

    @property
    def third(self) -> float:
        return (self.swing - 2.0 * (self.high_half - self.low_half)) / 6.0


class _Reading(NamedTuple):
    """The stage at the five drives of a swing, between its crossings."""

    low: Dict
    low_half: Dict
    center: Dict
    high_half: Dict
    high: Dict

    def of_the_signal(self) -> FiveOrdinates:
        """The signal is the LOAD current: the anode current itself unless the
        stage is coupled through transformer windings."""
        return FiveOrdinates(*map(signal_current, self))


def _drives_of(center: float, half_swing: float) -> Tuple[float, ...]:
    """The five drives, from the negative end of the swing to the positive."""
    low, high = center - half_swing, center + half_swing
    return low, (low + center) / 2.0, center, (center + high) / 2.0, high


def compute_distortion(
    intersections: List[Dict],
    ug1_bias: Optional[float] = None,
    half_swing: Optional[float] = None,
    ub: Optional[float] = None,
    rest: Optional[Dict] = None,
) -> Optional[StageFigures]:
    """5-point harmonic distortion analysis of a stage off its crossings.

    ``rest`` — the point the tube rests at, where the line under signal does
    not run through it (:func:`line_under_signal`); else the crossing at the
    bias is that point.

    The third harmonic is None and ``thd`` the second alone
    (``KEY_HD3_NOT_READ``) when no crossing stands between the bias and the
    ends of the swing. The power of the supply, the efficiency and the
    dissipation under signal need ``ub``. ``None`` — the crossings do not hold
    the swing (:func:`diagnose_distortion` says why).
    """
    if len(intersections) < 3 or _swing_too_small(half_swing):
        return None
    pts = sorted(intersections, key=lambda p: p["ug1"])
    asked = (float(half_swing) if half_swing is not None and half_swing >= MIN_SWING_V
             else None)
    window = _five_ordinate_window(pts, ug1_bias, half_swing)
    if window is None:
        return None
    center, half_swing, cut = window
    ug1_0 = center["ug1"]
    at_rest = center if rest is None else rest
    i_0, ua_0 = at_rest["ia"], at_rest["ua"]

    drives = _drives_of(ug1_0, half_swing)
    low, low_half, _at_the_bias, high_half, high = (
        interp_intersection(pts, at) for at in drives)
    read = _Reading(low, low_half, center, high_half, high)
    levels = [p["ug1"] for p in pts]
    if not _levels_in_the_swing(levels, ug1_0, half_swing):
        return None
    signal = read.of_the_signal()
    b1 = signal.fundamental
    if b1 <= MIN_B1_MA:
        return None
    hd2 = abs(signal.second / b1) * 100.0
    # Bias and swing ends on three crossings with none between: the
    # half-swing ordinates lie on the chords and the third harmonic is zero
    # whatever the tube — not a reading. The second is one (the bend across
    # the three), so THD is that harmonic alone, and the result says so.
    hd3_read = _level_between_bias_and_ends(levels, ug1_0, half_swing)
    hd3 = abs(signal.third / b1) * 100.0 if hd3_read else None

    i_min, i_max = read.low["ia"], read.high["ia"]
    if cut and min(i_0, i_min, i_max) < _BELOW_ZERO_MA:
        return None
    pout_mw = _power_of_the_peaks(signal.swing, abs(read.low["ua"] - read.high["ua"]))
    cycle = _over_a_cycle(pts, ug1_0, half_swing)
    pdc_mw, eta_pct = _supply_and_efficiency(ub, cycle["ia_mean"], pout_mw)

    return {
        "hd2": hd2, "hd3": hd3, "thd": math.hypot(hd2, hd3 or 0.0), "pout_mw": pout_mw,
        KEY_HD3_NOT_READ: not hd3_read,
        "ug1_0": ug1_0, "ua_0": ua_0, "ia_0": i_0,
        "ua_mean": cycle["ua_mean"], "ia_mean": cycle["ia_mean"],
        "i_max": i_max, "i_min": i_min,
        "ua_max": read.low["ua"], "ua_min": read.high["ua"],
        "half_swing": half_swing,
        # A manual swing is a reading between levels; an unset one is,
        # unless every ordinate stands on a level.
        "interpolated": asked is not None or any(
            all(abs(level - at) >= UG1_MATCH_TOLERANCE_V for level in levels)
            for at in drives),
        "requested_half_swing": asked,
        "manual_swing_clamped": cut,
        # against the stage itself, not against a figure in milliwatts
        "insufficient_signal": pout_mw < MIN_SIGNAL_POWER_SHARE * ua_0 * i_0,
        "pt_neg": read.low, "pt_low_half": read.low_half,
        "pt_center": {"ug1": ug1_0, "ua": ua_0, "ia": i_0},
        "pt_high_half": read.high_half, "pt_pos": read.high,
        "amp_class": stage_class(cut_off_share(cycle["ia"], i_0, i_min)),
        "pdc_mw": pdc_mw, "eta_pct": eta_pct,
        "pa_signal_mw": None if pdc_mw is None else cycle["pa_signal_mw"],
        KEY_CYCLE: cycle[KEY_CYCLE],
    }


def compute_distortion_model(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    intersections: List[Dict],
    ug1_bias: Optional[float] = None,
    half_swing: Optional[float] = None,
    *,
    ug2: float = 0.0,
    ua_range: Tuple[float, float] = (MODEL_UA_MIN_V, MODEL_UA_MAX_DEFAULT_V),
    ub: Optional[float] = None,
) -> Optional[StageFigures]:
    """Five ordinates of a stage that has a MODEL.

    ``intersections`` — the stage at the measured levels — set the
    window exactly as they do for measured curves: the bias kept inside
    them, the widest swing they leave. The five ordinates are then read
    off the model at their own drive voltages instead of between the
    crossings. On the drive axis of a stage with feedback the measured
    levels stand far apart (ten times as far for a cathode follower),
    and a straight line between two of them is not the stage: it read a
    follower at 6 % of distortion where its spectrum has 2.5 %.

    An ordinate the model has no crossing for (a tube cut off there)
    leaves the reading between the crossings, as on measured curves.
    """
    pts = sorted(intersections, key=lambda p: p["ug1"])
    window = (_five_ordinate_window(pts, ug1_bias, half_swing)
              if len(pts) >= 3 else None)
    rest: Optional[Dict] = None
    if window is not None:
        center, swing, _cut = window
        # the bias itself: a crossing that stands next to it is not it
        at = center["ug1"] if ug1_bias is None else ug1_bias
        ordinates = [at - swing, at - swing / 2.0, at,
                     at + swing / 2.0, at + swing]
        # a crossing that stands next to an ordinate is not taken for it;
        # the others move with the line
        others = [p["ug1"] for p in pts
                  if all(abs(p["ug1"] - u) >= UG1_MATCH_TOLERANCE_V
                         for u in ordinates)]
        line = line_under_a_tone(model, load_line, at, swing, ug2)
        found = find_intersections_model(
            model, line, ordinates + others, ug2=ug2, ua_range=ua_range,
            ug1_bias=ug1_bias, solve_first=True)
        if all(any(p["ug1"] == u for p in found) for u in ordinates):
            intersections = found
            rest = _model_at_rest(model, line, at, ug2)
    return _with_the_screen(compute_distortion(
        intersections, ug1_bias=ug1_bias, half_swing=half_swing, ub=ub,
        rest=rest), intersections, model, ug2)
