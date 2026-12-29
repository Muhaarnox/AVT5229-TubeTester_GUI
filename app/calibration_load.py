"""The load of a current channel while it is calibrated: a resistor of a known
value in the place of the tube. The two points it gives, the voltages they
need, and what to say of a resistor that will not do."""

from __future__ import annotations

from typing import List, Optional

from lm19.calibration import (
    CAL_MIN_FIT_SPAN_MA,
    CAL_POINT_BOUNDS_MA,
    CAL_READ,
    CAL_RESISTOR_ONE_FOR_ALL_OHM,
    CAL_RESISTOR_ONE_FOR_ALL_W,
    CAL_RESISTOR_RECOMMENDED_OHM,
    CAL_RESISTOR_RECOMMENDED_W,
    CAL_SOURCE_MIN_V,
    CHANNEL_IA_HIGH,
    CHANNEL_IA_LOW,
    CHANNEL_IG2,
    CHANNEL_UA,
    CHANNEL_UG2,
    REFERENCE_DEVICE,
    CalibrationData,
    calibration_points,
    recommended_power_w,
    resistor_too_small,
)
from lm19.constants import OHM_PER_KOHM
from lm19.label_formats import as_set
from i18n_setup import t

# The two points of a current channel are chosen in current for the load
# resistor and its power rating entered on the prep page
# (lm19.calibration.calibration_points — bounds and rationale there); the
# source voltage of each one is U = I·R. The prep page recommends a
# resistor window and rating per channel from the same rule, so a user with
# any resistor sees what it gives before the first measurement.
CURRENT_SOURCE = {
    CHANNEL_IA_LOW: CHANNEL_UA, CHANNEL_IA_HIGH: CHANNEL_UA, CHANNEL_IG2: CHANNEL_UG2}

# Current pages run with Ug1 = 0 (raw command, like every zeroing). At the
# -24 V safe lock the grid charge pump works in bursts whose pulses reach
# the current sensors through the bench leads and bias the readings by a
# lead-dependent 0.1–0.4 mA; at 0 V it only ticks occasionally and the
# sample scatter drops 10–30×. Calibration is a resistor-only procedure
# (prep page says so) — a tube would conduct at Ug1 = 0.
GRID_OPEN_RAW = 0

# Nobody has entered the resistor, or its rating, yet: the field shows a
# dash. And "8.2" typed for 8.2 kOhm has to stand in it and be refused as
# 8 Ohm: a field that did not take it went back to the value before.
NOT_ENTERED = 0.0


def calibrated_by(calibration: CalibrationData, channel: str) -> List[str]:
    """The channels that took their correction from what *channel* reads: the
    currents of a resistor whose voltage the tester measured itself, and the
    upper range of Ia, stitched to the lower one. With *channel* corrected anew
    they stay at its old word: 2 % of the lower range is a step of 0.3 mA where
    the ranges change over."""
    found = []
    for current, source in CURRENT_SOURCE.items():
        made = calibration.get_channel(current, CAL_READ).quality or {}
        by_the_tester = any((made.get(point) or {}).get("reference") == REFERENCE_DEVICE
                            for point in ("low_point", "high_point"))
        if (channel == source and by_the_tester) or (channel == CHANNEL_IA_LOW and made.get("stitch")):
            found.append(current)
    return found


def source_voltage_for(channel: str, point: int, resistor_ohm: float,
                       power_w: Optional[float] = None) -> float:
    """Source voltage (whole volts) of *point* (0 = low, 1 = high) for a
    load of *resistor_ohm* rated *power_w*."""
    return calibration_points(channel, resistor_ohm, power_w).volts(resistor_ohm)[point]


def resistor_problem(channel: str, resistor_ohm: float,
                     power_w: Optional[float] = None) -> Optional[str]:
    """Translated message when the resistor or its rating was not entered,
    or the points it gives are too close for a fit; ``None`` when the pair
    is usable (a high point cut back by the rating is only noted by
    ``points_preview``)."""
    if resistor_ohm == NOT_ENTERED:
        return t("cal.Wiz_resistor_missing")
    pts = calibration_points(channel, resistor_ohm, power_w)
    if pts.usable:
        return t("cal.Wiz_power_missing") if power_w == NOT_ENTERED else None
    r_min, r_max = CAL_RESISTOR_RECOMMENDED_OHM[channel]
    if resistor_too_small(channel, resistor_ohm):
        # (most of all a value in kOhm typed into the field of ohms)
        return t("cal.Wiz_resistor_too_small",
                 resistor=as_set(resistor_ohm), v=f"{CAL_SOURCE_MIN_V:.0f}",
                 i=f"{pts.low_ma:.0f}",
                 r_min=f"{r_min / OHM_PER_KOHM:.0f}", r_max=f"{r_max / OHM_PER_KOHM:.0f}")
    return t("cal.Wiz_resistor_unusable",
             resistor=f"{resistor_ohm:.0f}",
             i_low=f"{pts.low_ma:.1f}", i_high=f"{pts.high_ma:.1f}",
             span=f"{CAL_MIN_FIT_SPAN_MA:.0f}",
             r_min=f"{r_min / OHM_PER_KOHM:.0f}", r_max=f"{r_max / OHM_PER_KOHM:.0f}",
             power=f"{recommended_power_w(channel, resistor_ohm):.0f}")


def points_preview(channel: str, resistor_ohm: float,
                   power_w: Optional[float] = None) -> str:
    """Translated line with the two points for this resistor and rating:
    voltages, currents and the power at the hotter point, plus a note when
    the rating cut the high point back."""
    pts = calibration_points(channel, resistor_ohm, power_w)
    v_low, v_high = pts.volts(resistor_ohm)
    text = t("cal.Wiz_points_preview",
             v_low=f"{v_low:.0f}", v_high=f"{v_high:.0f}",
             i_low=f"{pts.low_ma:.1f}", i_high=f"{pts.high_ma:.1f}",
             p_max=f"{pts.power_w(resistor_ohm):.1f}")
    if pts.power_limited:
        text += "\n" + t("cal.Wiz_power_limited",
                         i=f"{pts.high_ma:.1f}", p=f"{pts.power_w(resistor_ohm):.1f}",
                         i_full=f"{pts.high_unlimited_ma:.1f}",
                         power=f"{recommended_power_w(channel, resistor_ohm):.0f}")
    return text


_LOAD_RECOMMENDATIONS = {
    CHANNEL_IA_LOW: "cal.Wiz_load_rec_ia_low",
    CHANNEL_IA_HIGH: "cal.Wiz_load_rec_ia_high",
    CHANNEL_IG2: "cal.Wiz_load_rec_ig2",
}


def load_recommendation(channel: str) -> str:
    """Translated recommendation for *channel*: resistor window, rating and
    the current bounds, then the one-resistor-for-all line — every number
    from the rule, none in the text."""
    r_min, r_max = CAL_RESISTOR_RECOMMENDED_OHM[channel]
    floor_ma, cap_ma = CAL_POINT_BOUNDS_MA[channel]
    return t(_LOAD_RECOMMENDATIONS[channel],
             r_min=f"{r_min / OHM_PER_KOHM:.0f}", r_max=f"{r_max / OHM_PER_KOHM:.0f}",
             power=f"{CAL_RESISTOR_RECOMMENDED_W[channel]:.0f}",
             i_low=f"{floor_ma:.0f}", i_high=f"{cap_ma:.0f}") + "\n\n" + one_for_all_recommendation()


def one_for_all_recommendation() -> str:
    """Translated line for the user who wants a single load resistor."""
    r_min, r_max = CAL_RESISTOR_ONE_FOR_ALL_OHM
    top = calibration_points(CHANNEL_IA_HIGH, r_min)
    return t("cal.Wiz_load_rec_all",
             r_min=f"{r_min / OHM_PER_KOHM:.1f}", r_max=f"{r_max / OHM_PER_KOHM:.0f}",
             power=f"{CAL_RESISTOR_ONE_FOR_ALL_W:.0f}",
             i_top=f"{top.high_ma:.0f}", p_top=f"{top.power_w(r_min):.0f}")
