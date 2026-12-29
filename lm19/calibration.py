"""Software calibration for LM19 tube tester measurement channels.

Each channel has a linear correction: corrected = raw * gain + offset.
READ channels correct measurements from the device.
SET channels correct commands sent to the device.

Default coefficients (gain=1.0, offset=0.0) are transparent — no correction.

Ia has two hardware ranges (20 mA / 200 mA) that the firmware switches with
hysteresis (up above ~16.5 mA as reported, down below ~14.7 mA). Each range
is calibrated independently: ia_low_read / ia_high_read. The range a reading
came from cannot be told from the value inside the hysteresis band, so every
Ia read carries the range the firmware reports for it (``?Rg;``) and
``apply_read("ia", x, ia_range=...)`` selects the slot by that flag.

The current channels are calibrated through a load resistor: the two points
of a channel are chosen in current for the resistor the user has
(``calibration_points``), the source voltage of each point is U = I·R and
the reference current is the voltage across the resistor divided by R
(``reference_current_ma``).
"""


from __future__ import annotations

import logging
import math
import os
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from statistics import median, stdev
from typing import Any, Dict, List, Optional, Sequence, Tuple

from lm19.constants import (
    EPS_COARSE, IA_HW_SCALE, IA_RANGE_20MA, IA_RANGE_200MA,
    MA_PER_A,
)
from lm19.config import TOLD_BY_THE_WINDOW
from lm19.io_utils import RecordUnreadable, read_record, write_json
from lm19.protocol import (
    PARAM_IH,
    PARAM_UA,
    PARAM_UG1,
    PARAM_UG2,
    PARAM_UH,
    UG1_RESOLUTION_V,
)

log = logging.getLogger(__name__)

# IA_HW_SCALE imported from lm19.constants

# Denominator guard for two-point fits and gain inversion
_EPS_DENOM = 1e-12

# Calibration file schema version. No migration ladder exists: it is made
# with the first real migration, not speculatively.
CALIBRATION_FILE_VERSION = 2

# The channels. Every value the tester measures has a correction of its
# reading; every voltage and current it is told has one of the command.
CHANNEL_UA = "ua"
CHANNEL_UG1 = "ug1"
CHANNEL_UG2 = "ug2"
CHANNEL_UH = "uh"
CHANNEL_IH = "ih"
CHANNEL_IA = "ia"
CHANNEL_IG2 = "ig2"
ALL_SET_CHANNELS = (CHANNEL_UA, CHANNEL_UG1, CHANNEL_UG2, CHANNEL_UH, CHANNEL_IH)
ALL_READ_CHANNELS = ALL_SET_CHANNELS + (CHANNEL_IA, CHANNEL_IG2)
# The channel whose corrections a value of the tester is told with
CHANNEL_OF_PARAM = {
    PARAM_UA: CHANNEL_UA, PARAM_UG1: CHANNEL_UG1, PARAM_UG2: CHANNEL_UG2,
    PARAM_UH: CHANNEL_UH, PARAM_IH: CHANNEL_IH,
}

# The two corrections of a channel: what its reading means, and what is to
# be sent to get a value. With the channel they name an entry of
# calibration.json (``ua_read``, ``ua_set``).
CAL_READ = "read"
CAL_SET = "set"
CAL_DIRECTIONS = frozenset({CAL_READ, CAL_SET})
# The anode current has a channel of its own on each range of the tester
CHANNEL_IA_LOW = "ia_low"
CHANNEL_IA_HIGH = "ia_high"
IA_RANGE_CHANNELS = (CHANNEL_IA_LOW, CHANNEL_IA_HIGH)
# The entries there are: a correction of the reading for each channel, the
# anode current by its range; one of the command for what is told.
_ENTRIES = frozenset(
    {(channel, CAL_SET) for channel in ALL_SET_CHANNELS}
    | {(channel, CAL_READ) for channel in ALL_READ_CHANNELS + IA_RANGE_CHANNELS
       if channel != CHANNEL_IA})
# The supplies whose reading of 0 says that they are off (``apply_read``). A
# grid at 0 V is a bias like any other, and a current of 0 is what its zero is
# corrected by.
_OFF_READS_NOTHING = frozenset({CHANNEL_UA, CHANNEL_UG2, CHANNEL_UH, CHANNEL_IH})
# Firmware range flag (`?Rg;`) → calibration slot of an Ia reading
IA_RANGE_CHANNEL = {IA_RANGE_20MA: CHANNEL_IA_LOW, IA_RANGE_200MA: CHANNEL_IA_HIGH}

# Where the reference voltage of a current-calibration point came from
# (stored in the channel's ``quality`` per point): the tester's own
# calibrated source-voltage reading, or an external voltmeter.
REFERENCE_DEVICE = "device"
REFERENCE_VOLTMETER = "voltmeter"
REFERENCE_SOURCES = frozenset({REFERENCE_DEVICE, REFERENCE_VOLTMETER})

# ── load-resistor calibration points ────────────────────────────────
# The two points of a current channel are chosen in CURRENT for the load
# resistor the user has, so that any resistor in a wide range works.
# Bounds: the HV source is used from CAL_SOURCE_MIN_V (the regulator works
# from there) to CAL_SOURCE_MAX_V (margin under the 300 V limit); the 20 mA
# range is left below the firmware's switch-down (~14.7 mA reported), so
# the range comes back by itself when a voltage step switched it up early
# (the charging current of the output capacitor can, while Ua ramps); the
# 200 mA range is entered above the switch-up (~16.5 mA) with a margin and
# used as high as the resistor allows, under the OVERIA trip (~204 mA). The
# Ig2 top stays at 20 mA although the channel reads to ~40 mA: few tubes
# draw more screen current, and 20 mA at the source maximum already loads
# the resistor with 5.8 W.
CAL_SOURCE_MIN_V = 30.0
CAL_SOURCE_MAX_V = 290.0
# channel → (the low point is at least …, the high point is at most …), mA
CAL_POINT_BOUNDS_MA: Dict[str, Tuple[float, float]] = {
    CHANNEL_IA_LOW: (5.0, 13.0),
    CHANNEL_IA_HIGH: (20.0, 150.0),
    CHANNEL_IG2: (10.0, 20.0),
}
# A two-point fit needs its points apart: below this span the gain is noise.
CAL_MIN_FIT_SPAN_MA = 5.0
# ... and this share of it between two points as they were taken: the source
# is set in whole volts, and may itself not be calibrated yet.
CAL_TAKEN_SPAN_SHARE = 0.8
# A correction that moves one of the two values it was made at by more than
# this share is no fault of a fit, and more than the tester on the bench
# needed (up to 5 % on one of its ranges): a figure it rests on may be
# wrong. The next value in a row of resistors is 7 to 10 % off. (Near zero
# a step or two of the reading are as much.)
CAL_LARGE_CORRECTION = 0.06
CAL_LARGE_CORRECTION_STEPS = 2.0
# The hot point may load the resistor to this share of its power rating —
# a resistor near its rating drifts by a percent or more between the points.
CAL_RESISTOR_POWER_FRACTION = 0.5
# Recommended resistor windows (derived from the bounds above at the source
# limits: ia_low 30 V / 5 mA … 290 V / 13 mA; ig2 30 V / 10 mA … 290 V / 20 mA;
# ia_high 290 V / 150 mA … a 10 mA span above 20 mA at 290 V) and the power
# rating that keeps the hot point of a resistor in the window under the
# power fraction.
CAL_RESISTOR_RECOMMENDED_OHM: Dict[str, Tuple[float, float]] = {
    CHANNEL_IA_LOW: (6_000.0, 22_000.0),
    CHANNEL_IA_HIGH: (2_000.0, 10_000.0),
    CHANNEL_IG2: (3_000.0, 14_000.0),
}
CAL_RESISTOR_RECOMMENDED_W: Dict[str, float] = {
    CHANNEL_IA_LOW: 5.0,
    CHANNEL_IA_HIGH: 25.0,
    CHANNEL_IG2: 10.0,
}
# One resistor for all three channels: inside every channel's window (the
# lower end is the E-series value above the 6 kΩ where the Ia-low low point
# meets the source minimum); the rating keeps the full high point of the
# 200 mA range at the lower end (6.8 kΩ: 42.6 mA, 12.4 W). The lower the
# value, the wider the 200 mA fit and the hotter its top point.
CAL_RESISTOR_ONE_FOR_ALL_OHM: Tuple[float, float] = (6_800.0, 10_000.0)
CAL_RESISTOR_ONE_FOR_ALL_W = 25.0

# ── an output on its way ─────────────────────────────────────────────
# The fewest readings that tell a movement from noise: of six, the steps of
# a movement passed for the noise.
STILL_JUDGED_BY = 10
# How far an output may have gone in half a run, and how far one reading may
# be from the middle one, in deviations of the noise; the steps of the
# reading one of them may be off by (half a step of noise does that); and
# the share of the reading for either (a load resistor warms up, and a meter
# is good for a few times more).
STILL_HALVES_DEVIATIONS = 3.0
STILL_READING_DEVIATIONS = 7.0
STILL_READING_STEPS = 2.0
STILL_CREEP = 0.001
# So many of the readings of a run may be wild: with the leads on, one in
# ten was on the bench, and whoever waited for fifty without one waited in
# vain.
STILL_WILD_SHARE = 0.2
# White noise, in its deviations: the middle distance of a reading from the
# middle one; and how much more a median of several scatters than their mean.
_DISTANCE_OF_NOISE = 0.6745
_A_MEDIAN_SCATTERS = 1.2533
# (3.2 - 3.0 is more than two steps of 0.1)
_IN_FLOATS = 1.0 + EPS_COARSE


def _scatter(readings: Sequence[float]) -> float:
    """The noise of some readings, in its deviations. (By the middle distance
    from the middle one: a few wild ones do not change it.)"""
    middle = median(readings)
    return (median(abs(reading - middle) for reading in readings)
            / _DISTANCE_OF_NOISE)


def resting(readings: Sequence[float], step: float) -> List[int]:
    """The places of the readings a mean may be taken of, once a run of at
    least ``STILL_JUDGED_BY`` shows noise and no movement: all but the wild
    ones (an answer has no checksum: a digit lost makes 50 of 250; and the
    leads pick up a pulse now and then). None while the output moves, with
    more wild ones than ``STILL_WILD_SHARE``, or with a wild one at the end:
    the next ones tell whether it was, or whether the output has gone to
    another level, the one a meter shows by now.

    An output is on its way long after the command: on the bench the grid
    let go from its lock takes 4 s to -2 V, and the firmware moves a heater
    by 1/255 of its range per frame, 15 s from 3 to 12 V. So the movement is
    looked for first, and the wild ones in a run that has none. How far the
    output went is the middle difference between a reading and the one half
    a run later. A wild reading spoils one of these; the mean of a half it
    moves as a whole, and one that made up for the way of a heater let it
    pass for a heater at rest. The output moves if that is more than a step
    of the reading, a creep, or what the noise explains: the smaller of the
    scatter about that way and of the later half's own. (A way that slows
    down scatters about a straight one, but not within its later half.)

    What is kept in the end has to stand still as a whole, by the means of
    its halves and the deviation of the later one, for there is no wild
    reading among them any more: beside one, the last of a way at the
    beginning of a run was no more than two differences of five.
    """
    step *= _IN_FLOATS
    middle = median(readings)
    creep = STILL_CREEP * abs(middle)
    half = len(readings) // 2
    apart = len(readings) - half
    went = median(later - earlier for earlier, later
                  in zip(readings, readings[apart:]))
    about_the_way = [reading - went / apart * at
                     for at, reading in enumerate(readings)]
    noise = min(_scatter(about_the_way), _scatter(readings[half:]))

    def is_explained(way: float, half: int, deviation: float) -> bool:
        return abs(way) <= max(step, creep, STILL_HALVES_DEVIATIONS
                               * math.sqrt(2.0 / half) * deviation)

    if not is_explained(went, half, _A_MEDIAN_SCATTERS * noise):
        return []
    # (a way widens the scatter of a run, and a wild reading hid in it)
    far = max(STILL_READING_STEPS * step, creep, STILL_READING_DEVIATIONS
              * min(_scatter(readings), _scatter(about_the_way)))
    places = [at for at, reading in enumerate(readings)
              if abs(reading - middle) <= far]
    if (len(readings) - len(places) > STILL_WILD_SHARE * len(readings)
            or places[-1] != len(readings) - 1):
        return []
    kept = [readings[at] for at in places]
    half = len(kept) // 2
    moved = (sum(kept[-half:]) - sum(kept[:half])) / half
    return places if is_explained(moved, half, stdev(kept[-half:])) else []


def correction_share(gain: float, offset: float, value: float,
                     step: float) -> float:
    """By what share of it a correction moves a value; none where it is no
    more than the ``CAL_LARGE_CORRECTION_STEPS`` the value is read in."""
    corrected = gain * value + offset
    moved = abs(corrected - value)
    if (moved <= CAL_LARGE_CORRECTION_STEPS * step * _IN_FLOATS
            or not corrected):
        return 0.0
    return moved / abs(corrected)


# ── range stitch ─────────────────────────────────────────────────────
# The two Ia ranges are stitched inside the firmware's hysteresis band: one
# current is read on the 20 mA range (approached from below, where the
# tester stays on it) and on the 200 mA range (approached from above, where
# it stays on that one), and the 200 mA READ offset is set so that both
# calibrated values agree. The step at the switch-over then vanishes by
# construction: the two readings describe the same current seconds apart,
# so the load resistor's value and drift play no part.
CAL_STITCH_MA = 15.4            # inside the band on both sides (switch-up ~16.5 reported, switch-down ~14.7)
CAL_STITCH_START_MA = 13.0      # below the switch-down: the 20 mA range is certain after one frame
# What charges the output of the anode supply on its way up goes through the
# same shunt, and is missing on its way down: a tenth of a milliampere of a
# frame's mean for a volt. A step may not take the reading out of the band: 1.1
# mA over the current of the stitch, and 0.7 under it. (Back from above in one
# step of 44 V it went through, and the tester was on its lower range again.)
CAL_STITCH_STEP_V = 5.0
CAL_STITCH_ABOVE_MA = 20.0      # above the band: selects the 200 mA range


def _by_small_steps(start: int, end: int) -> List[int]:
    """The voltages from one to the other, both included, no further apart
    than ``CAL_STITCH_STEP_V``."""
    step = int(CAL_STITCH_STEP_V) if end > start else -int(CAL_STITCH_STEP_V)
    return [*range(start, end, step), end]


def stitch_voltages(resistor_ohm: float) -> Tuple[List[int], int, List[int]]:
    """For a load of *resistor_ohm*: the way to the voltage of the stitch from
    below the band of the ranges, that voltage, and the way to it from above.
    Both by steps too small to change the range."""
    if resistor_ohm <= 0:
        raise ValueError("resistor must be positive")
    v_stitch = int(round(CAL_STITCH_MA * resistor_ohm / MA_PER_A))
    v_start = int(round(CAL_STITCH_START_MA * resistor_ohm / MA_PER_A))
    v_above = int(round(CAL_STITCH_ABOVE_MA * resistor_ohm / MA_PER_A))
    return _by_small_steps(v_start, v_stitch), v_stitch, _by_small_steps(v_above, v_stitch)


def stitched_high_offset(calibration: "CalibrationData", dev_low_ma: float,
                         dev_high_ma: float, gain_high: float) -> float:
    """READ offset of the 200 mA range that makes its calibrated value at the
    stitch current equal the 20 mA range's calibrated value there:
    ``o = apply_read(ia_low, dev_low) − gain_high · dev_high``."""
    on_low_range = calibration.apply_read(CHANNEL_IA, dev_low_ma, ia_range=IA_RANGE_20MA)
    return on_low_range - gain_high * dev_high_ma


@dataclass(frozen=True)
class CalibrationPoints:
    """The two target currents of a current channel for one load resistor."""

    low_ma: float
    high_ma: float
    # The high point was cut back by the resistor's power rating; the
    # value the source alone would allow is kept for the hint to the user.
    power_limited: bool
    high_unlimited_ma: float

    @property
    def span_ma(self) -> float:
        return self.high_ma - self.low_ma

    @property
    def usable(self) -> bool:
        return self.span_ma >= CAL_MIN_FIT_SPAN_MA

    def volts(self, resistor_ohm: float) -> Tuple[float, float]:
        """Source voltages (whole volts) of the two points through
        *resistor_ohm*. A usable pair lies inside the source window by
        construction; an unusable one (low above high) is clamped to it so
        a preview never shows a voltage the source cannot set."""
        def clamp(ma: float) -> float:
            return float(round(min(max(ma * resistor_ohm / MA_PER_A, CAL_SOURCE_MIN_V), CAL_SOURCE_MAX_V)))
        return clamp(self.low_ma), clamp(self.high_ma)

    def power_w(self, resistor_ohm: float) -> float:
        """Resistor power at the high (hotter) point."""
        return (self.high_ma / MA_PER_A) ** 2 * resistor_ohm


def calibration_points(channel: str, resistor_ohm: float,
                       power_w: Optional[float] = None) -> CalibrationPoints:
    """Target currents of *channel* for a load of *resistor_ohm* rated
    *power_w* (``None`` or 0: rating unknown, the source alone limits).

    Low point: the channel's floor, or more when the source minimum gives
    more through this resistor. High point: the channel's cap, or less when
    the source maximum or the power rating gives less. Whether the pair is
    good enough for a fit is ``usable``; this function never refuses a
    resistor, the caller shows why it is unusable.
    """
    if channel not in CAL_POINT_BOUNDS_MA:
        raise ValueError(f"no load-resistor points for channel {channel!r}")
    if resistor_ohm <= 0:
        raise ValueError("resistor must be positive")
    floor_ma, cap_ma = CAL_POINT_BOUNDS_MA[channel]
    low = max(CAL_SOURCE_MIN_V / resistor_ohm * MA_PER_A, floor_ma)
    high_unlimited = min(CAL_SOURCE_MAX_V / resistor_ohm * MA_PER_A, cap_ma)
    high = high_unlimited
    limited = False
    if power_w is not None and power_w > 0:
        by_power = (CAL_RESISTOR_POWER_FRACTION * power_w / resistor_ohm) ** 0.5 * MA_PER_A
        if by_power < high:
            high = by_power
            limited = True
    return CalibrationPoints(low, high, limited, high_unlimited)


def resistor_too_small(channel: str, resistor_ohm: float) -> bool:
    """Whether the least voltage of the source already gives more current
    through this resistor than *channel* is calibrated up to."""
    _floor_ma, cap_ma = CAL_POINT_BOUNDS_MA[channel]
    return CAL_SOURCE_MIN_V / resistor_ohm * MA_PER_A > cap_ma


def recommended_power_w(channel: str, resistor_ohm: float) -> float:
    """Rating (W) under which this resistor keeps the full high point of
    *channel*: the power at the unlimited high point over the fraction."""
    pts = calibration_points(channel, resistor_ohm)
    return (pts.high_unlimited_ma / MA_PER_A) ** 2 * resistor_ohm / CAL_RESISTOR_POWER_FRACTION

CHANNEL_UNITS = {
    CHANNEL_UA: "V", CHANNEL_UG1: "V", CHANNEL_UG2: "V", CHANNEL_UH: "V",
    CHANNEL_IH: "A", CHANNEL_IA: "mA", CHANNEL_IA_LOW: "mA", CHANNEL_IA_HIGH: "mA",
    CHANNEL_IG2: "mA",
}

# Default meter accuracy (±% of reading) per channel
DEFAULT_METER_ACCURACY_PCT: Dict[str, float] = {
    CHANNEL_UA: 0.5, CHANNEL_UG1: 0.5, CHANNEL_UG2: 0.5, CHANNEL_UH: 0.5,
    CHANNEL_IH: 1.0, CHANNEL_IA_LOW: 1.0, CHANNEL_IA_HIGH: 1.0, CHANNEL_IG2: 1.0,
}

# Hardware limits for SET clamping (physical units).
# Ug1 uses the canonical negative physical domain: clamping a negative
# bias toward 0 V
# would mean maximum anode current — the dangerous direction.
SET_LIMITS = {
    CHANNEL_UA: (0.0, 300.0),
    CHANNEL_UG1: (-24.0, 0.0),
    CHANNEL_UG2: (0.0, 300.0),
    CHANNEL_UH: (0.0, 15.0),
    CHANNEL_IH: (0.0, 2.5),
}

# Gain sanity bounds per channel (for UI validation)
GAIN_BOUNDS = {
    "default": (0.80, 1.20),
}

# Offset sanity bounds per channel (physical units, for UI validation)
OFFSET_BOUNDS = {
    CHANNEL_UA: (-10.0, 10.0),
    CHANNEL_UG1: (-1.0, 1.0),
    CHANNEL_UG2: (-10.0, 10.0),
    CHANNEL_UH: (-1.0, 1.0),
    CHANNEL_IH: (-0.1, 0.1),
    CHANNEL_IA: (-1.0, 1.0),
    CHANNEL_IG2: (-1.0, 1.0),
}


def coefficient_bounds(channel: str) -> Tuple[Tuple[float, float],
                                              Tuple[float, float]]:
    """Sanity bounds for one slot's gain and offset, as ``((lo, hi), (lo, hi))``.

    The two Ia slots share the offset window of the channel they split: the
    ranges differ in resolution, not in what a plausible offset is. Unknown
    channel → KeyError (programming error, surfaces per failure-visibility
    principle 1).
    """
    base = channel.replace("_low", "").replace("_high", "")
    return GAIN_BOUNDS["default"], OFFSET_BOUNDS[base]


def fit_within_bounds(channel: str, gain: float, offset: float) -> bool:
    """Sanity-check a fitted (gain, offset) pair against GAIN/OFFSET_BOUNDS.

    An out-of-bounds fit almost always means a meter unit or sign error
    (mV vs V, ×10 range). With feedforward a stored bad fit drives
    real commands — e.g. a ug1 SET gain of 0.1 would bias the grid toward
    0 V (maximum anode current) — so callers must refuse such fits loudly
    instead of storing them. Unknown channel → KeyError (programming
    error, surfaces per failure-visibility principle 1).
    """
    (gain_lo, gain_hi), (off_lo, off_hi) = coefficient_bounds(channel)
    return gain_lo <= gain <= gain_hi and off_lo <= offset <= off_hi


class PointsAlike(ValueError):
    """The two points of a fit are one: no line goes through them."""


@dataclass
class ChannelCal:
    gain: float = 1.0
    offset: float = 0.0
    calibrated_at: Optional[str] = None
    quality: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def is_default(self) -> bool:
        return self.gain == 1.0 and self.offset == 0.0

    def is_by_the_wizard(self) -> bool:
        """... and not typed in by hand: the wizard keeps how it was made."""
        return self.quality is not None

    def apply(self, value: float) -> float:
        return value * self.gain + self.offset


def _channel_key(channel: str, direction: str) -> str:
    """The entry of a correction. One there is none of is an error of the
    caller: with an entry of its own the value would go on uncorrected, and
    nobody would hear of it."""
    if (channel, direction) not in _ENTRIES:
        raise KeyError(f"no {direction!r} correction of a channel {channel!r}")
    return f"{channel}_{direction}"


def _default_meter_accuracy() -> Dict[str, float]:
    return dict(DEFAULT_METER_ACCURACY_PCT)


@dataclass(frozen=True)
class CalibrationState:
    """The coefficients as they stood before a change, to go back to
    (``CalibrationData.snapshot``)."""
    channels: Dict[str, ChannelCal]
    meter_accuracy_pct: Dict[str, float]
    # they differed from those of the file
    dirty: bool


def _default_channels() -> Dict[str, ChannelCal]:
    channels: Dict[str, ChannelCal] = {}
    for ch in ALL_READ_CHANNELS:
        if ch == CHANNEL_IA:
            for ia_ch in IA_RANGE_CHANNELS:
                channels[_channel_key(ia_ch, CAL_READ)] = ChannelCal()
        else:
            channels[_channel_key(ch, CAL_READ)] = ChannelCal()
    for ch in ALL_SET_CHANNELS:
        channels[_channel_key(ch, CAL_SET)] = ChannelCal()
    return channels


class CalibrationData:
    """Manages per-channel calibration coefficients with load/save/apply."""

    def __init__(
        self,
        channels: Optional[Dict[str, ChannelCal]] = None,
        meter_accuracy_pct: Optional[Dict[str, float]] = None,
    ) -> None:
        self.channels: Dict[str, ChannelCal] = channels or _default_channels()
        self.meter_accuracy_pct: Dict[str, float] = (
            meter_accuracy_pct or _default_meter_accuracy()
        )
        self._dirty = False
        # the channels whose corrections the file has and no command follows
        self.refused: List[str] = []

    @property
    def dirty(self) -> bool:
        return self._dirty

    def for_a_run(self) -> "CalibrationData":
        """A copy, as it stands now. The coefficients are edited while a run
        goes on, and are those of the next one: a scan came out with a part of
        its points by the old ones and a part by the new, and a step in every
        curve between them."""
        return deepcopy(self)

    # ── Apply corrections ────────────────────────────────────────────

    def apply_read(self, channel: str, decoded_value: float,
                   ia_range: Optional[int] = None) -> float:
        """Physical value of a decoded device reading.

        ``"ia"`` needs *ia_range* — the range flag the firmware reported for
        this very reading (``LM19Serial.get_ia_real``); it picks the
        ``ia_low`` / ``ia_high`` slot. A missing or misplaced flag is a
        call-site bug, hence ``TypeError`` (never caught as a comm error);
        an unknown flag value is a data error (``ValueError``).

        A supply that is off reads 0 and is at 0: its correction is a line
        drawn through the voltages it was made at. With one of +3 V the panel
        showed "Ua 3 V" over a tester at rest, and every point of a triode was
        saved with a screen of 3 V.
        """
        if channel == CHANNEL_IA:
            if ia_range is None:
                raise TypeError(
                    "apply_read('ia') needs the range flag of the reading "
                    "(ia_range=...), see LM19Serial.get_ia_real")
            ia_ch = IA_RANGE_CHANNEL.get(ia_range)
            if ia_ch is None:
                raise ValueError(f"Unknown Ia range flag: {ia_range!r}")
            key = _channel_key(ia_ch, CAL_READ)
        else:
            if ia_range is not None:
                raise TypeError(
                    f"ia_range is only meaningful for 'ia', not {channel!r}")
            key = _channel_key(channel, CAL_READ)
        ch = self.channels.get(key)
        if ch is None or (decoded_value == 0.0 and channel in _OFF_READS_NOTHING):
            return decoded_value
        return ch.apply(decoded_value)

    def read_inverse(self, channel: str, value: float) -> float:
        """Inverse of apply_read: device-domain reading for a physical value.

        Used as ``verify_target`` in the feedforward settle flow — the
        reading the device is expected to report once the physical value
        equals the target. Currents are never commanded and their range
        selection is ambiguous in the physical domain, so "ia" is rejected.
        """
        if channel == CHANNEL_IA:
            raise ValueError(
                "read_inverse is undefined for 'ia' — currents are not commanded")
        key = _channel_key(channel, CAL_READ)
        ch = self.channels.get(key)
        if ch is None:
            return value
        if abs(ch.gain) < _EPS_DENOM:
            raise ValueError(f"READ gain for '{channel}' is effectively zero")
        return (value - ch.offset) / ch.gain

    def derive_set_two_point(
        self, channel: str,
        commanded_low: float, dev_low: float,
        commanded_high: float, dev_high: float,
    ) -> Tuple[float, float]:
        """Derive SET coefficients from (commanded, device reading) pairs.

        The multimeter is only needed for the READ calibration.
        The SET correction is the inverse of the DAC transfer observed
        through the calibrated READ channel:
        ``actual_phys = apply_read(device reading)``.
        Requires a current READ calibration for *channel* — a stale READ
        makes the derived SET wrong in exactly the same proportion.
        """
        actual_low = self.apply_read(channel, dev_low)
        actual_high = self.apply_read(channel, dev_high)
        return self.compute_set_two_point(
            commanded_low, actual_low, commanded_high, actual_high)

    def apply_set(self, channel: str, desired_value: float) -> float:
        """What is to be sent for an output to stand at a value, within what
        the instrument can be told (``SET_LIMITS``)."""
        key = _channel_key(channel, CAL_SET)
        ch = self.channels.get(key)
        if ch is None:
            return desired_value
        corrected = ch.apply(desired_value)
        limits = SET_LIMITS.get(channel)
        if limits:
            lo, hi = limits
            if corrected < lo or corrected > hi:
                log.warning(
                    "SET calibration for %s clamped: %.3f → [%.1f, %.1f]",
                    channel, corrected, lo, hi,
                )
                corrected = max(lo, min(hi, corrected))
        return corrected

    def command_for(self, channel: str, value: float) -> float:
        """What is sent for a value asked for: ``apply_set`` - but for a supply
        that is to be off, which is told a clean zero. Its correction is a line
        drawn through the voltages it was made at: of a heater set to nothing it
        made 0.3 V, of an anode 3 V. (A grid at 0 V is at a bias like any
        other.)"""
        if value <= 0.0 and channel in _OFF_READS_NOTHING:
            return 0.0
        return self.apply_set(channel, value)

    def asked_by(self, channel: str, command: float) -> float:
        """... and the value asked for by a command the tester holds."""
        if command == 0.0 and channel in _OFF_READS_NOTHING:
            return 0.0
        return self.set_inverse(channel, command)

    def set_inverse(self, channel: str, command: float) -> float:
        """Where an output stands that was told *command* as it is: the
        inverse of ``apply_set``, its limits apart. For the commands that go
        out raw and are verified all the same (the lock of the grid)."""
        ch = self.channels.get(_channel_key(channel, CAL_SET))
        if ch is None:
            return command
        if abs(ch.gain) < _EPS_DENOM:
            raise ValueError(f"SET gain for '{channel}' is effectively zero")
        return (command - ch.offset) / ch.gain

    def get_channel(self, channel: str, direction: str) -> ChannelCal:
        key = _channel_key(channel, direction)
        ch = self.channels.get(key)
        if ch is None:
            ch = ChannelCal()
            self.channels[key] = ch
        return ch

    def set_channel(self, channel: str, direction: str,
                    gain: float, offset: float,
                    timestamp: Optional[str] = None,
                    quality: Optional[Dict[str, Any]] = None) -> None:
        key = _channel_key(channel, direction)
        ts = timestamp or datetime.now().isoformat(timespec="seconds")
        self.channels[key] = ChannelCal(
            gain=gain, offset=offset, calibrated_at=ts, quality=quality,
        )
        self._dirty = True

    def set_meter_accuracy(self, channel: str, percent: float) -> bool:
        """How good the meter was that a channel was calibrated with, ±%.
        Whether that is something new."""
        _channel_key(channel, CAL_READ)         # (one there is none of is a slip)
        if self.meter_accuracy_pct.get(channel) == percent:
            return False
        self.meter_accuracy_pct[channel] = percent
        self._dirty = True
        return True

    def reset_channel(self, channel: str, direction: str) -> None:
        key = _channel_key(channel, direction)
        self.channels[key] = ChannelCal()
        self._dirty = True

    def reset_all(self) -> None:
        self.channels = _default_channels()
        self._dirty = True

    # ── Two-point calibration math ───────────────────────────────────

    @staticmethod
    def compute_two_point(
        ref_low: float, ref_high: float,
        dev_low: float, dev_high: float,
    ) -> Tuple[float, float]:
        """Compute gain+offset from two reference/device pairs.

        Model: ref = dev * gain + offset
        Returns (gain, offset).
        """
        if abs(dev_high - dev_low) < _EPS_DENOM:
            raise PointsAlike("Device readings at two points are identical")
        gain = (ref_high - ref_low) / (dev_high - dev_low)
        offset = ref_low - dev_low * gain
        return gain, offset

    @staticmethod
    def reference_current_ma(resistor_ohm: float, voltage_v: float) -> float:
        """Reference current through a known load resistor: I = U / R.

        The current channels are calibrated against a resistor and a
        voltmeter across it (no ammeter): the voltmeter reading and the
        resistor value give the true current in mA.
        """
        if resistor_ohm <= _EPS_DENOM:
            raise ValueError("Load resistor value must be positive")
        return voltage_v / resistor_ohm * MA_PER_A

    # ── SET calibration math ─────────────────────────────────────────

    @staticmethod
    def compute_set_two_point(
        commanded_low: float, actual_low: float,
        commanded_high: float, actual_high: float,
    ) -> Tuple[float, float]:
        """Compute SET gain+offset from two commanded/actual pairs.

        We want: corrected_command = desired * gain + offset
        such that the hardware produces 'desired' when we send 'corrected_command'.

        Given: actual = commanded * hw_gain + hw_offset  (hardware model)
        We need: commanded = (desired - hw_offset) / hw_gain = desired/hw_gain - hw_offset/hw_gain
        So: gain = 1/hw_gain, offset = -hw_offset/hw_gain
        """
        if abs(commanded_high - commanded_low) < _EPS_DENOM:
            raise PointsAlike("Commanded values at two points are identical")
        hw_gain = (actual_high - actual_low) / (commanded_high - commanded_low)
        hw_offset = actual_low - commanded_low * hw_gain
        if abs(hw_gain) < _EPS_DENOM:
            raise PointsAlike("Hardware gain is effectively zero")
        set_gain = 1.0 / hw_gain
        set_offset = -hw_offset / hw_gain
        return set_gain, set_offset

    # ── Snapshot for undo ────────────────────────────────────────────

    def snapshot(self) -> CalibrationState:
        return CalibrationState(deepcopy(self.channels),
                                dict(self.meter_accuracy_pct), self._dirty)

    def restore(self, state: CalibrationState) -> None:
        self.channels = deepcopy(state.channels)
        self.meter_accuracy_pct = dict(state.meter_accuracy_pct)
        # (put back as it was saved, it is saved: "modified" stood on over it)
        self._dirty = state.dirty

    # ── Persistence ──────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        data: Dict[str, Any] = {
            "version": CALIBRATION_FILE_VERSION,
            "meter_accuracy_pct": self.meter_accuracy_pct,
            "channels": {},
        }
        for key, ch in self.channels.items():
            data["channels"][key] = asdict(ch)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replace: calibration.json is the single source of
        # every feedforward coefficient — a crash mid-write would truncate
        # it and silently reset the tester to uncalibrated defaults on the
        # next start. A plain write_json stays the convention for measurement
        # files (many, individually re-creatable); this file is unique and
        # expensive to redo.
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        write_json(tmp_path, data)
        os.replace(tmp_path, path)
        self._dirty = False
        log.info("Calibration saved to %s", path)

    @classmethod
    def load(cls, path: Path) -> "CalibrationData":
        """The calibration of a file. What of it cannot be used is at its
        default, and said: in the log, and for the channels in ``refused``."""
        if not path.exists():
            log.warning("No calibration file at %s, using defaults", path)
            return cls()
        try:
            raw = read_record(path)
        except RecordUnreadable as exc:
            log.warning("Failed to parse calibration file %s: %s", path, exc)
            return cls()

        def part(name: str) -> Dict[str, Any]:
            """A part of the file; none where it is no object."""
            given = raw.get(name, {})
            if isinstance(given, dict):
                return given
            log.warning("Calibration file %s: %r is no object — using the defaults for it",
                        path, name)
            return {}

        channels = _default_channels()
        refused: List[str] = []
        raw_channels = part("channels")

        # Migrate v1 ia_read → ia_low_read + ia_high_read
        if "ia_read" in raw_channels and "ia_low_read" not in raw_channels:
            raw_channels["ia_low_read"] = raw_channels.pop("ia_read")
            raw_channels.setdefault("ia_high_read", raw_channels["ia_low_read"])

        for key, vals in raw_channels.items():
            if key in channels and isinstance(vals, dict):
                try:
                    channels[key] = ChannelCal(
                        gain=float(vals.get("gain", 1.0)),
                        offset=float(vals.get("offset", 0.0)),
                        calibrated_at=vals.get("calibrated_at"),
                        quality=vals.get("quality"),
                    )
                except (TypeError, ValueError) as exc:
                    # Valid JSON with a non-numeric gain/offset (hand-edited
                    # or partially written file) used to crash the app at
                    # startup. Degrade the single channel to the
                    # identity default — loudly.
                    log.warning(
                        "Calibration channel %s has a corrupt value (%s) — "
                        "using identity defaults for it", key, exc,
                        extra={TOLD_BY_THE_WINDOW: True})
                    refused.append(key)

        # Validate every stored fit against sanity bounds. With
        # feedforward a bad coefficient drives real commands, so an
        # implausible fit (corrupted or hand-edited file, meter unit
        # error) is reset loudly instead of silently obeyed.
        for key, ch in channels.items():
            if ch.is_default():
                continue
            channel = key.rsplit("_", 1)[0]
            if not fit_within_bounds(channel, ch.gain, ch.offset):
                log.warning(
                    "Calibration %s (gain=%.6f, offset=%.4f) is outside "
                    "sane bounds — reset to default; re-run the wizard",
                    key, ch.gain, ch.offset, extra={TOLD_BY_THE_WINDOW: True})
                channels[key] = ChannelCal()
                refused.append(key)

        meter_acc = _default_meter_accuracy()
        for k, v in part("meter_accuracy_pct").items():
            if k in meter_acc:
                try:
                    meter_acc[k] = float(v)
                except (TypeError, ValueError) as exc:
                    log.warning("Calibration: the accuracy of the meter for %s is no "
                                "number (%s) — using %s %%", k, exc, meter_acc[k])

        log.info("Calibration loaded from %s (%d channels)", path, len(raw_channels))

        # SET coefficients are applied as feedforward to every working-point
        # command: whoever reads the log sees why a command is not the value
        # on the screen.
        active_set = [key for key, ch in channels.items()
                      if key.endswith("_set") and not ch.is_default()]
        if active_set:
            log.info(
                "SET calibration is applied to all working-point commands "
                "(feedforward): %s", ", ".join(sorted(active_set)))

        loaded = cls(channels, meter_acc)
        loaded.refused = refused
        return loaded

    # ── Helpers ──────────────────────────────────────────────────────

    def calibrated_channels_count(self) -> int:
        return sum(1 for ch in self.channels.values() if not ch.is_default())

    def summary(self) -> str:
        parts = []
        for key, ch in sorted(self.channels.items()):
            if not ch.is_default():
                parts.append(f"{key}: gain={ch.gain:.6f} offset={ch.offset:.4f}")
        return "; ".join(parts) if parts else "all defaults"


def rest_bias(calibration: Optional[CalibrationData]) -> float:
    """The grid bias a run starts from: the most negative the instrument can
    be told, as far as the grid of this one goes when told so.

    An output that gives less than it is told does not come to -24 V, and no
    correction brings it there: the command ends at its limit. Waited for
    there, it was a setpoint that failed — and a measurement refused.
    """
    deepest = SET_LIMITS[CHANNEL_UG1][0]
    if calibration is None:
        return deepest
    stands = calibration.set_inverse(CHANNEL_UG1, deepest)
    # toward zero by a part of a step: the command stays inside its limit
    return max(deepest, math.ceil(stands / UG1_RESOLUTION_V) * UG1_RESOLUTION_V)


def bias_it_comes_to(calibration: Optional[CalibrationData], ug1: float) -> float:
    """The grid bias asked for, as far as this instrument goes: from
    ``rest_bias`` to what stands on its grid when it is told nought. One that
    gives a little more than it is told does not come to 0 V either, and a
    tube of no bias was refused for the eighth of a volt."""
    if calibration is None:
        return ug1
    highest = min(0.0, calibration.set_inverse(CHANNEL_UG1, 0.0))
    return max(rest_bias(calibration), min(ug1, highest))
