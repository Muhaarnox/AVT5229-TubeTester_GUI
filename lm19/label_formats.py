"""Centralized label / value format strings for UI display.

Single source of truth — import ``format_label`` everywhere instead of
hard-coding f-string precision.  CSV export and diagnostic error messages
have their own domain-specific formats and are intentionally *not* here.
"""


from __future__ import annotations

import datetime as dt
import math
import re
from typing import Mapping, Optional

from lm19.constants import MW_PER_W, S_PER_MIN, SRK_APPROXIMATE
from lm19.plot_look import (
    LABEL_DETAIL_NAMED,
    LABEL_DETAIL_NUMBER,
    LABEL_DETAIL_UNIT,
)

LABEL_FORMATS: dict[str, str] = {
    # --- Ug1 ---------------------------------------------------------------
    "ug1":          "Ug1 {value:.1f} V",
    "ug1_short":    "{value:.1f}V",
    "ug1_value":    "{value:.2f}",
    "ug1_unit":     "{value:.2f} V",
    # At the end of a curve among many: the number alone — the axis and
    # the legend say what it is — and, where the curve names its screen
    # level, that level after it.
    "ug1_curve":        "{value:g}",
    "ug1_curve_unit":   "{value:g} {volts}",
    "ug1_curve_named":  "Ug1 {value:g} {volts}",
    "curve_level":        " · {value:.0f} {volts}",
    "curve_level_named":  " · Ug2 {value:.0f} {volts}",
    "ua_slice_unit":    "{value:.0f} {volts}",
    "ua_slice_named":   "Ua {value:.0f} {volts}",
    # --- Ug2 ---------------------------------------------------------------
    "ug2":          "Ug2 {value:.0f} V",
    "ug2_value":    "{value:.0f}",
    "ug2_unit":     "{value:.0f} V",
    # --- Ua ----------------------------------------------------------------
    "ua":           "Ua {value:.0f} V",
    "ua_value":     "{value:.0f}",
    "ua_unit":      "{value:.0f} V",
    # --- Ia ----------------------------------------------------------------
    "ia":           "Ia {value:.2f} mA",
    "ia_unit":      "{value:.2f} mA",
    # --- Ig2 ---------------------------------------------------------------
    "ig2":          "Ig2 {value:.2f} mA",
    "ig2_unit":     "{value:.2f} mA",
    # --- Uh / Ih -----------------------------------------------------------
    "uh":           "Uh {value:.2f} V",
    "uh_unit":      "{value:.2f} V",
    "ih":           "Ih {value:.3f} A",
    "ih_unit":      "{value:.3f} A",
    # --- Pa ----------------------------------------------------------------
    "pa":           "Pa {value:.2f} W",
    # A small tube is rated in hundredths of a watt (the screen of a 6AC7
    # 0.38): rounded to tenths, a reading over the limit looks equal to it.
    "pa_unit":      "{value:.2f} W",
    "pa_max":       "Pa_max={limit:.4g}W",
    "ua_max":       "Ua_max={limit:.4g}V",
    "ia_max":       "Ia_max={limit:.4g}mA",
    # --- Pg2 ---------------------------------------------------------------
    "pg2":          "Pg2 {value:.2f} W",
    "pg2_unit":     "{value:.2f} W",
    # --- Load line / amplifier ---------------------------------------------
    "ra":           "Ra={value:.1f}kΩ",
    # the load of any circuit, by the name the circuit gives it
    "load":         "{name}={value:.1f}kΩ",
    "ra_value":     "{value:.1f}",
    "pout_mw":      "Pout={value:.0f}mW",
    "hd":           "HD2={hd2:.1f}%  HD3={hd3:.1f}%",
    # Actual electrode voltages of a stage tied to transformer windings,
    # shown under the drive voltage of a working-line marker.
    "stage_ugk":    "gk {value:.1f}V",
    # ... where a curve stands there, by the name of the curve
    "stage_ugk_of": "gk {grid}",
    "stage_ug2k":   "g2 {value:.0f}V",
    # --- Health / misc -----------------------------------------------------
    "mu":           "{value:.1f}",
    "pct":          "{value:.0f}%",
    "err_abs":      "{value:.2f}±{error:.2f}",
    "err_plain":    "{value:.2f}",
}


# The figure in a format of one value: "{value:.0f}".
_FIGURE_OF_A_FORMAT = re.compile(r"\{value[^}]*\}")


def no_reading(kind: str) -> str:
    """What stands in the place of a reading that has not come: the dash of
    no value, in the unit the format gives a value.

    >>> no_reading("ua_unit")
    '— V'
    """
    return _FIGURE_OF_A_FORMAT.sub(NO_VALUE, LABEL_FORMATS[kind])


def format_label(kind: str, value: float = 0.0, **kwargs: object) -> str:
    """Format a value using the named format from ``LABEL_FORMATS`` (there is no
    other: a name that is not in it is an error of the caller).

    >>> format_label("ug1", -1.5)
    'Ug1 -1.5 V'
    >>> format_label("hd", hd2=2.3, hd3=0.1)
    'HD2=2.3%  HD3=0.1%'
    """
    return LABEL_FORMATS[kind].format(value=value, **kwargs)


# decimals of a power beside its limit, and how many it may take to tell
# the two apart
_POWER_DECIMALS = 2
_POWER_DECIMALS_MAX = 4


def power_against_limit(value: float, limit: float) -> str:
    """A power and the limit it is watched by, W: "0.31/0.456 W". A reading
    over its limit reads so: it takes as many decimals as that needs (0.245
    of 0.24 W, printed "0.24/0.24" in red, told the user nothing)."""
    shown_limit = f"{limit:.4g}"
    for decimals in range(_POWER_DECIMALS, _POWER_DECIMALS_MAX + 1):
        shown = f"{value:.{decimals}f}"
        if value <= limit or float(shown) > float(shown_limit):
            break
    return f"{shown}/{shown_limit} W"


# A grid voltage at the end of a curve is read to a tenth of a volt: a
# level is the mean of noisy readings. One that stands at a quarter of a volt
# was set there, and is said whole.
CURVE_LABEL_DECIMALS = 1
_QUARTERS_OF_A_VOLT = 4
MINUS_SIGN = "−"
# Between a count and a size, and on a button that takes something away.
CROSS_SIGN = "\N{MULTIPLICATION SIGN}"
# A place a long word may be wrapped at; it is not seen.
MAY_BREAK = "\N{ZERO WIDTH SPACE}"


_UG1_CURVE_FORMATS = {
    LABEL_DETAIL_NUMBER: "ug1_curve",
    LABEL_DETAIL_UNIT: "ug1_curve_unit",
    LABEL_DETAIL_NAMED: "ug1_curve_named",
}
_UA_SLICE_FORMATS = {
    LABEL_DETAIL_NUMBER: "ua_value",
    LABEL_DETAIL_UNIT: "ua_slice_unit",
    LABEL_DETAIL_NAMED: "ua_slice_named",
}


def curve_end_label(ug1: float, level: Optional[float] = None,
                    detail: str = LABEL_DETAIL_NUMBER, volts: str = "V") -> str:
    """The label at the end of a curve of a plot with many: its grid
    voltage, with a true minus sign, and the screen voltage after it
    where the curve names its level (``level``). ``detail`` — how much
    the label says: the number alone, with its unit (``volts`` — as the
    rest of the plot writes it), with the names of the quantities.

    >>> curve_end_label(-4.02)
    '−4'
    >>> curve_end_label(-2.5, 249.7)
    '−2.5 · 250 V'
    >>> curve_end_label(-2.5, 249.7, LABEL_DETAIL_NAMED)
    'Ug1 −2.5 V · Ug2 250 V'
    >>> curve_end_label(-0.75)
    '−0.75'
    """
    if (ug1 * _QUARTERS_OF_A_VOLT).is_integer():
        value = ug1 + 0.0
    else:
        # adding zero turns the "minus zero" a rounding leaves into zero
        value = round(ug1, CURVE_LABEL_DECIMALS) + 0.0
    text = format_label(_UG1_CURVE_FORMATS[detail], value, volts=volts)
    if level is not None:
        text += format_label(
            "curve_level_named" if detail == LABEL_DETAIL_NAMED
            else "curve_level", level, volts=volts)
    return text.replace("-", MINUS_SIGN)


# ── Numbers of a printed document ────────────────────────────────────
# A report states a measured value to as many digits as the instrument
# gives it, the same count whatever the quantity.
SIGNIFICANT_DIGITS = 3
# The decimals a field of the program takes, and how near to one of so many a
# number is that one: the last bits of a sum apart.
_DECIMALS_OF_A_FIELD = 2
_THAT_ONE_REL = 1e-9
NO_VALUE = "—"
# What stands between the parts of one line: a lamp and its section, a
# series and its mode, a verdict and what is said beside it.
PARTS_SEPARATOR = " · "
# Before a figure that is the least there is, or the most: the limit of a
# scale, a bound.
AT_LEAST_MARK = "≥"
AT_MOST_MARK = "≤"
# Before a figure read beyond what was measured: an estimate.
ESTIMATE_MARK = "≈"

# ── The mark of something wrong ──────────────────────────────────────
# It stands before a line that tells of it (``warned``) or after a figure.
WARNING_MARK = "⚠"


# a day and a time of day, as they are shown and printed
_DAY, _CLOCK = "%Y-%m-%d", "%H:%M"
DAY_LENGTH = len("2026-01-31")


def warned(text: str) -> str:
    """A line that tells of something wrong, with its mark before it."""
    return f"{WARNING_MARK} {text}"


def change_text(value: float, decimals: int = 1) -> str:
    """How far something has gone: with its sign, for risen and fallen are two
    things - and without one where it stands, as far as the figure shows."""
    text = f"{value:+.{decimals}f}"
    return text if float(text) else text[1:]


def of_slopes(text: str, srk: Mapping[str, object]) -> str:
    """S, R or K as it is written, with the mark of those that were read off the
    curves beside their zone (``constants.SRK_APPROXIMATE``)."""
    return f"~{text}" if srk.get(SRK_APPROXIMATE) and text != NO_VALUE else text


def figure_text(value: Optional[float], decimals: int) -> str:
    """A figure; the dash of no value where it was not measured."""
    return NO_VALUE if value is None else f"{value:.{decimals}f}"


def clock_text(seconds: float) -> str:
    """A time as a clock shows it: 95 s is 1:35."""
    return f"{int(seconds // S_PER_MIN)}:{int(seconds % S_PER_MIN):02d}"


def when_text(timestamp: str) -> str:
    """The moment of a measurement for a reader, to the minute; its day
    where that is all the record says. A text that is no date stays as it
    is."""
    try:
        read = dt.datetime.fromisoformat(timestamp)
    except ValueError:
        return timestamp
    return read.strftime(_DAY if len(timestamp) <= DAY_LENGTH else f"{_DAY} {_CLOCK}")


def _rounded(value: float, digits: int) -> float:
    """``value`` rounded to ``digits`` significant digits."""
    return float(f"{value:.{digits - 1}e}")


def significant(value: Optional[float],
                digits: int = SIGNIFICANT_DIGITS) -> str:
    """A measured value with ``digits`` significant digits, no exponent
    and a true minus sign; a dash for no value.

    >>> significant(48.04)
    '48.0'
    >>> significant(0.0456)
    '0.0456'
    >>> significant(99.96)
    '100'
    >>> significant(1234.5)
    '1230'
    >>> significant(None)
    '—'
    """
    if value is None or not math.isfinite(value):
        return NO_VALUE
    if value == 0:
        return "0"
    rounded = _rounded(value, digits)
    exponent = math.floor(math.log10(abs(rounded)))
    text = f"{rounded:.{max(0, digits - 1 - exponent)}f}"
    return text.replace("-", MINUS_SIGN)


def as_set(value: Optional[float]) -> str:
    """A value somebody SET — a setpoint, a catalogue figure — as it was
    entered, no zeros added. One of more decimals than a field takes was not
    typed: a setting as the device holds it, a figure computed. Of that no more
    than ``SIGNIFICANT_DIGITS`` are said.

    >>> as_set(250.0)
    '250'
    >>> as_set(-7.3)
    '−7.3'
    >>> as_set(-12.25)
    '−12.25'
    >>> as_set(-12.04333)
    '−12'
    >>> as_set(0.0)
    '0'
    """
    if value is None or not math.isfinite(value):
        return NO_VALUE
    # adding zero turns the "minus zero" a rounding leaves into zero
    typed = round(value, _DECIMALS_OF_A_FIELD)
    shown = typed if math.isclose(value, typed, rel_tol=_THAT_ONE_REL) else _rounded(value, SIGNIFICANT_DIGITS)
    text = f"{shown + 0.0:f}".rstrip("0").rstrip(".")
    return text.replace("-", MINUS_SIGN)


def limits_as_set(first: Optional[float], second: Optional[float] = None) -> str:
    """A limit of the tube and, where the second of a pair has another, that of
    it beside.

    >>> limits_as_set(12.0)
    '12'
    >>> limits_as_set(25.0, 12.0)
    '25 / 12'
    >>> limits_as_set(12.0, 0.0)
    '12'
    """
    if not second or second == first:
        return as_set(first)
    return f"{as_set(first)} / {as_set(second)}"


def tracked_screen_text(offset: float, measured: bool = True) -> str:
    """Where a screen that follows the anode stood. A distance read off
    the points of a measurement is given to the volt (it is the middle
    of readings that wander); one somebody SET — ``measured=False`` —
    as it was set.

    >>> tracked_screen_text(-49.7)
    'Ua − 50 V'
    >>> tracked_screen_text(0.2)
    'Ua + 0 V'
    >>> tracked_screen_text(12.5, measured=False)
    'Ua + 12.5 V'
    """
    volts = round(offset) + 0 if measured else offset
    sign = MINUS_SIGN if volts < 0 else "+"
    return f"Ua {sign} {as_set(abs(volts))} V"


def percent_text(value: Optional[float]) -> str:
    """A share of the nominal, whole per cent; a dash for no value."""
    if value is None:
        return NO_VALUE
    # adding zero turns the "minus zero" a rounding leaves into zero
    return f"{round(value) + 0:.0f} %"


def power_text(milliwatts: Optional[float]) -> str:
    """An output power with its unit: milliwatts below a watt, watts
    from it — one rule for every document.

    >>> power_text(40.0)
    '40.0 mW'
    >>> power_text(4200.0)
    '4.20 W'
    """
    if milliwatts is None or not math.isfinite(milliwatts):
        return NO_VALUE
    # the unit goes by the value as it is printed: a power that rounds
    # up to a watt is a watt, not a thousand milliwatts
    if abs(_rounded(milliwatts, SIGNIFICANT_DIGITS)) < MW_PER_W:
        return f"{significant(milliwatts)} mW"
    return f"{significant(milliwatts / MW_PER_W)} W"


# An output power in watts is given to the milliwatt ...
_WATT_DECIMALS = 3
# ... from the power on that leaves it as many significant digits as a report
# gives a figure; a smaller one is given to those digits.
_WATTS_TO_THE_MILLIWATT = 0.1


def watts_text(milliwatts: float) -> str:
    """An output power in watts, without its unit - for a line, or a column,
    that names it. That of a small tube is some milliwatts, or a part of one:
    "0.000 W" told nothing of it.

    >>> watts_text(4213.0)
    '4.213'
    >>> watts_text(15.31)
    '0.0153'
    >>> watts_text(0.437)
    '0.000437'
    """
    watts = milliwatts / MW_PER_W
    if watts < _WATTS_TO_THE_MILLIWATT:
        return significant(watts)
    return f"{watts:.{_WATT_DECIMALS}f}"


def slice_label(ua: float, detail: str = LABEL_DETAIL_NUMBER, volts: str = "V") -> str:
    """The label of a curve taken at one anode voltage (a slice of the
    Transfer plot): that voltage, said with as much ``detail`` and in the
    ``volts`` of the plot.

    >>> slice_label(175.2)
    '175'
    >>> slice_label(175.2, LABEL_DETAIL_NAMED)
    'Ua 175 V'
    """
    return format_label(_UA_SLICE_FORMATS[detail], ua, volts=volts)
