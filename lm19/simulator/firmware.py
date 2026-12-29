"""The arithmetic of the tester's firmware (``TTesterLCD.c``).

The tester does not answer with what stands on its outputs but with what its
program makes of it: a ten-bit converter, sums of sixty-four samples, whole
numbers divided with the remainder dropped. A volt of the anode comes back as
a volt less, a bias a few hundredths off, and code that never met it takes
either for a fault. The figures below are the firmware's own, in its own
units.

Nothing here knows of a tube or of time.
"""
from __future__ import annotations

import math

# ── the names it knows, in its own spelling ──────────────────────────────
# (a table of its own, not the one of the program: the simulator stands for
# the instrument, and a slip of the program is to be seen against it)
CHANNEL_UA = "Ua"
CHANNEL_UG1 = "Ug1"
CHANNEL_UG2 = "Ug2"
CHANNEL_UH = "Uh"
CHANNEL_IH = "Ih"
CHANNEL_AN = "An"
MEASURED_IA = "Ia"
MEASURED_IG2 = "Ig2"
FIELD_RANGE = "Rg"
FIELD_ERR = "Er"
SNAPSHOT_NAME = "Ms"

# ── the converter ────────────────────────────────────────────────────────
# Its reference, hundredths of a volt, and the last of its steps.
VREF = 509
LAST_STEP = 1023

# ── time ─────────────────────────────────────────────────────────────────
# One conversion, the inputs visited in one round, the rounds of a frame. Every
# answer is of the last complete frame.
CONVERSION_S = 104e-6
ROUND_S = 14 * CONVERSION_S
FRAME_ROUNDS = 64
# Rounds dropped after the relay of the anode ranges was told to move, and of
# them those in which a saturated sample is not counted.
BLANK_ROUNDS = 8
RELAY_ROUNDS = 5
# How long an answer waits for the first frame on the new range.
FRESH_FRAME_WITHIN_S = 0.3

# ── what trips, and how long it has to last ──────────────────────────────
SATURATED = 1020                 # a sample of a current input at its end
ROUNDS_TO_TRIP = 3
ROUNDS_TO_RANGE_UP = 20
HEATER_TRIP_CODE = 400

# ── the anode ranges, by the sum of a frame ──────────────────────────────
RANGE_UP_SUM = 850 * FRAME_ROUNDS
RANGE_DOWN_SUM = 75 * FRAME_ROUNDS

# ── what a command can ask for at most ───────────────────────────────────
# (more is taken for this much)
MOST = {CHANNEL_UA: 300, CHANNEL_UG2: 300, CHANNEL_UH: 150, CHANNEL_IH: 250,
        CHANNEL_UG1: 2400, CHANNEL_AN: 2}
HEATER_STEPS = 255               # of its pulse width
# With a current asked for and none flowing the pulse width stops here.
HEATER_STEPS_WITHOUT_CURRENT = 8
# ... none: this sum of a frame, a hundredth of an ampere or so.
_NO_HEATER_CURRENT_SUM = 32

# ── the shut-down after a trip ───────────────────────────────────────────
# It counts down a quarter of a second a step: a pause, the screen, the anode,
# the grid, the alarm, the heater, each so many steps long.
STEP_OF_THE_COUNT_S = 0.25
_PAUSE, _SCREEN, _ANODE, _GRID, _ALARM, _HEATER = 2, 2, 2, 2, 4, 2
COUNT_IDLE = 0
COUNT_ERROR_OFF = 1
COUNT_KNOB_TURNED = _HEATER + 1
COUNT_WAITS_FOR_THE_KNOB = _HEATER + 2
COUNT_HEATER_OFF = (_ALARM - 1) + _HEATER + 2
COUNT_GRID_LOCKED = _GRID + _ALARM + _HEATER + 2
COUNT_ANODE_OFF = _ANODE + COUNT_GRID_LOCKED
COUNT_SCREEN_OFF = _SCREEN + COUNT_ANODE_OFF
COUNT_FROM = _PAUSE + COUNT_SCREEN_OFF

# ── scales of the inputs, steps of the converter ─────────────────────────
ANODE_STEPS_PER_V = 3.3
HEATER_STEPS_PER_V = 100.0 * (1 << 14) / (FRAME_ROUNDS * VREF)
HEATER_STEPS_PER_A = 100.0 * (1 << 15) / (FRAME_ROUNDS * VREF)
ANODE_CURRENT_STEPS_PER_MA = 100.0 * (1 << 14) / (FRAME_ROUNDS * VREF)
SCREEN_CURRENT_STEPS_PER_MA = 100.0 * (1 << 13) / (FRAME_ROUNDS * VREF)
RANGES_APART = 10                # the shunts of the two anode ranges
# The input of the heater voltage is before the shunt of its current.
HEATER_SHUNT_OHM = 0.5
# What the divider of an output draws through the shunt of its current: the
# firmware takes it off again.
DIVIDER_MA_PER_V = ANODE_STEPS_PER_V * FRAME_ROUNDS * VREF * 10 / 4369064 / 100.0

# The bias, hundredths of a volt, against the steps of its input: at a
# threshold of ``_GRID_ZERO / _GRID_SLOPE`` it is zero.
_GRID_ZERO = 640000
_GRID_SLOPE = 725
_GRID_SCALE = 102400


def frame_sum(steps: float) -> int:
    """Sixty-four samples of an input that stands at *steps*, whole ones."""
    return FRAME_ROUNDS * max(math.floor(steps), 0)


def frame_sum_of_a_current(steps: float) -> int:
    """... of a current: its ripple spreads the samples over the steps, so
    the sum carries the fraction."""
    return max(int(FRAME_ROUNDS * steps), 0)


# ── from the sums of a frame to the figures on the wire ──────────────────

def whole_volts(total: int) -> int:
    """The anode or the screen, volts, the fraction dropped."""
    return total * VREF // 107436


def heater_tenths(volts_total: int, amperes_total: int) -> int:
    """The heater voltage, tenths, the drop of the shunt taken off."""
    volts = volts_total * VREF >> 14
    drop = amperes_total * VREF >> 16
    return max(volts - drop, 0) // 10


def heater_centiamps(amperes_total: int) -> int:
    """The heater current, hundredths of an ampere."""
    return amperes_total * VREF >> 15


def _divider_hundredths(volts_total: int) -> int:
    return volts_total * VREF * 10 // 4369064


def anode_hundredths(current_total: int, volts_total: int, on_200ma: bool) -> int:
    """The anode current, hundredths of a milliampere on either range."""
    scaled = current_total * VREF * (RANGES_APART if on_200ma else 1) >> 14
    return max(scaled - _divider_hundredths(volts_total), 0)


def screen_hundredths(current_total: int, volts_total: int) -> int:
    """The screen current, hundredths of a milliampere."""
    return max((current_total * VREF >> 13) - _divider_hundredths(volts_total), 0)


def heater_loop(pulse: int, set_tenths: int, set_centiamps: int,
                volts_total: int, amperes_total: int) -> int:
    """The pulse width of the next frame: a step toward the voltage that is
    set, then a step toward the current that is set, by what was read. With
    both set the two undo each other."""
    if not set_tenths and not set_centiamps:
        return 0
    if set_tenths:
        read = heater_tenths(volts_total, amperes_total)
        pulse += (set_tenths > read) - (set_tenths < read)
    if set_centiamps:
        read = heater_centiamps(amperes_total)
        if set_centiamps > read:
            if (pulse < HEATER_STEPS_WITHOUT_CURRENT
                    or amperes_total > _NO_HEATER_CURRENT_SUM):
                pulse += 1
        elif set_centiamps < read:
            pulse -= 1
    return min(max(pulse, 0), HEATER_STEPS)


# ── the grid ─────────────────────────────────────────────────────────────

def grid_threshold(hundredths: int) -> int:
    """What the input of the grid is compared with for a bias that is set."""
    return (_GRID_ZERO * VREF - _GRID_SCALE * hundredths) // _GRID_SLOPE // VREF


def grid_answer(threshold: int) -> int:
    """The setpoint of the grid as it comes back: worked out of the
    threshold, a few hundredths from what was sent."""
    return (_GRID_ZERO - _GRID_SLOPE * threshold) * VREF // _GRID_SCALE


def grid_hundredths(total: int) -> int:
    """The bias that is measured, hundredths of a volt, no sign."""
    return max(_GRID_ZERO * FRAME_ROUNDS - total * _GRID_SLOPE, 0) // 64 * VREF // 1024 // 100


def grid_steps(volts: float) -> float:
    """Where the input stands at a bias (negative volts)."""
    return (_GRID_ZERO + volts * 100 * _GRID_SCALE / VREF) / _GRID_SLOPE


def grid_volts(steps: float) -> float:
    """The bias (negative volts) at which the input stands there."""
    return (steps * _GRID_SLOPE - _GRID_ZERO) * VREF / (100 * _GRID_SCALE)
