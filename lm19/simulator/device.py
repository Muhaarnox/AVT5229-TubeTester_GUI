"""The virtual tester: setpoints, measurement, ranges and protection.

Commands and answers are the raw integers the protocol carries, because that is
what the application sends and receives. What stands on the outputs and flows
through the socket is physical; between the two lie the converter and the
arithmetic of the firmware (``readings.py``, ``firmware.py``).

What is modelled is what the application's logic meets on the bench:

* an output gets where it is told in its own time (``supplies.py``), and the
  cathode follows its heater later still;
* an answer is of the last complete frame, a tenth of a second long: right
  after a step it tells of what stood before it, and the frame that moved the
  relay of the anode ranges is not told at all;
* a protection takes off what tripped at once and the rest in turn, a quarter
  of a second a step, and its error stands until somebody turns the knob;
* the measuring path can be wrong, per calibration slot, which is what the
  calibration wizard is there to find.
"""
from __future__ import annotations

import logging
import random
import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, NamedTuple, Optional, Tuple

from lm19.calibration import (
    ALL_READ_CHANNELS,
    CHANNEL_IA as SLOT_IA,
    CHANNEL_UG1 as SLOT_UG1,
    CHANNEL_UH as SLOT_UH,
    IA_RANGE_CHANNEL,
    IA_RANGE_CHANNELS,
    SET_LIMITS,
)
from lm19.constants import IA_RANGE_200MA, IA_RANGE_20MA, MA_PER_A, MW_PER_W
from lm19.protocol import (
    ERR_FLAGS,
    ERR_OVERIA,
    ERR_OVERIG,
    ERR_OVERIH,
    ERR_OVERTE,
    IA_HW_SCALE,
    decode_ih,
    decode_ug1,
    decode_uh,
    encode_ug1,
)
from lm19.simulator import constants as sim, firmware as fw
from lm19.simulator.faults import FaultInjection
from lm19.simulator.firmware import (
    CHANNEL_AN,
    CHANNEL_IH,
    CHANNEL_UA,
    CHANNEL_UG1,
    CHANNEL_UG2,
    CHANNEL_UH,
    FIELD_ERR,
    FIELD_RANGE,
    MEASURED_IA,
    MEASURED_IG2,
)
from lm19.simulator.occupant import SocketOccupant
from lm19.simulator.readings import (
    AsTheTester,
    HeaterSet,
    Heats,
    Inputs,
    Noise,
    ReadError,
    Readings,
    WithoutFault,
)
from lm19.simulator.supplies import Cathode, Grid, Rail
from lm19.simulator.tube import ANODE_FIRST

log = logging.getLogger(__name__)

SETPOINT_CHANNELS = (CHANNEL_UA, CHANNEL_UG1, CHANNEL_UG2, CHANNEL_UH,
                     CHANNEL_IH, CHANNEL_AN)
MEASURED_CHANNELS = SETPOINT_CHANNELS + (MEASURED_IA, MEASURED_IG2)

# The firmware starts with its grid at the most negative bias it can set
# (its start-up code: ``ug1set = ug1zer = ug1ref = recalculate_ug1(2400)``),
# so a tube in the socket of a rested instrument is cut off. A grid at
# zero volts there would make every run "from rest" open the tube wide
# the moment its anode or its screen is raised.
REST_UG1_V = SET_LIMITS[SLOT_UG1][0]


# The heater, which a fault can take away.
HEATER_CHANNELS = (CHANNEL_UH, CHANNEL_IH)
# ... and as far as its supply goes: where a current is asked for that the
# heater does not draw within it, the supply runs out first
HEATER_REACH_V = SET_LIMITS[SLOT_UH][1]

# Slots of the measuring path a systematic error can be injected into, taken
# from the calibration module rather than listed here: these are exactly the
# slots the wizard calibrates, so the panel offers neither more nor fewer.
# Anode current has one slot per firmware range, and the seam between the
# two is what the wizard's stitch page removes — with a single shared slot
# that page would have nothing to find.
READ_ERROR_SLOTS = tuple(
    channel for channel in ALL_READ_CHANNELS if channel != SLOT_IA
) + IA_RANGE_CHANNELS

# Protection flags, and the ones a trip zeroes the high voltage for.
ERR_MASKS = tuple(mask for mask, _abbr, _key in ERR_FLAGS)

# What the anode range of 20 mA can read, and what the current has to be for
# the other one, by the frame: milliamperes through the shunt.
_FULL_20MA = fw.SATURATED / fw.ANODE_CURRENT_STEPS_PER_MA
_UP_FROM_MA = fw.RANGE_UP_SUM / fw.FRAME_ROUNDS / fw.ANODE_CURRENT_STEPS_PER_MA
_DOWN_FROM_MA = (fw.RANGE_DOWN_SUM / fw.FRAME_ROUNDS
                 / fw.ANODE_CURRENT_STEPS_PER_MA * fw.RANGES_APART)

_ROUNDS_OF_THE_COUNT = round(fw.STEP_OF_THE_COUNT_S / fw.ROUND_S)
# A trip comes anywhere between two steps of the count: the middle is taken.
_ROUNDS_TO_THE_FIRST = _ROUNDS_OF_THE_COUNT // 2
# Of the rounds dropped after a relay command, the last ones count for the
# protection: the relay has arrived by then.
_COUNTED_OF_THE_BLANK = fw.BLANK_ROUNDS - 1 - fw.RELAY_ROUNDS

# What each protection watches: with none of these on there is nothing to
# trip on (an overheat needs none).
_WATCHES: Dict[int, Tuple[str, ...]] = {
    ERR_OVERIA: (CHANNEL_UA,),
    ERR_OVERIG: (CHANNEL_UG2,),
    ERR_OVERIH: (CHANNEL_UH, CHANNEL_IH),
    ERR_OVERTE: (),
}

# How many changes of the setpoints are kept: more than a long scan makes.
_JOURNAL_LENGTH = 50_000

# Halvings that find the voltage a limited supply is pulled down to.
_HALVINGS = 14

# Not a flag of the wire: the 20 mA range is full, and the other one is taken.
_RANGE_UP = 0


@dataclass
class DeviceLimits:
    """Trip levels: of the currents read from ``config/device.json`` by the
    application, of the heater that of the firmware."""

    ia_max_ma: float
    ig2_max_ma: float
    ih_max_a: float

    @classmethod
    def from_config(cls) -> "DeviceLimits":
        from lm19.config import load_device_limits

        limits = load_device_limits()
        return cls(ia_max_ma=limits["ia_max"],
                   ig2_max_ma=limits["ig2_max"],
                   ih_max_a=fw.HEATER_TRIP_CODE / fw.HEATER_STEPS_PER_A)


@dataclass(frozen=True)
class DeviceState:
    """What the instrument is doing, in physical units, for the panel.

    Three views of the same moment, because debugging needs all three: what
    was commanded, what is physically there — the reading an external meter
    would give, which is what the calibration wizard asks its operator to
    type in — and what the instrument itself answers, the read error
    included. A discrepancy between the last two is the error the wizard has
    to recover.
    """

    setpoint: Dict[str, float]
    true: Dict[str, float]
    reported: Dict[str, float]
    ia_range: int
    err: int
    time_s: float


class Moment(NamedTuple):
    """What the instrument is set to from a time of it on, raw as on the wire,
    and the error that stands. What a protection takes off by itself is told
    at the time it does, whoever was looking then."""

    at_s: float
    ua: int
    ug2: int
    uh: int
    ih: int
    an: int
    err: int

    def high_voltage(self) -> bool:
        return self.ua > 0 or self.ug2 > 0

    def heated(self) -> bool:
        return self.uh > 0 or self.ih > 0

    def over_the_error(self) -> bool:
        """A voltage stands on a tube the protection has tripped on."""
        return self.err != 0 and self.high_voltage()


class _Ammeter:
    """What stands on the heater contacts of an empty socket while a current
    is asked for: the meter the wizard has the operator connect, and a load."""

    @staticmethod
    def heater_current(uh: float) -> float:
        return uh / sim.AMMETER_LOAD_OHM

    @staticmethod
    def heater_voltage(ih: float) -> float:
        return ih * sim.AMMETER_LOAD_OHM


_AMMETER = _Ammeter()


class _Frame:
    """The sums of a frame under way."""

    def __init__(self) -> None:
        self.rounds = 0
        self._sums = [0.0] * len(Inputs._fields)

    def clear(self) -> None:
        self.rounds = 0
        self._sums = [0.0] * len(self._sums)

    def add(self, seen: Inputs, rounds: int) -> None:
        self.rounds += rounds
        for i, value in enumerate(seen):
            self._sums[i] += value * rounds

    def mean(self) -> Inputs:
        return Inputs(*(total / self.rounds for total in self._sums))


class VirtualDevice:
    """A tester with a socket, driven in raw protocol units.

    ``settle_scale`` below one makes everything in it live that much faster:
    its supplies, its frames, the count of its protection and the cathode of
    its tube. ``ideal`` takes the instrument out of the result: outputs stand
    exactly where they are told and are read as what they are.
    """

    def __init__(self, occupant: Optional[SocketOccupant] = None, *,
                 limits: Optional[DeviceLimits] = None,
                 read_error: Optional[ReadError] = None,
                 faults: Optional[FaultInjection] = None,
                 settle_scale: float = 1.0,
                 noise: bool = True,
                 ideal: bool = False,
                 seed: int = sim.NOISE_SEED) -> None:
        self._limits = limits or DeviceLimits.from_config()
        self._read_error = read_error or ReadError()
        self._faults = faults or FaultInjection()
        self._noise = noise
        self._readings: Readings = WithoutFault() if ideal else AsTheTester()
        self._rng = random.Random(seed)
        self._occupant = occupant
        # the port of a run and the panel of the window look at it from
        # threads of their own
        self._lock = threading.RLock()
        self.set_settle_scale(settle_scale)

        self._time_s = 0.0
        self._behind_s = 0.0             # time that did not make a round yet
        self._journal: Deque[Moment] = deque(maxlen=_JOURNAL_LENGTH)
        self._planned_trip: Optional[Tuple[float, int]] = None
        self._display_sent_at_s: Optional[float] = None
        self._setpoint: Dict[str, int] = {}
        self._anode, self._screen = Rail(), Rail()
        self._grid = Grid(REST_UG1_V, REST_UG1_V)
        self._heater_v = 0.0
        self._cathode = Cathode()
        self.forget_the_trip()
        self._put_to_rest()

    # ── socket ───────────────────────────────────────────────────────────

    def insert(self, occupant: Optional[SocketOccupant]) -> None:
        """Put a tube or a resistor in the socket, or empty it with ``None``.

        The socket is changed with the instrument de-energised in real life,
        so the outputs are put to rest here as well; the tube is cold.
        """
        with self._lock:
            self._occupant = occupant
            self._put_to_rest()

    @property
    def occupant(self) -> Optional[SocketOccupant]:
        return self._occupant

    def restart(self) -> None:
        """Power cycle: every output at rest, and the error forgotten."""
        with self._lock:
            self.forget_the_trip()
            self._put_to_rest()

    def set_noise(self, enabled: bool) -> None:
        self._noise = enabled

    @property
    def ideal(self) -> bool:
        return not self._readings.like_the_real_one

    def set_ideal(self, ideal: bool) -> None:
        """Whether the instrument stands exactly where it is told and answers
        with what is there."""
        with self._lock:
            self._readings = WithoutFault() if ideal else AsTheTester()
            self._something_changed()

    def set_settle_scale(self, scale: float) -> None:
        """How much of its real time everything in the instrument takes."""
        if scale <= 0.0:
            raise ValueError(f"settle_scale must be positive: {scale}")
        with self._lock:
            self._settle_scale = scale

    def set_read_error(self, error: ReadError) -> None:
        """Replace the systematic error of the measuring path."""
        with self._lock:
            self._read_error = error
            self._something_changed()

    def set_faults(self, faults: FaultInjection) -> None:
        """Replace what the instrument is getting wrong."""
        with self._lock:
            self._faults = faults
            self._something_changed()

    @property
    def faults(self) -> FaultInjection:
        return self._faults

    def set_limits(self, limits: DeviceLimits) -> None:
        """Replace the trip levels, to make protection easy to provoke."""
        self._limits = limits

    @property
    def limits(self) -> DeviceLimits:
        return self._limits

    # ── setpoints ────────────────────────────────────────────────────────

    def set_raw(self, channel: str, raw: int) -> int:
        """Set an output; returns what was taken of it, within its limits."""
        if channel not in SETPOINT_CHANNELS:
            raise KeyError(f"unknown channel: {channel}")
        with self._lock:
            least = ANODE_FIRST if channel == CHANNEL_AN else 0
            taken = min(max(int(raw), least), fw.MOST[channel])
            self._setpoint[channel] = taken
            self._something_changed()
            self._note()
            return taken

    def setpoint_raw(self, channel: str) -> int:
        """What ``?X;`` answers: the commanded value, not the measured one."""
        if channel not in SETPOINT_CHANNELS:
            raise KeyError(f"unknown channel: {channel}")
        held = self._setpoint[channel]
        return self._readings.grid_answer(held) if channel == CHANNEL_UG1 else held

    # ── time ─────────────────────────────────────────────────────────────

    def advance(self, seconds: float) -> None:
        """Let the instrument live through these seconds."""
        if seconds <= 0.0:
            return
        with self._lock:
            until_s = self._time_s + seconds
            round_s = fw.ROUND_S * self._settle_scale
            self._behind_s += seconds
            rounds = int(self._behind_s / round_s)
            self._behind_s -= rounds * round_s
            while rounds > 0:
                rounds -= self._live(rounds, round_s)
            self._time_s = until_s

    @property
    def time_s(self) -> float:
        return self._time_s

    def turn_the_knob(self) -> bool:
        """Somebody turns the knob on the front. Whether the instrument heeds
        it: only when it is done switching off after a trip."""
        with self._lock:
            if self._count != fw.COUNT_WAITS_FOR_THE_KNOB:
                return False
            self._count = fw.COUNT_KNOB_TURNED
            self._to_the_step = _ROUNDS_TO_THE_FIRST
            return True

    @property
    def waits_for_the_knob(self) -> bool:
        return self._count == fw.COUNT_WAITS_FOR_THE_KNOB

    def show_results(self) -> None:
        """As after a measurement made from its own panel: the display holds
        what came out of it until the knob is turned, and a protection that
        trips meanwhile begins no shut-down."""
        self._count = fw.COUNT_WAITS_FOR_THE_KNOB

    def trip_from(self, at_s: float, flag: int) -> None:
        """Let a protection trip at a time of the instrument (:attr:`time_s`),
        or as soon after it as an output it watches is on."""
        self._planned_trip = (at_s, flag)

    @property
    def is_switching_off(self) -> bool:
        """What a protection began goes on, step by step."""
        return self._count not in (fw.COUNT_IDLE, fw.COUNT_WAITS_FOR_THE_KNOB)

    def display_sent_ago(self) -> Optional[float]:
        """How long ago, seconds of its own, the firmware sent the copy of its
        display to nobody's question: once, with the first step of a
        shut-down."""
        sent_at_s, self._display_sent_at_s = self._display_sent_at_s, None
        return None if sent_at_s is None else self._time_s - sent_at_s

    @property
    def journal(self) -> List[Moment]:
        """What it was set to and from when on, oldest first."""
        with self._lock:
            return list(self._journal)

    def forget_the_journal(self) -> None:
        with self._lock:
            self._journal.clear()
            self._note()

    # ── measurement ──────────────────────────────────────────────────────

    def measured_raw(self, channel: str) -> int:
        """What ``?:X;`` answers, of the last complete frame."""
        if channel == CHANNEL_AN:
            return self._setpoint[CHANNEL_AN]
        if channel not in self._answers:
            raise KeyError(f"unknown channel: {channel}")
        value = self._answers[channel]
        return self._with_outlier(value) if channel == MEASURED_IA else value

    def snapshot_raw(self) -> Dict[str, int]:
        """Every measured value of one frame, as ``?:Ms;`` reports them."""
        with self._lock:
            values = dict(self._answers)
            values[MEASURED_IA] = self._with_outlier(values[MEASURED_IA])
            values[FIELD_RANGE] = self._range_answered
            values[FIELD_ERR] = self._err
            return values

    @property
    def err(self) -> int:
        return self._err

    @property
    def ia_range(self) -> int:
        """The range the anode current was last answered on."""
        return self._range_answered

    @property
    def awaits_a_frame(self) -> bool:
        """The relay of the ranges has moved, and no frame is complete since:
        an answer with the anode current waits for one."""
        return self._ia_is_old

    def raise_error(self, flags: int) -> None:
        """Let a protection trip that nothing in the socket would cause.

        An overheat has no thermal model to grow out of, and a heater
        overcurrent needs a heater the simulator has no way to short — but
        the application's handling of them is the same either way, and it is
        worth being able to walk it.
        """
        known = 0
        for mask in ERR_MASKS:
            known |= mask
        unknown = flags & ~known
        if unknown:
            raise ValueError(f"unknown error flags: {unknown:#04x}")
        with self._lock:
            for mask in ERR_MASKS:
                if flags & mask:
                    self._trip(mask)

    # ── physical state ───────────────────────────────────────────────────

    def currents_ma(self) -> Tuple[float, float]:
        """True Ia and Ig2 in mA at what stands on the tube now."""
        with self._lock:
            seen = self._look()
            return seen.ia, seen.ig2

    def dissipation_w(self) -> Tuple[float, float]:
        """True anode and screen power in W at what stands on the tube now.

        An observer like :meth:`state`, free of side effects, and cheap
        enough to be asked after every step of time: what a tube is put
        through between two readings is not in any reading.
        """
        with self._lock:
            seen = self._look()
            return seen.ua * seen.ia / MW_PER_W, seen.ug2 * seen.ig2 / MW_PER_W

    def state(self) -> DeviceState:
        """A view for the panel, free of side effects.

        The answers are those of the last frame, as anybody would be given
        them; an outlier is not applied: a display that consumed samples
        would make a run depend on whether a window was open.
        """
        with self._lock:
            seen = self._look()
            true = {CHANNEL_UA: seen.ua, CHANNEL_UG1: seen.ug1, CHANNEL_UG2: seen.ug2,
                    CHANNEL_UH: seen.uh, CHANNEL_IH: seen.ih,
                    CHANNEL_AN: float(self._setpoint[CHANNEL_AN]),
                    MEASURED_IA: seen.ia, MEASURED_IG2: seen.ig2}
            answers = dict(self._answers)
            answers[CHANNEL_AN] = self._setpoint[CHANNEL_AN]
            return DeviceState(
                setpoint={channel: decode_physical(channel, float(raw))
                          for channel, raw in self._setpoint.items()},
                true=true,
                reported={channel: decode_physical(channel, float(answers[channel]))
                          for channel in MEASURED_CHANNELS},
                ia_range=self._range_answered, err=self._err, time_s=self._time_s)

    # ── at rest ──────────────────────────────────────────────────────────

    def forget_the_trip(self) -> None:
        """As if the knob had been turned and waited out - and none is to come."""
        self._planned_trip = None
        self._display_sent_at_s = None
        self._err = 0
        self._count = fw.COUNT_IDLE
        self._to_the_step = 0
        self._hot_rounds = 0

    def _put_to_rest(self) -> None:
        """The outputs of an instrument that has just been switched on, a
        tube in its socket cold: every supply at zero, the first anode
        selected — and the grid at its rest bias, not at zero volts."""
        self._setpoint = {name: 0 for name in SETPOINT_CHANNELS}
        self._setpoint[CHANNEL_AN] = ANODE_FIRST
        self._setpoint[CHANNEL_UG1] = encode_ug1(REST_UG1_V)
        self._anode.put_out()
        self._screen.put_out()
        self._heater_v = 0.0
        self._cathode = Cathode()
        self._over: Dict[int, int] = {}
        self._range = self._range_answered = IA_RANGE_20MA
        self._blank = 0
        self._ia_is_old = False
        self._frame = _Frame()
        self._something_changed()
        self._grid.volts = self._grid.target_v
        self._answers = self._readings.answers(
            self._look(), self._range, self._read_error, self._noise_source())
        self._note()

    def _cathode_lag(self) -> float:
        if self._occupant is None or self.ideal:
            return 0.0
        return self._occupant.cathode_lag_s

    def _note(self) -> None:
        held = self._setpoint
        state = (held[CHANNEL_UA], held[CHANNEL_UG2], held[CHANNEL_UH],
                 held[CHANNEL_IH], held[CHANNEL_AN], self._err)
        if not self._journal or self._journal[-1][1:] != state:
            self._journal.append(Moment(self._time_s, *state))

    def _something_changed(self) -> None:
        """What is asked of the outputs, or what is in their way, may be
        another: nothing seen before counts any more."""
        self._anode.asked_v = float(self._setpoint[CHANNEL_UA])
        self._screen.asked_v = float(self._setpoint[CHANNEL_UG2])
        self._grid.target_v = self._readings.grid_rests_at(
            self._setpoint[CHANNEL_UG1], self._read_error)
        self._cathode.lag_s = self._cathode_lag()
        self._heater_rests = False
        self._disturbed = True
        self._seen: Optional[Inputs] = None
        self._asked_at: Optional[Tuple[float, ...]] = None

    # ── one stretch of time ──────────────────────────────────────────────

    def _live(self, rounds: int, round_s: float) -> int:
        """Live through some of these rounds, *round_s* of its clock each,
        during which nothing new begins; returns how many."""
        rounds = self._until_something_begins(rounds)
        # (the relay of the ranges on its way: no current on its shunt yet)
        under_way = self._blank > _COUNTED_OF_THE_BLANK
        self._move(rounds * fw.ROUND_S)
        self._sample(rounds, self._look())
        self._time_s += rounds * round_s
        self._watch(rounds, under_way)
        self._cool_down(rounds)
        self._count_down(rounds)
        self._trip_as_planned()
        return rounds

    def _until_something_begins(self, rounds: int) -> int:
        if self.is_switching_off:
            rounds = min(rounds, self._to_the_step)
        if self._hot_rounds:
            rounds = min(rounds, self._hot_rounds)
        if self._planned_trip is not None and self._planned_trip[0] > self._time_s:
            wait_s = (self._planned_trip[0] - self._time_s) / self._settle_scale
            rounds = min(rounds, int(wait_s / fw.ROUND_S) + 1)
        for flag, needed in self._about_to_trip().items():
            rounds = min(rounds, needed - self._over.get(flag, 0))
        if self._blank:
            under_way = self._blank - _COUNTED_OF_THE_BLANK
            rounds = min(rounds, under_way if under_way > 0 else self._blank)
        elif not self._is_still():
            rounds = min(rounds, fw.FRAME_ROUNDS - self._frame.rounds)
        if not (self._anode.volts == self._anode.asked_v
                and self._screen.volts == self._screen.asked_v and self._grid.at_rest):
            rounds = min(rounds, sim.ROUNDS_BETWEEN_LOOKS)
        return max(rounds, 1)

    def _is_still(self) -> bool:
        """Every frame from here on will be like the last one."""
        return (self._heater_rests and self._cathode.at_rest
                and self._anode.at_rest and self._screen.at_rest and self._grid.at_rest
                and (self._occupant is None or self._occupant.at_rest))

    def _move(self, seconds: float) -> None:
        if self._is_still():
            return
        was = (self._anode.volts, self._anode.charging_ma, self._screen.volts,
               self._grid.volts, self._cathode.volts, self._cathode.amperes)
        self._anode.move(seconds)
        self._screen.move(seconds)
        self._grid.move(seconds)
        volts, amperes = self._on_the_heater()
        # (a broken thread has its voltage, and does not glow)
        self._cathode.follow(volts if amperes > 0.0 else 0.0, amperes, seconds)
        stirred = was != (self._anode.volts, self._anode.charging_ma, self._screen.volts,
                          self._grid.volts, self._cathode.volts, self._cathode.amperes)
        if self._occupant is not None and not self._occupant.at_rest:
            self._occupant.advance(seconds)
            self._asked_at = None
            stirred = True
        if stirred:
            self._seen = None

    # ── what stands and flows ────────────────────────────────────────────

    def _look(self) -> Inputs:
        """What stands on the tube and flows through it now."""
        if self._seen is None:
            self._seen = self._see()
        return self._seen

    def _see(self) -> Inputs:
        ua, ug2, ug1 = self._anode.volts, self._screen.volts, self._bias()
        uh, ih = self._on_the_heater()
        ia, ig2 = self._drawn(ua, ug2, ug1)
        most = self._anode_supply_gives()
        if ia > most:
            low, high = 0.0, ua
            for _ in range(_HALVINGS):
                ua = (low + high) / 2.0
                ia, ig2 = self._drawn(ua, ug2, ug1)
                low, high = (low, ua) if ia > most else (ua, high)
        return Inputs(ua=ua, ug2=ug2, ug1=ug1, uh=uh, ih=ih, ia=ia, ig2=ig2,
                      charging=self._anode.charging_ma)

    def _drawn(self, ua: float, ug2: float, ug1: float) -> Tuple[float, float]:
        """Milliamperes of the anode and the screen at these voltages."""
        if ua <= 0.0 and ug2 <= 0.0:
            return 0.0, 0.0
        cathode = self._cathode
        asked_at = (ua, ug2, ug1, cathode.volts, cathode.amperes)
        if asked_at != self._asked_at:
            ia = ig2 = 0.0
            if self._occupant is not None:
                ia, ig2 = self._occupant.currents(
                    ua=ua, ug1=ug1, ug2=ug2, uh=cathode.volts, ih=cathode.amperes,
                    anode=self._setpoint[CHANNEL_AN])
            if self._faults.anode_shorted:
                ia += ua / sim.SHORT_CIRCUIT_OHM * MA_PER_A
            self._asked_at, self._answered = asked_at, (ia, ig2)
        return self._answered

    def _anode_supply_gives(self) -> float:
        """Milliamperes: the relay of the ranges switches the shunt of its
        limiter as well."""
        if self.ideal:
            return float("inf")
        return (sim.LIMITER_20MA_RANGE_MA if self._range == IA_RANGE_20MA
                else sim.LIMITER_200MA_RANGE_MA)

    def _bias(self) -> float:
        held = self._faults.grid_held_at_v
        return self._grid.volts if held is None else held

    def _on_the_heater(self) -> Tuple[float, float]:
        """Volts across the heater and amperes through it."""
        heater = self._heats()
        return self._heater_v, heater.heater_current(self._heater_v) if heater is not None else 0.0

    def _heats(self) -> Optional[Heats]:
        """What the heater supply works into: the tube, or in a socket with
        none the meter of whoever calibrates it."""
        if self._faults.heater_open:
            return None
        if self._occupant is not None and self._occupant.has_heater:
            return self._occupant
        return _AMMETER if self._setpoint[CHANNEL_IH] else None

    # ── a frame ──────────────────────────────────────────────────────────

    def _sample(self, rounds: int, seen: Inputs) -> None:
        """Add these rounds to the frame under way; every frame that fills
        up is answered from."""
        while rounds > 0:
            if self._blank:
                used = min(rounds, self._blank)
                self._blank -= used
                rounds -= used
                continue
            used = min(rounds, fw.FRAME_ROUNDS - self._frame.rounds)
            self._frame.add(seen, used)
            rounds -= used
            if self._frame.rounds == fw.FRAME_ROUNDS:
                self._end_of_frame()
                # (longer than a frame only where nothing moves: all but the
                # last are like this one)
                if rounds >= 2 * fw.FRAME_ROUNDS and not self._blank:
                    rounds -= (rounds // fw.FRAME_ROUNDS - 1) * fw.FRAME_ROUNDS

    def _end_of_frame(self) -> None:
        mean = self._frame.mean()
        self._frame.clear()
        answers = self._readings.answers(mean, self._range, self._read_error,
                                         self._noise_source())
        if self._moves_the_range(mean):
            # the frame that moves the relay is not told: its current was
            # taken on the range that is left
            answers[MEASURED_IA] = self._answers[MEASURED_IA]
        else:
            self._range_answered = self._range
            self._ia_is_old = False
        self._answers = answers
        self._regulate_the_heater(mean)

    def _moves_the_range(self, mean: Inputs) -> bool:
        if self._err & ERR_OVERIA:
            return False
        # (by what the converter makes of the current, its error included)
        through = self._readings.shunt_ma(mean._replace(
            ia=self._read_error.spoil(IA_RANGE_CHANNEL[self._range], mean.ia)))
        if self._range == IA_RANGE_20MA and through > _UP_FROM_MA:
            self._set_range(IA_RANGE_200MA)
        elif self._range == IA_RANGE_200MA and through < _DOWN_FROM_MA:
            self._set_range(IA_RANGE_20MA)
        else:
            return False
        return True

    def _set_range(self, ia_range: int) -> None:
        self._range = ia_range
        self._blank = fw.BLANK_ROUNDS
        self._ia_is_old = True
        self._frame.clear()
        self._seen = None                       # (another limiter)

    def _regulate_the_heater(self, mean: Inputs) -> None:
        asked = HeaterSet(self._setpoint[CHANNEL_UH], self._setpoint[CHANNEL_IH])
        volts = self._readings.heater_after(self._heater_v, asked, mean, self._heats(),
                                            self._read_error)
        volts = min(volts, self._heater_gives_out_at(asked))
        # (a pulse width that a whole undisturbed frame did not move)
        self._heater_rests = volts == self._heater_v and not self._disturbed
        self._disturbed = False
        if volts != self._heater_v:
            self._heater_v = volts
            self._seen = None

    def _heater_gives_out_at(self, asked: HeaterSet) -> float:
        """A supply that sags holds this much of the voltage it was asked
        for, or of the voltage that drives the current it was asked for."""
        if not self._faults.heater_is_sagging:
            return HEATER_REACH_V
        volts, heater = decode_uh(asked.tenths), self._heats()
        if asked.centiamps and heater is not None:
            volts = max(volts, heater.heater_voltage(decode_ih(asked.centiamps)))
        return min(volts * self._faults.heater_sag, HEATER_REACH_V)

    def _noise_source(self) -> Optional[Noise]:
        if not self._noise:
            return None
        return Noise(self._rng, of_a_tube=self._occupant is not None and self._occupant.has_heater)

    def _with_outlier(self, raw: int) -> int:
        return int(round(raw * self._faults.next_ia_factor()))

    # ── protection ───────────────────────────────────────────────────────

    def _about_to_trip(self) -> Dict[int, int]:
        """What is over its level now, by flag, and how many rounds of it
        something comes of. The level of the anode is watched on the 200 mA
        range: before that the 20 mA one has to fill up."""
        seen = self._look()
        over: Dict[int, int] = {}
        if not self._err & ERR_OVERIA:
            on_20ma = self._range == IA_RANGE_20MA
            if seen.ia > self._limits.ia_max_ma and (
                    not on_20ma or self._limits.ia_max_ma < _FULL_20MA):
                over[ERR_OVERIA] = fw.ROUNDS_TO_TRIP
            elif on_20ma and self._readings.shunt_ma(seen) >= _FULL_20MA:
                over[_RANGE_UP] = fw.ROUNDS_TO_RANGE_UP
        if seen.ig2 > self._limits.ig2_max_ma:
            over[ERR_OVERIG] = fw.ROUNDS_TO_TRIP
        if seen.ih > self._limits.ih_max_a:
            over[ERR_OVERIH] = fw.ROUNDS_TO_TRIP
        return over

    def _watch(self, rounds: int, relay_under_way: bool) -> None:
        """Count how long each has been over its level, and act."""
        over = self._about_to_trip()
        if relay_under_way:
            for flag in (ERR_OVERIA, _RANGE_UP):
                over.pop(flag, None)
        self._over = {flag: self._over.get(flag, 0) + rounds for flag in over}
        for flag, needed in over.items():
            if self._over.get(flag, 0) < needed:
                continue
            if flag == _RANGE_UP:
                self._set_range(IA_RANGE_200MA)
            else:
                self._trip(flag)

    def _trip(self, flag: int) -> None:
        """What a protection takes off with the trip itself. The rest follows
        by the count, unless that stands already."""
        self._err |= flag
        self._over = {}
        if flag == ERR_OVERIA:
            self._cut(CHANNEL_UA, CHANNEL_UG2)
            self._set_range(IA_RANGE_20MA)
        elif flag == ERR_OVERIG:
            self._cut(CHANNEL_UG2)
        elif flag == ERR_OVERIH:
            self._cut(*HEATER_CHANNELS)
        elif flag == ERR_OVERTE:
            self._hot_rounds = round(sim.OVERHEAT_LASTS_S / fw.ROUND_S)
        if self._count == fw.COUNT_IDLE:
            self._count = fw.COUNT_FROM
            self._to_the_step = _ROUNDS_TO_THE_FIRST
        self._note()

    def _trip_as_planned(self) -> None:
        if self._planned_trip is None or self._err:
            return
        at_s, flag = self._planned_trip
        watched = _WATCHES[flag]
        if self._time_s >= at_s and (
                not watched or any(self._setpoint[channel] for channel in watched)):
            self._planned_trip = None
            self._trip(flag)

    def _cut(self, *channels: str) -> None:
        for channel in channels:
            self._setpoint[channel] = 0
        if CHANNEL_UA in channels:
            self._anode.cut()
        if CHANNEL_UG2 in channels:
            self._screen.cut()
        self._something_changed()

    def _cool_down(self, rounds: int) -> None:
        """The one error that passes by itself: the shut-down it began goes
        on all the same."""
        if not self._hot_rounds:
            return
        self._hot_rounds -= rounds
        if not self._hot_rounds:
            self._err &= ~ERR_OVERTE
            self._note()

    def _count_down(self, rounds: int) -> None:
        if not self.is_switching_off:
            return
        self._to_the_step -= rounds
        if self._to_the_step > 0:
            return
        self._to_the_step = _ROUNDS_OF_THE_COUNT
        if self._count == fw.COUNT_FROM:
            self._display_sent_at_s = self._time_s
        elif self._count == fw.COUNT_SCREEN_OFF:
            self.set_raw(CHANNEL_UG2, 0)
        elif self._count == fw.COUNT_ANODE_OFF:
            self.set_raw(CHANNEL_UA, 0)
        elif self._count == fw.COUNT_GRID_LOCKED:
            self.set_raw(CHANNEL_UG1, encode_ug1(REST_UG1_V))
            self.set_raw(CHANNEL_AN, ANODE_FIRST)
        elif (self._count == fw.COUNT_KNOB_TURNED
              or self._count == fw.COUNT_HEATER_OFF and self._err):
            for channel in HEATER_CHANNELS:
                self.set_raw(channel, 0)
        elif self._count == fw.COUNT_ERROR_OFF:
            self._err = 0
            self._note()
        self._count -= 1
        if self._count == fw.COUNT_IDLE and self._hot_rounds:
            self._trip(ERR_OVERTE)


def decode_physical(channel: str, raw: float) -> float:
    """Raw integer the protocol carries back to a physical value: for
    showing a human what the instrument is doing."""
    rounded = int(round(raw))
    if channel == CHANNEL_UG1:
        return decode_ug1(rounded)
    if channel == CHANNEL_UH:
        return decode_uh(rounded)
    if channel == CHANNEL_IH:
        return decode_ih(rounded)
    if channel in (MEASURED_IA, MEASURED_IG2):
        return raw * IA_HW_SCALE
    return raw
