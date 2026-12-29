"""What the tester makes of its inputs, and where its regulators put them.

Two of a kind. :class:`AsTheTester` answers as the reference tester does: by
the arithmetic of its firmware, a round voltage now and then a volt low, the
grid a little more negative than it was told, the heater by steps.
:class:`WithoutFault` stands exactly where it was told and answers with what is
there, rounded to the figures of the wire: for a run that checks a calculation
and must not have the instrument in its result.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, NamedTuple, Optional, Protocol

from lm19.calibration import (
    CHANNEL_IG2 as SLOT_IG2,
    CHANNEL_IH as SLOT_IH,
    CHANNEL_UA as SLOT_UA,
    CHANNEL_UG1 as SLOT_UG1,
    CHANNEL_UG2 as SLOT_UG2,
    CHANNEL_UH as SLOT_UH,
    IA_RANGE_CHANNEL,
)
from lm19.constants import IA_RANGE_200MA
from lm19.simulator import constants as sim
from lm19.simulator import firmware as fw
from lm19.simulator.supplies import grid_rests_at


@dataclass
class ReadError:
    """A systematic error of the measuring path, for the wizard to find.

    ``corrected = raw * gain + offset`` is what the application's calibration
    computes, so the instrument reads the inverse: a value already spoiled by
    ``gain`` and ``offset``. Keys are calibration slots (the channel, for the
    anode current one per range), not the names of the wire.
    """

    gain: Dict[str, float] = field(default_factory=dict)
    offset: Dict[str, float] = field(default_factory=dict)

    def spoil(self, slot: str, true_value: float) -> float:
        """What is read of a value that is there."""
        gain = self.gain.get(slot, 1.0)
        if gain == 0.0:
            raise ValueError(f"read error gain for {slot} must not be zero")
        return (true_value - self.offset.get(slot, 0.0)) / gain

    def undo(self, slot: str, read: float) -> float:
        """What is there when that is read."""
        return read * self.gain.get(slot, 1.0) + self.offset.get(slot, 0.0)


class Noise(NamedTuple):
    """Where the spread of the readings is drawn from, and whether there is
    the one of a tube in it."""

    source: random.Random
    of_a_tube: bool


class Inputs(NamedTuple):
    """What stands on the inputs, volts, amperes and milliamperes; for a
    frame, on the average of it."""

    ua: float
    ug2: float
    ug1: float
    uh: float
    ih: float
    ia: float
    ig2: float
    charging: float          # on the shunt of the anode current besides


class HeaterSet(NamedTuple):
    """The two setpoints of the heater, as on the wire."""

    tenths: int
    centiamps: int


class Heats(Protocol):
    """The heater in the socket, as its supply sees it."""

    def heater_current(self, uh: float) -> float: ...
    def heater_voltage(self, ih: float) -> float: ...


class Readings(Protocol):
    """How an instrument regulates and answers."""

    # the cathode of its tube takes its time, and its anode supply ends at
    # the limiter
    like_the_real_one: bool

    def grid_rests_at(self, hundredths: int, error: ReadError) -> float: ...
    def grid_answer(self, hundredths: int) -> int: ...
    def heater_after(self, volts: float, asked: HeaterSet, seen: Inputs,
                     heater: Optional[Heats], error: ReadError) -> float: ...
    def shunt_ma(self, seen: Inputs) -> float: ...
    def answers(self, seen: Inputs, ia_range: int, error: ReadError,
                noise: Optional[Noise]) -> Dict[str, int]: ...


def _lean(volts: float) -> float:
    return next(lean for upto, lean in sim.ANODE_LEAN if volts < upto)


class AsTheTester:
    """By the arithmetic of the firmware."""

    like_the_real_one = True

    def grid_rests_at(self, hundredths: int, error: ReadError) -> float:
        """The bias a setpoint comes to rest at. The pump is driven by what
        the tester reads of the grid, so an error of that reading is one of
        the grid."""
        return min(error.undo(SLOT_UG1, grid_rests_at(hundredths)), 0.0)

    def grid_answer(self, hundredths: int) -> int:
        return fw.grid_answer(fw.grid_threshold(hundredths))

    def heater_after(self, volts: float, asked: HeaterSet, seen: Inputs,
                     heater: Optional[Heats], error: ReadError) -> float:
        """Its pulse width a step on, by what the frame read of it."""
        volts_total, amperes_total = self._heater_totals(seen, error)
        pulse = fw.heater_loop(round(volts / sim.HEATER_V_PER_STEP),
                               asked.tenths, asked.centiamps, volts_total, amperes_total)
        return pulse * sim.HEATER_V_PER_STEP

    def shunt_ma(self, seen: Inputs) -> float:
        """What flows through the shunt of the anode current."""
        return seen.ia + seen.charging + seen.ua * fw.DIVIDER_MA_PER_V

    def answers(self, seen: Inputs, ia_range: int, error: ReadError,
                noise: Optional[Noise]) -> Dict[str, int]:
        ua_total = self._rail_total(error.spoil(SLOT_UA, seen.ua), noise)
        ug2_total = self._rail_total(error.spoil(SLOT_UG2, seen.ug2), noise)
        uh_total, ih_total = self._heater_totals(seen, error)
        # (the wire has no sign: past zero there is nothing to read)
        bias = min(error.spoil(SLOT_UG1, seen.ug1), 0.0)

        on_200ma = ia_range == IA_RANGE_200MA
        ia = error.spoil(IA_RANGE_CHANNEL[ia_range],
                         _with_noise(seen.ia, sim.TUBE_NOISE_IA, noise))
        ig2 = error.spoil(SLOT_IG2, _with_noise(seen.ig2, sim.TUBE_NOISE_IG2, noise))
        steps_per_ma = fw.ANODE_CURRENT_STEPS_PER_MA / (fw.RANGES_APART if on_200ma else 1)
        ia_total = self._current_total(self.shunt_ma(seen._replace(ia=ia)) * steps_per_ma)
        ig2_total = self._current_total(
            (ig2 + seen.ug2 * fw.DIVIDER_MA_PER_V) * fw.SCREEN_CURRENT_STEPS_PER_MA)
        return {
            fw.CHANNEL_UA: fw.whole_volts(ua_total),
            fw.CHANNEL_UG2: fw.whole_volts(ug2_total),
            fw.CHANNEL_UH: fw.heater_tenths(uh_total, ih_total),
            fw.CHANNEL_IH: fw.heater_centiamps(ih_total),
            fw.CHANNEL_UG1: fw.grid_hundredths(round(fw.FRAME_ROUNDS * fw.grid_steps(bias))),
            fw.MEASURED_IA: fw.anode_hundredths(ia_total, ua_total, on_200ma),
            fw.MEASURED_IG2: fw.screen_hundredths(ig2_total, ug2_total),
        }

    @staticmethod
    def _rail_total(volts: float, noise: Optional[Noise]) -> int:
        wanders = noise.source.gauss(0.0, sim.ANODE_LEAN_WANDERS) if noise is not None else 0.0
        return fw.frame_sum(volts * fw.ANODE_STEPS_PER_V + _lean(volts) + wanders)

    @staticmethod
    def _current_total(steps: float) -> int:
        return fw.frame_sum_of_a_current(min(steps, fw.LAST_STEP))

    @staticmethod
    def _heater_totals(seen: Inputs, error: ReadError) -> tuple[int, int]:
        amperes = error.spoil(SLOT_IH, seen.ih)
        volts = error.spoil(SLOT_UH, seen.uh) + amperes * fw.HEATER_SHUNT_OHM
        return (fw.frame_sum_of_a_current(volts * fw.HEATER_STEPS_PER_V + _HALF_A_SUM),
                fw.frame_sum_of_a_current(amperes * fw.HEATER_STEPS_PER_A + _HALF_A_SUM))


# Half of the least a sum can grow by: 6.30 V counted out of binary fractions
# is 6.29999, and would be read as 6.2.
_HALF_A_SUM = 0.5 / fw.FRAME_ROUNDS


class WithoutFault:
    """Stands where it is told, answers with what is there."""

    like_the_real_one = False

    def grid_rests_at(self, hundredths: int, error: ReadError) -> float:
        return min(error.undo(SLOT_UG1, -hundredths / 100.0), 0.0)

    def grid_answer(self, hundredths: int) -> int:
        return hundredths

    def heater_after(self, volts: float, asked: HeaterSet, seen: Inputs,
                     heater: Optional[Heats], error: ReadError) -> float:
        """As fast as the real one, and then exactly there."""
        if asked.tenths and asked.centiamps:
            return volts
        if asked.centiamps:
            goal = _volts_for(error.undo(SLOT_IH, asked.centiamps / 100.0), heater)
        else:
            goal = error.undo(SLOT_UH, asked.tenths / 10.0) if asked.tenths else 0.0
        if goal <= 0.0:
            return 0.0
        step = sim.HEATER_V_PER_STEP
        goal = min(goal, fw.HEATER_STEPS * step)
        return min(volts + step, goal) if goal > volts else max(volts - step, goal)

    def shunt_ma(self, seen: Inputs) -> float:
        return seen.ia

    def answers(self, seen: Inputs, ia_range: int, error: ReadError,
                noise: Optional[Noise]) -> Dict[str, int]:
        ia = error.spoil(IA_RANGE_CHANNEL[ia_range],
                         _with_noise(seen.ia, sim.TUBE_NOISE_IA, noise))
        ig2 = error.spoil(SLOT_IG2, _with_noise(seen.ig2, sim.TUBE_NOISE_IG2, noise))
        full_scale = fw.LAST_STEP / fw.ANODE_CURRENT_STEPS_PER_MA
        if ia_range == IA_RANGE_200MA:
            full_scale *= fw.RANGES_APART
        return {
            fw.CHANNEL_UA: _figure(error.spoil(SLOT_UA, seen.ua)),
            fw.CHANNEL_UG2: _figure(error.spoil(SLOT_UG2, seen.ug2)),
            fw.CHANNEL_UH: _figure(error.spoil(SLOT_UH, seen.uh) * 10.0),
            fw.CHANNEL_IH: _figure(error.spoil(SLOT_IH, seen.ih) * 100.0),
            fw.CHANNEL_UG1: _figure(-error.spoil(SLOT_UG1, seen.ug1) * 100.0),
            fw.MEASURED_IA: _figure(min(ia, full_scale) * 100.0),
            fw.MEASURED_IG2: _figure(ig2 * 100.0),
        }


def _figure(value: float) -> int:
    return max(math.floor(value + 0.5), 0)


def _with_noise(value_ma: float, share: float, noise: Optional[Noise]) -> float:
    if noise is None or value_ma <= 0.0:
        return value_ma
    of_the_tube = share * value_ma if noise.of_a_tube else 0.0
    return value_ma + noise.source.gauss(0.0, math.hypot(of_the_tube, sim.NOISE_CURRENT_MA))


def _volts_for(amperes: float, heater: Optional[Heats]) -> float:
    """The voltage that drives a current through what is in the socket."""
    volts = heater.heater_voltage(amperes) if heater is not None else 0.0
    return volts or fw.HEATER_STEPS_WITHOUT_CURRENT * sim.HEATER_V_PER_STEP
