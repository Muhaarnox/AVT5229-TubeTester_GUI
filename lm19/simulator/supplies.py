"""How the outputs of the tester move.

Each is described by where it is going and how fast it gets there; what it is
read as is ``firmware.py``, what flows from it the socket. Measured on the
reference tester: the anode and the screen run up and down by some 690 V a
second, the grid is driven away from zero in no time and drifts toward it for
seconds, the heater takes ten seconds to its 6.3 V.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from lm19.simulator import constants as sim
from lm19.simulator import firmware as fw


@dataclass
class Rail:
    """The supply of the anode or of the screen: the setpoint creeps to what
    was asked, the output follows it, and falls no faster than its capacitor
    lets it."""

    asked_v: float = 0.0
    driven_v: float = 0.0
    volts: float = 0.0
    # of the shunt its current is read on: what charges the capacitor, less
    # than nothing on the way down, and what is left of that after the way
    charging_ma: float = 0.0
    _tail_ma: float = 0.0

    def cut(self) -> None:
        """A trip: the pulses stop at once, the output is left to fall."""
        self.asked_v = self.driven_v = 0.0

    def put_out(self) -> None:
        self.asked_v = self.driven_v = self.volts = 0.0
        self.charging_ma = self._tail_ma = 0.0

    @property
    def at_rest(self) -> bool:
        return (self.volts == self.driven_v == self.asked_v
                and self.charging_ma == 0.0)

    def move(self, seconds: float) -> None:
        step = sim.RAIL_V_PER_ROUND * seconds / fw.ROUND_S
        way = max(-step, min(self.asked_v - self.driven_v, step))
        share = way / step
        self.driven_v = self.asked_v if abs(share) < 1.0 else self.driven_v + way
        self.volts = max(self.driven_v, self.volts - sim.RAIL_FALLS_V_PER_S * seconds)
        self._charge(seconds, share)

    def _charge(self, seconds: float, share: float) -> None:
        """*share* of these seconds the output was on its way: up, or down
        for less than nothing."""
        kept = math.exp(-seconds / sim.RAIL_CHARGING_TAIL_TAU_S)
        toward = math.copysign(sim.RAIL_CHARGING_TAIL_MA, share) if share else 0.0
        self._tail_ma = toward + (self._tail_ma - toward) * kept
        if not share and abs(self._tail_ma) < sim.RAIL_CHARGING_TAIL_MA / 100.0:
            self._tail_ma = 0.0
        self.charging_ma = share * sim.RAIL_CHARGING_MA + self._tail_ma


@dataclass
class Grid:
    """The bias, volts, negative: driven away from zero by a pump, drifting
    toward it by itself."""

    volts: float
    target_v: float

    @property
    def at_rest(self) -> bool:
        return self.volts == self.target_v

    def move(self, seconds: float) -> None:
        if self.volts > self.target_v:
            self.volts -= sim.GRID_PUMP_V_PER_S * seconds
            if self.volts <= self.target_v:
                self.volts = self.target_v - _pumped_past(self.target_v)
        elif self.volts < self.target_v:
            rail = sim.GRID_DISCHARGE_TO_V
            drifted = rail + (self.volts - rail) * math.exp(
                -seconds / sim.GRID_DISCHARGE_TAU_S)
            self.volts = min(drifted, self.target_v)


def _pumped_past(volts: float) -> float:
    return sim.GRID_PUMPED_PAST_V * max(1.0 + volts / sim.GRID_NOT_PUMPED_PAST_FROM_V, 0.0)


def grid_rests_at(hundredths: int) -> float:
    """Where the bias settles for a setpoint of the wire: the firmware holds
    its input just below the threshold, not at the voltage it was told."""
    told_v = hundredths / 100.0
    toward_zero = max(1.0 - told_v / sim.GRID_BELOW_STEADY_FROM_V, 0.0)
    below = (sim.GRID_BELOW_STEPS
             + (sim.GRID_BELOW_STEPS_AT_ZERO - sim.GRID_BELOW_STEPS) * toward_zero)
    return fw.grid_volts(fw.grid_threshold(hundredths) - below)


@dataclass
class Cathode:
    """What the cathode has caught up with of its heater: volts, and amperes
    for a tube that is heated by its current."""

    lag_s: float = 0.0
    volts: float = 0.0
    amperes: float = 0.0
    _settled: bool = True

    @property
    def at_rest(self) -> bool:
        return self._settled

    def follow(self, volts: float, amperes: float, seconds: float) -> None:
        kept = math.exp(-seconds / self.lag_s) if self.lag_s > 0.0 else 0.0
        self.volts, volts_there = _nearer(self.volts, volts, kept)
        self.amperes, amperes_there = _nearer(self.amperes, amperes, kept)
        self._settled = volts_there and amperes_there


# A cathode this close to its heater, in shares of it, stands where that is.
_WARM_ENOUGH = 1e-4


def _nearer(now: float, goal: float, kept: float) -> tuple[float, bool]:
    moved = goal + (now - goal) * kept
    if abs(moved - goal) <= _WARM_ENOUGH * max(abs(goal), 1.0):
        return goal, True
    return moved, False
