"""The simulated tester against the real one.

A program that runs on a tester which reads what it was told, at once, has
been tried on no tester at all. The figures here were taken from the reference
tester -- its scans, and the records of its bench (``LM19 firmware/
bench_records/``) -- or stand in the source of its firmware. The first half of
the file is what comes back over the wire, the second what goes on behind it.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pytest

from lm19.calibration import stitch_voltages
from lm19.config import load_lamps
from lm19.constants import IA_RANGE_20MA, IA_RANGE_200MA, SIMULATED_PORT
from lm19.protocol import (
    ERR_OVERIA,
    ERR_OVERIG,
    ERR_OVERIH,
    ERR_OVERTE,
    LM19Serial,
)
from lm19.simulator import constants as sim
from lm19.simulator import firmware as fw
from lm19.simulator.device import DeviceLimits, ReadError, VirtualDevice
from lm19.simulator.faults import COMM_FAULT_LOST_COMMAND, FaultInjection
from lm19.simulator.occupant import VirtualResistor
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SpecimenSpec, VirtualTube
from lm19.tube_params import lookup_tube
from tests._sim_rig import WARMED_UP_S

FIRMWARE = Path(__file__).resolve().parents[2] / "LM19 firmware" / "TTesterLCD.c"
PENTODE = "EL84"

# A look at the tester this often finds the moment something happened.
LOOK_S = 0.005
FRAME_S = fw.FRAME_ROUNDS * fw.ROUND_S


def _tester(tube: Optional[str] = None, **more: object) -> VirtualDevice:
    """A tester with a hot tube in it, its supplies down and its grid locked."""
    lamps = load_lamps()
    occupant = VirtualTube(tube, SpecimenSpec("T"), lamps) if tube else None
    device = VirtualDevice(occupant, noise=False, **more)
    if tube:
        card = next(lamp for lamp in lamps if lamp.tube_type == tube)
        device.set_raw("Uh", round(10 * card.uh))
        device.set_raw("Ih", round(100 * card.ih) if card.heated_by_current else 0)
        device.advance(WARMED_UP_S)
    return device


def _put_on(device: VirtualDevice, **volts: float) -> VirtualDevice:
    """Outputs brought to where they are told and left to settle."""
    for name, value in volts.items():
        device.set_raw(name.capitalize(), round(abs(value) * (100 if name == "ug1" else 1)))
    device.advance(10.0)
    return device


def _spread(values: List[float]) -> float:
    mean = sum(values) / len(values)
    return (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5


def _after(device: VirtualDevice, is_so: Callable[[], bool], within_s: float = 30.0,
           every_s: float = LOOK_S) -> float:
    """How long it takes until something is so."""
    began = device.time_s
    while device.time_s - began < within_s:
        if is_so():
            return device.time_s - began
        device.advance(every_s)
    raise AssertionError(f"not within {within_s} s")


# ── what is read ──────────────────────────────────────────────────────────

class TestWhatIsRead:

    # of 42 thousand readings of the anode in the scans of the reference
    # tester: the round voltages that came back as a volt less, and as told
    READS_LOW = (100, 110, 120, 130, 140, 150, 210, 220, 230, 250)
    READS_TRUE = (10, 20, 30, 40, 50, 60, 70, 80, 90, 160, 170, 180, 190, 200, 270, 280, 290, 300)

    @pytest.mark.parametrize("name", ["Ua", "Ug2"])
    def test_a_volt_is_missing_at_the_voltages_it_is_missing_there(self, name: str) -> None:
        device = _tester()

        def off(volts: int) -> int:
            device.set_raw(name, volts)
            device.advance(3.0)
            return device.measured_raw(name) - volts

        assert {volts: off(volts) for volts in self.READS_LOW} == dict.fromkeys(self.READS_LOW, -1)
        assert {volts: off(volts) for volts in self.READS_TRUE} == dict.fromkeys(self.READS_TRUE, 0)

    def test_the_output_itself_stands_where_it_was_told(self) -> None:
        device = _put_on(_tester(), ua=250.0)
        assert device.state().true["Ua"] == 250.0 and device.measured_raw("Ua") == 249

    # bias told, bias read: means of the same scans, hundredths of a volt
    GRID = {2400: 2406, 2000: 2006, 1600: 1606, 1300: 1303, 1100: 1105, 1000: 1004, 900: 903, 800: 806,
            750: 756, 700: 705, 650: 655, 600: 604, 550: 555, 500: 504, 450: 457, 400: 406, 350: 356,
            300: 306, 250: 256, 200: 206, 150: 156, 100: 105, 50: 59, 0: 8}

    def test_the_grid_stands_a_little_deeper_than_it_was_told(self) -> None:
        device = _tester()
        read = {}
        for told in self.GRID:
            device.set_raw("Ug1", told)
            device.advance(20.0)
            read[told] = device.measured_raw("Ug1")
            # ... and that is where it is
            assert device.state().true["Ug1"] == pytest.approx(-read[told] / 100.0, abs=0.02)
        assert read == {told: pytest.approx(there, abs=1.5) for told, there in self.GRID.items()}

    def test_the_heater_reads_as_it_was_told(self) -> None:
        """It is regulated by what is read of it."""
        device = _tester()
        for tenths in (50, 63, 126, 150):
            device.set_raw("Uh", tenths)
            device.advance(40.0)
            assert device.measured_raw("Uh") == tenths
            assert device.state().true["Uh"] == pytest.approx(tenths / 10.0, abs=0.1)

    def test_an_error_of_a_reading_is_one_of_an_output_that_is_regulated_by_it(self) -> None:
        """The grid and the heater read what they were told and stand off it;
        the anode stands where it was told and reads off."""
        device = _tester(read_error=ReadError(gain={"ug1": 0.9, "uh": 1.1, "ua": 1.1}))
        _put_on(device, ug1=-10.0, ua=220.0)
        device.set_raw("Uh", 60)
        device.advance(20.0)
        there = device.state().true
        assert device.measured_raw("Ug1") == pytest.approx(1000, abs=6)
        assert there["Ug1"] == pytest.approx(-9.0, abs=0.06)
        assert device.measured_raw("Uh") == 60 and there["Uh"] == pytest.approx(6.6, abs=0.1)
        assert there["Ua"] == 220.0 and device.measured_raw("Ua") == pytest.approx(200, abs=1)

    def test_the_grid_answers_its_setpoint_out_of_its_threshold(self) -> None:
        device = _tester()
        assert device.setpoint_raw("Ug1") == 2402
        for told in range(0, 2401, 37):
            device.set_raw("Ug1", told)
            assert device.setpoint_raw("Ug1") == pytest.approx(told, abs=4)


class TestAnswersAreOfTheLastFrame:

    def test_a_step_is_not_seen_before_a_frame_is_over(self) -> None:
        device = _put_on(_tester(), ua=100.0)
        device.set_raw("Ua", 110)
        # (10 V take 15 ms; the frame under way began with the old voltage)
        assert _after(device, lambda: device.measured_raw("Ua") >= 109) < 2 * FRAME_S + LOOK_S
        device.set_raw("Ua", 200)
        assert device.measured_raw("Ua") == pytest.approx(110, abs=1)

    def test_nothing_new_is_said_within_one(self) -> None:
        """Noise and all: samples taken faster than a frame repeat."""
        device = _put_on(_tester(PENTODE), ua=250.0, ug2=250.0, ug1=-8.0)
        device.set_noise(True)
        device.advance(FRAME_S)
        read = []
        for _ in range(400):
            device.advance(FRAME_S / 40.0)
            read.append(device.measured_raw("Ia"))
        changes = sum(1 for one, then in zip(read, read[1:]) if one != then)
        assert 6 <= changes <= 10

    def test_the_noise_is_that_of_the_tester(self) -> None:
        """0.018 mA of 11.4 mA, from frame to frame."""
        device = _put_on(_tester(PENTODE), ua=250.0, ug2=250.0, ug1=-10.8)
        device.set_noise(True)
        read = []
        for _ in range(300):
            device.advance(FRAME_S)
            read.append(device.measured_raw("Ia") / 100.0)
        assert 8.0 < sum(read) / len(read) < 15.0
        assert _spread(read) / (sum(read) / len(read)) == pytest.approx(0.0016, rel=0.25)

    def test_there_is_hardly_any_with_a_resistor(self) -> None:
        """A quarter of a step of 0.01 mA, whatever flows: the rest is the
        tube's own."""
        device = _put_on(VirtualDevice(VirtualResistor(9840.0, 50.0), noise=True), ua=150.0)
        read = []
        for _ in range(300):
            device.advance(FRAME_S)
            read.append(device.measured_raw("Ia") / 100.0)
        assert 14.0 < sum(read) / len(read) < 16.0
        assert _spread(read) < 0.012


class TestTheTwoRangesOfTheAnodeCurrent:
    """9.84 kOhm between the anode and the cathode, the anode stepped by two
    volts: up between 160 and 162 V, down between 138 and 136 V. The 200 mA
    range of that tester reads 0.6 mA high there."""

    ERROR = ReadError(gain={"ia_high": 1.0099}, offset={"ia_high": -0.737})

    def test_they_are_changed_where_the_bench_saw_it(self) -> None:
        device = _put_on(VirtualDevice(VirtualResistor(9840.0, 50.0), noise=False,
                                       read_error=self.ERROR), ug1=0.0, ua=128.0)
        up = down = None
        for volts in [*range(128, 208, 2), *range(206, 126, -2)]:
            before = device.ia_range
            device.set_raw("Ua", volts)
            device.advance(1.0)
            if device.ia_range != before:
                up, down = (volts, down) if device.ia_range == IA_RANGE_200MA else (up, volts)
        assert up == pytest.approx(162, abs=2) and down == pytest.approx(137, abs=2)

    def test_the_frame_that_changes_them_is_not_told(self) -> None:
        """Its current was read on the range that is left."""
        device = _put_on(_tester(PENTODE), ua=250.0, ug2=250.0, ug1=-11.0)
        assert device.ia_range == IA_RANGE_20MA
        device.set_raw("Ug1", 700)
        said = device.measured_raw("Ia")
        while not device.awaits_a_frame:
            said = device.measured_raw("Ia")
            device.advance(LOOK_S)
        # still what was said on the old one, and with its range
        assert device.ia_range == IA_RANGE_20MA
        assert device.measured_raw("Ia") == said < 1700
        waited = _after(device, lambda: not device.awaits_a_frame)
        assert waited == pytest.approx((fw.BLANK_ROUNDS + fw.FRAME_ROUNDS) * fw.ROUND_S, abs=2 * LOOK_S)
        assert device.ia_range == IA_RANGE_200MA


# ── how the outputs move ──────────────────────────────────────────────────

class TestTheOutputsTakeTheirTime:

    @pytest.mark.parametrize("name, begin, end, near, bench_s", [
        ("Ua", 0, 250, 1, 0.60), ("Ua", 200, 0, 1, 0.47), ("Ug2", 0, 250, 1, 0.60),
        ("Ug1", 2400, 900, 10, 2.2), ("Ug1", 2400, 200, 10, 4.1),
        ("Ug1", 900, 800, 10, 0.34), ("Ug1", 200, 2400, 10, 0.35)])
    def test_they_are_read_there_as_soon_as_at_the_bench(
            self, name: str, begin: int, end: int, near: int, bench_s: float) -> None:
        """From the command to the reading that is right."""
        device = _tester()
        device.set_raw(name, begin)
        device.advance(30.0)
        device.set_raw(name, end)
        took = _after(device, lambda: abs(device.measured_raw(name) - end) <= near)
        # (its two copies with the pause between them, and the question)
        assert took + 0.08 == pytest.approx(bench_s, abs=0.13)

    def test_the_heater_goes_two_thirds_of_a_volt_a_second(self) -> None:
        device = _tester(PENTODE)
        device.set_raw("Uh", 0)
        device.advance(1.0)
        assert device.measured_raw("Uh") == 0           # off is off at once
        device.set_raw("Uh", 63)
        assert _after(device, lambda: device.measured_raw("Uh") == 63) == pytest.approx(9.7, abs=0.6)
        device.set_raw("Uh", 50)
        assert _after(device, lambda: device.measured_raw("Uh") == 50) == pytest.approx(2.0, abs=0.4)

    def test_the_cathode_is_later_than_its_heater(self) -> None:
        """A tube is not ready with its heater, and still conducts when that
        is switched off."""
        device = _put_on(_tester(PENTODE), ua=250.0, ug2=250.0, ug1=-8.0)
        hot = device.currents_ma()[0]
        device.set_raw("Uh", 0)
        device.advance(1.0)
        assert device.state().true["Uh"] == 0.0
        assert device.currents_ma()[0] > 0.8 * hot
        device.advance(60.0)
        assert device.currents_ma()[0] < 0.01 * hot
        device.set_raw("Uh", 63)
        _after(device, lambda: device.measured_raw("Uh") == 63)
        assert device.currents_ma()[0] < 0.8 * hot
        device.advance(60.0)
        assert device.currents_ma()[0] == pytest.approx(hot, rel=0.01)

    def test_a_filament_that_is_the_cathode_is_ready_with_it(self) -> None:
        lamps = load_lamps()
        lags = {name: VirtualTube(name, SpecimenSpec("T"), lamps).cathode_lag_s
                for name in ("300B", "2A3", PENTODE)}
        assert lags["300B"] == lags["2A3"] < 2.0 < 5.0 < lags[PENTODE]

    def test_a_tube_is_changed_with_nothing_on(self) -> None:
        """... neither for the one that comes out nor for the one put in."""
        device = _put_on(_tester(PENTODE), ua=250.0, ug2=250.0, ug1=-8.0)
        device.insert(VirtualTube("EL34", SpecimenSpec("the next"), load_lamps()))
        there = device.state().true
        assert (there["Ua"], there["Ug2"], there["Uh"], there["Ia"]) == (0.0, 0.0, 0.0, 0.0)
        assert there["Ug1"] == pytest.approx(-24.0, abs=0.1)

    def test_the_way_up_of_the_anode_is_read_as_a_current(self) -> None:
        """What charges the output goes through the same shunt: 7 mA, and a
        few hundredths for some frames after."""
        device = _tester()
        device.set_raw("Ua", 250)
        device.advance(2.5 * FRAME_S)
        assert device.measured_raw("Ia") == pytest.approx(715, abs=40)
        _after(device, lambda: device.measured_raw("Ua") >= 249)
        device.advance(FRAME_S)
        assert 5 <= device.measured_raw("Ia") <= 30
        device.advance(1.5)
        assert device.measured_raw("Ia") == 0

    def test_on_the_way_down_it_is_missing(self) -> None:
        """The capacitor feeds the tube then, past the shunt. At the bench,
        from 250 V to 150 with 12.24 mA: 4.36 at the lowest, and 10.67 of the
        10.72 there are with the second frame that reads 150 V."""
        device = _put_on(_tester(PENTODE), ua=250.0, ug2=200.0, ug1=-9.0)
        missing, missing_there = [], []
        for _ in range(4):
            device.advance(FRAME_S / 4)
            before = device.measured_raw("Ia")
            device.set_raw("Ua", 150)
            read = []
            while device.measured_raw("Ua") > 151:
                device.advance(LOOK_S)
                read.append(device.measured_raw("Ia"))
            device.advance(FRAME_S)
            second = device.measured_raw("Ia")
            device.advance(2.0)
            missing.append(before - min(read))
            missing_there.append(device.measured_raw("Ia") - second)
            _put_on(device, ua=250.0)
        assert max(missing) == pytest.approx(788, abs=80)
        assert missing_there == pytest.approx([15] * 4, abs=15)
        # ... and it is no current of its own
        device = _put_on(_tester(), ua=250.0)
        device.set_raw("Ua", 0)
        device.advance(2.5 * FRAME_S)
        assert device.measured_raw("Ia") == 0

    def test_on_the_upper_range_as_well(self) -> None:
        """At the bench, from 172 V to 153 on the upper range all the way: 18.3
        mA, 15.2 at the lowest, and 16.3 - the other time 18.3, 15.0 and 16.4."""
        below = []
        for phase in range(8):
            device = VirtualDevice(VirtualResistor(6610.0, 50.0), noise=False)
            _put_on(device, ug1=0.0, ua=172.0)
            device.advance(phase * FRAME_S / 8)
            device.set_raw("Ua", 153)
            read = []
            for _ in range(60):
                device.advance(LOOK_S)
                read.append(device.measured_raw("Ia"))
            assert device.ia_range == IA_RANGE_200MA
            below.append(read[-1] - min(read))
        # (how much of the way falls into one frame is chance)
        assert max(below) == pytest.approx(140, abs=40) and min(below) < 100

    @pytest.mark.parametrize("ohm", [6610.0, 8400.0, 9840.0])
    def test_the_way_back_into_the_band_stays_on_the_upper_range(self, ohm: float) -> None:
        """The step of the calibration wizard that reads one current on both
        ranges. In one step from above what is missing on the way down took the
        reading through the band: the wizard was refused its stitch."""
        def comes_back_on(way: List[int]) -> List[int]:
            ranges = []
            for phase in range(8):
                device = VirtualDevice(VirtualResistor(ohm, 50.0), noise=False)
                _put_on(device, ug1=0.0, ua=float(way[0]))
                device.advance(phase * FRAME_S / 8)
                for volts in way[1:]:
                    device.set_raw("Ua", volts)
                    device.advance(0.5)
                ranges.append(device.ia_range)
            return ranges

        _from_below, inside, from_above = stitch_voltages(ohm)
        assert comes_back_on(from_above) == [IA_RANGE_200MA] * 8
        assert IA_RANGE_20MA in comes_back_on([from_above[0], inside])

    @pytest.mark.parametrize("begin, end, past_v", [
        (0, 50, 0.20), (50, 100, 0.16), (100, 200, 0.05), (200, 400, 0.0), (800, 1600, 0.0)])
    def test_near_zero_the_grid_goes_past_what_it_was_told(
            self, begin: int, end: int, past_v: float) -> None:
        """Driven away from zero by a stroke too many, it drifts back: the
        deepest a frame of it can read, against that of the bench."""
        device = _tester()
        past = []
        for _ in range(4):
            device.set_raw("Ug1", begin)
            device.advance(20.0 + FRAME_S / 4)
            device.set_raw("Ug1", end)
            read = []
            for _ in range(120):
                device.advance(LOOK_S)
                read.append(device.measured_raw("Ug1"))
            past.append((max(read) - read[-1]) / 100.0)
            assert read[round(0.4 / LOOK_S)] == pytest.approx(read[-1], abs=1)
        assert max(past) == pytest.approx(past_v, abs=0.03)


# ── what a protection does ────────────────────────────────────────────────

class TestTheShutDown:

    @staticmethod
    def _tripped(flag: int = ERR_OVERIA) -> VirtualDevice:
        device = _put_on(_tester(PENTODE), ua=250.0, ug2=250.0, ug1=-8.0)
        device.set_raw("An", 2)
        device.forget_the_journal()
        device.raise_error(flag)
        return device

    @pytest.mark.parametrize("flag, at_once", [
        (ERR_OVERIA, {"Ua": 0, "Ug2": 0, "Uh": 63}), (ERR_OVERIG, {"Ua": 250, "Ug2": 0, "Uh": 63}),
        (ERR_OVERIH, {"Ua": 250, "Ug2": 250, "Uh": 0}), (ERR_OVERTE, {"Ua": 250, "Ug2": 250, "Uh": 63})])
    def test_what_tripped_goes_at_once(self, flag: int, at_once: Dict[str, int]) -> None:
        device = self._tripped(flag)
        assert {name: device.setpoint_raw(name) for name in at_once} == at_once
        assert device.err == flag

    def test_a_short_trips_as_soon_as_the_range_has_changed(self) -> None:
        """From the lower range: twenty rounds of a full one, the relay on
        its way for six - and the last two of those dropped after it count.
        The firmware itself, run on a PC, takes 41 to 42 ms."""
        took_ms = []
        for shift in range(8):
            device = _put_on(_tester(PENTODE), ua=250.0, ug2=0.0, ug1=-15.0)
            device.advance(shift * fw.ROUND_S / 8)
            device.set_faults(FaultInjection(anode_shorted=True))
            took_ms.append(1000.0 * _after(device, lambda: device.err != 0, every_s=fw.ROUND_S / 4))
            assert device.err == ERR_OVERIA
        assert 40.5 < min(took_ms) and max(took_ms) < 42.5

    def test_one_that_was_planned_is_forgotten_with_the_knob(self) -> None:
        """... or it comes in the middle of whatever is done next."""
        device = _put_on(_tester(PENTODE), ua=250.0, ug2=250.0, ug1=-8.0)
        device.trip_from(device.time_s + 5.0, ERR_OVERIA)
        device.forget_the_trip()
        device.advance(20.0)
        assert device.err == 0 and device.setpoint_raw("Ua") == 250

    def test_an_output_that_is_cut_off_falls_by_itself(self) -> None:
        """In a fraction of a second, and not at once."""
        device = self._tripped()
        device.advance(0.1)
        there = device.state().true
        assert 50.0 < there["Ua"] < 200.0 and 50.0 < there["Ug2"] < 200.0
        device.advance(0.3)
        there = device.state().true
        assert (there["Ua"], there["Ug2"]) == (0.0, 0.0)

    def test_the_rest_goes_in_turn(self) -> None:
        """The screen, the anode, the grid to its lock with the first anode,
        the heater: half a second apart, and the heater last."""
        device = self._tripped(ERR_OVERTE)
        began = device.time_s
        went = {}
        for name, gone in (("Ug2", 0), ("Ua", 0), ("Ug1", 2402), ("An", 1), ("Uh", 0)):
            _after(device, lambda: device.setpoint_raw(name) == gone)
            went[name] = device.time_s - began
        assert list(went) == sorted(went, key=went.get)
        assert went == {"Ug2": pytest.approx(0.6, abs=0.15), "Ua": pytest.approx(1.1, abs=0.15),
                        "Ug1": pytest.approx(1.6, abs=0.15), "An": pytest.approx(1.6, abs=0.15),
                        "Uh": pytest.approx(2.4, abs=0.15)}

    def test_the_error_stands_until_the_knob_is_turned(self) -> None:
        device = self._tripped()
        assert not device.turn_the_knob()               # not before it is done
        device.advance(600.0)
        assert device.err == ERR_OVERIA and device.waits_for_the_knob
        assert device.turn_the_knob()
        device.advance(1.0)
        assert device.err == 0 and not device.waits_for_the_knob

    def test_the_knob_takes_the_heater_off_that_was_put_on_meanwhile(self) -> None:
        """A run that goes on brings it back after the error is gone, not
        before."""
        device = self._tripped()
        _after(device, lambda: device.waits_for_the_knob)
        device.set_raw("Uh", 63)
        device.advance(5.0)
        assert device.setpoint_raw("Uh") == 63
        device.turn_the_knob()
        device.advance(1.0)
        assert device.setpoint_raw("Uh") == 0

    def test_only_an_overheat_passes_by_itself(self) -> None:
        device = self._tripped(ERR_OVERTE)
        device.advance(sim.OVERHEAT_LASTS_S + 1.0)
        assert device.err == 0
        # the shut-down it began has gone its way all the same
        assert device.setpoint_raw("Uh") == 0 and device.waits_for_the_knob

    def test_over_the_error_the_anode_does_not_trip_again(self) -> None:
        """It is held by the limiter of the supply at 30 mA, on the 20 mA
        range, for as long as somebody leaves it on."""
        device = _tester(faults=FaultInjection(anode_shorted=True))
        device.set_raw("Ua", 200)
        assert _after(device, lambda: device.err != 0) == pytest.approx(0.045, abs=0.02)
        device.advance(5.0)
        device.set_raw("Ua", 200)
        device.advance(10.0)
        assert device.setpoint_raw("Ua") == 200 and device.err == ERR_OVERIA
        there = device.state().true
        assert there["Ia"] == pytest.approx(30.0, abs=0.2) and there["Ua"] < 5.0
        assert device.ia_range == IA_RANGE_20MA

    def test_the_screen_does(self) -> None:
        """Whatever is told it over the error, for as long as it takes much."""
        device = _put_on(_tester("KT88"), ug1=-24.0, ug2=250.0)
        device.set_raw("Ug1", 0)
        _after(device, lambda: device.err & ERR_OVERIG != 0)
        device.advance(5.0)
        device.set_raw("Uh", 63)
        device.set_raw("Ug1", 0)
        device.advance(60.0)
        device.set_raw("Ug2", 250)
        again = _after(device, lambda: device.setpoint_raw("Ug2") == 0, within_s=2.0)
        assert again < 0.5 and device.err & ERR_OVERIG

    def test_the_journal_tells_the_times_things_happened_at(self) -> None:
        """Looked at once, five seconds later."""
        device = self._tripped()
        began = device.time_s
        device.advance(5.0)
        moments = device.journal
        assert [moment.err for moment in moments[1:]] == [ERR_OVERIA] * len(moments[1:])
        heater_off = next(moment for moment in moments if not moment.heated())
        assert heater_off.at_s - began == pytest.approx(2.4, abs=0.15)

    def test_a_trip_can_be_planned(self) -> None:
        device = _put_on(_tester(PENTODE), ua=100.0)
        device.trip_from(device.time_s + 1.0, ERR_OVERIA)
        assert _after(device, lambda: device.err != 0) == pytest.approx(1.0, abs=2 * LOOK_S)
        assert device.err == ERR_OVERIA and device.setpoint_raw("Ua") == 0

    def test_and_waits_for_something_to_trip_on(self) -> None:
        device = _tester(PENTODE)
        device.trip_from(device.time_s + 1.0, ERR_OVERIA)
        device.advance(3.0)
        assert device.err == 0                          # there is nothing on to trip
        device.set_raw("Ua", 100)
        device.advance(0.1)
        assert device.err == ERR_OVERIA and device.setpoint_raw("Ua") == 0


@pytest.mark.skipif(not FIRMWARE.exists(), reason="the source of the firmware is not here")
class TestTheFiguresOfTheFirmware:
    """Those written here once more: when the firmware changes, so do they."""

    @pytest.fixture(scope="class")
    def source(self) -> str:
        return FIRMWARE.read_text(encoding="latin-1")

    @staticmethod
    def _defined(source: str, name: str) -> int:
        return int(re.search(rf"#define\s+{name}\s+(\d+)", source)[1])

    @pytest.mark.parametrize("name, here", [
        ("IAUP", fw.RANGE_UP_SUM), ("IADOWN", fw.RANGE_DOWN_SUM), ("BLANK", fw.BLANK_ROUNDS),
        ("RELWAIT", fw.RELAY_ROUNDS), ("OVERSAMP", fw.ROUNDS_TO_TRIP - 1),
        ("UPSAMP", fw.ROUNDS_TO_RANGE_UP - 1), ("LPROB", fw.FRAME_ROUNDS - 1),
        ("IAHOLD", round(fw.FRESH_FRAME_WITHIN_S / 0.002))])
    def test_a_figure(self, source: str, name: str, here: int) -> None:
        assert self._defined(source, name) == here

    def test_the_count_of_the_shut_down(self, source: str) -> None:
        pause, anode, screen, grid, heater, alarm = (
            self._defined(source, name) for name in ("TMAR", "FUA", "FUG2", "FUG", "FUH", "BIP"))
        end = alarm + heater + 2
        assert (fw.COUNT_FROM, fw.COUNT_SCREEN_OFF, fw.COUNT_ANODE_OFF, fw.COUNT_GRID_LOCKED,
                fw.COUNT_HEATER_OFF, fw.COUNT_WAITS_FOR_THE_KNOB) == (
            pause + screen + anode + grid + end, screen + anode + grid + end, anode + grid + end,
            grid + end, end - 1, heater + 2)

    def test_what_a_command_can_ask_for(self, source: str) -> None:
        limits = [int(value) for value in
                  re.search(r"plimit\[4\] = \{([^}]*)\}", source)[1].split(",")]
        assert limits == [fw.MOST[name] for name in ("Ua", "Ug2", "Uh", "Ih")]

    def test_the_reference(self, source: str) -> None:
        assert int(re.search(r"vref = (\d+);", source)[1]) == fw.VREF


# ── what is in the socket ─────────────────────────────────────────────────

class TestTheContactsOfTheAnode:
    """A tube has its anode on one contact of the tester, or a system on
    each. The one that is not selected is open: a pentode there is fed by its
    screen alone, and that takes the whole cathode current."""

    LAMPS = {lamp.tube_type: lamp for lamp in load_lamps()}

    def _drawn(self, name: str, anode: int, **over: float) -> Tuple[float, float]:
        card = self.LAMPS[name]
        point = {"ua": card.ua, "ug1": card.ug1, "ug2": card.ug2, "uh": card.uh, "ih": card.ih, **over}
        return VirtualTube(name, SpecimenSpec("T"), list(self.LAMPS.values())).currents(
            anode=anode, **point)

    @pytest.mark.parametrize("name", ["EL84", "KT77", "6P1P", "EL34"])
    def test_a_pentode_on_the_wrong_one(self, name: str) -> None:
        ia, ig2 = self._drawn(name, 1)
        alone_ia, alone_ig2 = self._drawn(name, 2)
        assert alone_ia < 0.01 * ia
        assert 0.5 * (ia + ig2) < alone_ig2 < ia + ig2
        assert alone_ig2 > 4.0 * ig2

    @pytest.mark.parametrize("pentode, triode", [("ECL82P", "ECL82T"), ("ECL86P", "ECL86T"),
                                                 ("PCL86P", "PCL86T")])
    def test_a_triode_and_a_pentode_in_one_envelope(self, pentode: str, triode: str) -> None:
        card = self.LAMPS[triode]
        assert (self.LAMPS[pentode].measuring_anode, card.measuring_anode) == (2, 1)
        # whichever of the two it was put in as, the same tube is there
        point = dict(ua=card.ua, ug1=card.ug1, ug2=0.0)
        as_triode, as_pentode = (self._drawn(name, 1, **point) for name in (triode, pentode))
        assert as_triode == pytest.approx(as_pentode)
        assert as_triode[0] == pytest.approx(card.ia, rel=0.35) and as_triode[1] == 0.0
        # the screen of the pentode draws, whichever anode is measured
        assert self._drawn(pentode, 1)[1] > 3.0 * self._drawn(pentode, 2)[1]

    @pytest.mark.parametrize("name", ["6N6P", "ECC83", "6AS7"])
    def test_two_systems_have_one_each(self, name: str) -> None:
        assert self._drawn(name, 1) == self._drawn(name, 2)

    @pytest.mark.parametrize("name", [name for name, card in LAMPS.items()
                                      if card.ig2 > 0.0 and lookup_tube(name) is not None])
    def test_a_pentode_loads_its_screen_as_its_card_says(self, name: str) -> None:
        """Within a factor of two and a half: a tube that hardly loads it
        makes a run over that screen look safe."""
        card = self.LAMPS[name]
        drawn = self._drawn(name, card.measuring_anode)[1]
        assert card.ig2 / 2.5 < drawn < card.ig2 * 2.5


class TestWhatACathodeCanGive:

    def test_a_small_tube_idles_far_below_it(self) -> None:
        """An ECC83 draws a milliampere of the forty its cathode gives: with a
        ceiling at two and a half its curves ended flat at 3 mA."""
        lamps = load_lamps()
        tube = VirtualTube("ECC83", SpecimenSpec("T"), lamps)
        assert tube.emission_reserve_ratio() > 20.0
        ia, _ = tube.currents(ua=300.0, ug1=0.0, ug2=0.0, uh=12.6)
        assert ia == pytest.approx(tube.space_charge(ua=300.0, ug1=0.0, ug2=0.0)[0])

    @pytest.mark.parametrize("name", ["ECC83", "EL84", "6N6P", "EL34"])
    def test_a_spent_one_runs_out_inside_the_sweep_of_the_heater(self, name: str) -> None:
        lamps = load_lamps()
        card = next(lamp for lamp in lamps if lamp.tube_type == name)
        worn = VirtualTube(name, SpecimenSpec("spent", emission_wear=0.8), lamps)
        point = dict(ua=card.ua, ug1=card.ug1, ug2=card.ug2)
        full, low = (sum(worn.currents(uh=share * card.uh, **point)) for share in (1.0, 0.8))
        assert low < 0.88 * full


# ── the line ──────────────────────────────────────────────────────────────

class TestTheLineTakesItsTime:

    @staticmethod
    def _link(session: SimulatorSession, tube: Optional[str] = None) -> LM19Serial:
        session.set_noise(False)
        session.insert(tube)
        link = LM19Serial(SIMULATED_PORT, set_param_delay_s=0.0)
        link.ser = session.open_port()
        return link

    def test_a_question_and_a_snapshot(self) -> None:
        session = SimulatorSession()
        with virtual_timebase(session) as clock:
            link = self._link(session)
            began = clock.now
            link.get_param("Er")
            asked = clock.now
            link.get_snapshot()
            assert asked - began == pytest.approx(0.0145, abs=0.004)
            assert clock.now - asked == pytest.approx(0.078, abs=0.012)

    def test_an_answer_waits_for_the_first_frame_on_a_new_range(self) -> None:
        session = SimulatorSession()
        with virtual_timebase(session) as clock:
            link = self._link(session, PENTODE)
            session.device.set_raw("Uh", 63)
            session.device.advance(WARMED_UP_S)
            _put_on(session.device, ua=250.0, ug2=250.0, ug1=-11.0)
            session.device.set_raw("Ug1", 700)
            _after(session.device, lambda: session.device.awaits_a_frame)
            began = clock.now
            snapshot = link.get_snapshot()
            assert snapshot.ia_range == IA_RANGE_200MA
            assert 0.15 < clock.now - began < 0.25

    def test_a_question_that_comes_over_an_answer_is_not_heard(self) -> None:
        session = SimulatorSession()
        with virtual_timebase(session):
            link = self._link(session)
            link.ser.write(b"?:Ms;?Ua;")
            said = b""
            for _ in range(400):
                said += link.ser.read(64)
            assert said.startswith(b"Ms=") and said.count(b";") == 1

    @staticmethod
    def _tripped(session: SimulatorSession) -> None:
        assert session.device is not None
        session.device.trip_from(session.device.time_s, ERR_OVERTE)
        session.device.advance(fw.ROUND_S)

    def test_the_copy_of_its_display_comes_unasked_after_a_trip(self) -> None:
        """Seventy-five characters with the first step of the shut-down, once.
        A question that comes meanwhile is answered behind them."""
        session = SimulatorSession()
        with virtual_timebase(session):
            link = self._link(session, PENTODE)
            assert link.ser.read(64) == b""
            self._tripped(session)
            said = b""
            while len(said) < 20:
                said += link.ser.read(1)
            link.ser.write(b"?Er;")
            for _ in range(2000):
                said += link.ser.read(64)
            assert len(said) == 75 + len(b"Er=8;") and said.endswith(b"0.0Er=8;")
            assert re.match(rb"\r\n00  PwrSupply   0\.0     0  24\.1    0   0\.00", said)

    def test_no_question_is_answered_wrong_for_it(self) -> None:
        """It ends in a digit and has no semicolon: whatever the program had
        asked comes glued to it."""
        session = SimulatorSession()
        with virtual_timebase(session):
            link = self._link(session)
            link.set_param("Ug2", 180)
            self._tripped(session)
            assert {(link.get_param("Er"), link.get_param("Ug2")) for _ in range(12)} == {(ERR_OVERTE, 180)}

    def test_one_that_came_before_the_question_is_dropped_with_the_input(self) -> None:
        session = SimulatorSession()
        with virtual_timebase(session) as clock:
            link = self._link(session)
            self._tripped(session)
            clock.advance(0.5)
            sent = link.tx_bytes
            assert link.get_param("Er") == ERR_OVERTE
            assert link.tx_bytes - sent == len("?Er;")       # (asked once)

    def test_whoever_watches_can_spoil_an_answer(self) -> None:
        """... and is told the question it is to."""
        session = SimulatorSession()
        with virtual_timebase(session):
            link = self._link(session)
            link.set_param("Ug2", 180)
            link.ser.spoils = lambda asked, answer: "Ua=250;" if asked == "?Ua;" else answer
            assert (link.get_param("Ua"), link.get_param("Ug2")) == (250, 180)

    def test_a_setpoint_that_is_lost_is_not_applied(self) -> None:
        """One copy of its two, and the other alone is none."""
        session = SimulatorSession()
        with virtual_timebase(session):
            link = self._link(session)
            session.set_faults(FaultInjection(comm_fault=COMM_FAULT_LOST_COMMAND, comm_remaining=1))
            link.set_param("Ua", 250)
            assert link.get_param("Ua") == 0
            link.set_param("Ua", 250)
            assert link.get_param("Ua") == 250


class TestAnInstrumentWithoutFault:
    """For a run that checks a calculation: it stands where it is told and
    answers with what is there."""

    def test_it_reads_what_it_was_told(self) -> None:
        device = _tester(PENTODE, ideal=True)
        for volts, tenths_of_a_volt in ((97, 81), (104, 65), (250, 73)):
            _put_on(device, ua=volts, ug2=volts, ug1=-tenths_of_a_volt / 10.0)
            answers = device.snapshot_raw()
            assert (answers["Ua"], answers["Ug2"], answers["Ug1"]) == (volts, volts, 10 * tenths_of_a_volt)
            there = device.state().true
            assert (there["Ua"], there["Ug1"], there["Uh"]) == (
                volts, pytest.approx(-tenths_of_a_volt / 10.0), pytest.approx(6.3))
            ia, ig2 = device.occupant.currents(
                ua=volts, ug1=-tenths_of_a_volt / 10.0, ug2=volts, uh=6.3)
            assert answers["Ia"] == pytest.approx(100 * ia, abs=1)
            assert answers["Ig2"] == pytest.approx(100 * ig2, abs=1)

    def test_its_supply_has_no_limiter(self) -> None:
        """Half an ampere, where the anode of the real one is pulled down to
        the 0.3 A its supply gives."""
        stands = {}
        for ideal in (True, False):
            device = VirtualDevice(VirtualResistor(500.0, 200.0), noise=False, ideal=ideal,
                                   limits=DeviceLimits(ia_max_ma=1000.0, ig2_max_ma=1000.0, ih_max_a=4.0))
            stands[ideal] = _put_on(device, ua=250.0).state().true["Ua"]
        assert stands == {True: 250.0, False: pytest.approx(150.0, abs=1.0)}

    def test_it_can_be_made_one_and_unmade(self) -> None:
        device = _put_on(_tester(), ua=250.0, ug1=-8.0)
        read: List[Tuple[int, int]] = []
        for ideal in (False, True, False):
            device.set_ideal(ideal)
            device.advance(5.0)
            read.append((device.measured_raw("Ua"), device.measured_raw("Ug1")))
        assert read[1] == (250, 800) and read[0] == read[2] != read[1]
