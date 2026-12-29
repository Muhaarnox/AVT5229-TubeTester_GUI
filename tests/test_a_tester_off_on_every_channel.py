"""A tester off on every channel, each in its own way, and a calibration that
undoes it: what the program asks for stands on the tube, and what it says is
what is there.

A name nobody knows is an error, and a name written out is seen by the guard.
A name that exists and is another one's is neither: the heater current
corrected as the voltage is off by a few percent and looks like the tube. Here
no two channels are off alike, so a name crossed anywhere on the way of a run
moves its figures. The truth is taken from the simulated tube itself, as an
external meter would show it.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QApplication

import app.calibration_tab as calibration_tab_module
import app.manual_tab as manual_tab_module
from app.calibration_tab import CalibrationTab
from app.lamp_panel import read_heater_level
from app.manual_tab import ManualTab
from app.workers import ParamPoller, PreheatWorker, live_reading
from lm19 import srk
from lm19.app_config import AppConfig
from lm19.calibration import (
    ALL_READ_CHANNELS,
    CAL_READ,
    CAL_SET,
    CHANNEL_IA,
    IA_RANGE_CHANNEL,
    CalibrationData,
)
from lm19.config import find_lamp, load_lamps
from lm19.constants import SIMULATED_PORT, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.health import run_health_test
from lm19.health_events import HEALTH_EVENT_ANODE_SYNC
from lm19.health_refs import REFERENCE_KIND_DATASHEET, resolve_reference
from lm19.health_tester import HealthRun
from lm19.protocol import (
    PARAM_AN,
    LM19Serial,
    decode_ih,
    decode_uh,
    encode_ih,
    encode_ug1,
    encode_uh,
    COMES_WITHIN,
    PARAM_IH,
    PARAM_UH,
)
from lm19.scan import ScanRange, ScanSettings, run_scan, runner
from lm19.scan.events import COUNT_OFF_SETPOINT, SCAN_EVENT_SUMMARY
from lm19.scan.protection import (
    _restore_heater_and_wait,
)
from lm19.simulator.device import ReadError
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SpecimenSpec
from lm19.srk import SrkSettings
from tests._health_rig import a_run
from tests._sim_rig import WARMED_UP_S

TUBE = "EL84"
DOUBLE_TRIODE = "6N6P"
HEATED_BY_CURRENT = "PCC84"
UH_V, IH_A = 6.3, 0.7
VOLTAGES = ("ua", "ug1", "ug2", "uh", "ih")
CURRENTS = ("ia", "ig2")
# What is there over what the tester reads of it ...
READ = {"ua": 1.06, "ug1": 0.94, "ug2": 0.90, "uh": 1.08, "ih": 0.95,
        "ia_low": 1.04, "ia_high": 0.97, "ig2": 1.13}
# ... and what stands on an output over what it was told. The grid and the
# heater are regulated by what is read of them: the two errors are one there.
REGULATED = ("Ug1", "Uh", "Ih")
TOLD = {"Ua": 0.92, "Ug2": 1.10, **{name: READ[name.lower()] for name in REGULATED}}
# A step of the wire - 1 V of the anode and the screen, 0.01 V of the grid,
# 0.1 V and 0.01 A of the heater - seen through a correction.
STEP = {"ua": 1.2, "ug1": 0.02, "ug2": 1.2, "uh": 0.12, "ih": 0.012}
# The currents of two runs whose voltages differ by such a step.
SAME_CURRENT = 0.02

ENCODE = {"ua": round, "ug1": encode_ug1, "ug2": round, "uh": encode_uh, "ih": encode_ih}
# how far off the grid comes back when its setpoint is asked for, on the wire
GRID_OFF = 10


class _Link(LM19Serial):
    """The outputs of the tester stand off what they are told, by *shares*."""

    def __init__(self, shares: Dict[str, float]) -> None:
        super().__init__(SIMULATED_PORT, set_param_delay_s=0.0)
        self._shares = shares
        self.told: List[Tuple[str, int]] = []
        self.stood: List[Tuple[str, int]] = []      # ... each where it was left

    def set_param(self, name: str, value: int, delay: Optional[float] = None) -> None:
        self.told.append((name, value))
        self.stood.append((name, round(value * self._shares.get(name, 1.0))))
        # (what the tester regulates it brings off by itself)
        super().set_param(name, value if name in REGULATED else self.stood[-1][1], delay)

    def ask_setpoint(self, name: str) -> int:
        """It is the output that is off, not the figure the tester holds."""
        held = super().ask_setpoint(name)
        told = [raw for said, raw in self.told if said == name]
        there = [raw for said, raw in self.stood if said == name]
        return told[-1] if there and abs(held - there[-1]) <= GRID_OFF else held

    def left_at(self, name: str) -> List[int]:
        return [raw for said, raw in self.stood if said == name]


class _Tester:
    """A simulated tester with a tube in it, true or off on every channel: in
    what it reads and in where its outputs stand."""

    def __init__(self, off: bool, tube: str = TUBE) -> None:
        self.session = SimulatorSession()
        self.session.set_noise(False)
        self.session.set_ideal(True)            # ... but for the errors given it
        self.calibration = CalibrationData()
        if off:
            self.session.set_read_error(ReadError(gain=dict(READ)))
            for channel, gain in READ.items():
                self.calibration.set_channel(channel, CAL_READ, gain, 0.0)
        self._told = TOLD if off else dict.fromkeys(TOLD, 1.0)
        for name, share in self._told.items():
            self.calibration.set_channel(name.lower(), CAL_SET, 1.0 / share, 0.0)
        self.session.insert(tube, SpecimenSpec("the tube"))
        self.link = _Link(self._told)

    def open(self) -> None:
        self.link.ser = self.session.open_port()

    def true(self) -> Dict[str, float]:
        """What an external meter would show, by the keys of a point."""
        return {name.lower(): value for name, value in self.session.device.state().true.items()}

    def settle(self) -> None:
        self.session.device.advance(WARMED_UP_S)

    def stand(self, **there: float) -> None:
        """Outputs brought to where an external meter shows *there*."""
        for key, value in there.items():
            name = key.capitalize()
            self.link.set_param(name, ENCODE[key](value / self._told[name]))
        self.settle()

    def warm_up(self, uh: float = UH_V, ih: float = 0.0) -> None:
        PreheatWorker(self.link, uh, ih, warmup_s=1, calibration=self.calibration)._execute()
        self.settle()


@pytest.fixture
def off() -> Iterator[_Tester]:
    tester = _Tester(off=True)
    with virtual_timebase(tester.session):
        tester.open()
        yield tester


def _stands(tester: _Tester, **asked: float) -> None:
    tester.settle()
    there = tester.true()
    for key, value in asked.items():
        assert there[key] == pytest.approx(value, abs=STEP[key]), key


def _is_there(tester: _Tester, said: Dict[str, float], *keys: str) -> None:
    """*said* by the program is what stands on the tube."""
    there = tester.true()
    for key in keys:
        assert there[key] != 0.0, key
        assert said[key] == pytest.approx(
            there[key], **({"abs": STEP[key]} if key in STEP else {"rel": SAME_CURRENT})), key


def _polled(tester: _Tester) -> Dict[str, int]:
    """One reading of the poller, as it hands it to the panels."""
    told: List[Dict[str, int]] = []
    poller = ParamPoller(tester.link, interval_ms=1)
    poller.updated.connect(told.append)
    poller.updated.connect(lambda _data: poller.stop())
    poller._execute()
    return told[0]


def test_no_two_channels_are_off_alike() -> None:
    assert len(set(READ.values())) == len(READ) == 8
    assert len(set(TOLD.values())) == len(TOLD) == 5
    assert set(IA_RANGE_CHANNEL.values()) < set(READ)


# ── a whole run ───────────────────────────────────────────────────────────────

UA, UG1 = (150.0, 200.0, 250.0), (-12.0, -10.0, -8.0, -6.0)
ZONE_UA, ZONE_UG1 = (220.0, 250.0), (-9.0, -7.0)
TRIODE_UA, TRIODE_UG1 = (160.0, 200.0), (-10.0, -8.0)
# what the run before has left on the tube
LEFT = {"ua": 100.0, "ug1": -11.0, "ug2": 60.0}


def _scan_settings(tester: _Tester, ua: Tuple[float, ...] = UA, ug1: Tuple[float, ...] = UG1,
                   ug2: float = 200.0, uh: float = UH_V, ih: float = 0.0, **mode: Any) -> ScanSettings:
    return ScanSettings(
        ua=ScanRange(ua[0], ua[-1], ua[1] - ua[0]), ug1=ScanRange(ug1[0], ug1[-1], ug1[1] - ug1[0]),
        ug2=ScanRange(ug2, ug2, 0.0), uh=uh, ih=ih, calibration=tester.calibration, ia_samples=1, **mode)


def _scan(tester: _Tester, *grid: Any, **mode: Any) -> List[Dict]:
    told: List[Dict] = []
    points = run_scan(tester.link, _scan_settings(tester, *grid, **mode), progress=told.append)
    summary = [event for event in told if event.get("event") == SCAN_EVENT_SUMMARY][-1]
    # every output came where it was sent, by its own reading
    assert summary[COUNT_OFF_SETPOINT] == 0
    return points


def _srk_settings(tester: _Tester, ua: Tuple[float, float] = ZONE_UA, ug1: Tuple[float, float] = ZONE_UG1,
                  is_triode: bool = False, **mode: Any) -> SrkSettings:
    return SrkSettings(
        ua_min=ua[0], ua_max=ua[1], ug1_min=ug1[0], ug1_max=ug1[1], ug2=0.0 if is_triode else 250.0,
        samples=1, calibration=tester.calibration, is_triode=is_triode, uh=UH_V, **mode)


def _srk(tester: _Tester, *zone: Any, **mode: Any) -> List[Dict]:
    """The corners; S, R and K of them are in a test of their own."""
    stood: List[Dict[str, float]] = []
    *_srk_of_them, points, _uncertainty = srk.measure_srk(
        tester.link, _srk_settings(tester, *zone, **mode), progress=lambda *_done: stood.append(tester.true()))
    # a point says where the outputs were brought: that is where they stood
    for point, there in zip(points, stood, strict=True):
        for key in ("ua", "ug1", "ug2"):
            assert point[key] == pytest.approx(there[key], abs=STEP[key]), key
    return points


BY_ANODE, BY_GRID = 20.0, 0.8       # steps of the plan of a Health test


def _health(tester: _Tester, tube: str = TUBE, told: Optional[List[Dict]] = None,
            op: Optional[Dict] = None, **plan: Any) -> List[Dict]:
    lamp = find_lamp(load_lamps(), tube)
    return run_health_test(
        client=tester.link, lamp=lamp, cfg=AppConfig(), calibration=tester.calibration,
        lamp_id="L1", name="", reference_mode=REFERENCE_KIND_DATASHEET,
        reference=resolve_reference(REFERENCE_KIND_DATASHEET, tube, "L1", None, lamp,
                                    tube_mode=TOPOLOGY_TRIODE if lamp.is_triode else TOPOLOGY_PENTODE),
        emission_enabled=True, warmup_s=0, measurement_plan={
            "op": {"ua": 230.0, "ug1": -8.0, "ug2": 230.0, "uh": UH_V, "ih": 0.0, **(op or {})},
            "srk": {"delta_ua": BY_ANODE, "delta_ug1": BY_GRID, "points": 3, "repeats": 1}, **plan},
        progress=None if told is None else told.append,
    )["measurement_points"]


def _points_of_health(ua: float, screen: Callable[[float], float],
                      by_screen: float = 0.0) -> List[Tuple[float, float, float]]:
    """The point itself, S by the grid, R by the anode, the share of a screen
    on a supply of its own, the emission at the full heater and below it."""
    ug1 = -8.0
    op = (ua, ug1, screen(ua))
    return [op, op, op,
            *((ua, ug1 + step, screen(ua)) for step in (-BY_GRID, BY_GRID)),
            *((ua + step, ug1, screen(ua + step)) for step in (-BY_ANODE, BY_ANODE)),
            *((ua, ug1, screen(ua) + step) for step in (-by_screen, by_screen) if step)]


class _Run(NamedTuple):
    of: Callable[[_Tester], List[Dict]]
    asked: List[Tuple[float, float, float]]     # Ua, Ug1, Ug2 of its points
    tube: str = TUBE


RUNS = {
    "a scan": _Run(_scan, [(ua, ug1, 200.0) for ug1 in UG1 for ua in UA]),
    "a scan, the screen tied": _Run(
        lambda tester: _scan(tester, ug2_track_ua=True), [(ua, ug1, ua) for ug1 in UG1 for ua in UA]),
    "a scan of a triode": _Run(
        lambda tester: _scan(tester, TRIODE_UA, TRIODE_UG1, 0.0, is_triode=True),
        [(ua, ug1, 0.0) for ug1 in TRIODE_UG1 for ua in TRIODE_UA], DOUBLE_TRIODE),
    "S/R/K": _Run(_srk, [(ua, ug1, 250.0) for ug1 in ZONE_UG1 for ua in ZONE_UA]),
    "S/R/K of a triode": _Run(
        lambda tester: _srk(tester, TRIODE_UA, TRIODE_UG1, is_triode=True),
        [(ua, ug1, 0.0) for ug1 in TRIODE_UG1 for ua in TRIODE_UA], DOUBLE_TRIODE),
    "a Health test": _Run(_health, _points_of_health(230.0, lambda ua: 230.0, by_screen=11.5)),
    "a Health test, the screen tied": _Run(
        lambda tester: _health(tester, ug2_track_ua=True), _points_of_health(230.0, lambda ua: ua)),
    "a Health test of a triode": _Run(
        lambda tester: _health(tester, DOUBLE_TRIODE, op={"ua": 180.0}),
        _points_of_health(180.0, lambda ua: 0.0), DOUBLE_TRIODE),
}


@pytest.mark.parametrize("name", RUNS)
def test_a_run_gives_what_a_true_tester_gives_where_it_is_asked(name: str) -> None:
    """The points asked for, and the currents of a true tester in them: a
    correction that is another's moves them apart, a command that is
    another's - the same on both - moves them off."""
    def place(volts: Tuple[float, float, float]) -> Tuple[float, ...]:
        return round(volts[1], 1), round(volts[0], -1), round(volts[2], -1)

    run, found = RUNS[name], []
    for off in (False, True):
        tester = _Tester(off, run.tube)
        with virtual_timebase(tester.session):
            tester.open()
            tester.warm_up()
            tester.stand(**LEFT)
            found.append(sorted(run.of(tester), key=lambda p: place((p["ua"], p["ug1"], p["ug2"]))))
    asked = sorted(run.asked, key=place)
    assert len(found[0]) == len(found[1]) == len(asked)
    for true, corrected, volts in zip(*found, asked):
        for key, value in zip(("ua", "ug1", "ug2"), volts):
            assert corrected[key] == pytest.approx(value, abs=STEP[key]), (key, volts, corrected)
        for key in VOLTAGES:
            assert corrected[key] == pytest.approx(true[key], abs=STEP[key]), (key, true, corrected)
        for key in CURRENTS:
            assert corrected[key] == pytest.approx(
                true[key], rel=SAME_CURRENT, abs=_seen_at(true[key])), (key, true, corrected)


def _seen_at(current_ma: float) -> float:
    """How near two readings of a current can be told: by the steps of the
    range it is read on."""
    return 0.1 if current_ma > 5.0 else 0.03


@pytest.mark.parametrize("zone, mode, tube, near", [
    pytest.param((), {}, TUBE, 0.05, id="a pentode"),
    pytest.param((), {"ug2_track_ua": True}, TUBE, 0.05, id="its screen tied"),
    pytest.param((TRIODE_UA, TRIODE_UG1), {"is_triode": True}, DOUBLE_TRIODE, 0.05, id="a triode")])
def test_s_r_k_are_those_of_a_true_tester(
        zone: Tuple, mode: Dict[str, bool], tube: str, near: float) -> None:
    found = []
    for off in (False, True):
        tester = _Tester(off, tube)
        with virtual_timebase(tester.session):
            tester.open()
            tester.warm_up()
            found.append(srk.measure_srk(tester.link, _srk_settings(tester, *zone, **mode))[:3])
    (s, r, k), corrected = found
    assert corrected == (pytest.approx(s, rel=0.03), pytest.approx(r, rel=near), pytest.approx(k, rel=near))


@pytest.mark.parametrize("name", [name for name, run in RUNS.items() if run.tube == DOUBLE_TRIODE])
def test_a_triode_has_no_voltage_of_a_screen(name: str) -> None:
    """What the run before has left on that output goes before the anode is
    raised, and nothing is told to it after."""
    tester = _Tester(off=True, tube=DOUBLE_TRIODE)
    with virtual_timebase(tester.session):
        tester.open()
        tester.warm_up()
        tester.stand(**LEFT)
        tester.link.stood.clear()
        RUNS[name].of(tester)
        assert tester.true()["ug2"] == 0.0
    supplies = [told for told in tester.link.stood if told[0] in ("Ua", "Ug2")]
    assert supplies[0] == ("Ug2", 0)
    assert set(tester.link.left_at("Ug2")) == {0}


@pytest.mark.parametrize("name, screen", [
    ("a Health test", []), ("a Health test, the screen tied", []),
    ("a Health test of a triode", [("Ug2", 0)])])
def test_a_health_test_closes_the_tube_before_anything_is_raised(
        name: str, screen: List[Tuple[str, int]]) -> None:
    """What the Manual tab has left on the tube goes first, the screen before
    the anode; then the anode it is measured on, the screen a triode has not,
    the lock of the grid - and nothing else."""
    tester = _Tester(off=True, tube=RUNS[name].tube)
    with virtual_timebase(tester.session):
        tester.open()
        tester.warm_up()
        tester.stand(**LEFT)
        tester.link.stood.clear()
        RUNS[name].of(tester)
    told = tester.link.stood
    before = told[:next(at for at, (output, raw) in enumerate(told) if output in ("Ua", "Ug2") and raw > 0)]
    lock = round(TOLD["Ug1"] * encode_ug1(AppConfig().ug1_after_stop))
    assert before == [("Ug2", 0), ("Ua", 0), ("An", 1), *screen, ("Ug1", lock)]


class TestARunStartsFromWhereTheOutputsStand:
    """The order they are moved in is worked out from there. What the Manual
    tab has left on the tube is off by then: 300 V on the screen of an ECL82
    stood at four times its power for as long as its grid was given to close."""

    def test_a_scan(self, off: _Tester, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: List[Any] = []

        def sweep(ctx: Any, *_rest: Any) -> List[Dict]:
            seen.append(ctx.outputs_now())
            return []

        monkeypatch.setattr(runner, "_sweep_ug2_independent", sweep)
        off.stand(**LEFT)
        _scan(off)
        _is_there(off, {key: getattr(seen[0], key) for key in LEFT}, "ug1")
        assert (seen[0].ua, seen[0].ug2) == (0.0, 0.0) == (off.true()["ua"], off.true()["ug2"])

    def test_s_r_k(self, off: _Tester) -> None:
        off.stand(**LEFT)
        outputs = srk._supplies_of(off.link, _srk_settings(off), None).outputs()
        _is_there(off, {key: getattr(outputs, key) for key in LEFT}, *LEFT)


class TestHealthKeepsWhereTheOutputsAre:
    """How long an output is waited for goes by how far it is."""

    STOOD = {**LEFT, "uh": 5.0}

    @staticmethod
    def _told_to(step: str, monkeypatch: pytest.MonkeyPatch, run: Callable[[], Any]) -> Tuple[Any, ...]:
        """What a step of the test, a dotted name, is told: the test is cut
        short there."""
        class _Enough(Exception):
            pass

        told: List[Tuple[Any, ...]] = []

        def cut(*args: Any, **_kwargs: Any) -> None:
            told.append(args)
            raise _Enough

        monkeypatch.setattr(step, cut)
        with pytest.raises(_Enough):
            run()
        return told[0]

    def _books(self, off: _Tester, monkeypatch: pytest.MonkeyPatch, before: str) -> Any:
        off.stand(**self.STOOD)
        told = self._told_to(before, monkeypatch, lambda: _health(off))
        return next(arg for arg in told if isinstance(arg, HealthRun)).stands

    def test_as_it_finds_them(self, off: _Tester, monkeypatch: pytest.MonkeyPatch) -> None:
        books = self._books(off, monkeypatch, before="lm19.health._setup_op")
        _is_there(off, {key: getattr(books, key) for key in LEFT}, "ug1")
        assert (books.ua, books.ug2) == (0.0, 0.0)

    def test_once_the_grid_is_locked(self, off: _Tester, monkeypatch: pytest.MonkeyPatch) -> None:
        books = self._books(off, monkeypatch, before="lm19.health_tester._ramp_ug1_to_op")
        assert off.true()["ug1"] < -20.0
        _is_there(off, {key: getattr(books, key) for key in LEFT}, *LEFT)

    def test_once_it_is_locked_again_after_a_trip(self, off: _Tester) -> None:
        off.stand(**self.STOOD)
        test = a_run(off.link, calibration=off.calibration, **LEFT)
        test.lock_the_grid_after(None)
        assert off.true()["ug1"] < -20.0
        _is_there(off, {"ug1": test.stands.ug1}, "ug1")

    def test_a_grid_that_reads_off_is_locked_by_one_command(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The reading that is waited for is that of a grid told so, not the
        lock itself: or it never comes, and the command goes out again and
        again."""
        tester = _Tester(off=True)
        with virtual_timebase(tester.session):
            tester.open()
            for lock in (lambda: self._told_to("lm19.health_tester._ramp_ug1_to_op", monkeypatch,
                                               lambda: _health(tester)),
                         lambda: a_run(tester.link, calibration=tester.calibration,
                                       **LEFT).lock_the_grid_after(None)):
                tester.stand(**self.STOOD)
                tester.link.stood.clear()
                lock()
                assert tester.link.left_at("Ug1") == [
                    round(TOLD["Ug1"] * encode_ug1(AppConfig().ug1_after_stop))]

    def test_the_current_of_a_heater_told_by_it(
            self, by_current: _Tester, monkeypatch: pytest.MonkeyPatch) -> None:
        _run, by_voltage, asked, *_more = self._told_to(
            "lm19.health_emission._bring_the_heater", monkeypatch,
            lambda: _health(by_current, HEATED_BY_CURRENT, op=OP_BY_CURRENT))
        assert (by_voltage, asked) == (False, OP_BY_CURRENT["ih"])


OP_BY_CURRENT = {"ua": 90.0, "ug1": -1.5, "ug2": 0.0, "uh": 0.0, "ih": 0.3}


@pytest.fixture
def by_current() -> Iterator[_Tester]:
    """... with a tube in it that is heated by its current."""
    tester = _Tester(off=True, tube=HEATED_BY_CURRENT)
    with virtual_timebase(tester.session):
        tester.open()
        tester.warm_up(0.0, OP_BY_CURRENT["ih"])
        yield tester


class TestTheEmissionIsReadAtTheHeaterItIsAskedAt:
    """... at the full one and at a share of it."""

    @staticmethod
    def _heaters(points: List[Dict], key: str) -> List[float]:
        return [point[key] for point in points if point["step"].startswith("emission_")]

    def test_by_the_voltage(self, off: _Tester) -> None:
        off.warm_up()
        share = AppConfig().health_emission_uh_ratio
        assert self._heaters(_health(off), "uh") == pytest.approx([UH_V, share * UH_V], abs=STEP["uh"])

    def test_by_the_current(self, by_current: _Tester) -> None:
        share, ih = AppConfig().health_emission_uh_ratio, OP_BY_CURRENT["ih"]
        points = _health(by_current, HEATED_BY_CURRENT, op=OP_BY_CURRENT)
        assert self._heaters(points, "ih") == pytest.approx([ih, share * ih], abs=STEP["ih"])


class TestTheSecondAnode:

    @pytest.fixture
    def double(self) -> Iterator[_Tester]:
        tester = _Tester(off=True, tube=DOUBLE_TRIODE)
        with virtual_timebase(tester.session):
            tester.open()
            tester.warm_up()
            yield tester

    @staticmethod
    def _is_measured(tester: _Tester, points: List[Dict]) -> None:
        assert tester.link.get_param(PARAM_AN, real=False) == 2
        assert points and all(point["ia"] > 0.0 for point in points)

    def test_by_a_scan(self, double: _Tester) -> None:
        self._is_measured(double, _scan(double, TRIODE_UA, TRIODE_UG1, 0.0, is_triode=True, an=2))

    def test_by_a_health_test_which_tells_the_panel_of_it(self, double: _Tester) -> None:
        told: List[Dict] = []
        self._is_measured(double, _health(double, DOUBLE_TRIODE, told, op={"ua": 180.0}, an=2))
        anode, = [event for event in told if event["event"] == HEALTH_EVENT_ANODE_SYNC]
        assert (anode["confirmed"], anode["requested_an"], anode["actual_an"]) == (True, 2, 2)


# ── the tab of hands ──────────────────────────────────────────────────────────

ASKED = {"ua": 230.0, "ug1": -9.0, "ug2": 210.0, "uh": 6.0, "ih": 0.65}
BESIDE = 0.95

# a tube with everything on it, heated by its voltage
AT_WORK = {key: value for key, value in ASKED.items() if key != "ih"}


@pytest.fixture
def manual(qapp: QApplication, off: _Tester, monkeypatch: pytest.MonkeyPatch) -> Iterator[ManualTab]:
    """... which asks nothing and complains of nothing."""
    asked = MagicMock()
    monkeypatch.setattr(manual_tab_module, "QMessageBox", asked)
    tab = ManualTab(
        get_client=lambda: off.link, get_app_config=AppConfig,
        get_calibration=lambda: off.calibration, get_write_locked=lambda: False,
        on_add_to_main_plot=lambda points: None, get_current_lamp=lambda: None, get_hw_busy=lambda: None)
    for name, value in ASKED.items():
        getattr(tab, f"{name}_spin").setValue(value)
    yield tab
    assert asked.mock_calls == []


class TestManual:

    @pytest.mark.parametrize("name", VOLTAGES)
    def test_a_field_stands_on_its_output(self, manual: ManualTab, off: _Tester, name: str) -> None:
        getattr(manual, f"_set_{name}")()
        _stands(off, **{name: ASKED[name]})

    @pytest.mark.parametrize("by_current", [False, True])
    def test_all_of_them_at_once(self, manual: ManualTab, off: _Tester, by_current: bool) -> None:
        heater = {"ih": ASKED["ih"]} if by_current else {"uh": ASKED["uh"]}
        # warm already, and not quite where it is asked
        beside = {key: BESIDE * value for key, value in heater.items()}
        off.warm_up(uh=beside.get("uh", 0.0), ih=beside.get("ih", 0.0))
        manual.heater_ih_radio.setChecked(by_current)
        manual._apply_all()
        _stands(off, ua=ASKED["ua"], ug1=ASKED["ug1"], ug2=ASKED["ug2"], **heater)

    def test_what_stands_is_what_it_reads_takes_and_draws(
            self, manual: ManualTab, off: _Tester) -> None:
        off.stand(**AT_WORK)
        # by the button, into the fields: what is set, and of the heater that
        # is its voltage (a current is what that gives)
        for name in VOLTAGES:
            getattr(manual, f"{name}_spin").setValue(0.0)
        manual._read_all()
        _is_there(off, {name: getattr(manual, f"{name}_spin").value() for name in AT_WORK}, *AT_WORK)
        assert manual.ih_spin.value() == 0.0
        # as a point
        manual._take_point()
        _is_there(off, manual.manual_points[-1], *VOLTAGES, *CURRENTS)
        # on the chart
        manual.update_live_params(_polled(off))
        _is_there(off, {"ia": manual.chart.ia.data[-1], "ig2": manual.chart.ig2.data[-1]}, *CURRENTS)


# ── the Calibration tab ───────────────────────────────────────────────────────

# How the figures of a channel are written: the unit, the digits after the point.
WRITTEN = {"ua": ("V", 1), "ug1": ("V", 2), "ug2": ("V", 1), "uh": ("V", 2), "ih": ("A", 3),
           "ia": ("mA", 2), "ig2": ("mA", 2)}


def _written(text: str) -> List[Tuple[float, str, int]]:
    """The figures of a text that have a unit: value, unit, digits."""
    return [(float(figure), unit, len(figure.partition(".")[2]))
            for figure, unit in re.findall(r"(-?\d+\.\d+) (V|mA|A)\b", text)]


class TestTheCalibrationTab:

    @pytest.fixture
    def tab(self, qapp: QApplication, off: _Tester,
            monkeypatch: pytest.MonkeyPatch) -> Iterator[CalibrationTab]:
        """... which complains of nothing."""
        told = MagicMock()
        monkeypatch.setattr(calibration_tab_module, "QMessageBox", told)
        yield CalibrationTab(
            get_client=lambda: off.link, get_calibration=lambda: off.calibration,
            app_config=AppConfig(),
            get_write_locked=lambda: False, get_hw_busy=lambda: None)
        assert told.mock_calls == []

    @staticmethod
    def _select(tab: CalibrationTab, off: _Tester, channel: str) -> None:
        """The row of its reading; of the anode current - that of the range it is on."""
        if channel == CHANNEL_IA:
            channel = IA_RANGE_CHANNEL[off.link.get_snapshot().ia_range]
        tab.coeff_table.setCurrentCell(
            calibration_tab_module._CHANNEL_ROWS.index((channel, CAL_READ)), 0)

    @pytest.mark.parametrize("name", VOLTAGES)
    def test_a_value_to_try_stands_on_its_output(
            self, tab: CalibrationTab, off: _Tester, name: str) -> None:
        self._select(tab, off, name)
        assert tab.test_unit_label.text() == WRITTEN[name][0]
        tab.test_spin.setValue(abs(ASKED[name]))
        tab.test_set_btn.click()
        _stands(off, **{name: ASKED[name]})
        # ... and as the tester itself would have it
        tab.test_raw_btn.click()
        _stands(off, **{name: ASKED[name] * TOLD[name.capitalize()]})

    @pytest.mark.parametrize("name", ["uh", "ih"])
    def test_a_heater_is_told_by_one_channel(
            self, tab: CalibrationTab, off: _Tester, name: str) -> None:
        other = "ih" if name == "uh" else "uh"
        off.stand(**{other: ASKED[other]})
        self._select(tab, off, name)
        tab.test_spin.setValue(ASKED[name])
        tab.test_set_btn.click()
        assert off.link.get_param(other.capitalize(), real=False) == 0
        _stands(off, **{name: ASKED[name]})

    def test_its_table_shows_what_stands(self, tab: CalibrationTab, off: _Tester) -> None:
        off.stand(**AT_WORK)
        tab.update_live_params(live_reading(off.link))
        shown = {}
        for row, channel in enumerate(ALL_READ_CHANNELS):
            unit, digits = WRITTEN[channel]
            assert tab.live_table.item(row, 0).text() == f"{channel.upper()} ({unit})"
            (figure, *written), = _written(tab.live_table.item(row, 2).text())
            assert tuple(written) == (unit, digits), channel
            shown[channel] = figure
        _is_there(off, shown, *VOLTAGES, *CURRENTS)

    @pytest.mark.parametrize("channel", ALL_READ_CHANNELS)
    def test_coefficients_are_tried_on_the_readings_of_their_channel(
            self, tab: CalibrationTab, off: _Tester, channel: str) -> None:
        off.stand(**AT_WORK)
        self._select(tab, off, channel)
        tab.update_live_params(live_reading(off.link))
        (figure, *written), = _written(tab.preview_label.text())
        assert tuple(written) == WRITTEN[channel]
        _is_there(off, {channel: figure}, channel)


# ── the heater ────────────────────────────────────────────────────────────────

WARM = 0.8          # of what is asked


class TestTheHeater:

    @pytest.mark.parametrize("uh, ih", [(UH_V, 0.0), (0.0, IH_A)])
    def test_a_preheat_brings_it_where_it_is_asked(self, off: _Tester, uh: float, ih: float) -> None:
        told: List[Tuple[float, float]] = []
        worker = PreheatWorker(off.link, uh, ih, warmup_s=30, calibration=off.calibration)
        worker.progress.connect(lambda now_uh, now_ih, _left: told.append((now_uh, now_ih)))
        worker._execute()
        _stands(off, **({"uh": uh} if uh else {"ih": ih}))
        there = off.true()
        # (whichever of the two it is heated by)
        assert told[-1] == (pytest.approx(there["uh"], abs=STEP["uh"]),
                            pytest.approx(there["ih"], abs=STEP["ih"]))

    @pytest.mark.parametrize("uh, ih", [(UH_V, 0.0), (0.0, IH_A)])
    def test_the_way_up_starts_from_where_it_is(self, off: _Tester, uh: float, ih: float) -> None:
        """Lower, and a warm cathode is cooled first; higher, and there is no
        way: it is told the whole at once."""
        off.warm_up(WARM * uh, WARM * ih)
        off.settle()
        off.link.stood.clear()
        off.warm_up(uh, ih)
        key, decode, asked = ("uh", decode_uh, uh) if uh else ("ih", decode_ih, ih)
        levels = [decode(raw) for raw in off.link.left_at(key.capitalize()) if raw]
        step = (asked - WARM * asked) / len(levels)
        assert len(levels) > 2
        # (read, worked out and told again: a step of the wire each way)
        assert levels[0] == pytest.approx(WARM * asked + step, abs=2 * STEP[key])
        assert levels[-1] == pytest.approx(asked, abs=STEP[key])

    @pytest.mark.parametrize("uh, ih, near", [
        (UH_V, 0.0, COMES_WITHIN[PARAM_UH]), (0.0, IH_A, COMES_WITHIN[PARAM_IH])])
    def test_after_a_trip_it_is_waited_for_till_it_is_there(
            self, off: _Tester, uh: float, ih: float, near: float) -> None:
        told: List[Dict] = []
        _restore_heater_and_wait(off.link, _scan_settings(off, uh=uh, ih=ih), told.append, None)
        key = "uh" if uh else "ih"
        assert off.true()[key] == pytest.approx(uh or ih, abs=near + STEP[key])
        # what is told of it on the way is what the tube has, a look before
        # that: its supply goes by a third of a volt between two of them
        on_the_way = [one[key] for one in told]
        assert on_the_way == sorted(on_the_way) and on_the_way[-1] < (uh or ih)

    @pytest.mark.parametrize("uh, ih", [(UH_V, 0.0), (0.0, IH_A)])
    def test_while_the_tube_of_a_scan_warms_up_it_is_seen_at_its_level(
            self, off: _Tester, uh: float, ih: float) -> None:
        """By the figures of the tester itself it stood off it, and every scan
        from cold would end with "the heater does not hold"."""
        told: List[Dict] = []
        run_scan(off.link, _scan_settings(off, uh=uh, ih=ih, warmup_s=5.0), progress=told.append)
        looks = [one for one in told if one.get("remaining_s")]
        key = "uh" if uh else "ih"
        assert len(looks) >= 4
        assert looks[-1][key] == pytest.approx(uh or ih, abs=2 * STEP[key])

    @pytest.mark.parametrize("by_voltage, key", [(True, "uh"), (False, "ih")])
    def test_its_level_is_read_as_it_is(self, off: _Tester, by_voltage: bool, key: str) -> None:
        off.warm_up()
        off.settle()
        _is_there(off, {key: read_heater_level(off.link, by_voltage, off.calibration)}, key)

    @pytest.mark.parametrize("field, value, key", [
        ("_on_uh_changed", UH_V, "uh"), ("_on_ih_changed", IH_A, "ih")])
    def test_a_field_of_the_window_stands_on_it(
            self, window: Any, off: _Tester, field: str, value: float, key: str) -> None:
        window.conn_mgr._client = off.link
        window.calibration = off.calibration
        try:
            getattr(window, field)(value)
            _stands(off, **{key: value})
        finally:
            window.conn_mgr._client = None

    def test_the_window_watches_it_as_it_is(self, window: Any, off: _Tester) -> None:
        off.warm_up()
        off.settle()
        window.calibration = off.calibration
        window._watch_the_heater = MagicMock()
        window._update_live_params(_polled(off))
        uh, ih = window._watch_the_heater.call_args.args
        _is_there(off, {"uh": uh, "ih": ih}, "uh", "ih")
