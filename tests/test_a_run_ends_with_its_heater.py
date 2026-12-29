"""A scan and S/R/K end with the heater of their tube, and say so.

A contact of a heater pin that burns lets 4.4 V of 6.3 through. Nothing of the
tester calls that an error, and half a volt was all a run asked for: every curve
of the scan came out "complete", with 24 mA where the tube gives 31 to 52, and
S/R/K read "S 0.00". And a heater that went altogether ended a scan whose curves
said that the user had stopped them.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterator, List, Optional
from unittest.mock import MagicMock

import pytest

from app.report import _stop_lines
from app.main_window import MainWindow
from app.scan_controller import ScanController
from app.srk_widget import SrkController, SrkWorker
from app.trip_words import names_of_the_error
from app.workers import PreheatWorker, told_to_the_user
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.protocol import (
    ERR_OVERIA, ERR_OVERIH, PARAM_ERRORS, PARAM_IH, PARAM_UA, PARAM_UG2, PARAM_UH, BadReply, LM19Serial,
    WireTaken,
)
from lm19.scan.events import (
    ASKS_ABOUT_A_TRIP,
    COMM_ABORT,
    COMM_RETRY,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_HEATER_LOST,
    CURVE_STATUS_USER_STOP,
    SCAN_EVENT_HEATER_LOST,
    SCAN_EVENT_HEATER_RESTORING,
    SCAN_EVENT_SUMMARY,
    ScanQuestion,
)
from lm19.scan.exceptions import HeaterNotHeldError
from lm19.scan.protection import _setpoint_held, with_the_heater_it_finds
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.faults import FaultInjection
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from tests._card_tube import CardTube
from tests._sim_rig import quick_link, scan_settings, warm_up

UH_V = 6.3
# a tube heated by its current: the card says a current and no voltage
CURRENT_TUBE, IH_A = "PCC84", 0.3
SAGS = FaultInjection(heater_sag=0.7)


class _Bench:
    """An EL84, warm, in a tester on simulated time that notes what it is told."""

    def __init__(self, session: SimulatorSession, clock: Any) -> None:
        self.session, self.clock = session, clock
        self.link = quick_link(session)
        self.told: List[tuple] = []
        send = self.link.set_param

        def noted(name: str, value: int) -> None:
            self.told.append((name, value))
            send(name, value)

        self.link.set_param = noted             # type: ignore[method-assign]

    def sags(self, share: float = SAGS.heater_sag) -> None:
        """... and its supply has gone down to there."""
        self.session.set_faults(FaultInjection(heater_sag=share))
        self.session.device.advance(15.0)

    def fed(self) -> List[tuple]:
        """The voltages put on the tube."""
        return [(name, value) for name, value in self.told if name in (PARAM_UA, PARAM_UG2) and value]


class _FromElsewhere(CardTube):
    """A tube heated by another source: nothing is connected to the terminals
    of the tester."""

    def heater_current(self, uh: float) -> float:
        return 0.0

    def currents(self, **stands: Any) -> tuple:
        return super().currents(**{**stands, "uh": self._card.uh})


@pytest.fixture
def bench() -> Iterator[_Bench]:
    session = SimulatorSession()
    session.insert("EL84")
    with virtual_timebase(session) as clock:
        made = _Bench(session, clock)
        warm_up(session, UH_V)
        yield made


def _scan(**more: Any) -> ScanSettings:
    """Three curves of three points of a triode-connected EL84."""
    asked = dict(ua=ScanRange(100.0, 200.0, 50.0), ug1=ScanRange(-12.0, -8.0, 2.0),
                 is_triode=False, ug2_track_ua=True, uh=UH_V, ih=0.0)
    return scan_settings(**{**asked, **more})


def _run(bench: _Bench, settings: ScanSettings,
         at_point: Optional[Callable[[int], None]] = None) -> tuple:
    """The points of a scan and everything it told; *at_point* is called with
    the count of its points as each of them comes."""
    told: List[Dict] = []

    def hears(said: Dict) -> None:
        told.append(said)
        if "event" not in said and at_point is not None:
            at_point(sum("event" not in one for one in told))

    return run_scan(bench.link, settings, progress=hears), told


class TestAScan:

    def test_goes_on_with_a_heater_that_holds(self, bench: _Bench) -> None:
        points, told = _run(bench, _scan())
        assert len(points) == 9
        assert {curve["status"] for curve in told[-1]["curves"]} == {CURVE_STATUS_COMPLETED}
        assert told[-1]["ended_by"] is None

    def test_does_not_begin_on_one_that_sags(self, bench: _Bench) -> None:
        """... with nothing on the tube yet."""
        bench.sags()
        with pytest.raises(HeaterNotHeldError) as ended:
            run_scan(bench.link, _scan())
        assert (ended.value.told, ended.value.reads) == (UH_V, pytest.approx(4.4, abs=0.05))
        assert bench.fed() == []

    @pytest.mark.parametrize("fault", [SAGS, FaultInjection(heater_sag=0.0), FaultInjection(heater_open=True)],
                             ids=["sags", "goes out", "draws nothing"])
    def test_ends_as_it_goes_and_keeps_what_it_had(self, bench: _Bench, fault: FaultInjection) -> None:
        def as_the_fourth_point_comes(count: int) -> None:
            if count == 4:
                bench.session.set_faults(fault)

        points, told = _run(bench, _scan(), as_the_fourth_point_comes)
        summary = told[-1]
        assert summary["event"] == SCAN_EVENT_SUMMARY
        # what is read while the supply falls by 0.65 V a second is still the
        # tube: a point or two more, and none of a tube gone cold
        assert 4 <= len(points) <= 6
        assert min(point["uh"] for point in points) >= 0.95 * UH_V - 0.05
        assert summary["ended_by"].told == UH_V
        ended = [curve["status"] for curve in summary["curves"]]
        assert ended[0] == CURVE_STATUS_COMPLETED and ended[-1] == CURVE_STATUS_HEATER_LOST
        assert CURVE_STATUS_USER_STOP not in ended
        assert [one["event"] for one in told if one.get("event") == SCAN_EVENT_HEATER_LOST] == [
            SCAN_EVENT_HEATER_LOST]

    def test_puts_nothing_on_over_one_a_trip_took_and_did_not_give_back(self, bench: _Bench) -> None:
        """A trip takes the heater off with the rest, and the scan brings it
        back before the next curve. What comes back is 4.4 V: a voltage on the
        anode would stand on a cathode gone cold."""
        def hears(said: Dict) -> None:
            told.append(said)
            if len(told) == 2:
                bench.session.raise_error(ERR_OVERIA)

        def answers(question: ScanQuestion) -> str:
            asked.append(question)
            bench.session.set_faults(SAGS)
            bench.session.turn_the_knob()
            bench.told.clear()
            return COMM_RETRY

        told: List[Dict] = []
        asked: List[ScanQuestion] = []
        run_scan(bench.link, _scan(), progress=hears, on_comm_error=answers)
        assert asked and bench.fed() == []
        assert isinstance(told[-1]["ended_by"], HeaterNotHeldError)

    def test_a_heater_that_trips_again_on_its_way_back_is_asked_about(self, bench: _Bench) -> None:
        """The run waited half a minute for a heater the tester had taken off,
        and ended with "the heater did not hold": no word of the protection,
        nor of the knob."""
        def hears(said: Dict) -> None:
            told.append(said)
            if len(told) == 2:
                bench.session.raise_error(ERR_OVERIA)

        def answers(question: ScanQuestion) -> str:
            asked.append(question)
            at.append(bench.clock.now)
            tester = bench.session.device
            while not tester.waits_for_the_knob:        # (it is still switching off)
                tester.advance(0.1)
            assert bench.session.turn_the_knob()
            if len(asked) > 1:
                return COMM_ABORT
            tester.trip_from(tester.time_s + 3.0, ERR_OVERIH)
            return COMM_RETRY

        told: List[Dict] = []
        asked: List[ScanQuestion] = []
        at: List[float] = []
        run_scan(bench.link, _scan(), progress=hears, on_comm_error=answers)
        assert [question.about for question in asked] == [ASKS_ABOUT_A_TRIP] * 2
        assert asked[1].failure.er & ERR_OVERIH
        assert at[1] - at[0] < 12.0
        assert told[-1]["ended_by"] is asked[1].failure

    @pytest.mark.parametrize("stood", [0.0, 5.5, UH_V])
    def test_says_which_heater_it_was_on(self, bench: _Bench, stood: float) -> None:
        """One without a warm-up of its own takes the heater it finds, or none:
        its record said 6.3 V of a tube measured cold."""
        warm_up(bench.session, stood)
        _points, told = _run(bench, _scan(uh=0.0, ug1=ScanRange(-8.0, -8.0, 1.0)))
        assert (told[-1]["uh"], told[-1]["ih"]) == (pytest.approx(stood), 0.0)

    def test_is_not_ended_by_a_step_of_its_reading(self, bench: _Bench) -> None:
        """0.2 V low, 3 %: a tube measured there is the same tube."""
        bench.sags(0.97)
        points, told = _run(bench, _scan())
        assert len(points) == 9 and told[-1]["ended_by"] is None

    def test_watches_a_heater_that_was_on_before_it(self, bench: _Bench) -> None:
        """A scan without a warm-up of its own, on a tube heated by hand."""
        bench.sags()
        with pytest.raises(HeaterNotHeldError) as ended:
            run_scan(bench.link, _scan(uh=0.0))
        assert ended.value.told == UH_V

    def test_watches_a_heater_fed_by_its_current(self, bench: _Bench) -> None:
        bench.session.insert(CURRENT_TUBE)
        warm_up(bench.session, 0.0, IH_A)
        settings = _scan(uh=0.0, ih=IH_A, is_triode=True, ug2_track_ua=False,
                         ua=ScanRange(50.0, 100.0, 50.0), ug1=ScanRange(-4.0, -2.0, 2.0))
        assert len(_run(bench, settings)[0]) == 4
        bench.sags()
        with pytest.raises(HeaterNotHeldError) as ended:
            run_scan(bench.link, settings)
        assert ended.value.told == IH_A and not ended.value.by_voltage

    def test_of_a_tube_heated_from_elsewhere_watches_none(self, bench: _Bench) -> None:
        """With the 12.6 V of the tube before on the terminals and nothing
        connected to them: the user was asked, and said so."""
        bench.session.device.insert(_FromElsewhere(find_lamp(load_lamps(), "EL84")))
        warm_up(bench.session, 12.6)
        points, told = _run(bench, _scan(uh=0.0))
        assert len(points) == 9 and told[-1]["ended_by"] is None
        assert max(point["ia"] for point in points) > 5.0

    def test_nor_does_one_wild_answer_make_it_the_heater_of_the_tester(
            self, bench: _Bench, monkeypatch: pytest.MonkeyPatch) -> None:
        """An answer has no checksum: a current read once on open terminals, and
        the run watched a heater nobody has connected, and ended over it."""
        bench.session.device.insert(_FromElsewhere(find_lamp(load_lamps(), "EL84")))
        warm_up(bench.session, 12.6)
        read, wild = bench.link.get_param, [76]

        def answers(name: str, real: bool = False) -> int:
            return wild.pop() if (name, real) == (PARAM_IH, True) and wild else read(name, real=real)

        monkeypatch.setattr(bench.link, "get_param", answers)
        settings = _scan(uh=0.0)
        assert with_the_heater_it_finds(bench.link, settings) is settings and not wild

    def test_waits_for_one_on_its_way(self, bench: _Bench) -> None:
        """Told its 6.3 V a moment ago, it gets there in ten seconds: the first
        curves were taken as it rose."""
        bench.link.set_param(PARAM_UH, 0)
        bench.session.device.advance(60.0)
        began = bench.clock.now
        points, told = _run(bench, _scan())
        assert len(points) == 9 and points[0]["uh"] == pytest.approx(UH_V, abs=0.15)
        on_the_way = [one["uh"] for one in told if one.get("event") == SCAN_EVENT_HEATER_RESTORING]
        assert on_the_way == sorted(on_the_way) and on_the_way[0] < 1.0
        assert 8.0 < bench.clock.now - began < 40.0

    def test_one_spoilt_answer_on_its_way_is_no_trip(
            self, bench: _Bench, monkeypatch: pytest.MonkeyPatch) -> None:
        """An answer has no checksum: the error register that says something
        once is asked again before a run is given up for it."""
        bench.link.set_param(PARAM_UH, 0)
        bench.session.device.advance(60.0)
        told: List[Dict] = []
        spoilt: List[str] = []
        says = bench.link.get_param

        def get_param(name: str, *how: Any, **more: Any) -> int:
            waits = bool(told) and told[-1].get("event") == SCAN_EVENT_HEATER_RESTORING
            if name == PARAM_ERRORS and waits and not spoilt:
                spoilt.append(name)
                return ERR_OVERIH
            return says(name, *how, **more)

        monkeypatch.setattr(bench.link, "get_param", get_param)
        points = run_scan(bench.link, _scan(), progress=told.append)
        assert spoilt and len(points) == 9

    def test_a_stop_ends_that_wait(self, bench: _Bench) -> None:
        bench.link.set_param(PARAM_UH, 0)
        bench.session.device.advance(60.0)
        began = bench.clock.now
        points = run_scan(bench.link, _scan(), stop=lambda: bench.clock.now > began + 3.0)
        assert points == [] and bench.clock.now - began < 6.0 and bench.fed() == []


class TestTheCurvesInAReport:

    def test_say_that_the_heater_went(self) -> None:
        said = [text for _kind, text in _stop_lines(
            {CURVE_STATUS_COMPLETED: 5, CURVE_STATUS_HEATER_LOST: 3, CURVE_STATUS_USER_STOP: 2}, t)]
        assert t("report.Scan_heater_lost", n=3) in said
        assert t("report.Scan_unfinished", n=2) in said


ZONE = {"ua_min": 200.0, "ua_max": 250.0, "ug1_min": -9.0, "ug1_max": -7.0, "ug2": 200.0}


def _measure(link: LM19Serial, **more: Any) -> tuple:
    """S/R/K of the zone as its thread measures them: the results and what it
    said instead of them."""
    settings = SrkController.build_settings(
        ZONE, AppConfig(), CalibrationData(), ug2_track=False, ug2_offset=0.0)
    worker = SrkWorker(link, settings, repeats=1, **more)
    results: List[Any] = []
    failures: List[str] = []
    worker.finished_result.connect(results.append)
    worker.failed.connect(failures.append)
    worker.run()
    return results, failures


class TestSRK:

    def test_is_measured_on_the_heater_that_stands(self, bench: _Bench, qapp: Any) -> None:
        """... which may have been set low by hand: compared with the 6.3 V of
        a field, a tube on its 5.6 V would be refused."""
        whole, _none = _measure(bench.link)
        warm_up(bench.session, 5.6)
        results, failures = _measure(bench.link)
        assert failures == [] and results[0][0]["s"] == pytest.approx(whole[0][0]["s"], rel=0.1)

    def test_says_that_it_sags(self, bench: _Bench, qapp: Any) -> None:
        """"S 0.00, R 333" were the figures of a tube on 4.4 V."""
        bench.sags()
        results, failures = _measure(bench.link)
        volts = t("common.V")
        assert results == [] and bench.fed() == []
        assert failures == [t("msg.Heater_not_held", told=f"6.30 {volts}", reads=f"4.40 {volts}")]

    @pytest.mark.parametrize("open_", [False, True], ids=["goes out", "draws nothing"])
    def test_ends_when_it_goes_at_a_corner(self, bench: _Bench, qapp: Any,
                                           monkeypatch: pytest.MonkeyPatch, open_: bool) -> None:
        from lm19 import srk

        read, readings = srk._read_measurement_point, []

        def and_then_it_goes(*args: Any, **more: Any) -> Dict:
            readings.append(1)
            if len(readings) == 3:
                bench.session.set_faults(FaultInjection(heater_sag=0.0 if not open_ else 1.0, heater_open=open_))
                bench.session.device.advance(15.0)
            return read(*args, **more)

        monkeypatch.setattr(srk, "_read_measurement_point", and_then_it_goes)
        results, failures = _measure(bench.link)
        assert results == [] and len(failures) == 1
        words = "msg.Heater_draws_nothing" if open_ else "msg.Heater_not_held"
        assert t(words, told="", reads="").split("\n")[-1] in failures[0]

    def test_asks_nothing_of_a_tube_without_one(self, bench: _Bench, qapp: Any) -> None:
        """Heated from elsewhere, or measured cold at the user's word."""
        tester = MagicMock(wraps=bench.link)
        bench.link.set_param(PARAM_UH, 0)
        bench.link.set_param(PARAM_IH, 0)
        bench.session.device.advance(60.0)
        results, failures = _measure(tester)
        assert failures == [] and len(results) == 1

    @pytest.mark.parametrize("open_", [False, True], ids=["went out", "draws nothing"])
    def test_one_that_failed_since_the_scan_is_no_heater_from_elsewhere(
            self, bench: _Bench, qapp: Any, open_: bool) -> None:
        """Between the scan and the S/R/K measured by itself after it the
        thread broke: the tube was taken for one that another source heats,
        stood under 240 V for forty seconds, and gave "not enough data"."""
        if open_:
            bench.session.set_faults(FaultInjection(heater_open=True))
        else:
            bench.link.set_param(PARAM_UH, 0)
        bench.session.device.advance(30.0)
        results, failures = _measure(bench.link, tester_heats=True)
        assert results == [] and bench.fed() == []
        words = "msg.Heater_draws_nothing" if open_ else "msg.Heater_not_held"
        assert t(words, told="", reads="").split("\n")[-1] in failures[0]

    def test_one_that_went_with_a_trip_is_told_as_a_trip(self, bench: _Bench, qapp: Any) -> None:
        """The protection takes everything off, the heater too: "it is to stand
        at 0.00 A and reads 0.00 A: look at its contacts" was said of it."""
        bench.session.raise_error(ERR_OVERIA)
        bench.session.device.advance(30.0)
        results, failures = _measure(bench.link, tester_heats=True)
        assert results == [] and bench.fed() == []
        assert names_of_the_error(ERR_OVERIA) in failures[0]
        assert t("msg.Heater_not_held", told="", reads="").split("\n")[-1] not in failures[0]

    def test_one_that_stands_is_measured_on_as_ever(self, bench: _Bench, qapp: Any) -> None:
        results, failures = _measure(bench.link, tester_heats=True)
        assert failures == [] and results[0][0]["s"] > 1.0

    @pytest.mark.parametrize("heats", [True, False])
    def test_its_controller_hands_that_on(self, monkeypatch: pytest.MonkeyPatch, heats: bool) -> None:
        made = MagicMock()
        monkeypatch.setattr("app.srk_widget.SrkWorker", made)
        SrkController().measure_after_scan(
            MagicMock(), dict(ZONE), AppConfig(), CalibrationData(), False, 0.0, 1,
            pending_points=[], pending_meta={}, tester_heats=heats)
        assert made.call_args.kwargs["tester_heats"] is heats

    @pytest.mark.parametrize("ih, heats", [(0.76, True), (0.0, False)])
    def test_the_scan_says_who_heated_the_tube(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch, ih: float, heats: bool) -> None:
        measured = MagicMock()
        monkeypatch.setattr(window.srk, "measure_after_scan", measured)
        monkeypatch.setattr(type(window.conn_mgr), "is_connected", True)
        window.srk_measure_separately.setChecked(True)
        window._on_scan_finished([
            {"ua": ua, "ug1": -8.0, "ug2": 200.0, "ia": 20.0 + ua / 50.0, "ig2": 2.0, "uh": 6.3, "ih": ih}
            for ua in (200.0, 250.0)])
        assert measured.call_args.kwargs["tester_heats"] is heats


class TestAPreheat:

    @staticmethod
    def _run(link: LM19Serial, uh: float = UH_V, ih: float = 0.0, **more: Any) -> List[str]:
        """What it says at its end: "warm", or why not."""
        worker = PreheatWorker(link, uh, ih, warmup_s=20, **more)
        said: List[str] = []
        worker.warmed.connect(lambda: said.append("warm"))
        worker.failed.connect(said.append)
        worker.run()
        return said

    def test_warms_a_tube_that_draws_its_current(self, bench: _Bench, qapp: Any) -> None:
        assert self._run(bench.link) == ["warm"]

    @pytest.mark.parametrize("by_voltage", [True, False])
    def test_over_a_broken_thread_is_not_complete(self, bench: _Bench, qapp: Any, by_voltage: bool) -> None:
        """It counted its seconds, and said "complete" at 0.000 A."""
        bench.session.set_faults(FaultInjection(heater_open=True))
        bench.link.set_param(PARAM_UH, 0)
        began = bench.clock.now
        said = self._run(bench.link, *((UH_V, 0.0) if by_voltage else (0.0, IH_A)))
        assert len(said) == 1 and said[0].split("\n")[-1] == t("msg.Preheat_draws_nothing", reads="").split("\n")[-1]
        assert re.search(rf"\d\.\d\d {t('common.V')}" if by_voltage else rf"0\.000 {t('common.A')}", said[0])
        assert bench.clock.now - began < 15.0       # (nobody waits for the whole of it)

    def test_one_wild_reading_does_not_end_it(self, bench: _Bench, qapp: Any,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
        """An answer has no checksum. (Of a tube that stands at its voltage:
        on the way up there is little current to miss.)"""
        real, spoiled, began = bench.link.get_param, [], bench.clock.now

        def get_param(name: str, real_: bool = False, **more: Any) -> int:
            value = real(name, more.get("real", real_))
            if name == PARAM_IH and not spoiled and bench.clock.now - began > 10.0:
                spoiled.append(value)
                return 0
            return value

        monkeypatch.setattr(bench.link, "get_param", get_param)
        assert self._run(bench.link) == ["warm"] and spoiled

    @pytest.mark.parametrize("off", [True, False])
    def test_the_controller_hands_that_on(self, monkeypatch: pytest.MonkeyPatch, off: bool) -> None:
        made = MagicMock()
        monkeypatch.setattr("app.scan_controller.PreheatWorker", made)
        ScanController(AppConfig()).start_preheat(MagicMock(), UH_V, 0.0, 20, voltages_off=off)
        assert made.call_args.kwargs["voltages_off"] is off

    @pytest.mark.parametrize("for_a_test, left", [(True, 0), (False, 200)])
    def test_for_a_test_begins_with_nothing_on_the_tube(
            self, bench: _Bench, qapp: Any, for_a_test: bool, left: int) -> None:
        """What the Manual tab had left stood through the whole warm-up of a
        cold cathode; the test takes it off at its beginning anyway. A preheat
        by its own button leaves the user what he put on."""
        for name, value in (("Ug1", 700), (PARAM_UA, 200), (PARAM_UG2, 200)):
            bench.link.set_param(name, value)
        bench.told.clear()
        assert self._run(bench.link, voltages_off=for_a_test) == ["warm"]
        assert bench.session.device._setpoint[PARAM_UA] == left == bench.session.device._setpoint[PARAM_UG2]
        first_heat = next(at for at, (name, value) in enumerate(bench.told) if name == PARAM_UH and value)
        assert all(at < first_heat for at, (name, _value) in enumerate(bench.told) if name == PARAM_UA)


@pytest.mark.parametrize("answers, stands", [
    ([63, 63], 63), ([63, 93, 63, 93], 63), ([63, BadReply("no answer", ""), 63], 63), ([1, 2, 3, 4], 0),
    ([BadReply("no answer", "")] * 12, 0), ([WireTaken()], 0)])
def test_what_stands_on_an_output_is_said_twice(answers: List[Any], stands: int) -> None:
    """By the rule the resets go by (``safe_reset.held``): there were two, and of
    63, 93, 63, 93 one said 63 and the other nothing. (A tester that does not
    say, or is not asked for a command that cannot wait, holds nothing known.)"""
    tester = MagicMock(ask_setpoint=MagicMock(side_effect=answers))
    assert _setpoint_held(tester, PARAM_UH) == stands


class TestTheWords:

    @pytest.mark.parametrize("failure, says", [
        (HeaterNotHeldError(6.3, 4.4, by_voltage=True), ("msg.Heater_not_held", "6.30", "4.40")),
        (HeaterNotHeldError(0.3, 0.1, by_voltage=False), ("msg.Heater_not_held", "0.30", "0.10")),
        (HeaterNotHeldError(6.3, 6.3, by_voltage=True, no_current=True), ("msg.Heater_draws_nothing", "6.30")),
    ])
    def test_name_what_was_told_and_what_is_read(self, failure: HeaterNotHeldError, says: tuple) -> None:
        text = told_to_the_user(failure)
        key, *figures = says
        assert all(figure in text for figure in figures)
        assert text.split("\n")[-1] == t(key, told="", reads="").split("\n")[-1]
