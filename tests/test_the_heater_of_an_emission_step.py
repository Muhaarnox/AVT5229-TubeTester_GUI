"""The heater on its way to a step of the emission test.

It takes seconds, with the voltages on the tube. The run waited for it by the
clock and looked at nothing meanwhile: a stop was not heard, the window took
the heater off and said "the heater is off" - and three seconds later the test
gave it back. A tube of a series string whose heater had lost its contact was
waited for two minutes under 230 V.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import pytest

from app.main_window import MainWindow
from app.workers import HealthWorker
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.health import EMISSION_MODE_SINGLE, EMISSION_MODE_SWEEP
from lm19.health_emission import EmissionOutcome, _run_emission
from lm19.health_events import HEALTH_EVENT_HEATER_NOT_BACK, HEALTH_EVENT_UH80_STABILIZING
from lm19.protocol import ERR_OVERIH
from lm19.scan.exceptions import GridNotHeldError, HeaterNotHeldError
from lm19.safe_reset import NotConfirmed
from lm19.simulator.faults import COMM_FAULT_SILENCE, UNTIL_CLEARED, FaultInjection
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SpecimenSpec
from lm19.scan import protection
from tests._at_the_window import stands
from tests._health_rig import a_run, set_to
from tests._sim_rig import quick_link, wait_for

# by voltage, 6.3 V and 12.6; by current
BY_VOLTAGE, BY_TWELVE, BY_CURRENT = "EL84", "ECC83", "PCC84"
TUBES = [BY_VOLTAGE, BY_TWELVE, BY_CURRENT]
# How soon a run ends that has something to end for: a look is due three
# times a second, and the heater is told once more.
SOON_S = 1.0


class _Run:
    """The emission test alone, on a tube at its point, and what the tester
    was told of its heater."""

    def __init__(self, tube: str) -> None:
        self.lamp = find_lamp(load_lamps(), tube)
        self.session = SimulatorSession()
        self.session.set_noise(False)
        self.session.insert(tube, SpecimenSpec("the tube"))
        self.told: List[Tuple[float, str, int]] = []
        self.looks: List[Dict] = []
        self.not_back: List[Dict] = []
        self.settled = False
        self.by_voltage = self.lamp.uh > 0
        self.channel = "Uh" if self.by_voltage else "Ih"
        self.whole = round(self.lamp.uh * 10) if self.by_voltage else round(self.lamp.ih * 100)

    def open(self) -> None:
        self.link = quick_link(self.session)
        for name, value in ((self.channel, self.whole), ("Ug1", round(-self.lamp.ug1 * 100)),
                            ("Ua", round(self.lamp.ua)), ("Ug2", round(self.lamp.ug2))):
            self.link.set_param(name, value)
        self.now_s = 0.0
        self.session.device.advance(90.0)
        tell = self.link.set_param

        def told(name: str, value: int, delay: Optional[float] = None) -> None:
            self.told.append((self._clock(), name, value))
            tell(name, value, delay)

        self.link.set_param = told      # type: ignore[method-assign]

    def _clock(self) -> float:
        import time
        return time.monotonic()

    def heater(self) -> List[int]:
        return [value for _at, name, value in self.told if name == self.channel]

    def go(self, mode: str = EMISSION_MODE_SINGLE, stop: Optional[Callable[[], bool]] = None,
           goes_off: Optional[Callable[[], bool]] = None,
           on_the_way: Optional[Callable[[], None]] = None,
           as_it_settles: Optional[Callable[[], None]] = None,
           calibration: Optional[CalibrationData] = None, found: Optional[Tuple[bool, float]] = None) -> EmissionOutcome:
        """... *on_the_way*: at the first look at a heater that is going down;
        *as_it_settles*: a while after it has come there; *found* - the heater
        the test began on: by its voltage or not, and that."""
        self.points: List[Dict] = []
        lamp = self.lamp

        def said(event: Dict) -> None:
            if event["event"] == HEALTH_EVENT_HEATER_NOT_BACK:
                self.not_back.append(event)
            if event["event"] == HEALTH_EVENT_UH80_STABILIZING:
                self.looks.append(event)
                if event["elapsed_s"] >= 2 and as_it_settles is not None and not self.settled:
                    self.settled, self.began = True, self._clock()
                    as_it_settles()
                if len(self.looks) == 2 and on_the_way is not None:
                    self.began = self._clock()
                    on_the_way()

        test = a_run(self.link, lamp, ua=lamp.ua, ug1=lamp.ug1, ug2=lamp.ug2, told_ug1=lamp.ug1,
                     calibration=calibration, points=self.points, progress=said, stop=stop)
        test.stands.heater = found
        return _run_emission(test, set_to(lamp, lamp.ua, lamp.ug1, lamp.ug2, emission={"mode": mode}),
                             lamp.warmup_s, heater_goes_off=goes_off)


@pytest.fixture
def run() -> Iterator[Callable[[str], _Run]]:
    opened: List[Any] = []

    def make(tube: str) -> _Run:
        made = _Run(tube)
        clock = virtual_timebase(made.session)
        clock.__enter__()
        opened.append(clock)
        made.open()
        return made

    yield make
    for clock in reversed(opened):
        clock.__exit__(None, None, None)


class TestAHeaterKeptByHand:
    """At nine tenths of its own: the test measures the tube at the whole one."""

    def test_is_left_as_it_was_found(self, run: Callable[[str], _Run]) -> None:
        """... of a tube heated by the current, as of one heated by the voltage."""
        test = run(BY_CURRENT)
        kept = round(0.9 * test.whole)
        test.link.set_param(test.channel, kept)
        test.go(found=(False, kept / 100.0))
        assert test.whole in test.heater()[1:] and test.heater()[-1] == kept

    @pytest.mark.parametrize("tube", TUBES)
    def test_by_the_other_of_its_two_figures_is_given_its_own(self, run: Callable[[str], _Run], tube: str) -> None:
        """Amperes are no volts: the heater of the card is the one to go back to."""
        test = run(tube)
        test.go(found=(not test.by_voltage, 0.3))
        assert test.heater()[-1] == test.whole


class TestAStopOnTheWay:

    @pytest.mark.parametrize("tube", TUBES)
    def test_is_heard_and_the_tube_has_its_whole_heater_again(self, run: Callable[[str], _Run], tube: str) -> None:
        test = run(tube)
        asked: List[bool] = []
        with pytest.raises(RuntimeError, match="stopped"):
            test.go(stop=lambda: bool(asked), on_the_way=lambda: asked.append(True))
        assert test._clock() - test.began < SOON_S
        lowered = test.heater()[-2]
        assert test.heater()[-1] == test.whole > lowered

    @pytest.mark.parametrize("tube", TUBES)
    def test_that_takes_the_heater_off_is_not_undone(self, run: Callable[[str], _Run], tube: str) -> None:
        test = run(tube)
        asked: List[bool] = []

        def off() -> None:
            asked.append(True)
            test.link.set_param(test.channel, 0)

        with pytest.raises(RuntimeError, match="stopped"):
            test.go(stop=lambda: bool(asked), goes_off=lambda: bool(asked), on_the_way=off)
        assert test.heater()[-1] == 0


class TestWhatGoesWrongOnTheWay:

    @pytest.mark.parametrize("tube", TUBES)
    def test_a_heater_that_has_lost_its_contact(self, run: Callable[[str], _Run], tube: str) -> None:
        test = run(tube)
        with pytest.raises(HeaterNotHeldError):
            test.go(on_the_way=lambda: test.session.set_faults(FaultInjection(heater_open=True)))
        assert test._clock() - test.began < 2 * SOON_S

    @pytest.mark.parametrize("tube", TUBES)
    def test_one_that_goes_while_the_current_settles(self, run: Callable[[str], _Run], tube: str) -> None:
        """The panel read 0.00 A for twenty seconds, two minutes on a slow
        cathode, with the whole voltage on the tube."""
        test = run(tube)
        with pytest.raises(HeaterNotHeldError):
            test.go(as_it_settles=lambda: test.session.set_faults(FaultInjection(heater_open=True)))
        assert test._clock() - test.began < 3 * SOON_S

    @pytest.mark.parametrize("tube", TUBES)
    @pytest.mark.parametrize("mode", [EMISSION_MODE_SINGLE, EMISSION_MODE_SWEEP])
    def test_on_a_line_that_loses_its_answers_the_heater_goes_back_up(
            self, run: Callable[[str], _Run], tube: str, mode: str) -> None:
        """A question went before the command, and with no answer to it the
        command did not go at all: a tube of 12.6 V was left on 10.1."""
        test = run(tube)
        with pytest.raises(ValueError):
            test.go(mode, as_it_settles=lambda: test.session.set_faults(
                FaultInjection(comm_fault=COMM_FAULT_SILENCE, comm_remaining=UNTIL_CLEARED)))
        assert test.session.device._setpoint[test.channel] == test.whole
        # ... and the user hears that nobody has confirmed it
        assert [(event["channel"], type(event["failure"])) for event in test.not_back] == [
            (test.channel, NotConfirmed)]

    def test_one_that_is_confirmed_is_nothing_to_tell(self, run: Callable[[str], _Run]) -> None:
        test = run(BY_VOLTAGE)
        test.go()
        assert test.not_back == [] and test.heater()[-1] == test.whole

    def test_a_protection_that_trips(self, run: Callable[[str], _Run]) -> None:
        test = run(BY_TWELVE)
        tester = test.session.device
        with pytest.raises(RuntimeError, match="OC:Ih"):
            test.go(on_the_way=lambda: tester.trip_from(tester.time_s, ERR_OVERIH))
        assert test._clock() - test.began < SOON_S
        # nor is a heater that has tripped it put on again, over its error
        assert test.heater()[-1] < test.whole and tester._setpoint[test.channel] == 0

    def test_a_grid_that_lets_go(self, run: Callable[[str], _Run]) -> None:
        test = run(BY_TWELVE)
        with pytest.raises(GridNotHeldError):
            test.go(on_the_way=lambda: test.session.set_faults(FaultInjection(grid_held_at_v=0.0)))
        off = min(at for at, name, value in test.told if name == "Ua" and value == 0)
        assert off - test.began < SOON_S

    def test_a_heater_that_comes_no_nearer_is_read_where_it_stands(
            self, run: Callable[[str], _Run], monkeypatch: pytest.MonkeyPatch,
            caplog: pytest.LogCaptureFixture) -> None:
        """A correction of what is read that nobody made for what is told.
        That it stands is seen by its readings, not by the longest a heater
        may take."""
        monkeypatch.setattr(protection, "_HEATER_COMES_WITHIN_S", 10_000.0)
        test = run(BY_VOLTAGE)
        began = test._clock()
        corrected = CalibrationData()
        corrected.set_channel("uh", "read", gain=1.0, offset=0.2)
        result = test.go(calibration=corrected)
        assert result.uh80 == pytest.approx(0.8 * test.lamp.uh + 0.2, abs=0.05)
        assert test._clock() - began < 200.0
        assert "The heater was told 5.04 V and stands at" in caplog.text
        assert test.heater()[-1] == test.whole


class TestWhatIsKeptOfAStep:

    @pytest.mark.parametrize("tube", [BY_VOLTAGE, BY_TWELVE, *sorted(
        lamp.tube_type for lamp in load_lamps() if lamp.heated_by_current)])
    def test_is_the_heater_its_current_was_read_on(self, run: Callable[[str], _Run], tube: str) -> None:
        """"Nearly there" was written down, and the current read a second later:
        the reserve of a PCC84 came out three points short. And a heater fed by
        its current was taken for one that stands while it was on its way."""
        test = run(tube)
        found = test.go(EMISSION_MODE_SWEEP)
        key, step = ("uh", 0.1) if test.by_voltage else ("ih", 0.01)
        whole = test.lamp.uh if test.by_voltage else test.lamp.ih
        read = [point[key] for point in test.points]
        assert len(found.curve) == len(read) >= 5
        assert [point["uh"] for point in found.curve[1:]] == read[1:]
        assert read == pytest.approx([whole * point["ratio"] for point in found.curve], abs=1.5 * step)


class TestTheTestOfTheWindow:
    """From the button: the reset that follows a stop takes the heater off,
    and it stays off."""

    @pytest.fixture
    def in_the_step(self, window: MainWindow, tester: SimulatorSession, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
        """A quick test with its heater lowered, at the pace of the tester."""
        tab = window.health_tab
        tab.tube_combo.setCurrentText(BY_VOLTAGE)
        tab.run.auto_preheat_cb.setChecked(False)
        tab.plan.emission_enabled.setChecked(True)
        tab.plan.hold.setChecked(False)         # (three minutes by the clock of the wall)
        tab.run.quick_btn.click()
        wait_for(lambda: 0 < stands(tester)["Uh"] < 63, 20.0)
        assert tab.run.worker is not None and tab.run.worker.isRunning()
        return window

    @pytest.mark.parametrize("button, stays", [("stop_all_btn", 0), ("stop_btn", 63), ("the emergency stop", 0)])
    def test_the_heater_is_where_the_stop_says(
            self, in_the_step: MainWindow, tester: SimulatorSession, told: List[tuple], button: str, stays: int) -> None:
        window = in_the_step
        lowered, clicked_at = stands(tester)["Uh"], tester.device.time_s
        if button == "the emergency stop":
            window.reset_all_btn.click()
        else:
            getattr(window.health_tab.run, button).click()
        wait_for(lambda: not window._a_run_still_writes() and window._hw_busy_reason() is None
                 and not window._second_pass_timer.isActive(), 20.0)
        assert (stands(tester)["Ua"], stands(tester)["Ug2"]) == (0, 0)
        assert stands(tester)["Uh"] == stays
        # ... nor is it put back on the way there
        since = [moment.uh for moment in tester.device.journal if moment.at_s >= clicked_at]
        assert since and max(since) <= max(lowered, stays)


def test_the_worker_hands_the_word_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """``cleanup`` stops a worker once more, and says nothing of the heater."""
    handed: Dict[str, Any] = {}
    monkeypatch.setattr("app.workers.run_health_test", lambda **asked: handed.update(asked))
    worker = HealthWorker(None, None, AppConfig(), CalibrationData(), "L1", "", "", None, True, None, 0)
    worker.leaves_the_outputs = True
    worker._execute()
    assert (handed["stop"](), handed["heater_goes_off"]()) == (False, False)
    worker.stop(heater_goes_off=True)
    worker.stop()
    assert (handed["stop"](), handed["heater_goes_off"]()) == (True, True)
