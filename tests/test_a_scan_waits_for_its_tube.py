"""A scan measures a warm tube, and waits until it is one.

"Enable preheat" told of a warm-up before the scan. The scan switched the
heater on and began its curves as soon as the voltage stood on it, ten seconds
later: a cathode that needs a minute or two gave less, and the first curves
came out too low, with nothing said.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import pytest

from app import main_window_connection, workers
from app.main_window import MainWindow
from app.scan_controller import ScanController
from i18n_setup import t
from lm19.calibration import CalibrationData, ChannelCal
from lm19.constants import IA_RANGE_20MA, IA_RANGE_200MA, SIMULATED_PORT
from lm19.protocol import ERR_OVERIH, PARAM_UA, PARAM_UG2, PARAM_UH, BadReply, Snapshot, encode_ug1
from lm19.safe_reset import ProtectionStands
from lm19.scan import protection
from lm19.scan.events import (
    ASKS_ABOUT_A_TRIP,
    ASKS_ABOUT_THE_LINK,
    COMM_ABORT,
    COMM_RETRY,
    SCAN_EVENT_HEATER_RESTORING,
    SCAN_EVENT_SUMMARY,
    ScanQuestion,
)
from lm19.scan.exceptions import HeaterNotHeldError, LinkSilentError
from lm19.scan.io import everything_read
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.faults import COMM_FAULT_NONE, COMM_FAULT_SILENCE, FaultInjection
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.warm_up import HeaterLevel, WarmUp
from tests._at_the_window import Questions, start_a_short_scan, told  # noqa: F401 (a fixture)
from tests._sim_rig import quick_link, scan_settings, time_passes, wait_for, warm_up, window_on_a_tester

UH_V = 6.3
# a tube heated by its current: the card says a current and no voltage
CURRENT_TUBE, IH_A = "PCC84", 0.3
WARMUP_S = 60.0
# how late a run sees the end of its wait: a look, and the way to its first command
LATE_S = 2.0


class _Bench:
    """A tester on simulated time with an EL84 in it, its heater off; when it is
    told what, and what a run tells, by the clock of the tester."""

    def __init__(self, session: SimulatorSession, clock: Any) -> None:
        self.session, self.clock = session, clock
        self.link = quick_link(session)
        self.commands: List[Tuple[float, str, int]] = []
        self.heard: List[Tuple[float, Dict]] = []
        send = self.link.set_param

        def noted(name: str, value: int) -> None:
            self.commands.append((clock.now, name, value))
            send(name, value)

        self.link.set_param = noted             # type: ignore[method-assign]

    def run(self, settings: ScanSettings, *, does: Callable[[Dict], None] = lambda _said: None,
            stop: Optional[Callable[[], bool]] = None,
            asks: Optional[Callable[[ScanQuestion], str]] = None) -> List[Dict]:
        """The points; *does* - what happens as the run tells something, *asks*
        - who answers its questions."""
        def hears(said: Dict) -> None:
            self.heard.append((self.clock.now, said))
            does(said)

        return run_scan(self.link, settings, progress=hears, stop=stop, on_comm_error=asks)

    @property
    def looks(self) -> List[Tuple[float, Dict]]:
        """What was told while the tube warmed up at the level of its heater."""
        return [(at, said) for at, said in self.heard if "remaining_s" in said]

    def fed(self) -> List[float]:
        """When a voltage was put on the tube."""
        return [at for at, name, value in self.commands if name in (PARAM_UA, PARAM_UG2) and value]

    def waited_s(self) -> float:
        """From the heater at its level to the first voltage."""
        return self.fed()[0] - self.looks[0][0]


@pytest.fixture
def bench() -> Iterator[_Bench]:
    session = SimulatorSession()
    session.insert("EL84")
    session.set_noise(False)
    # (a port opened anew is that of the same tester)
    with patch("lm19.simulator.session.session", session), virtual_timebase(session) as clock:
        yield _Bench(session, clock)


def _scan(**more: Any) -> ScanSettings:
    """Two curves of two points of a triode-connected EL84, from cold."""
    asked = dict(ua=ScanRange(200.0, 250.0, 50.0), ug1=ScanRange(-10.0, -8.0, 2.0), is_triode=False,
                 ug2_track_ua=True, uh=UH_V, ih=0.0, warmup_s=WARMUP_S, warm_up_left_s=WARMUP_S)
    return scan_settings(**{**asked, **more})


class TestTheWait:

    @pytest.mark.parametrize("counted_s", [WARMUP_S, 0.0], ids=["counted", "nobody has looked"])
    def test_a_tube_whose_heater_is_off_has_the_whole_warm_up_before_it(
            self, bench: _Bench, counted_s: float) -> None:
        """... whatever was counted: the window may not have seen the heater yet."""
        points = bench.run(_scan(warm_up_left_s=counted_s))
        assert len(points) == 4
        assert bench.waited_s() == pytest.approx(WARMUP_S, abs=LATE_S)

    def test_a_tube_that_has_stood_a_part_of_it_has_the_rest(self, bench: _Bench) -> None:
        warm_up(bench.session, UH_V)
        assert len(bench.run(_scan(warm_up_left_s=25.0))) == 4
        assert bench.waited_s() == pytest.approx(25.0, abs=LATE_S)

    def test_a_warm_tube_is_not_waited_for(self, bench: _Bench) -> None:
        warm_up(bench.session, UH_V)
        assert len(bench.run(_scan(warm_up_left_s=0.0))) == 4
        assert bench.looks == []

    def test_nor_is_one_heated_by_its_current(self, bench: _Bench) -> None:
        """... whose voltage is told to be 0, and says nothing of its heater."""
        bench.session.insert(CURRENT_TUBE)
        warm_up(bench.session, 0.0, IH_A)
        assert bench.run(_scan(uh=0.0, ih=IH_A, is_triode=True, ug2_track_ua=False, ua=ScanRange(100.0, 150.0, 50.0),
                               ug1=ScanRange(-4.0, -2.0, 2.0), warm_up_left_s=0.0))
        assert bench.looks == []

    def test_what_a_hand_has_left_on_the_tube_is_off_all_the_while(self, bench: _Bench) -> None:
        """250 V of the Manual tab on a cathode that is still cold."""
        warm_up(bench.session, UH_V)
        for name in (PARAM_UA, PARAM_UG2):
            bench.session.device.set_raw(name, 250)
        bench.session.device.advance(3.0)
        bench.run(_scan(warm_up_left_s=20.0))
        assert len(bench.looks) > 10
        assert all(said["ua"] < 16.0 and said["ug2"] < 16.0 for _at, said in bench.looks[:-1])

    @pytest.mark.parametrize("stands", [0.0, UH_V], ids=["cold", "on a heater set by hand"])
    def test_a_scan_without_a_heater_of_its_own_waits_for_none(self, bench: _Bench, stands: float) -> None:
        """The user was asked about it before the start."""
        warm_up(bench.session, stands)
        assert len(bench.run(_scan(uh=0.0))) == 4
        assert bench.looks == []

    def test_a_tube_heated_by_its_current_is_waited_for_alike(self, bench: _Bench) -> None:
        bench.session.insert(CURRENT_TUBE)
        bench.run(_scan(uh=0.0, ih=IH_A, is_triode=True, ug2_track_ua=False, ua=ScanRange(100.0, 150.0, 50.0),
                        ug1=ScanRange(-4.0, -2.0, 2.0), warm_up_left_s=0.0))
        assert bench.waited_s() == pytest.approx(WARMUP_S, abs=LATE_S)
        assert all(said["ih"] == pytest.approx(IH_A, abs=0.025) for _at, said in bench.looks[:-1])

    def test_the_first_curve_is_that_of_a_warm_tube(self, bench: _Bench) -> None:
        """... and is not without the wait: what it is there for. (The outputs
        are given the time they need to stand where they are told.)"""
        def first_current(**more: Any) -> float:
            return bench.run(_scan(settle_s=3.0, **more))[0]["ia"]

        warm_up(bench.session, UH_V)
        warm = first_current(warm_up_left_s=0.0)
        drawn = []
        for warmup_s in (WARMUP_S, 0.0):
            bench.link.set_param(PARAM_UH, 0)
            bench.session.device.advance(120.0)
            drawn.append(first_current(warmup_s=warmup_s, warm_up_left_s=0.0) / warm)
        assert warm > 1.0
        assert drawn[0] == pytest.approx(1.0, abs=0.01) and drawn[1] < 0.95


class TestWhatIsToldMeanwhile:

    def test_the_time_that_is_left_and_all_that_is_read(self, bench: _Bench) -> None:
        bench.run(_scan())
        left = [said["remaining_s"] for _at, said in bench.looks]
        assert left[0] == pytest.approx(WARMUP_S, abs=0.5) and 0.0 < left[-2] <= 1.5
        assert left == sorted(left, reverse=True) and len(left) > 0.8 * WARMUP_S     # (a look a second)
        # its end is told too: "warming up: 1 s" stood on all the way to the first point
        assert bench.looks[-1][1] == {"event": SCAN_EVENT_HEATER_RESTORING, "remaining_s": 0.0}
        for _at, said in bench.looks[:-1]:
            assert said["event"] == SCAN_EVENT_HEATER_RESTORING
            assert said["uh"] == pytest.approx(UH_V, abs=0.15) and said["ih"] > 0.5
            # nothing but the heater is on the tube
            assert said["ua"] < 5.0 and said["ug2"] < 5.0 and said["ia"] < 0.1 and said["er"] == 0

    def test_the_time_of_the_scan_is_that_of_its_curves(self, bench: _Bench) -> None:
        def took() -> float:
            return next(said["duration_s"] for _at, said in reversed(bench.heard)
                        if said.get("event") == SCAN_EVENT_SUMMARY)

        bench.run(_scan())
        cold = took()
        bench.run(_scan(warm_up_left_s=0.0))        # (its heater stands since the first)
        assert cold == pytest.approx(took(), abs=1.0)


class TestWhatEndsIt:

    def test_a_stop(self, bench: _Bench) -> None:
        asked_at: List[float] = []

        def in_the_middle(said: Dict) -> None:
            if said.get("remaining_s", WARMUP_S) < WARMUP_S / 2 and not asked_at:
                asked_at.append(bench.clock.now)

        assert bench.run(_scan(), does=in_the_middle, stop=lambda: bool(asked_at)) == []
        assert bench.clock.now - asked_at[0] < LATE_S and bench.fed() == []

    def test_a_look_a_stop_came_upon_is_not_told(self, bench: _Bench, monkeypatch: pytest.MonkeyPatch) -> None:
        """An emergency stop takes the wire from it, and the heater from the
        tube: "no answer" stood in the window over a tester at rest."""
        real, looks = protection.everything_read, []

        def the_wire_is_taken(*asked: Any) -> Dict[str, float]:
            looks.append(1)
            if len(looks) == 3:
                raise BadReply("nothing came", "")
            return real(*asked)

        monkeypatch.setattr(protection, "everything_read", the_wire_is_taken)
        assert bench.run(_scan(), stop=lambda: len(looks) >= 3) == []
        assert len(looks) == 3 and len(bench.looks) == 2

    def test_a_stop_before_it(self, bench: _Bench) -> None:
        """... on the way of the heater: "warming up" is not told any more."""
        assert bench.run(_scan(), stop=lambda: bool(bench.heard)) == []
        assert bench.heard[0][1]["uh"] < 1.0 and bench.looks == []

    @pytest.mark.parametrize("fault", [FaultInjection(heater_open=True), FaultInjection(heater_sag=0.0),
                                       FaultInjection(heater_sag=0.7)], ids=["draws nothing", "goes out", "sags"])
    def test_a_heater_that_goes(self, bench: _Bench, fault: FaultInjection) -> None:
        """Not minutes later, with the first point."""
        def in_the_middle(said: Dict) -> None:
            if said.get("remaining_s", WARMUP_S) < WARMUP_S / 2:
                bench.session.set_faults(fault)

        with pytest.raises(HeaterNotHeldError) as ended:
            bench.run(_scan(), does=in_the_middle)
        assert ended.value.told == UH_V and ended.value.no_current is fault.heater_open
        assert bench.looks[-1][1]["remaining_s"] > WARMUP_S / 2 - 6.0 and bench.fed() == []

    @staticmethod
    def _flickers(bench: _Bench, monkeypatch: pytest.MonkeyPatch, looks: List[float]) -> None:
        """The heater reads so at the looks after the first, V."""
        real, left = protection.everything_read, list(looks)
        monkeypatch.setattr(protection, "everything_read", lambda *asked: {
            **real(*asked), **(dict(uh=left.pop(0)) if left and bench.looks else {})})

    @pytest.mark.parametrize("looks", [[5.9], [5.9, UH_V, 5.9]], ids=["once", "twice, and well between"])
    def test_but_no_heater_that_reads_a_step_short(
            self, bench: _Bench, monkeypatch: pytest.MonkeyPatch, looks: List[float]) -> None:
        """One that has just come to its level flickers by a step of its
        reading: 0.28 A of 0.30 is there, and 0.27 is not."""
        self._flickers(bench, monkeypatch, looks)
        assert len(bench.run(_scan())) == 4

    def test_a_heater_that_reads_short_twice_on_end(
            self, bench: _Bench, monkeypatch: pytest.MonkeyPatch) -> None:
        self._flickers(bench, monkeypatch, [5.9, 5.9])
        with pytest.raises(HeaterNotHeldError):
            bench.run(_scan())

    def test_a_trip_of_the_tester(self, bench: _Bench) -> None:
        """It has taken the heater off, and is told as what it is: "the heater
        does not hold" sent people to its contacts."""
        def in_the_middle(said: Dict) -> None:
            if said.get("remaining_s", WARMUP_S) < WARMUP_S / 2:
                bench.session.raise_error(ERR_OVERIH)

        with pytest.raises(ProtectionStands) as ended:
            bench.run(_scan(), does=in_the_middle)
        assert ended.value.error & ERR_OVERIH
        assert bench.looks[-1][1]["remaining_s"] > WARMUP_S / 2 - 3.0 and bench.fed() == []

    def test_but_no_answer_that_is_lost(self, bench: _Bench, monkeypatch: pytest.MonkeyPatch) -> None:
        """The tester holds the heater, heard or not: the time goes on, and
        nothing is made up for what was not read."""
        looks, lost = bench.link.get_snapshot, []

        def deaf_for_a_while() -> Any:
            if 32.0 < bench.looks_left() < 40.0:
                lost.append(1)
                raise BadReply("nothing came", "")
            return looks()

        bench.looks_left = lambda: bench.looks[-1][1]["remaining_s"] if bench.looks else 0.0  # type: ignore
        monkeypatch.setattr(bench.link, "get_snapshot", deaf_for_a_while)
        assert len(bench.run(_scan())) == 4
        assert bench.waited_s() == pytest.approx(WARMUP_S, abs=LATE_S)
        silent = [said for _at, said in bench.looks[:-1] if "uh" not in said]
        assert len(silent) == len(lost) > 4 and all(set(said) == {"event", "remaining_s"} for said in silent)


class TestATesterThatFallsSilentMeanwhile:
    """A minute into the two of an EL84 the adapter of the port hung: the count
    went on to its end, and the scan fell over its first question after it."""

    SILENT_FROM_S = 20.0

    def _falls_silent(self, bench: _Bench, left_s: float = WARMUP_S - SILENT_FROM_S) -> Callable[[Dict], None]:
        self.silent_at: Optional[float] = None

        def does(said: Dict) -> None:
            if self.silent_at is None and said.get("remaining_s", WARMUP_S) <= left_s:
                self.silent_at = bench.clock.now
                bench.session.set_faults(FaultInjection(comm_fault=COMM_FAULT_SILENCE))

        return does

    def _answers(self, bench: _Bench, does: Callable[[], None] = lambda: None) -> Callable[[ScanQuestion], str]:
        """Somebody finds the cable, and says to go on."""
        self.asked: List[Tuple[float, ScanQuestion]] = []

        def asks(question: ScanQuestion) -> str:
            self.asked.append((bench.clock.now, question))
            assert len(self.asked) < 5, question.failure
            bench.session.set_faults(FaultInjection(comm_fault=COMM_FAULT_NONE))
            does()
            return COMM_RETRY

        return asks

    def test_is_asked_about_in_seconds(self, bench: _Bench) -> None:
        points = bench.run(_scan(), does=self._falls_silent(bench), asks=self._answers(bench))
        assert [question.about for _at, question in self.asked] == [ASKS_ABOUT_THE_LINK]
        assert 10.0 <= self.asked[0][0] - self.silent_at < 20.0
        assert len(points) == 4
        # the tube stood on its heater all the while
        assert bench.waited_s() == pytest.approx(WARMUP_S, abs=2 * LATE_S)

    def test_in_its_last_seconds_it_is_asked_about_as_well(self, bench: _Bench) -> None:
        points = bench.run(_scan(), does=self._falls_silent(bench, 3.0), asks=self._answers(bench))
        assert len(self.asked) == 1 and len(points) == 4
        silent = [said["remaining_s"] for at, said in bench.looks if self.silent_at < at < self.asked[0][0]]
        assert silent and min(silent) > 0.0             # (0 says that it is warm)

    def test_a_tester_switched_off_and_on_gives_a_cold_tube(self, bench: _Bench) -> None:
        back: List[float] = []

        def off_and_on() -> None:
            bench.session.restart_device()
            back.append(bench.clock.now)

        points = bench.run(_scan(), does=self._falls_silent(bench), asks=self._answers(bench, off_and_on))
        assert len(points) == 4
        assert bench.fed()[0] - back[0] > WARMUP_S

    @pytest.mark.parametrize("again_when", ["the heater comes up", "the tube warms up"])
    def test_back_cold_and_silent_again_it_still_gives_a_cold_tube(self, bench: _Bench, again_when: str) -> None:
        """The second question was answered with the heater at its level, and
        200 V stood on a cathode of 26 s."""
        back: List[float] = []
        falls = self._falls_silent(bench)

        def off_and_on() -> None:
            if not back:
                bench.session.restart_device()
                back.append(bench.clock.now)

        def does(said: Dict) -> None:
            falls(said)
            rises = "remaining_s" not in said and 2.0 < said.get("uh", 0.0) < 5.0
            warms = 0.0 < said.get("remaining_s", 0.0) < 50.0
            if len(self.asked) == 1 and back and (rises if again_when == "the heater comes up" else warms):
                bench.session.set_faults(FaultInjection(comm_fault=COMM_FAULT_SILENCE))

        points = bench.run(_scan(), does=does, asks=self._answers(bench, off_and_on))
        assert len(self.asked) == 2 and len(points) == 4
        assert bench.fed()[0] - back[0] > WARMUP_S

    def test_silent_while_the_heater_comes_up_it_is_asked_about_too(self, bench: _Bench) -> None:
        answers, up = self._answers(bench), []

        def does(said: Dict) -> None:
            if not up and said.get("uh", 0.0) > 2.0:
                up.append(bench.clock.now)
                bench.session.set_faults(FaultInjection(comm_fault=COMM_FAULT_SILENCE))

        assert len(bench.run(_scan(), does=does, asks=answers)) == 4
        assert len(self.asked) == 1 and bench.fed()[0] - self.asked[0][0] > WARMUP_S - LATE_S

    def test_and_silent_again_is_asked_about_again(self, bench: _Bench) -> None:
        times: List[int] = []

        def does(said: Dict) -> None:
            left = said.get("remaining_s", WARMUP_S)
            for n, at in enumerate((40.0, 15.0)):
                if len(times) == n and left <= at:
                    times.append(n)
                    bench.session.set_faults(FaultInjection(comm_fault=COMM_FAULT_SILENCE))

        points = bench.run(_scan(), does=does, asks=self._answers(bench))
        assert len(self.asked) == 2 and len(points) == 4
        assert bench.fed()[0] - bench.looks[0][0] >= WARMUP_S - LATE_S

    def test_ended_there_the_scan_has_a_last_word(self, bench: _Bench) -> None:
        assert bench.run(_scan(), does=self._falls_silent(bench), asks=lambda _question: COMM_ABORT) == []
        last = bench.heard[-1][1]
        assert last["event"] == SCAN_EVENT_SUMMARY and isinstance(last["ended_by"], LinkSilentError)
        assert bench.fed() == []

    def test_so_has_one_stopped_under_the_question(self, bench: _Bench) -> None:
        stopped: List[bool] = []

        def asks(_question: ScanQuestion) -> str:
            stopped.append(True)
            return COMM_ABORT

        assert bench.run(_scan(), does=self._falls_silent(bench), asks=asks, stop=lambda: bool(stopped)) == []
        last = bench.heard[-1][1]
        assert last["event"] == SCAN_EVENT_SUMMARY and last["ended_by"] is None
        assert bench.fed() == []

    def test_with_nobody_to_ask_it_is_an_error(self, bench: _Bench) -> None:
        with pytest.raises(LinkSilentError):
            bench.run(_scan(), does=self._falls_silent(bench))


class TestOneLookAtEverything:
    """``everything_read``: what the wait and the message of a trip show."""

    @staticmethod
    def _reads(ia_range: int, calibration: Optional[CalibrationData]) -> Dict[str, float]:
        tester = MagicMock()
        tester.get_snapshot.return_value = Snapshot(
            ua=250, ug2=240, uh=63, ih=76, ug1=encode_ug1(-8.0), ia=1000, ig2=500, ia_range=ia_range, er=0)
        return everything_read(tester, calibration)

    @pytest.mark.parametrize("ia_range, channel", [(IA_RANGE_20MA, "ia_low_read"), (IA_RANGE_200MA, "ia_high_read")])
    def test_is_corrected_channel_by_channel(self, ia_range: int, channel: str) -> None:
        """... and the anode current by the range it was read on."""
        offsets = {"ua_read": 3.0, "ug1_read": 0.5, "ug2_read": -4.0, "uh_read": 0.2, "ih_read": 0.03,
                   "ig2_read": 0.7, "ia_low_read": 1.1, "ia_high_read": 2.3}
        calibration = CalibrationData()
        for name, offset in offsets.items():
            calibration.channels[name] = ChannelCal(gain=1.0, offset=offset)
        plain, corrected = self._reads(ia_range, None), self._reads(ia_range, calibration)
        assert plain["ua"] == 250.0 and plain["ug1"] == pytest.approx(-8.0, abs=0.02)
        moved = {name: corrected[name] - plain[name] for name in plain}
        assert moved == pytest.approx({
            "ua": 3.0, "ug1": 0.5, "ug2": -4.0, "uh": 0.2, "ih": 0.03, "ig2": 0.7, "ia": offsets[channel],
            "ia_range": 0, "er": 0})


class TestHowMuchIsLeft:
    """``WarmUp``: the same count the questions of the window go by."""

    EL84 = HeaterLevel(True, UH_V)

    @pytest.fixture
    def clock(self, monkeypatch: pytest.MonkeyPatch) -> List[float]:
        now = [1000.0]
        monkeypatch.setattr("lm19.warm_up.time.monotonic", lambda: now[0])
        return now

    @pytest.fixture
    def tube(self, clock: List[float]) -> WarmUp:
        return WarmUp(longest_s=3600.0)

    def _look(self, tube: WarmUp, uh: float) -> None:
        tube.look(uh, 0.76 * uh / UH_V, of_health=False)

    def test_all_of_it_with_the_heater_off(self, tube: WarmUp) -> None:
        tube.starts_from_cold()
        assert tube.yet_to_stand_s(self.EL84, 120.0) == 120.0

    def test_none_of_a_tube_nobody_knows_to_be_cold(self, tube: WarmUp) -> None:
        assert tube.yet_to_stand_s(self.EL84, 120.0) == 0.0

    def test_what_has_not_gone_by_since_the_heater_came_up(self, tube: WarmUp, clock: List[float]) -> None:
        tube.starts_from_cold()
        self._look(tube, UH_V)
        clock[0] += 45.0
        assert tube.yet_to_stand_s(self.EL84, 120.0) == pytest.approx(75.0)
        clock[0] += 76.0
        assert tube.yet_to_stand_s(self.EL84, 120.0) == 0.0

    @pytest.mark.parametrize("asked_s, left_s", [(30.0, 20.0), (120.0, 110.0), (300.0, 290.0), (5.0, 0.0)])
    def test_by_the_time_it_is_asked_about_now(
            self, tube: WarmUp, clock: List[float], asked_s: float, left_s: float) -> None:
        """The field was changed, or the type put right, after the tube had come
        up: by the 60 s of an EL90 an EL34 was measured four minutes too soon."""
        tube.starts_from_cold()
        self._look(tube, UH_V)
        clock[0] += 10.0
        assert tube.yet_to_stand_s(self.EL84, asked_s) == pytest.approx(left_s)

    @pytest.mark.parametrize("asked_s, left_s", [(30.0, 10.0), (120.0, 100.0), (300.0, 280.0), (15.0, 0.0)])
    def test_and_after_a_preheat_stopped_on_its_way(self, tube: WarmUp, asked_s: float, left_s: float) -> None:
        tube.has_stood(UH_V, 0.76, 20.0, left_s=100.0)
        assert tube.yet_to_stand_s(self.EL84, asked_s) == pytest.approx(left_s)
        assert tube.yet_to_stand_s(HeaterLevel(True, 12.6), asked_s) == asked_s

    def test_by_the_level_it_is_asked_about_now(self, tube: WarmUp, clock: List[float]) -> None:
        tube.starts_from_cold()
        self._look(tube, UH_V)
        clock[0] += 300.0
        assert tube.yet_to_stand_s(self.EL84, 120.0) == 0.0
        assert tube.yet_to_stand_s(HeaterLevel(True, 12.6), 60.0) == 60.0

    def test_all_of_it_after_a_heater_that_was_off_for_hours(self, tube: WarmUp, clock: List[float]) -> None:
        """Older than anything that is kept, that look holds until the next."""
        tube.starts_from_cold()
        clock[0] += 9000.0
        self._look(tube, UH_V)
        assert tube.yet_to_stand_s(self.EL84, 120.0) == 120.0

    def test_what_is_of_no_use_to_anybody_is_not_kept(self, clock: List[float]) -> None:
        """Two looks a second, and every one of them is gone through anew."""
        tube = WarmUp(longest_s=10.0)
        for _ in range(100):
            self._look(tube, UH_V)
            clock[0] += 1.0
        assert len(tube._looks) <= 12

    def test_both_what_was_left_and_what_it_has_cooled(self, tube: WarmUp, clock: List[float]) -> None:
        """Lowered by hand 30 s into its warm-up, for 20 s."""
        tube.starts_from_cold()
        for uh, seconds in ((UH_V, 30), (2.0, 20)):
            for _ in range(seconds):
                self._look(tube, uh)
                clock[0] += 1.0
        self._look(tube, UH_V)
        assert tube.yet_to_stand_s(self.EL84, 120.0) == pytest.approx(110.0, abs=2.1)

    def test_a_new_connection_makes_no_cold_tube_warm(self, tube: WarmUp, clock: List[float]) -> None:
        """"Just disconnect" in the first seconds, and connected again: S/R/K
        asked nothing any more, and a Health test measured it at once."""
        tube.starts_from_cold()
        self._look(tube, UH_V)
        clock[0] += 10.0
        tube.nobody_knows()
        clock[0] += 5.0
        self._look(tube, UH_V)
        assert tube.yet_to_stand_s(self.EL84, 120.0) == pytest.approx(105.0)
        assert tube.yet_to_be_sure_s(self.EL84, 120.0) == pytest.approx(120.0)

    def test_all_of_a_heater_found_on_for_whoever_asks_nobody(self, tube: WarmUp, clock: List[float]) -> None:
        """Nobody has seen for how long it stood before the tester was
        connected. Counted from the first look; a question goes by what is known."""
        assert tube.yet_to_be_sure_s(self.EL84, 120.0) == 120.0
        self._look(tube, UH_V)
        clock[0] += 50.0
        self._look(tube, UH_V)
        assert tube.yet_to_be_sure_s(self.EL84, 120.0) == pytest.approx(70.0)
        assert tube.yet_to_stand_s(self.EL84, 120.0) == 0.0
        clock[0] += 71.0
        assert tube.yet_to_be_sure_s(self.EL84, 120.0) == 0.0
        tube.nobody_knows()
        assert tube.yet_to_be_sure_s(self.EL84, 120.0) == 120.0

    @pytest.mark.parametrize("seen, left_s", [
        (lambda tube: tube.starts_from_cold(), 120.0),
        (lambda tube: tube.has_stood(UH_V, 0.76, 80.0, left_s=40.0), 40.0),
        (lambda tube: tube.has_stood(UH_V, 0.76, 120.0), 0.0)], ids=["seen off", "counted", "warm"])
    def test_and_what_is_known_of_any_other(
            self, tube: WarmUp, seen: Callable[[WarmUp], None], left_s: float) -> None:
        self._look(tube, UH_V)
        seen(tube)
        assert tube.yet_to_be_sure_s(self.EL84, 120.0) == pytest.approx(left_s)

    @pytest.mark.parametrize("stood_s", [110.0, 120.0])
    def test_by_the_count_of_a_preheat_which_looks_itself(
            self, tube: WarmUp, clock: List[float], stood_s: float) -> None:
        """The window looks at the heater again when that is over: from then on
        it would give the tube its whole warm-up once more."""
        tube.starts_from_cold()
        tube.has_stood(UH_V, 0.76, stood_s, left_s=120.0 - stood_s)
        self._look(tube, UH_V)
        assert tube.yet_to_stand_s(self.EL84, 120.0) == pytest.approx(120.0 - stood_s)
        clock[0] += 120.0 - stood_s
        assert tube.yet_to_stand_s(self.EL84, 120.0) == 0.0

    @pytest.mark.parametrize("level, reads, slipped", [
        (HeaterLevel(True, UH_V), (UH_V, 0.76), (0.6, 0.76)), (HeaterLevel(False, IH_A), (7.2, IH_A), (7.2, 0.03))],
                             ids=["volts", "amperes"])
    def test_one_answer_that_has_lost_a_digit_cools_no_tube(
            self, tube: WarmUp, level: HeaterLevel, reads: Tuple[float, float], slipped: Tuple[float, float]) -> None:
        """6.3 V came as 0.6 at the last look of a preheat, and the tube had its
        whole warm-up before it again."""
        tube.starts_from_cold()
        tube.has_stood(*reads, 59.0, left_s=1.0)
        tube.has_stood(*slipped, 60.0)
        assert tube.yet_to_stand_s(level, 60.0) == 0.0
        tube.has_stood(*slipped, 60.0)                  # (twice on end it is no slip)
        assert tube.yet_to_stand_s(level, 60.0) == 60.0

    def test_nor_is_it_of_a_heater_found_on_after_it(self, tube: WarmUp) -> None:
        """Said to be warm at the 6.3 V it is found at, a tube is none at 12.6."""
        tube.has_stood(12.6, 0.15, 60.0)
        tube.nobody_knows()
        self._look(tube, UH_V)
        tube.is_said_to_have_stood(3600.0)
        assert tube.yet_to_stand_s(self.EL84, 60.0) == 0.0
        assert tube.yet_to_stand_s(HeaterLevel(True, 12.6), 60.0) == 60.0

    def test_what_the_preheat_before_has_read_is_none_of_this(self, tube: WarmUp) -> None:
        tube.has_stood(12.6, 0.15, 60.0)
        tube.starts_from_cold()
        tube.has_stood(UH_V, 0.76, 60.0)
        assert tube.yet_to_stand_s(HeaterLevel(True, 12.6), 60.0) == 60.0

    def test_as_long_as_it_stood_lower(self, tube: WarmUp, clock: List[float]) -> None:
        self._look(tube, UH_V)
        for _ in range(20):
            clock[0] += 1.0
            self._look(tube, 3.0)
        clock[0] += 1.0
        self._look(tube, UH_V)
        assert tube.yet_to_stand_s(self.EL84, 120.0) == pytest.approx(21.0, abs=1.1)


@pytest.mark.smoke_ui
class TestAtTheWindow:
    """From the button to the first point; the threads and the port are real."""

    READS = {"uh": UH_V, "ih": 0.76, "ua": 0.0, "ug1": -24.0, "ug2": 0.0, "ia": 0.0, "ig2": 0.0}

    @staticmethod
    def _warms_up(window: MainWindow) -> bool:
        said = window.scan_progress_bar.format()
        return any(said == t("msg.Heater_warms_the_tube", remaining=left) for left in range(1, 100))

    @staticmethod
    def _cold(window: MainWindow, seconds: int) -> None:
        """The tick is on, the heater was seen off, and the tube needs so long."""
        window.preheat_enabled.setChecked(True)
        window.preheat_seconds.setValue(seconds)
        window._watch_the_heater(0.0, 0.0)

    def test_the_curves_come_after_the_warm_up(self, window: MainWindow) -> None:
        with window_on_a_tester(window, heated=False) as session:
            self._cold(window, 2)
            start_a_short_scan(window)
            wait_for(lambda: self._warms_up(window))
            began = time.monotonic()
            # what the tester reads is shown, and nothing is on the tube
            wait_for(lambda: "6.3" in window.live_panel.lbl_uh.text())
            assert session.device._setpoint["Ua"] == 0 and window.plot_mgr.scan_points() == []
            wait_for(lambda: bool(window.plot_mgr.scan_points()), 8.0)
            assert time.monotonic() - began > 1.0
            # the clock of the scan has started with its curves
            assert time.monotonic() - window.scan_ctrl.scan_start_time < time.monotonic() - began - 0.5

    def test_one_stopped_meanwhile_has_only_the_rest_before_it(
            self, window: MainWindow, told: List[tuple], monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[ScanSettings] = []
        start = ScanController.start_scan

        def noted(ctrl: ScanController, client: Any, settings: ScanSettings) -> None:
            asked.append(settings)
            start(ctrl, client, settings)

        monkeypatch.setattr(ScanController, "start_scan", noted)
        with window_on_a_tester(window, heated=False):
            self._cold(window, 30)
            start_a_short_scan(window)
            stood_from = self._stands_for(window, 1.5)
            window._stop_scan()
            wait_for(lambda: window._hw_busy_reason() is None)
            assert window.plot_mgr.scan_points() == []
            start_a_short_scan(window)
            stood_s = time.monotonic() - stood_from
            window._stop_scan()
            wait_for(lambda: window._hw_busy_reason() is None)
        assert [round(one.warmup_s) for one in asked] == [30, 30]
        assert asked[0].warm_up_left_s == 30.0
        assert asked[1].warm_up_left_s == pytest.approx(30.0 - stood_s, abs=1.0)

    def _stands_for(self, window: MainWindow, seconds: float) -> float:
        """The tube of the scan has begun to warm up, and has done so for a
        while; when it began."""
        wait_for(lambda: self._warms_up(window))
        since = time.monotonic()
        wait_for(lambda: time.monotonic() - since > seconds)
        return since

    @pytest.mark.parametrize("polls", [True, False], ids=["polled", "not polled"])
    @pytest.mark.parametrize("other", ["EL34", "ECC83"], ids=["the same heater", "twice the voltage"])
    def test_the_count_is_that_of_the_tube_on_the_heater(
            self, window: MainWindow, told: List[tuple], other: str, polls: bool) -> None:
        """The next tube is chosen while this one warms up. By the 300 s of its
        card this one was cold still when its scan was over - or warm at once,
        by a shorter field."""
        window.app_config.live_poll_during_test = polls
        with window_on_a_tester(window, heated=False):
            self._cold(window, 30)
            start_a_short_scan(window)
            window.lamp_combo.setCurrentText(other)
            window.preheat_seconds.setValue(3 if other == "EL34" else 300)
            stood_from = self._stands_for(window, 1.5)
            window._stop_scan()
            wait_for(lambda: window._hw_busy_reason() is None)
            window.lamp_combo.setCurrentText("EL84")
            window.preheat_seconds.setValue(30)
            left_s, stood_s = window._warm_up_before_a_scan_s(), time.monotonic() - stood_from
        assert left_s == pytest.approx(30.0 - stood_s, abs=1.0)

    def test_and_when_it_is_over_the_tube_is_as_warm_as_it_has_become(
            self, window: MainWindow, told: List[tuple]) -> None:
        """... by the second of the field, and not by the minute of the next one."""
        with window_on_a_tester(window, heated=False):
            self._cold(window, 1)
            start_a_short_scan(window)
            window.lamp_combo.setCurrentText("EL34")
            wait_for(lambda: bool(window.plot_mgr.scan_points()), 8.0)
            window._stop_scan()
            wait_for(lambda: window._hw_busy_reason() is None)
            window.lamp_combo.setCurrentText("EL84")
            window.preheat_seconds.setValue(1)
            assert window._warm_up_before_a_scan_s() == 0.0
            window.preheat_seconds.setValue(60)
            assert 30.0 < window._warm_up_before_a_scan_s() < 59.5

    def test_a_preheat_that_has_run_is_enough_for_its_own_time_alone(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """Warmed up by the button for 20 s, and then the field was raised: the
        scan began at once. (Its seconds are those of its own count: here they
        go by much sooner.)"""
        for name, value in dict(RAMP_MIN_S=0, RAMP_MAX_S=0, RAMP_STEP_S=0.1, COUNTDOWN_S=0.02).items():
            monkeypatch.setattr(workers, f"_PREHEAT_{name}", value)
        with window_on_a_tester(window, heated=False):
            self._cold(window, 20)
            window._start_preheat()
            wait_for(lambda: window.preheat_done, 8.0)
            # (looked at by the window again and again, it is warm still)
            time_passes(1.2, lambda: window.preheat_done)
            assert window._warm_up_before_a_scan_s() == 0.0 and not window._warm_up_is_unfinished()
            window.preheat_seconds.setValue(60)
            assert window._warm_up_before_a_scan_s() == pytest.approx(38.0, abs=2.0)
            wait_for(lambda: not window.preheat_done)
            assert window.heater_row.state == t("heat.On")

    def test_a_tube_put_in_before_its_type_is_chosen_has_its_own_time(self, window: MainWindow) -> None:
        """The heater stays on after a run, the next tube is put in, and then
        its type is chosen: an EL34 was given the minute of the EL90 before it."""
        window.lamp_combo.setCurrentText("EL90")
        assert window.preheat_seconds.value() < 100
        for uh, ih in ((UH_V, 0.45), (UH_V, 0.0), (UH_V, 0.0), (UH_V, 1.5)):
            window._watch_the_heater(uh, ih)            # (out of the socket: it draws nothing)
        window.lamp_combo.setCurrentText("EL34")
        assert window.preheat_seconds.value() == 300
        assert window._warm_up_before_a_scan_s() == pytest.approx(300.0, abs=1.0)
        assert window._warm_up_is_unfinished()

    def test_the_level_is_that_of_the_tube_chosen(self, window: MainWindow) -> None:
        """Warm at 6.3 V, and a tube of 12.6 is chosen: it has not been heated."""
        window.warm_up.has_stood(UH_V, 0.3, 3600.0)
        window._watch_the_heater(UH_V, 0.3)
        window.lamp_combo.setCurrentText("EL84")
        assert window._warm_up_before_a_scan_s() == 0.0
        window.lamp_combo.setCurrentText("ECC83")
        assert window.uh_input.value() == 12.6
        assert window._warm_up_before_a_scan_s() == window.preheat_seconds.value() > 0

    def test_a_connection_in_the_middle_of_it_is_asked_about_as_before(
            self, window: MainWindow, told: List[tuple]) -> None:
        with window_on_a_tester(window, heated=False):
            self._cold(window, 60)
            start_a_short_scan(window)
            self._stands_for(window, 0.5)
            window._stop_scan()
            wait_for(lambda: window._hw_busy_reason() is None)
            window.conn_mgr.disconnect()
            window.conn_mgr.connect_port(SIMULATED_PORT)
            wait_for(lambda: window._warm_up_before_a_scan_s() < 59.9)      # (it has been looked at)
            assert window._warm_up_is_unfinished()

    @pytest.mark.parametrize("tube", ["EL84", "ECC82"])
    def test_an_emergency_stop_leaves_a_scan_that_was_cut_short(
            self, window: MainWindow, told: List[tuple], monkeypatch: pytest.MonkeyPatch, tube: str) -> None:
        """The stop has the wire while the wait ends: the run fell over its
        first question, said nothing of itself, and its bar stood full and
        green, "100% - 0:00"."""
        zeroes = main_window_connection.zero_outputs

        def takes_its_time(*asked: Any, **more: Any) -> Any:
            # (half a second on the bench: the run has ended by then)
            window.scan_worker.wait(2000)
            return zeroes(*asked, **more)

        monkeypatch.setattr(main_window_connection, "zero_outputs", takes_its_time)
        with window_on_a_tester(window, tube, heated=False) as session:
            self._cold(window, 30)
            start_a_short_scan(window)
            self._stands_for(window, 0.3)
            window._on_reset_all_clicked()
            wait_for(lambda: not self._warms_up(window))        # (the end of the run is heard)
            assert window.scan_progress_bar.format() == t("action.Scan_cut_short")
            assert window.scan_progress_bar.value() < 100
            assert session.device._setpoint["Ua"] == 0 and session.device._setpoint["Uh"] == 0
        assert [text for _kind, text in told if text.startswith(t("msg.Scan_summary_issues", count=0, duration="0:00"))]

    def test_a_scan_that_gave_no_summary_is_not_shown_as_done(self, window: MainWindow) -> None:
        window._scan_summary = None
        window._show_how_far_it_came()
        assert window.scan_progress_bar.format() == t("action.Scan_cut_short")

    def test_a_heater_found_on_has_the_whole_of_it(self, window: MainWindow) -> None:
        """The program was closed with the heater left on, 13 s into its
        warm-up, and opened again; or another tube was put in meanwhile."""
        with window_on_a_tester(window) as session:
            window.preheat_enabled.setChecked(True)
            window.preheat_seconds.setValue(40)
            assert window._warm_up_before_a_scan_s() == 0.0
            window.conn_mgr.disconnect()
            window.conn_mgr.connect_port(SIMULATED_PORT)
            assert session.device._setpoint["Uh"] == 63
            assert window._warm_up_before_a_scan_s() == pytest.approx(40.0, abs=0.5)
            wait_for(lambda: window._warm_up_before_a_scan_s() < 39.0)
            # what is asked is asked of what is known
            assert not window._warm_up_is_unfinished()

    @pytest.fixture
    def found_on(self, window: MainWindow, told: List[tuple], monkeypatch: pytest.MonkeyPatch) -> Iterator[Questions]:
        """A heater on already as the tester is connected, and looked at."""
        questions = Questions(monkeypatch)
        with window_on_a_tester(window):
            window.preheat_enabled.setChecked(True)
            window.preheat_seconds.setValue(40)
            window.warm_up._looks.clear()
            window.warm_up.nobody_knows()
            wait_for(lambda: window.warm_up.was_found_on)
            yield questions

    def test_the_user_says_that_a_tube_found_heated_is_warm(self, window: MainWindow, found_on: Questions) -> None:
        """An EL84 hot for hours was given two minutes after each connection."""
        found_on.answer = t("msg.Heater_found_on_warm")
        start_a_short_scan(window)
        assert [asked["text"] for asked in found_on.asked] == [t("msg.Heater_found_on")]
        wait_for(lambda: bool(window.plot_mgr.scan_points()), 8.0)
        window._stop_scan()
        wait_for(lambda: window._hw_busy_reason() is None)
        assert window._knows_the_tube_it_finds_heated() and len(found_on.asked) == 1
        window.preheat_seconds.setValue(300)            # (warm by any time)
        assert window._warm_up_before_a_scan_s() == 0.0

    def test_in_the_first_second_after_a_connection_it_is_asked_as_well(
            self, window: MainWindow, found_on: Questions) -> None:
        """Before the window has looked at the heater by itself."""
        window.conn_mgr.set_poller_active(False)
        window.warm_up._looks.clear()
        window.warm_up.nobody_knows()
        assert not window._knows_the_tube_it_finds_heated()
        assert [asked["text"] for asked in found_on.asked] == [t("msg.Heater_found_on")]

    def test_or_that_it_is_not(self, window: MainWindow, found_on: Questions) -> None:
        time_passes(1.5)
        left = window._warm_up_before_a_scan_s()
        found_on.answer = t("msg.Heater_found_on_wait", seconds=math.ceil(left))
        start_a_short_scan(window)
        assert len(found_on.asked) == 1 and found_on.asked[0]["default"] == found_on.answer
        wait_for(lambda: self._warms_up(window))
        assert 30.0 < window._warm_up_before_a_scan_s() < left
        assert window._warm_up_is_unfinished()          # (S/R/K knows it too)
        window._stop_scan()
        wait_for(lambda: window._hw_busy_reason() is None)
        assert window._knows_the_tube_it_finds_heated() and len(found_on.asked) == 1

    def test_or_nothing_and_no_scan_begins(self, window: MainWindow, found_on: Questions) -> None:
        start_a_short_scan(window)                             # (the box is closed)
        assert len(found_on.asked) == 1 and window._hw_busy_reason() is None
        assert not window.scan_in_progress and window.warm_up.was_found_on

    def test_a_heater_found_too_low_is_not_asked_about(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """No tube is warm on half of its voltage, whatever anybody says."""
        questions = Questions(monkeypatch)
        window.warm_up.look(UH_V / 2, 0.5, of_health=False)
        assert window.warm_up.was_found_on
        assert window._knows_the_tube_it_finds_heated() and questions.asked == []

    def test_nor_one_the_window_has_seen_come_up(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        questions = Questions(monkeypatch)
        self._cold(window, 60)
        window._watch_the_heater(UH_V, 0.76)
        assert window._knows_the_tube_it_finds_heated() and questions.asked == []

    def test_a_silent_tester_is_asked_about_and_the_scan_goes_on(
            self, window: MainWindow, told: List[tuple], monkeypatch: pytest.MonkeyPatch) -> None:
        """The scan went into its curves by itself, and ended with an error."""
        questions = Questions(monkeypatch)
        questions.answer = t("msg.Scan_go_on")
        monkeypatch.setattr(protection, "_SILENT_S", 0.5)
        monkeypatch.setattr(window.app_config, "read_param_timeout_s", 0.2)
        with window_on_a_tester(window, heated=False) as session:
            questions.under_it = lambda: session.set_faults(FaultInjection())
            self._cold(window, 2)
            start_a_short_scan(window)
            wait_for(lambda: self._warms_up(window))
            session.set_faults(FaultInjection(comm_fault=COMM_FAULT_SILENCE))
            wait_for(lambda: bool(questions.asked), 10.0)
            assert questions.asked[0]["title"] == t("msg.Scan_link_lost_title")
            wait_for(lambda: bool(window.plot_mgr.scan_points()), 15.0)
            window._stop_scan()
            wait_for(lambda: window._hw_busy_reason() is None)
        assert len(questions.asked) == 1 and "critical" not in [kind for kind, _text in told]

    def test_the_question_of_a_silent_tester_speaks_of_no_curve(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        questions = Questions(monkeypatch)
        window.scan_ctrl.points_of_the_run = []
        window._on_scan_comm_error(ScanQuestion(ASKS_ABOUT_THE_LINK, LinkSilentError(11.0, 60.0), True))
        assert t("msg.Scan_goes_on_without_points") in questions.asked[0]["info"]
        window._on_scan_comm_error(ScanQuestion(ASKS_ABOUT_A_TRIP, ProtectionStands(ERR_OVERIH), True))
        assert t("msg.Scan_goes_on_from_the_next", count=0) in questions.asked[1]["info"]

    def test_with_the_tick_off_nothing_is_counted(self, window: MainWindow) -> None:
        """Whether the tube is warm was asked before the start."""
        self._cold(window, 60)
        assert window._scan_settings(UH_V, 0.0).warm_up_left_s == 60.0
        assert window._scan_settings(0.0, IH_A).warm_up_left_s == 60.0
        assert window._scan_settings(0.0, 0.0).warm_up_left_s == 0.0

    def test_the_window_counts_by_what_the_run_reads(self, window: MainWindow) -> None:
        """... for it may not look itself meanwhile (``live_poll_during_test``)."""
        self._cold(window, 60)
        window._on_point({"event": SCAN_EVENT_HEATER_RESTORING, "remaining_s": 60.0, **self.READS})
        wait_for(lambda: window._warm_up_before_a_scan_s() < 59.9)      # (it stands, and warms up)
        assert window._warm_up_before_a_scan_s() > 50.0

    def test_the_bar_says_when_it_is_over(self, window: MainWindow) -> None:
        window._on_point({"event": SCAN_EVENT_HEATER_RESTORING, "remaining_s": 1.0, **self.READS})
        assert self._warms_up(window)
        window._on_point({"event": SCAN_EVENT_HEATER_RESTORING, "remaining_s": 0.0})
        assert not self._warms_up(window) and window.scan_progress_bar.format().startswith("%p% — 0:00")

    def test_what_was_read_last_is_old_while_the_tester_is_silent(self, window: MainWindow) -> None:
        """The heater stands on, heard or not: the time goes by, and the figures
        beside it are of the look before."""
        for answers in (True, False, True):
            window._on_point({"event": SCAN_EVENT_HEATER_RESTORING, "remaining_s": 12.0,
                              **(self.READS if answers else {})})
            assert (t("live.No_answer_tag") in window.live_panel.title()) is not answers
            assert window.scan_progress_bar.format() == t("msg.Heater_warms_the_tube", remaining=12)

    def test_after_a_trip_the_clock_of_the_scan_goes_on(self, window: MainWindow) -> None:
        """Its points are there, and the time it has taken with them."""
        window.scan_ctrl._scan_start_time = 5.0
        window.scan_ctrl.points_of_the_run = [{"ua": 100.0, "ug1": -8.0, "ia": 5.0}]
        window._on_point({"event": SCAN_EVENT_HEATER_RESTORING, "remaining_s": 12.0})
        assert window.scan_ctrl.scan_start_time == 5.0
        window.scan_ctrl.points_of_the_run = []
        window._on_point({"event": SCAN_EVENT_HEATER_RESTORING})
        assert window.scan_ctrl.scan_start_time == pytest.approx(time.monotonic(), abs=1.0)
