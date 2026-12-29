"""Tests for comm error retry, hw error handling, heater recovery, and protection detection."""

from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import pytest
from serial import SerialException

from tests.scan_test_helpers import (
    _HEATER, _make_mock_client,
    CalibrationData, IA_HW_SCALE, ProtectionError, ScanSettings, ScanRange,
    _wait_for_err_clear, _restore_heater_and_wait,
    run_scan,
)
from tests._fake_device import IaRangeByValue
from lm19.scan.protection import (
    _ERR_POLL_INTERVAL_S,
    _ERR_POLL_TIMEOUT_S,
)
from lm19.scan.runner import _LINK_ANSWERS_WITHIN_S
from lm19.scan.events import (
    ASKS_ABOUT_A_TRIP,
    ASKS_ABOUT_THE_LINK,
    COMM_ABORT,
    COMM_RETRY,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_LINK_LOST,
    CURVE_STATUS_TRIPPED,
    CURVE_STATUS_USER_STOP,
    SCAN_EVENT_CURVE_DONE,
    SCAN_EVENT_HEATER_LOST,
    SCAN_EVENT_HEATER_RESTORING,
    SCAN_EVENT_HW_PROTECTION,
    SCAN_EVENT_HW_PROTECTION_CLEARED,
    SCAN_EVENT_SUMMARY,
    ScanQuestion,
)
from lm19.scan.exceptions import HeaterNotHeldError


@pytest.mark.usefixtures("no_waiting")
class TestCommErrorRetry:
    """Tests for comm error retry logic in run_scan (_read_point wrapper)."""

    def _make_settings(self, **kwargs):
        defaults = dict(
            ua=ScanRange(100, 200, 100),
            ug1=ScanRange(-2.0, -2.0, 0),
            ug2=ScanRange(0, 0, 0),
            uh=6.3, ih=0.0,
            is_triode=True,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=1.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=0.1, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=1.0, ug2_retries=1,
            ia_samples=1, calibration=CalibrationData(),
            comm_retries=2,
        )
        defaults.update(kwargs)
        return ScanSettings(**defaults)

    def test_auto_retry_succeeds_silently(self):
        """Comm error on first Ia read, auto-retry succeeds — on_comm_error NOT called."""
        client = _make_mock_client()
        fail_on_ia = [1]

        def get_param_side(name, real=False):
            if name == "Ia" and real and fail_on_ia[0] > 0:
                fail_on_ia[0] -= 1
                raise ValueError("Invalid response: 'I'")
            return 0 if name == "Er" else _HEATER.get(name, 100)

        client.get_param.side_effect = get_param_side
        on_error = MagicMock()
        settings = self._make_settings(comm_retries=2)
        points = run_scan(client, settings, on_comm_error=on_error)
        assert len(points) == 2
        on_error.assert_not_called()

    def test_the_run_goes_on_with_the_next_curve(self):
        """Auto-retries exhausted, the user says the link is back: the curve
        it was lost in is over, the one after it is whole. (What stands on
        the tube meanwhile: TestALinkLostAtAnyMoment.)"""
        client = _make_mock_client()
        fail_count = [3]

        def get_param_side(name, real=False):
            if name == "Ia" and real and fail_count[0] > 0:
                fail_count[0] -= 1
                raise ValueError("Invalid response: 'I'")
            return 0 if name == "Er" else _HEATER.get(name, 100)

        client.get_param.side_effect = get_param_side
        asked: List[ScanQuestion] = []

        def on_error(question):
            asked.append(question)
            fail_count[0] = 0
            return COMM_RETRY

        # (the grid of this fake stands at -1 V whatever it is told)
        settings = self._make_settings(comm_retries=1, ug1=ScanRange(-1.0, -0.9, 0.1))
        points = run_scan(client, settings, on_comm_error=on_error)
        assert len(points) == 2
        question, = asked
        assert question.about == ASKS_ABOUT_THE_LINK and "Invalid response" in str(question.failure)

    def test_one_the_user_ends_says_over_what(self):
        """Auto-retries exhausted, and the user does not go on."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            if name == "Ia" and real:
                raise ValueError("Invalid response: 'I'")
            return 0 if name == "Er" else _HEATER.get(name, 100)

        client.get_param.side_effect = get_param_side
        on_error = MagicMock(return_value=COMM_ABORT)
        settings = self._make_settings(comm_retries=1)
        points, ended_by = _run_to_its_end(client, settings, on_comm_error=on_error)
        assert points == [] and isinstance(ended_by, ValueError)
        on_error.assert_called_once()


def _run_to_its_end(tester, settings, **more) -> Tuple[List[Dict], Optional[Exception]]:
    """The points of a run, and what it says it has ended over."""
    events: List[Dict] = []
    points = run_scan(tester, settings, progress=events.append, **more)
    return points, events[-1]["ended_by"]


class _Clock:
    """Time that passes only when the code under test sleeps: a wait is
    judged by how long it waited, not by how often it read the clock."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class TestWaitForErrClear:
    """The wait for the error of the tester to clear: the user resets it on
    the instrument, or the wait gives up, or the run is stopped."""

    @pytest.fixture(autouse=True)
    def _time_of_the_test(self, monkeypatch) -> None:
        self.clock = _Clock()
        monkeypatch.setattr("time.monotonic", self.clock.monotonic)
        monkeypatch.setattr("time.sleep", self.clock.sleep)

    def _tester(self, cleared_at: float, error: int = 2):
        """A tester whose error is reset on it at ``cleared_at`` seconds."""
        client = _make_mock_client()
        client.get_param.side_effect = (
            lambda name, real=False: 0 if self.clock.now >= cleared_at else error)
        return client

    def test_clears_immediately(self):
        """No error: no wait at all."""
        assert _wait_for_err_clear(self._tester(cleared_at=0.0)) == 0
        assert self.clock.now == 0.0

    def test_clears_after_several_polls(self):
        """Reset a second in: the wait ends at the first poll after it."""
        result = _wait_for_err_clear(self._tester(cleared_at=1.0))
        assert result == 0
        assert self.clock.now >= 1.0
        assert self.clock.now < 1.0 + _ERR_POLL_INTERVAL_S

    def test_timeout_returns_last_er(self, caplog):
        """Never reset: the wait gives up after its time with the error,
        and says so."""
        with caplog.at_level("WARNING", logger="lm19.scan.protection"):
            result = _wait_for_err_clear(self._tester(cleared_at=1e9, error=4))
        assert caplog.records
        assert result == 4
        assert self.clock.now >= _ERR_POLL_TIMEOUT_S
        assert self.clock.now < _ERR_POLL_TIMEOUT_S + _ERR_POLL_INTERVAL_S

    def test_stop_callback_exits_early(self):
        """A stop asked for half a second in ends the wait at the next
        poll, with the error still standing."""
        result = _wait_for_err_clear(self._tester(cleared_at=1e9), timeout=15.0,
                                     stop=lambda: self.clock.now >= 0.5)
        assert result == 2
        assert self.clock.now < 0.5 + _ERR_POLL_INTERVAL_S

    def test_stop_never_fires_runs_normally(self):
        """A stop that is never asked for changes nothing."""
        result = _wait_for_err_clear(self._tester(cleared_at=1.0),
                                     stop=lambda: False)
        assert result == 0
        assert self.clock.now >= 1.0


@pytest.mark.usefixtures("no_waiting")
class TestRestoreHeaterAndWait:
    """Tests for _restore_heater_and_wait helper."""

    def test_heater_reaches_target(self):
        """Heater reaches Uh target within tolerance → returns."""
        client = _make_mock_client()
        client.get_param.side_effect = [
            10, 0,      # Uh raw → 1.0V (far from 6.3), Ih raw → 0.0A
            20, 0, 0,   # told again, it is on its way, and no error stands
            63, 0,      # Uh raw → 6.3V (at target)
        ]
        settings = ScanSettings(
            ua=ScanRange(0, 100, 10), ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(0, 0, 0), uh=6.3, ih=0.0, is_triode=True,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=1.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=0.1, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=1.0, ug2_retries=1,
            ia_samples=1, calibration=CalibrationData(),
        )
        events = []
        _restore_heater_and_wait(client, settings,
                                 progress=lambda e: events.append(e),
                                 stop=None)
        client.set_param.assert_any_call("Uh", 63)
        assert events == [{"event": SCAN_EVENT_HEATER_RESTORING, "uh": 2.0, "ih": 0.0}]

    def test_heater_ih_mode(self):
        """Ih-regulated heater reaches target → returns."""
        client = _make_mock_client()
        client.get_param.side_effect = [
            0,     # Uh
            10,    # Ih=0.10A (far)
            0,     # Uh
            30,    # Ih=0.30A (at target)
        ]
        settings = ScanSettings(
            ua=ScanRange(0, 100, 10), ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(0, 0, 0), uh=0.0, ih=0.3, is_triode=True,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=1.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=0.1, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=1.0, ug2_retries=1,
            ia_samples=1, calibration=CalibrationData(),
        )
        _restore_heater_and_wait(client, settings, progress=None, stop=None)
        client.set_param.assert_any_call("Ih", 30)


@pytest.mark.usefixtures("no_waiting")
class TestRestoreHeaterEdgeCases:
    """Edge cases for _restore_heater_and_wait."""

    def _make_settings(self, **kwargs):
        defaults = dict(
            ua=ScanRange(0, 100, 10), ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(0, 0, 0), uh=0.0, ih=0.0, is_triode=True,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=1.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=0.1, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=1.0, ug2_retries=1,
            ia_samples=1, calibration=CalibrationData(),
        )
        defaults.update(kwargs)
        return ScanSettings(**defaults)

    @patch("time.sleep")
    def test_no_heater_returns_immediately(self, mock_sleep):
        """uh=0, ih=0 → no set_param, no polling, returns instantly."""
        client = _make_mock_client()
        settings = self._make_settings(uh=0.0, ih=0.0)
        _restore_heater_and_wait(client, settings, progress=None, stop=None)
        client.set_param.assert_not_called()
        client.get_param.assert_not_called()
        mock_sleep.assert_not_called()

    @pytest.mark.parametrize("uh, ih, reads, back", [
        (6.3, 0.0, {"Uh": 10}, False), (6.3, 0.0, {"Uh": 63}, True),
        (6.3, 0.0, {"Uh": 59}, False), (0.0, 0.3, {"Ih": 27}, False), (0.0, 0.3, {"Ih": 29}, True)])
    def test_whether_it_came_back(self, quick, uh, ih, reads, back):
        """One that stands short of its level is not waited for: it says so,
        and where it stands. Its supply is on the move or nowhere, and three
        seconds at one place are enough to tell."""
        client = _make_mock_client(lambda name, real=False: reads.get(name, 0))
        settings = self._make_settings(uh=uh, ih=ih)
        if back:
            _restore_heater_and_wait(client, settings, progress=None, stop=None)
            assert quick[0] == 0.0
            return
        with pytest.raises(HeaterNotHeldError) as ended:
            _restore_heater_and_wait(client, settings, progress=None, stop=None)
        (raw,) = reads.values()
        assert (ended.value.told, ended.value.reads) == (max(uh, ih), pytest.approx(raw / (10 if uh else 100)))
        assert quick[0] == pytest.approx(2.5)

    def test_one_that_creeps_is_waited_for_so_long_and_no_longer(self, quick):
        client = _make_mock_client(lambda name, real=False: 10 + int(quick[0]) if name == "Uh" else 0)
        with pytest.raises(HeaterNotHeldError):
            _restore_heater_and_wait(client, self._make_settings(uh=6.3), progress=None, stop=None)
        assert quick[0] == pytest.approx(30.0, abs=0.5)

    @patch("time.monotonic")
    def test_stop_callback_aborts_wait(self, mock_time):
        """Stop callback → exits polling early."""
        mock_time.side_effect = [0.0, 0.5]
        client = _make_mock_client()
        client.get_param.return_value = 0
        settings = self._make_settings(uh=6.3)
        _restore_heater_and_wait(client, settings, progress=None,
                                 stop=lambda: True)
        assert client.get_param.call_count == 0


# ── a trip at any moment of a run ────────────────────────────────────

_HEATER_RAW = 63            # 6.3 V
_LOCKED_RAW = 2400          # -24 V
_HIGH = ("Ua", "Ug2")
# the modes of a scan, each in a few curves of a few points
_MODES: Dict[str, Dict] = {
    "no screen": dict(is_triode=True),
    "screen on the anode": dict(is_triode=False, ug2_track_ua=True,
                                ug2_offset=0),
    "screen of its own": dict(is_triode=False, ug2=ScanRange(50, 100, 50)),
}


_ANODE = 2                  # the second one of a double tube
_FIRST_ANODE = 1            # ... and where the tester goes back to


def _a_small_scan(mode: str, **more) -> ScanSettings:
    settings = dict(
        ua=ScanRange(50, 150, 50), ug1=ScanRange(-4, -2, 1),
        ug2=ScanRange(0, 0, 1), uh=6.3, ih=0.0, an=_ANODE, ia_samples=1,
        calibration=CalibrationData(), refine_enabled=False, ia_max_ma=180.0,
        ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0, ua_retries=3,
        ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0, ug1_retries=2,
        ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0, ug2_retries=3)
    settings.update(_MODES[mode], **more)
    return ScanSettings(**settings)


class _Tripping(IaRangeByValue):
    """A tester whose protection trips once, as the real one does: the anode
    and the screen go off, the grid to its lock, the selector back to the
    first anode and the heater off, and the error stands until somebody
    turns the knob. A voltage sent over it goes on and stays.

    The moments of a run are its commands to the anode, the screen and the
    grid and its readings. It trips at one of them, right ``before`` it (a
    command then puts its voltage on over the trip: the second of its two
    copies does) or right after.
    """

    def __init__(self, at: Optional[int] = None, before: bool = False) -> None:
        self.at, self.before = at, before
        self.moment = -1
        self.error = 0
        self.tripped = False
        self.holds = {"Ua": 0, "Ug2": 0, "Ug1": _LOCKED_RAW, "Uh": 0, "Ih": 0,
                      "An": 1}
        # what it was told, and how much of it before the knob was turned;
        # and what it was told to put on while its error stood
        self.told: List[Tuple[str, float]] = []
        self.knob_at: Optional[int] = None
        self.over_the_error: List[Tuple[str, int]] = []
        # the anode and the screen after every command
        self.stood: List[Tuple[int, int]] = []
        # which anode was read, at which heater
        self.read_at: List[Tuple[int, int, int]] = []

    def trip(self) -> None:
        self.tripped, self.error = True, 2
        self.holds.update(Ua=0, Ug2=0, Ug1=_LOCKED_RAW, An=_FIRST_ANODE,
                          Uh=0, Ih=0)

    def turn_the_knob(self) -> None:
        self.error, self.knob_at = 0, len(self.told)
        self.holds.update(Uh=0, Ih=0)

    def reopen(self) -> None:
        """(the port is as good as it was)"""

    @property
    def after(self) -> List[Tuple[str, float]]:
        """What it was told once the knob had been turned."""
        return [] if self.knob_at is None else self.told[self.knob_at:]

    def _at_this_moment(self, act: Callable[[], object]) -> object:
        self.moment += 1
        now = self.moment == self.at
        if now and self.before:
            self.trip()
        result = act()
        if now and not self.before:
            self.trip()
        return result

    def set_param(self, name: str, value: int) -> None:
        if self.error and name in _HIGH and value:
            self.over_the_error.append((name, value))
        self.told.append((name, value))
        if name in ("Ua", "Ug1", "Ug2"):
            self._at_this_moment(lambda: self.holds.update({name: value}))
        else:
            self.holds[name] = value
        self.stood.append((self.holds["Ua"], self.holds["Ug2"]))

    def get_snapshot(self):
        def read():
            if not self.error:
                self.read_at.append(
                    tuple(self.holds[name] for name in ("An", "Uh", "Ih")))
            return super(_Tripping, self).get_snapshot()

        return self._at_this_moment(read)

    def get_param(self, name: str, real: bool = False) -> int:
        if name == "Er":
            return self.error
        if name in ("Uh", "Ih") and real:
            # one supply: told a voltage, it gives the tube its current too
            fed = self.holds["Uh"] / 63 or self.holds["Ih"] / 30
            return round(fed * {"Uh": 63, "Ih": 30}[name])
        if name in self.holds:
            return self.holds[name]
        ma = max(0.0, self.holds["Ua"] / 20.0 - self.holds["Ug1"] / 100.0 + 4.0)
        return int(round(ma * 10.0 if name == "Ig2" else ma / IA_HW_SCALE))


class _User:
    """Asked what to do, they first press "Retry" at once, and then turn the
    knob of the tester and press it again; or they press something else."""

    def __init__(self, tester: _Tripping,
                 answers: Tuple[str, ...] = (COMM_RETRY, COMM_RETRY)) -> None:
        self.tester, self.answers = tester, list(answers)
        self.asked: List[str] = []
        # the anode and the screen while the question waits
        self.stands: List[Tuple[int, int]] = []
        # the last two commands before the first question
        self.told_last: List[Tuple[str, float]] = []

    def __call__(self, question: ScanQuestion) -> str:
        assert question.about == ASKS_ABOUT_A_TRIP and question.outputs_off
        self.asked.append(str(question.failure))
        self.told_last = self.told_last or self.tester.told[-2:]
        self.stands.append((self.tester.holds["Ua"], self.tester.holds["Ug2"]))
        if len(self.asked) == 2:
            self.tester.turn_the_knob()
        return self.answers.pop(0)


def _places(points: List[Dict]) -> List[Tuple[int, float, int]]:
    """Where the points were read: the anode, the grid and the screen."""
    return [(round(p["ua"]), round(p["ug1"], 1), round(p["ug2"]))
            for p in points]


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> List[float]:
    """Nobody waits in earnest for the knob. How long it was is kept."""
    now = [0.0]
    clock = SimpleNamespace(
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
        monotonic=lambda: now[0])
    monkeypatch.setattr("lm19.scan.protection.time", clock)
    # the waits of the protection that a stop ends; those of the outputs that
    # settle are not counted
    from lm19.scan import protection
    from lm19.scan.io import _interruptible_sleep

    def waits(seconds: float, stop: Optional[Callable[[], bool]]) -> bool:
        clock.sleep(seconds)
        return stop is not None and stop()

    assert protection._interruptible_sleep is _interruptible_sleep
    monkeypatch.setattr(protection, "_interruptible_sleep", waits)
    return now


@pytest.mark.usefixtures("quick")
@pytest.mark.parametrize("before", (False, True),
                         ids=("after the moment", "before it"))
@pytest.mark.parametrize("mode", _MODES)
class TestATripAtAnyMoment:
    """Whether a reading shows the trip or an output that does not settle,
    there is one way on. The run used to send the voltage again and leave it
    on the short while its question waited; and after "Retry" the heater
    stayed cold, and the rest of the scan was given up."""

    @staticmethod
    def _whole(mode: str) -> Tuple[_Tripping, List[Tuple[int, float, int]]]:
        """The run nothing happens in."""
        tester = _Tripping()
        points = run_scan(tester, _a_small_scan(mode))
        assert len(points) > 5 and not tester.tripped
        return tester, _places(points)

    def test_it_goes_on_once_the_knob_is_turned(self, mode: str,
                                                before: bool) -> None:
        whole, everywhere = self._whole(mode)
        for at in range(whole.moment + 1):
            tester = _Tripping(at, before)
            user = _User(tester)
            events: List[Dict] = []
            points = run_scan(tester, _a_small_scan(mode), on_comm_error=user,
                              progress=lambda said: events.append(said))
            where = (mode, before, at)
            assert tester.tripped, where
            if not user.asked:
                # the last thing of the run, and nothing came after it
                assert at >= whole.moment - 1, where
                continue
            # the question comes back until the knob is turned, names the
            # trip, and nothing stands on the tube while it waits
            assert len(user.asked) == 2, (where, user.asked)
            assert all("Hardware protection: OC:Ia" in said
                       for said in user.asked), (where, user.asked)
            assert user.stands == [(0, 0)] * 2, where
            # the screen went before the anode: above it, it takes the
            # current of the cathode
            assert user.told_last == [("Ug2", 0), ("Ua", 0)], where
            # nothing is sent over the error but what was on the line
            # with it
            assert len(tester.over_the_error) == 0, (where, tester.over_the_error)
            told = [said["event"] for said in events if "event" in said]
            assert told.count(SCAN_EVENT_HW_PROTECTION) == 1, where
            assert told.count(SCAN_EVENT_HW_PROTECTION_CLEARED) == 1, where
            # the anode the run measures on and the heater are back before
            # anything is read again
            assert tester.holds["Uh"] == _HEATER_RAW, where
            assert SCAN_EVENT_HEATER_LOST not in told, where
            assert set(tester.read_at) <= {(_ANODE, _HEATER_RAW, 0)}, where
            assert all(p["uh"] == pytest.approx(6.3) for p in points), where
            # what it measures then is what it would have measured
            got = _places(points)
            assert set(got) <= set(everywhere) and len(set(got)) == len(got), where
            # the grid is shut before the anode is put on again, and a
            # screen that hangs on the anode comes after it
            first = next((name for name, value in tester.after
                          if name == "Ug1" or (name in _HIGH and value)), "Ug1")
            assert first == "Ug1", (where, tester.after[:6])
            assert mode != "screen on the anode" or all(
                anode >= screen for anode, screen
                in tester.stood[tester.knob_at:]), where

    def test_one_curve_is_cut_short_and_says_so(self, mode: str,
                                                before: bool) -> None:
        """... and the ones after it are whole, on the way into it as in it.
        What was read of it before the trip stays, and nothing is read of it
        after. It was called complete in the summary and in the file, with no
        point at all too; one tripped on the way in stood as "the Pa limit",
        and took every curve after it along, over the answer of the user."""
        whole, read = _Tripping(), []

        def note(said: Dict) -> None:
            if "event" not in said:
                read.append((whole.moment, *_places([said])))

        run_scan(whole, _a_small_scan(mode), progress=note)
        assert len(read) > 5

        def curve_of(place: Tuple[int, float, int]) -> Tuple[float, int]:
            _ua, ug1, ug2 = place
            return ug1, 0 if mode == "screen on the anode" else ug2

        for at in range(whole.moment + 1):
            tester = _Tripping(at, before)
            user = _User(tester)
            events: List[Dict] = []
            points = _places(run_scan(tester, _a_small_scan(mode), on_comm_error=user,
                                      progress=lambda said: events.append(said)))
            if not user.asked:
                continue        # (the last thing of the run)
            lost = [place for _moment, place in read if place not in points]
            of = {curve_of(place) for place in lost}
            assert len(of) <= 1, (at, lost)
            assert points == [place for moment, place in read
                              if curve_of(place) not in of or moment < at
                              or (moment == at and not before)], at
            curves = events[-1]["curves"]
            assert events[-1]["event"] == SCAN_EVENT_SUMMARY
            cut = [curve for curve in curves if curve["status"] == CURVE_STATUS_TRIPPED]
            others = {curve["status"] for curve in curves if curve not in cut}
            assert others <= {CURVE_STATUS_COMPLETED}, (at, others)
            # (one that tripped between two curves, on the way to a level of
            # the screen, cut none)
            assert len(cut) == 1 or (not cut and not lost), (at, curves)
            assert sum(curve["points"] for curve in curves) == len(points), at
            told = [said.get("event") for said in events]
            assert told.count(SCAN_EVENT_CURVE_DONE) == len(curves), at

    def test_or_ends(self, mode: str, before: bool) -> None:
        whole, everywhere = self._whole(mode)
        told: List[Dict] = []
        run_scan(_Tripping(), _a_small_scan(mode), progress=told.append)
        all_curves = told[-1]["curves"]
        for at in range(0, whole.moment - 1):
            tester = _Tripping(at, before)
            user = _User(tester, (COMM_ABORT,))
            events: List[Dict] = []
            points = run_scan(tester, _a_small_scan(mode), on_comm_error=user, progress=events.append)
            summary = events[-1]
            assert isinstance(summary["ended_by"], ProtectionError) and summary["ended_by"].er == 2
            assert user.stands == [(0, 0)] and tester.over_the_error == []
            assert (tester.holds["Ua"], tester.holds["Ug2"]) == (0, 0)
            # it has the points it was shown to have, and says how each of its
            # curves ended: no other is begun
            assert _places(points) == _places([e for e in events if "event" not in e])
            assert set(_places(points)) < set(everywhere)
            curves = summary["curves"]
            assert sum(curve["points"] for curve in curves) == len(points), at
            ends = [curve["status"] for curve in curves]
            whole_ones = ends.count(CURVE_STATUS_COMPLETED)
            assert ends[:whole_ones] == [CURVE_STATUS_COMPLETED] * whole_ones, (at, ends)
            assert set(ends[whole_ones:]) <= {CURVE_STATUS_TRIPPED, CURVE_STATUS_USER_STOP}, (at, ends)
            assert ends.count(CURVE_STATUS_TRIPPED) <= 1 and len(ends) == len(all_curves), (at, ends)

    @pytest.mark.parametrize("cleared", (False, True))
    def test_a_stop_while_it_waits_is_heard(
            self, mode: str, before: bool, cleared: bool,
            quick: List[float]) -> None:
        """At once, and not a quarter of a minute later; also when the knob
        is turned at that very moment: nothing is put on again."""
        whole, _everywhere = self._whole(mode)
        tester = _Tripping(whole.moment // 2, before)
        stopped: List[bool] = []

        def user(_question: ScanQuestion) -> str:
            stopped.append(True)
            if cleared:
                tester.turn_the_knob()
            return COMM_RETRY

        events: List[Dict] = []
        points = run_scan(tester, _a_small_scan(mode), on_comm_error=user,
                          stop=lambda: bool(stopped), progress=events.append)
        assert len(stopped) == 1 and quick[0] < 1.0
        # it ends like any scan that was stopped: with the points it had
        assert _places(points) == _places([e for e in events if "event" not in e])
        assert events[-1]["curves"][-1]["status"] == CURVE_STATUS_USER_STOP
        assert [tester.holds[name] for name in ("Ua", "Ug2", "Uh")] == [0] * 3

    def test_one_that_closes_the_question_is_a_stop_too(
            self, mode: str, before: bool) -> None:
        """The answer comes back as "end" then: the run was ended by its user,
        and does not say that it ended over the trip."""
        whole, _everywhere = self._whole(mode)
        tester = _Tripping(whole.moment // 2, before)
        stopped: List[bool] = []

        def user(_question: ScanQuestion) -> str:
            stopped.append(True)
            return COMM_ABORT

        events: List[Dict] = []
        run_scan(tester, _a_small_scan(mode), on_comm_error=user,
                 stop=lambda: bool(stopped), progress=events.append)
        assert stopped == [True] and events[-1]["ended_by"] is None
        assert events[-1]["curves"][-1]["status"] == CURVE_STATUS_USER_STOP

    def test_one_from_before_the_question_asks_nobody(
            self, mode: str, before: bool) -> None:
        whole, _everywhere = self._whole(mode)
        tester = _Tripping(whole.moment // 2, before)
        user = _User(tester)
        stopped: List[bool] = []

        def progress(said: Dict) -> None:
            if said.get("event") == SCAN_EVENT_HW_PROTECTION:
                stopped.append(True)

        run_scan(tester, _a_small_scan(mode), on_comm_error=user,
                 progress=progress, stop=lambda: bool(stopped))
        assert stopped == [True] and user.asked == []
        assert [tester.holds[name] for name in ("Ua", "Ug2", "Uh")] == [0] * 3

    def test_nobody_to_ask(self, mode: str, before: bool) -> None:
        whole, _everywhere = self._whole(mode)
        tester = _Tripping(whole.moment // 2, before)
        with pytest.raises(ProtectionError, match="OC:Ia"):
            run_scan(tester, _a_small_scan(mode))
        assert (tester.holds["Ua"], tester.holds["Ug2"]) == (0, 0)

    def test_the_anode_is_given_its_way_from_zero(
            self, mode: str, before: bool,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """An output is waited for by the way it has to go: from where it
        stood before the trip that would be another one."""
        tester = _Tripping()
        monkeypatch.setattr("lm19.scan.io.time", SimpleNamespace(
            sleep=lambda seconds: tester.told.append(("wait", seconds))))
        settings = _a_small_scan(mode)
        settings.ua_settle_per_volt_s = 0.01
        run_scan(tester, settings)
        found = 0
        for at in range(tester.moment + 1):
            tester = _Tripping(at, before)
            run_scan(tester, settings, on_comm_error=_User(tester))
            put = next((at for at, (name, value) in enumerate(tester.after)
                        if name == "Ua" and value), None)
            if put is not None:
                found += 1
                (_ua, volts), waited = tester.after[put:put + 2]
                assert waited == ("wait", pytest.approx(volts * 0.01)), at
        assert found > 5


@pytest.mark.usefixtures("quick")
@pytest.mark.parametrize("mode", _MODES)
def test_an_error_that_has_gone_by_itself_is_not_named(mode: str) -> None:
    """The tester was too hot, and has cooled while it was still taking its
    outputs off: they do not go on, and no error stands with it. The window
    would say "reset on device"."""

    class Cooled(_Tripping):
        def __init__(self, at: Optional[int] = None) -> None:
            super().__init__(at)
            self.takes_off = 3      # (as often as an output is sent)

        def trip(self) -> None:
            super().trip()
            self.error = 0

        def set_param(self, name: str, value: int) -> None:
            super().set_param(name, value)
            if self.tripped and self.takes_off and name in _HIGH and value:
                self.takes_off -= 1
                self.holds[name] = 0

    whole = _Tripping()
    everywhere = _places(run_scan(whole, _a_small_scan(mode)))
    found = 0
    for at in range(whole.moment + 1):
        tester = Cooled(at)
        user = _User(tester, (COMM_RETRY,))
        events: List[Dict] = []
        points = run_scan(tester, _a_small_scan(mode), on_comm_error=user,
                          progress=lambda said: events.append(said))
        if not user.asked:
            continue            # (the heater was missed before an output was)
        found += 1
        assert len(user.asked) == 1 and "setpoint=0.0" in user.asked[0], at
        told = [said["event"] for said in events if "event" in said]
        assert SCAN_EVENT_HW_PROTECTION not in told, at
        assert told.count(SCAN_EVENT_HW_PROTECTION_CLEARED) == 1, at
        assert tester.holds["Uh"] == _HEATER_RAW, at
        assert set(_places(points)) <= set(everywhere), at
    assert found > 2


@pytest.mark.usefixtures("quick")
class TestWhatATripTakesOff:
    """... comes back, whoever had put it there, and as it was."""

    #: a tester that sets its heater as wrongly as it reads it: told 6.3 V
    #: and showing them, it has 5.67 on the tube
    GAIN, OFFSET = 1.2, -0.5

    @pytest.mark.parametrize("held", ({"Uh": 63}, {"Ih": 30}, {}),
                             ids=("volts", "amperes", "none"))
    @pytest.mark.parametrize("corrected", (False, True))
    def test_a_heater_the_run_did_not_put_on(self, held: Dict[str, int],
                                             corrected: bool) -> None:
        """Without a preheat of its own the run leaves the heater as it
        finds it. After a trip it was gone, and twelve points of fourteen
        were taken on a tube that cooled."""
        calibration = CalibrationData()
        if corrected:
            for channel in ("uh", "ih"):
                calibration.set_channel(channel, "set", self.GAIN, self.OFFSET)
                calibration.set_channel(channel, "read", 1.0 / self.GAIN,
                                        -self.OFFSET / self.GAIN)
        settings = _a_small_scan("no screen", uh=0.0, ih=0.0,
                                 calibration=calibration)
        heater = {"Uh": 0, "Ih": 0, **held}
        found = 0
        whole = _Tripping()
        whole.holds.update(heater)
        everywhere = _places(run_scan(whole, settings))
        assert [name for name, _value in whole.told if name in heater] == []
        for at in range(whole.moment):
            tester = _Tripping(at)
            tester.holds.update(heater)
            user = _User(tester)
            points = run_scan(tester, settings, on_comm_error=user)
            assert len(user.asked) == 2, at
            assert {name: tester.holds[name] for name in heater} == heater, at
            assert {read[1:] for read in tester.read_at} <= {
                (heater["Uh"], heater["Ih"])}, at
            assert set(_places(points)) <= set(everywhere), at
            found += bool(points)
        assert found > 5

    class _Heated(_Tripping):
        """... whose answers about its heater are spoiled or lost: *says*
        is what it gives for the setpoint, in turn, and then what it holds
        (None: no answer)."""

        def __init__(self, at: Optional[int], says: Tuple[Optional[int], ...],
                     flows: bool = True, **holds: int) -> None:
            super().__init__(at)
            self.holds.update(holds)
            self.says, self.flows = list(says), flows

        def get_param(self, name: str, real: bool = False) -> int:
            if name in ("Uh", "Ih"):
                if real and not self.flows and not self.tripped:
                    return 0
                if not real and self.says and self.holds[name]:
                    answer = self.says.pop(0)
                    if answer is None:
                        raise ValueError("Invalid response: ''")
                    return answer
            return super().get_param(name, real)

    @pytest.mark.parametrize("says", (
        (93,), (6,), (0,), (None,), (93, None), (63, 93), (93, 6)))
    def test_one_answer_about_it_is_not_believed(
            self, says: Tuple[Optional[int], ...]) -> None:
        """63 that came as 93 put 9.3 V on a tube of 6.3 V, to the end of the
        scan and after it; 6 left it cold; a lost one ended the scan at its
        start."""
        tester = self._Heated(35, says, Uh=_HEATER_RAW)
        points = run_scan(tester, _a_small_scan("no screen", uh=0.0),
                          on_comm_error=_User(tester))
        assert len(points) > 5 and tester.holds["Uh"] == _HEATER_RAW
        assert {read[1] for read in tester.read_at} == {_HEATER_RAW}

    def test_a_tester_that_never_says_is_scanned_all_the_same(self) -> None:
        tester = self._Heated(None, (None,) * 20, Uh=_HEATER_RAW)
        whole = _Tripping()
        assert _places(run_scan(tester, _a_small_scan("no screen", uh=0.0))
                       ) == _places(run_scan(whole, _a_small_scan("no screen")))

    @pytest.mark.parametrize("holds, flows", (
        ({"Ih": 30}, False),        # nothing on the terminals
        ({"Uh": 3}, True),          # what is called lost is not on
        ({"Ih": 1}, True)))
    def test_a_setpoint_with_nothing_there_is_no_heater(
            self, holds: Dict[str, int], flows: bool) -> None:
        """The tube is heated from elsewhere: a scan that went through was
        given up, its "heater lost", before the first point."""
        events: List[Dict] = []
        points = run_scan(self._Heated(None, (), flows, **holds),
                          _a_small_scan("no screen", uh=0.0),
                          progress=lambda said: events.append(said))
        assert len(points) == 9
        assert SCAN_EVENT_HEATER_LOST not in [
            said.get("event") for said in events]

    @staticmethod
    def _a_wire_that_comes_off() -> Tuple[List[Dict], List[Dict]]:
        """A heater that goes after the first point: the points of the run
        and what it told."""
        tester = _Tripping()
        tester.holds["Uh"] = _HEATER_RAW
        told: List[Dict] = []

        def progress(said: Dict) -> None:
            told.append(said)
            if said.get("event") is None:
                tester.holds["Uh"] = 0

        return run_scan(tester, _a_small_scan("no screen", uh=0.0),
                        progress=progress), told

    def test_a_heater_that_goes_is_missed_then_too(self) -> None:
        points, told = self._a_wire_that_comes_off()
        assert len(points) == 1
        assert [said.get("event") for said in told].count(SCAN_EVENT_HEATER_LOST) == 1
        assert [curve["points"] for curve in told[-1]["curves"]] == [1, 0, 0]

    def test_and_its_curves_do_not_say_that_the_user_stopped_them(self) -> None:
        """Nobody did, and what is left of the scan is kept with these words:
        neither is a curve of one point complete."""
        _points, told = self._a_wire_that_comes_off()
        ended = [curve["status"] for curve in told[-1]["curves"]]
        assert not {CURVE_STATUS_USER_STOP, CURVE_STATUS_COMPLETED} & set(ended), ended

    @pytest.mark.parametrize("mode", _MODES)
    def test_the_grid_wherever_the_next_curve_is(self, mode: str) -> None:
        """Curves 0.2 V apart up to 0 V: after a trip the run took the grid
        to be at 0, next to the curve before, and did not command it; the
        last curve was taken at the -24 V of the tester."""
        settings = _a_small_scan(mode, ug1=ScanRange(-0.4, 0.0, 0.2))
        whole = _Tripping()
        everywhere = _places(run_scan(whole, settings))
        assert {ug1 for _ua, ug1, _ug2 in everywhere} == {-0.4, -0.2, 0.0}
        for at in range(whole.moment + 1):
            tester = _Tripping(at)
            points = run_scan(tester, settings, on_comm_error=_User(tester))
            assert set(_places(points)) <= set(everywhere), at


@pytest.mark.usefixtures("quick")
class TestATesterThatIsSilentWhileItIsWaitedFor:
    """An answer is lost, or the tester is switched off and on, which clears
    its error as the knob does. The run used to end there: "Invalid
    response: ''"."""

    class _Silent(_Tripping):
        """... for some of the questions after the trip. The error has gone
        when it answers again."""

        def __init__(self, at: int, about: Tuple[str, ...], first: int,
                     last: int) -> None:
            super().__init__(at)
            self.about, self.silence = about, range(first, last)
            self.questions = 0
            self.waited_for = False

        def get_param(self, name: str, real: bool = False) -> int:
            if self.waited_for and name in self.about:
                self.questions += 1
                if self.questions in self.silence:
                    raise ValueError("Invalid response: ''")
                if self.questions >= self.silence.stop and self.error:
                    self.turn_the_knob()
            return super().get_param(name, real)

    @pytest.mark.parametrize("about, first, last", (
        (("Er",), 1, 2), (("Er",), 1, 9), (("Er",), 2, 4),
        (("Uh", "Ih"), 1, 2), (("Uh", "Ih"), 1, 6)))
    def test_it_is_asked_again(self, about: Tuple[str, ...], first: int,
                               last: int) -> None:
        tester = self._Silent(35, about, first, last)
        asked: List[ScanQuestion] = []

        def user(question: ScanQuestion) -> str:
            asked.append(question)
            if "Er" not in about:
                tester.turn_the_knob()
            tester.waited_for = True
            return COMM_RETRY

        points = run_scan(tester, _a_small_scan("no screen"),
                          on_comm_error=user)
        assert len(asked) == 1 and tester.questions >= last
        assert len(points) > 5 and tester.holds["Uh"] == _HEATER_RAW

    def test_one_that_stays_silent_has_cleared_nothing(
            self, quick: List[float]) -> None:
        tester = self._Silent(35, ("Er",), 1, 10_000)
        asked: List[str] = []

        def user(question: ScanQuestion) -> str:
            asked.append(question.about)
            tester.waited_for = True
            return COMM_RETRY if len(asked) < 3 else COMM_ABORT

        _points, ended_by = _run_to_its_end(tester, _a_small_scan("no screen"), on_comm_error=user)
        # (it is asked about, and ended over, as what it is by then: a tester
        # that is silent)
        assert asked == [ASKS_ABOUT_A_TRIP, ASKS_ABOUT_THE_LINK, ASKS_ABOUT_THE_LINK]
        assert isinstance(ended_by, TimeoutError)
        assert quick[0] == pytest.approx(
            _ERR_POLL_TIMEOUT_S + _LINK_ANSWERS_WITHIN_S, abs=1.0)
        assert tester.over_the_error == [] and tester.holds["Uh"] == 0


class _Unplugged(_Tripping):
    """A tester whose link is lost at one of the moments of a run. With its
    ``answers`` lost it still obeys; with the cable out nothing reaches it.
    It may have been switched off and on by the time it answers again."""

    def __init__(self, at: int, *, obeys: bool, restarted: bool = False) -> None:
        super().__init__(at)
        self.obeys, self.restarted = obeys, restarted
        self.lost = False

    def trip(self) -> None:         # (what happens at the moment)
        self.tripped = self.lost = True

    def back(self) -> None:
        self.lost = False
        if self.restarted:
            self.holds.update(Ua=0, Ug2=0, Ug1=0, An=_FIRST_ANODE, Uh=0, Ih=0)
        self.knob_at = len(self.told)

    def flush_input(self) -> None:
        pass

    def reopen(self) -> None:
        pass

    def set_param(self, name: str, value: int) -> None:
        if self.lost and not self.obeys:
            raise SerialException("the port has gone")
        super().set_param(name, value)

    def get_param(self, name: str, real: bool = False) -> int:
        if self.lost:
            raise (ValueError("Invalid response: ''") if self.obeys
                   else SerialException("the port has gone"))
        return super().get_param(name, real)


@pytest.fixture
def no_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    """... between the attempts the run makes by itself."""
    monkeypatch.setattr("lm19.scan.io.time", SimpleNamespace(sleep=lambda _seconds: None))


@pytest.mark.usefixtures("quick", "no_pause")
@pytest.mark.parametrize("restarted", (False, True), ids=("the same", "restarted"))
@pytest.mark.parametrize("obeys", (True, False), ids=("no answers", "no cable"))
@pytest.mark.parametrize("mode", _MODES)
class TestALinkLostAtAnyMoment:
    """The question of it stood with the tube at its point for as long as
    nobody answered - and the box closed the window, its emergency stop too.
    What went on after it read the same point again."""

    def test_the_tube_is_off_while_it_is_asked_about(
            self, mode: str, obeys: bool, restarted: bool) -> None:
        whole = _Tripping()
        everywhere = _places(run_scan(whole, _a_small_scan(mode)))
        asked_at_all = 0
        for at in range(whole.moment):
            tester = _Unplugged(at, obeys=obeys, restarted=restarted)
            stood: List[Tuple[int, int]] = []
            asked: List[ScanQuestion] = []

            def user(question: ScanQuestion) -> str:
                asked.append(question)
                stood.append((tester.holds["Ua"], tester.holds["Ug2"]))
                if len(asked) == 2:
                    tester.back()           # (at first it is not back yet)
                return COMM_RETRY

            events: List[Dict] = []
            points = run_scan(tester, _a_small_scan(mode), on_comm_error=user,
                              progress=lambda said: events.append(said))
            where = (mode, obeys, at)
            if not asked:
                continue
            asked_at_all += 1
            assert [question.about for question in asked] == [ASKS_ABOUT_THE_LINK] * 2, where
            # off where the tester still hears, and never called off without
            # its word
            assert stood == [(0, 0)] * 2 or not obeys, (where, stood)
            assert not any(question.outputs_off for question in asked), where
            # then: off for certain, the grid shut before anything is on
            # again, the anode of the run and the heater as they were
            first = next((name for name, value in tester.after
                          if name == "Ug1" or (name in _HIGH and value)), "Ug1")
            assert first == "Ug1", (where, tester.after[:8])
            assert tester.after[:2] == [("Ug2", 0), ("Ua", 0)], where
            assert set(tester.read_at) <= {(_ANODE, _HEATER_RAW, 0)}, where
            places = _places(points)
            assert set(places) <= set(everywhere) and len(set(places)) == len(places), where
            # one curve is cut short, and says so
            curves = events[-1]["curves"]
            cut = [curve for curve in curves if curve["status"] == CURVE_STATUS_LINK_LOST]
            lost = {place[1:] for place in everywhere if place not in places}
            assert len(cut) == 1 or (not cut and not lost), (where, curves)
            assert {curve["status"] for curve in curves if curve not in cut} <= {
                CURVE_STATUS_COMPLETED}, where
            assert SCAN_EVENT_HEATER_LOST not in [said.get("event") for said in events], where
        assert asked_at_all > 10

    def test_or_the_run_ends_with_it(
            self, mode: str, obeys: bool, restarted: bool) -> None:
        tester = _Unplugged(20, obeys=obeys, restarted=restarted)
        _points, ended_by = _run_to_its_end(
            tester, _a_small_scan(mode), on_comm_error=lambda question: COMM_ABORT)
        assert isinstance(ended_by, ValueError if obeys else SerialException)
        assert not obeys or (tester.holds["Ua"], tester.holds["Ug2"]) == (0, 0)


class _ThroughANewPort(_Unplugged):
    """... whose adapter was pulled out: it is heard again only through a port
    opened after it is back."""

    def __init__(self, at: int, *, obeys: bool) -> None:
        super().__init__(at, obeys=obeys)
        self.port_is_dead = False
        self.opened = 0

    def trip(self) -> None:
        super().trip()
        self.port_is_dead = True

    def reopen(self) -> None:
        self.opened += 1
        if self.lost and not self.obeys:
            raise SerialException("could not open the port")
        self.port_is_dead = self.lost

    def set_param(self, name: str, value: int) -> None:
        if self.port_is_dead and not self.obeys:
            raise SerialException("the port has gone")
        super().set_param(name, value)

    def get_param(self, name: str, real: bool = False) -> int:
        if self.port_is_dead and not self.lost:
            raise SerialException("the port has gone")
        return super().get_param(name, real)


@pytest.mark.usefixtures("quick", "no_pause")
@pytest.mark.parametrize("obeys", (True, False), ids=("no answers", "no cable"))
class TestALineThatIsBackUnderTheQuestion:
    """A tester that nothing reaches keeps the tube at its point, and the
    question about it may wait for an hour. The line may be back long before
    that: whoever waits for the answer can take the tube off then."""

    _MODE, _AT = "screen of its own", 20

    def test_the_tube_is_taken_off_without_an_answer(self, obeys: bool) -> None:
        tester = _ThroughANewPort(self._AT, obeys=obeys)
        confirmed: List[bool] = []
        stood: List[Tuple[int, int]] = []

        def user(question: ScanQuestion) -> str:
            assert question.about == ASKS_ABOUT_THE_LINK and not question.outputs_off
            for _ in range(2):
                confirmed.append(question.take_off())
                stood.append((tester.holds["Ua"], tester.holds["Ug2"]))
                tester.back()
            return COMM_ABORT

        run_scan(tester, _a_small_scan(self._MODE), on_comm_error=user)
        assert confirmed == [False, True]
        assert stood[1] == (0, 0)
        assert obeys or stood[0] != (0, 0)      # nothing had reached it

    def test_not_after_a_stop(self, obeys: bool) -> None:
        """The window may have let the port go by then: it is not opened
        behind its back, and the tester is left as it stands."""
        tester = _ThroughANewPort(self._AT, obeys=obeys)
        stopped: List[bool] = []

        def user(question: ScanQuestion) -> str:
            tester.back()
            stopped.append(True)
            before = (tester.opened, len(tester.told))
            assert question.take_off() is False
            assert (tester.opened, len(tester.told)) == before
            return COMM_ABORT

        run_scan(tester, _a_small_scan(self._MODE), on_comm_error=user,
                 stop=lambda: bool(stopped))
        assert stopped == [True]


@pytest.mark.usefixtures("quick", "no_pause")
class TestWhatComesOfTheAnswer:
    """The user says go on; the tester has the last word about it."""

    _MODE, _AT = "screen of its own", 20

    @staticmethod
    def _run(tester: _Tripping, user: Callable[[ScanQuestion], str],
             ) -> Tuple[List[Dict], List[ScanQuestion]]:
        asked: List[ScanQuestion] = []

        def answer(question: ScanQuestion) -> str:
            asked.append(question)
            return user(question) if len(asked) < 5 else COMM_ABORT

        return run_scan(tester, _a_small_scan(TestWhatComesOfTheAnswer._MODE),
                        on_comm_error=answer), asked

    @pytest.mark.parametrize("obeys", (True, False), ids=("no answers", "no cable"))
    def test_a_link_that_was_lost_is_opened_anew(self, obeys: bool) -> None:
        """An adapter plugged in again is heard through a new port alone:
        through the old one the question came back for ever."""
        tester = _ThroughANewPort(self._AT, obeys=obeys)
        points, asked = self._run(tester, lambda _question: tester.back() or COMM_RETRY)
        assert [question.about for question in asked] == [ASKS_ABOUT_THE_LINK]
        assert len(points) > 5

    def test_one_that_cannot_be_opened_yet_is_asked_about_again(self) -> None:
        """The user was quicker with the button than with the cable."""
        tester = _ThroughANewPort(self._AT, obeys=False)
        asked_so_far: List[int] = []

        def user(_question: ScanQuestion) -> str:
            asked_so_far.append(tester.opened)
            if len(asked_so_far) == 2:
                tester.back()
            return COMM_RETRY

        points, asked = self._run(tester, user)
        assert [question.about for question in asked] == [ASKS_ABOUT_THE_LINK] * 2
        assert tester.opened >= 2 and len(points) > 5

    def test_a_tester_that_is_back_with_an_error_is_asked_about_that(self) -> None:
        """Its protection tripped while nobody heard it: that is what stands
        in the way now, and what the run ends with."""
        tester = _Unplugged(self._AT, obeys=True)

        def back_with_a_trip(_question: ScanQuestion) -> str:
            tester.back()
            tester.error = 2
            return COMM_RETRY

        asked: List[ScanQuestion] = []

        def user(question: ScanQuestion) -> str:
            asked.append(question)
            return back_with_a_trip(question) if len(asked) == 1 else COMM_ABORT

        _points, ended_by = _run_to_its_end(tester, _a_small_scan(self._MODE), on_comm_error=user)
        assert [question.about for question in asked] == [ASKS_ABOUT_THE_LINK, ASKS_ABOUT_A_TRIP]
        assert asked[1].failure is ended_by and ended_by.er == 2

    def test_one_that_is_lost_on_the_way_back_is_asked_about_again(self) -> None:
        """The knob is turned, and the port fails under the first command
        after it: a lost link like any other, not the end of the scan."""

        class _LostAgain(_Tripping):
            left = 1

            def set_param(self, name: str, value: int) -> None:
                if name == "An" and self.knob_at is not None and self.left:
                    self.left -= 1
                    raise SerialException("the port has gone")
                super().set_param(name, value)

            def reopen(self) -> None:
                pass

        tester = _LostAgain(self._AT)
        points, asked = self._run(tester, lambda question: (
            tester.turn_the_knob() if question.about == ASKS_ABOUT_A_TRIP else None) or COMM_RETRY)
        assert [question.about for question in asked] == [
            ASKS_ABOUT_A_TRIP, ASKS_ABOUT_THE_LINK]
        assert tester.left == 0 and len(points) > 5


class TestTheHeaterAfterATrip:
    """The run went on with whatever the heater had come to in half a minute,
    and with a cathode that had been cooling all the while: neither was said."""

    WARMUP_S = 60.0

    class _Slow(_Tripping):
        """... whose heater comes back to *level* of what it is told."""

        def __init__(self, at: int, level: float = 1.0) -> None:
            super().__init__(at)
            self.level = level

        def get_param(self, name: str, real: bool = False) -> int:
            value = super().get_param(name, real)
            return round(value * self.level) if name == "Uh" and real and self.knob_at else value

    def _run(self, tester: _Tripping, quick: List[float], *, away_s: float,
             stop: Optional[Callable[[], bool]] = None) -> Tuple[List[Dict], List[Dict]]:
        events: List[Dict] = []

        def user(_question: ScanQuestion) -> str:
            quick[0] += away_s                  # they look for the short
            tester.turn_the_knob()
            return COMM_RETRY

        def progress(said: Dict) -> None:
            events.append({**said, "at": quick[0]})

        tester.holds["Uh"] = _HEATER_RAW     # (the tube is warm as it begins)
        points = run_scan(tester, _a_small_scan("no screen", warmup_s=self.WARMUP_S),
                          on_comm_error=user, progress=progress, stop=stop)
        return points, events

    @pytest.fixture(autouse=True)
    def _one_clock(self, quick: List[float], monkeypatch: pytest.MonkeyPatch) -> None:
        clock = SimpleNamespace(sleep=lambda seconds: quick.__setitem__(0, quick[0] + seconds),
                                monotonic=lambda: quick[0])
        monkeypatch.setattr("lm19.scan.runner.time", clock)
        monkeypatch.setattr("lm19.scan.io.time", clock)

    def _one_that_does_not_come_back(
            self, quick: List[float]) -> Tuple[_Slow, List[Dict], List[Dict]]:
        """The tester, the points of the run and what it told. The trip is
        late enough for a curve to have its points."""
        whole = _Tripping()
        run_scan(whole, _a_small_scan("no screen"))
        tester = self._Slow(3 * whole.moment // 4, level=0.6)
        return (tester, *self._run(tester, quick, away_s=5.0))

    def test_one_that_does_not_come_back_ends_the_run(self, quick: List[float]) -> None:
        """At a third of its voltage the tube reads as a worn one."""
        tester, points, events = self._one_that_does_not_come_back(quick)
        summary = events[-1]
        lost = summary["ended_by"]
        assert (lost.told, lost.reads) == (6.3, pytest.approx(0.6 * 6.3, abs=0.1))
        assert [e.get("event") for e in events].count(SCAN_EVENT_HEATER_LOST) == 1
        # nothing was read on it, and nothing put on
        read_after = [read for read in tester.read_at if read[1] != _HEATER_RAW]
        assert read_after == [] and not any(
            value for name, value in tester.after if name in _HIGH)
        # the curve before the trip is whole, and is told so; how the one
        # after it ended is asked below
        assert [(curve["points"], curve["status"]) for curve in summary["curves"]][:2] == [
            (3, CURVE_STATUS_COMPLETED), (0, CURVE_STATUS_TRIPPED)]
        assert len(points) == 3

    def test_and_the_curves_left_do_not_say_that_the_user_stopped_them(
            self, quick: List[float]) -> None:
        _tester, _points, events = self._one_that_does_not_come_back(quick)
        left = events[-1]["curves"][2:]
        assert [curve["points"] for curve in left] == [0]
        assert CURVE_STATUS_USER_STOP not in {curve["status"] for curve in left}

    @pytest.mark.parametrize("away_s, given_s", [(5.0, 5.0), (40.0, 40.0), (600.0, WARMUP_S)])
    def test_the_tube_is_given_as_long_as_it_was_without(
            self, quick: List[float], away_s: float, given_s: float) -> None:
        """... and no longer than its warm-up."""
        tester = self._Slow(35)
        _points, events = self._run(tester, quick, away_s=away_s)
        left = [e["remaining_s"] for e in events if "remaining_s" in e]
        assert left[0] == pytest.approx(given_s, abs=1.0)
        assert left == sorted(left, reverse=True) and 0 < left[-2] <= 1.0 and left[-1] == 0
        cleared = next(e for e in events if e.get("event") == SCAN_EVENT_HW_PROTECTION_CLEARED)
        first = next(e for e in events if "remaining_s" in e)
        assert cleared["at"] - first["at"] == pytest.approx(given_s, abs=1.0)

    def test_and_not_for_the_time_it_was_scanned_before(
            self, quick: List[float]) -> None:
        """The trip comes later in the scan than a whole warm-up takes: the
        cathode was hot up to the reading before it."""
        tester, reading_s, away_s = self._Slow(35), 10.0, 5.0
        read = tester.get_snapshot

        def takes_its_time() -> object:
            quick[0] += reading_s
            return read()

        tester.get_snapshot = takes_its_time    # type: ignore[method-assign]
        _points, events = self._run(tester, quick, away_s=away_s)
        tripped = next(e for e in events
                       if e.get("event") == SCAN_EVENT_HW_PROTECTION)
        assert tripped["at"] > self.WARMUP_S
        given_s = next(e["remaining_s"] for e in events if "remaining_s" in e)
        assert given_s <= away_s + 2 * reading_s < self.WARMUP_S

    def test_a_stop_ends_the_wait(self, quick: List[float]) -> None:
        stopped: List[float] = []
        tester = self._Slow(35)
        original = tester.turn_the_knob

        def turned() -> None:
            original()
            stopped.append(quick[0])

        tester.turn_the_knob = turned       # type: ignore[method-assign]
        self._run(tester, quick, away_s=600.0,
                  stop=lambda: bool(stopped) and quick[0] > stopped[0] + 3.0)
        assert quick[0] - stopped[0] < 5.0
        assert not any(value for name, value in tester.after if name in _HIGH)

    def test_a_heater_that_never_went_off_is_not_waited_for(
            self, quick: List[float]) -> None:
        """The link was lost, and the tester stood on as it was."""
        tester = _Unplugged(35, obeys=True)
        tester.holds["Uh"] = _HEATER_RAW
        events: List[Dict] = []

        def user(_question: ScanQuestion) -> str:
            quick[0] += 600.0
            tester.back()
            return COMM_RETRY

        run_scan(tester, _a_small_scan("no screen", warmup_s=self.WARMUP_S),
                 on_comm_error=user, progress=lambda said: events.append(said))
        assert not any("remaining_s" in said for said in events)
        assert SCAN_EVENT_HW_PROTECTION_CLEARED in [said.get("event") for said in events]


@pytest.mark.usefixtures("quick")
class TestAnErrorFromBeforeTheScan:
    """The trip was in Manual an hour ago, and nobody has turned the knob."""

    @pytest.mark.parametrize("mode", _MODES)
    def test_nothing_is_put_on_over_it(self, mode: str) -> None:
        tester = _Tripping()
        tester.trip()
        user = _User(tester, (COMM_ABORT,))
        points, ended_by = _run_to_its_end(tester, _a_small_scan(mode), on_comm_error=user)
        assert points == [] and isinstance(ended_by, ProtectionError) and "OC:Ia" in str(ended_by)
        assert tester.over_the_error == [] and user.stands == [(0, 0)]
