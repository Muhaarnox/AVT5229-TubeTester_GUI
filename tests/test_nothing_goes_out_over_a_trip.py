"""After its protection has tripped the tester takes its outputs off, keeps the
error until somebody turns its knob - and obeys whatever it is sent meanwhile.
The anode trips no second time: the voltage stands on the short.

The runs ask for the error before every command. Here everything else that
feeds the tube: the buttons and fields of the Manual and Calibration tabs, the
heater fields of the window, and the preheat, which went up its ramp over a
tripped heater, nineteen commands, and counted the warm-up to its end.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import pytest
from PySide6.QtWidgets import QMessageBox

from app.calibration_tab import _CHANNEL_ROWS, CalibrationTab
from app.main_window import MainWindow
from app.manual_tab import ManualTab
from app.trip_words import names_of_the_error, why_nothing_is_put_on
from app.workers import PreheatWorker
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.protocol import ERR_OVERIA, ERR_OVERIH, encode_ih, encode_uh
from lm19.safe_reset import (
    FEEDING_OUTPUTS,
    HEATER_OUTPUTS,
    HV_OUTPUTS,
    OUTPUT_GRID,
    ResetOutcome,
)
from tests._fake_device import FIRST_ANODE, HoldsWhatItIsTold

pytestmark = pytest.mark.usefixtures("qapp")

ROOT = Path(__file__).resolve().parents[1]
# a figure for the field of each output
PUT = {"Ua": 100.0, "Ug2": 90.0, "Uh": 6.3, "Ih": 0.3}


class _Tester(HoldsWhatItIsTold):
    """... with an error standing, or one that comes as it takes a command:
    between its two copies, so that the second puts the setpoint back."""

    def __init__(self, error: int = 0, trips_at: Optional[str] = None,
                 silent: bool = False) -> None:
        super().__init__()
        self.error, self.trips_at, self.silent = error, trips_at, silent

    def trip(self, error: int) -> None:
        self.error = error
        self.sets.update(Ua=0, Ug2=0, Uh=0, Ih=0, An=FIRST_ANODE)

    def set_param(self, name: str, value: int) -> None:
        super().set_param(name, value)
        if name == self.trips_at and value:
            self.trips_at = None
            self.trip(ERR_OVERIA)
            self.sets[name] = value

    def ask_setpoint(self, name: str) -> int:
        if self.silent:
            raise ValueError("Invalid response: ''")
        return self.error if name == "Er" else super().ask_setpoint(name)

    def get_param(self, name: str, real: bool = False) -> int:
        if real and name == "Ih" and self.sets.get("Uh"):
            return encode_ih(0.76)          # (what the heater draws at its voltage)
        return self.ask_setpoint(name)

    def fed(self) -> List[Tuple[str, int]]:
        """What was sent to put anything on the tube."""
        return [(name, value) for name, value in self.writes
                if name in FEEDING_OUTPUTS and value]


@pytest.fixture
def said(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    texts: List[str] = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(
        lambda _parent, _title, text, *_a, **_k: texts.append(text)))
    return texts


# ── everything that sends one figure ───────────────────────────────────

class _Sender:
    """One of them on a tester: how an output is fed by it, and what it said
    of a failed write."""

    def __init__(self, feed: Callable[[str], None], failed: List[str]) -> None:
        self.feed, self.failed = feed, failed


def _manual(tester: _Tester) -> _Sender:
    failed: List[str] = []
    tab = ManualTab(
        get_client=lambda: tester, get_app_config=AppConfig,
        get_calibration=CalibrationData, get_write_locked=lambda: False,
        on_add_to_main_plot=lambda _points: None,
        on_write_failed=lambda channel, _why: failed.append(channel), get_hw_busy=lambda: None)

    def feed(name: str) -> None:
        getattr(tab, f"{name.lower()}_spin").setValue(PUT[name])
        getattr(tab, f"_set_{name.lower()}")()
    return _Sender(feed, failed)


def _calibration(button: str) -> Callable[[_Tester], _Sender]:
    def made(tester: _Tester) -> _Sender:
        tab = CalibrationTab(
            get_client=lambda: tester, get_calibration=CalibrationData,
            app_config=AppConfig(), get_write_locked=lambda: False, get_hw_busy=lambda: None)

        def feed(name: str) -> None:
            tab.coeff_table.setCurrentCell(
                _CHANNEL_ROWS.index((name.lower(), "read")), 0)
            tab.test_spin.setValue(PUT[name])
            getattr(tab, button).click()
        return _Sender(feed, [])
    return made


SENDERS: Dict[str, Callable[[_Tester], _Sender]] = {
    "Manual": _manual,
    "Calibration, calibrated": _calibration("test_set_btn"),
    "Calibration, raw": _calibration("test_raw_btn")}


@pytest.mark.parametrize("name", FEEDING_OUTPUTS)
@pytest.mark.parametrize("sender", SENDERS)
class TestAButtonThatFeedsTheTube:

    def test_does_not_over_an_error_and_says_why(
            self, sender: str, name: str, said: List[str]) -> None:
        tester = _Tester(error=ERR_OVERIA)
        SENDERS[sender](tester).feed(name)
        assert tester.fed() == []
        assert said == [why_nothing_is_put_on(ERR_OVERIA)]
        assert names_of_the_error(ERR_OVERIA) in said[0]

    def test_does_without_one(self, sender: str, name: str, said: List[str]) -> None:
        """The control: the same press, the same figure."""
        tester = _Tester()
        SENDERS[sender](tester).feed(name)
        assert [channel for channel, _value in tester.fed()] == [name]
        assert tester.sets[name] > 0 and said == []

    def test_what_its_own_command_put_back_over_a_trip_is_taken_off(
            self, sender: str, name: str, said: List[str]) -> None:
        tester = _Tester(trips_at=name)
        SENDERS[sender](tester).feed(name)
        assert tester.sets[name] == 0 or name in HEATER_OUTPUTS
        assert all(tester.sets.get(high, 0) == 0 for high in ("Ua", "Ug2"))
        assert said == [why_nothing_is_put_on(ERR_OVERIA)]

    def test_does_not_where_the_tester_does_not_say_whether_there_is_one(
            self, sender: str, name: str, said: List[str]) -> None:
        tester = _Tester(silent=True)
        made = SENDERS[sender](tester)
        made.feed(name)
        assert tester.fed() == []
        assert made.failed == [name] or len(said) == 1


class TestWhatTheManualTabStillDoesOverAnError:

    def test_the_grid_and_a_zero_go_out(self, said: List[str]) -> None:
        """Neither feeds the tube: a bias shuts it, a zero takes it off."""
        tester = _Tester(error=ERR_OVERIA)
        tester.sets["Ua"] = 250
        tab = ManualTab(
            get_client=lambda: tester, get_app_config=AppConfig,
            get_calibration=CalibrationData, get_write_locked=lambda: False,
            on_add_to_main_plot=lambda _points: None, get_hw_busy=lambda: None)
        tab.ug1_spin.setValue(-10.0)
        tab._set_ug1()
        tab.ua_spin.setValue(0.0)
        tab._set_ua()
        assert tester.writes == [(OUTPUT_GRID, 1000), ("Ua", 0)] and said == []

    def test_apply_all_stops_at_the_first_of_them(
            self, said: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
        """... the heater: nothing of what would have followed is sent."""
        tester = _Tester(error=ERR_OVERIH)
        tab = ManualTab(
            get_client=lambda: tester, get_app_config=AppConfig,
            get_calibration=CalibrationData, get_write_locked=lambda: False,
            on_add_to_main_plot=lambda _points: None, get_hw_busy=lambda: None)
        monkeypatch.setattr(tab, "_heater_ready_or_confirmed", lambda _client: True)
        for field, value in (("ua", 250.0), ("ug2", 250.0), ("uh", 6.3)):
            getattr(tab, f"{field}_spin").setValue(value)
        tab._apply_all()
        assert tester.fed() == [] and len(said) == 1
        assert all(name != OUTPUT_GRID for name, _value in tester.writes)


class TestTheResetsOfTheManualTab:

    @staticmethod
    def _left_on() -> Tuple[_Tester, ManualTab, List[ResetOutcome]]:
        tester = _Tester()
        tester.sets.update(Ua=250, Ug2=200, Uh=63)
        outcomes: List[ResetOutcome] = []
        return tester, ManualTab(
            get_client=lambda: tester, get_app_config=AppConfig,
            get_calibration=CalibrationData, get_write_locked=lambda: False,
            on_add_to_main_plot=lambda _points: None,
            on_reset_outcome=outcomes.append, get_hw_busy=lambda: None), outcomes

    @pytest.mark.parametrize("lost", ["Ug2", "Ua"])
    def test_a_command_lost_on_the_way_is_sent_again(self, lost: str) -> None:
        """The tester drops one with a spoiled byte without a word: "reset"
        stood over 250 V."""
        tester, tab, outcomes = self._left_on()
        tester.lose_one(lost)
        tab.reset_hv_btn.click()
        assert tester.lost == [lost]
        assert (tester.sets["Ua"], tester.sets["Ug2"]) == (0, 0)
        assert [outcome.failed for outcome in outcomes] == [()]

    @pytest.mark.parametrize("button", ["reset_hv_btn", "reset_all_btn"])
    def test_they_wait_for_no_reading(self, button: str) -> None:
        """The poll of a silent tester holds the wire for seconds."""
        tester, tab, _outcomes = self._left_on()
        inside: List[bool] = [False]
        sent: List[bool] = []

        @contextmanager
        def goes_first() -> Iterator[None]:
            inside[0] = True
            try:
                yield
            finally:
                inside[0] = False

        take = tester.set_param
        tester.goes_first = goes_first      # type: ignore[method-assign]
        tester.set_param = lambda name, value: (     # type: ignore[method-assign]
            sent.append(inside[0]), take(name, value))[1]
        getattr(tab, button).click()
        assert len(sent) >= 3 and all(sent)


class TestTheHeaterFieldsOfTheWindow:

    @pytest.mark.parametrize("name", HEATER_OUTPUTS)
    def test_a_figure_is_refused_in_the_status_line(
            self, window: MainWindow, name: str) -> None:
        tester = _Tester(error=ERR_OVERIH)
        window.conn_mgr._client = tester
        assert window._send_from_a_control(name, 30) is False
        assert tester.writes == []
        assert window.status_label.text() == t(
            "cal.Trip_stands", error=names_of_the_error(ERR_OVERIH))
        tester.error = 0
        assert window._send_from_a_control(name, 30) is True
        assert tester.writes == [(name, 30)]

    def test_a_zero_goes_out(self, window: MainWindow) -> None:
        tester = _Tester(error=ERR_OVERIH)
        window.conn_mgr._client = tester
        assert window._send_from_a_control("Uh", 0) is True
        assert tester.writes == [("Uh", 0)]


# ── the preheat ────────────────────────────────────────────────────────

class _HeaterThatTrips(_Tester):
    """... after it has been asked *after* questions about its heater: up the
    ramp, or later, as the warm-up is counted."""

    def __init__(self, after: int) -> None:
        super().__init__()
        self.after = after
        self.before_the_trip = 0        # how many commands had gone out by then

    def get_param(self, name: str, real: bool = False) -> int:
        if name in HEATER_OUTPUTS and real:
            self.after -= 1
            if self.after == 0:
                self.before_the_trip = len(self.writes)
                self.trip(ERR_OVERIH)
        return super().get_param(name, real)


@pytest.mark.usefixtures("no_waiting")
class TestAPreheat:

    @staticmethod
    def _run(tester: Any, warmup_s: int = 15) -> Tuple[PreheatWorker, List[str], List[str]]:
        worker = PreheatWorker(tester, target_uh=6.3, target_ih=0.0, warmup_s=warmup_s)
        ended: List[str] = []
        failed: List[str] = []
        worker.warmed.connect(lambda: ended.append("warmed"))
        worker.failed.connect(failed.append)
        worker.run()
        return worker, ended, failed

    def test_runs_to_its_end_on_a_heater_that_holds(self) -> None:
        tester = _Tester()
        worker, ended, failed = self._run(tester)
        assert ended == ["warmed"] and failed == []
        assert tester.sets["Uh"] == encode_uh(6.3) and worker.heater_commanded

    @pytest.mark.parametrize("after", [1, 5, 12, 20, 40])
    def test_ends_with_the_reason_and_sends_nothing_over_it(self, after: int) -> None:
        """Whether the protection trips at the start, up the ramp or while
        the warm-up is counted."""
        tester = _HeaterThatTrips(after)
        worker, ended, failed = self._run(tester)
        assert ended == [] and failed == [why_nothing_is_put_on(ERR_OVERIH)]
        # off, whatever of its own commands came after the trip, and the top
        # row has no heater to warn of
        assert (tester.sets["Uh"], tester.sets["Ih"]) == (0, 0)
        assert not worker.heater_commanded
        over_it = tester.writes[tester.before_the_trip:]
        assert over_it != [] and [value for _name, value in over_it if value] == []

    def test_does_not_begin_over_an_error(self) -> None:
        tester = _Tester(error=ERR_OVERIH)
        worker, ended, failed = self._run(tester)
        assert tester.fed() == [] and ended == []
        assert failed == [why_nothing_is_put_on(ERR_OVERIH)]
        assert not worker.heater_commanded

    def test_whose_heater_cannot_be_taken_off_still_names_the_trip(self) -> None:
        """... and the heater stays among what nobody has switched off."""
        tester = _HeaterThatTrips(5)
        obey = tester.set_param

        def deaf_to_zeros(name: str, value: int) -> None:
            if tester.error:
                tester.sets["Uh"] = 40          # (the second copy of the last one)
            else:
                obey(name, value)

        tester.set_param = deaf_to_zeros        # type: ignore[method-assign]
        worker, _ended, failed = self._run(tester)
        assert failed == [why_nothing_is_put_on(ERR_OVERIH)]
        assert worker.heater_commanded


# ── nothing goes past it ───────────────────────────────────────────────

def test_the_places_of_the_window_that_send_a_figure_are_these() -> None:
    """Each sends what feeds the tube through ``bring`` (``send_by_hand`` does),
    or asks for the error first, and is tried above; a new one is to do the
    same and to be added."""
    found: Set[Tuple[str, str]] = set()
    for path in sorted((ROOT / "app").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in (f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)):
            for call in (c for c in ast.walk(function) if isinstance(c, ast.Call)):
                called = getattr(call.func, "attr", getattr(call.func, "id", ""))
                at = {"set_param": 1, "bring": 2, "send_by_hand": 2}.get(called)
                if at is None or len(call.args) <= at:
                    continue
                value = call.args[at]
                if not (isinstance(value, ast.Constant) and value.value == 0):
                    found.add((path.name, function.name))
    assert found == {
        ("calibration_tab.py", "_send_test_value"),
        ("calibration_measure_pages.py", "_put_on"),    # a page, the source and
        ("calibration_stitch_page.py", "_set_source"),  # the stitch: all of it
        ("calibration_stitch_page.py", "_stitch"),      # through ``bring``
        ("main_window.py", "_send_from_a_control"),
        ("manual_tab.py", "_write"),
        ("workers.py", "_set_heater")}


def test_what_feeds_the_tube_is_everything_but_the_grid() -> None:
    assert set(FEEDING_OUTPUTS) == (set(HV_OUTPUTS) | set(HEATER_OUTPUTS)) - {OUTPUT_GRID}
    assert set(PUT) == set(FEEDING_OUTPUTS)
