"""The heater is that of the tube in the socket.

The tester has one heater supply and two setpoints for it, a voltage and a
current. Its firmware moves one PWM by both: set together, the two loops
undo each other and the heater stays where it stood. A run that commanded
the current of a PCC84 (0.3 A) left the 12.6 V of the ECC83 before it
commanded as well, and the PCC84 stayed at 12.5 V.

Every run leaves the heater on, and the program learns of another tube
from the selector alone. So a run looks whether the heater is that of the
tube chosen - too high for it, or on and too low: the Health test heats the
tube anew, the S/R/K button and a scan that does not heat ask. And a preheat
that runs ends when another tube is chosen on the tab that started it, and
with the test that was waiting for it. The row of the preheat says what is.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from app.calibration_tab import _CHANNEL_ROWS, CalibrationTab
from app.hw_ownership import HW_BUSY_HEALTH, HW_BUSY_SCAN
from app.lamp_panel import (
    heater_is_on,
    heater_of_another_tube,
    heater_of_another_tube_text,
    unfinished_warm_up_text,
)
from app.workers import PreheatWorker
from app.scan_controller import RESET_DROPPED_PORT_CLOSED
from i18n_setup import t
from lm19 import protocol, safe_reset
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.io_utils import write_json
from lm19.protocol import encode_ih, encode_uh
from lm19.safe_reset import (
    ALL_OUTPUTS, HEATER_OUTPUTS, HV_OUTPUTS, ResetOutcome, outputs_to_reset,
)
from lm19.scan import ScanRange, run_scan
from lm19.scan.io import command_heater, release_other_heater_channel
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from tests import _source_cache
from tests._at_the_window import stands
from tests._fake_device import HoldsWhatItIsTold
from tests._main_window import MAKE_BUSY, let_the_tester_go
from tests.scan_test_helpers import (
    _get_param_default,
    _make_mock_client,
    _make_scan_settings,
)
from tests._sim_rig import quick_link

pytestmark = pytest.mark.usefixtures("qapp")


ROOT = Path(__file__).resolve().parents[1]
HEATED_AT_12V, HEATED_AT_6V, HEATED_BY_CURRENT = "ECC83", "EL84", "PCC84"
# the heater supply goes by steps of some 0.06 V: one of them, or two
A_STEP_V = 0.13


def _card(tube: str) -> LampConfig:
    return find_lamp(load_lamps(), tube)


def _functions() -> Iterator[Tuple[str, ast.FunctionDef]]:
    """Every function of the program, and the file it is in."""
    for rel in _source_cache.files("app", "lm19"):
        for node in ast.walk(_source_cache.tree(rel)):
            if isinstance(node, ast.FunctionDef):
                yield rel, node


class _Heater(HoldsWhatItIsTold):
    """A tester that keeps its setpoints and reads what it is told to."""

    def __init__(self, uh: float = 0.0, ih: float = 0.0, *,
                 uh_set: float = 0.0, ih_set: float = 0.0) -> None:
        super().__init__()
        self.reads = {"Uh": encode_uh(uh), "Ih": encode_ih(ih)}
        self.sets.update(Uh=encode_uh(uh_set), Ih=encode_ih(ih_set))

    def get_param(self, name: str, real: bool = False) -> int:
        return (self.reads if real else self.sets).get(name, 0)


def _named(node: ast.AST) -> Optional[str]:
    """The name of the tester a piece of code writes out, by its constant;
    None where the name is a variable."""
    if isinstance(node, ast.Name) and node.id.startswith(("PARAM_", "OUTPUT_")):
        return getattr(protocol, node.id, None) or getattr(safe_reset, node.id)
    return node.value if isinstance(node, ast.Constant) else None


class TestOneChannelAtATime:

    @pytest.mark.parametrize("uh, ih, writes", [
        (6.3, 0.0, [("Ih", 0), ("Uh", 63)]),
        (0.0, 0.3, [("Uh", 0), ("Ih", 30)]),
        (6.3, 0.76, [("Ih", 0), ("Uh", 63)]),       # the voltage wins
        (0.0, 0.0, [])])                            # the heater is left as it is
    def test_the_other_one_is_taken_off_first(
            self, uh: float, ih: float, writes: List[Tuple[str, int]]) -> None:
        client = _Heater()
        command_heater(client, uh, ih)
        assert client.writes == writes

    def test_the_zero_goes_raw(self) -> None:
        """Through the calibration a zero is its offset."""
        calibration = CalibrationData()
        calibration.set_channel("uh", "set", gain=1.0, offset=0.4)
        calibration.set_channel("ih", "set", gain=1.0, offset=0.05)
        client = _Heater()
        command_heater(client, 6.3, 0.0, calibration)
        command_heater(client, 0.0, 0.3, calibration)
        assert client.writes == [("Ih", 0), ("Uh", encode_uh(6.7)),
                                 ("Uh", 0), ("Ih", encode_ih(0.35))]

    @pytest.mark.parametrize("before, tube, volts", [
        ("Uh", HEATED_BY_CURRENT, 7.0), ("Ih", HEATED_AT_6V, 6.3)])
    def test_the_tube_gets_its_own_heater(self, before: str, tube: str, volts: float) -> None:
        """Against the simulated instrument, which has the firmware's two
        loops: the heater of the tube before is still commanded."""
        session = SimulatorSession()
        session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
        session.insert(tube, "T")
        link = quick_link(session)
        device, lamp = session.device, _card(tube)
        left = {"Uh": encode_uh(12.6), "Ih": encode_ih(0.3)}[before]

        def stands() -> float:
            device.advance(30.0)
            return device.state().true["Uh"]

        link.set_param(before, left)
        at_first = stands()
        # what every run did: the channel of its tube alone
        wanted = ("Uh", encode_uh(lamp.uh)) if lamp.uh > 0 else ("Ih", encode_ih(lamp.ih))
        link.set_param(*wanted)
        assert stands() == pytest.approx(at_first, abs=A_STEP_V)      # nothing moves
        command_heater(link, lamp.uh, lamp.ih)
        assert stands() == pytest.approx(volts, rel=0.05)

    @pytest.mark.parametrize("uh, ih, writes", [
        (6.3, 0.0, [("Ih", 0), ("Uh", 63)]), (0.0, 0.3, [("Uh", 0), ("Ih", 30)]), (0.0, 0.0, [])])
    def test_a_scan_sets_the_one_and_zeroes_the_other(
            self, uh: float, ih: float, writes: List[Tuple[str, int]]) -> None:
        client = _make_mock_client(_get_param_default())
        with patch("time.sleep"):
            run_scan(client, _make_scan_settings(uh=uh, ih=ih, ua=ScanRange(100, 100, 0)))
        assert [call.args for call in client.set_param.call_args_list
                if call.args[0] in ("Uh", "Ih")] == writes

    @pytest.mark.parametrize("uh, ih, first, own", [
        (6.3, 0.0, ("Ih", 0), "Uh"), (0.0, 0.3, ("Uh", 0), "Ih")])
    def test_a_preheat_zeroes_the_other_before_its_ramp(
            self, monkeypatch: pytest.MonkeyPatch, uh: float, ih: float,
            first: Tuple[str, int], own: str) -> None:
        monkeypatch.setattr("app.workers._interruptible_sleep", lambda *_args: False)
        client = _Heater(uh_set=12.6, ih_set=0.3)
        worker = PreheatWorker(client, uh, ih, warmup_s=0)
        worker._execute()
        assert client.writes[0] == first
        assert len(client.writes) > 2 and {name for name, _ in client.writes[1:]} == {own}
        assert client.writes[-1] == (own, encode_uh(uh) if uh else encode_ih(ih))
        stopped = PreheatWorker(_Heater(), uh, ih, warmup_s=0)
        stopped._stop_requested = True              # an emergency zero has just run
        stopped._execute()
        assert stopped.client.writes == [] and not stopped.heater_commanded

    def test_the_paths_that_heat_a_tube_are_these(self) -> None:
        """A new one has to take the other channel off too, and to be added."""
        found: Set[Tuple[str, str]] = set()
        for rel, function in _functions():
            for node in ast.walk(function):
                items = (node.args if isinstance(node, ast.Call)
                         else node.elts if isinstance(node, ast.Tuple) else [])
                if (len(items) >= 2 and _named(items[0]) in ("Uh", "Ih")
                        and isinstance(items[1], ast.Call)):
                    found.add((rel, function.name))
        assert found == {
            ("lm19/scan/io.py", "command_heater"),          # a scan, the restore after a trip
            ("app/workers.py", "_set_heater"),              # the ramp, after the release
            ("app/manual_tab.py", "_set_uh"), ("app/manual_tab.py", "_set_ih"),
            ("app/manual_tab.py", "_apply_all")}

    def test_the_paths_that_write_a_channel_they_are_given_are_these(self) -> None:
        """The channel is a variable there: whoever names it answers for the
        other one. (What ``lm19.safe_reset`` sends with is given it after the
        client.)"""
        found: Set[Tuple[str, str]] = set()
        for rel, function in _functions():
            for node in ast.walk(function):
                if not isinstance(node, ast.Call):
                    continue
                called = getattr(node.func, "attr", getattr(node.func, "id", ""))
                named = {"set_param": 0, "bring": 1, "take_off": 1, "send_by_hand": 1,
                         "put_whatever_stands": 1, "_tell_and_ask": 1}.get(called)
                if (named is not None and len(node.args) > named
                        and _named(node.args[named]) is None):
                    found.add((rel, function.name))
        assert found == {
            ("app/calibration_tab.py", "_send_test_value"),         # releases the other
            ("app/calibration_measure_pages.py", "_put_on"),        # ... and so does a page
            ("app/main_window.py", "_send_from_a_control"),
            ("app/manual_tab.py", "_write"),                        # whoever calls it
            ("lm19/safe_reset.py", "bring"),                        # whoever calls it
            ("lm19/safe_reset.py", "send_by_hand"),                 # whoever calls it
            ("lm19/safe_reset.py", "_tell_and_ask"),                # whoever calls it
            ("lm19/safe_reset.py", "put_whatever_stands"),          # whoever calls it
            ("lm19/safe_reset.py", "take_off"),                     # zeros
            ("lm19/safe_reset.py", "take_the_voltage_off"),         # zeros, no heater
            ("app/workers.py", "_end_over_an_error"),               # zeros, both
            ("lm19/safe_reset.py", "leave_the_tube_unfed"),         # zeros, no heater
            ("lm19/health_tester.py", "_look_under_the_lock"),      # zeros, no heater
            ("lm19/safe_reset.py", "_not_at_rest"),                 # zeros
            ("lm19/safe_reset.py", "zero_outputs"),                 # zeros
            ("lm19/scan/io.py", "release_other_heater_channel"),    # a zero
            ("lm19/scan/io.py", "_set_param_with_settle"),          # whoever calls it
            ("lm19/health_emission.py", "_bring_the_heater"),       # to an emission step, and back
            ("lm19/health_emission.py", "_give_the_heater_back")}   # on the channel that heats

    @pytest.mark.parametrize("raw", [False, True])
    @pytest.mark.parametrize("channel, value, writes", [
        ("uh", 6.3, [("Ih", 0), ("Uh", encode_uh(6.3))]),
        ("ih", 0.3, [("Uh", 0), ("Ih", encode_ih(0.3))]),
        ("uh", 0.0, [("Uh", 0)]),                   # off: the other may heat
        ("ua", 100.0, [("Ua", 100)]),
    ])
    def test_the_test_value_of_a_calibration(self, raw: bool, channel: str, value: float,
                                             writes: List[Tuple[str, int]]) -> None:
        client = _Heater()
        tab = CalibrationTab(
            get_client=lambda: client, get_calibration=CalibrationData,
            app_config=AppConfig(), get_write_locked=lambda: False, get_hw_busy=lambda: None)
        tab.coeff_table.setCurrentCell(_CHANNEL_ROWS.index((channel, "read")), 0)
        tab.test_spin.setValue(value)
        (tab.test_raw_btn if raw else tab.test_set_btn).click()
        assert client.writes == writes

    def test_the_release_names_the_other_channel(self) -> None:
        client = _Heater()
        release_other_heater_channel(client, by_voltage=True)
        release_other_heater_channel(client, by_voltage=False)
        assert client.writes == [("Ih", 0), ("Uh", 0)]


class TestTheHeaterOfAnotherTube:

    @pytest.mark.parametrize("tube, client, left_on", [
        (HEATED_AT_6V, _Heater(6.3, 0.76, uh_set=6.3), False),
        (HEATED_AT_6V, _Heater(6.9, 0.8, uh_set=6.9), False),       # within the card's 6.93
        (HEATED_AT_6V, _Heater(12.6, 1.15, uh_set=12.6), True),
        (HEATED_AT_6V, _Heater(1.5, 0.3, ih_set=0.3), True),        # held by its current
        (HEATED_AT_12V, _Heater(6.3, 0.1, uh_set=6.3), False),      # (too cold: below)
        (HEATED_BY_CURRENT, _Heater(7.0, 0.3, ih_set=0.3), False),
        (HEATED_BY_CURRENT, _Heater(6.3, 0.28, uh_set=6.3), True),  # held by its voltage
        (HEATED_BY_CURRENT, _Heater(12.5, 0.43, ih_set=0.43), True),
        (HEATED_AT_6V, _Heater(), False)])                          # off
    def test_is_told_by_its_level_and_its_channel(
            self, tube: str, client: _Heater, left_on: bool) -> None:
        stands = heater_of_another_tube(client, _card(tube))
        assert (stands is not None) is left_on
        if left_on:
            assert stands == (client.reads["Uh"] / 10.0, client.reads["Ih"] / 100.0)

    @pytest.mark.parametrize("tube, client, least, told", [
        (HEATED_AT_12V, _Heater(6.3, 0.1, uh_set=6.3), 9.45, True),
        (HEATED_AT_12V, _Heater(9.4, 0.13, uh_set=9.4), 9.45, True),
        (HEATED_AT_12V, _Heater(9.5, 0.13, uh_set=9.5), 9.45, False),
        (HEATED_AT_12V, _Heater(0.5, 0.02, uh_set=0.5), 9.45, True),    # on, hardly
        (HEATED_AT_12V, _Heater(0.4, 0.02), 9.45, False),               # off
        (HEATED_BY_CURRENT, _Heater(1.5, 0.2, ih_set=0.2), 0.225, True),
        (HEATED_BY_CURRENT, _Heater(5.6, 0.25, ih_set=0.25), 0.225, False),
        (HEATED_BY_CURRENT, _Heater(0.2, 0.04), 0.225, False)])
    def test_one_too_low_is_not_its_own_either(
            self, tube: str, client: _Heater, least: float, told: bool) -> None:
        """The 6.3 V of an EL84 under an ECC83 that needs 12.6."""
        stands = heater_of_another_tube(client, _card(tube), least=least)
        assert (stands is not None) is told

    def test_the_text_says_what_stands_and_what_is_needed(self) -> None:
        text = heater_of_another_tube_text(_card(HEATED_AT_6V), (12.6, 1.15))
        assert "12.60" in text and "1.15" in text and "6.30" in text and HEATED_AT_6V in text
        by_current = heater_of_another_tube_text(_card(HEATED_BY_CURRENT), (12.5, 0.43))
        assert "0.30" in by_current and "%{" not in text + by_current


@pytest.fixture
def window(window: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    window.asked = []
    window.answer = QMessageBox.No

    def question(_parent: Any, _title: str, text: str, *_more: Any) -> Any:
        window.asked.append(text)
        return window.answer

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    window.preheat_enabled.setChecked(True)
    yield window
    window.health_tab.run._preheat_poll.stop()
    window.conn_mgr._client = None


def _with(window: Any, client: _Heater) -> _Heater:
    window.conn_mgr._client = client
    return client


def _row(window: Any) -> str:
    """The one line of the preheat the window shows."""
    return window.heater_row.line.text()


def _no_readings(state: str) -> str:
    return f"{t('heat.Live_Uh_Ih')}  [{state}]"


def _of_another_tube_is_told(window: Any) -> bool:
    return any("12.60" in text for text in window.asked)


@pytest.mark.smoke_ui
class TestTheFieldsOfTheWindow:

    @pytest.mark.parametrize("field, value, writes", [
        ("uh_input", 6.0, [("Uh", encode_uh(6.0)), ("Ih", 0)]),
        ("ih_input", 0.2, [("Ih", encode_ih(0.2)), ("Uh", 0)])])
    def test_one_is_set_and_the_other_zeroed(
            self, window: Any, field: str, value: float, writes: List[Tuple[str, int]]) -> None:
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        client = _with(window, _Heater())
        getattr(window, field).setValue(value)
        assert client.writes == writes

    def test_a_value_that_is_refused_zeroes_nothing(self, window: Any) -> None:
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        client = _with(window, _Heater())
        window._hw_busy_reason = lambda *_args, **_more: HW_BUSY_SCAN
        window.uh_input.setValue(6.0)
        window.ih_input.setValue(0.2)
        assert client.writes == []


@pytest.mark.smoke_ui
class TestTheTubeInTheSocketKeepsItsHeater:
    """Another tube is chosen in the list, or comes with a file of settings:
    the one in the socket stands there with the heater it has. An EL84 got the
    heater of the next one the moment that was looked at."""

    @staticmethod
    def _of_another_heater(window: Any) -> LampConfig:
        now = window.uh_input.value()
        return next(card for card in window.lamps if card.uh > now + 1.0)

    def test_as_another_is_chosen(self, window, tester, told) -> None:
        before = stands(tester)["Uh"]
        window.preheat_enabled.setChecked(True)
        other = self._of_another_heater(window)
        window.lamp_combo.setCurrentText(other.tube_type)
        assert window.uh_input.value() == pytest.approx(other.uh)
        assert stands(tester)["Uh"] == before > 0

    def test_as_a_file_is_loaded(self, window, tester, told, monkeypatch, tmp_path) -> None:
        before = stands(tester)["Uh"]
        window.preheat_enabled.setChecked(True)
        other = self._of_another_heater(window)
        path = tmp_path / "of_another.json"
        write_json(path, {"lamp_type": other.tube_type, "scan": {"uh": other.uh - 0.5}})
        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_k: (str(path), "")))
        window.settings_file.load()
        assert window.uh_input.value() == pytest.approx(other.uh - 0.5)
        assert stands(tester)["Uh"] == before > 0


class TestTheRowOfTheHeater:
    """"Not started" stood in it over a tube at 6.3 V that had been warmed by
    hand, or by a scan."""

    @staticmethod
    def _seen(window: Any, uh: float) -> None:
        window._watch_the_heater(uh, 0.12 * uh)

    def _seen_to_stand(self, window: Any, uh: float) -> None:
        """One look does not tell a heater that stands from one going down."""
        self._seen(window, uh)
        self._seen(window, uh)

    def test_says_that_it_is_on_whoever_switched_it_on(self, window: Any) -> None:
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        assert _row(window) == _no_readings(t("heat.Not_started"))
        self._seen_to_stand(window, 6.3)
        assert "6.30" in _row(window) and t("heat.On") in _row(window)

    def test_the_health_tab_hears_of_one_that_is_on(self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """... whoever put it on, a preheat that runs among them; of one on its
        way down it does not, nor by the first look, which does not tell."""
        heard: List[str] = []
        lit, out = "it is on", "it is out"
        monkeypatch.setattr(window.health_tab, "on_heater_seen_on", lambda: heard.append(lit))
        monkeypatch.setattr(window.health_tab, "on_heater_seen_off", lambda: heard.append(out))
        window.heater_row.forget_where_it_stood()
        for uh, says in ((6.3, []), (6.3, [lit]), (5.0, []), (3.0, []), (0.1, [out]), (6.3, []), (6.3, [lit])):
            heard.clear()
            window._watch_the_heater(uh, 0.12 * uh)
            assert heard == says, uh
        heard.clear()
        monkeypatch.setattr(window, "_heats_now", lambda: object())
        window._watch_the_heater(2.0, 0.2)
        assert heard == [lit]

    def test_nothing_of_one_switched_off_after_a_look(self, window: Any) -> None:
        before = _row(window)
        self._seen(window, 6.3)
        window._note_the_heater_off()
        for volts in (6.2, 5.5, 3.0, 0.0):
            self._seen(window, volts)
            assert _row(window) == before

    def test_and_off_once_it_is(self, window: Any) -> None:
        """Still hot, it reads on for seconds on its way down: "on" again would
        be said of a heater that was just switched off."""
        self._seen_to_stand(window, 6.3)
        window._note_the_heater_off()
        for volts in (6.2, 5.5, 3.0, 1.0):
            self._seen(window, volts)
            assert _row(window) == _no_readings(t("heat.Stopped"))
        self._seen(window, 0.0)
        assert _row(window) == _no_readings(t("heat.Stopped"))

    def test_and_on_again(self, window: Any) -> None:
        self._seen_to_stand(window, 6.3)
        window._note_the_heater_off()
        for volts in (3.0, 0.0, 1.5, 4.0):
            self._seen(window, volts)
        assert "4.00" in _row(window) and t("heat.On") in _row(window)


@pytest.mark.smoke_ui
class TestAHealthTestHeatsTheTubeAnew:

    @pytest.fixture
    def tab(self, window: Any) -> Any:
        window.lamp_combo.setCurrentText(HEATED_AT_6V)      # (one socket, one tube)
        tab = window.health_tab
        tab.tube_combo.setCurrentIndex(tab.tube_combo.findText(HEATED_AT_6V))
        tab.heated: List[str] = []
        tab.launched: List[str] = []
        tab.ctx.request_start_preheat = lambda lamp: tab.heated.append(lamp.tube_type)
        tab._launch_health_worker = lambda client, lamp, *more: tab.launched.append(lamp.tube_type)
        return tab

    def test_by_itself_when_it_may(self, window: Any, tab: Any) -> None:
        _with(window, _Heater(12.6, 1.15, uh_set=12.6))
        tab.run.auto_preheat_cb.setChecked(True)
        tab._start_test()
        assert (tab.heated, tab.launched, window.asked) == ([HEATED_AT_6V], [], [])
        assert tab.run.waits_for_its_preheat

    @pytest.mark.parametrize("yes", [True, False])
    def test_or_asks(self, window: Any, tab: Any, yes: bool) -> None:
        _with(window, _Heater(12.6, 1.15, uh_set=12.6))
        tab.run.auto_preheat_cb.setChecked(False)
        window.answer = QMessageBox.Yes if yes else QMessageBox.No
        tab._start_test()
        assert _of_another_tube_is_told(window)
        assert (tab.heated, tab.launched) == ([HEATED_AT_6V] if yes else [], [])

    def test_a_preheat_that_changed_nothing_is_not_repeated_by_itself(
            self, window: Any, tab: Any) -> None:
        _with(window, _Heater(12.6, 1.15, uh_set=12.6))
        tab.run.auto_preheat_cb.setChecked(True)
        tab._start_test(preheated=True)
        assert _of_another_tube_is_told(window) and tab.heated == tab.launched == []

    def test_the_test_the_preheat_was_for_knows_of_it(self, window: Any, tab: Any) -> None:
        """Else a heater no preheat brings down is heated over and over."""
        _with(window, _Heater(12.6, 1.15, uh_set=12.6))
        tab.run.auto_preheat_cb.setChecked(True)
        tab._start_test()
        tab.ctx.get_preheat_done = lambda: True
        tab.run._look_at_the_preheat()                          # it stands where it stood
        assert (tab.heated, tab.launched) == ([HEATED_AT_6V], [])
        assert _of_another_tube_is_told(window)

    @pytest.mark.parametrize("auto, preheated, heated, asked", [
        (True, False, [HEATED_AT_6V], 0),
        (False, False, [], 1),
        (True, True, [], 1)])               # one that did not bring it up is not repeated
    def test_one_left_half_way_is_brought_up(
            self, window: Any, tab: Any, auto: bool, preheated: bool,
            heated: List[str], asked: int) -> None:
        """"Starts preheat automatically when heater level is below": a Stop
        in the middle of a warm-up leaves it there, and the next test asked
        whether to measure on it."""
        _with(window, _Heater(3.2, 0.5, uh_set=3.2))
        tab.run.auto_preheat_cb.setChecked(auto)
        tab._start_test(preheated=preheated)
        assert (tab.heated, len(window.asked), tab.launched) == (heated, asked, [])

    @pytest.mark.parametrize("auto", [True, False])
    def test_one_on_its_way_back_up_is_left_to_the_test(self, window: Any, tab: Any, auto: bool) -> None:
        """The emission step of the test before has just given the tube its
        whole heater back: the next one warmed it up for two minutes anew."""
        _with(window, _Heater(5.1, 0.68, uh_set=6.3))
        tab.run.auto_preheat_cb.setChecked(auto)
        tab._start_test()
        assert (tab.heated, tab.launched, window.asked) == ([], [HEATED_AT_6V], [])

    @pytest.mark.parametrize("yes", [True, False])
    def test_one_that_draws_nothing_is_asked_about(self, window: Any, tab: Any, yes: bool) -> None:
        _with(window, _Heater(6.3, 0.0, uh_set=6.3))
        window.answer = QMessageBox.Yes if yes else QMessageBox.No
        tab._start_test()
        assert window.asked == [t("msg.Heater_from_elsewhere", uh="6.30") + " " + t("health.Heated_elsewhere_no_emission")]
        assert (tab.heated, tab.launched) == ([], [HEATED_AT_6V] if yes else [])

    def test_one_the_user_lets_begin_too_early_knows_of_it(self, window: Any, tab: Any) -> None:
        """Its record tells it, and that of the next one does not."""
        _with(window, _Heater(6.3, 0.76, uh_set=6.3))
        tab.run.auto_preheat_cb.setChecked(False)
        window.answer, seen = QMessageBox.Yes, []
        for unfinished in (True, False):
            tab.ctx.warm_up_is_unfinished = lambda _lamp, _is=unfinished: _is
            tab._start_test()
            seen.append(tab.run._begun_unwarmed)
        assert seen == [True, False] and tab.launched == [HEATED_AT_6V] * 2 and len(window.asked) == 1

    @pytest.mark.parametrize("tube, client", [
        (HEATED_AT_6V, _Heater(6.3, 0.76, uh_set=6.3)),
        (HEATED_BY_CURRENT, _Heater(7.0, 0.3, ih_set=0.3))])
    def test_its_own_heater_is_measured_on(
            self, window: Any, tab: Any, tube: str, client: _Heater) -> None:
        window.lamp_combo.setCurrentText(tube)
        tab.tube_combo.setCurrentIndex(tab.tube_combo.findText(tube))
        _with(window, client)
        tab._start_test()
        assert (tab.heated, tab.launched, window.asked) == ([], [tube], [])


@pytest.mark.smoke_ui
class TestARunThatDoesNotHeatAsks:

    @staticmethod
    def _runs(window: Any) -> Dict[str, Any]:
        window.srk.measure = MagicMock()
        window.scan_ctrl.start_scan = MagicMock()
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        window.preheat_enabled.setChecked(False)
        return {"srk": (window._measure_srk, window.srk.measure),
                "scan": (window._run_scan, window.scan_ctrl.start_scan)}

    @pytest.mark.parametrize("run", ["srk", "scan"])
    @pytest.mark.parametrize("yes", [True, False])
    def test_on_the_heater_of_the_tube_before(self, window: Any, run: str, yes: bool) -> None:
        _with(window, _Heater(12.6, 1.15, uh_set=12.6))
        window.answer = QMessageBox.Yes if yes else QMessageBox.No
        start, started = self._runs(window)[run]
        start()
        assert _of_another_tube_is_told(window) and len(window.asked) == 1
        assert started.called is yes

    @pytest.mark.parametrize("run", ["srk", "scan"])
    @pytest.mark.parametrize("yes", [True, False])
    def test_of_a_heater_that_draws_nothing(self, window: Any, run: str, yes: bool) -> None:
        """Its thread is broken, or the tube is heated from elsewhere and the
        setpoint of the one before stands on the terminals: only the user knows."""
        _with(window, _Heater(12.6, 0.0, uh_set=12.6))
        window.answer = QMessageBox.Yes if yes else QMessageBox.No
        start, started = self._runs(window)[run]
        start()
        assert window.asked == [t("msg.Heater_from_elsewhere", uh="12.60")]
        assert started.called is yes

    def test_its_own_heater_is_no_question_for_s_r_k(self, window: Any) -> None:
        _with(window, _Heater(6.3, 0.76, uh_set=6.3))
        start, started = self._runs(window)["srk"]
        start()
        assert window.asked == [] and started.called

    @pytest.mark.parametrize("run", ["srk", "scan"])
    @pytest.mark.parametrize("stands, asked", [(6.3, True), (11.9, True), (12.0, False)])
    def test_on_one_too_low_for_the_tube(
            self, window: Any, run: str, stands: float, asked: bool) -> None:
        """S/R/K ended "Not enough data", and the scan was said to be without
        a heater at 6.3 V of 12.6."""
        _with(window, _Heater(stands, 0.1, uh_set=stands))
        runs = self._runs(window)
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        start, started = runs[run]
        start()
        assert started.called is not asked
        assert [f"{stands:.2f}" in text and "12.60" in text
                for text in window.asked] == ([True] if asked else [])

    def test_one_set_low_by_hand_is_meant(self, window: Any) -> None:
        runs = self._runs(window)
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        window.uh_input.setValue(6.0)
        _with(window, _Heater(6.0, 0.1, uh_set=6.0))
        start, started = runs["srk"]
        start()
        assert window.asked == [] and started.called

    def test_a_scan_on_the_heater_of_the_tube_is_no_cold_scan(self, window: Any) -> None:
        """"Uh and Ih are near zero" was asked of a heater fully on."""
        _with(window, _Heater(6.3, 0.76, uh_set=6.3))
        start, started = self._runs(window)["scan"]
        start()
        assert window.asked == [] and started.called

    def test_a_heater_that_cannot_be_read_is_asked_about(self, window: Any) -> None:
        """... and not said to be off: 6.3 V stood on it."""
        client = _with(window, _Heater(6.3, 0.76, uh_set=6.3))
        client.get_param = MagicMock(side_effect=OSError("gone"))
        start, started = self._runs(window)["scan"]
        start()
        assert window.asked == [t("msg.Heater_unread_confirm", error="gone")] and not started.called

    def test_a_cold_scan_is_asked_about_as_before(self, window: Any) -> None:
        _with(window, _Heater())
        start, _started = self._runs(window)["scan"]
        start()
        assert window.asked == [t("msg.Heater_zero_confirm")]

    def test_a_scan_that_heats_sets_its_own(self, window: Any) -> None:
        _with(window, _Heater(12.6, 1.15, uh_set=12.6))
        start, started = self._runs(window)["scan"]
        window.preheat_enabled.setChecked(True)
        window.warm_up.starts_from_cold()               # (it waits by itself)
        start()
        assert window.asked == [] and started.called


@pytest.mark.smoke_ui
class TestAnotherTubeIsChosenWhileOneIsHeated:

    @staticmethod
    def _heating(window: Any) -> MagicMock:
        """A preheat that runs until it is stopped."""
        worker = MagicMock()
        worker.isRunning.return_value = True
        window.scan_ctrl._preheat_worker = worker
        window.scan_ctrl.start_preheat = MagicMock()
        window.scan_ctrl.stop_preheat = MagicMock()
        window._reset_outputs_after_scan = MagicMock()
        return window.scan_ctrl.stop_preheat

    def test_on_the_measure_tab_the_preheat_stops(self, window: Any) -> None:
        _with(window, _Heater())
        stopped = self._heating(window)
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        window._start_preheat()
        window._apply_lamp(HEATED_AT_12V)                   # the card read anew
        stopped.assert_not_called()
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        stopped.assert_called_once()
        assert window._reset_outputs_after_scan.call_args.kwargs["reset_heater"] is True
        assert _row(window) == _no_readings(t("heat.Stopped_tube_changed", tube=HEATED_AT_12V))

    def test_a_preheat_that_is_over_is_not_stopped(self, window: Any) -> None:
        """The heater it left on is asked about by the next run."""
        _with(window, _Heater())
        stopped = self._heating(window)
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        window._start_preheat()
        window.scan_ctrl._preheat_worker.isRunning.return_value = False
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        stopped.assert_not_called()
        window._reset_outputs_after_scan.assert_not_called()

    def test_a_preheat_of_the_health_tab_is_that_tabs(self, window: Any) -> None:
        _with(window, _Heater())
        stopped = self._heating(window)
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        window._start_preheat_of(_card(HEATED_AT_12V))      # the same type on both
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        stopped.assert_not_called()

    def _waiting(self, window: Any) -> Any:
        tab = window.health_tab
        tab.tube_combo.setCurrentIndex(tab.tube_combo.findText(HEATED_AT_12V))
        tab.resets: List[str] = []
        tab.ctx.request_stop_all = lambda: tab.resets.append("all")
        tab.ctx.request_stop_keep_heater = lambda: tab.resets.append("keep")
        tab.ctx.request_start_preheat = lambda _lamp: True
        tab.started: List[str] = []
        tab._start_test = lambda **_more: tab.started.append(tab.tube_combo.currentText())
        tab.run.preheat(_card(HEATED_AT_12V))
        return tab

    def test_on_the_health_tab_the_test_that_waits_is_given_up(self, window: Any) -> None:
        tab = self._waiting(window)
        tab.tube_combo.setCurrentIndex(tab.tube_combo.findText(HEATED_AT_6V))
        assert tab.resets == ["all"]                        # the heater too
        assert not tab.run.waits_for_its_preheat and tab.run.quick_btn.isEnabled()
        assert tab.run.live_state.text() == t("health.State_tube_changed")
        # what became of the heater is the reset's to say, not the state's
        assert tab.run.progress_label.text() == t("health.Stopped_resetting")
        tab.ctx.get_preheat_done = lambda: True
        tab.run._look_at_the_preheat()
        assert tab.started == []

    def test_the_same_tube_read_anew_goes_on(self, window: Any) -> None:
        tab = self._waiting(window)
        tab.refresh_lamps()
        assert tab.resets == [] and tab.run.waits_for_its_preheat
        tab.ctx.get_preheat_done = lambda: True
        tab.run._look_at_the_preheat()
        assert tab.started == [HEATED_AT_12V]


def _health_heats(window: Any, tube: str = HEATED_AT_12V) -> MagicMock:
    """A preheat the Health tab asked for, running until it is stopped."""
    _with(window, _Heater())
    worker = MagicMock()
    worker.isRunning.return_value = True
    window.scan_ctrl.start_preheat = MagicMock()
    window.scan_ctrl.reset_outputs = MagicMock(return_value=None)
    assert window._start_preheat_of(_card(tube))
    window.scan_ctrl._preheat_worker = worker
    window._on_preheat_started()
    return worker


@pytest.mark.smoke_ui
class TestAStopOfTheHealthTabThatKeepsTheHeater:
    """"Keeps Uh at current level": the preheat its test waited for went on,
    to the 12.6 V of a tube chosen by mistake, and held the tester for as
    long as that tube warms up - 300 s for an EL34."""

    def test_stops_the_preheat_where_it_stands(self, window: Any) -> None:
        worker = _health_heats(window)
        window._on_preheat_progress(3.2, 0.06, 0)
        tab = window.health_tab
        tab.run.waits_for_its_preheat = True
        tab._stop_keep_heater()
        worker.stop.assert_called_once()
        assert [outputs_to_reset(*call.args[1:])
                for call in window.scan_ctrl.reset_outputs.call_args_list] == [HV_OUTPUTS]
        # the heater is on, and the row goes on saying where
        assert _row(window) == (f"{t('heat.Uh_Ih_live', uh='3.20', ih='0.060')}"
                                f"  [{t('heat.Stopped')}]")
        assert window.preheat_start_btn.isEnabled()

    def test_what_it_still_has_to_say_is_not_shown(self, window: Any) -> None:
        worker = _health_heats(window)
        window.health_tab._stop_keep_heater()
        worker.told_to_stop = True
        row = _row(window)
        window._on_preheat_progress(3.4, 0.07, 55)
        assert _row(window) == row
        # and the worker does tell it
        real = PreheatWorker(_Heater(), 6.3, 0.0, warmup_s=0)
        assert real.told_to_stop is False
        real.stop()
        assert real.told_to_stop is True

    def test_the_end_of_a_test_changes_nothing_of_one_that_is_over(self, window: Any) -> None:
        """The same request, after every test: the tube is warm."""
        worker = _health_heats(window)
        window._on_preheat_progress(12.6, 0.15, 1)
        window._on_preheat_finished()
        worker.isRunning.return_value = False
        row = _row(window)
        window.health_tab.run._reset_outputs(keep_heater=True)
        worker.stop.assert_not_called()
        assert _row(window) == row and window.preheat_done

    def test_and_one_of_the_measure_tab(self, window: Any) -> None:
        """Left to go on it lost the wire to the reset of the voltages every
        other time, and failed with the heater at 2 V."""
        worker = _health_heats(window)
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        window._heating = window._heating.__class__(HEATED_AT_12V, 60)
        window.health_tab._stop_keep_heater()
        worker.stop.assert_called_once()


class _Clock:
    """``time.monotonic`` of the window, moved by hand."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1000.0
        monkeypatch.setattr("lm19.warm_up.time.monotonic", lambda: self.now)


@pytest.mark.smoke_ui
class TestAWarmUpBrokenOffLeavesNoWarmTube:
    """The level alone does not tell: an EL84 stopped 3 s into its two minutes
    was measured at once, index 79 for 87, and a first such test became the
    reference of the lamp."""

    def test_from_its_start_to_its_end(self, window: Any) -> None:
        assert not window._warm_up_is_unfinished()          # nothing was begun
        _health_heats(window)
        assert window._warm_up_is_unfinished()
        window.health_tab._stop_keep_heater()
        assert window._warm_up_is_unfinished()
        self._health_has_warmed(window, HEATED_AT_12V, 12.6, 0.15)
        assert not window._warm_up_is_unfinished(_card(HEATED_AT_12V))

    def test_a_refused_one_was_never_begun(self, window: Any) -> None:
        _with(window, _Heater())
        window._emergency_lock = True
        assert not window._start_preheat()
        assert not window._warm_up_is_unfinished()

    def test_one_stopped_at_its_level_ends_by_itself(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """The heater is kept on: the tube goes on warming."""
        clock = _Clock(monkeypatch)
        worker = _health_heats(window)
        window._on_preheat_progress(12.6, 0.15, 20)
        window.health_tab._stop_keep_heater()
        worker.isRunning.return_value = False
        clock.now += 19.0
        assert window._warm_up_is_unfinished(_card(HEATED_AT_12V))
        clock.now += 1.0
        assert not window._warm_up_is_unfinished(_card(HEATED_AT_12V))

    @pytest.mark.parametrize("told, stood_s", [((0, 60, 1, 0), 60.0), ((0, 60, 45), 15.0), ((0, 0), 0.0)],
                             ids=["to its end", "stopped", "stopped on its way up"])
    def test_one_that_was_of_another_tube_is_not_over_for_this(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, told: Tuple[int, ...], stood_s: float) -> None:
        """Warmed up by the button for the minute of an EL90, and then its type
        was put right: an EL34, which needs five, was measured at once."""
        _Clock(monkeypatch)
        _with(window, _Heater())
        window.scan_ctrl.start_preheat = MagicMock()
        window.scan_ctrl._preheat_worker = MagicMock()
        window.lamp_combo.setCurrentText("EL90")
        window._start_preheat()
        for remaining in told:
            window._on_preheat_progress(6.3, 1.5, remaining)
        window.scan_ctrl._preheat_worker = None
        assert window._warm_up_before_a_scan_s() == 60.0 - stood_s
        window.lamp_combo.setCurrentText("EL34")
        assert window._warm_up_before_a_scan_s() == 300.0 - stood_s
        assert window._warm_up_is_unfinished()

    @pytest.mark.parametrize("remaining, left_s", [(45, 45.0), (0, 0.0)], ids=["stopped", "to its end"])
    def test_one_heated_by_its_current_is_counted_by_that(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, remaining: int, left_s: float) -> None:
        """A PCC84 is told 0.3 A and no voltage: that is what it stands at."""
        _Clock(monkeypatch)
        _with(window, _Heater())
        window.scan_ctrl.start_preheat = MagicMock()
        window.scan_ctrl._preheat_worker = MagicMock()
        window.lamp_combo.setCurrentText(HEATED_BY_CURRENT)
        window._start_preheat()
        for told in (0, 60, remaining):
            window._on_preheat_progress(7.0, 0.3, told)
        window.scan_ctrl._preheat_worker = None
        assert window._warm_up_before_a_scan_s() == left_s

    def test_a_health_test_is_told_how_long_it_has_yet_to_go(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """... from the heater at its level on: till then nobody knows."""
        clock, left_s = _Clock(monkeypatch), window.health_tab.ctx.get_preheat_left_s
        _health_heats(window)
        assert left_s() is None
        window._on_preheat_progress(12.6, 0.15, 20)
        clock.now += 5.0
        assert left_s() == pytest.approx(15.0)

    def test_one_stopped_on_its_way_up_does_not(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = _Clock(monkeypatch)
        worker = _health_heats(window, HEATED_AT_6V)
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        window._on_preheat_progress(5.2, 0.69, 0)
        window.health_tab._stop_keep_heater()
        worker.isRunning.return_value = False
        for _ in range(5):
            window._watch_the_heater(5.2, 0.69)
            clock.now += 1000.0
        assert window._warm_up_is_unfinished()

    @pytest.mark.parametrize("tube, off, on", [
        (HEATED_AT_6V, (0.1, 0.0), (6.2, 0.75)), (HEATED_BY_CURRENT, (0.2, 0.01), (6.6, 0.28))])
    def test_a_heater_brought_up_by_anything_warms_the_tube_in_its_time(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, tube: str,
            off: Tuple[float, float], on: Tuple[float, float]) -> None:
        """A scan from cold stopped after 17 s of 120, 6.3 V typed into the
        field: the level was enough, and the tube was measured cold."""
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(tube)
        window.preheat_seconds.setValue(60)
        window._watch_the_heater(*off)
        assert window._warm_up_is_unfinished()
        half = tuple(0.5 * value for value in on)
        window._watch_the_heater(*half)                     # on, and not there yet
        clock.now += 1000.0
        assert window._warm_up_is_unfinished()
        window._watch_the_heater(*on)
        clock.now += 59.0
        window._watch_the_heater(*on)                       # it does not begin anew
        assert window._warm_up_is_unfinished()
        clock.now += 1.0
        assert not window._warm_up_is_unfinished()

    @pytest.mark.parametrize("low_s, warm_after_s", [(20.0, 20.0), (1000.0, 60.0)])
    def test_one_lowered_and_given_back_has_to_warm_the_tube_again(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, low_s: float, warm_after_s: float) -> None:
        """... for as long as it was low, and no longer than from cold. By 1.0 V
        in its field for a while and 6.3 again, the tube was cold and was
        measured without a question."""
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        window.preheat_seconds.setValue(60)
        window._watch_the_heater(6.3, 0.76)
        assert not window._warm_up_is_unfinished()
        window.uh_input.setValue(1.0)
        for _ in range(4):
            clock.now += low_s / 4.0
            window._watch_the_heater(1.0, 0.26)
        window.uh_input.setValue(6.3)
        window._watch_the_heater(1.0, 0.26)
        assert window._warm_up_is_unfinished()
        window._watch_the_heater(6.3, 0.76)
        clock.now += warm_after_s - 1.0
        window._watch_the_heater(6.3, 0.76)                 # (it does not begin anew)
        assert window._warm_up_is_unfinished()
        clock.now += 1.0
        assert not window._warm_up_is_unfinished()

    @pytest.mark.parametrize("draws, cold", [
        ([0.0], False), ([0.0, 0.76, 0.0], False), ([0.0] * 2, True), ([0.0] * 5, True)])
    def test_a_tube_changed_under_its_heater_is_a_cold_one(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, draws: List[float], cold: bool) -> None:
        """The heater a test leaves on stood at 6.3 V while the next tube was put
        in, and that was measured at once, by nobody asked. (A single look without
        a current may be an answer that has lost a digit.)"""
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        window.preheat_seconds.setValue(60)
        window.warm_up.has_stood(6.3, 0.76, 60.0)
        window._watch_the_heater(6.3, 0.76)
        assert not window._warm_up_is_unfinished()
        for ih in draws:
            clock.now += 1.0
            window._watch_the_heater(6.3, ih)
        clock.now += 1.0
        window._watch_the_heater(6.3, 0.76)
        assert window._warm_up_is_unfinished() is cold
        # (from the first look that finds the new tube there)
        clock.now += 59.5
        assert window._warm_up_is_unfinished() is cold
        clock.now += 0.5
        assert not window._warm_up_is_unfinished()

    def test_a_moment_below_its_level_lets_no_tube_cool(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        for uh in (6.3, 4.4, 6.3):
            window._watch_the_heater(uh, 0.12 * uh)
            clock.now += 2.0
            assert not window._warm_up_is_unfinished()

    def test_one_found_low_and_raised_is_not_warm_yet(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Left at 1 V by whoever was here before: nobody knows since when."""
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        window.preheat_seconds.setValue(60)
        window._watch_the_heater(1.0, 0.26)
        window._watch_the_heater(6.3, 0.76)
        assert window._warm_up_is_unfinished()
        clock.now += 60.0
        assert not window._warm_up_is_unfinished()

    def test_a_tube_passed_by_in_the_list_cools_nothing(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = _Clock(monkeypatch)
        for tube in (HEATED_AT_6V, HEATED_AT_12V, HEATED_BY_CURRENT, HEATED_AT_6V):
            window.lamp_combo.setCurrentText(tube)
            for _ in range(20):
                clock.now += 1.0
                window._watch_the_heater(6.3, 0.76)
            # (6.3 V are half of what the ECC83 is measured at)
            assert window._warm_up_is_unfinished() == (tube == HEATED_AT_12V)

    def _health_has_warmed(self, window: Any, tube: str, uh: float, ih: float) -> None:
        worker = _health_heats(window, tube)
        for remaining in (0, _card(tube).warmup_s, 1, 0):       # (it comes up, and counts down)
            window._on_preheat_progress(uh, ih, remaining)
        worker.isRunning.return_value = False
        window._on_preheat_finished()

    def _warmed_anew(self, window: Any, tube: str, uh: float, ih: float) -> bool:
        """Whether a test of *tube* on the Health tab, begun on this heater,
        begins with a preheat of its own."""
        tab = window.health_tab
        tab.run.auto_preheat_cb.setChecked(True)
        tab.run.preheat = MagicMock()
        goes_on = tab.run.heater_is_ready(_Heater(uh, ih, uh_set=uh), _card(tube))
        assert goes_on is not tab.run.preheat.called
        return tab.run.preheat.called

    def test_a_tube_of_health_is_judged_by_its_own_level(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """An EL84 tested again and again was warmed up anew each time, for as
        long as an ECC83 stood chosen for a scan: of the two 6.3 V is too low
        for that one alone."""
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        self._health_has_warmed(window, HEATED_AT_6V, 6.3, 0.76)
        MAKE_BUSY[HW_BUSY_HEALTH](window)
        window._watch_the_heater(6.3, 0.76)
        let_the_tester_go(window)
        for _ in range(30):
            clock.now += 1.0
            window._watch_the_heater(6.3, 0.76)
        assert not self._warmed_anew(window, HEATED_AT_6V, 6.3, 0.76)
        assert t("heat.Warmup_ready") in _row(window)
        # ... and raised for that one, the heater has it to warm up
        window._watch_the_heater(12.6, 0.15)
        assert window._warm_up_is_unfinished()
        # The other way round: left at 5 V for long, the EL84 is not warm
        for uh, seconds in ((5.0, 40.0), (6.3, 1.0)):
            window._watch_the_heater(uh, 0.12 * uh)
            clock.now += seconds
            window._watch_the_heater(uh, 0.12 * uh)
        assert self._warmed_anew(window, HEATED_AT_6V, 6.3, 0.76)

    def test_a_preheat_to_its_end_leaves_a_warm_tube(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Whatever the heater was read at before it."""
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        for _ in range(20):
            clock.now += 1.0
            window._watch_the_heater(1.0, 0.26)
        self._health_has_warmed(window, HEATED_AT_6V, 6.3, 0.76)
        window._watch_the_heater(6.3, 0.76)
        assert not window._warm_up_is_unfinished()

    def test_the_row_does_not_call_a_cooled_tube_ready(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        self._health_has_warmed(window, HEATED_AT_6V, 6.3, 0.76)
        for _ in range(3):
            window._watch_the_heater(6.3, 0.76)
        assert t("heat.Warmup_ready") in _row(window)
        for _ in range(20):
            clock.now += 1.0
            window._watch_the_heater(1.0, 0.26)
        assert "1.00" in _row(window) and t("heat.On") in _row(window)

    def _health_ends_at_half_the_heater(self, window: Any, clock: _Clock) -> None:
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        window._watch_the_heater(12.6, 0.15)
        MAKE_BUSY[HW_BUSY_HEALTH](window)
        for _ in range(60):
            clock.now += 1.0
            window._watch_the_heater(6.3, 0.1)
        let_the_tester_go(window)

    def test_the_heater_health_gives_back_takes_its_time(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Its test is over at the last step of a sweep, and the supply goes up
        by 0.65 V a second."""
        clock = _Clock(monkeypatch)
        self._health_ends_at_half_the_heater(window, clock)
        uh = 6.3
        while uh < 12.6:
            clock.now += 1.0
            uh = min(12.6, uh + 0.65)
            window._watch_the_heater(uh, 0.012 * uh)
            assert not window._warm_up_is_unfinished()

    def test_one_health_has_not_given_back_lets_the_tube_cool(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = _Clock(monkeypatch)
        self._health_ends_at_half_the_heater(window, clock)
        for _ in range(60):
            clock.now += 1.0
            window._watch_the_heater(6.3, 0.1)
        assert window._warm_up_is_unfinished()

    def test_the_emission_step_of_health_is_its_own_affair(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """It gives the heater back and waits for the tube: the test after it
        did not begin with a warm-up of a warm one."""
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        window._watch_the_heater(6.3, 0.76)
        MAKE_BUSY[HW_BUSY_HEALTH](window)
        for _ in range(60):
            clock.now += 1.0
            window._watch_the_heater(5.0, 0.66)
        let_the_tester_go(window)
        clock.now += 1.0
        window._watch_the_heater(5.4, 0.7)                  # on its way back up
        clock.now += 1.0
        window._watch_the_heater(6.3, 0.76)
        assert not window._warm_up_is_unfinished()

    def test_one_set_low_by_hand_counts_from_its_own_level(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        window.preheat_seconds.setValue(60)
        window.uh_input.setValue(5.0)
        window._watch_the_heater(0.0, 0.0)
        window._watch_the_heater(5.0, 0.66)
        clock.now += 60.0
        assert not window._warm_up_is_unfinished()

    @pytest.mark.parametrize("tube, on", [
        (HEATED_AT_6V, (6.3, 0.76)), (HEATED_BY_CURRENT, (7.0, 0.3))])
    def test_one_brought_up_on_the_manual_tab_goes_by_the_card(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, tube: str,
            on: Tuple[float, float]) -> None:
        """The heater fields empty: the tube was asked about for ever."""
        clock = _Clock(monkeypatch)
        window.lamp_combo.setCurrentText(tube)
        window.preheat_seconds.setValue(60)
        window.uh_input.setValue(0.0)
        window.ih_input.setValue(0.0)
        window._watch_the_heater(0.0, 0.0)
        window._watch_the_heater(*(0.5 * value for value in on))
        clock.now += 1000.0
        assert window._warm_up_is_unfinished()
        window._watch_the_heater(*on)
        clock.now += 60.0
        assert not window._warm_up_is_unfinished()

    def test_without_a_tube_no_level_is_known(self, window: Any) -> None:
        window.uh_input.setValue(0.0)
        window.ih_input.setValue(0.0)
        window.lamps = []
        window._watch_the_heater(0.0, 0.0)
        window._watch_the_heater(6.3, 0.76)
        assert window._warm_up_is_unfinished()

    @pytest.mark.parametrize("uh, ih", [(1.4, 0.02), (0.2, 0.08)])
    def test_one_reading_is_enough_to_be_on(self, window: Any, uh: float, ih: float) -> None:
        """A tube for batteries draws less than a current is counted from;
        one just switched on by its current has hardly a voltage yet."""
        assert not (heater_is_on(uh, True) and heater_is_on(ih, False))
        window._watch_the_heater(uh, ih)
        assert window.warm_up.warm_from_s != math.inf              # (what one seen off comes to)

    def test_a_heater_found_on_is_trusted(self, window: Any) -> None:
        """The program knows nothing of it: it was on before it started."""
        window._watch_the_heater(6.3, 0.76)
        assert not window._warm_up_is_unfinished()

    def test_a_preheat_that_runs_counts_for_itself(self, window: Any) -> None:
        _health_heats(window)
        window._on_preheat_progress(12.6, 0.15, 20)
        until = window.warm_up.warm_from_s
        window._watch_the_heater(0.0, 0.0)
        window._watch_the_heater(12.6, 0.15)
        assert window.warm_up.warm_from_s == until

    def test_the_live_readings_are_watched(self, window: Any) -> None:
        """In volts and amperes as the panel shows them, calibrated."""
        seen: List[Tuple[float, float]] = []
        window._watch_the_heater = lambda uh, ih: seen.append((round(uh, 3), round(ih, 3)))
        window.calibration = CalibrationData()
        window.calibration.set_channel("uh", "read", gain=1.0, offset=0.4)
        window._update_live_params({
            "ua": 0, "ug1": 240, "ug2": 0, "uh": 59, "ih": 76, "ia": 0, "ia_range": 1,
            "ig2": 0, "an": 1, "er": 0})
        assert seen == [(6.3, 0.76)]

    def test_the_points_of_a_scan_are_watched(self, window: Any) -> None:
        seen: List[Tuple[float, float]] = []
        window._watch_the_heater = lambda uh, ih: seen.append((uh, ih))
        window._on_point({"ua": 100.0, "ug1": -8.0, "ug2": 250.0, "ia": 9.0, "ig2": 1.0,
                          "uh": 6.2, "ih": 0.75})
        window._on_point({"ua": 110.0, "ug1": -8.0, "ug2": 250.0, "ia": 9.0, "ig2": 1.0})
        assert seen == [(6.2, 0.75)]

    @pytest.fixture
    def tab(self, window: Any) -> Any:
        window.lamp_combo.setCurrentText(HEATED_AT_6V)      # (one socket, one tube)
        tab = window.health_tab
        tab.tube_combo.setCurrentIndex(tab.tube_combo.findText(HEATED_AT_6V))
        tab.heated: List[str] = []
        tab.launched: List[str] = []
        tab.ctx.request_start_preheat = lambda lamp: tab.heated.append(lamp.tube_type)
        tab._launch_health_worker = lambda client, lamp, *more: tab.launched.append(lamp.tube_type)
        _with(window, _Heater(6.1, 0.74, uh_set=6.1))       # 97 % of it
        return tab

    def test_the_next_test_warms_it_up(self, window: Any, tab: Any) -> None:
        tab.run.auto_preheat_cb.setChecked(True)
        tab._start_test()
        assert tab.launched == [HEATED_AT_6V]               # warm, the level is enough
        tab.launched.clear()
        window.warm_up.starts_from_cold()
        tab._start_test()
        assert (tab.heated, tab.launched, window.asked) == ([HEATED_AT_6V], [], [])

    @pytest.mark.parametrize("yes", [True, False])
    def test_or_asks(self, window: Any, tab: Any, yes: bool) -> None:
        tab.run.auto_preheat_cb.setChecked(False)
        window.warm_up.starts_from_cold()
        window.answer = QMessageBox.Yes if yes else QMessageBox.No
        tab._start_test()
        asked, = window.asked
        assert asked.split("\n\n") == [
            t("msg.Warm_up_unfinished", uh="6.10", ih="0.74", tube=HEATED_AT_6V),
            t("msg.Measure_on_it_anyway")]
        assert tab.launched == ([HEATED_AT_6V] if yes else []) and tab.heated == []

    def test_the_test_its_preheat_was_for_is_not_asked(self, window: Any, tab: Any) -> None:
        window.warm_up.starts_from_cold()
        tab._start_test(preheated=True)
        assert window.asked == [] and tab.launched == [HEATED_AT_6V]

    @pytest.mark.parametrize("run", ["srk", "scan"])
    def test_a_run_that_does_not_heat_asks(self, window: Any, run: str) -> None:
        start, started = TestARunThatDoesNotHeatAsks._runs(window)[run]
        _with(window, _Heater(6.1, 0.74, uh_set=6.1))
        start()
        assert window.asked == [] and started.called
        started.reset_mock()
        window.warm_up.starts_from_cold()
        start()
        assert len(window.asked) == 1 and "6.10" in window.asked[0] and not started.called
        assert t("msg.Warm_up_unfinished", uh="6.10", ih="0.74", tube=HEATED_AT_6V) in window.asked[0]

    def test_one_that_is_off_is_not_called_unfinished(self) -> None:
        assert unfinished_warm_up_text(_Heater(0.2, 0.01), _card(HEATED_AT_6V)) == ""
        assert unfinished_warm_up_text(_Heater(0.2, 0.01), _card(HEATED_BY_CURRENT)) == ""
        text = unfinished_warm_up_text(_Heater(3.0, 0.2), _card(HEATED_BY_CURRENT))
        assert text == t("msg.Warm_up_unfinished", uh="3.00", ih="0.20", tube=HEATED_BY_CURRENT)


@pytest.mark.smoke_ui
class TestAHeaterSetLowByHandIsMeant:
    """4.5 V in the field, auto preheat on: the tube stood at 4.5 V for a
    whole warm-up, and then came the question it could have asked at once."""

    @pytest.mark.parametrize("tube, uh, ih, level", [
        (HEATED_AT_6V, 4.5, None, 4.5), (HEATED_BY_CURRENT, None, 0.2, 0.2)])
    def test_the_target_is_that_of_the_fields(
            self, window: Any, tube: str, uh: Any, ih: Any, level: float) -> None:
        window.lamp_combo.setCurrentText(tube)
        card = _card(tube)
        assert window._preheat_target_of(card) == pytest.approx(card.uh if uh else card.ih)
        if uh:
            window.uh_input.setValue(uh)
        else:
            window.ih_input.setValue(ih)
        assert window._preheat_target_of(card) == pytest.approx(level)
        other = _card(HEATED_AT_12V)                        # not the one of the fields
        assert window._preheat_target_of(other) == other.uh

    @pytest.mark.parametrize("field, heated, asked", [
        (4.5, [], 1), (5.9, [], 1), (6.0, [HEATED_AT_6V], 0), (6.3, [HEATED_AT_6V], 0)])
    def test_and_is_asked_about_at_once(
            self, window: Any, field: float, heated: List[str], asked: int) -> None:
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        window.uh_input.setValue(field)
        _with(window, _Heater(4.5, 0.6, uh_set=4.5))
        tab = window.health_tab
        tab.tube_combo.setCurrentIndex(tab.tube_combo.findText(HEATED_AT_6V))
        tab.run.auto_preheat_cb.setChecked(True)
        seen: List[str] = []
        tab.ctx.request_start_preheat = lambda lamp: seen.append(lamp.tube_type)
        tab._launch_health_worker = MagicMock()
        tab._start_test()
        assert (seen, len(window.asked)) == (heated, asked)
        tab._launch_health_worker.assert_not_called()


@pytest.mark.smoke_ui
class TestATestWaitsForItsOwnPreheat:

    def test_whatever_is_chosen_on_the_measure_tab(self, window: Any) -> None:
        """Another tube chosen there took the mark "done" away in the half
        second before the test looked: it waited to its deadline, 390 s."""
        worker = _health_heats(window)
        done = window.health_tab.ctx.get_preheat_done
        assert not done()
        window._on_preheat_finished()
        worker.isRunning.return_value = False
        assert done()
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        assert done() and not window.preheat_done
        window._start_preheat_of(_card(HEATED_AT_12V))      # the next one is not done
        assert not done()

    def test_one_of_the_measure_tab_is_not_it(self, window: Any) -> None:
        _with(window, _Heater())
        window.scan_ctrl.start_preheat = MagicMock()
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        window._start_preheat()
        window._on_preheat_finished()
        assert window.preheat_done and not window.health_tab.ctx.get_preheat_done()


@pytest.mark.smoke_ui
class TestThePreheatNamesTheTubeItIsOf:

    def test_when_another_tube_is_chosen_while_the_health_tab_heats(self, window: Any) -> None:
        """"Not started" stood for the whole ramp beside readings that rose."""
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        _health_heats(window, HEATED_AT_6V)
        named = f"{t('heat.Preheating')} — {HEATED_AT_6V}"
        assert _row(window).endswith(f"[{named}]")
        window.lamp_combo.setCurrentText(HEATED_BY_CURRENT)
        assert _row(window).endswith(f"[{named}]")
        window._on_preheat_progress(5.9, 0.7, 0)
        assert _row(window) == f"{t('heat.Uh_Ih_live', uh='5.90', ih='0.700')}  [{named}]"
        window.lamp_combo.setCurrentText(HEATED_AT_6V)      # its own: no name is needed
        assert _row(window).endswith(f"[{t('heat.Preheating')}]")

    def test_a_card_read_anew_changes_nothing_of_its_own_preheat(self, window: Any) -> None:
        _with(window, _Heater())
        window.scan_ctrl.start_preheat = MagicMock()
        window.scan_ctrl._preheat_worker = MagicMock()
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        window._start_preheat()
        window._on_preheat_started()
        window._on_preheat_progress(6.3, 0.76, 20)
        row, bar = _row(window), window.heater_row.progress.value()
        assert bar > 0
        window._apply_lamp(HEATED_AT_6V)
        assert (_row(window), window.heater_row.progress.value()) == (row, bar)

    def test_when_the_measure_tab_stands_on_another(self, window: Any) -> None:
        """"Target 12.60 V … 6.30 V … warmed up" beside an ECC83."""
        _with(window, _Heater())
        window.scan_ctrl.start_preheat = MagicMock()
        window.scan_ctrl._preheat_worker = MagicMock()
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        window._start_preheat_of(_card(HEATED_AT_6V))
        steps: List[str] = []
        for step in (window._on_preheat_started,
                     lambda: window._on_preheat_progress(6.3, 0.76, 20),
                     window._on_preheat_finished):
            step()
            steps.append(_row(window))
        read = t("heat.Uh_Ih_live", uh="6.30", ih="0.760")
        assert steps == [_no_readings(f"{t('heat.Preheating')} — {HEATED_AT_6V}"),
                         f"{read}  [{t('heat.Warmup_remaining', remaining=20)} — {HEATED_AT_6V}]",
                         f"{read}  [{t('heat.Warmup_ready')} — {HEATED_AT_6V}]"]
        window._start_preheat()
        window._on_preheat_started()
        assert _row(window).endswith(f"[{t('heat.Preheating')}]")

    def test_its_bar_counts_the_warm_up_alone(self, window: Any) -> None:
        """It stood at 100 % while the heater was still brought up, and went
        back to nothing when the warm-up began."""
        _with(window, _Heater())
        window.scan_ctrl.start_preheat = MagicMock()
        window.scan_ctrl._preheat_worker = MagicMock()
        window.heater_row.progress.setValue(100)               # of the preheat before
        window.preheat_seconds.setValue(40)
        window._start_preheat()
        shown: List[int] = []
        for step in (window._on_preheat_started,
                     lambda: window._on_preheat_progress(2.1, 0.40, 0),
                     lambda: window._on_preheat_progress(6.3, 0.76, 40),
                     lambda: window._on_preheat_progress(6.3, 0.76, 30),
                     lambda: window._on_preheat_progress(6.3, 0.76, 1),
                     lambda: window._on_preheat_progress(6.3, 0.76, 0),
                     window._on_preheat_finished):
            step()
            shown.append(window.heater_row.progress.value())
        assert shown == [0, 0, 0, 25, 97, 97, 100]

    def test_a_preheat_the_health_tab_stopped_can_be_started_again(self, window: Any) -> None:
        _with(window, _Heater())
        window.scan_ctrl.reset_outputs = MagicMock(return_value=None)
        window._on_preheat_started()
        assert not window.preheat_start_btn.isEnabled()
        window._reset_outputs_after_scan(reset_heater=False)
        assert not window.preheat_start_btn.isEnabled()     # it still runs
        window._reset_outputs_after_scan(reset_heater=True)
        assert window.preheat_start_btn.isEnabled()
        assert _row(window) == _no_readings(t("heat.Stopped"))


@pytest.mark.smoke_ui
class TestTheRowOfThePreheatSaysWhatBecameOfIt:
    """The window shows one line, readings and state; the state was set on a
    label that stands in no layout, and the line went on saying "Preheating"
    with the last readings after a Stop."""

    @staticmethod
    def _preheated(window: Any, done: bool = False) -> None:
        _with(window, _Heater())
        window.scan_ctrl.start_preheat = MagicMock()
        window.scan_ctrl.reset_outputs = MagicMock(return_value=None)
        window.scan_ctrl._preheat_worker = MagicMock()
        window.lamp_combo.setCurrentText(HEATED_AT_12V)
        window._start_preheat()
        window._on_preheat_started()
        window._on_preheat_progress(12.6, 0.15, 10)
        if done:
            window._on_preheat_progress(12.6, 0.15, 0)
            window._on_preheat_finished()
            window.scan_ctrl._preheat_worker.isRunning.return_value = False
        assert _row(window).startswith(t("heat.Uh_Ih_live", uh="12.60", ih="0.150"))

    def test_the_line_is_the_one_shown(self, window: Any) -> None:
        assert window.heater_row.line.parent() is not None

    @pytest.mark.parametrize("done", [False, True])
    @pytest.mark.parametrize("stop", ["_stop_preheat", "_reset_outputs_after_scan",
                                      "_on_reset_all_clicked"])
    def test_switched_off(self, window: Any, monkeypatch: pytest.MonkeyPatch,
                          stop: str, done: bool) -> None:
        self._preheated(window, done)
        monkeypatch.setattr(window, "_emergency_zero_outputs", lambda **_kept: [])
        assert window.heater_row.progress.value() > 0
        getattr(window, stop)()
        assert _row(window) == _no_readings(t("heat.Stopped"))
        assert window.heater_row.progress.value() == 0         # nothing is warming up

    @pytest.mark.parametrize("outcome, off", [
        (ResetOutcome(zeroed=ALL_OUTPUTS), True),
        (ResetOutcome(zeroed=HV_OUTPUTS), False),
        (ResetOutcome(zeroed=HV_OUTPUTS + ("Ih",), failed=("Uh",)), False)])
    def test_by_any_reset_that_reached_the_heater(
            self, window: Any, outcome: ResetOutcome, off: bool) -> None:
        """"Warmup ready" stood beside 6.30 V with the heater off."""
        self._preheated(window, done=True)
        before = _row(window)
        window._note_reset_outcome(outcome)
        assert _row(window) == (_no_readings(t("heat.Stopped")) if off else before)
        assert window.preheat_done is not off

    @pytest.mark.parametrize("how", ["a reset", "Reset all of Manual", "its field"])
    def test_one_stopped_half_way_too(self, window: Any, how: str) -> None:
        """"Uh: 3.10 V [Stopped]" with the heater off."""
        worker = _health_heats(window)
        window._on_preheat_progress(3.1, 0.06, 0)
        window.health_tab._stop_keep_heater()
        worker.isRunning.return_value = False
        assert _row(window).startswith(t("heat.Uh_Ih_live", uh="3.10", ih="0.060"))
        _with(window, _Heater(3.1, 0.06))
        if how == "a reset":
            window._note_reset_outcome(ResetOutcome(zeroed=ALL_OUTPUTS))
        elif how == "its field":
            window._on_uh_changed(0.0)
        else:
            window.manual_tab._reset_all()
        assert _row(window) == _no_readings(t("heat.Stopped"))

    def test_a_heater_seen_off_is_off_for_the_row(self, window: Any) -> None:
        """Whoever did it: the tester was restarted."""
        self._preheated(window, done=True)
        window._watch_the_heater(12.5, 0.15)
        assert window.preheat_done
        window._watch_the_heater(0.1, 0.0)
        assert not window.preheat_done and _row(window) == _no_readings(t("heat.Stopped"))

    @pytest.mark.parametrize("stop, asked, line", [
        (None, (), None),                                                # no stop: nothing to say
        (ResetOutcome(zeroed=HV_OUTPUTS), (), "health.Stopped_heater_off"),
        (ResetOutcome(zeroed=HV_OUTPUTS), ALL_OUTPUTS, None),            # its reset has not answered
        (ResetOutcome(zeroed=HV_OUTPUTS, failed=HEATER_OUTPUTS), (), None)])
    def test_the_line_of_a_stop_hears_it_too(self, window: Any, stop: Any,
                                             asked: Tuple[str, ...], line: Any) -> None:
        """It went on saying "heater still on" over a tester just restarted;
        an output named as not reset stays named until a reset reaches it."""
        tab = window.health_tab
        tab.run._stop_line._heard, tab.run._stop_line._asked = stop, asked
        tab.run.progress_label.setText("as it stood")
        window._watch_the_heater(6.3, 0.76)
        assert tab.run.progress_label.text() == "as it stood"
        window._watch_the_heater(0.0, 0.0)
        assert tab.run.progress_label.text() == (t(line) if line else "as it stood")

    @pytest.mark.parametrize("channel, value, writes, off", [
        ("uh", 0.0, [("Uh", 0), ("Ih", 0)], True),
        ("ih", 0.0, [("Uh", 0), ("Ih", 0)], True),
        ("uh", 6.3, [("Uh", encode_uh(6.7)), ("Ih", 0)], False),
        ("ih", 0.3, [("Ih", encode_ih(0.35)), ("Uh", 0)], False)])
    def test_set_of_the_manual_tab(self, window: Any, channel: str, value: float,
                                   writes: List[Tuple[str, int]], off: bool) -> None:
        """A zero went out through the calibration, as its offset; and the
        Health tab went on saying "heater still on"."""
        window.calibration = CalibrationData()
        window.calibration.set_channel("uh", "set", gain=1.0, offset=0.4)
        window.calibration.set_channel("ih", "set", gain=1.0, offset=0.05)
        client = _with(window, _Heater(12.6, 0.15, uh_set=12.6))
        heard: List[ResetOutcome] = []
        window.health_tab.on_reset_outcome = heard.append
        tab = window.manual_tab
        getattr(tab, f"{channel}_spin").setValue(value)
        getattr(tab, f"_set_{channel}")()
        assert client.writes == writes
        assert heard == ([ResetOutcome(zeroed=("Uh", "Ih"))] if off else [])

    def test_a_row_without_readings_is_left_as_it_is(self, window: Any) -> None:
        _with(window, _Heater())
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        before = _row(window)
        assert before == _no_readings(t("heat.Not_started"))
        window._note_reset_outcome(ResetOutcome(zeroed=ALL_OUTPUTS))
        assert _row(window) == before
        # nor after readings that went with another tube
        self._preheated(window, done=True)
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        assert _row(window) == before
        window._note_reset_outcome(ResetOutcome(zeroed=ALL_OUTPUTS))
        assert _row(window) == before

    def test_one_that_runs_says_itself_what_is(self, window: Any) -> None:
        _health_heats(window)
        window._on_preheat_progress(3.1, 0.06, 0)
        before = _row(window)
        window._note_reset_outcome(ResetOutcome(zeroed=ALL_OUTPUTS))
        assert _row(window) == before

    def test_by_reset_all_of_the_manual_tab(self, window: Any) -> None:
        self._preheated(window, done=True)
        window.manual_tab._reset_hv()
        assert window.preheat_done
        window.manual_tab._reset_all()
        assert not window.preheat_done and _row(window) == _no_readings(t("heat.Stopped"))

    @pytest.mark.parametrize("field, held_by_the_other, off", [
        ("uh_input", 0.0, True), ("uh_input", 0.15, False),
        ("ih_input", 0.0, True), ("ih_input", 12.6, False)])
    def test_by_its_field(self, window: Any, field: str, held_by_the_other: float,
                          off: bool) -> None:
        self._preheated(window, done=True)
        other = "ih_set" if field == "uh_input" else "uh_set"
        client = _with(window, _Heater(12.6, 0.15, **{other: held_by_the_other}))
        getattr(window, f"_on_{field[:2]}_changed")(0.0)
        assert client.writes == [(field[:2].capitalize(), 0)]
        assert window.preheat_done is not off

    @pytest.mark.parametrize("held, told", [(0.0, True), (12.6, False)])
    def test_whoever_is_told_of_a_reset_is_told(
            self, window: Any, held: float, told: bool) -> None:
        """The Health tab said "heater still on", the top row "not reset: Uh"."""
        _with(window, _Heater(12.6, 0.15, uh_set=held))
        window._note_reset_outcome(ResetOutcome(failed=("Uh", "Ih")))
        heard: List[ResetOutcome] = []
        window.health_tab.on_reset_outcome = heard.append
        window._on_ih_changed(0.0)
        assert heard == ([ResetOutcome(zeroed=("Uh", "Ih"))] if told else [])
        assert window.outputs_warning_label.isHidden() is told

    def test_a_field_that_was_not_sent_switches_nothing_off(self, window: Any) -> None:
        self._preheated(window, done=True)
        window._hw_busy_reason = lambda *_args, **_more: HW_BUSY_SCAN
        window._on_uh_changed(0.0)
        assert window.preheat_done

    def test_an_emergency_stop_that_did_not_reach_the_heater_keeps_its_readings(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self._preheated(window)
        monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)
        monkeypatch.setattr(window, "_emergency_zero_outputs", lambda **_kept: ["Uh"])
        window._on_reset_all_clicked()
        assert _row(window) == (f"{t('heat.Uh_Ih_live', uh='12.60', ih='0.150')}"
                                f"  [{t('heat.Stopped')}]")

    def test_a_heater_left_on_by_a_scan_leaves_it_warmed_up(self, window: Any) -> None:
        self._preheated(window, done=True)
        window._reset_outputs_after_scan(reset_heater=False)
        assert window.preheat_done and _row(window).endswith(f"[{t('heat.Warmup_ready')}]")
        window._reset_outputs_after_scan(reset_heater=True)
        assert not window.preheat_done

    def test_a_reset_that_could_not_start_switched_nothing_off(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self._preheated(window, done=True)
        monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)
        window.scan_ctrl.reset_outputs = MagicMock(return_value=RESET_DROPPED_PORT_CLOSED)
        before = _row(window)
        window._reset_outputs_after_scan(reset_heater=True)
        assert _row(window) == before and window.preheat_done

    def test_a_locked_window_does_not_get_its_button_back(self, window: Any) -> None:
        self._preheated(window)
        window._emergency_lock = True
        window._reset_outputs_after_scan(reset_heater=True)
        assert not window.preheat_start_btn.isEnabled()

    def test_another_tube_has_no_readings_yet(self, window: Any) -> None:
        self._preheated(window, done=True)
        window.scan_ctrl._preheat_worker = None
        window.lamp_combo.setCurrentText(HEATED_AT_6V)
        assert _row(window) == _no_readings(t("heat.Not_started"))

    def test_a_failure_is_seen(self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self._preheated(window)
        monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)
        window._on_preheat_failed("the port is gone")
        assert _row(window).endswith(f"[{t('heat.Preheat_error')}]")

    def test_one_place_writes_the_state(self) -> None:
        sources = {path.name: path.read_text("utf-8")
                   for path in (ROOT / "app").glob("*.py")}
        assert [name for name, text in sources.items()
                for _ in range(text.count("self.line.setText(") + text.count("heater_row.line.setText("))
                ] == ["heater_row.py"]
