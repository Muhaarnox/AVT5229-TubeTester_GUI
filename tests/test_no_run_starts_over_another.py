"""Nothing is put on a tube somebody else drives, after an emergency stop, or
through a port that is shut.

The buttons of the other runs stay lit while one goes on: what keeps a second
from starting is one question to the arbiter at the head of each. With that
question gone a scan went over a Health test, two threads writing to one
tester, and nothing noticed.
"""
from __future__ import annotations

import logging
from operator import attrgetter
from typing import Callable, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QMessageBox, QPushButton

from app import hw_ownership, manual_tab, srk_widget
from app.hw_ownership import (
    HW_BUSY_HEALTH,
    HW_BUSY_PREHEAT,
    HW_BUSY_RESET,
    HW_BUSY_SCAN,
    HW_BUSY_SRK,
    HW_BUSY_TOKENS,
)
from app.main_window import MainWindow
from app.manual_tab import ManualTab
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.protocol import (
    PARAM_AN, PARAM_IH, PARAM_UA, PARAM_UG1, PARAM_UG2, PARAM_UH, encode_ih, encode_ug1, encode_uh,
)
from lm19.safe_reset import outputs_to_reset
from tests._fake_device import remembers
from tests._main_window import MAKE_BUSY, let_the_tester_go

TUBE = "EL84"

Start = Callable[[MainWindow], object]

# How the user starts each, and the owner it is itself.
STARTS = {
    "a scan": (lambda w: w.run_btn.click(), HW_BUSY_SCAN),
    "S/R/K": (lambda w: w.measure_srk_btn.click(), HW_BUSY_SRK),
    "a Health test": (lambda w: w.health_tab.run.quick_btn.click(), HW_BUSY_HEALTH),
    "a warm-up": (lambda w: w.preheat_start_btn.click(), HW_BUSY_PREHEAT),
}
# The buttons of the "Manual" tab that put something on the tester, those that
# take it off - and whether the heater goes too - and all the others.
BY_HAND = ("ua_btn", "ug1_btn", "ug2_btn", "uh_btn", "ih_btn", "an_set_btn", "apply_all_btn")
TAKES_OFF = {"reset_hv_btn": False, "reset_all_btn": True}
WRITE_NOTHING = {"read_all_btn", "load_lamp_btn", "take_point_btn", "add_to_plot_btn", "clear_points_btn", "copy_points_btn",
                 "save_btn", "chart.ia.color_btn", "chart.ig2.color_btn", "chart.reset_btn"}


class _Asked:
    """What the program said, and what it began."""

    def __init__(self) -> None:
        self.said: List[str] = []
        self.began: List[str] = []


@pytest.fixture
def asked(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Asked]:
    """A window with a tester that takes everything, a tube chosen and warm.
    What a run would do once it is begun is not done."""
    heard = _Asked()
    for kind in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(lambda *said, **_: heard.said.append(said[2])))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *_a, **_k: QMessageBox.StandardButton.Yes))
    window.conn_mgr._client = remembers(MagicMock(is_open=lambda: True), Uh=63)
    window.lamp_combo.setCurrentText(TUBE)
    window.health_tab.refresh_lamps()
    window.health_tab.tube_combo.setCurrentText(TUBE)
    window.warm_up.has_stood(*window._heater_fields(), 3600.0)
    monkeypatch.setattr(window.scan_ctrl, "start_scan", lambda *_a, **_k: heard.began.append("a scan"))
    monkeypatch.setattr(srk_widget, "SrkWorker", lambda *_a, **_k: heard.began.append("S/R/K") or MagicMock())
    monkeypatch.setattr(window.health_tab, "_launch_health_worker", lambda *_a, **_k: heard.began.append("a Health test"))
    monkeypatch.setattr(window.scan_ctrl, "start_preheat", lambda *_a, **_k: heard.began.append("a warm-up"))
    yield heard
    let_the_tester_go(window)
    window.conn_mgr._client = None


def _others(own: Optional[str]) -> List[str]:
    return sorted(HW_BUSY_TOKENS - {own})


OVER_ANOTHER: List[Tuple[str, str]] = [(name, owner) for name, (_start, own) in STARTS.items() for owner in _others(own)]


class TestWhatWritesIsShutByAnEmergencyStop:

    def test_and_every_button_of_it_looks_so(self, window: MainWindow) -> None:
        """"Set" of the anode was lit, and answered with a box."""
        def lit() -> List[str]:
            return [name for name in BY_HAND if getattr(window.manual_tab, name).isEnabled()]

        window._emergency_lock = True
        window._set_write_controls_locked(True)
        assert lit() == []
        window._emergency_lock = False
        window._set_write_controls_locked(False)
        # (of the two of the heater, the one it is set by)
        assert set(BY_HAND) - set(lit()) in ({"uh_btn"}, {"ih_btn"})


class TestAStartIsRefused:

    @pytest.mark.parametrize("name", STARTS)
    def test_not_when_the_tester_is_free(self, window: MainWindow, asked: _Asked, name: str) -> None:
        """(or the ones below would say nothing)"""
        STARTS[name][0](window)
        assert (asked.began, asked.said) == ([name], [])

    @pytest.mark.parametrize("name, owner", OVER_ANOTHER)
    def test_while_another_run_has_the_tester(
            self, window: MainWindow, asked: _Asked, caplog: pytest.LogCaptureFixture, name: str, owner: str) -> None:
        MAKE_BUSY[owner](window)
        with caplog.at_level(logging.WARNING):
            STARTS[name][0](window)
        assert (asked.began, asked.said) == ([], [t("msg.Hw_busy")])
        window.client.set_param.assert_not_called()
        assert owner in caplog.text

    @pytest.mark.parametrize("name", sorted(STARTS.keys() - {"a warm-up"}))
    def test_before_anything_is_asked(self, window: MainWindow, asked: _Asked, monkeypatch: pytest.MonkeyPatch,
                                      name: str) -> None:
        """Of a cold tube without an ID, whose answers would begin nothing."""
        questions: List[str] = []
        monkeypatch.setattr(QMessageBox, "question", staticmethod(
            lambda *said, **_: questions.append(said[2]) or QMessageBox.StandardButton.No))
        window.conn_mgr._client = remembers(MagicMock(is_open=lambda: True))
        window.preheat_enabled.setChecked(False)
        window.lamp_panel.lamp_id_edit.clear()
        MAKE_BUSY[HW_BUSY_RESET](window)
        STARTS[name][0](window)
        assert (questions, asked.began, asked.said) == ([], [], [t("msg.Hw_busy")])

    @pytest.mark.parametrize("name", STARTS)
    def test_after_an_emergency_stop(self, window: MainWindow, asked: _Asked, name: str) -> None:
        window._emergency_lock = True
        # (whether the button is lit or not: a start has other callers)
        window.preheat_start_btn.setEnabled(True)
        STARTS[name][0](window)
        assert (asked.began, asked.said) == ([], [t("msg.Emergency_write_block")])
        window.client.set_param.assert_not_called()

    @pytest.mark.parametrize("name", STARTS)
    @pytest.mark.parametrize("client", [None, MagicMock(is_open=lambda: False)], ids=["never opened", "shut"])
    def test_without_a_port(self, window: MainWindow, asked: _Asked, name: str, client: Optional[MagicMock]) -> None:
        window.conn_mgr._client = client
        STARTS[name][0](window)
        assert (asked.began, asked.said) == ([], [t("msg.Connect_first")])


@pytest.mark.parametrize("button, client", [
    ("reset_all_btn", None), ("test_port_btn", None), ("test_port_btn", MagicMock(is_open=lambda: False))],
    ids=["a stop, never opened", "a check, never opened", "a check, shut"])
def test_what_speaks_to_the_tester_says_that_there_is_none(
        window: MainWindow, asked: _Asked, button: str, client: Optional[MagicMock]) -> None:
    """... and the emergency stop locks nothing: it has stopped nothing. (Over a
    port that was lost it goes on: ``test_a_stop_holds_whatever_was_open``.)"""
    window.conn_mgr._client = client
    getattr(window, button).setEnabled(True)
    getattr(window, button).click()
    assert asked.said == [t("msg.Connect_first")] and not window._emergency_lock


class _Manual:
    """The "Manual" tab without its window: who asks for the tester, and
    whether its outputs are locked, is told by the test."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.owner: Optional[str] = None
        self.locked = False
        self.client = remembers(MagicMock(is_open=lambda: True), Uh=63)
        self.boxes = MagicMock()
        self.boxes.question.return_value = self.boxes.Yes
        for module in (manual_tab, hw_ownership):
            monkeypatch.setattr(module, "QMessageBox", self.boxes)
        self.tab = ManualTab(
            get_client=lambda: self.client, get_app_config=AppConfig, get_calibration=CalibrationData,
            get_write_locked=lambda: self.locked, get_hw_busy=lambda: self.owner,
            on_add_to_main_plot=lambda _points: None, get_current_lamp=lambda: None,
            on_stop_the_run=lambda heater_goes_off: self.stopped.append(heater_goes_off))
        self.stopped: List[bool] = []
        for name, value in (("ua", 100.0), ("ug1", -10.0), ("ug2", 100.0), ("uh", 6.3), ("ih", 0.7)):
            getattr(self.tab, f"{name}_spin").setValue(value)
        self.tab.ih_btn.setEnabled(True)

    def press(self, button: str) -> List[str]:
        """What is said to it."""
        getattr(self.tab, button).click()
        return [call.args[2] for call in self.boxes.warning.call_args_list]


class TestNothingGoesOutByHand:
    """... from the "Manual" tab: there the user does as he likes, but not to
    a tube that another run measures."""

    @pytest.fixture
    def manual(self, monkeypatch: pytest.MonkeyPatch) -> _Manual:
        return _Manual(monkeypatch)

    def test_every_button_is_one_or_the_other(self, manual: _Manual) -> None:
        named = {attrgetter(name)(manual.tab) for name in (*BY_HAND, *TAKES_OFF, *WRITE_NOTHING)}
        assert named == set(manual.tab.findChildren(QPushButton))

    @pytest.mark.parametrize("button", [*BY_HAND, *TAKES_OFF])
    def test_not_so_when_the_tester_is_free(self, manual: _Manual, button: str) -> None:
        assert manual.press(button) == [] and manual.client.set_param.called

    @pytest.mark.parametrize("button, channel, value", [
        ("ua_btn", PARAM_UA, 100), ("ug1_btn", PARAM_UG1, encode_ug1(-10.0)), ("ug2_btn", PARAM_UG2, 100),
        ("uh_btn", PARAM_UH, encode_uh(6.3)), ("ih_btn", PARAM_IH, encode_ih(0.7))])
    def test_a_button_sends_the_field_beside_it(self, manual: _Manual, button: str, channel: str, value: int) -> None:
        manual.press(button)
        # (the other channel of the heater is taken off, and a voltage goes to the anode chosen)
        sent = {call.args[:2] for call in manual.client.set_param.call_args_list if call.args[1] and call.args[0] != PARAM_AN}
        assert sent == {(channel, value)}

    @pytest.mark.parametrize("button", BY_HAND)
    def test_while_a_run_has_the_tester(self, manual: _Manual, button: str) -> None:
        manual.owner = HW_BUSY_HEALTH
        assert manual.press(button) == [t("msg.Hw_busy")]
        manual.client.set_param.assert_not_called()

    @pytest.mark.parametrize("button", BY_HAND)
    def test_after_an_emergency_stop(self, manual: _Manual, button: str) -> None:
        manual.locked = True
        assert manual.press(button) == [t("msg.Emergency_write_block")]
        manual.client.set_param.assert_not_called()

    @pytest.mark.parametrize("owner", [None, HW_BUSY_RESET])
    @pytest.mark.parametrize("button", TAKES_OFF)
    def test_a_reset_is_never_refused(self, manual: _Manual, button: str, owner: Optional[str]) -> None:
        """Not after an emergency stop either: it takes off, and the button is
        lit then."""
        manual.tab.set_write_controls_locked(True)
        manual.locked, manual.owner = True, owner
        assert getattr(manual.tab, button).isEnabled() and manual.press(button) == []
        told = {call.args[0]: call.args[1] for call in manual.client.set_param.call_args_list}
        assert set(told) == set(outputs_to_reset(TAKES_OFF[button]))
        assert not any(told[name] for name in set(told) - {"Ug1"})

    @pytest.mark.parametrize("owner", sorted(HW_BUSY_TOKENS - {HW_BUSY_RESET}))
    @pytest.mark.parametrize("button", TAKES_OFF)
    def test_over_a_run_it_is_the_stop_of_that_run(
            self, manual: _Manual, button: str, owner: str) -> None:
        """"Another measurement is running, wait" was the answer, with 250 V on
        the tube. Its own zeros would be followed by the next setpoint of the
        run."""
        manual.owner = owner
        assert manual.press(button) == []
        if owner == HW_BUSY_PREHEAT and button == "reset_hv_btn":
            # (a preheat puts no voltage on, and goes on)
            assert manual.stopped == [] and manual.client.set_param.call_args_list
            assert manual.client.reads_first.called and not manual.client.goes_first.called
        else:
            assert manual.stopped == [TAKES_OFF[button]]
            manual.client.set_param.assert_not_called()

    def test_a_preheat_a_test_waits_for_is_that_test(self, manual: _Manual) -> None:
        """"Reset HV" let the preheat go on, and ten seconds later the test began
        by itself, with 250 V on the anode."""
        manual.owner, manual.tab.a_test_follows = HW_BUSY_PREHEAT, lambda: True
        assert manual.press("reset_hv_btn") == []
        assert manual.stopped == [False]

    def test_which_the_window_knows(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        waits = window.manual_tab.a_test_follows
        assert waits() is False
        monkeypatch.setattr(type(window.health_tab), "waits_for_its_preheat", True)
        assert waits() is True
