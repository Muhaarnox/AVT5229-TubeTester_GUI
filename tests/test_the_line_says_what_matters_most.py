"""The top line of the window has one place for everything it tells, and what
matters most stands there.

Each message used to be written over the one before: "OK: Ua=0" of a check of
the port over the emergency stop that kept the buttons locked, "the voltages
are off" wiped out by the very press that put the screen on alone. One that
left on its own left the line empty, and some never left.
"""
from __future__ import annotations

import itertools
import logging
import re
from typing import Callable, List, Optional

import pytest
from PySide6.QtWidgets import QApplication, QDialog, QLabel

from app import status_line
from app.calibration_wizard import CalibrationWizard
from app.hw_ownership import HW_BUSY_HEALTH, HW_BUSY_PREHEAT, HW_BUSY_SCAN, HW_BUSY_SRK
from app.main_window import MainWindow
from app.status_line import (
    ABOUT_A_REFUSAL,
    ABOUT_A_WRITE,
    ABOUT_AN_ANSWER,
    ABOUT_THE_LINK,
    ABOUT_THE_RESET,
    ABOUT_THE_SCREEN,
    ABOUT_THE_STOP,
    StatusLine,
)
from i18n_setup import t
from lm19.label_formats import warned
from lm19.protocol import PARAM_UA, PARAM_UG2
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import stands
from tests._sim_rig import wait_for


pytestmark = pytest.mark.usefixtures("qapp")

KINDS = [value for name, value in vars(status_line).items() if name.startswith("ABOUT_")]


def _said(window: MainWindow) -> str:
    return window.status_label.text()


class TestOfSeveralThingsAtOnce:

    @pytest.fixture
    def label(self) -> QLabel:
        return QLabel("the port is open")

    @pytest.mark.parametrize("one, other", itertools.combinations(KINDS, 2))
    def test_the_same_one_is_shown_whichever_came_first(self, label: QLabel, one: str, other: str) -> None:
        shown = []
        for first, second in ((one, other), (other, one)):
            line = StatusLine(label)
            line.say_for_now(first, first)
            line.say_for_now(second, second)
            shown.append(label.text())
        assert shown[0] == shown[1]

    def test_what_holds_the_buttons_and_what_burns_the_tube_come_before_the_rest(
            self, label: QLabel) -> None:
        line = StatusLine(label)
        for kind in KINDS:
            line.say_for_now(kind, kind)
        shown = []
        for _ in KINDS:
            shown.append(label.text())
            line.no_longer(label.text())
        # (a button answers for some seconds, and nothing of the rest is lost)
        assert shown[:4] == [ABOUT_THE_STOP, ABOUT_THE_SCREEN, ABOUT_AN_ANSWER, ABOUT_A_WRITE]
        assert sorted(shown) == sorted(KINDS)
        assert label.text() == "the port is open"

    def test_of_two_alike_the_later(self, label: QLabel) -> None:
        line = StatusLine(label)
        for name in (PARAM_UA, PARAM_UG2, PARAM_UA):
            line.say_for_now(ABOUT_A_WRITE + name, name)
        assert label.text() == PARAM_UA
        line.no_longer(ABOUT_A_WRITE + PARAM_UA)
        assert label.text() == PARAM_UG2

    def test_how_things_stand_waits_behind_them(self, label: QLabel) -> None:
        """A check of the port answered over the emergency stop."""
        line = StatusLine(label)
        line.say_for_now(ABOUT_THE_STOP, "stopped")
        line.say("OK: Ua=0")
        assert label.text() == "stopped"
        assert line.no_longer(ABOUT_THE_STOP) is True
        assert label.text() == "OK: Ua=0"
        assert line.no_longer(ABOUT_THE_STOP) is False


class TestTheEmergencyStop:

    def test_a_check_of_the_port_does_not_cover_it(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple]) -> None:
        window.manual_tab.reset_hv_btn.click()
        window._on_reset_all_clicked()
        assert _said(window) == t("conn.Emergency_stop")
        window._check_com()
        wait_for(lambda: window._line.tells_of(ABOUT_AN_ANSWER))
        assert _said(window) == t("conn.Emergency_stop")
        assert not window.manual_tab.ua_btn.isEnabled()
        assert not window.health_tab.run.quick_btn.isEnabled()

    @pytest.mark.parametrize("answer", [lambda window: window._on_check_com_ok(0),
                                        lambda window: window._on_check_com_fail("no answer")])
    def test_nor_does_it_change_the_lamp(self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
                                         answer: Callable[[MainWindow], None]) -> None:
        """Green beside "EMERGENCY STOP" says that all is well."""
        window._on_reset_all_clicked()
        lamp = window.conn_led.styleSheet()
        answer(window)
        assert window.conn_led.styleSheet() == lamp
        window._emergency_lock = False
        answer(window)
        assert window.conn_led.styleSheet() != lamp

    def test_it_goes_with_the_port(self, window: MainWindow, tester: SimulatorSession,
                                   told: List[tuple]) -> None:
        window._on_reset_all_clicked()
        window.conn_mgr.disconnect()
        assert _said(window) == t("conn.Disconnected")
        assert not window._line.tells_of(ABOUT_THE_STOP)


class TestAScreenWithoutAnAnode:
    """It takes the whole cathode current: 7.75 W on an EL84 of 2, and the
    protection of the tester does not see it. The user is told; what he set
    stays as he set it."""

    @staticmethod
    def _at_its_point(window: MainWindow, tester: SimulatorSession) -> None:
        tab = window.manual_tab
        tab._load_from_lamp()
        tab.apply_all_btn.click()
        wait_for(lambda: tester.device._setpoint["Ua"] == 250 and tester.device._setpoint["Ug2"] == 250)

    @staticmethod
    def _warned(window: MainWindow) -> bool:
        return window._line.tells_of(ABOUT_THE_SCREEN)

    def test_the_anode_taken_off_by_hand(self, window: MainWindow, tester: SimulatorSession,
                                         caplog: pytest.LogCaptureFixture) -> None:
        self._at_its_point(window, tester)
        with caplog.at_level(logging.WARNING, logger="app.main_window_connection"):
            window.manual_tab.ua_spin.setValue(0.0)
            window.manual_tab.ua_btn.click()
            wait_for(lambda: self._warned(window) and _watts(_said(window)) > 4.0)
        # (what it reads, which may be a volt below what it is set to)
        volts = int(re.search(r"\d+", _said(window)).group())
        assert volts in (249, 250)
        assert _said(window) == warned(t("conn.Screen_without_anode_of", ug2=f"{volts}",
                                         pg2=f"{_watts(_said(window)):.1f}", limit="2"))
        assert stands(tester)["Ua"] == 0 and stands(tester)["Ug2"] == 250
        # ... written down once, not twice a second
        assert len([r for r in caplog.records if "without an anode" in r.getMessage()]) <= 1
        assert len([r for r in caplog.records if "The screen takes" in r.getMessage()]) == 1

    def test_the_screen_put_on_alone_after_a_switch_of_the_anode(
            self, window: MainWindow, tester: SimulatorSession) -> None:
        """The switch took both off and said so - and the press that put the
        screen on wiped that out."""
        self._at_its_point(window, tester)
        window.lamp_combo.setCurrentText("ECL82P")
        window._send_from_a_control("An", 2)
        wait_for(lambda: stands(tester)["Ua"] == 0)
        window.manual_tab.anode_2.setChecked(True)
        window.manual_tab.ug2_spin.setValue(200.0)
        window.manual_tab.ug2_btn.click()
        assert stands(tester)["Ug2"] == 200
        wait_for(lambda: self._warned(window))
        assert " 200 " in _said(window) or " 199 " in _said(window)

    def test_it_goes_when_the_anode_is_back(self, window: MainWindow, tester: SimulatorSession) -> None:
        self._at_its_point(window, tester)
        window.manual_tab.ua_spin.setValue(0.0)
        window.manual_tab.ua_btn.click()
        wait_for(lambda: self._warned(window))
        window.manual_tab.ua_spin.setValue(250.0)
        window.manual_tab.ua_btn.click()
        wait_for(lambda: not self._warned(window))
        assert _said(window) == t("conn.Connected", port="SIM")

    @pytest.mark.parametrize("data", [
        dict(ua=0, ug2=0), dict(ua=250, ug2=250, ig2=550), dict(ua=0, ug2=12), dict(ua=0, ug2=200, ig2=0)],
        ids=["both off", "both on", "a supply that is off reads a few volts", "nothing flows"])
    def test_there_is_nothing_to_tell_of(self, window: MainWindow, data: dict) -> None:
        """A triode has no screen on its second supply, an empty socket under
        calibration no tube: nothing flows there."""
        window.lamp_combo.setCurrentText("EL84")
        window._see_what_the_screen_takes({"ig2": 3000, **data})
        assert not self._warned(window)

    @pytest.mark.parametrize("run, told", [
        (HW_BUSY_SCAN, False), (HW_BUSY_SRK, False), (HW_BUSY_HEALTH, False), (HW_BUSY_PREHEAT, True), (None, True)])
    def test_a_run_that_goes_there_watches_it_itself(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch, run: Optional[str], told: bool) -> None:
        """At the beginning of every curve of a scan from 0 V: "the screen at
        249 V, and no voltage on the anode" - with the limit of the tube chosen
        for the next one."""
        monkeypatch.setattr(window, "_hw_busy_reason", lambda: run)
        window._see_what_the_screen_takes({"ua": 0, "ug2": 250, "ig2": 3000})
        assert self._warned(window) is told

    def test_a_resistor_under_the_calibration_is_no_screen(
            self, window: MainWindow, tester: SimulatorSession, monkeypatch: pytest.MonkeyPatch) -> None:
        """The page of the current of the second supply drives one, alone: 7 W
        of a resistor of 10 were told as those of an EL84."""
        said: List[bool] = []

        def with_the_screen_alone(_wizard: object = None) -> int:
            window._see_what_the_screen_takes({"ua": 0, "ug2": 200, "ig2": 3500})
            said.append(self._warned(window))
            return QDialog.DialogCode.Rejected

        monkeypatch.setattr(CalibrationWizard, "exec", with_the_screen_alone)
        window.calibration_tab.coeff_table.setCurrentCell(0, 0)
        window.calibration_tab._start_wizard()
        assert said == [False]
        with_the_screen_alone()
        assert said == [False, True]

    def test_one_over_its_rating_beside_an_anode(self, window: MainWindow) -> None:
        """3.3 W of 2 with the grid at 0 V, and the line said "Connected"."""
        window.lamp_combo.setCurrentText("EL84")
        window._see_what_the_screen_takes({"ua": 250, "ug2": 250, "ig2": 1320})
        assert _said(window) == warned(t("conn.Screen_over_its_rating", tube="EL84", ug2="250", pg2="3.3", limit="2"))
        window._see_what_the_screen_takes({"ua": 250, "ug2": 250, "ig2": 780})
        assert not self._warned(window)

    @pytest.mark.parametrize("chosen, limit", [("EL84", "2"), ("ECC82", None)])
    def test_it_goes_by_the_current_not_by_the_tube_chosen(
            self, window: MainWindow, chosen: str, limit: Optional[str]) -> None:
        """A triode chosen for the next run took the warning off an EL84 with
        7.3 W on its screen."""
        window.lamp_combo.setCurrentText(chosen)
        window._see_what_the_screen_takes({"ua": 0, "ug2": 250, "ig2": 3000})
        named = dict(ug2="250", pg2="7.5")
        assert _said(window) == warned(t("conn.Screen_without_anode", **named) if limit is None
                                       else t("conn.Screen_without_anode_of", limit=limit, **named))


def _watts(text: str) -> float:
    """The power named in the line: its one figure with a tenth."""
    return float(re.search(r"\d+\.\d", text).group())


class TestWhatIsNoLongerSo:

    def test_a_reset_that_failed_goes_with_one_that_did_not(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple]) -> None:
        window._on_reset_failed("no answer")
        assert _said(window) == t("conn.Reset_error", message="no answer")
        window.manual_tab.reset_all_btn.click()
        wait_for(lambda: not window._line.tells_of(ABOUT_THE_RESET))
        assert _said(window) == t("conn.Connected", port="SIM")

    def test_a_refusal_leaves_the_line_as_it_was(self, window: MainWindow, tester: SimulatorSession) -> None:
        """... not empty."""
        window._line.say_for_now(ABOUT_A_REFUSAL, "not now")
        window._line.no_longer(ABOUT_A_REFUSAL)
        assert _said(window) == t("conn.Connected", port="SIM")

    def test_a_link_that_is_back(self, window: MainWindow, tester: SimulatorSession) -> None:
        window._on_live_params_error("nobody")
        assert window._line.tells_of(ABOUT_THE_LINK)
        wait_for(lambda: not window._line.tells_of(ABOUT_THE_LINK))


class TestAStopWithNothingToStop:

    def test_without_a_port_it_says_nothing_of_outputs(self, window: MainWindow, told: List[tuple]) -> None:
        """"Outputs NOT reset" stood in red over a tester nobody was connected
        to, and stayed there when somebody was."""
        window._stop_preheat()
        QApplication.processEvents()
        assert not window.outputs_warning_label.text()
        assert not window._unreset_outputs.names
        assert told == []
