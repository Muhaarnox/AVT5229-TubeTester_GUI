"""What a check of the port has read is of that moment, and of an open port.

"OK: Ua=0" stood on over 250 V put on since; and a check under way when the port
was closed took "Disconnected" off the line for "Serial port is not open", or
lit the green lamp over it. And the preheat button said nothing where it could
not heat, or said it in English.
"""
from __future__ import annotations

import time
from typing import List

import pytest

from app import status_line
from app.main_window import MainWindow
from app.status_line import ABOUT_AN_ANSWER, ABOUT_THE_CARDS, ABOUT_THE_LINK, ABOUT_THE_LOAD, ABOUT_THE_LOG
from app.ui_theme import COLOR_GREEN, connection_led_stylesheet
from i18n_setup import available_locales, translator_for, t
from lm19.safe_reset import NoAnswer
from lm19.simulator.session import SimulatorSession
from tests._sim_rig import wait_for


pytestmark = [pytest.mark.smoke_ui, pytest.mark.timeout(40)]


def _some_seconds_pass(window: MainWindow) -> None:
    driven_by, until = window._answer_holds
    assert 2.0 < until - time.monotonic() <= 15.0       # (read, and gone before it is taken for news)
    window._answer_holds = (driven_by, 0.0)
    _looked_at(window)


def _looked_at(window: MainWindow) -> None:
    """The window has seen by itself that the answer holds no more."""
    wait_for(lambda: not window._answer_timer.isActive(), 3.0)


class TestTheCheck:

    def test_is_shown_for_a_while(self, window: MainWindow, tester: SimulatorSession) -> None:
        stood = window.status_label.text()
        window.test_port_btn.click()
        wait_for(lambda: window._line.tells_of(ABOUT_AN_ANSWER))
        assert window.status_label.text() == t("conn.OK_Ua", value=0)
        _some_seconds_pass(window)
        assert window.status_label.text() == stood and not window._answer_timer.isActive()

    def test_is_seen_over_what_was_not_confirmed(self, window: MainWindow, tester: SimulatorSession) -> None:
        """The button was pressed, and nothing seemed to come of it."""
        window._on_write_failed("Ua", NoAnswer("Ua"))
        stood = window.status_label.text()
        window.test_port_btn.click()
        wait_for(lambda: window.status_label.text() == t("conn.OK_Ua", value=0))
        _some_seconds_pass(window)
        assert window.status_label.text() == stood

    def test_that_failed_stays_till_the_tester_answers(self, window: MainWindow, tester: SimulatorSession) -> None:
        window._on_check_com_fail("no word")
        assert window._line.tells_of(ABOUT_THE_LINK) and not window._line.tells_of(ABOUT_AN_ANSWER)
        window._on_check_com_ok(0)
        assert not window._line.tells_of(ABOUT_THE_LINK)

    @pytest.mark.parametrize("last_word", ["check_ok", "check_fail"])
    def test_under_way_as_the_port_is_closed_says_no_more(
            self, window: MainWindow, tester: SimulatorSession, monkeypatch: pytest.MonkeyPatch,
            last_word: str) -> None:
        manager = window.conn_mgr
        with monkeypatch.context() as patched:
            patched.setattr("app.connection_manager.CheckComWorker.start", lambda _self: None)
            window.test_port_btn.click()
        assert manager._check_com_worker is not None
        manager.disconnect()
        assert manager._check_com_worker is None
        # (its last word was in the queue already)
        manager._on_check_ok(0) if last_word == "check_ok" else manager._on_check_fail("Serial port is not open")
        assert window.status_label.text() == t("conn.Disconnected")
        assert window.conn_led.styleSheet() != connection_led_stylesheet(COLOR_GREEN)


class TestTheStopWithNothingToStop:
    """... of the Measure tab said so for good: over the scan started next, and
    after it."""

    def _pressed(self, window: MainWindow) -> str:
        window.stop_btn.setEnabled(True)
        window._stop_scan()
        return window.status_label.text()

    def test_says_so_for_a_while(self, window: MainWindow, tester: SimulatorSession) -> None:
        stood = window.status_label.text()
        assert self._pressed(window) == t("conn.Nothing_to_stop", button=t("conn.Reset_all"))
        window._look_at_the_answer()
        assert window.status_label.text() != stood
        _some_seconds_pass(window)
        assert window.status_label.text() == stood

    def test_says_it_no_more_once_something_runs(
            self, window: MainWindow, tester: SimulatorSession, monkeypatch: pytest.MonkeyPatch) -> None:
        stood = window.status_label.text()
        self._pressed(window)
        monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="": "scan")
        _looked_at(window)
        assert window.status_label.text() == stood

    def test_nor_of_a_preheat_that_is_over(self, window: MainWindow, tester: SimulatorSession) -> None:
        stood = window.status_label.text()
        window.preheat_enabled.setChecked(True)
        window._start_preheat()
        self._pressed(window)
        assert window.status_label.text() == t(
            "conn.Only_a_preheat_runs", stop=t("heat.Stop"), button=t("conn.Reset_all"))
        window._stop_preheat()
        wait_for(lambda: window._hw_busy_reason() is None, 20.0)
        _looked_at(window)
        assert window.status_label.text() == stood


@pytest.mark.parametrize("about", [
    value for name, value in vars(status_line).items() if name.startswith("ABOUT_")])
def test_what_was_said_of_a_tester_goes_with_the_port(
        window: MainWindow, tester: SimulatorSession, about: str) -> None:
    """All of it but what is of the program itself: "not confirmed - Ua" of one
    connection stood over the next."""
    window._line.say_for_now(about, "said")
    window.conn_mgr.disconnect()
    of_the_program = about in {ABOUT_THE_LOG, ABOUT_THE_LOAD, ABOUT_THE_CARDS}
    assert window.status_label.text() == ("said" if of_the_program else t("conn.Disconnected"))


class TestThePreheatButton:

    @pytest.mark.parametrize("ticked, uh, says", [
        (False, 6.3, "msg.Preheat_is_off"), (True, 0.0, "msg.Preheat_of_nothing")])
    def test_says_why_it_does_not_heat(self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
                                       ticked: bool, uh: float, says: str) -> None:
        window.preheat_enabled.setChecked(ticked)
        window.uh_input.setValue(uh)
        window.ih_input.setValue(0.0)
        window.preheat_start_btn.click()
        assert [text for _kind, text in told] == [t(says, enable=t("heat.Enable_preheat"))]
        assert window.preheat_worker is None or not window.preheat_worker.isRunning()

    def test_in_the_words_of_every_language(self) -> None:
        english = translator_for("en")
        for locale in set(available_locales()) - {"en"}:
            say = translator_for(locale)
            for key in ("msg.Preheat_is_off", "msg.Preheat_of_nothing", "conn.OK_Ua", "msg.Port_does_not_open"):
                assert say(key) != english(key), (locale, key)
