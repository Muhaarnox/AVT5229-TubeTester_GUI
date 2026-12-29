"""A message of the status line about how things stand goes when they do not
stand so any more.

Left there it spoke of a state long gone: "the anode and the screen were
switched off" over 250 V and through the whole of the next scan, "not written"
over a voltage that was, "COM: no answer" beside fresh readings. It clears the
line only of itself, and the line says again what stood behind it: it used to be
left empty.
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QMessageBox

from app import main_window_connection as connection
from app.calibration_tab import _CHANNEL_ROWS
from app.main_window import MainWindow
from app.trip_words import names_of_the_error
from app.ui_theme import COLOR_GREEN, COLOR_ORANGE, connection_led_stylesheet
from i18n_setup import available_locales, locale_override, t
from lm19.calibration import CAL_READ, CHANNEL_UA
from lm19.health_events import HEALTH_EVENT_HEATER_NOT_BACK
from lm19.protocol import PARAM_AN, PARAM_UA, PARAM_UG1, PARAM_UG2, PARAM_UH
from lm19.safe_reset import (
    ALL_OUTPUTS,
    HEATER_OUTPUTS,
    NoAnswer,
    NotConfirmed,
    ResetOutcome,
)
from app.status_line import ABOUT_A_WRITE
from tests._fake_device import HoldsWhatItIsTold

pytestmark = pytest.mark.smoke_ui

READING = {"ua": 0, "ug1": 2400, "ug2": 0, "uh": 63, "ih": 76, "ia": 0, "ia_range": 0,
           "ig2": 0, "an": 1, "er": 0}


class _Tester(HoldsWhatItIsTold):
    """... that leaves the next *unanswered* questions of a name without an
    answer."""

    def __init__(self) -> None:
        super().__init__()
        self.unanswered: Dict[str, int] = {}

    def ask_setpoint(self, name: str) -> int:
        if self.unanswered.get(name, 0):
            self.unanswered[name] -= 1
            raise ValueError("Invalid response: ''")
        return super().ask_setpoint(name)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    """The time of the window's messages, which stands still."""
    made = MagicMock()
    made.monotonic.return_value = 1000.0
    made.time.return_value = 1000.0
    monkeypatch.setattr(connection, "time", made)
    yield made


@pytest.fixture
def tester(window: MainWindow) -> Iterator[_Tester]:
    made = _Tester()
    window.conn_mgr._client = made
    yield made
    window.conn_mgr._client = None


def _line(window: MainWindow) -> str:
    return window.status_label.text()


def _lamp(window: MainWindow, colour: str) -> bool:
    return window.conn_led.styleSheet() == connection_led_stylesheet(colour)


def _has_nothing_to_tell(window: MainWindow) -> bool:
    """... but how things stand (the window has opened no port)."""
    return _line(window) == t("conn.Disconnected")


class TestTheVoltagesTakenOffForTheAnode:

    @pytest.fixture
    def said(self, window: MainWindow, tester: _Tester, clock: MagicMock) -> str:
        tester.sets.update(Ua=250, Ug2=200)
        window._send_from_a_control(PARAM_AN, 2)
        tester.sets.update(Ua=0, Ug2=0)
        assert _line(window) == t("conn.Off_for_the_anode", anode=2)
        return _line(window)

    @pytest.mark.parametrize("field, value", [("ua", 250.0), ("ug2", 200.0)])
    def test_put_on_again_by_hand(self, window: MainWindow, said: str, field: str,
                                  value: float) -> None:
        window.lamp_combo.setCurrentText("ECC82")       # (either anode is its own)
        window.manual_tab.anode_2.setChecked(True)
        getattr(window.manual_tab, f"{field}_spin").setValue(value)
        getattr(window.manual_tab, f"{field}_btn").click()
        assert _has_nothing_to_tell(window)

    def test_a_grid_and_a_zero_put_nothing_on(self, window: MainWindow, said: str) -> None:
        window.manual_tab.ug1_btn.click()
        window.manual_tab.ua_spin.setValue(0.0)
        window.manual_tab.ua_btn.click()
        assert _line(window) == said

    @pytest.mark.parametrize("seen", [dict(ua=250), dict(ua=250, ug2=200)])
    def test_seen_in_a_reading_whoever_put_them_on(
            self, window: MainWindow, said: str, clock: MagicMock, seen: Dict[str, int]) -> None:
        clock.monotonic.return_value += connection.READING_ON_ITS_WAY_S + 0.1
        window._update_live_params({**READING, "ua": 12})       # (a supply that is off)
        assert _line(window) == said
        window._update_live_params({**READING, **seen})
        assert _has_nothing_to_tell(window)

    def test_seen_in_a_point_of_a_run(self, window: MainWindow, said: str, clock: MagicMock) -> None:
        clock.monotonic.return_value += connection.READING_ON_ITS_WAY_S + 0.1
        window._update_live_from_point({"ua": 100.0, "ug1": -8.0, "ug2": 0.0, "ia": 3.0})
        assert _has_nothing_to_tell(window)

    def test_a_reading_taken_before_the_switch_comes_after_it(
            self, window: MainWindow, said: str) -> None:
        window._update_live_params({**READING, "ua": 250, "ug2": 200})
        assert _line(window) == said


class TestASetpointThatDidNotGetThrough:

    @staticmethod
    def _press(window: MainWindow) -> None:
        window.manual_tab.ua_spin.setValue(250.0)
        window.manual_tab.ua_btn.click()

    def test_one_that_went_out_is_not_called_unwritten(
            self, window: MainWindow, tester: _Tester) -> None:
        """Its answer was lost, and 250 V stood under "not written"."""
        tester.unanswered[PARAM_UA] = 1
        self._press(window)
        assert tester.sets[PARAM_UA] == 250
        assert _line(window) == t("conn.Write_not_confirmed", channel=PARAM_UA)
        assert _lamp(window, COLOR_ORANGE)

    def test_one_nobody_confirmed_may_stand(self, window: MainWindow, tester: _Tester) -> None:
        """By the last reading there was nothing on the tube, and the button of
        the stop, the sleep of the computer and the end of the program went by
        that."""
        window._see_the_voltages(0.0, 0.0)
        assert not window._a_voltage_stands()
        tester.unanswered[PARAM_UA] = 1
        self._press(window)
        assert window._a_voltage_stands()
        window._see_the_voltages(0.0, 0.0)
        assert not window._a_voltage_stands()

    def test_an_unconfirmed_bias_is_no_voltage_on_the_tube(self, window: MainWindow, tester: _Tester) -> None:
        window._see_the_voltages(0.0, 0.0)
        tester.unanswered[PARAM_UG1] = 1
        window.manual_tab.ug1_btn.click()
        assert _line(window) == t("conn.Write_not_confirmed", channel=PARAM_UG1)
        assert not window._a_voltage_stands()

    def test_one_that_did_not_is(self, window: MainWindow, tester: _Tester) -> None:
        tester.unanswered["Er"] = 1
        self._press(window)
        assert tester.sets.get(PARAM_UA, 0) == 0
        assert _line(window) == t("conn.Write_failed", channel=PARAM_UA,
                                  message=t("cal.Wiz_no_answer"))

    @pytest.mark.parametrize("lost", [PARAM_UA, "Er"])
    def test_the_next_press_that_gets_through_takes_it_away(
            self, window: MainWindow, tester: _Tester, lost: str) -> None:
        tester.unanswered[lost] = 1
        self._press(window)
        assert not _has_nothing_to_tell(window)
        window.manual_tab.ug1_btn.click()               # (another output)
        assert not _has_nothing_to_tell(window)
        self._press(window)
        assert _has_nothing_to_tell(window) and _lamp(window, COLOR_GREEN)

    @pytest.mark.parametrize("button, gone", [("reset_hv_btn", True), ("reset_all_btn", True)])
    def test_so_does_a_reset_that_reaches_it(self, window: MainWindow, tester: _Tester,
                                             button: str, gone: bool) -> None:
        tester.unanswered[PARAM_UA] = 1
        self._press(window)
        getattr(window.manual_tab, button).click()
        assert _has_nothing_to_tell(window) is gone
        # ... and the lamp of the link with it: it stayed orange over a
        # line that answers
        assert _lamp(window, COLOR_GREEN)

    def test_one_that_does_not_reach_it_leaves_it(self, window: MainWindow, tester: _Tester) -> None:
        tester.unanswered[PARAM_UA] = 1
        self._press(window)
        window._note_reset_outcome(ResetOutcome(
            zeroed=HEATER_OUTPUTS, failed=tuple(set(ALL_OUTPUTS) - set(HEATER_OUTPUTS))))
        assert _line(window) == t("conn.Write_not_confirmed", channel=PARAM_UA)

    def test_a_field_of_the_window_says_the_same(self, window: MainWindow, tester: _Tester) -> None:
        tester.unanswered[PARAM_UH] = 1
        assert window._send_from_a_control(PARAM_UH, 63) is False
        assert _line(window) == t("conn.Write_not_confirmed", channel=PARAM_UH)
        assert window._send_from_a_control(PARAM_UH, 63) is True
        assert _has_nothing_to_tell(window)

    @pytest.mark.parametrize("runs", [True, False], ids=["of a test", "of one that was stopped"])
    def test_a_heater_an_emission_test_does_not_get_back_is_told_there(
            self, window: MainWindow, runs: bool) -> None:
        """The tube stands under its voltages short of heat, whatever became of
        the test: a stopped one has nobody else to say it."""
        window.health_tab.run.goes_on = runs
        window.health_tab.run._on_progress({"event": HEALTH_EVENT_HEATER_NOT_BACK, "channel": PARAM_UH,
                                        "failure": NotConfirmed("no answer")})
        assert _line(window) == t("conn.Write_not_confirmed", channel=PARAM_UH)
        assert _lamp(window, COLOR_ORANGE)
        window.health_tab.run.goes_on = False

    @pytest.mark.parametrize("uh", [6.3, 0.0], ids=["it stands", "it is off"])
    @pytest.mark.parametrize("failure, over", [(NotConfirmed("no answer"), True), (NoAnswer("no answer"), False)],
                             ids=["not confirmed", "not sent"])
    def test_the_readings_of_the_heater_end_the_doubt_about_it(
            self, window: MainWindow, uh: float, failure: Exception, over: bool) -> None:
        """"It may stand on the tube" went through the whole of the next test,
        over the figures of that heater. (One that did not go out is not what
        was asked for, whatever stands there.)"""
        window._on_write_failed(PARAM_UH, failure)
        window.heater_row.forget_where_it_stood()
        for _look in range(2):          # (one on its way does not tell)
            window._watch_the_heater(uh, 0.0)
        assert _has_nothing_to_tell(window) is over

    @pytest.mark.parametrize("button", ["test_set_btn", "test_raw_btn"])
    @pytest.mark.parametrize("lost, held, says", [
        (PARAM_UA, 250, "conn.Write_not_confirmed"), ("Er", 0, "cal.Test_set_failed")])
    def test_the_buttons_of_the_calibration_tell_them_apart(
            self, window: MainWindow, tester: _Tester, monkeypatch: pytest.MonkeyPatch,
            button: str, lost: str, held: int, says: str) -> None:
        """Hands may be on the leads: "failed" was said over 250 V."""
        told: List[str] = []
        monkeypatch.setattr(QMessageBox, "warning", staticmethod(
            lambda _parent, _title, text: told.append(text)))
        tab = window.calibration_tab
        tab.coeff_table.setCurrentCell(_CHANNEL_ROWS.index((CHANNEL_UA, CAL_READ)), 0)
        tab.test_spin.setValue(250.0)
        tester.unanswered[lost] = 1
        getattr(tab, button).click()
        assert tester.sets.get(PARAM_UA, 0) == held
        assert told == [t(says, channel=PARAM_UA, param=PARAM_UA,
                          error=t("cal.Wiz_no_answer"))]

    @pytest.mark.parametrize("failure", [NoAnswer("x"), NotConfirmed("x"), OSError("x")])
    def test_the_line_gone_dead_does_not_cover_it(self, window: MainWindow, failure: Exception) -> None:
        """The panels say that nobody answers, and the lamp; that a voltage may
        be on the line alone."""
        window._on_write_failed(PARAM_UA, failure)
        said = _line(window)
        window._on_live_params_error("Invalid snapshot: ''")
        assert _line(window) == said
        assert t("live.No_answer_tag") in window.live_panel.title()
        window._line.no_longer(ABOUT_A_WRITE + PARAM_UA)
        window._on_live_params_error("Invalid snapshot: ''")
        assert _line(window) == t("conn.COM_error", message="Invalid snapshot: ''")

    @pytest.mark.parametrize("locale", sorted(available_locales()))
    def test_the_two_are_told_apart_in_every_language(self, locale: str) -> None:
        with locale_override(locale):
            sent = t("conn.Write_not_confirmed", channel="Ua")
            assert "Ua" in sent and "%{" not in sent
            assert sent != t("conn.Write_failed", channel="Ua", message="")


class TestATripOfTheTester:
    """A setpoint of a field of the window refused over it: the words stood
    ten seconds and more after the knob was turned."""

    @pytest.fixture
    def said(self, window: MainWindow, tester: _Tester) -> str:
        tester.sets["Er"] = 2
        assert window._send_from_a_control(PARAM_UH, 63) is False
        assert tester.sets.get(PARAM_UH, 0) == 0
        return _line(window)

    def test_is_told(self, said: str) -> None:
        assert said == t("cal.Trip_stands", error=names_of_the_error(2))

    def test_stays_while_the_error_does(self, window: MainWindow, said: str) -> None:
        window._update_live_params({**READING, "er": 2})
        assert _line(window) == said

    def test_goes_with_the_first_reading_without_it(self, window: MainWindow, said: str) -> None:
        window._update_live_params(dict(READING))
        assert _has_nothing_to_tell(window)

    def test_is_told_by_the_reading_that_shows_it(self, window: MainWindow) -> None:
        """The voltages went off by themselves, and the line spoke of the port
        until somebody tried to put them back."""
        window._on_connected("COM7")
        window._update_live_params({**READING, "er": 2})
        assert _line(window) == t("cal.Trip_stands", error=names_of_the_error(2))
        window._update_live_params(dict(READING))
        assert _line(window) == t("conn.Connected", port="COM7")

    def test_leaves_what_stands_behind_it(self, window: MainWindow, said: str) -> None:
        window._line.say("the port is open")
        assert _line(window) == said
        window._update_live_params(dict(READING))
        assert _line(window) == "the port is open"


class TestATesterThatDoesNotAnswer:

    def test_the_next_reading_takes_it_away(self, window: MainWindow) -> None:
        """The line names the port that is open: the list beside it is there
        to choose another from."""
        window._on_connected("COM7")
        assert window.port_combo.currentText() != "COM7"
        window._on_live_params_error("Invalid response: ''")
        assert _line(window) == t("conn.COM_error", message="Invalid response: ''")
        assert _lamp(window, COLOR_ORANGE)
        window._update_live_params(dict(READING))
        assert _line(window) == t("conn.Connected", port="COM7")
        assert _lamp(window, COLOR_GREEN)

    def test_a_reading_like_any_other_changes_neither(self, window: MainWindow) -> None:
        window._line.say("Connected")
        window._set_connection_led(COLOR_ORANGE)        # (by a check of the port)
        window._update_live_params(dict(READING))
        assert _line(window) == "Connected" and _lamp(window, COLOR_ORANGE)


def test_every_way_of_writing_tells_the_window(window: MainWindow) -> None:
    """The Manual tab and the fields of the window: what got through, and what
    did not."""
    told: Any = window.manual_tab
    assert told.on_written == window._on_written
    assert told.on_write_failed == window._on_write_failed
    assert told.on_switched_off == window._say_it_is_off_for_the_anode
    assert PARAM_UG2 in ALL_OUTPUTS
