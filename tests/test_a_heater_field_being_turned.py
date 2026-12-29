"""A field of the heater that is being turned: an arrow held, the wheel.

Each step went to the tester by itself, and the window hears no button while
one is sent: ten of them held an emergency stop up for two seconds.
"""
from __future__ import annotations

from typing import Iterator, List, Tuple

import pytest

from app import main_window as module
from app.main_window import MainWindow
from lm19.protocol import PARAM_IH, PARAM_UH, encode_ih, encode_uh
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import stands
from tests._sim_rig import wait_for


pytestmark = pytest.mark.smoke_ui


@pytest.fixture
def sent(window: MainWindow, tester: SimulatorSession, monkeypatch: pytest.MonkeyPatch) -> Iterator[List[Tuple]]:
    """What the fields of the heater send, zeros of the other channel apart."""
    said: List[Tuple] = []
    window.preheat_enabled.setChecked(True)
    real = window._send_from_a_control
    monkeypatch.setattr(window, "_send_from_a_control", lambda name, code: (
        said.append((name, code)) if code else None, real(name, code))[1])
    yield said


def _turned(window: MainWindow, upto: float, steps: int = 10) -> None:
    """The wheel over the field of the voltage, from its figure to *upto*."""
    begins = window.uh_input.value()
    for step in range(1, steps + 1):
        window.uh_input.setValue(begins + (upto - begins) * step / steps)


def _rests(window: MainWindow) -> None:
    wait_for(lambda: not window._heater_field_timer.isActive(), 3.0)


def test_one_step_goes_at_once(window: MainWindow, sent: List[Tuple]) -> None:
    window.uh_input.setValue(6.1)
    assert sent == [(PARAM_UH, encode_uh(6.1))]


def test_of_many_the_first_goes_and_the_last(
        window: MainWindow, tester: SimulatorSession, sent: List[Tuple]) -> None:
    _turned(window, 5.0)
    first = sent[0]
    assert sent == [first] and first[1] > encode_uh(5.0)
    _rests(window)
    assert sent == [first, (PARAM_UH, encode_uh(5.0))]
    assert stands(tester)["Uh"] == encode_uh(5.0)


def test_a_field_turned_on_goes_on_waiting(window: MainWindow, sent: List[Tuple]) -> None:
    assert module._HEATER_FIELD_RESTS_MS < 1000
    half = module._HEATER_FIELD_RESTS_MS / 2
    _turned(window, 5.0)
    left = window._heater_field_timer.remainingTime
    wait_for(lambda: left() < half, 1.0)
    window.uh_input.setValue(4.9)
    assert left() > half and len(sent) == 1
    _rests(window)
    assert sent[1:] == [(PARAM_UH, encode_uh(4.9))]


def test_the_last_of_the_two_fields_speaks(window: MainWindow, sent: List[Tuple]) -> None:
    window.ih_input.setValue(0.1)
    window.uh_input.setValue(6.2)
    window.ih_input.setValue(0.2)
    _rests(window)
    assert sent == [(PARAM_IH, encode_ih(0.1)), (PARAM_IH, encode_ih(0.2))]


def test_a_zero_that_waits_goes_as_any_other(
        window: MainWindow, tester: SimulatorSession, sent: List[Tuple]) -> None:
    """The heater switched off by the wheel: the first step was on its way."""
    _turned(window, 0.0)
    assert stands(tester)["Uh"] > 0
    _rests(window)
    assert stands(tester)["Uh"] == 0


class TestAFieldThatCommandsNothing:

    @pytest.fixture(autouse=True)
    def _anew(self, sent: List[Tuple]) -> None:
        self.sent = sent

    def _nothing_goes(self, window: MainWindow) -> None:
        window.uh_input.setValue(5.0)
        window.ih_input.setValue(0.3)
        _rests(window)
        assert self.sent == []

    def test_with_the_heater_left_to_another_supply(self, window: MainWindow) -> None:
        window.preheat_enabled.setChecked(False)
        self._nothing_goes(window)

    def test_after_an_emergency_stop(self, window: MainWindow) -> None:
        """The tester would refuse it: nothing is said of what nobody asked."""
        window._on_reset_all_clicked()
        wait_for(lambda: window._hw_busy_reason() is None, 5.0)
        self._nothing_goes(window)
        window.lamp_combo.setCurrentText("ECC83")       # (it has two to choose from)
        window.lamp_panel.anode_2.click()
        assert window.lamp_panel.anode() == 2 and self.sent == []


class TestWhatWaitsGoesNoMore:

    def _nothing_more_goes(self, window: MainWindow, sent: List[Tuple]) -> None:
        _rests(window)
        assert window._heater_waits is None and len(sent) == 1

    def test_after_an_emergency_stop(
            self, window: MainWindow, tester: SimulatorSession, sent: List[Tuple]) -> None:
        _turned(window, 5.0)
        window._on_reset_all_clicked()
        self._nothing_more_goes(window, sent)
        wait_for(lambda: window._hw_busy_reason() is None, 5.0)
        assert stands(tester)["Uh"] == 0

    def test_after_a_reset_of_the_manual_tab(
            self, window: MainWindow, tester: SimulatorSession, sent: List[Tuple]) -> None:
        _turned(window, 5.0)
        window.manual_tab._reset_all()
        self._nothing_more_goes(window, sent)
        assert stands(tester)["Uh"] == 0

    def test_into_a_preheat(self, window: MainWindow, sent: List[Tuple]) -> None:
        """It has taken the figure of the field by itself."""
        _turned(window, 5.0)
        window._start_preheat()
        self._nothing_more_goes(window, sent)
        window._stop_preheat()
        wait_for(lambda: window._hw_busy_reason() is None, 20.0)

    def test_when_a_card_has_filled_the_field(self, window: MainWindow, sent: List[Tuple]) -> None:
        window.lamp_combo.setCurrentText("EL84")
        _turned(window, 5.0)
        window.lamp_combo.setCurrentText("ECC83")
        _rests(window)
        assert window.uh_input.value() != 5.0 and len(sent) == 1

    def test_when_the_fields_command_nothing_any_more(self, window: MainWindow, sent: List[Tuple]) -> None:
        _turned(window, 5.0)
        window.preheat_enabled.setChecked(False)
        _rests(window)
        assert len(sent) == 1


def test_the_field_of_a_heater_current_holds_hundredths(
        window: MainWindow, tester: SimulatorSession) -> None:
    """In tenths 0.15 A of a card was 0.2, and a third too much went to the
    tube."""
    window.preheat_enabled.setChecked(True)             # the field commands the heater
    window.ih_input.setValue(0.15)
    assert window.ih_input.value() == pytest.approx(0.15)
    assert tester.device._setpoint["Ih"] == 15
