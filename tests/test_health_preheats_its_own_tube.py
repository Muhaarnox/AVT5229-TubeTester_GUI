"""The preheat of a Health test heats the tube that test is of.

The Health tab has a selector of its own. The preheat it asked the window
for was the one of the Measure tab: the heater and the warm-up in the
fields of the tube chosen for the next scan. An EL84 tested while an ECC83
stood on the Measure tab got 12.6 V on its heater of 6.3 for the whole
warm-up, and an ECC83 beside an EL84 was measured at half its heater.
"""
from __future__ import annotations

from typing import Any, Iterator, List, Tuple
from unittest.mock import MagicMock

import pytest

from app.main_window import MainWindow
from lm19.config import LampConfig, find_lamp, load_lamps

pytestmark = pytest.mark.usefixtures("qapp")


HEATED_AT_12V, HEATED_AT_6V = "ECC83", "EL84"
HEATED_BY_CURRENT = "PCC84"


@pytest.fixture
def window(window: MainWindow) -> Iterator[MainWindow]:
    client = MagicMock()
    client.is_open.return_value = True
    window.conn_mgr._client = client
    window.preheat_enabled.setChecked(True)
    window.scan_ctrl.start_preheat = MagicMock()
    yield window
    window.conn_mgr._client = None


def _choose(window: Any, *, scan: str, health: str) -> LampConfig:
    """The tubes of the two tabs; the one of the Health tab is returned."""
    window.lamp_combo.setCurrentText(scan)
    tab = window.health_tab
    tab.tube_combo.setCurrentIndex(tab.tube_combo.findText(health))
    assert (window.lamp_combo.currentText(), tab.tube_combo.currentText()) == (scan, health)
    return find_lamp(window.lamps, health)


def _commanded(window: Any) -> List[Tuple[float, float, int]]:
    """Uh, Ih and the warm-up of every preheat started."""
    return [call.args[1:4] for call in window.scan_ctrl.start_preheat.call_args_list]


def test_the_tubes_of_the_cases_are_what_they_are_taken_for() -> None:
    lamps = load_lamps()
    assert find_lamp(lamps, HEATED_AT_12V).uh == 12.6
    assert find_lamp(lamps, HEATED_AT_6V).uh == 6.3
    current = find_lamp(lamps, HEATED_BY_CURRENT)
    assert current.uh == 0.0 and current.ih > 0.0


@pytest.mark.smoke_ui
@pytest.mark.parametrize("for_a_test", [True, False])
def test_that_of_a_test_begins_with_the_voltages_off(window: MainWindow, for_a_test: bool) -> None:
    """The test would take them off at its beginning: what the Manual tab has
    left there is not to stand on a cold cathode till then. By its own button
    the user warms the tube as he likes."""
    if for_a_test:
        window._start_preheat_of(_choose(window, scan=HEATED_AT_6V, health=HEATED_AT_6V))
    else:
        window._start_preheat()
    assert window.scan_ctrl.start_preheat.call_args.kwargs["voltages_off"] is for_a_test


@pytest.mark.smoke_ui
class TestTheTubeOfTheHealthTabIsHeated:

    @pytest.mark.parametrize("scan, health", [
        (HEATED_AT_12V, HEATED_AT_6V), (HEATED_AT_6V, HEATED_AT_12V),
        (HEATED_BY_CURRENT, HEATED_AT_6V), (HEATED_AT_6V, HEATED_BY_CURRENT)])
    def test_whatever_the_next_scan_is_of(self, window: Any, scan: str, health: str) -> None:
        lamp = _choose(window, scan=scan, health=health)
        window.preheat_seconds.setValue(int(lamp.warmup_s) + 7)
        # as the test does it: the tab asks, the window heats
        window.health_tab.run.preheat(lamp)
        try:
            assert _commanded(window) == [(lamp.uh, lamp.ih if lamp.uh <= 0 else 0.0,
                                           int(lamp.warmup_s))]
            assert window._heating.warmup_s == int(lamp.warmup_s)
        finally:
            window.health_tab.run._preheat_poll.stop()

    def test_of_the_same_type_the_fields_speak_for_it(self, window: Any) -> None:
        """They may hold a heater set by hand."""
        lamp = _choose(window, scan=HEATED_AT_6V, health=HEATED_AT_6V)
        window.uh_input.setValue(6.0)
        window.preheat_seconds.setValue(45)
        assert window.health_tab.ctx.request_start_preheat(lamp) is True
        assert _commanded(window) == [(6.0, 0.0, 45)]

    def test_the_preheat_of_the_measure_tab_is_that_of_its_fields(self, window: Any) -> None:
        _choose(window, scan=HEATED_AT_12V, health=HEATED_AT_6V)
        window.preheat_start_btn.click()
        assert [uh for uh, _ih, _s in _commanded(window)] == [12.6]

    def test_a_refusal_is_told_to_the_tab(self, window: Any, told: List[tuple]) -> None:
        lamp = _choose(window, scan=HEATED_AT_12V, health=HEATED_AT_6V)
        window.preheat_enabled.setChecked(False)
        assert window.health_tab.ctx.request_start_preheat(lamp) is False
        assert _commanded(window) == [] and len(told) == 1


class TestHowLongTheTestWaitsForIt:
    """It gave a preheat up as dead after three times the seconds of the card
    and half a minute more: one of 390 s, set in the field, never came to its
    test."""

    def test_as_long_as_the_field_of_its_tube_says(self, window: Any) -> None:
        window.lamp_combo.setCurrentText("EL84")
        window.preheat_seconds.setValue(900)
        assert window._preheat_seconds_of(find_lamp(window.lamps, "EL84")) == 900

    def test_of_another_tube_as_long_as_its_card_says(self, window: Any) -> None:
        """The field is of the tube on that tab."""
        window.lamp_combo.setCurrentText("EL84")
        window.preheat_seconds.setValue(900)
        card = find_lamp(window.lamps, "ECC83")
        assert window._preheat_seconds_of(card) == card.warmup_s

    def test_the_tab_goes_by_it(self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        window.lamp_combo.setCurrentText("EL84")
        window.preheat_seconds.setValue(900)
        tab = window.health_tab
        tab.tube_combo.setCurrentText("EL84")
        window.preheat_enabled.setChecked(True)
        monkeypatch.setattr(tab.ctx, "request_start_preheat", lambda _lamp: True)
        tab.run.preheat(find_lamp(window.lamps, "EL84"))
        # (six and a half minutes on its way, which it gave up before)
        monkeypatch.setattr(tab.run, "_preheat_began_s", tab.run._preheat_began_s - 395.0)
        monkeypatch.setattr(tab.ctx, "get_preheat_done", lambda: False)
        tab.run._look_at_the_preheat()
        assert tab.waits_for_its_preheat
        tab.run._preheat_poll.stop()
