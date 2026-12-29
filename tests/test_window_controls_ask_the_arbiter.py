"""The controls of the window that write to the tester — heater Uh and Ih,
anode An — ask the hardware-ownership arbiter first: a value sent into a
running scan, preheat, reset, S/R/K measurement or Health test changes the
tube under that run's readings (a Health test went on at the other anode,
an S/R/K measurement at another heater voltage). The refusal is told in
the status line and logged; with the tester free the same actions write.
"""

from __future__ import annotations

import logging
from typing import Any, Iterator
from unittest.mock import MagicMock

import pytest

from app.hw_ownership import HW_BUSY_HEALTH, HW_BUSY_LABEL_KEYS, HW_BUSY_SRK, HW_BUSY_TOKENS
from app.main_window import MainWindow
from i18n_setup import t
from lm19.config import find_lamp
from tests._fake_device import remembers
from tests._main_window import MAKE_BUSY, let_the_tester_go

# ── module local constants ──

HEATER_U = "Uh"
HEATER_I = "Ih"
ANODE = "An"
CONTROLS = (HEATER_U, HEATER_I, ANODE)
# What the tester counts a heater setpoint in: tenths of a volt, hundredths
# of an ampere.
CODES_PER_UNIT = {HEATER_U: 10, HEATER_I: 100}


# ── module local helpers ──

def _other_value(spin: Any) -> float:
    """A value of the spin box other than the present one, inside its
    range — so that setting it emits a change."""
    present = spin.value()
    low = spin.minimum()
    return low + 1.0 if abs(present - (low + 1.0)) > 0.05 else low + 2.0


def _act(window: Any, control: str) -> None:
    """What the user does to the control: a new value in a heater spin box
    (as Enter or an arrow commits it), a click on the other anode."""
    if control == ANODE:
        panel = window.lamp_panel
        before = panel.anode()
        (panel.anode_2 if before == 1 else panel.anode_1).click()
        assert panel.anode() != before, "the anode was not switched"
        return
    spin = window.uh_input if control == HEATER_U else window.ih_input
    before = spin.value()
    spin.setValue(_other_value(spin))
    assert spin.value() != before, "the control did not change"


def _select_a_tube_with_two_anodes(window: Any) -> None:
    for index in range(window.lamp_combo.count()):
        lamp = find_lamp(window.lamps, window.lamp_combo.itemText(index))
        if lamp is not None and lamp.anodes >= 2:
            window.lamp_combo.setCurrentIndex(index)
            return
    raise AssertionError("no tube with two anodes in the catalogue")


@pytest.fixture
def window(window: MainWindow) -> Iterator[MainWindow]:
    _select_a_tube_with_two_anodes(window)
    window.preheat_enabled.setChecked(True)
    window.conn_mgr._client = remembers(MagicMock(is_open=lambda: True))
    yield window
    window.scan_ctrl.scan_in_progress = False
    window.scan_ctrl._scan_worker = None
    window.scan_ctrl._preheat_worker = None
    window.scan_ctrl._reset_worker = None
    window.srk.worker = None
    window.health_tab.run.worker = None
    window.conn_mgr._client = None


class TestNothingIsSentWhileAnotherOwnerDrivesTheTester:

    def test_every_owner_the_arbiter_names_is_tried(self) -> None:
        assert set(MAKE_BUSY) == set(HW_BUSY_TOKENS)

    @pytest.mark.parametrize("control", CONTROLS)
    @pytest.mark.parametrize("owner", sorted(HW_BUSY_TOKENS))
    def test_the_value_is_not_sent_and_the_refusal_is_told(
            self, window: Any, owner: str, control: str,
            caplog: pytest.LogCaptureFixture) -> None:
        MAKE_BUSY[owner](window)
        assert window._hw_busy_reason() == owner
        with caplog.at_level(logging.WARNING, logger="app.main_window"):
            _act(window, control)
        window.client.set_param.assert_not_called()
        assert window.status_label.text() == t(
            "conn.Not_sent_busy", channel=control,
            owner=t(HW_BUSY_LABEL_KEYS[owner]))
        assert any(owner in record.getMessage()
                   and control in record.getMessage()
                   for record in caplog.records), "the refusal is not logged"

    @pytest.mark.parametrize("control", (HEATER_U, HEATER_I))
    def test_heater_off_is_not_sent_either(self, window: Any,
                                           control: str) -> None:
        spin = window.uh_input if control == HEATER_U else window.ih_input
        spin.blockSignals(True)
        spin.setValue(_other_value(spin))
        spin.blockSignals(False)
        MAKE_BUSY[HW_BUSY_HEALTH](window)
        spin.setValue(0.0)
        assert spin.value() == 0.0
        window.client.set_param.assert_not_called()
        assert window.status_label.text() == t(
            "conn.Not_sent_busy", channel=control,
            owner=t(HW_BUSY_LABEL_KEYS[HW_BUSY_HEALTH]))

    def test_the_live_panel_keeps_the_anode_the_tester_is_on(
            self, window: Any) -> None:
        shown = window.live_panel.lbl_an.text()
        before = window.lamp_panel.anode()
        MAKE_BUSY[HW_BUSY_HEALTH](window)
        _act(window, ANODE)
        assert window.live_panel.lbl_an.text() == shown
        # the selection itself stays for the next start of this tab
        assert window.lamp_panel.anode() != before


class TestTheRefusalLeavesWhenTheTesterIsFree:
    """A refusal names the run that held the tester: once that run lets the
    tester go, the refusal leaves the status line — left standing it said
    so of a tester nobody held. What was said meanwhile is not the refusal's
    to clear."""

    @pytest.mark.parametrize("owner", sorted(HW_BUSY_TOKENS))
    def test_it_stays_while_held_and_leaves_once_free(
            self, window: Any, owner: str) -> None:
        MAKE_BUSY[owner](window)
        _act(window, HEATER_U)
        refusal = t("conn.Not_sent_busy", channel=HEATER_U,
                    owner=t(HW_BUSY_LABEL_KEYS[owner]))
        assert window.status_label.text() == refusal
        assert window._refusal_timer.isActive()
        window._poll_refusal()
        assert window.status_label.text() == refusal
        let_the_tester_go(window)
        window._poll_refusal()
        assert window.status_label.text() == t("conn.Disconnected")
        assert not window._refusal_timer.isActive()

    def test_what_was_said_meanwhile_is_not_taken_off(self, window: Any) -> None:
        MAKE_BUSY[HW_BUSY_HEALTH](window)
        _act(window, HEATER_U)
        later = "a later message"
        window._line.say(later)
        let_the_tester_go(window)
        window._poll_refusal()
        assert window.status_label.text() == later

    def test_the_timer_takes_it_off_by_itself(self, window: Any) -> None:
        from PySide6.QtTest import QTest
        from app.main_window import _REFUSAL_POLL_MS
        MAKE_BUSY[HW_BUSY_SRK](window)
        _act(window, HEATER_U)
        let_the_tester_go(window)
        QTest.qWait(_REFUSAL_POLL_MS * 3)
        assert window.status_label.text() == t("conn.Disconnected")


class TestAFreeTesterIsWrittenTo:
    """The control above: the same actions in the same window do reach the
    tester when nobody else drives it."""

    @pytest.mark.parametrize("control", CONTROLS)
    def test_the_value_is_sent(self, window: Any, control: str) -> None:
        """What the control shows, in the counts of the tester."""
        assert window._hw_busy_reason() is None
        _act(window, control)
        sent = [call.args for call in window.client.set_param.call_args_list]
        if control == ANODE:
            assert sent == [(ANODE, window.lamp_panel.anode())]
        else:
            # (of the heater the one setpoint, and the other taken off after it)
            spin, other = ((window.uh_input, HEATER_I) if control == HEATER_U
                           else (window.ih_input, HEATER_U))
            assert sent == [(control, round(spin.value() * CODES_PER_UNIT[control])),
                            (other, 0)]
        refusals = {t("conn.Not_sent_busy", channel=control, owner=t(key))
                    for key in HW_BUSY_LABEL_KEYS.values()}
        assert window.status_label.text() not in refusals

    def test_the_live_panel_shows_the_anode_sent(self, window: Any) -> None:
        shown = window.live_panel.lbl_an.text()
        _act(window, ANODE)
        assert window.live_panel.lbl_an.text() != shown
        assert window.live_panel.lbl_an.text().endswith(
            str(window.lamp_panel.anode()))
