"""Hardware-write safety gates for the Calibration tab + wizard.

Calibration writes setpoints like every other subsystem, so it must honour
the emergency write-lock and the hw-busy arbiter. These tests pin that the
"Test set" buttons and the wizard launch refuse to write when the lock is
set or another subsystem owns the hardware, and that the per-page write
guard skips the in-wizard set_param.

All headless (QT_QPA_PLATFORM=offscreen) with a MagicMock client — no real
serial.
"""

from unittest.mock import MagicMock, patch

import pytest


import app.calibration_tab as cal_tab_mod
from app.calibration_tab import CalibrationTab, _CHANNEL_ROWS
from app.calibration_measure_pages import CurrentMeasurePage, VoltageMeasurePage
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from tests._fake_device import obey_every_command

pytestmark = pytest.mark.usefixtures("qapp")


_UA_ROW = _CHANNEL_ROWS.index(("ua", "read"))


@pytest.fixture(autouse=True)
def _obeyed(monkeypatch: pytest.MonkeyPatch) -> None:
    obey_every_command(monkeypatch)


def _make_tab(locked, busy):
    """CalibrationTab with a mock open client and flag-cell gates.

    ``locked`` / ``busy`` are 1-element lists so a test can flip them
    after construction.
    """
    client = MagicMock()
    client.is_open.return_value = True
    tab = CalibrationTab(
        get_client=lambda: client,
        get_calibration=lambda: CalibrationData(),
        app_config=AppConfig(),
        get_write_locked=lambda: locked[0],
        get_hw_busy=lambda: busy[0],
    )
    tab.coeff_table.setCurrentCell(_UA_ROW, 0)   # select a settable channel
    tab.test_spin.setValue(100.0)
    return tab, client


class TestTestSetGated:
    """The "Test set" / "Test set raw" buttons honour both gates."""

    @patch.object(cal_tab_mod.QMessageBox, "warning")
    def test_emergency_lock_blocks_calibrated_set(self, _warn):
        locked, busy = [True], [None]
        tab, client = _make_tab(locked, busy)
        tab._set_test_value()
        client.set_param.assert_not_called()      # FAILS under revert (no gate)
        # Unlock → the same action now writes (proves the gate, not a dead button).
        locked[0] = False
        tab._set_test_value()
        client.set_param.assert_called_once()

    @patch.object(cal_tab_mod.QMessageBox, "warning")
    def test_emergency_lock_blocks_raw_set(self, _warn):
        # The raw "Test set raw" button shares the choke point — also gated.
        locked, busy = [True], [None]
        tab, client = _make_tab(locked, busy)
        tab._set_test_value_raw()
        client.set_param.assert_not_called()
        locked[0] = False
        tab._set_test_value_raw()
        client.set_param.assert_called_once()

    @patch.object(cal_tab_mod.QMessageBox, "warning")
    def test_hw_busy_blocks_set(self, _warn):
        locked, busy = [False], ["scan"]
        tab, client = _make_tab(locked, busy)
        tab._set_test_value()
        client.set_param.assert_not_called()
        busy[0] = None
        tab._set_test_value()
        client.set_param.assert_called_once()


@pytest.mark.parametrize("button", ["_set_test_value", "_set_test_value_raw", "_apply_manual", "_reset_one", "_start_wizard"])
def test_a_button_pressed_with_no_channel_chosen_says_so(button: str) -> None:
    """Alive, they did nothing and said nothing; the wizard alone spoke."""
    tab, client = _make_tab([False], [None])
    tab.coeff_table.setCurrentCell(-1, -1)
    with patch.object(cal_tab_mod.QMessageBox, "information") as told:
        getattr(tab, button)()
    assert told.call_args.args[-1] == t("cal.Select_channel_first")
    client.set_param.assert_not_called()


class TestWizardLaunchGated:
    """Launching the wizard is blocked under lock/busy — its first page
    commands a setpoint, so the launch itself is gated."""

    @patch.object(cal_tab_mod.QMessageBox, "warning")
    @patch("app.calibration_wizard.CalibrationWizard")
    def test_emergency_lock_blocks_wizard_launch(self, mock_wizard, _warn):
        locked, busy = [True], [None]
        tab, _client = _make_tab(locked, busy)
        tab._start_wizard()
        mock_wizard.assert_not_called()           # never even constructed

    @patch.object(cal_tab_mod.QMessageBox, "warning")
    @patch("app.calibration_wizard.CalibrationWizard")
    def test_hw_busy_blocks_wizard_launch(self, mock_wizard, _warn):
        locked, busy = [False], ["health"]
        tab, _client = _make_tab(locked, busy)
        tab._start_wizard()
        mock_wizard.assert_not_called()

    @patch.object(cal_tab_mod.QMessageBox, "warning")
    @patch("app.calibration_wizard.CalibrationWizard")
    def test_free_hardware_launches_wizard(self, mock_wizard, _warn):
        # Guard against over-blocking: free + unlocked → the wizard launches.
        mock_wizard.return_value.exec.return_value = False
        locked, busy = [False], [None]
        tab, _client = _make_tab(locked, busy)
        tab._start_wizard()
        mock_wizard.assert_called_once()


    @pytest.mark.parametrize("channel", ["ua", "ug1", "ia_high", "uh", "ih"])
    @patch.object(cal_tab_mod.QMessageBox, "warning")
    @patch("app.calibration_wizard.CalibrationWizard")
    def test_it_opens_on_a_tester_with_nothing_on_it(self, mock_wizard, _warn, channel: str):
        """Whatever Manual has left there, the heater with it: a 6N6P forgotten
        in the socket stood at 35 W of 9.6."""
        mock_wizard.return_value.exec.return_value = False
        tab, client = _make_tab([False], [None])
        tab.coeff_table.setCurrentCell(_CHANNEL_ROWS.index((channel, "read")), 0)
        client.set_param.reset_mock()
        tab._start_wizard()
        taken_off = {call.args[0] for call in client.set_param.call_args_list}
        assert taken_off == {"Ua", "Ug2", "Ug1", "Uh", "Ih"}


@pytest.mark.usefixtures("no_waiting")
class TestPerPageWriteGuard:
    """Defense-in-depth: a wizard page skips its set_param when the guard
    rejects (lock/busy flipped while the modal wizard is open)."""

    def test_voltage_initialize_respects_guard(self):
        client = MagicMock()
        page = VoltageMeasurePage(
            client, "ua", 50.0, "Low", "V", 1, 0, write_guard=lambda: False)
        page.initializePage()
        page.cleanupPage()
        client.set_param.assert_not_called()      # FAILS under revert

    def test_voltage_initialize_writes_when_allowed(self):
        client = MagicMock()
        page = VoltageMeasurePage(
            client, "ua", 50.0, "Low", "V", 1, 0, write_guard=lambda: True)
        page.initializePage()
        page.cleanupPage()
        client.set_param.assert_called_once_with("Ua", 50)

    def test_current_apply_respects_guard(self):
        client = MagicMock()
        page = CurrentMeasurePage(
            client, "ia_low", "ua", 0, "Low", "mA", 1, 0,
            get_resistor=lambda: 10_000.0, calibration=CalibrationData(),
            write_guard=lambda: False)
        page._apply_voltage()
        client.set_param.assert_not_called()

    def test_current_apply_writes_when_allowed(self):
        client = MagicMock()
        page = CurrentMeasurePage(
            client, "ia_low", "ua", 0, "Low", "mA", 1, 0,
            get_resistor=lambda: 10_000.0, calibration=CalibrationData(),
            write_guard=lambda: True)
        page._apply_voltage()
        # 5 mA x 10 kOhm, and the grid open for the measurement
        assert [call.args for call in client.set_param.call_args_list] == [
            ("Ua", 50), ("Ug1", 0)]
