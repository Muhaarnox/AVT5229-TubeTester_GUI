"""Integration smoke tests for MainWindow signal wiring.

Goal: catch broken signal connections and state that does not get through,
which a window that is only built does not show. The tests go the paths a user
goes: a lamp is chosen, fields are changed, tabs switched, the settings of a
scan saved and loaded, and a finished scan is fed to the window.
"""

import dataclasses
import json
import logging
from types import SimpleNamespace
from typing import List
from unittest.mock import MagicMock

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QMessageBox

from app.amp_control_panel import OPT_RA_UNAVAILABLE_TIPS
from app.amp_report_export import ReportOfTheStage
from app.import_controller import ImportController
from app.main_window import MainWindow
from app.plots_export import ExportOfThePlots
from app.stage_check import (
    CHECK_NOT_FINISHED, CHECK_OF_ANOTHER_STAGE, CHECK_RUNS, NO_CHECK_REASONS, NOT_CHECKED,
)
from app.scan_settings_file import ScanSettingsFile
from app.stage_verifier import _CannotBeChecked, reference_figures
from app.widget_factory import NumberField
from i18n_setup import available_locales, translator_for
from lm19.amp_engine import (
    VIEW_ERR_NEEDS_UG2, AmpParams, AnalysisResult, SourceResult,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUITS,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
    KEY_HD3_NOT_READ,
)
from lm19.amplifier.distortion import KEY_IA_MEAN_TUBE_B
from lm19.config import find_lamp
from lm19.constants import (
    SIMULATED_PORT,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from i18n_setup import t
from lm19.label_formats import warned
from lm19.scan.exceptions import ProtectionError
from lm19.scan.events import (
    ASKS_ABOUT_A_TRIP, ASKS_ABOUT_THE_LINK, COMM_ABORT, COMM_RETRY, SCAN_EVENT_HEATER_RESTORING,
    ScanQuestion,
)
from lm19.tube_model_base import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
)
from tests._fake_device import HoldsWhatItIsTold
from tests._main_window import PORT_NAMES, half_window, main_window, trigger_menu_action
from tests._sim_rig import wait_for

pytestmark = [pytest.mark.smoke_ui]


# ── Module local helpers ──

# What the window tells the stage of a check in LTspice by.
THE_STAGE = ("the stage", "its data")


def a_run(share: float = 1.0):
    """A run of LTspice at this share of the drive of the stage."""
    from lm19.ltspice_verify import VerifyRun
    return VerifyRun(half_swing=5.0 * share, thd_pct=2.0, hd_pct={2: 1.0, 3: 0.5},
                     pout_fund_mw=100.0, ia_avg_ma=10.0, share=share)


class _Port:
    def __init__(self, device: str) -> None:
        self.device = device


def _card_point_in_reach(window, index: int) -> bool:
    """Whether the anode voltage of the card of the lamp at *index* has
    room for the zone below the limit of the lamp."""
    from app.main_window_settings import _ZONE_UA_MARGIN_V
    lamp = find_lamp(window.lamps, window.lamp_combo.itemText(index))
    return lamp.ua + _ZONE_UA_MARGIN_V <= lamp.limits["ua_max"]


def _lamp_indices(window, *, triode: bool) -> List[int]:
    """Combo indices whose LAMP ENTRY has the requested topology.

    Topology comes from the lamp registry, never from the display name:
    name substrings collide across topologies (``"6P"`` also matches the
    6N6P triode), so a name filter picks the opposite topology as soon as
    the entry order in lamps.json changes — and the test then pins the
    wrong branch instead of failing honestly.
    """
    out: List[int] = []
    for i in range(window.lamp_combo.count()):
        lamp = find_lamp(window.lamps, window.lamp_combo.itemText(i))
        if lamp is not None and lamp.is_triode is triode:
            out.append(i)
    return out


class TestPlotsGetTheirRightMarginOnce:
    """The constructor of the plots is wrapped once per process: wrapped
    by every window built, it grows a chain each new plot runs through."""

    def test_a_second_window_does_not_wrap_the_constructor_again(self, window):
        import pyqtgraph as pg
        wrapped = pg.PlotItem.__init__
        with main_window() as other:
            assert pg.PlotItem.__init__ is wrapped

    def test_a_plot_built_after_a_window_keeps_the_gap(self, window):
        import pyqtgraph as pg
        from app.main_window import _PLOT_RIGHT_MARGIN
        item = pg.PlotItem()
        assert item.layout.getContentsMargins()[2] >= _PLOT_RIGHT_MARGIN > 1

    def test_a_window_asks_for_the_gap(self, qapp, monkeypatch):
        asked = []
        monkeypatch.setattr("app.main_window._give_plots_a_right_margin",
                            lambda: asked.append(1))
        with main_window():
            assert asked == [1]


# ----------------------------------------------------------------------
# Lamp selection → _apply_lamp propagates state to all dependants
# ----------------------------------------------------------------------


class TestLampSelection:

    @pytest.mark.parametrize("span, step", [
        (0.0, 0.5), (2.0, 0.5), (4.0, 0.5), (8.0, 1.0), (12.0, 1.0),
        (15.0, 2.0), (25.0, 2.0), (30.0, 5.0), (50.0, 5.0), (100.0, 10.0)])
    def test_the_auto_step_of_the_grid(self, span, step):
        """Asked for no step, a scan takes the round one (1, 2, 5 and their
        tens) that brings the number of steps nearest to nine, and none
        finer than half a volt — whichever end of the range it starts from."""
        window = half_window()
        assert window._auto_ug1_step(-span, 0.0) == step
        assert window._auto_ug1_step(0.0, -span) == step

    @pytest.mark.parametrize("ia, step", [(0.5, 0.5), (5.0, 0.5), (5.1, 1.0), (48.0, 1.0)])
    def test_the_step_of_the_grid_a_card_asks_for(self, window, ia, step):
        """Half a volt for a tube that rests at a few milliamperes: its S read
        off curves a volt apart came out up to 16 % low."""
        card = find_lamp(window.lamps, "EL84")
        assert dataclasses.replace(card, ia=ia).scan_ug1_step == step

    def test_the_step_goes_with_the_tube(self, window):
        """... like the rest of the ranges: that of an ECC83 left for the next
        tube would double its scan."""
        for tube, step in (("ECC83", 0.5), ("EL84", 1.0), ("ECC83", 0.5)):
            window.lamp_combo.setCurrentText(tube)
            assert window.ug1_step.value() == step
            window.ug1_step.setValue(3.0)

    def test_hw_busy_arbiter_detects_and_excludes_self(self, window):
        """_hw_busy_reason reports a busy subsystem and excludes the caller."""
        assert window._hw_busy_reason() is None
        window.scan_ctrl.scan_in_progress = True
        try:
            assert window._hw_busy_reason() == "scan"
            assert window._hw_busy_reason(exclude="scan") is None
        finally:
            window.scan_ctrl.scan_in_progress = False

    def test_the_amplifier_panel_reads_the_config_of_the_window(self, window):
        """Its tooltips quote figures of the config: the one in force,
        not the shipped defaults."""
        assert window.amp_control_panel._app_config is window.app_config

    def test_hw_busy_arbiter_wired_into_tabs(self, window):
        """Arbiter reaches manual/health/calibration subsystems via the
        wired callable."""
        assert window.manual_tab.get_hw_busy() is None
        assert window.health_tab.ctx.get_hw_busy() is None
        assert window.calibration_tab.get_hw_busy() is None
        window.scan_ctrl.scan_in_progress = True
        try:
            assert window.manual_tab.get_hw_busy() == "scan"
            assert window.health_tab.ctx.get_hw_busy() == "scan"
            assert window.calibration_tab.get_hw_busy() == "scan"
        finally:
            window.scan_ctrl.scan_in_progress = False

    def test_emergency_lock_wired_into_calibration(self, window):
        """The calibration tab sees the emergency write-lock."""
        assert window.calibration_tab.get_write_locked() is False
        window._emergency_lock = True
        try:
            assert window.calibration_tab.get_write_locked() is True
        finally:
            window._emergency_lock = False

    def test_a_triode_puts_its_point_in_the_zone_and_hides_pg2(self, window):
        """Selecting a lamp brackets the point of its card with the zone
        of S/R/K; a triode has no screen to limit."""
        triodes = [i for i in _lamp_indices(window, triode=True)
                   if _card_point_in_reach(window, i)]
        assert triodes, "lamps.json holds no triode whose point the tester reaches"
        window.lamp_combo.setCurrentIndex(triodes[0])
        lamp = find_lamp(window.lamps, window.lamp_combo.currentText())
        assert window._is_triode is True
        assert window.zone_ua_min.value() < lamp.ua < window.zone_ua_max.value()
        assert window.zone_ug1_min.value() <= lamp.ug1 <= window.zone_ug1_max.value()
        assert window.pg2_max_cb.isHidden() and window.pg2_max_input.isHidden()

    def test_apply_lamp_pentode_shows_pg2_controls(self, window):
        pentodes = _lamp_indices(window, triode=False)
        assert pentodes, "lamps.json holds no pentode"
        window.lamp_combo.setCurrentIndex(pentodes[0])
        assert window._is_triode is False
        # Pentode → Pg2 widget hidden flag is False (visibility was applied)
        assert not window.pg2_max_input.isHidden()
        assert not window.pg2_max_cb.isHidden()

    def test_the_buttons_of_the_srk_row_hold_their_words(self, qapp):
        """In the language whose word is the longest: at the width meant
        for "Save" it was cut on both sides."""
        from i18n_setup import locale_override
        from app.widget_factory import BUTTON_TEXT_MARGIN_PX
        longest = max(available_locales(),
                      key=lambda loc: len(translator_for(loc)("zone.Save")))
        with locale_override(longest), main_window() as w:
            for button in (w.save_manual_btn, w.measure_srk_btn):
                text = button.fontMetrics().horizontalAdvance(button.text())
                assert text > 0 and button.minimumWidth() >= text + BUTTON_TEXT_MARGIN_PX
            assert w.save_manual_btn.minimumWidth() > 50

    def test_the_fields_take_the_limits_and_the_bias_of_every_card(self, window):
        """Card after card: what the lamp before left in a field must not
        stay, and no limit is rounded (0.38 W of a 6AC7 is not 0.4)."""
        from lm19.config import find_lamp, load_device_limits
        device = load_device_limits()
        without_a_current_limit = 0
        for i in range(window.lamp_combo.count()):
            window.lamp_combo.setCurrentIndex(i)
            lamp = find_lamp(window.lamps, window.lamp_combo.itemText(i))
            panel = window.amp_control_panel
            shown = (window.pa_max_input.value(), panel.pa_max_spin.value(),
                     window.ua_max_input.value(), window.ia_max_limit_input.value(),
                     panel.ug1_spin.value())
            assert shown == (lamp.pa_max, lamp.pa_max, lamp.ua_max_limit,
                             lamp.ia_max_limit or device["ia_max"],
                             lamp.ug1), lamp.tube_type
            if not lamp.is_triode:
                assert window.pg2_max_input.value() == lamp.pig2_max, lamp.tube_type
            without_a_current_limit += lamp.ia_max_limit is None
        assert without_a_current_limit > 0

    def test_the_line_of_the_card_gives_its_current_as_it_is(self, window):
        """1.2 mA of an ECC83 read "1mA", 3.5 of an ECL82 triode "4mA"."""
        from lm19.config import find_lamp
        small = 0
        for i in range(window.lamp_combo.count()):
            window.lamp_combo.setCurrentIndex(i)
            lamp = find_lamp(window.lamps, window.lamp_combo.itemText(i))
            line = window.lamp_panel.mode_label.text()
            assert f"Ia {lamp.ia:g}mA" in line, (lamp.tube_type, line)
            assert f"Ug1 {lamp.ug1:g}V" in line, (lamp.tube_type, line)
            small += lamp.ia != round(lamp.ia)
        assert small > 5

    def test_the_verdict_of_a_scan_does_not_stand_beside_another_tube(self, window):
        """"Good (Ia 107 %, S 100 %)" of a 6S19P beside the nominal values of
        a KT88."""
        lamp = find_lamp(window.lamps, "ECC83")
        window.records.scan = {
            "tube_type": "ECC83", "lamp_id": window.lamp_panel.lamp_id(), "scan": {},
            "srk": {"s": lamp.s, "r": lamp.r, "k": lamp.k},
            "points": [{"ua": lamp.ua + dv, "ug1": lamp.ug1, "ia": lamp.ia}
                       for dv in (-20.0, 0.0, 20.0)]}
        window.lamp_combo.setCurrentText("ECC83")
        verdict = window.quality_label.text()
        assert verdict
        window._apply_lamp("ECC83")           # the card read anew: the same tube
        assert window.quality_label.text() == verdict
        window.lamp_combo.setCurrentText("KT88")
        assert window.quality_label.text() == ""
        window.lamp_combo.setCurrentText("ECC83")      # ... and back with its tube
        assert window.quality_label.text() == verdict

    def test_every_card_is_selected_with_a_zone_that_can_be_measured(self, window):
        """Beyond what the instrument reaches a zone lost its width: 0.0..0.0 V
        on the grid for the triode of an ECL82, specified at zero bias,
        300..300 V on the anode for a 6L6G, specified at 350 V."""
        from lm19.config import find_lamp
        from lm19.srk import SRK_MIN_UA_SPAN_V, SRK_MIN_UG1_SPAN_V
        at_zero = beyond = 0
        for i in range(window.lamp_combo.count()):
            window.lamp_combo.setCurrentIndex(i)
            lamp = find_lamp(window.lamps, window.lamp_combo.itemText(i))
            zone = window._zone_dict()
            assert zone["ug1_max"] <= 0.0, lamp.tube_type
            # (the fields hold tenths of a volt: -1.85 V of an E180CC is -1.9)
            assert zone["ug1_max"] - zone["ug1_min"] == pytest.approx(0.4, abs=0.101), lamp.tube_type
            assert zone["ug1_max"] - zone["ug1_min"] > SRK_MIN_UG1_SPAN_V
            assert zone["ua_max"] <= lamp.ua_reach, lamp.tube_type
            assert zone["ua_max"] - zone["ua_min"] == pytest.approx(20.0), lamp.tube_type
            assert zone["ua_max"] - zone["ua_min"] > SRK_MIN_UA_SPAN_V
            if lamp.ua + 10.0 <= lamp.ua_reach:
                assert zone["ua_min"] == pytest.approx(lamp.ua - 10.0), lamp.tube_type
            # the bias of the card is in the middle of it where there is room
            # above: what is read there stands beside the values of the card
            middle = (zone["ug1_min"] + zone["ug1_max"]) / 2.0
            assert zone["ug1_min"] <= lamp.ug1 <= zone["ug1_max"], lamp.tube_type
            if lamp.ug1 <= -0.2:
                assert middle == pytest.approx(lamp.ug1, abs=0.051), lamp.tube_type
            # ... and on the curves of the scan the tube is chosen with: S/R/K
            # of that scan are read there
            offered = window._scan_settings()
            assert min(offered.ug1.start, offered.ug1.stop) <= middle <= max(offered.ug1.start, offered.ug1.stop), lamp.tube_type
            assert offered.ua.start <= (zone["ua_min"] + zone["ua_max"]) / 2.0 <= offered.ua.stop, lamp.tube_type
            at_zero += lamp.ug1 == 0.0
            beyond += lamp.ua > lamp.ua_reach
        assert at_zero > 0 and beyond > 0

    def test_apply_lamp_propagates_triode_to_plot_manager(self, window):
        """plot_mgr.is_triode must follow _is_triode after lamp switch."""
        triodes = _lamp_indices(window, triode=True)
        pentodes = _lamp_indices(window, triode=False)
        if not triodes or not pentodes:
            pytest.fail("Need both triode and pentode in lamps.json")
        window.lamp_combo.setCurrentIndex(triodes[0])
        assert window.plot_mgr.is_triode is True
        window.lamp_combo.setCurrentIndex(pentodes[0])
        assert window.plot_mgr.is_triode is False


# ----------------------------------------------------------------------
# Cold-scan heater warning
# ----------------------------------------------------------------------


class TestColdScanWarning:
    """The cold-scan warning must evaluate the values that will be
    COMMANDED (gated by 'Enable preheat'), not the raw spinboxes — with
    preheat unchecked the scan runs at uh=ih=0 no matter what the
    spinboxes say."""

    def _arm(self, window, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        client = MagicMock()
        client.is_open.return_value = True
        window.conn_mgr._client = client           # window.client delegates
        window.scan_ctrl.start_scan = MagicMock()  # never reach hardware
        asked = []
        monkeypatch.setattr(
            "app.main_window_scan.QMessageBox.question",
            lambda *a, **k: (asked.append(True), QMessageBox.No)[1])
        return asked

    def test_warning_fires_when_preheat_disabled(self, window, monkeypatch):
        asked = self._arm(window, monkeypatch)
        window.client.get_param.return_value = 0    # the heater is off
        window.uh_input.setValue(6.3)              # spinbox says heater on…
        window.preheat_enabled.setChecked(False)   # …but the scan gates to 0

        window._run_scan()

        assert asked, ("cold-scan warning skipped although the scan would "
                       "run with uh=ih=0")
        window.scan_ctrl.start_scan.assert_not_called()  # user declined

    def test_no_warning_when_heater_actually_commanded(self, window,
                                                       monkeypatch):
        asked = self._arm(window, monkeypatch)
        window.uh_input.setValue(6.3)
        window.preheat_enabled.setChecked(True)

        window._run_scan()

        assert not asked, "warning fired although the heater is commanded"
        window.scan_ctrl.start_scan.assert_called_once()

    def test_the_run_is_told_how_long_the_tube_warms_up(self, window, monkeypatch):
        """After a trip that took the heater off it waits for the cathode, and
        no longer than the field of the window says."""
        self._arm(window, monkeypatch)
        window.preheat_enabled.setChecked(True)
        window.preheat_seconds.setValue(47)
        window._run_scan()
        (_client, settings), _more = window.scan_ctrl.start_scan.call_args
        assert settings.warmup_s == 47.0


class TestAScanAboveTheCardAsks:
    """The fields of a scan go to the 300 V of the instrument whatever the
    tube: six scans of a 6P1P went there past the 250 V of its card. Nothing
    in a run holds a voltage, so it is asked about before anything starts."""

    @staticmethod
    def _armed(window, monkeypatch, tube: str, answer) -> List[str]:
        """A tube chosen, the run ready to start; what was asked."""
        asked: List[str] = []
        window.lamp_combo.setCurrentText(tube)
        assert window.lamp_combo.currentText() == tube
        client = MagicMock()
        client.is_open.return_value = True
        window.conn_mgr._client = client
        window.scan_ctrl.start_scan = MagicMock()   # never reach hardware
        window.preheat_enabled.setChecked(True)
        monkeypatch.setattr(
            "app.main_window_scan.QMessageBox.question",
            lambda _parent, _title, text, *a, **k: (asked.append(text),
                                                    answer)[1])
        return asked

    @pytest.mark.parametrize("tube, allowed", [("6P1P", 250), ("ECC88", 130)])
    def test_what_the_tube_is_offered_asks_nothing(
            self, window, monkeypatch, tube, allowed):
        from PySide6.QtWidgets import QMessageBox
        asked = self._armed(window, monkeypatch, tube, QMessageBox.No)
        assert window.ua_stop.value() == allowed
        window._run_scan()
        assert asked == []
        window.scan_ctrl.start_scan.assert_called_once()

    def test_no_leaves_everything_as_it_was(self, window, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        asked = self._armed(window, monkeypatch, "6P1P", QMessageBox.No)
        window.ua_stop.setValue(251.0)
        kept = [{"ua": 100.0, "ug1": -4.0, "ia": 20.0, "ug2": 250.0,
                 "series_id": 0}]
        window.plot_mgr.points = list(kept)
        window._run_scan()
        assert len(asked) == 1
        assert all(said in asked[0] for said in ("6P1P", "251", "250"))
        window.scan_ctrl.start_scan.assert_not_called()
        assert window.plot_mgr.points == kept and not window.scan_in_progress

    def test_yes_runs_it_as_set(self, window, monkeypatch, caplog):
        from PySide6.QtWidgets import QMessageBox
        asked = self._armed(window, monkeypatch, "6P1P", QMessageBox.Yes)
        window.ua_stop.setValue(300.0)
        with caplog.at_level("WARNING"):
            window._run_scan()
        assert len(asked) == 1
        _client, settings = window.scan_ctrl.start_scan.call_args.args
        assert settings.ua.stop == 300.0
        assert any("6P1P" in r.message and "300" in r.message
                   for r in caplog.records)

    def test_a_card_without_the_limit_asks_nothing(self, window, monkeypatch):
        from dataclasses import replace

        from PySide6.QtWidgets import QMessageBox
        asked = self._armed(window, monkeypatch, "6P1P", QMessageBox.No)
        window.lamps[:] = [replace(lamp, ua_max_limit=None)
                           if lamp.tube_type == "6P1P" else lamp
                           for lamp in window.lamps]
        window.ua_stop.setValue(300.0)
        window._run_scan()
        assert asked == []
        window.scan_ctrl.start_scan.assert_called_once()


class TestScanStampsUg2TrackOnPlot:
    """Starting a scan records the Ug2 mode THIS run measures in.

    Without the stamp the plot re-derives grouping from the scan-setup
    radio, so arming the next run in the other mode regroups the curves
    already drawn (a triode-connected scan then has one point per group
    and renders as loose symbols).
    """

    def _arm(self, window, monkeypatch):
        """Arm a run. MUST be called after the lamp is picked: _apply_lamp
        rewrites the heater inputs from the lamp entry, so heater setup
        done earlier is lost and the cold-scan dialog appears."""
        from PySide6.QtWidgets import QMessageBox
        client = MagicMock()
        client.is_open.return_value = True
        window.conn_mgr._client = client
        window.scan_ctrl.start_scan = MagicMock()
        window.preheat_enabled.setChecked(True)
        if window.uh_input.value() <= 0 and window.ih_input.value() <= 0:
            window.uh_input.setValue(6.3)
        # Any confirmation this flow may raise must not block headless.
        monkeypatch.setattr(
            "app.main_window_scan.QMessageBox.question",
            lambda *a, **k: QMessageBox.Yes)
        window.plot_mgr.series_ug2_track.pop(0, None)
        # _run_scan has several early returns before the stamp; assert the
        # run can actually start so a blocked path fails here, named,
        # instead of surfacing as a missing stamp at the end of the test.
        window._emergency_lock = False
        assert window._hw_busy_reason(exclude="scan") is None
        assert not (window.scan_worker and window.scan_worker.isRunning())

    def _stamped(self, window):
        track = window.plot_mgr.series_ug2_track
        assert 0 in track, (
            "the run started but left no Ug2-mode stamp on the plot "
            f"(series_ug2_track={track})")
        return track[0]

    def _pick_lamp(self, window, *, triode: bool):
        idx = _lamp_indices(window, triode=triode)
        if not idx:
            pytest.fail("lamps.json has no lamp of the required topology")
        window.lamp_combo.setCurrentIndex(idx[0])

    def test_triode_connected_run_stamps_tracking(self, window, monkeypatch):
        self._pick_lamp(window, triode=False)
        self._arm(window, monkeypatch)
        window.ug2_track_radio.setChecked(True)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        assert self._stamped(window) is True
        assert window.plot_mgr.scan_mode == TOPOLOGY_TRIODE_CONNECTED

    def test_pentode_sweep_run_stamps_not_tracking(self, window, monkeypatch):
        self._pick_lamp(window, triode=False)
        self._arm(window, monkeypatch)
        window.ug2_sweep_radio.setChecked(True)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        assert self._stamped(window) is False
        assert window.plot_mgr.scan_mode == TOPOLOGY_PENTODE

    def test_true_triode_run_stamps_tracking_despite_sweep_radio(
            self, window, monkeypatch):
        """The radio is hidden for a triode; the lamp decides instead."""
        self._pick_lamp(window, triode=True)
        self._arm(window, monkeypatch)
        window.ug2_sweep_radio.setChecked(True)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        assert self._stamped(window) is True
        # the record that a triode has no screen, whatever it reads
        assert window.plot_mgr.scan_mode == TOPOLOGY_TRIODE


class TestSavedMetadataDescribesTheRun:
    """The measurement records the settings of the run that produced the
    points, not the run armed while it was still going.

    The scan controls stay live for the whole run, so a user preparing
    the next measurement used to rewrite the finished one's metadata.
    ``ug2_mode`` is the worst case: on load an explicit flag outranks the
    Ug2 ≈ Ua + offset auto-detection, so the file lies about itself and
    no plot-side fix can recover it.
    """

    def _arm(self, window):
        """Real scan controller (the hardware-ownership arbiter reads it);
        only the hardware call itself is stubbed."""
        client = MagicMock()
        client.is_open.return_value = True
        window.conn_mgr._client = client
        window.scan_ctrl.start_scan = MagicMock()
        window.preheat_enabled.setChecked(True)
        window.uh_input.setValue(6.3)

    def _finish(self, window, *, measure_separately: bool = False):
        """Stub the completion path only.

        The SRK controller is mocked HERE, not at arm time: a MagicMock
        srk reads as "SRK is using the hardware" to the ownership arbiter
        and _run_scan would refuse to start.
        """
        window.srk_measure_separately = MagicMock()
        window.srk_measure_separately.isChecked.return_value = measure_separately
        window.srk = MagicMock()
        ctrl = MagicMock()
        ctrl.scan_start_time = None
        ctrl.scan_was_stopped = False
        window.scan_ctrl = ctrl
        window._on_scan_finished(self._points())

    def _points(self):
        return [{"ua": 100.0, "ug1": -1.0, "ia": 5.0, "ug2": 100.0},
                {"ua": 150.0, "ug1": -1.0, "ia": 6.0, "ug2": 150.0}]

    def test_ug2_mode_of_the_run_not_of_the_next_one(self, window):
        pentodes = _lamp_indices(window, triode=False)
        if not pentodes:
            pytest.fail("lamps.json has no pentode")
        window.lamp_combo.setCurrentIndex(pentodes[0])
        self._arm(window)
        window.ug2_track_radio.setChecked(True)     # THIS run: triode-connected
        window._run_scan()
        window.ug2_sweep_radio.setChecked(True)     # next run armed meanwhile

        self._finish(window)

        scan = window.records.scan["scan"]
        assert scan["ug2_mode"] == TOPOLOGY_TRIODE_CONNECTED
        assert scan["ug2_track_ua"] is True

    def test_a_failed_run_keeps_the_record_of_the_run(self, window,
                                                     monkeypatch):
        """The points a failed run leaves are saved with the record of the
        run, as those of a finished one -- not of the run armed since."""
        from PySide6.QtWidgets import QMessageBox
        pentodes = _lamp_indices(window, triode=False)
        if len(pentodes) < 2:
            pytest.fail("lamps.json has fewer than two pentodes")
        window.lamp_combo.setCurrentIndex(pentodes[0])
        armed_tube = window.lamp_combo.currentText()
        self._arm(window)
        window.ua_start.setValue(50.0)
        window.ua_stop.setValue(240.0)
        window._run_scan()
        window.ua_stop.setValue(90.0)
        window.lamp_combo.setCurrentIndex(pentodes[1])
        monkeypatch.setattr(QMessageBox, "question",
                            lambda *a, **k: QMessageBox.Yes)
        monkeypatch.setattr(QMessageBox, "critical",
                            lambda *a, **k: QMessageBox.Ok)
        window.plot_mgr.points = [
            {"ua": 100.0, "ug1": -1.0, "ia": 5.0, "ug2": 250.0, "series_id": 0},
            {"ua": 150.0, "ug1": -1.0, "ia": 6.0, "ug2": 250.0, "series_id": 0}]
        window.scan_ctrl.points_of_the_run = window.plot_mgr.points
        window.srk = MagicMock()
        window._on_scan_failed("Aborted by limit")
        meta = window.records.scan
        assert meta["tube_type"] == armed_tube
        assert meta["scan"]["ua"]["stop"] == 240.0

    def test_ranges_and_tube_of_the_run_not_of_the_next_one(self, window):
        pentodes = _lamp_indices(window, triode=False)
        if len(pentodes) < 2:
            pytest.fail("lamps.json has fewer than two pentodes")
        window.lamp_combo.setCurrentIndex(pentodes[0])
        armed_tube = window.lamp_combo.currentText()
        self._arm(window)
        window.ua_start.setValue(50.0)
        window.ua_stop.setValue(240.0)
        window._run_scan()
        # User retunes for the next run while this one is still going.
        window.ua_stop.setValue(90.0)
        window.lamp_combo.setCurrentIndex(pentodes[1])

        self._finish(window)

        meta = window.records.scan
        assert meta["tube_type"] == armed_tube
        assert meta["scan"]["ua"]["stop"] == 240.0

    def test_auto_ug1_step_is_recorded_not_the_zero_input(self, window):
        """"0" in the Ug1 step box means AUTO: _run_scan computes the
        real step and writes it back. Freezing before that would file the
        measurement as "step 0", which no run ever swept."""
        pentodes = _lamp_indices(window, triode=False)
        if not pentodes:
            pytest.fail("lamps.json has no pentode")
        window.lamp_combo.setCurrentIndex(pentodes[0])
        self._arm(window)
        window.ug1_step.setValue(0.0)

        window._run_scan()

        swept = window.ug1_step.value()
        assert swept > 0.0, "auto step did not land in the spinbox"
        assert window.run_labels.record["scan"]["ug1"]["step"] == swept

        self._finish(window)
        assert window.records.scan["scan"]["ug1"]["step"] == swept

    def test_labels_typed_during_the_run_reach_the_file(self, window):
        """Name / lamp id / zone are labels of the MEASUREMENT, filled
        while the scan runs — they must not be frozen with the run
        settings (which stay from the start)."""
        pentodes = _lamp_indices(window, triode=False)
        if not pentodes:
            pytest.fail("lamps.json has no pentode")
        window.lamp_combo.setCurrentIndex(pentodes[0])
        self._arm(window)
        window.ug2_track_radio.setChecked(True)
        window.measurement_name_edit.setText("")
        window._run_scan()

        window.measurement_name_edit.setText("evening run")
        window.lamp_panel.lamp_id_edit.setText("L42")
        window.zone_ua_min.setValue(123.0)
        window.ug2_sweep_radio.setChecked(True)   # next run armed

        self._finish(window)

        meta = window.records.scan
        assert meta["name"] == "evening run"
        assert meta["lamp_id"] == "L42"
        assert meta["_zone"]["ua_min"] == 123.0
        # …while the run's own settings still come from the start.
        assert meta["scan"]["ug2_mode"] == TOPOLOGY_TRIODE_CONNECTED

    def test_mfg_date_cleared_during_the_run_is_not_written(self, window):
        """Absence of the key means "no data" — an entry made before the
        run and then unchecked must not survive in the snapshot."""
        self._arm(window)
        window.lamp_panel.mfg_date_cb.setChecked(True)
        window._run_scan()
        assert "mfg_date" in window.run_labels.record

        window.lamp_panel.mfg_date_cb.setChecked(False)
        self._finish(window)

        assert "mfg_date" not in window.records.scan

    def test_mfg_date_entered_during_the_run_is_written(self, window):
        self._arm(window)
        window.lamp_panel.mfg_date_cb.setChecked(False)
        window._run_scan()
        window.lamp_panel.mfg_date_cb.setChecked(True)

        self._finish(window)

        assert window.records.scan["mfg_date"]

    def test_zone_in_the_file_matches_the_one_srk_used(self, window):
        """The scan flow reads the zone live for the SRK computation, so
        a frozen zone in the file would document a different one."""
        self._arm(window)
        window._run_scan()
        window.zone_ua_min.setValue(77.0)

        self._finish(window)

        used_zone = window.srk.compute_from_scan.call_args.args[1]
        assert used_zone["ua_min"] == 77.0
        assert window.records.scan["_zone"] == used_zone

    def test_srk_reference_lamp_comes_from_the_snapshot(self, window):
        """SRK is compared against the tube that was actually measured:
        re-selecting the combo mid-scan must not swap the reference."""
        pentodes = _lamp_indices(window, triode=False)
        if len(pentodes) < 2:
            pytest.fail("lamps.json has fewer than two pentodes")
        window.lamp_combo.setCurrentIndex(pentodes[0])
        armed_tube = window.lamp_combo.currentText()
        self._arm(window)
        window._run_scan()
        window.lamp_combo.setCurrentIndex(pentodes[1])
        assert window.lamp_combo.currentText() != armed_tube

        self._finish(window)

        lamp = window.srk.compute_from_scan.call_args.kwargs["lamp"]
        assert lamp is not None
        assert lamp.tube_type == armed_tube

    def test_partial_save_after_failure_also_uses_the_snapshot(
            self, window, monkeypatch):
        """Twin path: a failed scan whose partial points the user keeps
        goes through the same freeze, reference lamp included."""
        from PySide6.QtWidgets import QMessageBox
        pentodes = _lamp_indices(window, triode=False)
        if len(pentodes) < 2:
            pytest.fail("lamps.json has fewer than two pentodes")
        window.lamp_combo.setCurrentIndex(pentodes[0])
        armed_tube = window.lamp_combo.currentText()
        self._arm(window)
        window.ug2_track_radio.setChecked(True)
        window._run_scan()

        window.plot_mgr.points = [dict(p, series_id=0) for p in self._points()]
        window.scan_ctrl.points_of_the_run = window.plot_mgr.points
        window.lamp_combo.setCurrentIndex(pentodes[1])
        window.ug2_sweep_radio.setChecked(True)
        window.srk = MagicMock()
        monkeypatch.setattr(
            "app.main_window_scan.QMessageBox.question",
            lambda *a, **k: QMessageBox.Yes)

        window._on_scan_failed("comm error")

        meta = window.records.scan
        assert meta["tube_type"] == armed_tube
        assert meta["scan"]["ug2_mode"] == TOPOLOGY_TRIODE_CONNECTED
        lamp = window.srk.compute_from_scan.call_args.kwargs["lamp"]
        assert lamp is not None and lamp.tube_type == armed_tube

    def test_timestamp_is_restamped_at_save(self, window, monkeypatch):
        """The timestamp marks COMPLETION (file names and history sort on
        it), so it is the one field re-read at save time.

        Real wall-clock would make both stamps land in the same second
        and a "not re-stamped" implementation would pass, so the clock is
        driven explicitly.
        """
        import datetime as real_dt
        import types
        started = real_dt.datetime(2026, 1, 1, 10, 0, 0)
        finished = real_dt.datetime(2026, 1, 1, 10, 40, 0)
        seq = [started, finished]
        monkeypatch.setattr(
            "app.main_window_settings.dt",
            types.SimpleNamespace(datetime=types.SimpleNamespace(
                now=lambda: seq.pop(0) if seq else finished)))

        self._arm(window)
        window._run_scan()
        assert (window.run_labels.record["timestamp"]
                == started.isoformat(timespec="seconds"))

        self._finish(window)

        assert (window.records.scan["timestamp"]
                == finished.isoformat(timespec="seconds"))
        # The freeze must not be consumed or mutated by the save.
        assert (window.run_labels.record["timestamp"]
                == started.isoformat(timespec="seconds"))

    def test_snapshot_is_deep_copied(self, window):
        """A consumer mutating the saved dict must not poison the freeze."""
        self._arm(window)
        window._run_scan()
        self._finish(window)
        window.records.scan["scan"]["ug2_mode"] = "clobbered"
        again = window.run_labels.record_for_the_file()
        assert again["scan"]["ug2_mode"] != "clobbered"

    def test_falls_back_loudly_without_a_snapshot(self, window, caplog):
        """No armed run (defensive path): current UI state, but logged."""
        window.run_labels.record = None
        with caplog.at_level(logging.WARNING,
                             logger="app.run_labels"):
            meta = window.run_labels.record_for_the_file()
        assert meta["scan"]["ug2_mode"]
        assert any("scan-start metadata" in r.message for r in caplog.records)


class TestAfterScanSrkUsesRunContext:
    """The after-scan SRK commands hardware with the FINISHED run's
    settings, not the ones armed next.

    This is the hardware twin of the metadata freeze: a live read of the
    Ug2-mode radio / offset / heater at finish would measure S/R/K at a
    different screen configuration than the scan — and file it into this
    measurement as if it described it.
    """

    _arm = TestSavedMetadataDescribesTheRun._arm
    _finish = TestSavedMetadataDescribesTheRun._finish
    _points = TestSavedMetadataDescribesTheRun._points

    def test_srk_measured_in_the_runs_ug2_mode(self, window):
        pentodes = _lamp_indices(window, triode=False)
        if not pentodes:
            pytest.fail("lamps.json has no pentode")
        window.lamp_combo.setCurrentIndex(pentodes[0])
        self._arm(window)
        window.ug2_track_radio.setChecked(True)
        window.ua_stop.setValue(250.0)
        window.ug2_offset.setValue(15.0)
        window._run_scan()
        # Next run armed meanwhile: sweep mode, other offset.
        window.ug2_sweep_radio.setChecked(True)
        window.ug2_offset.setValue(40.0)

        self._finish(window, measure_separately=True)

        call = window.srk.measure_after_scan.call_args
        assert call.args[4] is True          # ug2_track of the RUN
        assert call.args[5] == 15.0          # offset of the RUN

    def test_a_zone_raised_as_the_scan_ran_is_not_measured_by_itself(self, window):
        """Nobody was asked about it: the question came before the scan, for a
        zone within the card, and nobody may sit there any more."""
        window.lamp_combo.setCurrentText("ECC88")           # (130 V)
        self._arm(window)
        window._run_scan()
        window.zone_ua_max.setValue(240.0)
        self._finish(window, measure_separately=True)
        window.srk.measure_after_scan.assert_not_called()
        window.srk.compute_from_scan.assert_called_once()

    def test_srk_topology_follows_the_run_not_the_lamp_combo(self, window):
        """compute_from_scan branch: switching the lamp selector mid-scan
        must not flip the SRK topology of the finished pentode run."""
        pentodes = _lamp_indices(window, triode=False)
        triodes = _lamp_indices(window, triode=True)
        if not pentodes or not triodes:
            pytest.fail("lamps.json lacks a pentode/triode pair")
        window.lamp_combo.setCurrentIndex(pentodes[0])
        self._arm(window)
        window._run_scan()
        window.lamp_combo.setCurrentIndex(triodes[0])

        self._finish(window)

        call = window.srk.compute_from_scan.call_args
        assert call.kwargs["is_triode"] is False

    def test_falls_back_loudly_without_a_context(self, window, caplog):
        window._scan_run_ctx = None
        with caplog.at_level(logging.WARNING, logger="app.main_window_scan"):
            ctx = window._run_ctx_for_finish()
        assert ctx is not None
        assert any("run context" in r.message for r in caplog.records)


# ----------------------------------------------------------------------
# Heater inputs: no per-keystroke commands, no race with reset
# ----------------------------------------------------------------------


class TestHeaterInputSafety:

    def test_heater_spinboxes_do_not_track_keystrokes(self, window):
        """Uh/ih on_change commands the heater — with Qt's default
        keyboardTracking, typing "12.6" sends the intermediate 1 and 12
        to the tube."""
        assert window.uh_input.keyboardTracking() is False
        assert window.ih_input.keyboardTracking() is False

    def test_a_heater_value_is_not_sent_during_a_reset(self, window):
        """A live post-scan reset is zeroing the outputs — heater
        commands must not race it."""
        stub = MagicMock()
        stub.isRunning.return_value = True
        client = MagicMock(is_open=lambda: True)
        window.preheat_enabled.setChecked(True)
        window.conn_mgr._client = client
        window.scan_ctrl._reset_worker = stub
        before = window.uh_input.value()
        try:
            window.uh_input.setValue(1.0 if before > 1.5 else 2.0)
        finally:
            window.scan_ctrl._reset_worker = None
            window.conn_mgr._client = None
        assert window.uh_input.value() != before
        client.set_param.assert_not_called()


# ----------------------------------------------------------------------
# Per-lamp limit clamps on lamp selection
# ----------------------------------------------------------------------


class TestPerLampLimitClamps:
    """Selecting a lamp must clamp the heater inputs and the
    Ug2 scan spins to the lamp card's caps — a 6.3 V heater must not accept
    12 V by a slip of the finger."""

    @staticmethod
    def _every_card(window):
        from lm19.config import find_lamp
        for i in range(window.lamp_combo.count()):
            window.lamp_combo.setCurrentIndex(i)
            yield find_lamp(window.lamps, window.lamp_combo.itemText(i))

    @staticmethod
    def _held(field, value: float) -> object:
        """A cap as the field holds it: to its decimals (half a step is
        rounded either way, and the last bit of a float is not a step)."""
        return pytest.approx(value, abs=0.5 * 10.0 ** -field.decimals() + 1e-9)

    def test_heater_inputs_clamped_to_lamp_caps(self, window):
        """Card after card: the heater fields of the scan stop at the caps
        of the card, whatever the card before left in them."""
        for lamp in self._every_card(window):
            assert (window.uh_input.maximum(), window.ih_input.maximum()) == (
                self._held(window.uh_input, lamp.limits["uh_max"]),
                self._held(window.ih_input, lamp.limits["ih_max"])), lamp.tube_type

    def test_ug2_spins_follow_lamp_screen_cap(self, window):
        pentodes = 0
        for lamp in self._every_card(window):
            if lamp.is_triode:
                continue
            pentodes += 1
            assert (window.ug2_start.maximum(), window.ug2_stop.maximum()) == (
                pytest.approx(lamp.limits["ug2_max"]),
                pytest.approx(lamp.limits["ug2_max"])), lamp.tube_type
        assert pentodes > 0
        # The catalogue gives every pentode the screen cap of the tester,
        # where the fields stand anyway: a card with a lower cap shows that
        # they take the card's.
        card = next(lamp for lamp in window.lamps if not lamp.is_triode)
        card.limits["ug2_max"] = 250.0
        window.lamp_combo.setCurrentIndex(
            next(i for i in range(window.lamp_combo.count())
                 if window.lamp_combo.itemText(i) != card.tube_type))
        window.lamp_combo.setCurrentIndex(window.lamp_combo.findText(card.tube_type))
        assert (window.ug2_start.maximum(), window.ug2_stop.maximum()) == (250.0, 250.0)

    def test_manual_tab_stays_unclamped(self, window):
        """Deliberate scope: the manual tab must accept ANY value
        up to the device limit — it is the operator's escape hatch
        (rejuvenation/experiments), per-lamp caps apply to the scan path
        only. A future 'helpful' clamp must fail here: the manual fields
        stand at the same bounds whatever the card, above the caps of
        every card."""
        from lm19.config import load_device_limits
        device = load_device_limits()
        manual = window.manual_tab
        bounds, caps = set(), []
        for lamp in self._every_card(window):
            bounds.add((manual.ua_spin.maximum(), manual.ug1_spin.minimum(),
                        manual.ug2_spin.maximum(), manual.uh_spin.maximum(),
                        manual.ih_spin.maximum()))
            caps.append((lamp.limits["uh_max"], lamp.limits["ih_max"]))
        # ... and no further than the tester itself goes: a value past it is
        # cut back on its way, and the field would say what the tube does
        # not get (a grid at -40 V standing at -24 V)
        assert bounds == {(device["ua_max"], -device["ug1_max"], device["ug2_max"],
                           device["uh_max"], device["ih_max"])}
        assert device["uh_max"] >= max(uh for uh, _ in caps)
        assert device["ih_max"] >= max(ih for _, ih in caps)


# ----------------------------------------------------------------------
# Tab switching — no exceptions, state survives
# ----------------------------------------------------------------------


class TestSimulatorPanelButton:
    """The simulated instrument needs a way in, and only one way in.

    Its panel carries controls that have no other route: a power cycle,
    which is the only thing that clears the error register, and the faults
    the application's recovery paths exist for.
    """

    def test_the_button_sits_in_the_connection_row(self, window):
        assert window.simulator_btn.toolTip()
        row = window.simulator_btn.parent()
        assert row is window.connect_btn.parent(),             "the simulator button belongs next to Connect"

    def test_clicking_it_opens_the_panel(self, window):
        from app.simulator_panel import SimulatorPanel

        assert getattr(window, "_simulator_panel", None) is None
        window.simulator_btn.click()
        panel = window._simulator_panel
        assert isinstance(panel, SimulatorPanel)
        assert not panel.isHidden()

    def test_the_same_panel_comes_back(self, window):
        """A second dialog would show state the first one is already editing."""
        window.simulator_btn.click()
        first = window._simulator_panel
        window.simulator_btn.click()
        assert window._simulator_panel is first

    def test_it_drives_the_shared_instrument(self, window):
        """The panel must reach the session the SIM port opens, not a copy."""
        from lm19.simulator.session import session as shared

        window.simulator_btn.click()
        assert window._simulator_panel._session is shared


class TestTabSwitching:

    def test_the_amplifier_tab_takes_the_place_of_its_stand_in(self, window):
        """The plot tabs are built before the amplifier tab exists; the tab
        kept for it must end up holding the real one, under its own name
        and tooltip, and no empty stand-in may stay behind."""
        from i18n_setup import t
        from app.amplifier_tab import AmplifierTab
        tabs = window.plot_tabs
        names = [tabs.tabText(i) for i in range(tabs.count())]
        assert names.count(t("tab.Amplifier")) == 1
        idx = names.index(t("tab.Amplifier"))
        assert tabs.widget(idx) is window.amplifier_tab
        assert isinstance(window.amplifier_tab, AmplifierTab)
        assert tabs.tabToolTip(idx) == t("tip.Tab_Amplifier")
        assert not hasattr(window, "_amplifier_tab_placeholder")

    @pytest.mark.parametrize("ticked", [False, True])
    def test_the_calculator_opens_the_amplifier(self, window, ticked):
        """The menu item of the operating-point calculator leads to the
        amplifier tab of the measure page and shows the load line there,
        from any page; a load line already shown stays shown."""
        window.tabs.setCurrentWidget(window.health_tab)
        window.plot_tabs.setCurrentWidget(window.plot)
        window.load_line_cb.setChecked(ticked)
        window._show_op_calculator()
        assert window.tabs.currentWidget() is window.measure_tab
        assert window.plot_tabs.currentWidget() is window.amplifier_tab
        assert window.load_line_cb.isChecked()

    def test_the_main_tabs_are_named_in_order(self, window):
        from i18n_setup import t
        names = [window.tabs.tabText(i) for i in range(window.tabs.count())]
        assert names == [t(key) for key in (
            "tab.Measure", "tab.Manual", "tab.Health", "tab.Compare",
            "tab.Calibration", "tab.Reference")]
        assert window.tabs.widget(names.index(t("tab.Compare"))) is window.compare_tab


class TestTheLiveLineForgetsTheDataThatLeft:
    """The live working line keeps what it computed for the data on the
    plot; each path that replaces the data must tell it: the series shown
    from Compare, the scan that starts, the scan that ends."""

    @staticmethod
    def _told(window, monkeypatch) -> List[int]:
        told: List[int] = []
        monkeypatch.setattr(window.working_line, "invalidate",
                            lambda: told.append(1))
        return told

    @staticmethod
    def _arm(window, monkeypatch) -> None:
        from PySide6.QtWidgets import QMessageBox
        client = MagicMock()
        client.is_open.return_value = True
        window.conn_mgr._client = client
        window.scan_ctrl.start_scan = MagicMock()   # never reach hardware
        window.preheat_enabled.setChecked(True)
        window.uh_input.setValue(6.3)
        monkeypatch.setattr("app.main_window_scan.QMessageBox.question",
                            lambda *a, **k: QMessageBox.No)

    def test_the_series_shown_from_compare(self, window, monkeypatch):
        told = self._told(window, monkeypatch)
        shown = [{"ua": ua, "ug1": -2.0, "ia": 0.05 * ua, "ug2": 0.0,
                  "series_id": 1} for ua in (100.0, 150.0, 200.0)]
        window._on_compare_show_main_plot(shown, {1: "a tube"}, {})
        assert told == [1]

    def test_the_scan_that_starts(self, window, monkeypatch):
        self._arm(window, monkeypatch)
        told = self._told(window, monkeypatch)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        assert told == [1]

    def test_the_scan_that_ends(self, window, monkeypatch):
        self._arm(window, monkeypatch)
        window._run_scan()
        told = self._told(window, monkeypatch)
        window.srk_measure_separately = MagicMock()
        window.srk_measure_separately.isChecked.return_value = False
        window.srk = MagicMock()
        ctrl = MagicMock()
        ctrl.scan_start_time = None
        ctrl.scan_was_stopped = False
        window.scan_ctrl = ctrl
        window._on_scan_finished(
            [{"ua": 100.0, "ug1": -1.0, "ia": 5.0, "ug2": 0.0},
             {"ua": 150.0, "ug1": -1.0, "ia": 6.0, "ug2": 0.0}])
        assert told == [1]


# ----------------------------------------------------------------------
# Scan settings persistence — save / load round-trip
# ----------------------------------------------------------------------


class TestScanSettingsRoundTrip:

    def test_save_failure_shows_dialog(self, window, monkeypatch, tmp_path):
        """A failed settings save must warn the user — the load
        side already does (asymmetry); a read-only/missing target used to
        die silently in the Qt slot."""
        bad = tmp_path / "no_such_dir" / "s.json"
        monkeypatch.setattr(
            "app.scan_settings_file.QFileDialog.getSaveFileName",
            lambda *a, **k: (str(bad), ""))
        warned = []
        monkeypatch.setattr(
            "app.scan_settings_file.QMessageBox.warning",
            lambda *a, **k: warned.append(a))
        window.settings_file.save()
        assert warned, "silent settings-save failure"

    def test_save_dialog_cancel_is_noop(self, window, monkeypatch, tmp_path):
        """An empty path from the dialog writes nothing; a path is written
        through the one writer of JSON, where the spy stands."""
        written = []
        monkeypatch.setattr("app.scan_settings_file.write_json",
                            lambda path, data: written.append(path))
        answer = [("", "")]
        monkeypatch.setattr(
            "app.scan_settings_file.QFileDialog.getSaveFileName",
            lambda *a, **kw: answer[0])
        window.settings_file.save()
        assert written == []
        answer[0] = (str(tmp_path / "s.json"), "")
        window.settings_file.save()
        assert written == [tmp_path / "s.json"]


# ----------------------------------------------------------------------
# Plot manager wiring — points propagation, render dispatch
# ----------------------------------------------------------------------


class TestPlotManagerWiring:

    def test_the_2d_plot_draws_the_zone_of_the_fields(self, window, monkeypatch):
        """The zone is read off its fields when the 2D plot is drawn."""
        window.zone_ua_min.setValue(50.0)
        window.zone_ua_max.setValue(200.0)
        window.zone_ug1_min.setValue(-5.0)
        window.zone_ug1_max.setValue(-1.0)
        drawn = []
        monkeypatch.setattr(window.plot_mgr.renderer, "render_plot_2d",
                            lambda *a, **k: drawn.append(k["zone_rect"]))
        window.plot_mgr._render_2d([{"ua": 100.0, "ug1": -2.0, "ia": 5.0}])
        assert drawn == [{"ua_min": 50.0, "ua_max": 200.0,
                          "ug1_min": -5.0, "ug1_max": -1.0}]

    def test_panel_spin_tick_no_full_rerender(self, window, monkeypatch):
        """MAIN perf pin (baseline bench: 446 ms/tick on the old path):
        an amp-panel spin tick does NOT trigger a full 2D re-render —
        only the controller debounce timer. RV: reconnect valueChanged
        back to _rerender_2d — this pin fails."""
        calls = []
        monkeypatch.setattr(window.plot_mgr, "_render_2d",
                            lambda *a, **k: calls.append(1))
        # Non-empty data: on an empty plot render_2d_only is guarded and
        # a 'spin -> full re-render' mutant would be invisible (RV hole).
        window.plot_mgr.points = [
            {"ua": 100.0, "ug1": -2.0, "ia": 10.0, "ug2": 0.0}]
        window.load_line_cb.setChecked(True)
        window.working_line._timer.stop()
        spin = window.amp_control_panel.ub_spin
        spin.setValue(spin.value() + 5.0)
        assert calls == []                    # zero full re-renders
        assert window.working_line._timer.isActive()   # tick debounced
        window.working_line._timer.stop()
        window.load_line_cb.setChecked(False)

    def test_a_change_of_the_panel_redraws_the_line(self, window):
        """The window listens to the panel. That every control of the panel
        says it has changed is pinned in test_amp_windings_ui.py."""
        window.load_line_cb.setChecked(True)
        window.working_line._timer.stop()
        spin = window.amp_control_panel.ub_spin
        spin.setValue(spin.value() + spin.singleStep())
        assert window.working_line._timer.isActive()
        window.working_line._timer.stop()
        window.load_line_cb.setChecked(False)

    def test_selector_widgets_schedule_line(self, window):
        """Each of these redraws the line: source_combo,
        data_source_combo, pp_matched_check, pp_tube_b_combo,
        circuit/hd_method and the main-window ug2_calc_combo."""
        panel = window.amp_control_panel
        wl = window.working_line
        window.load_line_cb.setChecked(True)

        def fired(act):
            wl._timer.stop()
            act()
            active = wl._timer.isActive()
            wl._timer.stop()
            return active

        assert fired(lambda: panel.circuit_combo.setCurrentIndex(
            (panel.circuit_combo.currentIndex() + 1)
            % panel.circuit_combo.count()))
        assert fired(lambda: panel.hd_method_combo.setCurrentIndex(
            (panel.hd_method_combo.currentIndex() + 1)
            % panel.hd_method_combo.count()))
        assert fired(lambda: panel.windings.cathode_form_combo.setCurrentIndex(
            (panel.windings.cathode_form_combo.currentIndex() + 1)
            % panel.windings.cathode_form_combo.count()))
        assert fired(panel.pp_matched_check.toggle)
        assert fired(panel.data_source_combo.selectionChanged.emit)
        panel.source_combo.addItem("wl-aud-a", 101)
        panel.source_combo.addItem("wl-aud-b", 102)
        assert fired(lambda: panel.source_combo.setCurrentIndex(
            panel.source_combo.count() - 1))
        panel.pp_tube_b_combo.addItem("wl-aud-a", 103)
        panel.pp_tube_b_combo.addItem("wl-aud-b", 104)
        panel.pp_tube_b_combo.setCurrentIndex(
            panel.pp_tube_b_combo.count() - 2)
        assert fired(lambda: panel.pp_tube_b_combo.setCurrentIndex(
            panel.pp_tube_b_combo.count() - 1))
        window.ug2_calc_combo.addItem("wl-aud-a", 104)
        window.ug2_calc_combo.addItem("wl-aud-b", 105)
        window.ug2_calc_combo.setCurrentIndex(
            window.ug2_calc_combo.count() - 2)
        assert fired(lambda: window.ug2_calc_combo.setCurrentIndex(
            window.ug2_calc_combo.count() - 1))
        window.load_line_cb.setChecked(False)

    def test_full_render_calls_reattach_hook(self, window, monkeypatch):
        """Call site: plot_manager._render_2d must hand the controller
        items back after plot.clear() (RV: dropping the hook is caught)."""
        # wiring: the hook stores the controller's bound method
        assert (window.plot_mgr.working_line_reattach
                == window.working_line.reattach)
        # call site: _render_2d invokes the hook after rendering
        calls = []
        monkeypatch.setattr(window.plot_mgr, "working_line_reattach",
                            lambda: calls.append(1))
        monkeypatch.setattr(window.plot_mgr.renderer, "render_plot_2d",
                            lambda *a, **k: None)
        window.plot_mgr._render_2d([])
        assert calls == [1]

    def test_analyze_feeds_controller_view(self, window, monkeypatch):
        """Call site: a successful Analyze hands result.working_line to
        the controller (apply_full_result)."""
        from lm19.amp_engine import AnalysisResult, WorkingLineView
        sentinel = WorkingLineView(circuit=CIRCUIT_SE)
        fake = AnalysisResult(working_line=sentinel)
        monkeypatch.setattr(window.amp_engine, "analyze",
                            lambda p: fake)
        monkeypatch.setattr(window.amp_engine, "_all_points",
                            [{"ua": 1.0, "ug1": -1.0, "ia": 1.0}])
        got = []
        monkeypatch.setattr(window.working_line, "apply_full_result",
                            lambda v: got.append(v))
        monkeypatch.setattr(window.amplifier_tab, "render",
                            lambda r: "")
        monkeypatch.setattr(window.amplifier_tab, "collect_warnings",
                            lambda r: [])
        window.amplifier.update()
        assert got == [sentinel]

    @pytest.fixture
    def el84_analysed(self, window, monkeypatch):
        from lm19.tube_sim import quick_pentode
        window.plot_mgr.points = [dict(p, series_id=0) for p in quick_pentode("EL84")[1]]
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.render_all()
        window.amplifier.update()
        monkeypatch.setattr(window.amplifier, "_a_field_is_in_hand", lambda: True)

    def test_only_a_field_of_numbers_in_hand_waits(self, window, qapp):
        """A choice from a list, a tick, what the program sets by itself: each
        changes the stage once, and has its figures at once."""
        number, choice = NumberField(), QComboBox()
        for field, waits in ((number, True), (choice, False)):
            field.show()
            field.activateWindow()
            field.setFocus()
            assert QTest.qWaitForWindowActive(field)
            wait_for(lambda: qapp.focusWidget() is field)
            assert window.amplifier._a_field_is_in_hand() is waits
        number.close()
        choice.close()

    @pytest.mark.parametrize("tool", ["the check in LTspice", "the report"])
    def test_what_is_asked_for_while_it_waits_is_of_the_stage_set(self, window, el84_analysed, monkeypatch, tool):
        """The check was of the stage before the last figure typed, and stood
        beside the new one as its own."""
        amplifier, taken = window.amplifier, []
        monkeypatch.setattr(QMessageBox, "warning", lambda *_a: None)
        monkeypatch.setattr(amplifier.verifier, "_request_for", lambda result, _ltspice: (
            taken.append(result.params.ra), self._refuse())[0])
        monkeypatch.setattr(amplifier.report, "missing", lambda result: taken.append(result.params.ra) or {})
        monkeypatch.setattr("app.amp_report_export.report_options_dialog.ask_report_options", lambda *_a, **_k: None)
        amplifier._took_s = 6.0
        window.amp_control_panel.ra_spin.setValue(12.0)
        assert amplifier._left_alone.isActive() and amplifier.result.params.ra != 12.0
        amplifier.verifier.start() if tool == "the check in LTspice" else amplifier.report.export()
        assert taken == [12.0]

    @pytest.mark.parametrize("in_hand", [True, False])
    def test_a_tool_has_its_stage_analysed_once(self, window, el84_analysed, monkeypatch, in_hand):
        """By the field it sets, and by itself again: a stage of seven seconds
        held the window for fourteen."""
        amplifier, analysed = window.amplifier, []
        real = window.amp_engine.analyze
        monkeypatch.setattr(amplifier, "_a_field_is_in_hand", lambda: in_hand)
        monkeypatch.setattr(window.amp_engine, "analyze", lambda params: analysed.append(params.ug1_bias) or real(params))
        monkeypatch.setattr(amplifier, "_loads_swept", lambda _params: SimpleNamespace(
            rows=[{"ra": ra, "thd": thd} for ra, thd in ((4.0, 5.0), (8.0, 2.0), (12.0, 3.0))]))
        monkeypatch.setattr(window.amp_engine, "bias_of_least_distortion", lambda _params: {"ug1": -8.0, "thd": 2.0})
        for tool, set_to in ((amplifier.auto_q, "ug1_bias"), (amplifier.optimize_ra, "ra")):
            with window.amp_control_panel.untold():
                window.amp_control_panel.ug1_spin.setValue(-11.0)
                window.amp_control_panel.ra_spin.setValue(3.0)
            amplifier.analysis_now()
            before = getattr(amplifier.result.params, set_to)
            amplifier._took_s = 6.0
            analysed.clear()
            tool()
            assert len(analysed) == 1 and getattr(amplifier.result.params, set_to) != before
            assert not amplifier._left_alone.isActive()

    def test_a_check_that_ends_while_it_waits_is_of_another_stage(self, window, el84_analysed):
        """The analysis it asked for took it off first, and the table of the
        check that was gone was a program error."""
        amplifier = window.amplifier
        amplifier.verifier.check.start(amplifier.stage.identity(), amplifier.result)
        amplifier._took_s = 6.0
        window.amp_control_panel.ra_spin.setValue(12.0)
        amplifier.verifier._on_done(SimpleNamespace(stage_run=None))
        assert amplifier.verifier.check.result is None and amplifier.result.params.ra == 12.0
        assert t("report.Verify_stale") in window.amp_control_panel.verify_status_label.text()

    @staticmethod
    def _refuse():
        raise _CannotBeChecked("no LTspice here")

    @pytest.mark.parametrize("took_s, analysed", [(0.05, [8.0, 82.0]), (0.6, [82.0])])
    def test_a_stage_that_takes_long_waits_till_its_field_is_left_alone(
            self, window, el84_analysed, took_s, analysed):
        """Each figure of "82" was an analysis, and held the window for half a
        minute: "Reset all" was not heard over 250 V put on by hand."""
        amplifier, panel, real, seen = window.amplifier, window.amp_control_panel, window.amp_engine.analyze, []
        assert amplifier._took_s > 0.0                  # (it is measured, and by itself)
        window.amp_engine.analyze = lambda params: seen.append(params.ra) or real(params)
        for ra in (8.0, 82.0):
            amplifier._took_s = took_s
            panel.ra_spin.setValue(ra)
        assert seen == ([] if took_s > 0.5 else analysed)
        wait_for(lambda: seen == analysed)
        # ... and a tool that asks for one now has it now
        amplifier._took_s = took_s
        panel.ra_spin.setValue(10.0)
        assert amplifier.analysis_now().params.ra == 10.0
        assert not amplifier._left_alone.isActive()

    def test_cb_drives_controller_visibility(self, window):
        window.load_line_cb.setChecked(True)
        assert window.working_line._visible
        window.working_line._timer.stop()
        window.load_line_cb.setChecked(False)
        assert not window.working_line._visible


# ----------------------------------------------------------------------
# SPICE export topology threading
# ----------------------------------------------------------------------


class TestExportSpiceTopology:

    def test_current_ug2_mode_values(self, window):
        """The canonical Ug2-mode helper covers all three states."""
        window._is_triode = True
        assert window._current_ug2_mode() == TOPOLOGY_TRIODE
        window._is_triode = False
        window.ug2_track_radio.setChecked(True)
        assert window._current_ug2_mode() == TOPOLOGY_TRIODE_CONNECTED
        # track/sweep are autoExclusive radios — select the sibling to clear track
        window.ug2_sweep_radio.setChecked(True)
        assert window._current_ug2_mode() == TOPOLOGY_PENTODE

    def test_export_spice_forwards_topology(self, window, monkeypatch):
        """The SPICE export must pass the real Ug2 mode so a triode-connected
        scan is not fit as a pentode (topology was always None before)."""
        spy = MagicMock()
        monkeypatch.setattr("app.plots_export.export_spice", spy)
        window._is_triode = False
        window.ug2_track_radio.setChecked(True)
        window.exports.spice()
        spy.assert_called_once()
        assert spy.call_args.kwargs.get("topology") == TOPOLOGY_TRIODE_CONNECTED


class TestExportPdfCallsite:

    def test_export_pdf_filters_overlay_series(self, window, monkeypatch):
        """The PDF export must forward scan points only (series_id == 0) —
        Compare overlays used to inflate 'Scan points: N' in the PDF."""
        spy = MagicMock()
        monkeypatch.setattr("app.plots_export.export_pdf", spy)
        window.plot_mgr.points = [
            {"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 0},
            {"ua": 2.0, "ug1": -1.0, "ia": 2.0, "series_id": 0},
            {"ua": 3.0, "ug1": -1.0, "ia": 3.0, "series_id": 7},
        ]
        window.exports.pdf()
        spy.assert_called_once()
        pts = spy.call_args.kwargs["points"]
        assert len(pts) == 2
        assert all(p.get("series_id") == 0 for p in pts)
        assert spy.call_args.kwargs["transfer_widget"] is window.transfer_plot
        assert (spy.call_args.kwargs["mfg_date"]
                == window.lamp_panel.mfg_date())

    def test_export_pdf_without_a_scan_is_of_one_shown_series(
            self, window, monkeypatch):
        """Twin branch: with no scan data the report is of ONE of the
        series shown from Compare — never of the points of several
        tubes taken together."""
        spy = MagicMock()
        monkeypatch.setattr("app.plots_export.export_pdf", spy)
        overlay = [
            {"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 3},
            {"ua": 2.0, "ug1": -1.0, "ia": 2.0, "series_id": 7},
        ]
        window.plot_mgr.points = overlay
        window.exports.pdf()
        assert spy.call_args.kwargs["points"] == overlay[:1]

    def test_export_pdf_forwards_config_and_last_scan_meta(self, window,
                                                           monkeypatch):
        """The PDF options dialog needs the app config, and the
        scan-settings section needs the last scan's metadata."""
        spy = MagicMock()
        monkeypatch.setattr("app.plots_export.export_pdf", spy)
        meta = {"name": "run7", "scan": {"ug2_mode": TOPOLOGY_PENTODE}}
        window.records.scan = meta
        window.plot_mgr.points = [
            {"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 0}]
        window.exports.pdf()
        assert spy.call_args.kwargs["scan_meta"] is meta
        assert spy.call_args.kwargs["config"] is window.app_config

    def test_the_documents_of_compare_follow_the_view_window(self, window):
        """The pictures Compare draws for its documents take what the
        "View" window reads NOW — not the defaults of the program."""
        dialog = window.plot_style_dialog
        default = window.compare_tab.exports._get_view()
        size = dialog.marker_size.maximum()
        width = dialog.line_width.maximum()
        assert (default.marker_size, default.line_width) != (size, width)
        dialog.marker_size.setValue(size)
        dialog.line_width.setValue(width)
        dialog.marker_hollow_cb.setChecked(
            not default.look.marker_hollow)
        view = window.compare_tab.exports._get_view()
        assert view == dialog.current_defaults()
        assert (view.marker_size, view.line_width) == (size, width)
        assert view.look.marker_hollow != default.look.marker_hollow


class TestAmpPdfExport:

    def test_button_wired_and_guard_warns_without_analysis(self, window,
                                                           monkeypatch):
        """End-to-end wiring pin: clicking the panel button reaches the
        slot; without an analysis the user gets a warning, not a dialog."""
        warns = []
        monkeypatch.setattr(
            "app.main_window.QMessageBox.warning",
            staticmethod(lambda *a, **k: warns.append(a)))
        window.amplifier.result = None
        window.amp_control_panel.export_pdf_btn.click()
        assert warns, "the click of the button did not reach the report"
        tip = window.amp_control_panel.export_pdf_btn.toolTip()
        assert tip and not tip.startswith("report.")

    def test_the_harmonics_are_printed_only_when_their_section_is_on(
            self, window, monkeypatch, tmp_path):
        """Twin of the test below, which asks for the section."""
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
        import app.amp_report_pdf as arp
        import app.report_options_dialog as rod

        dist = {"hd2": 1.5, "hd3": 0.4, "thd": 1.6, "pout_mw": 1000.0,
                "ua_0": 250.0, "ia_0": 8.0, "ug1_0": -7.0}
        window.amplifier.result = AnalysisResult(
            per_source={SOURCE_MEASUREMENTS: SourceResult(
                dist=dist, method_used=HD_METHOD_CHEBYSHEV)},
            params=AmpParams(circuit=CIRCUIT_SE, ub=250.0, ra=5.0,
                             ug1_bias=-7.0, hd_method=HD_METHOD_CHEBYSHEV))
        monkeypatch.setattr(window.amplifier_tab, "format_results_html",
                            lambda result: "<b>results</b>")
        monkeypatch.setattr(
            "app.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "amp.pdf"), "")))
        monkeypatch.setattr(
            "app.main_window.QMessageBox.information",
            staticmethod(lambda *a, **k: None))
        captured = {}
        monkeypatch.setattr(
            arp, "generate_amp_pdf_report",
            lambda path, **kw: captured.update(kw))
        for sections, printed in (({"amp_results"}, False),
                                  ({"amp_results", "amp_spectrum"}, True)):
            monkeypatch.setattr(
                rod, "ask_report_options",
                lambda *a, sections=sections, **k: rod.ReportOptions(
                    sections=set(sections), language="en"))
            window.amplifier.report.export()
            assert ("<th>HD2</th>" in captured["spectrum_html"]) is printed
            assert bool(captured["spectrum_html"]) is printed

    def test_marshals_results_html_and_images(self, window, monkeypatch,
                                              tmp_path):
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
        import app.report_options_dialog as rod

        dist = {"hd2": 1.5, "hd3": 0.4, "thd": 1.6, "pout_mw": 1000.0,
                "ua_0": 250.0, "ia_0": 8.0, "ug1_0": -7.0}
        params = AmpParams(circuit=CIRCUIT_SE, ub=250.0, ra=5.0, ug1_bias=-7.0,
                           hd_method=HD_METHOD_CHEBYSHEV)
        window.amplifier.result = AnalysisResult(
            per_source={"measurements": SourceResult(
                dist=dist, method_used=HD_METHOD_CHEBYSHEV)},
            params=params)
        # the document text is REBUILT from the result (report language),
        # not scraped from the panel label
        monkeypatch.setattr(window.amplifier_tab, "format_results_html",
                            lambda result: "<b>rebuilt-42</b>")

        asked = {}

        def fake_ask(parent, available, config, **kw):
            asked.update(available=available, kw=kw)
            return rod.ReportOptions(
                sections={"amp_results", "amp_spectrum"}, language="en")

        monkeypatch.setattr(rod, "ask_report_options", fake_ask)
        monkeypatch.setattr(
            "app.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "amp.pdf"), "")))
        monkeypatch.setattr(
            "app.main_window.QMessageBox.information",
            staticmethod(lambda *a, **k: None))
        captured = {}
        import app.amp_report_pdf as arp
        monkeypatch.setattr(
            arp, "generate_amp_pdf_report",
            lambda path, **kw: captured.update(path=path, **kw))

        window.amplifier.report.export()

        assert captured["results_html"] == "<b>rebuilt-42</b>"
        assert asked["kw"]["session_key"] == "amp"
        # sweeps never ran in this window → greyed with reasons
        assert asked["available"]["amp_plot_thd_sweep"] == "report.Na_no_sweep"
        assert asked["available"]["amp_spectrum"] == ""
        assert asked["available"]["amp_ltspice"] == NOT_CHECKED
        assert captured["verify_html"] == ""      # section unavailable
        assert captured["images"] == []           # plots not selected
        # the spectrum is a table of the harmonics of this analysis
        assert "<th>HD2</th><th>HD3</th>" in captured["spectrum_html"]
        assert captured["optimizer_html"] == ""
        from app.amplifier_report import method_label
        from app.amplifier_tab import source_label
        from i18n_setup import t
        header = captured["header_lines"]
        # the data, the stage in full and the method, by their names
        assert header[0] == t(
            "report.Amp_data_on", label=window.amplifier.stage.data_label(params),
            sources=source_label(SOURCE_MEASUREMENTS))
        assert header[1] == t(
            "report.Stage_circuit", circuit=t(f"amp.circuit_{CIRCUIT_SE}"),
            ub="250", load="Ra 5 kΩ")
        assert header[-1] == t(
            "amp.opt_method_used",
            method=method_label(HD_METHOD_CHEBYSHEV))
        assert captured["tube_type"] == window.amplifier.report.title(params)
        assert captured["tube_type"].startswith(
            window.lamp_combo.currentText())

    def test_the_header_of_a_pair_names_what_computed_it(
            self, window, monkeypatch, tmp_path):
        """A pair keeps its figures under the key of the measured curves
        whatever computed them: the header names the source of the pair,
        as its own line in the body does."""
        from app.amplifier_tab import source_label
        from i18n_setup import t
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
        from lm19.amplifier.constants import CIRCUIT_PP
        from lm19.constants import MODEL_TYPE_KOREN
        import app.report_options_dialog as rod
        import app.amp_report_pdf as arp

        params = AmpParams(circuit=CIRCUIT_PP, hd_method=HD_METHOD_DFT)
        window.amplifier.result = AnalysisResult(
            per_source={SOURCE_MEASUREMENTS: SourceResult(dist=None)},
            params=params, circuit=CIRCUIT_PP, pp_source=MODEL_TYPE_KOREN,
            pp_dist={"hd2": 0.1, "hd3": 1.2, "thd": 1.3,
                     "method": HD_METHOD_DFT_PP},
            # the model is the reference's, laid over the data for comparison
            reference_tubes={MODEL_TYPE_KOREN: "KT88"})
        monkeypatch.setattr(window.amplifier_tab, "format_results_html",
                            lambda result: "")
        monkeypatch.setattr(
            rod, "ask_report_options",
            lambda parent, available, config, **kw: rod.ReportOptions(
                sections={"amp_results"}, language="en"))
        monkeypatch.setattr(
            "app.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "pp.pdf"), "")))
        monkeypatch.setattr("app.main_window.QMessageBox.information",
                            staticmethod(lambda *a, **k: None))
        captured = {}
        monkeypatch.setattr(arp, "generate_amp_pdf_report",
                            lambda path, **kw: captured.update(kw))
        window.amplifier.report.export()
        assert captured["header_lines"][0] == t(
            "report.Amp_data_on", label=window.amplifier.stage.data_label(params),
            sources=source_label(MODEL_TYPE_KOREN) + " KT88")
        # ... and so does the column of the engine in the LTspice table
        assert reference_figures(window.amplifier.result).basis.startswith(
            t("report.Verify_col_engine", source="Koren KT88", method=""))

    def test_the_engine_column_of_a_check_with_feedback_says_so(
            self, window):
        """The simulated circuit has no feedback loop: the column of the
        engine is labelled as the stage without it, and the THD the
        panel gives with the loop is said not to be what is checked."""
        from i18n_setup import t
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult

        dist = {"thd": 6.9, "hd2": 6.5, "hd3": 2.0, "method": HD_METHOD_DFT}
        looped = SourceResult(dist=dist, method_used=HD_METHOD_DFT,
                              nfb={"nfb_db": 20.0},
                              nfb_loop={"thd": 1.48})
        window.amplifier.result = AnalysisResult(
            per_source={SOURCE_MEASUREMENTS: looped},
            params=AmpParams(circuit=CIRCUIT_SE, nfb_db=20.0))
        basis = reference_figures(window.amplifier.result).basis
        assert t("report.Verify_loop_not_checked", thd="1.48",
                 hd2_only="") in basis
        looped.nfb_loop = None
        assert reference_figures(window.amplifier.result).basis.endswith(
            t("report.Verify_no_loop"))
        looped.nfb = None
        assert t("report.Verify_no_loop") not in (
            reference_figures(window.amplifier.result).basis)

    def test_a_thd_of_the_second_harmonic_alone_reaches_the_check(
            self, window):
        """A stage whose third harmonic was not read hands the table its
        flag (the table marks the THD); the THD of its loop in the
        heading is marked by the loop's own flag — the loop reads at its
        own drive, and either may read what the other does not."""
        from i18n_setup import t
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult

        mark = t("amp.thd_hd2_only")
        dist = {"thd": 6.5, "hd2": 6.5, "hd3": None,
                "method": HD_METHOD_5POINT, KEY_HD3_NOT_READ: True}
        looped = SourceResult(dist=dist, method_used=HD_METHOD_5POINT,
                              nfb={"nfb_db": 20.0},
                              nfb_loop={"thd": 1.48, KEY_HD3_NOT_READ: False})
        window.amplifier.result = AnalysisResult(
            per_source={SOURCE_MEASUREMENTS: looped},
            params=AmpParams(circuit=CIRCUIT_SE, nfb_db=20.0))
        ref = reference_figures(window.amplifier.result)
        assert ref.hd3_not_read is True
        assert t("report.Verify_loop_not_checked",
                 thd="1.48", hd2_only="") in ref.basis
        assert mark not in ref.basis
        dist.update({"hd3": 2.0, KEY_HD3_NOT_READ: False})
        looped.nfb_loop = {"thd": 1.48, KEY_HD3_NOT_READ: True}
        ref = reference_figures(window.amplifier.result)
        assert ref.hd3_not_read is False
        assert t("report.Verify_loop_not_checked",
                 thd="1.48", hd2_only=mark) in ref.basis

    @pytest.mark.parametrize("figures_say, source_says, used", [
        (HD_METHOD_DFT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT),
        (None, HD_METHOD_CHEBYSHEV, HD_METHOD_CHEBYSHEV),
    ])
    def test_the_header_names_the_method_the_figures_come_from(
            self, window, monkeypatch, tmp_path, figures_say, source_says,
            used):
        """The method is the one the figures carry; a set of figures
        that names none goes by the method its source was computed
        with. "Auto" is what was asked, never what was used."""
        from app.amplifier_report import method_label
        from i18n_setup import t
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
        import app.report_options_dialog as rod
        import app.amp_report_pdf as arp

        dist = {"hd2": 1.5, "hd3": 0.4, "thd": 1.6, "half_swing": 6.5}
        if figures_say:
            dist["method"] = figures_say
        window.amplifier.result = AnalysisResult(
            per_source={"measurements": SourceResult(
                dist=dist, method_used=source_says)},
            params=AmpParams(circuit=CIRCUIT_SE, hd_method=HD_METHOD_AUTO))
        monkeypatch.setattr(window.amplifier_tab, "format_results_html",
                            lambda result: "")
        monkeypatch.setattr(
            rod, "ask_report_options",
            lambda parent, available, config, **kw: rod.ReportOptions(
                sections={"amp_results"}, language="en"))
        monkeypatch.setattr(
            "app.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "m.pdf"), "")))
        monkeypatch.setattr("app.main_window.QMessageBox.information",
                            staticmethod(lambda *a, **k: None))
        captured = {}
        monkeypatch.setattr(
            arp, "generate_amp_pdf_report",
            lambda path, **kw: captured.update(kw))
        window.amplifier.report.export()
        header = captured["header_lines"]
        assert header[-1] == t(
            "report.Amp_method_used", asked=method_label(HD_METHOD_AUTO),
            used=method_label(used))
        # the drive the analysis took is said where the panel sets none
        assert t("report.Stage_drive_auto", v="6.50") in header[-2]

    def test_verify_html_rebuilt_from_result_when_selected(
            self, window, monkeypatch, tmp_path):
        """The PDF's verify table is REBUILT from the stored VerifyResult
        (report language), not copied from the UI-language panel html."""
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
        from lm19.ltspice_verify import VerifyResult
        import app.report_options_dialog as rod
        import app.amp_report_pdf as arp

        window.amplifier.result = AnalysisResult(
            per_source={"measurements": SourceResult(dist=None)},
            params=AmpParams())
        stub_vr = VerifyResult(basis="stub", runs=[a_run()])
        window.amplifier.verifier.check.start(THE_STAGE, window.amplifier.result)
        window.amplifier.verifier.check.finish(stub_vr)
        window.amp_control_panel.show_verify_results("<table>panel-language</table>")
        rebuilt = []
        monkeypatch.setattr(
            arp, "build_verify_table_html",
            lambda vr, ref, **kw: rebuilt.append((vr, kw))
            or "<table>rebuilt</table>")
        monkeypatch.setattr(
            rod, "ask_report_options",
            lambda parent, available, config, **kw: rod.ReportOptions(
                sections={"amp_results", "amp_ltspice"}, language="en"))
        monkeypatch.setattr(
            "app.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "v.pdf"), "")))
        monkeypatch.setattr("app.main_window.QMessageBox.information",
                            staticmethod(lambda *a, **k: None))
        captured = {}
        monkeypatch.setattr(
            arp, "generate_amp_pdf_report",
            lambda path, **kw: captured.update(kw))
        window.amplifier.report.export()
        # a document names the folder of the files, never the path
        assert rebuilt == [(stub_vr, {"show_path": False})]
        assert captured["verify_html"] == "<table>rebuilt</table>"

    @pytest.mark.parametrize("verified, reason", [
        ("this stage", ""),
        ("another stage", CHECK_OF_ANOTHER_STAGE),
        ("nothing", NOT_CHECKED),
        ("still running", CHECK_RUNS),
        ("failed", NOT_CHECKED),
        ("stopped before the stage", CHECK_NOT_FINISHED),
    ])
    def test_a_verification_goes_with_the_stage_it_ran_for(
            self, window, monkeypatch, tmp_path, verified, reason):
        """Against the figures of another stage the table of a
        verification is noise that reads as a failed check: the section
        is offered only for the analysis the verification ran for, and
        is left out of the document whatever sections it is handed."""
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
        from lm19.ltspice_verify import VerifyResult
        import app.report_options_dialog as rod
        import app.amp_report_pdf as arp

        params = AmpParams(ub=260.0)
        window.amplifier.result = AnalysisResult(
            per_source={"measurements": SourceResult(dist=None)},
            params=params)
        check = window.amplifier.verifier.check
        if verified != "nothing":
            check.start(THE_STAGE, window.amplifier.result)
        if verified == "failed":
            check.fail()
        elif verified not in ("nothing", "still running"):
            check.finish(VerifyResult(basis="stub", runs=[a_run(
                0.75 if verified == "stopped before the stage" else 1.0)]))
        if verified == "another stage":
            assert check.left_by(("another", "stage"))
        asked = {}

        def fake_ask(parent, available, config, **kw):
            asked.update(available)
            return rod.ReportOptions(
                sections={"amp_results", "amp_ltspice"}, language="en")

        monkeypatch.setattr(rod, "ask_report_options", fake_ask)
        monkeypatch.setattr(arp, "build_verify_table_html",
                            lambda vr, ref, **kw: "<table>verify</table>")
        monkeypatch.setattr(
            "app.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "v.pdf"), "")))
        monkeypatch.setattr("app.main_window.QMessageBox.information",
                            staticmethod(lambda *a, **k: None))
        captured = {}
        monkeypatch.setattr(
            arp, "generate_amp_pdf_report",
            lambda path, **kw: captured.update(kw))
        window.amplifier.report.export()
        assert asked["amp_ltspice"] == reason
        assert captured["verify_html"] == (
            "<table>verify</table>" if not reason else "")

    def test_the_reasons_of_a_missing_verification_have_their_words(
            self, window):
        from i18n_setup import t
        words = {key: t(key) for key in NO_CHECK_REASONS}
        assert all(text != key for key, text in words.items())
        assert len(set(words.values())) == len(words)

    def test_the_optimizer_table_goes_with_its_plot(
            self, window, monkeypatch, tmp_path):
        from dataclasses import replace
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
        from lm19.optimizer import OptimizerResult
        import app.report_options_dialog as rod
        import app.amp_report_pdf as arp
        import app.export_manager as em

        params = AmpParams(ub=260.0, nfb_db=6.0)
        window.amplifier.result = AnalysisResult(
            per_source={"measurements": SourceResult(dist=None)},
            params=params)
        window.amplifier.optimizer.result = OptimizerResult()
        # what the run was asked; the panel holds another limit by now
        window.amplifier.optimizer.asked = replace(
            window.amp_control_panel.optimizer_constraints(), pa_max_w=12.0)
        spin = window.amp_control_panel.pa_max_spin
        spin.blockSignals(True)         # (an analysis would replace the result)
        spin.setValue(6.0)
        spin.blockSignals(False)
        assert window.amp_control_panel.optimizer_constraints().pa_max_w == 6.0
        built = []
        monkeypatch.setattr(
            arp, "build_optimizer_html",
            lambda result, asked, **stands: built.append(
                (result, asked.pa_max_w, stands)) or "<b>optimizer</b>")
        monkeypatch.setattr(em, "render_plot_pixmap",
                            lambda widget: "picture")
        captured = {}
        monkeypatch.setattr(
            arp, "generate_amp_pdf_report",
            lambda path, **kw: captured.update(kw))
        monkeypatch.setattr(
            "app.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "o.pdf"), "")))
        monkeypatch.setattr("app.main_window.QMessageBox.information",
                            staticmethod(lambda *a, **k: None))
        for sections, expected in (({"amp_plot_pareto"}, "<b>optimizer</b>"),
                                   ({"amp_results"}, "")):
            monkeypatch.setattr(
                rod, "ask_report_options",
                lambda parent, available, config, sections=sections, **kw:
                rod.ReportOptions(sections=sections, language="en"))
            window.amplifier.report.export()
            assert captured["optimizer_html"] == expected
        assert built == [(window.amplifier.optimizer.result, 12.0,
                          {"at_the_best": False, "feedback": True})]

    def test_each_of_two_sources_is_named_with_its_method(
            self, window, monkeypatch, tmp_path):
        """The heading said "DFT" over a block read by Chebyshev, and nobody
        said of which of the two the table of the harmonics was."""
        import app.amp_report_pdf as arp
        import app.report_options_dialog as rod
        from app.amplifier_report import method_label
        from app.amplifier_tab import source_label
        curves = dict(thd=5.0, hd2=4.9, hd3=0.9, method=HD_METHOD_CHEBYSHEV)
        model = dict(thd=6.0, hd2=5.9, hd3=0.7, method=HD_METHOD_DFT)
        window.amplifier.result = AnalysisResult(
            per_source={SOURCE_MEASUREMENTS: SourceResult(dist=curves),
                        MODEL_TYPE_KOREN: SourceResult(dist=model)},
            params=AmpParams(circuit=CIRCUIT_SE, ub=250.0, ra=5.0, ug1_bias=-7.0))
        monkeypatch.setattr(
            rod, "ask_report_options", lambda *_a, **_k: rod.ReportOptions(
                sections={"amp_spectrum"}, language="en"))
        monkeypatch.setattr(
            "app.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "r.pdf"), "")))
        monkeypatch.setattr("app.main_window.QMessageBox.information",
                            staticmethod(lambda *a, **k: None))
        captured = {}
        monkeypatch.setattr(arp, "generate_amp_pdf_report",
                            lambda path, **kw: captured.update(kw))
        window.amplifier.report.export()
        dft, chebyshev = method_label(HD_METHOD_DFT), method_label(HD_METHOD_CHEBYSHEV)
        assert "5.90" in captured["spectrum_html"]
        assert f"Koren \N{MIDDLE DOT} {dft}" in captured["spectrum_html"]
        (said,) = [line for line in captured["header_lines"] if dft in line]
        assert f"{chebyshev} ({source_label(SOURCE_MEASUREMENTS)}), {dft} (Koren)" in said

    def test_document_follows_report_language(self, window, monkeypatch,
                                              tmp_path):
        """report_language=<non-default locale> → the header/verify text
        of the DOCUMENT renders in that locale (incl. the stale ⚠ line),
        while the global locale is restored afterwards (panel stays
        UI-language). The locale is derived from locales/*.json — no
        language is hardcoded."""
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
        from lm19.ltspice_verify import VerifyResult, VerifyRun
        import app.report_options_dialog as rod
        import app.amp_report_pdf as arp
        from i18n_setup import available_locales, translator_for
        from i18n_setup import t as t_global

        en_label = t_global("report.Stage_circuit", circuit=CIRCUIT_SE,
                            ub="1", load="1")
        locales = [loc for loc in available_locales()
                   if loc != "en"
                   and translator_for(loc)(
                       "report.Stage_circuit", circuit=CIRCUIT_SE, ub="1",
                       load="1") != en_label]
        assert locales, "no localized report locale — pin would vanish"
        doc_locale = locales[0]

        window.app_config.report_language = doc_locale
        window.amplifier.result = AnalysisResult(
            per_source={"measurements": SourceResult(dist=None)},
            params=AmpParams(circuit=CIRCUIT_SE, ub=250.0, ra=5.0,
                             ug1_bias=-7.0, hd_method=HD_METHOD_CHEBYSHEV))
        window.amplifier.verifier.check.start(THE_STAGE, window.amplifier.result)
        window.amplifier.verifier.check.finish(VerifyResult(
            runs=[VerifyRun(half_swing=5.0, thd_pct=2.0,
                            hd_pct={2: 1.0, 3: 0.5}, pout_fund_mw=100.0,
                            ia_avg_ma=10.0)],
            basis="LTspice basis"))
        monkeypatch.setattr(
            rod, "ask_report_options",
            lambda parent, available, config, **kw: rod.ReportOptions(
                sections={"amp_results", "amp_ltspice"},
                language=doc_locale))
        monkeypatch.setattr(
            "app.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "r.pdf"), "")))
        monkeypatch.setattr("app.main_window.QMessageBox.information",
                            staticmethod(lambda *a, **k: None))
        captured = {}
        monkeypatch.setattr(
            arp, "generate_amp_pdf_report",
            lambda path, **kw: captured.update(kw))
        try:
            window.amplifier.report.export()
        finally:
            window.app_config.report_language = ""
        header = "\n".join(captured["header_lines"])
        # Expected renderings come from the locale file, not literals.
        tr = translator_for(doc_locale)
        stage_line = tr(
            "report.Stage_circuit", circuit=tr(f"amp.circuit_{CIRCUIT_SE}"),
            ub="250", load="Ra 5 kΩ")
        assert stage_line != "report.Stage_circuit"  # key resolved
        assert stage_line in header
        assert tr("report.Verify_table_title") in captured["verify_html"]
        assert tr("report.Verify_row_ia_mean") in captured["verify_html"]
        # global locale restored — the UI stays English
        assert t_global("report.Stage_circuit", circuit="x", ub="1",
                        load="1").startswith("Stage of the working line")


class TestWhyTheLoadSweepIsNotInTheReport:
    """The reason a section of the amplifier report is greyed by is the
    true one."""

    @staticmethod
    def _reason(circuit: str, sweep: list) -> str:
        report = SimpleNamespace(_tab=SimpleNamespace(hd_ra_plot=SimpleNamespace(rows=sweep)))
        return ReportOfTheStage._why_no_load_sweep(
            report, AmpParams(circuit=circuit))

    def test_a_sweep_made_is_offered(self):
        for circuit in CIRCUITS:
            assert self._reason(circuit, [{"ra": 1.0}]) == ""

    def test_a_circuit_without_a_load_sweep_says_so(self):
        """A pair and a follower have none by their make-up — the
        circuits whose load the panel cannot optimise either."""
        without = set(OPT_RA_UNAVAILABLE_TIPS)
        assert without and without < set(CIRCUITS)
        for circuit in CIRCUITS:
            expected = ("report.Na_no_ra_sweep" if circuit in without
                        else "report.Na_no_sweep")
            assert self._reason(circuit, []) == expected

    def test_the_export_asks_it_about_the_circuit_analysed(
            self, window, monkeypatch):
        import app.report_options_dialog as options

        asked = {}
        window.amplifier.result = AnalysisResult(
            params=AmpParams(circuit=CIRCUIT_CF),
            per_source={SOURCE_MEASUREMENTS: SourceResult()})
        monkeypatch.setattr(
            options, "ask_report_options",
            lambda parent, available, config, **k: asked.update(available))
        window.amplifier.report.export()
        assert asked["amp_plot_ra_sweep"] == "report.Na_no_ra_sweep"


class TestAmpVerifySlot:

    def test_button_wired_and_guard_warns_without_analysis(self, window,
                                                           monkeypatch):
        warns = []
        monkeypatch.setattr(
            "app.main_window.QMessageBox.warning",
            staticmethod(lambda *a, **k: warns.append(a)))
        window.amplifier.result = None
        window.amp_control_panel.verify_btn.click()
        assert warns, "the click of the button did not reach the check"

    def test_request_marshalled_from_analysis(self, window, monkeypatch,
                                              tmp_path):
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult

        # half_swing=3.3 was REQUESTED, 8.8 is what the engine actually
        # used (auto-resolve) — verification must simulate the actual one.
        # series_id=7: an overlay lamp is analyzed while series 0 also
        # exists — verification must take series 7, NOT the current scan.
        # The single-ended load fields differ from the pair's on purpose:
        # a push-pull request must read the pair's.
        params = AmpParams(circuit=CIRCUIT_PP, ub=300.0, ra=5.0, ra_dc=0.07,
                           pp_raa=8.0, pp_ra_dc=0.15, ug1_bias=-11.7,
                           hd_method=HD_METHOD_DFT, ug2_filter=270.0,
                           sources=[MODEL_TYPE_DEMPWOLF], half_swing=3.3,
                           ul_tap=0.43, cathode_winding=0.1, series_id=7)
        # a push-pull analysis keeps its distortion on the result itself
        window.amplifier.result = AnalysisResult(
            circuit=CIRCUIT_PP,
            per_source={MODEL_TYPE_DEMPWOLF: SourceResult()},
            pp_dist={"half_swing": 8.8, "thd": 9.0},
            params=params)
        scan_pt = {"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 0}
        overlay_pt = {"ua": 2.0, "ug1": -2.0, "ia": 2.0, "series_id": 7}

        class _StubModel:
            model_type = MODEL_TYPE_DEMPWOLF

        stub_model = _StubModel()
        window.amp_engine.set_data(
            [scan_pt, overlay_pt], series_labels={7: "EL84 saved L42"},
            series_models={7: stub_model})
        window.plot_mgr.points = [scan_pt, overlay_pt]
        monkeypatch.setattr("lm19.ltspice_verify.ltspice_available",
                            lambda *a: True)
        window.app_config.ltspice_verify_dir = str(tmp_path)
        fake_exe = tmp_path / "MyLTspice.exe"
        window.app_config.ltspice_exe = str(fake_exe)
        window.amp_control_panel.verify_sweep_cb.setChecked(True)

        fake_worker = MagicMock()
        created = {}

        def fake_ctor(request, workdir, ltspice_exe=None, parent=None):
            created["request"] = request
            created["workdir"] = workdir
            created["exe"] = ltspice_exe
            return fake_worker

        monkeypatch.setattr("app.workers.AmpVerifyWorker", fake_ctor)
        window.amplifier.verifier.start()

        req = created["request"]
        assert req.circuit == CIRCUIT_PP
        assert req.ra_kohm == 8.0           # anode-to-anode load of the pair
        assert req.ra_dc_kohm == 0.15       # resistance of a primary half
        assert req.ug1_bias == -11.7
        assert req.half_swing == 8.8        # engine's ACTUAL swing, not None
        assert req.model_type == MODEL_TYPE_DEMPWOLF  # analysis model source wins
        assert req.ug2 == 270.0
        assert req.ul_tap == 0.43
        assert req.cathode_winding == 0.1
        assert req.amp_sweep is True
        # data provenance: ONLY the analyzed series, honestly labelled
        assert req.points == [overlay_pt]
        assert req.data_label == "EL84 saved L42"
        # analysis ran on the dempwolf source → verify THAT model, no refit
        assert req.model is stub_model
        # configured workdir and executable honored
        assert str(tmp_path) in created["workdir"]
        assert "verify_" in created["workdir"]
        assert created["exe"] == str(fake_exe)
        fake_worker.start.assert_called_once()
        assert not window.amp_control_panel.verify_btn.isEnabled()
        assert window.amp_control_panel.verify_cancel_btn.isEnabled()

    def test_explicit_fitter_forces_fresh_fit(self, window, monkeypatch,
                                              tmp_path):
        """Combo ≠ Auto: the chosen fitter runs a FRESH fit — the loaded
        model must NOT be smuggled in even when its type matches."""
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult

        class _StubModel:
            model_type = MODEL_TYPE_DEMPWOLF

        params = AmpParams(circuit=CIRCUIT_SE, ub=250.0, ra=5.0,
                           ug1_bias=-7.0, hd_method=HD_METHOD_DFT,
                           sources=[MODEL_TYPE_DEMPWOLF],
                           half_swing=5.0, ug2_filter=270.0)
        window.amplifier.result = AnalysisResult(
            per_source={MODEL_TYPE_DEMPWOLF: SourceResult(
                dist={"half_swing": 5.0, "thd": 2.0})},
            params=params)
        window.amp_engine.set_data(
            [{"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 0}],
            series_models={7: _StubModel()})
        window.plot_mgr.points = [
            {"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 0}]
        monkeypatch.setattr("lm19.ltspice_verify.ltspice_available",
                            lambda *a: True)
        window.app_config.ltspice_verify_dir = str(tmp_path)
        combo = window.amp_control_panel.verify_fitter_combo
        combo.setCurrentIndex(combo.findData(MODEL_TYPE_DEMPWOLF))

        created = {}

        def fake_ctor(request, workdir, ltspice_exe=None, parent=None):
            created["request"] = request
            return MagicMock()

        monkeypatch.setattr("app.workers.AmpVerifyWorker", fake_ctor)
        try:
            window.amplifier.verifier.start()
        finally:
            combo.setCurrentIndex(0)  # back to Auto for other tests
        req = created["request"]
        assert req.model_type == MODEL_TYPE_DEMPWOLF
        assert req.model is None        # explicit choice → fresh fit

    def test_fitter_combo_covers_all_fitters(self, window):
        """Source of truth: the combo mirrors the SPICE-export registry
        plus Auto (a new fitter must appear here automatically)."""
        from app.export_manager import SPICE_MODEL_CHOICES
        combo = window.amp_control_panel.verify_fitter_combo
        datas = [combo.itemData(i) for i in range(combo.count())]
        assert datas == [""] + [k for k, _ in SPICE_MODEL_CHOICES]
        assert combo.currentData() == ""   # Auto is the default

    def test_cancel_slot_stops_current_worker(self, window):
        worker = MagicMock()
        window.amplifier.verifier.worker = worker
        window.amplifier.verifier.cancel()
        worker.stop.assert_called_once()

    # ── engine side of the comparison table ──

    _PAIR_DIST = {"thd": 1.2, "hd2": 0.01, "hd3": 1.1, "half_swing": 8.0,
                  "pout_fund_mw": 7000.0, "pout_mw": 6500.0,
                  "ia_mean": 41.0, KEY_IA_MEAN_TUBE_B: 44.0,
                  "method": "pair_method"}
    _PAIR_SWEEP = [{"half_swing": 4.0, "thd": 0.6}]

    @staticmethod
    def _basis(source, method):
        """The heading of the engine's column: what the figures were
        computed on and by which method, in the words of the interface.
        """
        from app.amplifier_report import method_label
        from app.amplifier_tab import source_label
        from i18n_setup import t
        return t("report.Verify_col_engine", source=source_label(source),
                 method=method_label(method))

    def _pair_result(self, **param_overrides):
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
        return AnalysisResult(
            circuit=CIRCUIT_PP,
            per_source={SOURCE_MEASUREMENTS: SourceResult(
                sweep_amp=list(self._PAIR_SWEEP))},
            pp_dist=dict(self._PAIR_DIST),
            params=AmpParams(circuit=CIRCUIT_PP, **param_overrides))

    def test_push_pull_reference_is_the_distortion_of_the_pair(self, window):
        """A push-pull analysis keeps its distortion on the result, not
        per source: the table must not come out with an empty engine
        column."""
        window.amplifier.result = self._pair_result()
        ref = reference_figures(window.amplifier.result)
        assert ref.thd == 1.2 and ref.hd2 == 0.01 and ref.hd3 == 1.1
        assert ref.pout_fund_mw == 7000.0 and ref.pout_is_fund is True
        assert (ref.ia_mean, ref.ia_mean_tube_b) == (41.0, 44.0)
        assert ref.basis == self._basis(SOURCE_MEASUREMENTS,
                                           "pair_method")
        # in words: the code of the source is not in the heading
        assert SOURCE_MEASUREMENTS not in ref.basis
        assert ref.sweep_amp == self._PAIR_SWEEP

    def test_a_pair_computed_on_a_model_is_said_to_be(self, window):
        """The figures of a pair are kept under the key of the
        measurements whatever they were computed on; the heading names
        what the result says they were computed on."""
        result = self._pair_result()
        result.pp_source = MODEL_TYPE_DEMPWOLF
        window.amplifier.result = result
        ref = reference_figures(window.amplifier.result)
        assert ref.basis == self._basis(MODEL_TYPE_DEMPWOLF,
                                           "pair_method")
        assert ref.basis != self._basis(SOURCE_MEASUREMENTS,
                                           "pair_method")
        assert ref.thd == 1.2

    @pytest.mark.parametrize("windings", (
        {"ul_tap": 0.43}, {"cathode_winding": 0.1}))
    def test_numbers_that_include_the_windings_are_a_full_reference(
        self, window, windings,
    ):
        """Windings alone change nothing: the analysis that applied them
        is compared as it is, sweep included."""
        window.amplifier.result = self._pair_result(**windings)
        ref = reference_figures(window.amplifier.result)
        assert ref.basis == self._basis(SOURCE_MEASUREMENTS,
                                           "pair_method")
        assert ref.sweep_amp == self._PAIR_SWEEP

    def _reference_with_warning(self, window, code):
        result = self._pair_result(cathode_winding=0.1)
        result.per_source[SOURCE_MEASUREMENTS].warnings.append(
            {"code": code})
        window.amplifier.result = result
        return reference_figures(window.amplifier.result)

    def test_numbers_without_the_windings_are_labelled(self, window):
        """The simulation has the windings; an engine column that lacks
        them must say so, and its sweep is no reference. One case per
        code of the registry — a new way to drop the windings is covered
        the moment it is registered."""
        from i18n_setup import t
        from lm19.amp_engine import WINDINGS_DROPPED_WARNINGS
        assert WINDINGS_DROPPED_WARNINGS
        for code in sorted(WINDINGS_DROPPED_WARNINGS):
            ref = self._reference_with_warning(window, code)
            assert ref.basis == (
                self._basis(SOURCE_MEASUREMENTS, "pair_method") + ", "
                + t("plot.Wl_no_windings")), code
            assert ref.sweep_amp is None, code
            assert ref.thd == 1.2, code

    def test_other_warnings_do_not_label_the_reference(self, window):
        from lm19.amp_engine import (
            ENGINE_WARNING_CODES,
            WARN_SCREEN_RESISTOR_NEEDS_MODEL,
            WINDINGS_DROPPED_WARNINGS,
        )
        others = (ENGINE_WARNING_CODES - WINDINGS_DROPPED_WARNINGS
                  - {WARN_SCREEN_RESISTOR_NEEDS_MODEL})
        assert others
        for code in sorted(others):
            ref = self._reference_with_warning(window, code)
            assert ref.basis == self._basis(
                SOURCE_MEASUREMENTS, "pair_method"), code
            assert ref.sweep_amp == self._PAIR_SWEEP, code

    def test_numbers_without_the_screen_resistor_are_labelled(self, window):
        """Same for a screen resistor the engine could not compute: the
        simulation has it, the engine column says it has not."""
        from i18n_setup import t
        from lm19.amp_engine import WARN_SCREEN_RESISTOR_NEEDS_MODEL
        ref = self._reference_with_warning(
            window, WARN_SCREEN_RESISTOR_NEEDS_MODEL)
        assert ref.basis == (
            self._basis(SOURCE_MEASUREMENTS, "pair_method") + ", "
            + t("plot.Wl_no_screen_resistor"))
        assert ref.sweep_amp is None
        assert ref.thd == 1.2
        assert t("plot.Wl_no_screen_resistor") != t("plot.Wl_no_windings")

    def test_push_pull_without_distortion_has_no_reference(self, window):
        result = self._pair_result()
        result.pp_dist = None
        window.amplifier.result = result
        assert reference_figures(window.amplifier.result) is None

    def test_single_ended_reference_prefers_a_model_source(self, window):
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
        window.amplifier.result = AnalysisResult(
            circuit=CIRCUIT_SE,
            per_source={
                SOURCE_MEASUREMENTS: SourceResult(dist={"thd": 3.0}),
                MODEL_TYPE_DEMPWOLF: SourceResult(
                    dist={"thd": 2.0, "pout_mw": 900.0, "ia_mean": 41.5},
                    method_used=HD_METHOD_DFT),
            },
            params=AmpParams(circuit=CIRCUIT_SE))
        ref = reference_figures(window.amplifier.result)
        assert ref.thd == 2.0 and ref.ia_mean == 41.5
        assert ref.basis == self._basis(MODEL_TYPE_DEMPWOLF,
                                           HD_METHOD_DFT)
        # peak-based power only: the table says so
        assert ref.pout_fund_mw == 900.0 and ref.pout_is_fund is False

    def test_show_on_main_keeps_each_record_with_its_series(self, window):
        """The record of a measurement shown from Compare goes with ITS
        series; the record of the current scan is the scan's own and is
        not replaced by it."""
        meta = {"name": "loaded_run", "scan": {"ug2_mode": TOPOLOGY_PENTODE}}
        of_scan = {"name": "the scan"}
        window.records.scan = of_scan
        window._on_compare_show_main_plot(
            [{"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 3}],
            {3: "L1"}, {}, {}, {3: meta})
        assert window.plot_mgr.series_meta == {3: meta}
        assert window.records.scan is of_scan
        # another selection takes the records of the one before with it
        window._on_compare_show_main_plot(
            [{"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 4}],
            {4: "L2"}, {}, {}, None)
        assert window.plot_mgr.series_meta == {}
        assert window.records.scan is of_scan

    def test_show_on_main_keeps_the_scan_track_flag(self, window):
        """The overlay swap must not re-derive the scan's own grouping:
        the incoming dict knows nothing about sid 0."""
        window.plot_mgr.points = [
            {"ua": 100.0, "ug1": -1.0, "ia": 5.0, "ug2": 100.0,
             "series_id": 0}]
        window.plot_mgr.set_scan_ug2_track(True)
        window.ug2_sweep_radio.setChecked(True)   # next run armed as pentode
        window._on_compare_show_main_plot(
            [{"ua": 1.0, "ug1": -1.0, "ia": 1.0, "ug2": 250.0,
              "series_id": 1}],
            {1: "L1"}, {}, {1: False}, None)
        assert window.plot_mgr.series_ug2_track[0] is True
        assert window.plot_mgr.series.follows(0) is True
        assert window.plot_mgr.series_ug2_track[1] is False

    def test_show_on_main_drops_model_bookkeeping(self, window):
        """Model overlay points are dropped by the swap, so a stale
        series_models entry would render an incoming compare series as a
        dashed model curve driven by the wrong model."""
        window.plot_mgr.points = [
            {"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 1}]
        window.plot_mgr.series_models = {1: MagicMock()}
        window.plot_mgr.series_grids = {1: MagicMock()}
        window._on_compare_show_main_plot(
            [{"ua": 2.0, "ug1": -1.0, "ia": 2.0, "ug2": 250.0,
              "series_id": 1}],
            {1: "L1"}, {}, {1: False}, None)
        assert window.plot_mgr.series_models == {}
        assert window.plot_mgr.series_grids == {}
        assert [p["ua"] for p in window.plot_mgr.points] == [2.0]

    def test_the_figures_come_beside_the_stage_they_are_of(
            self, window, monkeypatch):
        """... with those of the analysis the check was started on."""
        from lm19.ltspice_verify import VerifyResult

        compared = []
        monkeypatch.setattr(
            "app.amp_report_pdf.build_verify_table_html",
            lambda vr, ref, **_look: compared.append((vr, ref.thd)) or "<b>verify-table</b>")
        monkeypatch.setattr(window.amplifier.stage, "identity", lambda: THE_STAGE)
        window.amplifier.verifier.check.start(THE_STAGE, self._pair_result())
        window.amplifier.result = AnalysisResult(params=AmpParams())
        window.amp_control_panel.set_verify_running(True)
        simulated = VerifyResult(runs=[a_run()])
        window.amplifier.verifier._on_done(simulated)
        assert compared == [(simulated, self._PAIR_DIST["thd"])]
        assert (window.amp_control_panel.verify_status_label.text()
                == "<b>verify-table</b>")
        assert window.amp_control_panel.verify_btn.isEnabled()


# ----------------------------------------------------------------------
# Scan-finished callback — measurement save flow without real worker
# ----------------------------------------------------------------------


class TestScanFinishedFlow:

    def test_on_opt_cancelled_resets_running_state(self, window):
        """The cancel slot must take the optimizer panel out of the running
        state and drop the worker — without it the UI stays stuck on Cancel."""
        section = window.amplifier.optimizer._section = MagicMock()
        opt = MagicMock()
        opt.cleanup.return_value = True
        window.amplifier.optimizer.worker = opt
        window.amplifier.optimizer._on_cancelled()
        section.set_running.assert_called_once_with(False)
        opt.cleanup.assert_called_once()
        assert window.amplifier.optimizer.worker is None

    def test_save_failure_warns_and_continues(self, window, monkeypatch):
        """A save_measurement OSError (disk full / permission) must surface
        the recovery dialog and NOT abort the slot — the in-memory compare
        entry still adds so the data is not lost from the session (the
        the dialog now offers Retry / Save As / Close)."""
        crit = MagicMock(return_value="close")
        monkeypatch.setattr("app.save_recovery._ask_recovery", crit)
        monkeypatch.setattr("app.main_window_scan.save_measurement",
                            MagicMock(side_effect=OSError("disk full")))
        window.compare_tab = MagicMock()
        window._update_quality_label = MagicMock()
        window.plot_mgr = MagicMock()
        window._scan_summary = None
        measurement = {"tube_type": "EL84", "lamp_id": "L1",
                       "timestamp": "2026-06-21T00:00:00", "name": "n",
                       "points": [], "srk": None}
        assert window._save_and_display_measurement(measurement, []) is False
        crit.assert_called_once()                       # user warned
        window.compare_tab.add_entry.assert_called_once()  # flow continued

    @pytest.mark.parametrize("refused", [True, False])
    def test_what_the_disk_has_refused_is_not_said_to_be_saved(self, window, monkeypatch, refused):
        """After a scan nothing was said of it, and by hand "Measurement
        saved" - over the button that had just kept it in memory alone."""
        monkeypatch.setattr("app.save_recovery._ask_recovery", MagicMock(return_value="close"))
        monkeypatch.setattr("app.main_window_scan.save_measurement", MagicMock(
            side_effect=OSError("disk full") if refused else None, return_value="there.json"))
        told = []
        monkeypatch.setattr(QMessageBox, "information", lambda _parent, _title, text, *_a: told.append(text))
        window._scan_summary = {"curves": [], "total_points": 5, "duration_s": 60.0}
        window._save_and_display_measurement({"tube_type": "EL84", "lamp_id": "L1", "timestamp": "2026-06-21T00:00:00",
                                              "name": "n", "points": [], "srk": None}, [])
        assert (t("msg.Not_saved") in told[0]) is refused
        assert t("msg.Scan_summary_short", count=5, duration="1:00") in told[0]
        window.srk.srk_results = [{"s": 5.0, "r": 8.0, "k": 40.0, "points": []}]
        window.by_hand.save([])
        assert told[1:] == [warned(t("msg.Not_saved")) if refused else t("msg.Saved_srk")]

    def test_on_scan_finished_with_empty_points_resets_state(self, window):
        """The run button is back; the stop button is never away."""
        window.run_btn.setEnabled(False)
        window.scan_in_progress = True
        # Mock connection manager to avoid serial calls
        window.conn_mgr = MagicMock()
        window._reset_outputs_after_scan = MagicMock()
        window._on_scan_finished([])
        assert window.run_btn.isEnabled() and window.stop_btn.isEnabled()
        assert not window.scan_in_progress
        window._reset_outputs_after_scan.assert_called_once()

    def test_on_scan_finished_preserves_compare_overlay(self, window):
        """Existing series_id != 0 points must survive a new scan."""
        # Seed plot_mgr with an overlay
        window.plot_mgr.points = [
            {"ua": 100.0, "ug1": -1.0, "ia": 5.0, "ug2": 250.0,
             "series_id": 1},
        ]
        new_scan = [
            {"ua": 100.0, "ug1": -1.0, "ia": 5.0, "ug2": 250.0},
            {"ua": 150.0, "ug1": -1.0, "ia": 6.0, "ug2": 250.0},
        ]
        # Stub out SRK side-effects so we focus on plot_mgr update
        window.srk_measure_separately = MagicMock()
        window.srk_measure_separately.isChecked.return_value = False
        window.srk = MagicMock()
        # scan_ctrl is a property → replace whole controller with mock
        mock_ctrl = MagicMock()
        mock_ctrl.scan_start_time = None
        # a scan that ran to its end: a stopped one also zeroes the outputs
        mock_ctrl.scan_was_stopped = False
        window.scan_ctrl = mock_ctrl
        window._reset_outputs_after_scan = MagicMock()
        window._on_scan_finished(new_scan)
        assert not window._reset_outputs_after_scan.called
        # Two new points (series_id=0) + one preserved overlay (series_id=1)
        assert sorted(p["series_id"] for p in window.plot_mgr.points) == [0, 0, 1]

    def test_stop_scan_does_not_reset_outputs_immediately(self, window):
        """_stop_scan must not zero outputs while the worker may still be live —
        a verify-retry could re-assert HV after an immediate reset. The reset is
        deferred to _on_scan_finished."""
        window._reset_outputs_after_scan = MagicMock()
        mock_ctrl = MagicMock()
        window.scan_ctrl = mock_ctrl
        window._stop_scan()
        assert not window._reset_outputs_after_scan.called
        mock_ctrl.stop_scan.assert_called_once()

    def test_on_scan_finished_resets_outputs_when_user_stopped(self, window):
        """A user-stopped scan (scan_was_stopped) zeroes outputs on finish, even
        with partial points present."""
        window._reset_outputs_after_scan = MagicMock()
        window.srk_measure_separately = MagicMock()
        window.srk_measure_separately.isChecked.return_value = False
        window.srk = MagicMock()
        mock_ctrl = MagicMock()
        mock_ctrl.scan_start_time = None
        mock_ctrl.scan_was_stopped = True
        window.scan_ctrl = mock_ctrl
        window._on_scan_finished(
            [{"ua": 100.0, "ug1": -2.0, "ia": 1.0, "ug2": 0.0, "series_id": 0}]
        )
        assert window._reset_outputs_after_scan.called

    def test_emergency_zero_outputs_drives_safe_sequence(self, window):
        """Emergency zero writes the safe shutdown sequence synchronously:
        Ug2/Ua/Uh/Ih to 0 and Ug1 to the cutoff bias — NOT 0, which would open
        the tube fully."""
        from lm19.protocol import encode_ug1
        client = window.conn_mgr._client = HoldsWhatItIsTold()
        window._emergency_zero_outputs(confirm=False)
        calls = client.writes
        names = [n for n, _ in calls]
        assert names == ["Ug2", "Ug1", "Ua", "Uh", "Ih"]
        values = dict(calls)
        assert values["Ug2"] == 0 and values["Ua"] == 0
        assert values["Uh"] == 0 and values["Ih"] == 0
        assert values["Ug1"] == encode_ug1(window.app_config.ug1_after_stop)
        assert values["Ug1"] != 0

    def test_closeevent_safe_zeros_hv_keeps_heater(self, window):
        """Closing the window synchronously zeroes the HV outputs
        (Ug2/Ug1-cutoff/Ua) while the port is still open — otherwise the
        firmware holds the last setpoints and the tube stays energized after
        the GUI closes. The heater is intentionally kept."""
        from PySide6.QtGui import QCloseEvent
        from lm19.protocol import encode_ug1
        client = window.conn_mgr._client = HoldsWhatItIsTold()
        window.closeEvent(QCloseEvent())
        calls = client.writes
        names = [n for n, _ in calls]
        # HV driven to safe state...
        assert "Ug2" in names and "Ug1" in names and "Ua" in names
        values = dict(calls)
        assert values["Ug2"] == 0 and values["Ua"] == 0
        assert values["Ug1"] == encode_ug1(window.app_config.ug1_after_stop)
        assert values["Ug1"] != 0          # cutoff bias, not fully-open
        # ...heater left untouched (heater cycling stresses the tube).
        assert "Uh" not in names and "Ih" not in names

    def test_emergency_stop_zeros_synchronously_not_async(self, window):
        """_on_reset_all_clicked locks, flags workers to stop, and zeroes
        outputs synchronously — not by the reset a run ends with."""
        client = MagicMock()
        client.is_open.return_value = True
        window.conn_mgr._client = client
        window._reset_outputs_after_scan = MagicMock()  # async path must be unused
        # mirrors the real interface: [] = all channels zeroed OK
        window._emergency_zero_outputs = MagicMock(return_value=[])
        window.scan_ctrl = MagicMock()
        window.srk = MagicMock()
        window.srk.worker = None
        test = window.health_tab.run.worker = MagicMock(**{"isRunning.return_value": True})
        window._on_reset_all_clicked()
        assert window._emergency_lock is True
        window._emergency_zero_outputs.assert_called_once()
        window._reset_outputs_after_scan.assert_not_called()
        window.scan_ctrl.stop_scan.assert_called_once()
        # (a Health test gives its tube the heater back when nobody has said so)
        test.stop.assert_called_once_with(heater_goes_off=True)
        window.health_tab.run.worker = None


# ----------------------------------------------------------------------
# Connection / port wiring
# ----------------------------------------------------------------------


class TestConnectionWiring:

    _NO_SUCH_PORT = "COM255"

    def test_a_port_that_does_not_open_is_said(self, window, monkeypatch):
        """The error of the port is shown as it came."""
        from serial import SerialException
        shown = []
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(
            lambda parent, title, text, *a: shown.append(text)))

        def refuse(port):
            raise SerialException(f"could not open port '{port}'")

        monkeypatch.setattr(window.conn_mgr, "connect_port", refuse)
        window.port_combo.addItem(self._NO_SUCH_PORT)
        window.port_combo.setCurrentText(self._NO_SUCH_PORT)
        window._toggle_connection()
        assert shown == [t("msg.Port_does_not_open", port=self._NO_SUCH_PORT,
                           error=f"could not open port '{self._NO_SUCH_PORT}'")]

    @pytest.mark.parametrize("update", ["poll", "scan point"])
    def test_the_power_readings_are_judged_by_the_limits_of_the_scan(
            self, window, update):
        """Pa and Pg2 on the live panels are coloured against the limits a
        scan is held to, whichever of the two updates feeds them: 10 W on the
        anode is past 9 W + 10 %, 1 W on the screen over its 0.9 W and
        within + 20 %. A poll feeds the panels of Measure and of Manual."""
        from dataclasses import replace
        from app.live_panel import _PA_OVER, _PA_WARN
        from lm19.constants import IA_RANGE_200MA
        from lm19.protocol import encode_ih, encode_ug1, encode_uh
        name = window.lamp_combo.currentText()
        window.lamps[:] = [replace(lamp, pa_max=9.0, pig2_max=0.9)
                           if lamp.tube_type == name else lamp
                           for lamp in window.lamps]
        window.pa_max_input.setValue(25.0)      # draws, and judges nothing
        window.pa_over_pct.setValue(10.0)
        window.pig2_over_pct.setValue(20.0)
        if update == "poll":
            # what the poller hands over: the words of the protocol
            window._update_live_params({
                "ua": 250, "ug1": encode_ug1(-7.0), "ug2": 250,
                "uh": encode_uh(6.3), "ih": encode_ih(0.76), "ia": 4000,
                "ia_range": IA_RANGE_200MA, "ig2": 400, "an": 1, "er": 0})
            panels = [window.live_panel, window.manual_tab.live_panel]
        else:
            window._update_live_from_point({
                "ua": 250.0, "ug1": -7.0, "ug2": 250.0, "ia": 40.0,
                "ig2": 4.0, "uh": 6.3, "ih": 0.76})
            panels = [window.live_panel]
        for panel in panels:
            assert (panel.lbl_pa.styleSheet(), panel.lbl_pg2.styleSheet()) == (
                _PA_OVER, _PA_WARN)

    def test_refresh_ports_populates_combo(self, window, monkeypatch):
        """In the window as it is built, and after "Refresh": every real port
        plus the built-in simulated instrument, which is offered once and last
        so a real port stays the default."""
        def offered():
            return [window.port_combo.itemText(i) for i in range(window.port_combo.count())]

        assert offered() == [*PORT_NAMES, SIMULATED_PORT]
        monkeypatch.setattr(
            "app.main_window.list_ports.comports",
            lambda: [_Port("COM7"), _Port("COM8"), _Port("COM9")],
        )
        window._refresh_ports()
        assert offered() == ["COM7", "COM8", "COM9", SIMULATED_PORT]

    def test_disconnect_while_busy_asks_and_continue_keeps_the_port(self, window, monkeypatch):
        """While a worker owns the hardware the disconnect goes through the
        three-way dialog; "continue" leaves everything as it is (the other
        two outcomes are pinned in test_disconnect_while_busy.py)."""
        from app.main_window_connection import DISCONNECT_CONTINUE
        asked = []
        monkeypatch.setattr(window, "_ask_disconnect_while_busy",
                            lambda busy: (asked.append(busy), DISCONNECT_CONTINUE)[1])
        mock_cm = MagicMock()
        mock_cm.is_connected = True
        window.conn_mgr = mock_cm
        window.scan_ctrl.scan_in_progress = True  # arbiter → "scan"
        try:
            window._toggle_connection()
            mock_cm.disconnect.assert_not_called()
            assert asked == ["scan"]
        finally:
            window.scan_ctrl.scan_in_progress = False

    def test_disconnect_allowed_when_idle(self, window):
        mock_cm = MagicMock(is_connected=True, client=HoldsWhatItIsTold())
        window.conn_mgr = mock_cm
        window._toggle_connection()
        mock_cm.disconnect.assert_called_once()


# ----------------------------------------------------------------------
# Quality label update — wiring, not value precision
# ----------------------------------------------------------------------


class TestQualityLabel:

    def test_no_points_clear_the_verdict(self, window):
        lamp = find_lamp(window.lamps, window.lamp_combo.itemText(0))
        window.quality_label.setText("a verdict of the last scan")
        window._update_quality_label([], lamp, srk=None)
        assert window.quality_label.text() == ""


# ----------------------------------------------------------------------
# Menu wiring
# ----------------------------------------------------------------------
#
# MainWindow is composed from several mixins, so menu-action → slot
# connections made in ``_build_menu`` can silently break if a slot
# moves between mixins without the corresponding ``connect`` update.
# These tests find every action by its text and check that (a) it
# exists, (b) triggering it calls its slot on the window (or on the
# controller that owns it, e.g. ``import_ctrl``).


def _menu_texts(menubar) -> List[str]:
    """The titles of the menus of the bar and the texts of their items."""
    texts = []
    for top_act in menubar.actions():
        texts.append(top_act.text())
        menu = top_act.menu()
        if menu is None:
            continue
        for act in menu.actions():
            if act.isSeparator():
                continue
            texts.append(act.text())
            sub = act.menu()
            if sub is not None:
                texts.extend(leaf.text() for leaf in sub.actions()
                             if not leaf.isSeparator())
    return texts


class TestMenuWiring:
    """Each menu action calls its slot: the slot is replaced on its class
    before the window is built (the menu binds the method then), the
    action is triggered, and the stand-in must be the one called. A
    ``connect`` left on a slot that moved fails here."""

    @staticmethod
    def _armed(monkeypatch, owner: type, slot: str) -> dict:
        """A stand-in for *slot* that lets calls through until armed:
        building the window calls some of them (loading the lamps)."""
        state = {"armed": False, "calls": 0}
        real = getattr(owner, slot)

        def stand_in(self, *args, **kwargs):
            if not state["armed"]:
                return real(self, *args, **kwargs)
            state["calls"] += 1
            return None

        monkeypatch.setattr(owner, slot, stand_in)
        return state

    @pytest.mark.parametrize("key, owner, slot", [
        ("msg.Export_PDF", ExportOfThePlots, "pdf"),
        ("msg.Spice_export", ExportOfThePlots, "spice"),
        ("csv.Export_CSV", ExportOfThePlots, "csv"),
        ("menu.Export_uTracer", ExportOfThePlots, "utd"),
        ("menu.Import_uTracer", ImportController, "import_utracer"),
        ("menu.Import_CSV", ImportController, "import_csv"),
        ("menu.Import_CurveTraceData", ImportController, "import_curvetracedata"),
        ("menu.Import_eTracer", ImportController, "import_etracer"),
        ("msg.Op_calculator", MainWindow, "_show_op_calculator"),
        ("menu.Load_scan_settings", ScanSettingsFile, "load"),
        ("menu.Save_scan_settings", ScanSettingsFile, "save"),
        ("menu.Reload_lamp_config", MainWindow, "_load_lamps"),
    ])
    def test_the_action_calls_its_slot(self, qapp, monkeypatch, key: str,
                                       owner: type, slot: str) -> None:
        from i18n_setup import t
        state = self._armed(monkeypatch, owner, slot)
        with main_window() as window:
            state["armed"] = True
            found = trigger_menu_action(window.menuBar(), t(key))
            state["armed"] = False
            assert found, f"the menu has no action {key!r}"
            assert state["calls"] == 1, f"{key!r} does not call {slot}"

    def test_no_two_items_of_the_menus_read_alike(self, qapp):
        """Every title and item of the menu bar reads differently from the
        others in every locale (an export and an import of one format
        shared a text). The texts are the keys the builder of the menus
        names, and they are the whole menu of a built window."""
        import ast
        from i18n_setup import t
        from tests import _source_cache
        builder = next(
            node for node in ast.walk(
                _source_cache.tree("app/main_window_builders.py"))
            if isinstance(node, ast.FunctionDef)
            and node.name == "_build_menu")
        adds = [node for node in ast.walk(builder)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("addAction", "addMenu")]
        keys = [call.args[0].args[0].value for call in adds
                if call.args and isinstance(call.args[0], ast.Call)
                and getattr(call.args[0].func, "id", None) == "t"]
        assert len(keys) == len(adds), "an item is not named by a text key"
        with main_window() as window:
            shown = _menu_texts(window.menuBar())
        assert sorted(shown) == sorted(t(key) for key in keys), (
            "the menu holds items the builder does not name")
        for loc in available_locales():
            data = json.loads((_source_cache.PROGRAM / "locales"
                               / f"{loc}.json").read_text(encoding="utf-8"))
            texts = [data[key.split(".", 1)[0]][key.split(".", 1)[1]]
                     for key in keys]
            alike = sorted({text for text in texts if texts.count(text) > 1})
            assert not alike, f"{loc}: menu items read alike: {alike}"


# ----------------------------------------------------------------------
# Error callback paths
# ----------------------------------------------------------------------
#
# ``_on_scan_failed`` and friends touch many collaborators
# (``scan_progress_bar``, ``plot_mgr.renderer``, ``srk``, ``conn_mgr``);
# a missing attribute access there would pass type-checks but explode
# on the rig. These tests stub ``QMessageBox`` and side-effect
# collaborators and exercise the full slot body so any broken access
# raises immediately.


class TestErrorCallbacks:

    def test_on_check_com_fail_updates_status_and_led(self, window):
        from app.ui_theme import COLOR_ORANGE, connection_led_stylesheet
        from i18n_setup import t
        window._on_check_com_fail("Timeout reading Ua")
        assert window.status_label.text() == t("conn.Invalid",
                                                message="Timeout reading Ua")
        assert window.conn_led.styleSheet() == connection_led_stylesheet(COLOR_ORANGE)

    def test_on_live_params_error_updates_status(self, window):
        window.status_label.setText("")
        window._on_live_params_error("COM disconnected")
        assert window.status_label.text() != ""

    def test_on_scan_failed_no_partial_points(self, window, monkeypatch):
        """Empty scan + error → critical dialog shown, controls reset."""
        from PySide6.QtWidgets import QMessageBox
        # Stub the critical dialog to avoid blocking the test
        monkeypatch.setattr(QMessageBox, 'critical',
                            lambda *args, **kwargs: QMessageBox.Ok)
        window.plot_mgr.points = []
        window.run_btn.setEnabled(False)
        window.scan_in_progress = True
        window.conn_mgr = MagicMock()
        window._reset_outputs_after_scan = MagicMock()
        window._on_scan_failed("Bad reading")
        assert window.run_btn.isEnabled() and window.stop_btn.isEnabled()
        assert not window.scan_in_progress
        window._reset_outputs_after_scan.assert_called_once()

    def test_on_scan_failed_partial_points_offers_save(self, window,
                                                       monkeypatch):
        """Non-empty partial scan → Yes/No dialog, Yes path delegates to srk."""
        from PySide6.QtWidgets import QMessageBox
        # Force user to click Yes
        monkeypatch.setattr(QMessageBox, 'question',
                            lambda *args, **kwargs: QMessageBox.Yes)
        # no port is open here: the window says the outputs are not reset
        monkeypatch.setattr(QMessageBox, 'critical',
                            lambda *args, **kwargs: QMessageBox.Ok)
        window.plot_mgr.points = [
            {"ua": 100.0, "ug1": -1.0, "ia": 5.0, "ug2": 250.0,
             "series_id": 0},
        ]
        window.scan_ctrl.points_of_the_run = window.plot_mgr.points
        window.scan_in_progress = True
        mock_srk = MagicMock()
        window.srk = mock_srk
        # Minimal valid metadata: the save path looks up the SRK reference
        # lamp by the recorded tube type (TestSavedMetadataDescribesTheRun
        # pins where that value comes from).
        window.run_labels._record_now = MagicMock(
            return_value={"tube_type": window.lamp_combo.currentText(),
                          "scan": {"ug2_mode": TOPOLOGY_PENTODE}})
        window._zone_dict = MagicMock(return_value={})
        window._on_scan_failed("Aborted by limit")
        # SRK compute path must have been invoked with the partial points
        assert mock_srk.compute_from_scan.called

    @staticmethod
    def _asks(window, monkeypatch, question, button=None):
        """The box of a question, and what the scan is answered."""
        boxes = []
        monkeypatch.setattr(QMessageBox, "exec", lambda self: boxes.append({
            "title": self.windowTitle(), "text": self.text(), "info": self.informativeText(),
            "buttons": [b.text() for b in self.buttons()], "default": self.defaultButton().text(),
            "escape": self.escapeButton().text()}))
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: next(
            (b for b in self.buttons() if button and b.text() == t(button)), None))
        window.scan_ctrl = MagicMock(points_of_the_run=[{"ua": 1.0, "ug1": -1.0, "ia": 1.0}] * 2)
        window.plot_mgr.points = [{"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 3}]
        window._on_scan_comm_error(question)
        box, = boxes
        (decision,), _ = window.scan_ctrl.respond_comm_error.call_args
        window.plot_mgr.points = []
        return box, decision

    @pytest.mark.parametrize("button, decision", [
        ("msg.Scan_go_on", COMM_RETRY), ("msg.Scan_end_here", COMM_ABORT),
        (None, COMM_ABORT),             # closed without a button
    ])
    @pytest.mark.parametrize("about", [ASKS_ABOUT_A_TRIP, ASKS_ABOUT_THE_LINK])
    def test_on_scan_comm_error_forwards_decision(self, window, monkeypatch,
                                                  button, decision, about):
        """The answer of the dialog is the one the scan runs on by."""
        box, answered = self._asks(window, monkeypatch, ScanQuestion(about, TimeoutError("no answer")), button)
        assert answered == decision
        assert sorted(box["buttons"]) == sorted([t("msg.Scan_go_on"), t("msg.Scan_end_here")])
        assert box["default"] == t("msg.Scan_go_on")
        assert box["escape"] == t("msg.Scan_end_here")      # (nothing goes on unasked)

    @pytest.mark.parametrize("off", [True, False])
    def test_a_question_says_what_happened_and_what_stands_on_the_tube(
            self, window, monkeypatch, off):
        """A trip was headed "communication error", and promised to skip a
        point where the run could only end."""
        window._say_the_readings_are_old = old = MagicMock()
        box, _ = self._asks(window, monkeypatch, ScanQuestion(
            ASKS_ABOUT_A_TRIP, ProtectionError("Hardware protection: OC:Ia", 2), outputs_off=off))
        assert box["title"] == t("msg.Scan_trip_title")
        assert t("live.err_overia") in box["text"]
        assert t("cal.Wiz_clear_the_error") in box["info"]
        assert t("msg.Scan_goes_on_from_the_next", count=2) in box["info"]
        assert (t("msg.Scan_tube_is_off") in box["text"]) is off
        assert (t("msg.Scan_tube_may_be_on") in box["text"]) is not off
        old.assert_not_called()                     # the tester does answer
        box, _ = self._asks(window, monkeypatch, ScanQuestion(
            ASKS_ABOUT_THE_LINK, TimeoutError("the port has gone"), outputs_off=off))
        assert box["title"] == t("msg.Scan_link_lost_title")
        assert "the port has gone" in box["text"]
        assert t("msg.Scan_look_at_the_cable") in box["info"]
        assert (t("msg.Scan_tube_is_off") in box["text"]) is off
        old.assert_called_once_with("live.No_answer_tag")

    def test_the_bar_counts_the_warm_up_of_a_heater_that_was_off(self, window):
        """A scan that stands still for a minute says what it waits for."""
        window._on_point({"event": SCAN_EVENT_HEATER_RESTORING, "uh": 3.1, "ih": 0.0})
        assert window.scan_progress_bar.format() == t("msg.Heater_restoring")
        window._on_point({"event": SCAN_EVENT_HEATER_RESTORING, "remaining_s": 11.2})
        assert window.scan_progress_bar.format() == t("msg.Heater_warms_the_tube", remaining=12)

    def test_the_bar_has_room_for_that_in_every_language(self, window):
        """It is as narrow as the buttons beside it leave it: a sentence of
        why the scan stands still was cut on both sides."""
        bar = window.scan_progress_bar
        for locale in available_locales():
            said = translator_for(locale)
            for text in (said("msg.Heater_warms_the_tube", remaining=59),
                         said("action.Scan_size", points=2387, minutes=117),
                         said("action.Scan_size_refined", points=2387, minutes=117)):
                assert 0 < bar.fontMetrics().horizontalAdvance(text) <= bar.minimumWidth(), (locale, text)

    def test_a_trip_whose_error_has_gone_is_told_as_what_it_is(self, window, monkeypatch):
        box, _ = self._asks(window, monkeypatch, ScanQuestion(
            ASKS_ABOUT_A_TRIP, ProtectionError("the output went to zero", 0)))
        assert t("msg.Taken_off_by_the_tester") in box["text"]


# ----------------------------------------------------------------------
# State transitions
# ----------------------------------------------------------------------
#
# ``scan_in_progress`` and ``preheat_done`` are properties that
# delegate to ``scan_ctrl``. Because the property and the methods that
# read/write it may live on different mixins, these tests guarantee
# the round-trip still works through the composed MainWindow.


class TestStateTransitions:

    @pytest.mark.parametrize("flag", ["scan_in_progress", "preheat_done"])
    def test_the_flag_of_the_window_is_the_flag_of_the_scan(self, window, flag):
        """The window writes the flag the arbiter reads: the controller's."""
        for value in (True, False):
            setattr(window, flag, value)
            assert getattr(window.scan_ctrl, flag) is value
        setattr(window.scan_ctrl, flag, True)
        try:
            assert getattr(window, flag) is True
        finally:
            setattr(window.scan_ctrl, flag, False)

    def test_a_lock_of_the_writes_holds_what_starts_a_run_and_never_what_ends_one(self, window):
        starts = (window.run_btn, window.preheat_start_btn, window.measure_srk_btn)
        window._set_write_controls_locked(True)
        assert not any(button.isEnabled() for button in starts)
        assert window.stop_btn.isEnabled() and window.preheat_stop_btn.isEnabled()
        window._set_write_controls_locked(False)
        assert all(button.isEnabled() for button in starts)


# ----------------------------------------------------------------------
# Preheat lifecycle
# ----------------------------------------------------------------------


class TestPreheatLifecycle:

    def test_on_preheat_finished_sets_done_flag(self, window):
        """Successful preheat completion flips ``preheat_done`` to True, and
        the status, which stood at "not started", says the tube is warm."""
        window.preheat_done = False
        window.conn_mgr = MagicMock()
        window.heater_row.read = MagicMock()
        assert window.heater_row.state == t("heat.Not_started")
        window._on_preheat_finished()
        assert window.preheat_done is True
        assert window.heater_row.state == t("heat.Warmup_ready")

    def test_stop_preheat_resets_outputs(self, window):
        """Stopping preheat triggers ``_reset_outputs_after_scan`` + status."""
        mock_ctrl = MagicMock(is_scanning=False, is_resetting=False)
        window.scan_ctrl = mock_ctrl
        window.conn_mgr = MagicMock()
        window._reset_outputs_after_scan = MagicMock()
        window._stop_preheat()
        assert mock_ctrl.stop_preheat.called
        assert window._reset_outputs_after_scan.called
        assert window.preheat_start_btn.isEnabled()

    def test_start_preheat_blocked_when_hw_busy(self, window, monkeypatch):
        """Preheat is a hardware-owning start path — the ownership arbiter must
        block it while scan/health/SRK run (it writes Uh/Ih concurrently)."""
        from PySide6.QtWidgets import QMessageBox
        monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **kw: None)
        client = MagicMock()
        client.is_open.return_value = True
        window.conn_mgr._client = client
        window.preheat_enabled.setChecked(True)
        if window.lamp_combo.count() == 0:
            pytest.fail("no lamps")
        window.lamp_combo.setCurrentIndex(0)
        spy = MagicMock()
        window.scan_ctrl.start_preheat = spy
        window.scan_ctrl.scan_in_progress = True  # arbiter → "scan"
        try:
            window._start_preheat()
            spy.assert_not_called()
        finally:
            window.scan_ctrl.scan_in_progress = False

    def test_start_preheat_allowed_when_idle(self, window):
        """When nothing else owns the hardware, preheat proceeds."""
        client = MagicMock()
        client.is_open.return_value = True
        window.conn_mgr._client = client
        window.preheat_enabled.setChecked(True)
        if window.lamp_combo.count() == 0:
            pytest.fail("no lamps")
        window.lamp_combo.setCurrentIndex(0)
        spy = MagicMock()
        window.scan_ctrl.start_preheat = spy
        window._start_preheat()
        spy.assert_called_once()

    def test_preheat_progress_ignored_after_worker_drained(self, window):
        """A stale progress event delivered after the preheat worker was
        drained (preheat_worker is None) must NOT flip the status away from
        whatever Stop set — guards the reset_outputs drain fix."""
        mock_ctrl = MagicMock()
        mock_ctrl.preheat_worker = None
        window.scan_ctrl = mock_ctrl
        window.heater_row.says("Stopped")
        window._on_preheat_progress(6.3, 0.5, 10)
        assert window.heater_row.state == "Stopped"


# ----------------------------------------------------------------------
# closeEvent — in-memory compute workers must be drained
# ----------------------------------------------------------------------
#
# OptimizeWorker is a QThread child of the window with no serial client.
# If an optimization is still running at close, a live QThread freed by GC
# calls qFatal and aborts the process. These integration tests use a REAL
# MainWindow (so super().closeEvent and the helper wiring are exercised —
# a mock self breaks super()).


class TestCloseEventWorkerShutdown:

    def test_close_event_cleans_up_running_opt_worker(self, window):
        from PySide6.QtGui import QCloseEvent
        opt = MagicMock()
        opt.cleanup.return_value = True
        window.amplifier.optimizer.worker = opt
        window.closeEvent(QCloseEvent())
        opt.cleanup.assert_called_once()
        assert window.amplifier.optimizer.worker is None

    def test_close_event_keeps_opt_worker_ref_when_not_drained(self, window):
        """cleanup()==False → reference retained; a live QThread freed by GC
        aborts the process."""
        from PySide6.QtGui import QCloseEvent
        opt = MagicMock()
        opt.cleanup.return_value = False
        window.amplifier.optimizer.worker = opt
        window.closeEvent(QCloseEvent())
        assert window.amplifier.optimizer.worker is opt

    def test_close_event_without_opt_worker_does_not_raise(self, window):
        """closeEvent before any optimization (no worker yet) must
        not AttributeError."""
        from PySide6.QtGui import QCloseEvent
        # Ensure the lazy attribute is absent / None
        window.amplifier.optimizer.worker = None
        event = QCloseEvent()
        window.closeEvent(event)
        assert event.isAccepted()
        assert window.amplifier.optimizer.worker is None


# ----------------------------------------------------------------------
# Pentode Ug2 dialog — UI flow
# ----------------------------------------------------------------------
#
# When ``amp_engine.analyze`` returns ``error="needs_ug2"`` (pentode model
# selected but measurements lack a valid screen voltage), MainWindow must:
#   1. Plumb ``lamp.ug2`` from the currently selected lamp into
#      ``params.lamp_ug2_default`` BEFORE calling analyze (so suggested
#      defaults to the per-tube nominal, not the global DEFAULT_UG2_V).
#   2. Ask for the voltage (``ask_number``), pre-filled with ``suggested_ug2``.
#   3. On confirm: set ``params.ug2_filter`` and re-analyze.
#   4. On cancel: show "cancelled" message — no garbage analysis.


class _NeedsUg2EngineStub:
    """Stand-in engine that returns needs_ug2 once, then succeeds.

    Tracks calls so the test can verify retry happened with the
    user-supplied ug2_filter.
    """

    def __init__(self, suggested):
        self._suggested = suggested
        self.has_data = True
        self.calls = []  # list of params seen by analyze()
        # the points of the series, whose screen levels the mode line of
        # the optimizer names: none here
        self._all_points = []

    def has_screen(self, params):
        return True

    has_its_own_screen = has_screen

    def screen_is_tied(self, params):
        return False

    def screen_of_the_stage(self, params, asked):
        # points that read no screen stand at the voltage given
        return asked

    def models_for_series(self, series_id):
        return {}

    def ticked_model(self, params):
        # no model fitted: the tools run on the measured curves
        return None

    def analyze(self, params):
        self.calls.append(params)
        from lm19.amp_engine import AnalysisResult
        if len(self.calls) == 1:
            return AnalysisResult(
                error=VIEW_ERR_NEEDS_UG2,
                circuit=params.circuit,
                params=params,
                suggested_ug2=self._suggested,
            )
        return AnalysisResult(circuit=params.circuit, params=params)


class _AsksUntilGivenStub(_NeedsUg2EngineStub):
    """Stand-in engine that asks for the screen voltage whenever the
    stage comes without one — as the engine does for points that read
    none."""

    def analyze(self, params):
        self.calls.append(params)
        from lm19.amp_engine import VIEW_ERR_NEEDS_UG2, AnalysisResult
        if params.ug2_filter is None:
            return AnalysisResult(
                error=VIEW_ERR_NEEDS_UG2,
                circuit=params.circuit,
                params=params,
                suggested_ug2=self._suggested,
            )
        return AnalysisResult(circuit=params.circuit, params=params)


class TestNeedsUg2DialogFlow:
    """End-to-end: engine signals needs_ug2 → UI dialog → retry."""

    def test_the_voltage_given_is_asked_once_for_the_data(
            self, window, monkeypatch):
        """The voltage given stays the stage's while the data stay: the
        next update of the panel does not ask again."""
        lamp = self._select_pentode_lamp(window)
        stub = _AsksUntilGivenStub(suggested=lamp.ug2)
        window.amplifier.stage.engine = stub
        given = 300.0
        asked = []

        def get_double(*args, **kwargs):
            asked.append(args)
            return (given, True)

        monkeypatch.setattr("app.amplifier_controller.ask_number", get_double)
        shown = []
        monkeypatch.setattr(window.amp_control_panel, "set_ug2_display",
                            shown.append)
        rendered = []
        render = window.amplifier_tab.render
        monkeypatch.setattr(window.amplifier_tab, "render",
                            lambda result: rendered.append(result) or render(result))
        window.amplifier.update()
        # the report of the amplifier takes the result the panel shows
        assert rendered and window.amplifier.result is rendered[-1]
        window.amplifier.update()
        assert len(rendered) == 2 and window.amplifier.result is rendered[-1]
        assert len(asked) == 1
        assert stub.calls[-1].ug2_filter == given
        # and the panel shows the voltage its figures are computed at
        assert shown[-1] == given

    def _select_pentode_lamp(self, window):
        from lm19.config import find_lamp
        for i in range(window.lamp_combo.count()):
            name = window.lamp_combo.itemText(i)
            lamp = find_lamp(window.lamps, name)
            if lamp and not lamp.is_triode and lamp.ug2 > 0:
                window.lamp_combo.setCurrentIndex(i)
                return lamp
        pytest.fail("No pentode lamp in lamps.json")

    def test_dialog_appears_with_lamp_ug2_pre_filled(self, window,
                                                      monkeypatch):
        """When engine returns needs_ug2, dialog shows with lamp.ug2 prefilled."""
        lamp = self._select_pentode_lamp(window)
        stub = _NeedsUg2EngineStub(suggested=lamp.ug2)
        window.amplifier.stage.engine = stub

        captured = {}

        def fake_ask_number(parent, title, label, value, mn, mx, decimals):
            captured["title"] = title
            captured["label"] = label
            captured["value"] = value
            captured["min"] = mn
            captured["max"] = mx
            return (lamp.ug2, True)

        monkeypatch.setattr("app.amplifier_controller.ask_number", fake_ask_number)

        window.amplifier.update()
        assert captured.get("value") == lamp.ug2, \
            f"Expected dialog pre-filled with lamp.ug2={lamp.ug2}, got {captured}"
        assert captured["min"] >= 0 and captured["max"] >= 600

    def test_lamp_ug2_default_plumbed_to_params(self, window, monkeypatch):
        """MainWindow sets params.lamp_ug2_default from current lamp before
        calling analyze — so engine's fallback uses per-tube nominal."""
        lamp = self._select_pentode_lamp(window)
        stub = _NeedsUg2EngineStub(suggested=lamp.ug2)
        window.amplifier.stage.engine = stub

        monkeypatch.setattr("app.amplifier_controller.ask_number",
                             lambda *a, **kw: (lamp.ug2, True))

        window.amplifier.update()
        assert len(stub.calls) >= 1
        first_params = stub.calls[0]
        assert first_params.lamp_ug2_default == lamp.ug2, (
            f"Expected lamp_ug2_default={lamp.ug2} on first analyze call, "
            f"got {first_params.lamp_ug2_default}"
        )

    def test_the_screen_asked_about_is_that_of_the_tube_analysed(self, window, monkeypatch):
        """The field offered the screen of the tube chosen for the next
        run: 100 V of an EF86 for the points of an EL34."""
        from lm19.config import find_lamp
        window._on_compare_show_main_plot(
            [{"ua": ua, "ug1": ug1, "ug2": 0.0, "ia": 0.2 * ua + 2.0 * (ug1 + 30.0), "series_id": 1,
              "lamp_type": "EL34", "lamp_id": "x"} for ug1 in (-24.0, -18.0) for ua in (100.0, 200.0, 300.0)],
            {1: "shown"}, {}, {1: False})
        window.lamp_combo.setCurrentText("EF86")
        combo = window.amp_control_panel.source_combo
        combo.setCurrentIndex(combo.findData(1))
        stub = _NeedsUg2EngineStub(suggested=250.0)
        window.amplifier.stage.engine = stub
        monkeypatch.setattr("app.amplifier_controller.ask_number", lambda *a, **kw: (250.0, False))
        window.amplifier.update()
        analysed, chosen = (find_lamp(window.lamps, tube) for tube in ("EL34", "EF86"))
        assert stub.calls[0].lamp_ug2_default == analysed.ug2 != chosen.ug2

    def test_confirm_triggers_retry_with_user_ug2(self, window, monkeypatch):
        """User confirms a value → analyze re-runs with that ug2_filter."""
        lamp = self._select_pentode_lamp(window)
        stub = _NeedsUg2EngineStub(suggested=lamp.ug2)
        window.amplifier.stage.engine = stub

        user_picked = 300.0
        monkeypatch.setattr("app.amplifier_controller.ask_number",
                             lambda *a, **kw: (user_picked, True))

        window.amplifier.update()
        assert len(stub.calls) == 2, \
            f"Expected exactly 2 analyze calls (1 + retry), got {len(stub.calls)}"
        retry_params = stub.calls[1]
        assert retry_params.ug2_filter == user_picked, (
            f"Retry should have ug2_filter={user_picked}, "
            f"got {retry_params.ug2_filter}"
        )

    def test_cancel_does_not_retry(self, window, monkeypatch):
        """User cancels → no retry, results show cancelled message."""
        lamp = self._select_pentode_lamp(window)
        stub = _NeedsUg2EngineStub(suggested=lamp.ug2)
        window.amplifier.stage.engine = stub

        shown_results = []
        original_show = window.amp_control_panel.show_results
        def capture(html):
            shown_results.append(html)
            return original_show(html)
        window.amp_control_panel.show_results = capture

        monkeypatch.setattr("app.amplifier_controller.ask_number",
                             lambda *a, **kw: (lamp.ug2, False))

        window.amplifier.update()
        assert len(stub.calls) == 1, \
            f"Expected 1 analyze call (no retry on cancel), got {len(stub.calls)}"
        from i18n_setup import t
        expected = t("amp.Needs_Ug2_cancelled")
        assert any(expected in s for s in shown_results), \
            f"Expected cancellation message, got {shown_results}"

    def test_cancel_forgets_the_last_analysis(self, window, monkeypatch):
        """No stage to show after a cancel: the plots, the warnings and
        the source of the report of the last analysis go — they were of
        another stage (the Ra plot and the PDF showed it beside "Analysis
        cancelled"). What stands in its place is the reason there is none."""
        lamp = self._select_pentode_lamp(window)
        window.amplifier.stage.engine = _NeedsUg2EngineStub(suggested=lamp.ug2)
        window.amplifier.result = object()
        cleared = []
        monkeypatch.setattr(window.amplifier_tab, "clear",
                            lambda: cleared.append(True))
        monkeypatch.setattr("app.amplifier_controller.ask_number",
                             lambda *a, **kw: (lamp.ug2, False))
        window.amplifier.update()
        assert window.amplifier.result.error == VIEW_ERR_NEEDS_UG2
        assert not window.amplifier.result.per_source
        assert cleared


class TestTheModelOfTheAnalysedSeriesIsVerified:
    """Verification takes the model the analysis took — the one that
    belongs to the analysed series — and runs in the mode of that
    series, whatever the scan setup is armed for."""

    SCAN, OVERLAY, SCAN_MODEL, OVERLAY_MODEL = 0, 7, 8, 9

    class _Model:
        model_type = MODEL_TYPE_KOREN
        topology = TOPOLOGY_PENTODE
        name = "stub"

    def _request(self, window, monkeypatch, tmp_path, *, series: int,
                 models: dict, parents: dict, track: dict = None,
                 screen_ma: float = 0.0):
        from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult

        params = AmpParams(circuit=CIRCUIT_SE, ub=250.0, ra=5.0,
                           ug1_bias=-8.0, half_swing=3.0, ug2_filter=250.0,
                           sources=[MODEL_TYPE_KOREN], series_id=series)
        window.amplifier.result = AnalysisResult(
            circuit=CIRCUIT_SE,
            per_source={MODEL_TYPE_KOREN: SourceResult(
                dist={"half_swing": 3.0, "thd": 5.0})},
            params=params)
        points = [
            {"ua": 100.0, "ug1": -1.0, "ia": 1.0, "ug2": 250.0,
             "series_id": self.SCAN},
            {"ua": 100.0, "ug1": -2.0, "ia": 2.0, "ug2": 100.0,
             "ig2": screen_ma, "series_id": self.OVERLAY},
            {"ua": 200.0, "ug1": -2.0, "ia": 4.0, "ug2": 200.0,
             "ig2": 2.0 * screen_ma, "series_id": self.OVERLAY},
        ]
        window.amp_engine.set_data(
            points, series_labels={self.OVERLAY: "saved"},
            series_models=models, series_model_parents=parents)
        window.plot_mgr.points = points
        window.plot_mgr.series_ug2_track = dict(track or {})
        monkeypatch.setattr("lm19.ltspice_verify.ltspice_available",
                            lambda *a: True)
        window.app_config.ltspice_verify_dir = str(tmp_path)
        created = {}

        def worker(request, workdir, ltspice_exe=None, parent=None):
            created["request"] = request
            return MagicMock()

        monkeypatch.setattr("app.workers.AmpVerifyWorker", worker)
        window.amplifier.verifier.start()
        return created["request"]

    def test_each_series_is_verified_with_its_own_model(
        self, window, monkeypatch, tmp_path,
    ):
        of_scan, of_overlay = self._Model(), self._Model()
        models = {self.SCAN_MODEL: of_scan, self.OVERLAY_MODEL: of_overlay}
        parents = {self.SCAN_MODEL: self.SCAN,
                   self.OVERLAY_MODEL: self.OVERLAY}
        for series, expected in ((self.SCAN, of_scan),
                                 (self.OVERLAY, of_overlay)):
            request = self._request(window, monkeypatch, tmp_path,
                                    series=series, models=models,
                                    parents=parents)
            assert request.model is expected

    def test_the_model_of_another_series_is_not_borrowed(
        self, window, monkeypatch, tmp_path,
    ):
        """No model of this type for the analysed series: a fresh fit of
        ITS points is verified, not the model of the tube next to it."""
        request = self._request(
            window, monkeypatch, tmp_path, series=self.SCAN,
            models={self.OVERLAY_MODEL: self._Model()},
            parents={self.OVERLAY_MODEL: self.OVERLAY})
        assert request.model is None
        assert {p["series_id"] for p in request.points} == {self.SCAN}

    def test_the_mode_is_that_of_the_series_not_of_the_scan_setup(
        self, window, monkeypatch, tmp_path,
    ):
        pentodes = _lamp_indices(window, triode=False)
        window.lamp_combo.setCurrentIndex(pentodes[0])
        window.ug2_sweep_radio.setChecked(True)     # armed: a pentode run
        request = self._request(
            window, monkeypatch, tmp_path, series=self.OVERLAY, models={},
            parents={}, track={self.OVERLAY: True})
        assert request.topology == TOPOLOGY_TRIODE_CONNECTED
        window.ug2_track_radio.setChecked(True)     # armed: the other way
        request = self._request(
            window, monkeypatch, tmp_path, series=self.SCAN, models={},
            parents={}, track={self.SCAN: False})
        assert request.topology == TOPOLOGY_PENTODE

    def test_the_tube_is_that_of_the_data_not_of_the_selector(
        self, window, monkeypatch, tmp_path,
    ):
        """The fit starts from the reference set of the tube: started from
        that of another one it may never arrive."""
        window.plot_mgr.scan_tube_type = "6S19P"
        window.lamp_combo.setCurrentIndex(window.lamp_combo.findText("ECC83"))
        ask = dict(models={}, parents={})
        assert self._request(window, monkeypatch, tmp_path, series=self.SCAN,
                             **ask).tube_type == "6S19P"
        # a series that does not tell its tube leaves the selector's
        assert self._request(window, monkeypatch, tmp_path, series=self.OVERLAY,
                             **ask).tube_type == "ECC83"

    def test_a_reference_model_is_of_the_tube_of_the_reference(
        self, window, monkeypatch, tmp_path,
    ):
        from lm19.tube_sim import load_model
        window.plot_mgr.scan_tube_type = "EL84"
        request = self._request(
            window, monkeypatch, tmp_path, series=self.SCAN,
            models={self.SCAN_MODEL: load_model("KT88")},
            parents={self.SCAN_MODEL: self.SCAN})
        assert request.model is not None and request.tube_type == "KT88"

    @pytest.mark.parametrize("screen_ma", [0.0, 0.3])
    def test_a_model_pinned_to_a_tracked_scan_is_fitted_afresh(
        self, window, monkeypatch, tmp_path, screen_ma: float,
    ):
        from lm19.tube_model_base import ScreenOnAnodeModel

        pinned = ScreenOnAnodeModel(self._Model(), 0.0)
        request = self._request(
            window, monkeypatch, tmp_path, series=self.OVERLAY,
            models={self.OVERLAY_MODEL: pinned},
            parents={self.OVERLAY_MODEL: self.OVERLAY},
            track={self.OVERLAY: True}, screen_ma=screen_ma)
        assert request.model is None


class TestANewScanDropsTheModelsOfTheOldOne:
    """The models fitted to the scan that a new run replaces go with it
    — points, labels and all: left behind, they would be taken for
    models of the new tube."""

    def test_models_of_the_replaced_scan_go(self, window):
        from lm19.tube_sim import ScanGrid, quick_pentode

        model, _points = quick_pentode("EL84")
        grid = ScanGrid(ua=(50.0, 250.0, 50.0), ug1=(-8.0, -4.0, 4.0),
                        ug2=(250.0, 250.0, 1.0))
        pm = window.plot_mgr
        scan = [{"ua": 100.0, "ug1": -4.0, "ia": 20.0, "ug2": 250.0,
                 "series_id": 0}]
        overlay = [{"ua": 100.0, "ug1": -4.0, "ia": 18.0, "ug2": 250.0,
                    "series_id": 1}]
        drawn = [dict(p, series_id=2) for p in model.generate_scan(grid)]
        kept = [dict(p, series_id=3) for p in model.generate_scan(grid)]
        pm.points = scan + overlay + drawn + kept
        pm.series_labels = {1: "saved", 2: "fit of the scan",
                            3: "fit of the saved"}
        pm.series_models = {2: model, 3: model}
        pm.series_grids = {2: grid, 3: grid}
        pm.series_model_parents = {2: 0, 3: 1}

        pentodes = _lamp_indices(window, triode=False)
        window.lamp_combo.setCurrentIndex(pentodes[0])
        TestSavedMetadataDescribesTheRun()._arm(window)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()

        assert {p["series_id"] for p in pm.points} == {1, 3}
        assert set(pm.series_models) == {3}
        assert pm.series_model_parents == {3: 1}
        assert set(pm.series_labels) == {1, 3}


class TestTheSourcesOfferedFollowTheSeries:
    """Every analysis run first lists the models of the series chosen:
    a source ticked for one tube must not stay on offer for another."""

    def test_the_list_is_refreshed_before_the_panel_is_read(self, window):
        point = {"ua": 100.0, "ug1": -1.0, "ia": 1.0, "ug2": 250.0,
                 "series_id": 0}
        window.amp_engine.set_data([point], series_labels={})
        order: List[str] = []
        panel = window.amp_control_panel
        offered = {MODEL_TYPE_KOREN: "Koren"}
        window.amp_engine.models_for_series = MagicMock(
            return_value=offered)
        panel.selected_series_id = MagicMock(return_value=7)
        real_set, real_snapshot = (panel.set_available_models,
                                   panel.params_snapshot)
        panel.set_available_models = MagicMock(
            side_effect=lambda labels: (order.append("sources"),
                                        real_set(labels)))
        panel.params_snapshot = MagicMock(
            side_effect=lambda: (order.append("params"),
                                 real_snapshot())[1])
        window.amplifier.update()
        window.amp_engine.models_for_series.assert_called_once_with(7)
        panel.set_available_models.assert_called_once_with(offered)
        assert order[:2] == ["sources", "params"]
