"""UI builder mixin for MainWindow.

Holds the ``_build_*`` UI construction methods so the host class stays
focused on lifecycle/wiring and the layout code lives in one place.

The mixin assumes its host class:
  - is a QMainWindow subclass
  - provides ``self.app_config`` / ``self.calibration`` / ``self.lamps``
    (set in ``MainWindow.__init__`` before ``_build_ui`` runs)
  - exposes the slot methods used by widget signals
    (``_apply_lamp``, ``_run_scan``, ``_stop_scan``, ``_start_preheat``,
    ``_stop_preheat``, ``_check_com``, ``_toggle_connection``, etc.)
  - composes the controller entry points
    (``ConnectionManager``, ``ScanController``, ``PlotManager``,
    ``LampPanel``, ``LivePanel``, ``HealthTab``, ``CompareTab``,
    ``CalibrationTab``, …).

Does not define ``__init__`` — relies on the host class for setup.
Widget refs created here (``self.run_btn``, ``self.zone_ua_min``, …)
are read directly by downstream slots via ``self.<widget>``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.amp_control_panel import AmpControlPanel
from app.amplifier_controller import AmplifierController, AmplifierParts
from app.amplifier_tab import AmplifierTab
from app.calibration_tab import CalibrationTab
from app.checkable_combo import CheckableComboBox
from app.compare_tab import CompareTab
from app.export_manager import failure_text
from app.health_tab import HealthTab
from app.heater_row import HeaterRow
from app.hw_ownership import HW_BUSY_LABEL_KEYS
from app.lamp_panel import LampPanel, lamp_by_now
from app.live_panel import LIVE_COMPACT, LivePanel
from app.manual_tab import ManualTab
from app.plot_manager import (
    PlotManager,
    TRANSFER_VIEW_ALL,
    TRANSFER_VIEW_CUSTOM,
    TRANSFER_VIEW_DATASHEET,
    TRANSFER_VIEW_LOADLINE,
)
from app.plot_records import RecordsOfThePlots
from app.plot_style_dialog import PlotStyleDialog
from app.plots_export import ExportOfThePlots
from lm19.app_config import save_view_settings
from lm19.plot_look import view_defaults
from lm19.plot_style import COLOR_MAPS
from app.plotting import PlotRenderer
from app.plotting.curve_labels import labelled_title
from app.reference_tab import ReferenceTab
from app.saved_by_hand import SavedByHand
from app.scan_settings_file import ScanSettingsFile
from app.srk_widget import Lamp, SrkController
from app.tube_browser import load_reference_data
from app.ui_theme import (
    COLOR_RED,
    MARGIN,
    SPACING_NORMAL,
    STYLE_BOLD,
    STYLE_LOAD_LINE_INFO,
    STYLE_WARNING_BOLD,
    apply_no_margin,
    apply_tight,
    connection_led_stylesheet,
    io_activity_stylesheet,
)
from app.warning_sign import WarningSign
from app.widget_factory import (
    FilledFields,
    NumberField,
    OneLineLabel,
    fit_button_width,
    make_double_spinbox,
    make_int_spinbox,
    prefer_width,
)
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine
from lm19.config import LampConfig, find_lamp
from lm19.label_formats import PARTS_SEPARATOR
from lm19.tube_reference import cards_of_a_model
from lm19.warm_up import WarmUp
from lm19.constants import DEFAULT_UB_V, SCAN_UG1_STEP_SMALL_IA_V, SCAN_UG1_STEP_V, SMALL_IA_AT_REST_MA
from lm19.curve_data import (
    CURVE_ARGUMENTS,
    CURVE_UA,
    CURVE_UG1,
    CURVE_UG2,
    CURVE_GM,
    CURVE_RP,
    CURVE_MU,
    CURVE_IA,
    CURVE_IG2,
    CURVE_PA,
    CURVE_PG2,
    CURVE_IA_PER_IG2,
    CURVE_QUANTITIES,
)
from app.status_line import StatusLine
from app.stop_in_reach import stop_tooltip


# ── module local constants ──
# Idle text of the TX/RX byte counters (no link → nothing transferred).
_IO_COUNT_ZERO = "0"

log = logging.getLogger(__name__)


def two_d_plot_title() -> str:
    """The title of the 2D plot: what it shows, and what the bare
    numbers at the ends of its curves are — the grid voltage, named and
    given its unit the way the axis of the Transfer plot names it."""
    return labelled_title(t('plot.Ia_vs_Ua'), t('plot.Ug1_V'))


class MainWindowBuilders:
    """Mixin: build the entire MainWindow widget tree.

    All _build_* methods construct widgets and attach them to
    self (e.g. self.run_btn, self.zone_ua_min). The host
    class (MainWindow) calls self._build_ui() from its
    __init__ after collaborators ("app_config, calibration, conn_mgr,
    scan_ctrl, lamp_panel, live_panel") are set up.
    """

    def _build_ui(self) -> None:
        self.top_status_bar = self._build_top_status_bar()
        self.tabs = QTabWidget()
        self.measure_tab = self._build_measure_tab()
        self.tabs.addTab(self.measure_tab, t('tab.Measure'))
        self._init_plot_manager()
        self.records = RecordsOfThePlots(
            self.plot_mgr, self.srk, labels_of_the_run=self.run_labels.of_the_run,
            labels_of_the_next=self._scan_meta_live_fields)
        self._init_amplifier()
        self.exports = ExportOfThePlots(
            self, self.plot_mgr, self.records, self.amplifier.stage, self.working_line, self.app_config,
            pictures=(self.plot, self.transfer_plot), lamps=lambda: self.lamps,
            chosen_tube=self.lamp_combo.currentText, mode_of_the_next_run=self._current_ug2_mode,
            name_of_the_run=lambda: self.run_labels.of_the_run()["name"])
        self.tabs.addTab(self._build_manual_tab(), t('tab.Manual'))
        from app.app_context import AppContext

        self._app_ctx = AppContext(
            get_client=lambda: self.client,
            get_write_locked=lambda: self._emergency_lock,
            get_app_config=lambda: self.app_config,
            get_calibration=lambda: self.calibration,
            get_lamps=lambda: self.lamps,
            get_current_tube_type=lambda: self.lamp_combo.currentText(),
            get_current_lamp_id=lambda: self.lamp_panel.typed_id(),
            set_poller_active=self.conn_mgr.set_poller_active,
            on_write_failed=self._on_write_failed,
            get_hw_busy=self._hw_busy_reason,
            get_tube_of_the_run=self._tube_of_the_run,
            get_preheat_enabled=lambda: self.preheat_enabled.isChecked(),
            get_preheat_done=lambda: self._warmed_for_health,
            warm_up_is_unfinished=self._warm_up_is_unfinished,
            get_preheat_target=self._preheat_target_of,
            get_preheat_seconds=self._preheat_seconds_of,
            get_preheat_left_s=self.warm_up.left_s,
            request_start_preheat=self._start_preheat_of,
            request_stop_all=self._stop_all_for_health,
            request_stop_keep_heater=self._stop_for_health_keeping_the_heater,
        )
        self.health_tab = HealthTab(self._app_ctx)
        self.health_tab.on_load_to_manual = self._health_load_to_manual
        self.tabs.addTab(self.health_tab, t('tab.Health'))
        self.compare_tab = CompareTab(
            marker_lock_px=self.app_config.marker_lock_px,
            ug1_cluster_thr=self.app_config.ug1_cluster_threshold,
            ug2_cluster_thr=self.app_config.ug2_cluster_threshold,
            ia_dead_thr=self.app_config.ia_dead_threshold,
            match_algorithm=self.app_config.compare_matching_algorithm,
            match_group_rule=self.app_config.compare_matching_group_rule,
            get_app_config=lambda: self.app_config,
            get_lamps=lambda: self.lamps,
            get_view=lambda: self.plot_style_dialog.current_defaults(),
        )
        self.compare_tab.show_on_main_plot.connect(self._on_compare_show_main_plot)
        self.tabs.addTab(self.compare_tab, t('tab.Compare'))
        self.calibration_tab = CalibrationTab(
            get_client=lambda: self.client,
            get_calibration=lambda: self.calibration,
            app_config=self.app_config,
            get_write_locked=lambda: self._emergency_lock,
            get_hw_busy=self._hw_busy_reason,
            on_reset_outcome=self._note_reset_outcome,
        )
        self.tabs.addTab(self.calibration_tab, t('tab.Calibration'))
        self.reference_tab = ReferenceTab(data_loader=lambda: load_reference_data(self.lamps))
        self.reference_tab.measure_requested.connect(self._use_tube_on_measure)
        self.reference_tab.health_requested.connect(self._use_tube_on_health)
        self.reference_tab.compare_requested.connect(self._show_tube_in_compare)
        self.tabs.addTab(self.reference_tab, t('tab.Reference'))
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        root_layout.setSpacing(SPACING_NORMAL)
        root_layout.addWidget(self.top_status_bar)
        root_layout.addWidget(self.tabs, 1)
        self.setCentralWidget(root)

    # ── the actions of the Reference tab ──
    @staticmethod
    def _choose_tube_in(combo: QComboBox, tube_type: str) -> bool:
        """Set a tube list to *tube_type* the way choosing it does: the
        list's own signal carries the choice on."""
        index = combo.findText(tube_type)
        if index < 0:
            return False
        combo.setCurrentIndex(index)
        return True

    def _use_tube_on_measure(self, tube_type: str) -> None:
        if not self._refuse_tube_switch() and \
                self._choose_tube_in(self.lamp_panel.tube_combo, tube_type):
            self.tabs.setCurrentWidget(self.measure_tab)

    def _use_tube_on_health(self, tube_type: str) -> None:
        if not self._refuse_tube_switch() and \
                self._choose_tube_in(self.health_tab.lamp_panel.tube_combo, tube_type):
            self.tabs.setCurrentWidget(self.health_tab)

    def _refuse_tube_switch(self) -> bool:
        """The reference does not switch the tube under a run that drives
        the tester (asked from another tab, the run may go unseen): the
        window would change around the run while the tester stays as it
        is. The refusal is told in the status line until the tester is
        free."""
        busy = self._hw_busy_reason()
        if busy is None:
            return False
        self._watch_refusal(t("tubes.switch_busy",
                              owner=t(HW_BUSY_LABEL_KEYS[busy])))
        return True

    def _show_tube_in_compare(self, tube_type: str, files: List[Path]) -> None:
        self.compare_tab.show_measurements_of(tube_type, files)
        self.tabs.setCurrentWidget(self.compare_tab)

    def _build_top_status_bar(self) -> QWidget:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(8)

        self.conn_led = QLabel()
        self.conn_led.setFixedSize(10, 10)
        self.conn_led.setToolTip(t('conn.Connection'))
        self._set_connection_led(COLOR_RED)

        self.status_label = QLabel(t('conn.Disconnected'))
        self._line = StatusLine(self.status_label)
        self.tx_activity_label = QLabel(t('common.TX'))
        self.rx_activity_label = QLabel(t('common.RX'))
        self._set_io_activity(self.tx_activity_label, active=False)
        self._set_io_activity(self.rx_activity_label, active=False)
        # Each byte counter sits next to its own flashing indicator, which
        # already names the direction — the counter itself stays caption-less.
        self.tx_count_label = QLabel(_IO_COUNT_ZERO)
        self.tx_count_label.setToolTip(t('conn.Tx_bytes'))
        self.rx_count_label = QLabel(_IO_COUNT_ZERO)
        self.rx_count_label.setToolTip(t('conn.Rx_bytes'))
        self.reset_all_btn = QPushButton(t('conn.Reset_all'))
        self.reset_all_btn.setToolTip(stop_tooltip())
        self.reset_all_btn.clicked.connect(self._on_reset_all_clicked)
        # Named beside the button that reaches them: the outputs a reset
        # could not bring to the safe state. Hidden while there are none.
        self.outputs_warning_label = QLabel()
        self.outputs_warning_label.setStyleSheet(STYLE_WARNING_BOLD)
        self.outputs_warning_label.setToolTip(t('tip.Outputs_not_reset'))
        self.outputs_warning_label.hide()
        self.warning_indicator = WarningSign(self)

        layout.addWidget(self.reset_all_btn)
        layout.addWidget(self.outputs_warning_label)
        layout.addSpacing(self.CONTROL_SPACING)
        layout.addWidget(self.conn_led)
        layout.addWidget(self.status_label)
        layout.addSpacing(self.CONTROL_SPACING)
        layout.addWidget(self.tx_activity_label)
        layout.addWidget(self.tx_count_label)
        layout.addSpacing(self.CONTROL_SPACING)
        layout.addWidget(self.rx_activity_label)
        layout.addWidget(self.rx_count_label)
        layout.addStretch(1)
        layout.addWidget(self.warning_indicator)
        return bar

    def _set_connection_led(self, color: str) -> None:
        self.conn_led.setStyleSheet(connection_led_stylesheet(color))

    def _set_io_activity(self, label: QLabel, active: bool) -> None:
        label.setStyleSheet(io_activity_stylesheet(active))

    def _flash_io_activity(self, tx_changed: bool, rx_changed: bool) -> None:
        # (the window is the context of both timers: they do not outlive it)
        if tx_changed:
            self._set_io_activity(self.tx_activity_label, active=True)
            QTimer.singleShot(180, self, lambda: self._set_io_activity(self.tx_activity_label, active=False))
        if rx_changed:
            self._set_io_activity(self.rx_activity_label, active=True)
            QTimer.singleShot(180, self, lambda: self._set_io_activity(self.rx_activity_label, active=False))

    # --- Named slots replacing lambdas for SRK signals ---

    def _on_srk_says(self, text: str) -> None:
        """What a measurement of S/R/K says of itself — of a lamp that is not
        the one on this tab, with its name: the figures of an EL84, its card
        values beside them, stood under an ECC83 chosen meanwhile."""
        lamp = self.srk.lamp_of_run
        if lamp is not None:
            measured_on = lamp.tube_type, self.srk.lamp_id_of_run
            self._srk_said = measured_on, text
            text = self._with_its_lamp(measured_on, text)
        self._show_srk_line(text)

    def _with_its_lamp(self, measured_on: Lamp, text: str) -> str:
        """What was measured on a lamp, said under the one on the panel: another
        one is named - by its type or, of the same type, by its ID."""
        now = self._lamp_on_the_panel()
        tube, lamp_id = measured_on = lamp_by_now(measured_on, now)
        if not text or measured_on == now:
            return text
        return f"{tube if tube != now[0] else lamp_id}: {text}"

    def _another_id_was_typed(self, _lamp_id: str) -> None:
        """The next lamp of the type is on the panel, or the ID was put right:
        what stands there was measured on the one before."""
        lamp = find_lamp(self.lamps, self.lamp_combo.currentText())
        if lamp is not None:
            self._show_the_srk_line_of(lamp)
            self._show_the_verdict_of(self.records.scan)

    def _show_the_srk_line_of(self, lamp: LampConfig) -> None:
        """The S/R/K line of a tube chosen: what was measured on it last comes
        back with it, as its verdict does — ``Save`` writes it — else the
        catalogue values of the connection the next run is set to."""
        measured_on, said = self._srk_said
        self._show_srk_line(
            self._with_its_lamp(measured_on, said) if measured_on[0] == lamp.tube_type
            else SrkController.format_srk(None, None, None, lamp=lamp, mode=self._current_ug2_mode()))

    def _show_srk_line(self, text: str) -> None:
        """Write the S/R/K line, whole in its tooltip: the row leaves it
        what the verdict and the buttons do not take, and the end of the
        line - the values of the card, the zone a limit narrowed - is
        what gets cut."""
        self.srk_label.setText(text)
        self.srk_label.setToolTip(f"{text}\n\n{t('tip.SRK_line')}")

    def _on_srk_measure_btn_enabled(self, enabled: bool) -> None:
        self.measure_srk_btn.setEnabled(enabled)

    def _on_srk_show_points_enabled(self, enabled: bool) -> None:
        self.show_srk_points_btn.setEnabled(enabled)

    # --- Named slots replacing lambdas for plot_mgr render calls ---

    def _rerender_2d(self, *_args: object) -> None:
        self.plot_mgr.render_2d_only()

    def _rerender_2d_pa(self, *_args: object) -> None:
        self.plot_mgr.render_2d_and_pa()

    def _rerender_line_plots(self, *_args: object) -> None:
        self.plot_mgr.render_line_plots()

    def _redraw_the_zone(self, *_args: object) -> None:
        self.plot_mgr.show_the_zone()

    def _on_right_heatmap_changed(self) -> None:
        """Switch right heatmap between Rp and µ via QStackedWidget."""
        mode = self.right_heatmap_combo.currentData()
        idx = 0 if mode == "rp" else 1
        self.right_heatmap_stack.setCurrentIndex(idx)

    def _on_heatmap_colormap_changed(self) -> None:
        """Apply selected colormap to all heatmap ImageItems and re-render."""
        name = self.heatmap_cmap_combo.currentText()
        cmap = pg.colormap.get(name)
        if cmap is None:
            return
        lut = cmap.getLookupTable()
        for img in (self.contour_image, self.gm_image, self.rp_image,
                    self.mu_image, self.pa_map_image):
            if img is not None:
                img.setLookupTable(lut)
                img.update()
        # ... and the colour scales beside the maps with them
        self.plot_renderer.update_heatmap_colorbars_cmap(cmap)
        # the screen voltages of the three line plots are drawn in
        # the colours of this map
        self.plot_mgr.render_line_plots()

    def _on_heatmap_lock_toggled(self, checked: bool) -> None:
        """Freeze/unfreeze the heatmap color scale (capture-on-lock)."""
        self.plot_renderer.set_heatmap_scale_locked(checked)
        if not checked:
            # Back to autoLevels — re-render the maps so the scale is
            # honest immediately, not on the next data change.
            self.plot_mgr.render_slice_plots()

    def _toggle_legend(self) -> None:
        self.plot_mgr.toggle_legend()

    def _clear_all_plots(self) -> None:
        from app.clear_dialog import ClearSeriesDialog

        pm = self.plot_mgr
        series_info = pm.series_sources()
        if not series_info:
            pm.clear_all()
            return

        dlg = ClearSeriesDialog(series_info, parent=self)
        if dlg.exec() != ClearSeriesDialog.DialogCode.Accepted:
            return

        if dlg.is_remove_all:
            pm.clear_all()
        else:
            pm.clear_series(dlg.selected_series_ids)
        self._forget_the_scan_cleared()

    def _calculate_the_series_of_the_stage(self, sid: int) -> None:
        """The maps and the limits go over to the series the stage is now
        computed on: its load line would be read against the hyperbola of
        another tube."""
        index = self.lamp_calc_combo.findData(sid)
        if index >= 0:
            self.lamp_calc_combo.setCurrentIndex(index)

    def _wire_the_size_of_the_scan(self) -> None:
        """Whatever makes a scan larger or longer is seen at once."""
        for field in (self.ua_start, self.ua_stop, self.ua_step, self.ug1_start, self.ug1_stop, self.ug1_step,
                      self.ug2_start, self.ug2_stop, self.ug2_step, self.ia_samples_spin):
            field.valueChanged.connect(lambda _value: self._show_the_size_of_the_scan())
        for switch in (self.ug2_track_radio, self.refine_cb):
            switch.toggled.connect(lambda _on: self._show_the_size_of_the_scan())
        self._show_the_size_of_the_scan()

    def _show_srk_results(self) -> None:
        measured_on = self.records.srk_measured_on
        self.srk.show_results_dialog(self, whose="" if measured_on is None else PARTS_SEPARATOR.join(
            lamp_by_now(measured_on[:2], self._lamp_on_the_panel())))

    def _set_write_controls_locked(self, locked: bool) -> None:
        """The buttons that command the tester: shut by an emergency stop,
        and as they were again with a port opened or closed. A stop commands
        nothing it could be shut for: its buttons are always at hand."""
        for button in (self.run_btn, self.preheat_start_btn, self.measure_srk_btn):
            button.setEnabled(not locked)
        self.manual_tab.set_write_controls_locked(locked)
        self.health_tab.set_write_controls_locked(locked)

    def _init_plot_manager(self) -> None:
        """Create PlotManager with references to the plot-related widgets."""
        widgets = {
            "ug2_mode_series": self.ug2_mode_series,
            "ug2_track_radio": self.ug2_track_radio,
            "plot_line_width": self.plot_line_width,
            "overlay_pen_style": self.overlay_pen_style,
            "series_markers_cb": self.series_markers_cb,
            "series_marker_size": self.series_marker_size,
            "plot_style_dialog": self.plot_style_dialog,
            "zone_ua_min": self.zone_ua_min,
            "zone_ua_max": self.zone_ua_max,
            "zone_ug1_min": self.zone_ug1_min,
            "zone_ug1_max": self.zone_ug1_max,
            "pa_max_cb": self.pa_max_cb,
            "pa_max_input": self.pa_max_input,
            "pg2_max_cb": self.pg2_max_cb,
            "pg2_max_input": self.pg2_max_input,
            "ua_max_cb": self.ua_max_cb,
            "ua_max_input": self.ua_max_input,
            "ia_max_limit_cb": self.ia_max_limit_cb,
            "ia_max_limit_input": self.ia_max_limit_input,
            "load_line_info": self.load_line_info,
            "legend_toggle_btn": self.legend_toggle_btn,
            "plot_tabs": self.plot_tabs,
            "app_config": self.app_config,
            "pig2_max_val": None,
            "nominal_s": None,
            "curves_y_combo": self.curves_y_combo,
            "curves_x_combo": self.curves_x_combo,
            "lamp_display_combo": self.lamp_display_combo,
            "lamp_calc_combo": self.lamp_calc_combo,
            "_source_label": self._source_label,
            "_calc_lamp_label": self._calc_lamp_label,
            "ug2_display_combo": self.ug2_display_combo,
            "ug2_calc_combo": self.ug2_calc_combo,
            "_ug2_display_label": self._ug2_display_label,
            "_ug2_calc_label": self._ug2_calc_label,
            "transfer_view_combo": self.transfer_view_combo,
            "transfer_ua_combo": self.transfer_ua_combo,
        }

        # AmplifierEngine: pure computation, no Qt
        self.amp_engine = AmplifierEngine()
        widgets.update(amplifier_tab=self.amplifier_tab, amp_control_panel=self.amp_control_panel,
                       amp_engine=self.amp_engine)

        self.plot_mgr = PlotManager(self.plot_renderer, widgets)
        self.plot_tabs.currentChanged.connect(self.plot_mgr.on_plot_tab_changed)
        # the window opened with the defaults of the config: the plots
        # start with them too, before anything is drawn
        self._on_heatmap_colormap_changed()
        self.plot_mgr.apply_look()

        self.curves_y_combo.currentIndexChanged.connect(
            lambda: self.plot_mgr.render_curves_only())
        self.curves_x_combo.currentIndexChanged.connect(
            lambda: self.plot_mgr.render_curves_only())
        self.lamp_display_combo.selectionChanged.connect(
            self.plot_mgr.on_display_filter_changed)
        self.lamp_calc_combo.currentIndexChanged.connect(
            self.plot_mgr.on_calc_series_changed)
        self.ug2_display_combo.selectionChanged.connect(
            self.plot_mgr.on_ug2_display_changed)
        self.ug2_calc_combo.currentIndexChanged.connect(
            self.plot_mgr.on_ug2_calc_changed)
        self.transfer_ua_combo.selectionChanged.connect(
            self.plot_mgr.on_ua_display_changed)
        self.transfer_view_combo.currentIndexChanged.connect(
            lambda _idx: self.plot_mgr.on_transfer_view_changed())

    def _init_amplifier(self) -> None:
        """The amplifier tab with all it does: what goes from the window to it
        and back is wired here."""
        self._filled_by_the_card = FilledFields(self.measure_tab)
        self.amplifier = AmplifierController(AmplifierParts(
            window=self,
            panel=self.amp_control_panel,
            tab=self.amplifier_tab,
            engine=self.amp_engine,
            plots=self.plot_mgr,
            plot=self.plot,
            line_info=self.load_line_info,
            screen_levels=self.ug2_calc_combo,
            config=self.app_config,
            status=self._line,
            filled=self._filled_by_the_card,
            lamps=lambda: self.lamps,
            chosen_tube=self.lamp_combo.currentText,
            scan_in_progress=lambda: self.scan_in_progress,
            warn=self.warning_indicator.tell,
            records=self.records,
        ))
        self.working_line = self.amplifier.working_line
        self.amplifier_tab.set_cards(
            lambda model: cards_of_a_model(model, self.lamps),
            lambda: self.amplifier.card.held_to)
        self.amplifier_tab.names_of_series = self.plot_mgr.series_list
        self.amp_control_panel.source_chosen.connect(
            self._calculate_the_series_of_the_stage)
        self.plot_mgr.working_line_reattach = self.working_line.reattach
        self.plot_mgr.renderer.curves_hidden_or_shown = self.working_line.go_with_the_curves
        self.plot_mgr.a_scan_goes_on = lambda: self.scan_in_progress
        self.plot_mgr.lamp_of_data = self._lamp_of_data_on_plots
        self.plot_mgr.srk_of_series = self.records.srk_measured_on_the_tube_of
        self.srk.results_changed.connect(self.plot_mgr.on_srk_changed)
        self.load_line_cb.toggled.connect(self.working_line.set_visible)
        self.amp_control_panel.ub_spin.valueChanged.connect(self.plot_mgr.on_supply_changed)
        self.ra_sweep_btn.clicked.connect(self.amplifier.show_load_sweep)

    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu(t('menu.File'))
        # (a menu keeps the hints of its items to itself unless it is told)
        menu.setToolTipsVisible(True)
        reload_config_action = menu.addAction(t('menu.Reload_lamp_config'))
        reload_config_action.triggered.connect(self._load_lamps)
        menu.addSeparator()
        pdf_action = menu.addAction(t('msg.Export_PDF'))
        pdf_action.setToolTip(t('tip.Export_PDF'))
        pdf_action.triggered.connect(self.exports.pdf)
        spice_action = menu.addAction(t('msg.Spice_export'))
        spice_action.setToolTip(t('tip.Export_SPICE'))
        spice_action.triggered.connect(self.exports.spice)
        csv_action = menu.addAction(t('csv.Export_CSV'))
        csv_action.setToolTip(t('tip.Export_CSV'))
        csv_action.triggered.connect(self.exports.csv)
        utd_action = menu.addAction(t('menu.Export_uTracer'))
        utd_action.setToolTip(t('tip.Export_UTD'))
        utd_action.triggered.connect(self.exports.utd)
        menu.addSeparator()
        import_menu = menu.addMenu(t('menu.Import'))
        import_utd = import_menu.addAction(t('menu.Import_uTracer'))
        import_utd.triggered.connect(self.import_ctrl.import_utracer)
        import_csv = import_menu.addAction(t('menu.Import_CSV'))
        import_csv.triggered.connect(self.import_ctrl.import_csv)
        import_ctd = import_menu.addAction(t('menu.Import_CurveTraceData'))
        import_ctd.triggered.connect(self.import_ctrl.import_curvetracedata)
        import_etr = import_menu.addAction(t('menu.Import_eTracer'))
        import_etr.triggered.connect(self.import_ctrl.import_etracer)
        menu.addSeparator()
        op_calc_action = menu.addAction(t('msg.Op_calculator'))
        op_calc_action.setToolTip(t('tip.Op_calculator'))
        op_calc_action.triggered.connect(self._show_op_calculator)

        self.settings_file = ScanSettingsFile(
            self, self._controls_of_the_settings(), chosen_level=self.plot_mgr.chosen_ug2_level,
            screen_mode_is_set=lambda: self._on_ug2_scan_mode_changed(self.ug2_scan_mode_group.checkedId()))
        settings_menu = self.menuBar().addMenu(t('menu.Settings'))
        load_action = settings_menu.addAction(t('menu.Load_scan_settings'))
        load_action.triggered.connect(self.settings_file.load)
        save_action = settings_menu.addAction(t('menu.Save_scan_settings'))
        save_action.triggered.connect(self.settings_file.save)

    def _build_measure_tab(self) -> QWidget:
        root = QWidget()
        layout = QHBoxLayout(root)

        # Left panel: QTabWidget with Measure + Amplifier tabs
        self.left_tabs = QTabWidget()
        self.left_tabs.setTabPosition(QTabWidget.TabPosition.North)

        # Tab 1: Measure controls
        measure_left = QWidget()
        left = QVBoxLayout(measure_left)
        apply_no_margin(left)

        left.addWidget(self._build_connection_group())
        self.live_panel = LivePanel(
            title=t('live.Live_parameters'), sep=": ", layout_mode=LIVE_COMPACT
        )
        left.addWidget(self.live_panel)
        left.addWidget(self._build_lamp_group())
        left.addWidget(self._build_preheat_group())
        left.addWidget(self._build_ranges_group())
        left.addWidget(self._build_zone_group())
        left.addWidget(self._build_actions_group())
        left.addStretch(1)
        # Explicit minimum, so the column COMPRESSES under the splitter
        # instead of nailing it: Qt honours an explicit minimumWidth over
        # the layout's own minimumSizeHint (the widest group in here).
        measure_left.setMinimumWidth(self.LEFT_PANEL_MIN_W)
        self.left_tabs.addTab(measure_left, t('tab.Measure'))

        # Tab 2: Amplifier control panel (scrollable)
        self.amp_control_panel = AmpControlPanel(app_config=self.app_config)
        amp_scroll = QScrollArea()
        amp_scroll.setWidget(self.amp_control_panel)
        amp_scroll.setWidgetResizable(True)
        amp_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.left_tabs.addTab(amp_scroll, t('tab.Amplifier'))

        right_panel = QWidget()
        right = QVBoxLayout(right_panel)
        apply_no_margin(right)

        self.plot_tabs = QTabWidget()
        self._build_plot_tabs()

        self.plot_renderer = PlotRenderer(
            self.plot,
            self.contour_plot,
            self.contour_image,
            self.transfer_plot,
            gm_plot=self.gm_plot,
            gm_image=self.gm_image,
            rp_plot=self.rp_plot,
            rp_image=self.rp_image,
            mu_plot=self.mu_plot,
            mu_image=self.mu_image,
            pa_map_plot=self.pa_map_plot,
            pa_map_image=self.pa_map_image,
            curves_plot=self.curves_plot,
            marker_lock_px=self.app_config.marker_lock_px,
            ua_cluster_thr=self.app_config.ua_cluster_threshold,
            ug1_cluster_thr=self.app_config.ug1_cluster_threshold,
            ug2_cluster_thr=self.app_config.ug2_cluster_threshold,
        )
        self.plot_renderer.configure_base()
        self.plot_renderer.configure_base_extended()

        # Same rule as the control column: an explicit minimum lets this
        # group compress, instead of its widest row (~1067 px) becoming the
        # splitter's right-hand stop.
        plot_options = self._build_plot_options_group()
        plot_options.setMinimumWidth(self.RIGHT_PANEL_MIN_W)
        right.addWidget(plot_options)

        self.amplifier_tab = AmplifierTab()
        self.amplifier_tab.set_line_width_spin(self.plot_line_width)
        self.plot_tabs.addTab(self.amplifier_tab, t('tab.Amplifier'))
        self.plot_tabs.setTabToolTip(
            self.plot_tabs.indexOf(self.amplifier_tab),
            t('tip.Tab_Amplifier'),
        )
        self.load_line_info = QLabel("")
        self.load_line_info.setStyleSheet(STYLE_LOAD_LINE_INFO)
        self.load_line_info.setWordWrap(True)
        self.load_line_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.load_line_info.setVisible(False)
        right.addWidget(self.load_line_info)
        right.addWidget(self.plot_tabs)

        # Splitter, not a fixed pair: a control column as wide as its
        # widest child asks leaves the plots no room on a narrow screen.
        self.measure_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.measure_splitter.addWidget(self.left_tabs)
        self.measure_splitter.addWidget(right_panel)
        self.measure_splitter.setStretchFactor(0, 0)
        self.measure_splitter.setStretchFactor(1, 1)
        # Collapsing either side to zero looks like a broken window and is
        # only undone by finding a 5 px handle; resizing stays free.
        self.measure_splitter.setChildrenCollapsible(False)
        self._measure_page = measure_left
        layout.addWidget(self.measure_splitter)
        return root

    def _fit_measure_splitter(self, total: int = 0) -> None:
        """Open the control column at the width its content asks for, but
        never wider than what leaves the plot side its own minimum.

        *total* is the width to divide, defaulting to the splitter's own.
        Must run after the first show: a splitter discards sizes set
        before it has laid out once.
        """
        total = total or self.measure_splitter.width()
        right_min = self.measure_splitter.widget(1).minimumSizeHint().width()
        natural = self._measure_page.sizeHint().width()
        room = total - right_min - self.measure_splitter.handleWidth()
        width = max(self.LEFT_PANEL_MIN_W, min(natural, room))
        self.measure_splitter.setSizes([width, total - width])

    def _health_load_to_manual(self, conditions: Dict, tube_type: str) -> None:
        """Load conditions from a health measurement into the Manual tab. That
        tab speaks of the tube chosen for a scan - its limits, the name of its
        points: a record of another one says so."""
        self.manual_tab.load_from_conditions(conditions)
        self.tabs.setCurrentWidget(self.manual_tab)
        chosen = self.lamp_combo.currentText()
        if tube_type and tube_type != chosen:
            log.warning("Manual: the values of %s are loaded, %s is chosen", tube_type, chosen)
            QMessageBox.warning(self, t("tab.Manual"), t(
                "manual.Loaded_of_another_tube", tube=tube_type, chosen=chosen, tab=t("tab.Measure")))

    def _build_plot_tabs(self) -> None:
        """Populate self.plot_tabs with all plot/analysis tabs."""
        # the labels at the ends of the curves are bare numbers: the
        # title says of what
        self.plot = pg.PlotWidget(title=two_d_plot_title())
        transfer = self._build_transfer_tab()
        self.contour_plot, self.contour_image = self._build_a_map('plot.Contour_title')
        maps = self._build_gm_rp_tab()
        self.pa_map_plot, self.pa_map_image = self._build_a_map('plot.Pa_map_title')
        for page, name_key, tip_key in (
            (self.plot, 'tab.2D', 'tip.Tab_2D'),
            (transfer, 'tab.Transfer', 'tip.Tab_Transfer'),
            (self.contour_plot, 'tab.Contour', 'tip.Tab_Contour'),
            (maps, 'tab.Gm_Rp', 'tip.Tab_Gm_Rp'),
            (self.pa_map_plot, 'tab.Pa_map', 'tip.Tab_Pa_map'),
            (self._build_curves_tab(), 'tab.Curves', 'tip.Tab_Curves'),
        ):
            self.plot_tabs.setTabToolTip(self.plot_tabs.addTab(page, t(name_key)), t(tip_key))

    @staticmethod
    def _build_a_map(title_key: str) -> Tuple[pg.PlotWidget, pg.ImageItem]:
        """A plot with a coloured map on it."""
        plot, image = pg.PlotWidget(title=t(title_key)), pg.ImageItem()
        # (until the look of the plots is put on it)
        image.setLookupTable(pg.colormap.get(COLOR_MAPS[0]).getLookupTable())
        plot.addItem(image)
        return plot, image

    @staticmethod
    def _row_over_a_plot(plot: pg.PlotWidget) -> Tuple[QWidget, QHBoxLayout]:
        """The page of a plot with a row of controls over it, and the row."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(row)
        layout.addWidget(plot, 1)
        return page, row

    def _build_transfer_tab(self) -> QWidget:
        """The transfer curves, under what is drawn of them and at which
        anode voltages."""
        self.transfer_plot = pg.PlotWidget(title=t('plot.Ia_vs_Ug1'))
        page, row = self._row_over_a_plot(self.transfer_plot)
        self.transfer_view_combo = QComboBox()
        for mode, key in (
            (TRANSFER_VIEW_ALL, 'plot.Transfer_view_all'),
            (TRANSFER_VIEW_DATASHEET, 'plot.Transfer_view_datasheet'),
            (TRANSFER_VIEW_LOADLINE, 'plot.Transfer_view_loadline'),
            (TRANSFER_VIEW_CUSTOM, 'plot.Transfer_view_custom'),
        ):
            self.transfer_view_combo.addItem(t(key), userData=mode)
        self.transfer_view_combo.setCurrentIndex(
            self.transfer_view_combo.findData(TRANSFER_VIEW_DATASHEET))
        self.transfer_view_combo.setToolTip(t('tip.Transfer_view'))
        self.transfer_ua_combo = CheckableComboBox(placeholder="")
        self.transfer_ua_combo.setToolTip(t('tip.Transfer_ua_combo'))
        self.transfer_ua_combo.setMinimumWidth(self.UG2_DISPLAY_MIN_W)
        self.transfer_ua_combo.setMaximumWidth(self.UG2_DISPLAY_MAX_W)
        row.addWidget(QLabel(
            t('common.Label_colon', label=t('plot.Transfer_view'))))
        row.addWidget(self.transfer_view_combo)
        row.addWidget(QLabel(
            t('common.Label_colon', label=t('common.Ua'))))
        row.addWidget(self.transfer_ua_combo)
        row.addStretch(1)
        return page

    def _build_gm_rp_tab(self) -> QWidget:
        """Gm on the left, always; on the right Rp or µ, by a list over them."""
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)

        # Combo selector for right heatmap (pushed to right half)
        combo_row = QHBoxLayout()
        combo_row.setContentsMargins(0, 0, 0, 0)
        combo_row.addStretch(1)
        self.right_heatmap_combo = QComboBox()
        self.right_heatmap_combo.addItem(t('tip.Right_heatmap_Rp'), userData="rp")
        self.right_heatmap_combo.addItem(t('tip.Right_heatmap_Mu'), userData="mu")
        self.right_heatmap_combo.setFixedWidth(60)
        self.right_heatmap_combo.setToolTip(t('tip.Right_heatmap_combo'))
        self.right_heatmap_combo.currentIndexChanged.connect(
            self._on_right_heatmap_changed)
        combo_row.addWidget(self.right_heatmap_combo)
        outer.addLayout(combo_row)

        self.gm_plot, self.gm_image = self._build_a_map('plot.Gm_title')
        self.rp_plot, self.rp_image = self._build_a_map('plot.Rp_title')
        self.mu_plot, self.mu_image = self._build_a_map('plot.Mu_title')
        self.right_heatmap_stack = QStackedWidget()
        self.right_heatmap_stack.addWidget(self.rp_plot)   # index 0
        self.right_heatmap_stack.addWidget(self.mu_plot)   # index 1
        # Prevent stack from shrinking on page switch
        self.right_heatmap_stack.setSizePolicy(
            self.gm_plot.sizePolicy())
        plots = QHBoxLayout()
        plots.setContentsMargins(0, 0, 0, 0)
        plots.addWidget(self.gm_plot, 1)
        plots.addWidget(self.right_heatmap_stack, 1)
        outer.addLayout(plots, 1)
        return page

    def _build_curves_tab(self) -> QWidget:
        """A quantity against another as lines, by the lists over the plot."""
        self.curves_plot = pg.PlotWidget(title=t('plot.Curves_title'))
        page, row = self._row_over_a_plot(self.curves_plot)
        self.curves_y_combo = self._list_of_quantities({
            CURVE_GM: 'tip.Curves_Y_Gm', CURVE_RP: 'tip.Curves_Y_Rp',
            CURVE_MU: 'tip.Curves_Y_mu', CURVE_IA: 'tip.Curves_Y_Ia',
            CURVE_IG2: 'tip.Curves_Y_Ig2', CURVE_PA: 'tip.Curves_Y_Pa',
            CURVE_PG2: 'tip.Curves_Y_Pig2', CURVE_IA_PER_IG2: 'tip.Curves_Y_Ia_Ig2',
        }, CURVE_QUANTITIES)
        self.curves_x_combo = self._list_of_quantities({
            CURVE_UA: 'tip.Curves_X_Ua', CURVE_UG1: 'tip.Curves_X_Ug1',
            CURVE_UG2: 'tip.Curves_X_Ug2',
        }, CURVE_ARGUMENTS)
        row.addWidget(QLabel(t('common.Label_colon', label=t('common.Y'))))
        row.addWidget(self.curves_y_combo)
        row.addWidget(QLabel(t('common.Label_colon', label=t('common.X'))))
        row.addWidget(self.curves_x_combo)
        row.addStretch(1)
        return page

    def _list_of_quantities(self, tips: Mapping[str, str], quantities: Sequence[str]) -> QComboBox:
        """A list whose tooltip is the one of the quantity chosen in it."""
        combo = QComboBox()
        for quantity in quantities:
            combo.addItem(quantity)
            combo.setItemData(combo.count() - 1, t(tips[quantity]), Qt.ItemDataRole.ToolTipRole)
        combo.setToolTip(combo.itemData(0, Qt.ItemDataRole.ToolTipRole))
        combo.currentIndexChanged.connect(
            lambda index: combo.setToolTip(combo.itemData(index, Qt.ItemDataRole.ToolTipRole) or ""))
        combo.setMaximumWidth(self.MEDIUM_SPIN_W)
        return combo

    def _build_manual_tab(self) -> QWidget:
        self.manual_tab = ManualTab(
            get_client=lambda: self.client,
            get_app_config=lambda: self.app_config,
            get_calibration=lambda: self.calibration,
            get_write_locked=lambda: self._emergency_lock,
            get_hw_busy=self._hw_busy_reason,
            on_add_to_main_plot=self._on_manual_add_to_main_plot,
            on_save=lambda points: self.by_hand.save(points),
            get_current_lamp=lambda: find_lamp(self.lamps, self.lamp_combo.currentText()),
            on_reset_outcome=self._note_reset_outcome,
            on_written=self._on_written,
            on_write_failed=self._on_write_failed,
            on_switched_off=self._say_it_is_off_for_the_anode,
            on_stop_the_run=self._stop_the_run_of_another_tab,
            a_test_follows=lambda: self.health_tab.waits_for_its_preheat,
            get_lamp_id=lambda: self.lamp_panel.typed_id(),
        )
        self.by_hand = SavedByHand(
            self, self.manual_tab, self.srk, self.records, lamps=lambda: self.lamps,
            lamp_on_the_panel=self._lamp_on_the_panel, labels_of=self.run_labels.of_tube,
            save=self._save_and_display_measurement, may_be_filed=self._may_be_filed)
        self.save_manual_btn.clicked.connect(self.by_hand.save_what_is_chosen)
        return self.manual_tab

    def _on_manual_add_to_main_plot(self, manual_points: List[Dict]) -> None:
        """Callback when Manual tab adds points to main plot."""
        pm = self.plot_mgr
        next_series_id = max((p.get("series_id", 0) for p in pm.points), default=0) + 1
        of_tube = self._tube_of_the_manual_points()
        for p in manual_points:
            pt = {**p, **of_tube}
            pt["series_id"] = next_series_id
            pm.points.append(pt)
        pm.series_labels[next_series_id] = t('manual.Series_name', count=len(manual_points))
        pm.refresh_lamp_combos(keep_choice=True)
        pm.refresh_ug2_combos(pm.points, keep_choice=True)
        pm.invalidate_cache()
        pm.render_all()
        self._widen_axes_to(manual_points)
        self.tabs.setCurrentIndex(0)

    def _may_be_filed(self) -> bool:
        """Whether a measurement may be filed under the ID of the panel: asked
        while nobody has given the lamp one."""
        return self.lamp_panel.may_be_filed(
            t('msg.Save'), t('msg.No_lamp_id_of_a_record', id=self.lamp_panel.lamp_id()))

    def _lamp_on_the_panel(self) -> Lamp:
        return self.lamp_combo.currentText(), self.lamp_panel.lamp_id()

    def _tube_of_the_manual_points(self) -> Dict[str, str]:
        """The tube and the lamp the points of the Manual tab were taken on,
        as a series shown from Compare carries them: left to the selector
        they went into a report of the tube chosen next. Points taken on
        several lamps are of no one of them."""
        lamps = self.manual_tab.lamps_of_points()
        if len(lamps) != 1:
            return {}
        (tube, lamp_id), = lamps
        return {"lamp_type": tube, "lamp_id": lamp_id}

    def _build_connection_group(self) -> QGroupBox:
        box = QGroupBox(t('conn.Connection'))
        layout = QVBoxLayout(box)
        apply_tight(layout)
        row1 = QHBoxLayout()
        self.port_combo = QComboBox()
        self.port_combo.setToolTip(t("tip.Port_combo"))
        self.refresh_ports_btn = QPushButton(t('conn.Refresh'))
        self.refresh_ports_btn.setToolTip(t('tip.Refresh_ports'))
        self.refresh_ports_btn.clicked.connect(self._refresh_ports)
        self.test_port_btn = QPushButton(t('conn.Check_COM'))
        self.test_port_btn.setToolTip(t('tip.Check_COM'))
        self.test_port_btn.clicked.connect(self._check_com)
        self.trace_checkbox = QCheckBox(t('conn.Trace_COM'))
        self.trace_checkbox.setToolTip(t('tip.Trace_COM'))
        self.trace_checkbox.stateChanged.connect(self._toggle_trace)
        self.connect_btn = QPushButton(t('conn.Connect'))
        self.connect_btn.setToolTip(t('tip.Connect'))
        self.connect_btn.clicked.connect(self._toggle_connection)
        self.simulator_btn = QPushButton(t('conn.Simulator'))
        self.simulator_btn.setToolTip(t('tip.Simulator'))
        self.simulator_btn.clicked.connect(self._open_simulator_panel)
        self.port_combo.setMaximumWidth(self.port_combo.fontMetrics().horizontalAdvance('M') * 10 + 30)
        row1.addWidget(self.port_combo)
        row1.addWidget(self.refresh_ports_btn)
        row1.addWidget(self.test_port_btn)
        row1.addWidget(self.connect_btn)
        row1.addWidget(self.trace_checkbox)
        row1.addWidget(self.simulator_btn)
        layout.addLayout(row1)
        return box

    def _open_simulator_panel(self) -> None:
        """Show the simulated instrument's panel, keeping the one dialog.

        Not modal and kept on the window: a tube is changed, a fault armed
        or the wire watched while a scan is running, which is the whole
        reason the panel exists. The import is local so a session that never
        opens it does not pay for the module.
        """
        from app.simulator_panel import SimulatorPanel

        if self._simulator_panel is None:
            self._simulator_panel = SimulatorPanel(self)
        self._simulator_panel.show()
        self._simulator_panel.raise_()

    def _build_lamp_group(self) -> LampPanel:
        self.lamp_panel = LampPanel(
            name_label=t("lamp.Measurement_name"),
            show_name=True,
        )
        self.lamp_panel.tube_changed.connect(self._apply_lamp)
        self.lamp_panel.lamp_id_changed.connect(self._another_id_was_typed)
        self.lamp_panel.anode_changed.connect(self._on_anode_changed)

        self.lamp_combo = self.lamp_panel.tube_combo
        self.lamp_id_edit = self.lamp_panel.lamp_id_edit
        self.measurement_name_edit = self.lamp_panel.name_edit
        self.socket_label = self.lamp_panel.socket_label
        self.mode_label = self.lamp_panel.mode_label
        self.anode_group = self.lamp_panel.anode_group
        self.anode_1 = self.lamp_panel.anode_1
        self.anode_2 = self.lamp_panel.anode_2
        return self.lamp_panel

    def _build_ranges_group(self) -> QGroupBox:
        box = QGroupBox(t('scan.Scan_ranges'))
        layout = QFormLayout(box)
        apply_tight(layout)
        self._build_ua_ug1_ranges(layout)
        self._build_ug2_mode_and_range(layout)
        self._build_power_dissipation_row(layout)
        return box

    def _build_ua_ug1_ranges(self, layout: QFormLayout) -> None:
        self.ua_start = NumberField()
        self.ua_stop = NumberField()
        self.ua_step = NumberField()
        self.ug1_start = NumberField()
        self.ug1_stop = NumberField()
        self.ug1_step = NumberField()
        self.ug2_start = NumberField()
        self.ug2_stop = NumberField()
        self.ug2_step = NumberField()

        for w in (self.ua_start, self.ua_stop, self.ua_step, self.ug2_start, self.ug2_stop, self.ug2_step):
            w.setDecimals(1)
            w.setRange(0, 300)
        for w in (self.ug1_start, self.ug1_stop):
            w.setDecimals(1)
            w.setRange(-50, 0)
        self.ug1_step.setDecimals(1)
        self.ug1_step.setRange(0, 20)

        self.ua_step.setValue(10)
        self.ug2_step.setValue(10)
        self.ua_start.setToolTip(t("tip.Scan_ua_start"))
        self.ua_stop.setToolTip(t("tip.Scan_ua_stop"))
        self.ua_step.setToolTip(t("tip.Scan_ua_step"))
        self.ug1_start.setToolTip(t("tip.Scan_ug1_start"))
        self.ug1_stop.setToolTip(t("tip.Scan_ug1_stop"))
        self.ug1_step.setToolTip(t(
            "tip.Scan_ug1_step", usual=f"{SCAN_UG1_STEP_V:g}", ia=f"{SMALL_IA_AT_REST_MA:g}",
            small=f"{SCAN_UG1_STEP_SMALL_IA_V:g}"))
        self.ug2_start.setToolTip(t("tip.Scan_ug2_start"))
        self.ug2_stop.setToolTip(t("tip.Scan_ug2_stop"))
        self.ug2_step.setToolTip(t("tip.Scan_ug2_step"))

        ua_row = QHBoxLayout()
        ua_row.addWidget(QLabel(t('scan.Min')))
        ua_row.addWidget(self.ua_start)
        ua_row.addWidget(QLabel(t('scan.Max')))
        ua_row.addWidget(self.ua_stop)
        ua_row.addWidget(QLabel(t('scan.Step')))
        ua_row.addWidget(self.ua_step)
        layout.addRow(t("common.Label_unit_colon", label=t("common.Ua"), unit=t("common.V")), ua_row)

        ug1_row = QHBoxLayout()
        ug1_row.addWidget(QLabel(t('scan.Min')))
        ug1_row.addWidget(self.ug1_start)
        ug1_row.addWidget(QLabel(t('scan.Max')))
        ug1_row.addWidget(self.ug1_stop)
        ug1_row.addWidget(QLabel(t('scan.Step')))
        ug1_row.addWidget(self.ug1_step)
        layout.addRow(t("common.Label_unit_colon", label=t("common.Ug1"), unit=t("common.V")), ug1_row)

    def _build_ug2_mode_and_range(self, layout: QFormLayout) -> None:
        self.ug2_scan_mode_group = QButtonGroup(self)
        self.ug2_sweep_radio = QRadioButton(t('scan.Sweep'))
        self.ug2_track_radio = QRadioButton(t('scan.Track_Ua'))
        self.ug2_sweep_radio.setToolTip(t('tip.Sweep_Ug2'))
        self.ug2_track_radio.setToolTip(t('tip.Track_Ug2'))
        self.ug2_sweep_radio.setChecked(True)
        self.ug2_scan_mode_group.addButton(self.ug2_sweep_radio, 0)
        self.ug2_scan_mode_group.addButton(self.ug2_track_radio, 1)
        self.ug2_offset = make_double_spinbox(
            min_val=-100, max_val=100, value=0,
            decimals=1,
            tooltip_key="tip.Scan_ug2_offset",
        )
        self.ug2_offset.setEnabled(False)
        self.ug2_scan_mode_group.idClicked.connect(self._on_ug2_scan_mode_changed)

        self.pa_over_pct = make_double_spinbox(
            min_val=0, max_val=200, value=self.app_config.scan_pa_over_pct,
            decimals=0, suffix=" %", fixed_width=65,
            tooltip_key="tip.Pa_over",
        )

        self.pig2_over_pct = make_double_spinbox(
            min_val=0, max_val=200, value=self.app_config.scan_pig2_over_pct,
            decimals=0, suffix=" %", fixed_width=65,
            tooltip_key="tip.Pg2_over",
        )

        ug2_mode_row = QHBoxLayout()
        ug2_mode_row.addWidget(self.ug2_sweep_radio)
        ug2_mode_row.addWidget(self.ug2_track_radio)
        ug2_mode_row.addWidget(self.ug2_offset)
        self._ug2_offset_v_label = QLabel(t('common.V'))
        ug2_mode_row.addWidget(self._ug2_offset_v_label)
        ug2_mode_row.addStretch(1)
        self._ug2_mode_label = QLabel(t('scan.Ug2_mode'))
        layout.addRow(self._ug2_mode_label, ug2_mode_row)

        ug2_row = QHBoxLayout()
        self._ug2_range_min_label = QLabel(t('scan.Min'))
        self._ug2_range_max_label = QLabel(t('scan.Max'))
        self._ug2_range_step_label = QLabel(t('scan.Step'))
        ug2_row.addWidget(self._ug2_range_min_label)
        ug2_row.addWidget(self.ug2_start)
        ug2_row.addWidget(self._ug2_range_max_label)
        ug2_row.addWidget(self.ug2_stop)
        ug2_row.addWidget(self._ug2_range_step_label)
        ug2_row.addWidget(self.ug2_step)
        self._ug2_range_label = QLabel(
            t('common.Label_unit_colon', label=t('common.Ug2'), unit=t('common.V'))
        )
        layout.addRow(self._ug2_range_label, ug2_row)

    def _build_power_dissipation_row(self, layout: QFormLayout) -> None:
        p_row = QHBoxLayout()
        self._pa_over_label = QLabel(t('scan.Pa_over'))
        p_row.addWidget(self._pa_over_label)
        p_row.addWidget(self.pa_over_pct)
        self._pg2_over_label = QLabel(t('scan.Pg2_over'))
        p_row.addWidget(self._pg2_over_label)
        p_row.addWidget(self.pig2_over_pct)
        p_row.addStretch(1)
        layout.addRow(p_row)

    def _set_ug2_visibility(self, visible: bool) -> None:
        """Show/hide all Ug2-related controls (for triode vs pentode)."""
        # Scan range row: Ug2 start/stop/step
        for w in (self._ug2_range_label, self._ug2_range_min_label,
                  self._ug2_range_max_label, self._ug2_range_step_label,
                  self.ug2_start, self.ug2_stop, self.ug2_step):
            w.setVisible(visible)
        # Scan mode row: Sweep/Track radio, offset, Pg2 over (keep Pa_over visible)
        for w in (self._ug2_mode_label, self.ug2_sweep_radio,
                  self.ug2_track_radio, self.ug2_offset,
                  self._ug2_offset_v_label,
                  self._pg2_over_label, self.pig2_over_pct):
            w.setVisible(visible)
        # Zone: Ug2 label and spinbox
        self._zone_ug2_label.setVisible(visible)
        self.zone_ug2.setVisible(visible)
        # Plot options: Ug2 mode radios (display/calc combos stay visible always)
        for w in (self._plot_ug2_mode_label, self.ug2_mode_series,
                  self.ug2_mode_color):
            w.setVisible(visible)

    def _on_ug2_scan_mode_changed(self, mode_id: int) -> None:
        is_sweep = mode_id == 0
        self.ug2_start.setEnabled(is_sweep)
        self.ug2_stop.setEnabled(is_sweep)
        self.ug2_step.setEnabled(is_sweep)
        self.ug2_offset.setEnabled(not is_sweep)
        self.zone_ug2.setEnabled(is_sweep)

    def _build_plot_options_group(self) -> QGroupBox:
        box = QGroupBox(t('plot.Plot_options'))
        vlayout = QVBoxLayout(box)
        self._build_plot_style_dialog()
        vlayout.addLayout(self._build_plot_row_selectors())
        vlayout.addLayout(self._build_plot_row_axes())
        vlayout.addLayout(self._build_plot_row_limits())
        vlayout.addLayout(self._build_plot_row_loadline())
        return box

    def _build_plot_style_dialog(self) -> None:
        """The "View" window, whose controls stand among those of the main
        window by their names: the plots are drawn anew as they change."""
        dialog = self.plot_style_dialog = PlotStyleDialog(
            self, view_defaults(self.app_config))
        self.plot_line_width = dialog.line_width
        self.overlay_pen_style = dialog.overlay_pen_style
        self.series_markers_cb = dialog.markers_cb
        self.series_marker_size = dialog.marker_size
        self.heatmap_cmap_combo = dialog.cmap_combo
        self.heatmap_lock_cb = dialog.lock_cb
        self.legend_toggle_btn = dialog.legend_btn
        # the width and the line of the first tube are read by the
        # three plots of lines
        dialog.line_width.valueChanged.connect(self._rerender_line_plots)
        dialog.overlay_pen_style.currentIndexChanged.connect(
            self._rerender_line_plots)
        dialog.markers_cb.toggled.connect(self._rerender_line_plots)
        dialog.marker_size.valueChanged.connect(self._rerender_line_plots)
        dialog.cmap_combo.currentIndexChanged.connect(
            self._on_heatmap_colormap_changed)
        dialog.lock_cb.toggled.connect(self._on_heatmap_lock_toggled)
        dialog.legend_btn.clicked.connect(self._toggle_legend)
        dialog.changed.connect(self._on_plot_look_changed)
        dialog.was_reset.connect(self._on_plot_look_reset)
        dialog.defaults_wanted.connect(self._on_plot_defaults_wanted)

    def _show_plot_style(self) -> None:
        """Open the "View" window beside the plots; it stays open while
        the plots are worked with."""
        self.plot_style_dialog.show()
        self.plot_style_dialog.raise_()
        self.plot_style_dialog.activateWindow()

    def _on_plot_look_changed(self) -> None:
        self.plot_mgr.apply_look()

    def _on_plot_defaults_wanted(self) -> None:
        """Write the choices of the "View" window to their config file
        as the defaults the program starts with — after the user
        confirmed it, and telling them when it could not be done."""
        dialog = self.plot_style_dialog
        title = t('plot.View_save_defaults')
        asked = QMessageBox.question(
            dialog, title, t('plot.View_save_defaults_ask'),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        if asked != QMessageBox.StandardButton.Yes:
            return
        defaults = dialog.current_defaults()
        values = defaults.to_config()
        try:
            save_view_settings(values)
        except (OSError, ValueError) as exc:
            log.exception("Failed to write the defaults of the View window")
            QMessageBox.warning(
                dialog, title,
                t('plot.View_save_defaults_failed', error=failure_text(exc)))
            return
        # the running program has the defaults of its file now
        for name, value in values.items():
            setattr(self.app_config, name, value)
        dialog.set_defaults(defaults)

    def _on_plot_look_reset(self) -> None:
        """A reset puts back every choice of the window, the hidden
        legend among them."""
        self.plot_mgr.show_legend()

    def _build_plot_row_selectors(self) -> QHBoxLayout:
        """Row 0: lamp & Ug2 display/calc selectors."""
        row = QHBoxLayout()
        self._source_label = QLabel(t('plot.Lamps'))
        self.lamp_display_combo = CheckableComboBox(placeholder="")
        self.lamp_display_combo.setToolTip(t('tip.Lamp_display_combo'))
        prefer_width(self.lamp_display_combo, self.LAMP_COMBO_MIN_W, self.LAMP_COMBO_W, self.LAMP_COMBO_MAX_W)
        self._calc_lamp_label = QLabel(t('plot.Lamp_calc'))
        self.lamp_calc_combo = QComboBox()
        self.lamp_calc_combo.setToolTip(t("tip.Lamp_calc_combo"))
        prefer_width(self.lamp_calc_combo, self.LAMP_COMBO_MIN_W, self.LAMP_COMBO_W, self.LAMP_COMBO_MAX_W)

        self._ug2_display_label = QLabel(t('common.Label_colon', label=t('common.Ug2')))
        self.ug2_display_combo = CheckableComboBox(placeholder="")
        self.ug2_display_combo.setToolTip(t('tip.Ug2_display_combo'))
        prefer_width(self.ug2_display_combo, self.UG2_DISPLAY_MIN_W, self.UG2_DISPLAY_W, self.UG2_DISPLAY_MAX_W)
        self._ug2_calc_label = QLabel(t('plot.Ug2_calc'))
        self.ug2_calc_combo = QComboBox()
        self.ug2_calc_combo.setToolTip(t("tip.Ug2_calc_combo"))
        prefer_width(self.ug2_calc_combo, self.UG2_CALC_MIN_W, self.UG2_CALC_W, self.UG2_CALC_MAX_W)

        row.addWidget(self._source_label)
        row.addWidget(self.lamp_display_combo)
        row.addWidget(self._ug2_display_label)
        row.addWidget(self.ug2_display_combo)
        row.addSpacing(self.SECTION_SPACING)
        row.addWidget(self._calc_lamp_label)
        row.addWidget(self.lamp_calc_combo)
        row.addWidget(self._ug2_calc_label)
        row.addWidget(self.ug2_calc_combo)
        row.addStretch(1)
        self.clear_plot_btn = QPushButton(t('plot.Clear'))
        self.clear_plot_btn.setToolTip(t('tip.Clear_plot'))
        self.clear_plot_btn.clicked.connect(self._clear_all_plots)
        row.addWidget(self.clear_plot_btn)
        return row

    def _build_plot_row_axes(self) -> QHBoxLayout:
        """Row 1: what is plotted and in which axes — Ug2 mode, Ia axis,
        auto-range buttons, legend. Drawing style lives in row 3."""
        row = QHBoxLayout()
        self.ug2_mode_group = QButtonGroup(self)
        self.ug2_mode_series = QRadioButton(t('plot.Ug2_as_series'))
        self.ug2_mode_series.setToolTip(t('tip.Ug2_as_series'))
        self.ug2_mode_color = QRadioButton(t('plot.Ug2_as_color'))
        self.ug2_mode_color.setToolTip(t('tip.Ug2_as_color'))
        self.ug2_mode_color.setChecked(True)
        self.ug2_mode_group.addButton(self.ug2_mode_series)
        self.ug2_mode_group.addButton(self.ug2_mode_color)
        # one switch of the pair is two signals; one of them redraws
        # the three plots the mode colours
        self.ug2_mode_series.toggled.connect(self._rerender_line_plots)

        self.ia_max_input = make_double_spinbox(
            min_val=1, max_val=2000, value=self.app_config.plot_ia_max,
            decimals=0,
            tooltip_key="tip.Ia_max_axis",
            on_change=self._update_ia_axis,
        )
        self.ia_max_auto_btn = QPushButton(t('plot.Auto_Ia'))
        self.ia_max_auto_btn.setToolTip(t('tip.Auto_Ia'))
        self.ia_max_auto_btn.clicked.connect(self._auto_ia_axis)

        self._plot_ug2_mode_label = QLabel(t('plot.Ug2_mode'))
        row.addWidget(self._plot_ug2_mode_label)
        row.addWidget(self.ug2_mode_series)
        row.addWidget(self.ug2_mode_color)
        row.addSpacing(self.CONTROL_SPACING)
        row.addWidget(QLabel(t('plot.Ia_max')))
        row.addWidget(self.ia_max_input)
        row.addWidget(self.ia_max_auto_btn)
        row.addSpacing(self.CONTROL_SPACING)
        self.ua_auto_btn = QPushButton(t('plot.Auto_U'))
        self.ua_auto_btn.setToolTip(t('tip.Auto_U'))
        self.ua_auto_btn.clicked.connect(self._auto_ua_axis)
        row.addWidget(self.ua_auto_btn)
        row.addStretch(1)
        return row

    def _build_plot_row_limits(self) -> QHBoxLayout:
        """Row 2: Pa_max, Ua_max, Ia_max limit checkboxes with spinboxes."""
        row = QHBoxLayout()
        self.pa_max_cb = QCheckBox(t('plot.Pa_max'))
        self.pa_max_cb.setChecked(False)
        self.pa_max_cb.setToolTip(t('tip.Pa_max'))
        self.pa_max_cb.toggled.connect(self._rerender_2d_pa)
        self.pa_max_input = make_double_spinbox(
            min_val=0.1, max_val=999.0, value=12.5,
            step=0.5, decimals=2, suffix=" W",
            fixed_width=self.MEDIUM_SPIN_W,
            tooltip_key="tip.Pa_max_value",
            on_change=self._rerender_2d_pa,
        )
        self.pa_max_input.setEnabled(False)
        self.pa_max_cb.toggled.connect(self.pa_max_input.setEnabled)
        row.addWidget(self.pa_max_cb)
        row.addWidget(self.pa_max_input)
        row.addSpacing(self.CONTROL_SPACING)
        self.pg2_max_cb = QCheckBox(t('plot.Pg2_max'))
        self.pg2_max_cb.setChecked(False)
        self.pg2_max_cb.setToolTip(t('tip.Pg2_max'))
        self.pg2_max_cb.toggled.connect(self._rerender_2d_pa)
        self.pg2_max_input = make_double_spinbox(
            min_val=0.1, max_val=99.0, value=2.0,
            step=0.5, decimals=2, suffix=" W",
            fixed_width=self.MEDIUM_SPIN_W,
            tooltip_key="tip.Pg2_max_value",
            on_change=self._rerender_2d_pa,
        )
        self.pg2_max_input.setEnabled(False)
        self.pg2_max_cb.toggled.connect(self.pg2_max_input.setEnabled)
        row.addWidget(self.pg2_max_cb)
        row.addWidget(self.pg2_max_input)
        row.addSpacing(self.CONTROL_SPACING)
        self.ua_max_cb = QCheckBox(t('plot.Ua_max'))
        self.ua_max_cb.setChecked(False)
        self.ua_max_cb.setToolTip(t('tip.Ua_max'))
        self.ua_max_cb.toggled.connect(self._rerender_2d)
        self.ua_max_input = make_double_spinbox(
            min_val=1, max_val=1000, value=DEFAULT_UB_V,
            step=10, decimals=0, suffix=" V",
            fixed_width=self.MEDIUM_SPIN_W,
            tooltip_key="tip.Ua_max_value",
            on_change=self._rerender_2d,
        )
        self.ua_max_input.setEnabled(False)
        self.ua_max_cb.toggled.connect(self.ua_max_input.setEnabled)
        row.addWidget(self.ua_max_cb)
        row.addWidget(self.ua_max_input)
        row.addSpacing(self.CONTROL_SPACING)
        self.ia_max_limit_cb = QCheckBox(t('plot.Ia_max_limit'))
        self.ia_max_limit_cb.setChecked(False)
        self.ia_max_limit_cb.setToolTip(t('tip.Ia_max_limit'))
        self.ia_max_limit_cb.toggled.connect(self._rerender_2d)
        self.ia_max_limit_input = make_double_spinbox(
            min_val=1, max_val=2000, value=75,
            step=5, decimals=0, suffix=" mA",
            fixed_width=self.WIDE_SPIN_W,
            tooltip_key="tip.Ia_max_value",
            on_change=self._rerender_2d,
        )
        self.ia_max_limit_input.setEnabled(False)
        self.ia_max_limit_cb.toggled.connect(self.ia_max_limit_input.setEnabled)
        row.addWidget(self.ia_max_limit_cb)
        row.addWidget(self.ia_max_limit_input)
        row.addSpacing(self.CONTROL_SPACING)
        self.model_btn = QPushButton(t('plot.Model'))
        self.model_btn.setToolTip(t('tip.Model_dialog'))
        self.model_btn.clicked.connect(self._show_model_dialog)
        row.addWidget(self.model_btn)
        row.addStretch(1)
        return row

    def _build_plot_row_loadline(self) -> QHBoxLayout:
        """Row 3: working line + how the plots are drawn (curve width,
        overlay pen, heatmap palette). Row 1 stayed crowded while this one
        held two controls, and the drawing-style group is the part of it
        that never answers "what is plotted", only "how"."""
        row = QHBoxLayout()
        # The line source is the amp panel (WorkingLineController);
        # the plot keeps the visibility checkbox and the distortion
        # dialog button. The Ub/Ra/Ug1/Sw spins are removed (they
        # duplicated the panel; every tick did a FULL re-render —
        # baseline bench: 446 ms/tick).
        self.load_line_cb = QCheckBox(t('plot.Load_line'))
        self.load_line_cb.setChecked(False)
        self.load_line_cb.setToolTip(t('tip.Load_line'))
        self.ra_sweep_btn = QPushButton(t('plot.Ra_sweep'))
        self.ra_sweep_btn.setToolTip(t('tip.Ra_sweep'))
        self.ra_sweep_btn.setEnabled(False)
        self.load_line_cb.toggled.connect(self.ra_sweep_btn.setEnabled)

        row.addWidget(self.load_line_cb)
        row.addSpacing(self.TIGHT_SPACING)
        row.addWidget(self.ra_sweep_btn)
        row.addSpacing(self.SECTION_SPACING)
        # how the plots are drawn — lines, markers, curve labels,
        # colours, grid, legend — is tuned in a window of its own, live
        self.plot_style_btn = QPushButton(t('plot.View_btn'))
        self.plot_style_btn.setToolTip(t('tip.View_btn'))
        self.plot_style_btn.clicked.connect(self._show_plot_style)
        row.addWidget(self.plot_style_btn)
        row.addStretch(1)
        return row

    def _build_preheat_group(self) -> QGroupBox:
        box = QGroupBox(t('heat.Heater_preheat'))
        layout = QFormLayout(box)
        apply_tight(layout)
        self.preheat_target = QLabel(t('heat.Recommended'))
        self.preheat_seconds = make_int_spinbox(
            min_val=0, max_val=3600, value=120,
            tooltip_key="tip.Warmup_seconds",
        )
        # keyboard_tracking=False: on_change commands the heater — typing
        # "12.6" must not send the intermediate 1 and 12 to the tube
        self.uh_input = make_double_spinbox(
            min_val=0, max_val=20, value=0,
            step=0.1, decimals=1,
            tooltip_key="tip.Heater_uh_target",
            on_change=self._on_uh_changed,
            keyboard_tracking=False,
        )
        # (in hundredths, as the tester takes it: with tenths alone a tube of
        # 0.15 A was heated by 0.2, a third above its card)
        self.ih_input = make_double_spinbox(
            min_val=0, max_val=5, value=0,
            step=0.01, decimals=2,
            tooltip_key="tip.Heater_ih_target",
            on_change=self._on_ih_changed,
            keyboard_tracking=False,
        )
        self.preheat_enabled = QCheckBox(t('heat.Enable_preheat'))
        self.preheat_enabled.setToolTip(t('tip.Enable_preheat'))
        self.preheat_enabled.setChecked(True)
        self.heater_row = HeaterRow()
        self.warm_up = WarmUp(longest_s=self.preheat_seconds.maximum())
        self.preheat_start_btn = QPushButton(t('heat.Start_preheat'))
        self.preheat_start_btn.setToolTip(t('tip.Start_preheat'))
        self.preheat_start_btn.clicked.connect(self._start_preheat)
        self.preheat_stop_btn = QPushButton(t('heat.Stop'))
        self.preheat_stop_btn.setToolTip(t('tip.Stop_preheat'))
        self.preheat_stop_btn.clicked.connect(self._stop_preheat)

        target_row = QHBoxLayout()
        target_row.addWidget(self.preheat_target)
        target_row.addSpacing(self.CONTROL_SPACING)
        target_row.addWidget(QLabel(t('common.Label_unit_colon', label=t('common.Ih'), unit=t('common.A'))))
        target_row.addWidget(self.ih_input)
        target_row.addSpacing(self.CONTROL_SPACING)
        target_row.addWidget(QLabel(t('common.Label_unit_colon', label=t('common.Uh'), unit=t('common.V'))))
        target_row.addWidget(self.uh_input)
        target_row.addSpacing(self.CONTROL_SPACING)
        target_row.addWidget(QLabel(t('heat.Warmup_s')))
        target_row.addWidget(self.preheat_seconds)
        target_row.addStretch(1)
        layout.addRow(t('heat.Target'), target_row)
        layout.addRow(self.heater_row.line)
        btns = QHBoxLayout()
        btns.addWidget(self.preheat_enabled)
        btns.addWidget(self.preheat_start_btn)
        btns.addWidget(self.preheat_stop_btn)
        btns.addWidget(self.heater_row.progress, 1)
        layout.addRow(btns)
        return box

    def _build_zone_group(self) -> QGroupBox:
        box = QGroupBox(t('zone.SRK_zone'))
        layout = QFormLayout(box)
        apply_tight(layout)
        self.zone_ua_min = NumberField()
        self.zone_ua_max = NumberField()
        self.zone_ug1_min = NumberField()
        self.zone_ug1_max = NumberField()
        self.zone_ug2 = NumberField()
        for w in (self.zone_ua_min, self.zone_ua_max, self.zone_ug2):
            w.setDecimals(1)
            w.setRange(0, 300)
        for w in (self.zone_ug1_min, self.zone_ug1_max):
            w.setDecimals(1)
            w.setRange(-50, 0)
        self.zone_ug2.setValue(100)
        self.zone_ua_min.setToolTip(t("tip.Zone_ua_min"))
        self.zone_ua_max.setToolTip(t("tip.Zone_ua_max"))
        self.zone_ug1_min.setToolTip(t("tip.Zone_ug1_min"))
        self.zone_ug1_max.setToolTip(t("tip.Zone_ug1_max"))
        self.zone_ug2.setToolTip(t("tip.Zone_ug2"))
        for bound in (self.zone_ua_min, self.zone_ua_max):
            bound.valueChanged.connect(self._redraw_the_zone)

        self.srk_label = QLabel()
        self._show_srk_line(t("srk.label_srk_none"))
        self.quality_label = OneLineLabel("")
        self.quality_label.setStyleSheet(STYLE_BOLD)
        ua_row = QHBoxLayout()
        ua_row.addWidget(QLabel(t('scan.Min')))
        ua_row.addWidget(self.zone_ua_min)
        ua_row.addWidget(QLabel(t('scan.Max')))
        ua_row.addWidget(self.zone_ua_max)
        layout.addRow(t("common.Label_unit_colon", label=t("common.Ua"), unit=t("common.V")), ua_row)

        ug1_row = QHBoxLayout()
        ug1_row.addWidget(QLabel(t('scan.Min')))
        ug1_row.addWidget(self.zone_ug1_min)
        ug1_row.addWidget(QLabel(t('scan.Max')))
        ug1_row.addWidget(self.zone_ug1_max)
        layout.addRow(t("common.Label_unit_colon", label=t("common.Ug1"), unit=t("common.V")), ug1_row)

        # Ug2 + N + Measure checkbox on one row
        ug2_row = QHBoxLayout()
        self._zone_ug2_label = QLabel(t('common.Label_colon', label=t('common.Ug2')))
        ug2_row.addWidget(self._zone_ug2_label)
        ug2_row.addWidget(self.zone_ug2)
        ug2_row.addSpacing(8)
        ug2_row.addWidget(QLabel(t('common.Label_colon', label=t('common.N'))))
        self.srk_repeats = make_int_spinbox(
            min_val=1, max_val=50, value=1,
            fixed_width=45,
            tooltip_key="tip.SRK_repeats",
        )
        ug2_row.addWidget(self.srk_repeats)
        ug2_row.addSpacing(8)
        # Option to measure SRK separately after scan
        self.srk_measure_separately = QCheckBox(t('zone.Measure'))
        self.srk_measure_separately.setToolTip(t('tip.SRK_measure_separately'))
        ug2_row.addWidget(self.srk_measure_separately)
        ug2_row.addSpacing(8)
        # Option to sweep Ug1 with step for higher precision
        self.srk_sweep_cb = QCheckBox(t('zone.Sweep'))
        self.srk_sweep_cb.setToolTip(t('tip.SRK_sweep', step=f"{self.app_config.srk_ug1_step:g}",
                                       samples=self.app_config.srk_samples))
        ug2_row.addWidget(self.srk_sweep_cb)
        # (the verdict here: beside the line of S, R and K it cut the figures of
        # the card off its end)
        ug2_row.addSpacing(8)
        ug2_row.addWidget(self.quality_label)
        ug2_row.addStretch(1)
        layout.addRow(ug2_row)

        # SRK label + buttons on one row
        srk_row = QHBoxLayout()
        srk_row.addWidget(self.srk_label)
        srk_row.addStretch(1)
        self.measure_srk_btn = QPushButton(t('zone.Measure'))
        fit_button_width(self.measure_srk_btn, at_least=70)
        self.measure_srk_btn.setToolTip(t("tip.Zone_measure"))
        self.measure_srk_btn.clicked.connect(self._measure_srk)
        srk_row.addWidget(self.measure_srk_btn)
        self.show_srk_points_btn = QPushButton(t('zone.More'))
        self.show_srk_points_btn.setFixedWidth(30)
        self.show_srk_points_btn.setToolTip(t('zone.Show_points'))
        self.show_srk_points_btn.clicked.connect(self._show_srk_results)
        self.show_srk_points_btn.setEnabled(False)
        srk_row.addWidget(self.show_srk_points_btn)
        self.save_manual_btn = QPushButton(t('zone.Save'))
        fit_button_width(self.save_manual_btn, at_least=50)
        self.save_manual_btn.setToolTip(t('tip.SRK_save_manual'))
        srk_row.addWidget(self.save_manual_btn)
        layout.addRow(srk_row)
        return box

    def _build_actions_group(self) -> QGroupBox:
        box = QGroupBox(t('action.Actions'))
        layout = QHBoxLayout(box)
        layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        layout.setSpacing(SPACING_NORMAL)
        self.run_btn = QPushButton(t('action.Run_scan'))
        self.run_btn.setToolTip(t('tip.Run_scan'))
        self.run_btn.clicked.connect(self._run_scan)
        self.stop_btn = QPushButton(t('action.Stop'))
        self.stop_btn.setToolTip(t('tip.Stop_scan'))
        self.stop_btn.clicked.connect(self._stop_scan)
        self.scan_progress_bar = QProgressBar()
        self.scan_progress_bar.setRange(0, 100)
        self.scan_progress_bar.setValue(0)
        self.scan_progress_bar.setMinimumWidth(120)
        self.scan_progress_bar.setAlignment(Qt.AlignCenter)
        self.scan_progress_bar.setToolTip(t('tip.Scan_progress'))
        self.ia_samples_spin = make_int_spinbox(
            min_val=1, max_val=10, value=self.app_config.scan_ia_samples,
            fixed_width=45,
            tooltip_key="tip.Samples",
        )
        self.refine_cb = QCheckBox(t('action.Refine'))
        self.refine_cb.setChecked(self.app_config.scan_refine_enabled)
        self.refine_cb.setToolTip(t('tip.Refine'))
        layout.addWidget(self.run_btn)
        layout.addWidget(self.stop_btn)
        layout.addWidget(self.scan_progress_bar, 1)
        layout.addWidget(QLabel(t('action.Samples')))
        layout.addWidget(self.ia_samples_spin)
        layout.addWidget(self.refine_cb)
        return box
