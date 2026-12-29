import dataclasses
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QShowEvent
from PySide6.QtWidgets import (
    QDialog,
    QMainWindow,
    QMessageBox,
)
# QFileDialog & list_ports kept exposed on this module's namespace because
# tests monkeypatch ``app.main_window.QFileDialog.getSaveFileName`` and
# ``app.main_window.list_ports.comports``. Runtime code reaches them
# through the mixin modules; this re-export keeps the test monkeypatch
# surface stable.
from PySide6.QtWidgets import QFileDialog  # noqa: F401  (test monkeypatch)
from serial.tools import list_ports  # noqa: F401  (test monkeypatch)

from lm19.app_config import config_problems, load_app_config, load_calibration
from lm19.config import (
    CardProblem, LampConfig, LampsFileError, find_lamp, lamps_file,
    load_device_limits, read_lamp_cards,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.measurements import measurement_folder, unreachable_folders
from lm19.safe_reset import (
    HEATER_OUTPUTS,
    PORT_ERRORS,
    ProtectionStands,
    ResetOutcome,
    UnresetOutputs,
    left_live,
    nothing_reset,
    put_on_anode,
    send_by_hand,
)
from lm19.protocol import (
    PARAM_AN,
    PARAM_IH,
    PARAM_UH,
    LM19Serial,
    encode_ih,
    encode_uh,
    setup_param_debug,
)
from app.config_text import channel_lines, config_lines, first_lines, folder_lines
from app.connection_manager import ConnectionManager
from app.export_manager import failure_text
from app.hw_ownership import (
    HW_BUSY_HEALTH, HW_BUSY_LABEL_KEYS, HW_BUSY_PREHEAT, HW_BUSY_RESET,
    HW_BUSY_SCAN, HW_BUSY_SRK, RUNS_AT_A_HEATER, no_stop_holds, nobody_else_drives, port_is_open,
)
from app.lamp_panel import (
    heater_is_on, heater_of_another_tube, heater_of_another_tube_text, read_heater_level,
    unfinished_warm_up_text,
    nothing_flows_text,
)
from app.main_window_builders import MainWindowBuilders
from app.main_window_connection import MainWindowConnection
from app.main_window_scan import MainWindowScan
from app.main_window_settings import MainWindowSettings
from app.model_words import fitted_model_label
from app.plotting.renderer import ia_axis_for as _ia_axis_for
from app.run_labels import LabelsOfTheRun
from app.scan_controller import RESET_DROPPED_PORT_CLOSED, ScanController
from app.srk_widget import NOTHING_SAID, Lamp, MeasuredOn, SrkController
from app.ui_theme import SERIES_PALETTE
from app.unexpected import note_the_unexpected, whatever_fails
from i18n_setup import available_locales, t
from lm19.calibration import CHANNEL_IH, CHANNEL_UH
from lm19.version import APP_VERSION
from lm19.scan.io import everything_read
from lm19.warm_up import HeaterLevel
from lm19.tube_model_base import model_as_measured
from app.card_questions import may_run_by_its_card
from app.status_line import ABOUT_A_REFUSAL, ABOUT_THE_CARDS, ABOUT_THE_RESET
from app.trip_words import why_nothing_is_read
from app.workers import PreheatWorker, ResetWorker, ScanWorker

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from app.plot_manager import PlotManager
    from app.simulator_panel import SimulatorPanel
    from lm19.tube_model_base import TubeModelProtocol
    from lm19.tube_sim import ScanGrid

# ── module local constants ──
# The gap a plot keeps at its right edge, in pixels, and the mark the
# class of the plots carries once its constructor gives that gap.
_PLOT_RIGHT_MARGIN = 4
_RIGHT_MARGIN_GIVEN = "_right_margin_given"
# How often a refusal of a control's setpoint asks whether the run that
# held the tester has let it go (then the refusal leaves the status line).
_REFUSAL_POLL_MS = 500
# A field of the heater that is being turned has come to rest.
_HEATER_FIELD_RESTS_MS = 300


def _give_plots_a_right_margin() -> None:
    """Make every plot built from now on keep a gap at its right edge.

    The stock margins of a plot (1, 1, 1, 1) leave none where the right
    axis is hidden, and the plot looks clipped. The constructor of the
    plots is wrapped ONCE per process: a second window wrapping the
    wrapper again would make every plot pass through a chain that grows
    with each window built.
    """
    if getattr(pg.PlotItem, _RIGHT_MARGIN_GIVEN, False):
        return
    stock_init = pg.PlotItem.__init__

    def with_right_margin(plot_item: pg.PlotItem, *args: object, **kwargs: object) -> None:
        stock_init(plot_item, *args, **kwargs)
        left, top, right, bottom = plot_item.layout.getContentsMargins()
        plot_item.layout.setContentsMargins(
            left, top, max(right, _PLOT_RIGHT_MARGIN), bottom)

    pg.PlotItem.__init__ = with_right_margin
    setattr(pg.PlotItem, _RIGHT_MARGIN_GIVEN, True)


def _add_a_model(plots: "PlotManager", model: "TubeModelProtocol", grid: "ScanGrid", label: str, *,
                 of_series: int, topology: str, fitted_to: List[Dict]) -> List[Dict]:
    """A series of its own on the plots for a model fitted to the points
    ``fitted_to`` of the series ``of_series``, which was taken in the mode
    ``topology``; its points."""
    sid = plots.allocate_series_id()
    points = model.generate_scan(grid)
    for point in points:
        point["series_id"] = sid
    plots.points.extend(points)
    # a pentode model of a triode-connected series is kept the
    # way that series lets it be read
    plots.series_models[sid] = model_as_measured(model, topology, fitted_to)
    # the model answers for the series it was fitted to
    plots.series_model_parents[sid] = of_series
    plots.series_grids[sid] = grid
    plots.series_labels[sid] = fitted_model_label(label, model)
    plots.series_colors[sid] = SERIES_PALETTE[sid % len(SERIES_PALETTE)]
    plots.series_ug2_track[sid] = (
        model.topology == TOPOLOGY_TRIODE or grid.ug2_track_ua)
    return points


@dataclasses.dataclass(frozen=True)
class _Heating:
    """A preheat: the tube it heats, its warm-up and who asked for it."""

    tube_type: str
    warmup_s: int
    for_health: bool = False        # the Health tab, for the tube it is to test


class MainWindow(MainWindowBuilders, MainWindowConnection,
                 MainWindowSettings, MainWindowScan, QMainWindow):
    # UI layout constants
    # The selectors of the plots: as wide as the second figure while their row
    # has room, down to the first where it has none. Held at the second, they lay
    # on the labels beside them in a window of the size it opens at.
    LAMP_COMBO_MIN_W, LAMP_COMBO_W, LAMP_COMBO_MAX_W = 90, 240, 500
    UG2_DISPLAY_MIN_W, UG2_DISPLAY_W, UG2_DISPLAY_MAX_W = 60, 100, 200
    UG2_CALC_MIN_W, UG2_CALC_W, UG2_CALC_MAX_W = 60, 80, 150
    SECTION_SPACING = 15
    CONTROL_SPACING = 10
    TIGHT_SPACING = 4
    MEDIUM_SPIN_W = 80
    WIDE_SPIN_W = 90
    # How far each side of the Measure splitter may be squeezed: below
    # these the controls stop compressing and the handle stops.
    LEFT_PANEL_MIN_W = 320
    RIGHT_PANEL_MIN_W = 400

    # The window has closed, and its buttons with it.
    closed = Signal()

    @property
    def client(self) -> Optional[LM19Serial]:
        return self.conn_mgr.client

    @property
    def scan_worker(self) -> Optional[ScanWorker]:
        return self.scan_ctrl.scan_worker

    @property
    def preheat_worker(self) -> Optional[PreheatWorker]:
        return self.scan_ctrl.preheat_worker

    @property
    def reset_worker(self) -> Optional[ResetWorker]:
        return self.scan_ctrl.reset_worker

    @property
    def scan_in_progress(self) -> bool:
        return self.scan_ctrl.scan_in_progress

    @scan_in_progress.setter
    def scan_in_progress(self, value: bool) -> None:
        self.scan_ctrl.scan_in_progress = value

    @property
    def preheat_done(self) -> bool:
        return self.scan_ctrl.preheat_done

    @preheat_done.setter
    def preheat_done(self, value: bool) -> None:
        self.scan_ctrl.preheat_done = value

    @property
    def scan_total_points(self) -> int:
        return self.scan_ctrl.scan_total_points

    @scan_total_points.setter
    def scan_total_points(self, value: int) -> None:
        self.scan_ctrl.scan_total_points = value

    def __init__(self) -> None:
        super().__init__()
        pg.setConfigOption("background", "w")
        pg.setConfigOption("foreground", "k")
        _give_plots_a_right_margin()
        self.setWindowTitle(t('app.Window_title', version=APP_VERSION))
        self.resize(1200, 800)

        self.lamps: List[LampConfig] = []
        # (made when it is first opened)
        self._simulator_panel: Optional["SimulatorPanel"] = None
        self._emergency_lock = False
        # An emergency stop has sent its zeros, and the reset that asks the
        # tester after it is under way: its outcome is the answer to the stop.
        self._stop_awaits_its_answer = False
        # That it has not reached its outputs is told once: at once, where the
        # port failed under the zeros, or by that answer.
        self._stop_failure_is_told = False
        # what the resets the stop asked for have come to so far
        self._stop_answer = ResetOutcome()
        self._second_pass_timer = QTimer(self)
        self._second_pass_timer.timeout.connect(self._second_pass_of_the_stop)
        # asks whether the run a setpoint was refused for has let the tester go
        self._refusal_timer = QTimer(self)
        self._refusal_timer.timeout.connect(self._poll_refusal)
        # ... and whether the one the port is to be closed after has
        self._pending_disconnect_timer = QTimer(self)
        self._pending_disconnect_timer.timeout.connect(self._poll_pending_disconnect)
        # takes what a button has answered off the line; who drove the tester
        # when it was said, and till when it stands
        self._answer_timer = QTimer(self)
        self._answer_timer.timeout.connect(self._look_at_the_answer)
        self._answer_holds: Tuple[Optional[str], float] = (None, 0.0)
        # runs while a field of the heater is being turned: its channel and
        # the figure that waits for the end of it
        self._heater_field_timer = QTimer(self)
        self._heater_field_timer.setSingleShot(True)
        self._heater_field_timer.timeout.connect(self._send_what_the_heater_field_holds)
        self._heater_waits: Optional[Tuple[str, float]] = None
        # the port the program talks to, as it was opened
        self._open_port = ""
        self._off_for_the_anode_s = 0.0
        # The window closes, or lets the port go over a run: what the run
        # says last asks nothing of the tester any more
        self._lets_the_tester_be = False
        # The heater was stopped under a run: the reset at its end takes the
        # heater off as well
        self._heater_goes_with_the_run = False
        # The window closes, and the tester did not say whether it heats
        self._heater_is_not_known = False
        self._prev_tx: Optional[int] = None
        self._prev_rx: Optional[int] = None
        self.run_labels = LabelsOfTheRun(
            self._scan_meta_live_fields, self._build_scan_metadata,
            chosen_tube=lambda: self.lamp_combo.currentText(), scan_runs=lambda: self.scan_in_progress)
        # the preheat started last
        self._heating: Optional[_Heating] = None
        # ... what it said of itself last, and whether one the Health tab
        # asked for has run to its end
        self._preheat_said = ""
        self._warmed_for_health = False
        # the highest of the anode and the screen in the last reading, V
        self._volts_seen = 0.0
        # the channel of the heater the tester did not say whether it took it;
        # "" - there is no such doubt
        self._heater_in_doubt = ""
        self.srk = SrkController(self)
        self.srk.label_changed.connect(self._on_srk_says)
        # the tube of the S/R/K measured last, and its line; the one that
        # came with the scan on the plots
        self._srk_said: Tuple[Lamp, str] = NOTHING_SAID
        self._srk_line_of_the_scan: Optional[Tuple[Lamp, str]] = None
        self.srk.measure_btn_enabled.connect(self._on_srk_measure_btn_enabled)
        self.srk.show_points_btn_enabled.connect(self._on_srk_show_points_enabled)
        self.srk.reset_requested.connect(self._reset_outputs_after_scan)
        self.srk.measurement_ready.connect(self._on_scan_measurement)
        self.app_config = load_app_config()
        self.calibration = load_calibration()
        # Setup parameter debug logging from config
        if self.app_config.debug_params:
            log_path = Path(__file__).resolve().parents[1] / self.app_config.debug_params_file
            setup_param_debug(True, str(log_path))
        # what the card of the tube chosen says of it
        self._is_triode = False
        self._topology = TOPOLOGY_PENTODE
        self._pig2_max_val: Optional[float] = None

        self._init_connection()
        self._init_runs()
        self._unreset_outputs = UnresetOutputs()

        self._measure_splitter_fitted = False
        self._build_ui()

        from app.import_controller import ImportController
        self.import_ctrl = ImportController(
            parent_widget=self,
            compare_tab=self.compare_tab,
            tabs=self.tabs,
            get_lamps=lambda: self.lamps,
        )

        self._build_menu()
        self._load_lamps()
        self._wire_the_size_of_the_scan()
        self._refresh_ports()

    def _init_connection(self) -> None:
        """The manager of the port: owns the serial client and the poller."""
        self.conn_mgr = ConnectionManager(self.app_config, parent=self)
        self.conn_mgr.connected.connect(self._on_connected)
        self.conn_mgr.disconnected.connect(self._on_disconnected)
        self.conn_mgr.live_params.connect(self._update_live_params)
        self.conn_mgr.live_error.connect(self._on_live_params_error)
        self.conn_mgr.live_paused.connect(self._on_live_paused)
        self.conn_mgr.check_ok.connect(self._on_check_com_ok)
        self.conn_mgr.check_fail.connect(self._on_check_com_fail)
        self.conn_mgr.io_stats_updated.connect(self._on_io_stats)
        self.conn_mgr.trace_ended.connect(self._on_trace_ended)
        self.srk.poller_active.connect(self.conn_mgr.set_poller_active)

    def _init_runs(self) -> None:
        """The controller of the runs: owns the scan, preheat and reset
        workers."""
        self.scan_ctrl = ScanController(self.app_config, parent=self)
        self.scan_ctrl.scan_started.connect(self._on_scan_started)
        self.scan_ctrl.scan_progress.connect(self._on_point)
        self.scan_ctrl.scan_finished.connect(self._on_scan_finished)
        self.scan_ctrl.scan_failed.connect(self._on_scan_failed)
        self.scan_ctrl.scan_comm_error.connect(self._on_scan_comm_error)
        self.scan_ctrl.preheat_started.connect(self._on_preheat_started)
        self.scan_ctrl.preheat_progress.connect(self._on_preheat_progress)
        self.scan_ctrl.preheat_finished.connect(self._on_preheat_finished)
        self.scan_ctrl.preheat_failed.connect(self._on_preheat_failed)
        self.scan_ctrl.reset_finished.connect(self._on_reset_finished)
        self.scan_ctrl.reset_failed.connect(self._on_reset_failed)
        self.scan_ctrl.reset_outcome.connect(self._on_reset_outcome)

    def _load_lamps(self) -> None:
        """Read the cards of the tubes: at the start, and anew by the menu.

        Read anew they bring what has changed in the file and nothing else:
        the tube chosen stays chosen, and a card that reads as it did leaves
        every field as the user has it. A card with a slip in it is left out
        and named; a file that cannot be read at all leaves the cards that
        were read before."""
        self._device_limits = load_device_limits()
        try:
            lamps, problems = read_lamp_cards()
        except (OSError, LampsFileError) as exc:
            log.exception("Failed to load lamp config")
            self.warning_indicator.tell("cards", [failure_text(exc)])
            if not self.lamps:
                self._line.say_for_now(ABOUT_THE_CARDS, t('conn.No_lamp_data'))
            QMessageBox.warning(self, t('msg.Config'), t(
                'msg.Cards_file_unreadable_kept' if self.lamps else 'msg.Cards_file_unreadable',
                error=failure_text(exc), menu=t('menu.Reload_lamp_config')))
            return
        was, before = self.lamp_combo.currentText(), self.lamps
        card_before = find_lamp(before, was)
        self.lamps = lamps
        gone_here = self.lamp_panel.set_lamps(lamps, was)
        now = self.lamp_combo.currentText()
        card = find_lamp(lamps, now)
        gone: Dict[str, str] = {}
        if card is None:
            self._line.say_for_now(ABOUT_THE_CARDS, t('conn.No_lamp_data'))
        else:
            self._line.no_longer(ABOUT_THE_CARDS)
            if now != was or card_before is None:
                self._apply_lamp(now)
            elif card != card_before:
                self._take_the_changed_card(card)
            self.amplifier.take_the_changed_cards(before)
            if not was:
                self.ia_max_input.setValue(self.app_config.plot_ia_max)
            gone = {self.health_tab.refresh_lamps(): self.health_tab.tube_combo.currentText(),
                    gone_here: now}
        self._tell_of_the_cards(problems, gone)

    def _take_the_changed_card(self, card: LampConfig) -> None:
        """The card of the tube chosen reads otherwise than it did: it goes
        into the fields — but for those the user has changed since the card
        filled them, of the scan and of the stage alike."""
        self.amplifier.card.forget_the_limits_of(card.tube_type)
        # (the heater is not commanded by a card, nor by what is put back)
        with QSignalBlocker(self.uh_input), QSignalBlocker(self.ih_input):
            self._filled_by_the_card.anew(lambda: self._apply_lamp(card.tube_type))

    def tell_of_the_config(self) -> None:
        """At the start: what of the config files is not in force, and which
        folder of the data cannot be reached. (Behind the sign of the warnings
        stand the lines of the log about it.)"""
        lines = (config_lines(config_problems(available_locales()), measurement_folder())
                 + channel_lines(self.calibration.refused) + folder_lines(unreachable_folders()))
        if lines:
            QMessageBox.warning(self, t('msg.Config'), "\n\n".join(lines))

    def _tell_of_the_cards(self, problems: List[CardProblem], gone: Dict[str, str]) -> None:
        """What is wrong with the cards, by the tube and the field: in a
        dialog for those the program is without, and behind the sign of the
        warnings while the file stays so. ``gone`` — the tubes that stood
        chosen here or in Health and are in the list no more, and what stands
        there now."""
        told = {problem: t('msg.Card_problem', tube=problem.tube,
                           problem=t(f'msg.{problem.problem}', field=problem.field,
                                     value=problem.value)) for problem in problems}
        self.warning_indicator.tell("cards", list(told.values()))
        lost = [text for problem, text in told.items() if problem.card_is_lost]
        parts = []
        if lost:
            parts.append(t('msg.Cards_left_out', file=str(lamps_file()), count=len(self.lamps),
                           cards="\n".join(first_lines(lost)), menu=t('menu.Reload_lamp_config')))
        parts += [t('msg.Tube_gone_from_the_list', tube=tube, now=now)
                  for tube, now in gone.items() if tube]
        if parts:
            QMessageBox.warning(self, t('msg.Config'), "\n\n".join(parts))

    def _update_ia_axis(self, value: float) -> None:
        self.plot_renderer.apply_ia_axis(value)

    def _auto_ia_axis(self) -> None:
        if not self.plot_mgr.points:
            return
        max_ia = max((p.get("ia", 0.0) for p in self._points_an_axis_is_for()), default=0.0)
        self.ia_max_input.setValue(_ia_axis_for(max_ia))

    def _points_an_axis_is_for(self) -> List[Dict]:
        """What an axis is fitted to by its button: the curves in sight. A
        tube or a screen level a filter hides must not set the axis of what
        is left on the plot (with nothing left, all there is does)."""
        return self.plot_mgr.points_in_sight() or self.plot_mgr.points

    def _raise_ia_axis(self, ia_ma: float) -> None:
        """Raise the current axis to hold ``ia_ma``; never lowers it."""
        if ia_ma > self.ia_max_input.value():
            self.ia_max_input.setValue(_ia_axis_for(ia_ma))

    def _widen_axes_to(self, points: List[Dict]) -> None:
        """Widen the axes to hold ``points`` that have just appeared on
        the plots (a finished scan, a measurement shown from Compare, the
        points of the Manual tab, a model drawn past the data):
        an axis left at the catalogue range of the selected tube, or a
        current axis left at its default, hides what was measured
        beyond. Nothing is narrowed."""
        if not points:
            return
        ua = [p["ua"] for p in points]
        ug1 = [p["ug1"] for p in points]
        self.plot_renderer.widen_axes(
            ua=(min(ua), max(ua)), ug1=(min(ug1), max(ug1)))
        self._raise_ia_axis(max(p.get("ia", 0.0) for p in points))

    def _auto_ua_axis(self) -> None:
        if not self.plot_mgr.points:
            return
        ua_vals = [p.get("ua", 0.0) for p in self._points_an_axis_is_for() if "ua" in p]
        if not ua_vals:
            return
        ua_min = min(ua_vals)
        ua_max = max(ua_vals)
        span = ua_max - ua_min
        pad = max(5.0, span * 0.05)
        self.plot_renderer.apply_ua_axis(ua_min - pad, ua_max + pad)

    def _auto_ug1_step(self, start: float, stop: float) -> float:
        span = abs(stop - start)
        if span <= 0:
            return 0.5
        target_count = 9
        raw_step = span / target_count
        if raw_step <= 0:
            return 0.5
        magnitude = 10 ** int(math.floor(math.log10(raw_step)))
        bases = [0.5, 1.0, 2.0]
        candidates = []
        for scale in [magnitude / 10, magnitude, magnitude * 10]:
            for base in bases:
                candidates.append(base * scale)
        best = candidates[0]
        best_score = float("inf")
        for step in candidates:
            count = span / step
            score = abs(count - target_count)
            if score < best_score:
                best_score = score
                best = step
        return max(0.5, round(best, 2))

    def _start_preheat(self) -> bool:
        """The preheat of the tube chosen on this tab, with the heater its
        fields hold; True when one runs."""
        lamp = find_lamp(self.lamps, self.lamp_combo.currentText())
        if lamp is None:
            return False
        return self._heat(*self._heater_fields(),
                          _Heating(lamp.tube_type, int(self.preheat_seconds.value())))

    def _heater_fields(self) -> Tuple[float, float]:
        """The heater of the fields of this tab: its voltage or, with none,
        its current."""
        target_uh = self.uh_input.value()
        return target_uh, self.ih_input.value() if target_uh <= 0 else 0.0

    def _start_preheat_of(self, lamp: LampConfig) -> bool:
        """The preheat a Health test asks for, of the tube it is to test:
        that tab has a selector of its own, and the fields here are of the
        tube of the next scan — an EL84 tested while an ECC83 stood here
        got 12.6 V on its heater of 6.3. Of the same type the fields speak
        for it: they may hold a heater set by hand."""
        uh, ih = (self._heater_fields() if self._fields_speak_for(lamp)
                  else (lamp.uh, lamp.ih if lamp.uh <= 0 else 0.0))
        return self._heat(uh, ih, _Heating(lamp.tube_type, self._preheat_seconds_of(lamp),
                                           for_health=True))

    def _fields_speak_for(self, lamp: LampConfig) -> bool:
        """Whether the fields of this tab are of the tube of another one."""
        return lamp.tube_type == self.lamp_combo.currentText()

    def _preheat_seconds_of(self, lamp: LampConfig) -> int:
        """How long that preheat warms the tube up. Waited for by the seconds
        of its card, one of 390 s was given up as dead when its field said so
        and the card 120."""
        return int(self.preheat_seconds.value() if self._fields_speak_for(lamp)
                   else lamp.warmup_s)

    def _heat(self, target_uh: float, target_ih: float, heating: _Heating) -> bool:
        """Start a preheat; True when one runs. A refusal is told here
        (the Health tab that asked only stops waiting).

        One that a test waits for begins as the test would: with nothing on
        the tube. What the Manual tab had left there stood through the whole
        warm-up of a cold cathode, and the test took it off after that."""
        if not self.preheat_enabled.isChecked():
            QMessageBox.information(self, t('msg.Preheat'), t(
                'msg.Preheat_is_off', enable=t('heat.Enable_preheat')))
            return False
        if target_uh <= 0 and target_ih <= 0:
            QMessageBox.warning(self, t('msg.Preheat'), t('msg.Preheat_of_nothing'))
            return False
        if not self._may_drive_the_tester(HW_BUSY_PREHEAT):
            return False
        self._heating = heating
        self._warmed_for_health = False
        self.warm_up.starts_from_cold()     # (it counts for itself)
        self.scan_ctrl.start_preheat(self.client, target_uh, target_ih, heating.warmup_s,
                                     calibration=self.calibration, voltages_off=heating.for_health)
        return True

    def _preheat_target_of(self, lamp: LampConfig) -> float:
        """The level (V or A of its channel) the preheat of a Health test
        would bring the heater of *lamp* to (see ``_start_preheat_of``)."""
        uh, ih = self._heater_fields() if self._fields_speak_for(lamp) else (lamp.uh, lamp.ih)
        return uh if lamp.uh > 0 else ih

    def _watch_the_heater(self, uh: float, ih: float) -> None:
        """What the readings of the heater (V, A) say of the tube on it. Seen
        off, whoever switched it off, it has to give the tube its warm-up
        anew. What is read of it is kept (``WarmUp``): by that a tube is asked
        about, with the level and the time of its own. A preheat that runs
        counts for itself."""
        if self._heats_now() is not None:
            self.health_tab.on_heater_seen_on()
            return
        if not (heater_is_on(uh, True) or heater_is_on(ih, False)):
            self._the_heater_is_read()
            self._note_the_heater_off()
            self.health_tab.on_heater_seen_off()
            return
        if self.heater_row.look(uh, ih):
            self._the_heater_is_read()
            if self._hw_busy_reason() in RUNS_AT_A_HEATER:
                self._the_heater_is_driven_anew()
            self.health_tab.on_heater_seen_on()
        self.warm_up.look(uh, ih, of_health=self._hw_busy_reason() == HW_BUSY_HEALTH)
        heated = find_lamp(self.lamps, self._heating.tube_type) if self._heating is not None else None
        if self.preheat_done and self._warm_up_is_unfinished(heated):
            # ("warm-up ready" stood over a heater lowered to 1 V)
            self.preheat_done = False
            self.heater_row.says(t('heat.On'))

    def _level_meant(self, lamp: Optional[LampConfig]) -> HeaterLevel:
        """What the heater of *lamp* - None: of the tube of this tab - is to
        stand at: that of the fields of this tab, where they speak for the
        tube, or of its card."""
        uh, ih = self._heater_fields() if lamp is None or self._fields_speak_for(lamp) else (0.0, 0.0)
        if uh <= 0 and ih <= 0:
            # (the fields hold none: it was brought up on the Manual tab)
            lamp = lamp or find_lamp(self.lamps, self.lamp_combo.currentText())
            uh, ih = (lamp.uh, lamp.ih) if lamp is not None else (0.0, 0.0)
        return HeaterLevel(True, uh) if uh > 0 else HeaterLevel(False, ih)

    def _warm_up_is_unfinished(self, lamp: Optional[LampConfig] = None) -> bool:
        """Whether the tube - *lamp*, or that of this tab - has not had its
        warm-up on the heater yet (``WarmUp``). The level is that of the tube
        asked about: for as long as an ECC83 stood chosen on this tab, an EL84
        of the Health tab was warmed up anew for each test."""
        whole = self.preheat_seconds.value() if lamp is None else self._preheat_seconds_of(lamp)
        return self.warm_up.yet_to_stand_s(self._level_meant(lamp), float(whole)) > 0.0

    def _warm_up_before_a_scan_s(self) -> float:
        """For how long the tube of this tab is to stand on its heater before a
        scan that heats it measures it."""
        return self.warm_up.yet_to_be_sure_s(self._level_meant(None), float(self.preheat_seconds.value()))

    def _knows_the_tube_it_finds_heated(self) -> bool:
        """Of a heater that was on already as the tester was connected the user
        is asked whether the tube on it is warm: a scan gave two minutes to a
        tube that had been hot for hours. Whether the scan may begin; the
        answer holds for the next one too."""
        if self.warm_up.is_not_looked_at:
            # (pressed in the first second after the connection)
            try:
                with self.client.reads_first():
                    reads = everything_read(self.client, self.calibration)
            except PORT_ERRORS as exc:
                log.warning("The heater could not be read before a run: %s", exc)
            else:
                self._watch_the_heater(reads["uh"], reads["ih"])
        left = self._warm_up_before_a_scan_s()
        if not self.warm_up.was_found_on or left <= self.warm_up.yet_to_stand_s(
                self._level_meant(None), float(self.preheat_seconds.value())):
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(t('msg.Preheat'))
        box.setText(t('msg.Heater_found_on'))
        box.setInformativeText(t('msg.Heater_found_on_why'))
        warm = box.addButton(t('msg.Heater_found_on_warm'), QMessageBox.ButtonRole.YesRole)
        wait = box.addButton(t('msg.Heater_found_on_wait', seconds=math.ceil(left)), QMessageBox.ButtonRole.NoRole)
        give_up = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(wait)
        box.setEscapeButton(give_up)
        box.exec()
        answer = box.clickedButton()
        if answer not in (warm, wait):
            return False
        # (what stood under the question has stood; and it may be off by now)
        if self.warm_up.was_found_on:
            # (a warm tube is one by any time, whatever the field says later)
            self.warm_up.is_said_to_have_stood(
                float(self.preheat_seconds.maximum()) if answer is warm
                else float(self.preheat_seconds.value()) - self._warm_up_before_a_scan_s())
        return True

    def _heats_now(self) -> Optional[_Heating]:
        """The preheat that runs; None — none does."""
        worker = self.scan_ctrl.preheat_worker
        return (self._heating if worker is not None and worker.isRunning()
                else None)

    def _tube_of_this_tab_changed(self, tube_type: str) -> None:
        """What another tube chosen on this tab (or its card read anew) makes
        of the preheat. One started here goes on at the voltage of the tube
        before, under the target of the one chosen: it is stopped. One of the
        Health tab is that tab's: it goes on, under the name of its tube —
        "not started" stood beside readings that rose. The heater of one
        that is over is not that of this tube, and the next run says so."""
        heating = self._heats_now()
        self.preheat_done = False
        if heating is not None and (heating.for_health
                                    or heating.tube_type == tube_type):
            self._preheat_says(self._preheat_said)
            return
        self.heater_row.ends(t('heat.Not_started'), readings=False)
        if heating is not None:
            self._stop_preheat()
            self.heater_row.ends(
                t('heat.Stopped_tube_changed', tube=heating.tube_type), readings=False)

    def _preheat_says(self, text: str) -> None:
        """What a preheat says of itself while it runs and when it has run to
        its end; of a tube that is not the one on this tab, with its name:
        the target above it is of the other."""
        self._preheat_said = text
        heating = self._heating
        if heating is not None and heating.tube_type != self.lamp_combo.currentText():
            text = f"{text} — {heating.tube_type}"
        self.heater_row.says(text)

    def _note_the_heater_off(self) -> None:
        """The heater was switched off — by a reset, its field set to zero:
        no tube is warmed up any more, and the row has nothing to read."""
        self.warm_up.starts_from_cold()
        self.heater_row.forget_where_it_stood()
        if not self._the_row_speaks_of_a_heater():
            return
        self.preheat_done = False
        self.heater_row.ends(t('heat.Stopped'), readings=False)

    def _the_row_speaks_of_a_heater(self) -> bool:
        """Whether the row of the preheat shows readings of a heater - of a
        tube called warm or of one stopped half-way - that no preheat drives
        (one that runs says itself what is)."""
        return self._heats_now() is None and self.heater_row.reads

    def _on_preheat_started(self) -> None:
        self.preheat_start_btn.setEnabled(False)
        self.heater_row.progress.setValue(0)
        self._preheat_says(t('heat.Preheating'))

    def _stop_preheat(self) -> None:
        """The heater off. A run that measures on it ends as well, by its own
        Stop: with the outputs alone taken off, the scan went on and put 300 V
        on a tube whose heater was going out."""
        if self.client is None or not self.client.is_open():
            # (nothing runs without a port, and nothing can be taken off: a
            # reset asked for here said "NOT reset" of a tester at rest)
            if self.conn_mgr.holds_a_port:
                port_is_open(self, self.client)         # (its adapter is out: it is told)
            return
        running = self._hw_busy_reason(exclude=HW_BUSY_PREHEAT)
        self.scan_ctrl.stop_preheat()
        self.preheat_start_btn.setEnabled(True)
        self.heater_row.ends(t('heat.Stopped'), readings=False)
        # (a test waiting for this preheat is not started)
        self.health_tab.on_preheat_stopped()
        if running == HW_BUSY_HEALTH:
            self.health_tab._stop_and_heater_off()
        elif running in (HW_BUSY_SCAN, HW_BUSY_SRK):
            # (the reset its end asks for takes the heater off too)
            self._heater_goes_with_the_run = True
            self._stop_scan()
        else:
            self._reset_outputs_after_scan(reset_heater=True)
            self.conn_mgr.set_poller_active(True)

    def _stop_the_run_of_another_tab(self, reset_heater: bool) -> None:
        """What a reset of the Manual tab, and a Stop of the Health tab, comes to
        over a run: the Stop of the run, with the heater or without."""
        if reset_heater:
            self._stop_preheat()
        else:
            self._stop_scan()

    def _is_a_run_of_another_tab(self) -> bool:
        """Whether a scan or S/R/K drives the tester while the Health tab is
        told to stop. With the outputs alone brought to rest under it the scan
        went on, and its 250 V were back on the tube in a second."""
        return self._hw_busy_reason() in (HW_BUSY_SCAN, HW_BUSY_SRK)

    def _stop_all_for_health(self) -> None:
        """"Stop and heater off" of the Health tab."""
        if self._is_a_run_of_another_tab():
            self._stop_the_run_of_another_tab(reset_heater=True)
        else:
            self._reset_outputs_after_scan(reset_heater=True)

    def _stop_for_health_keeping_the_heater(self) -> None:
        """"Stop (keep heater)" of the Health tab, and the end of each of its
        tests: the high voltage goes and the heater stays where it stands. A
        preheat goes no further either, whichever tab has asked for it: one its
        test was waiting for went on to the 12.6 V of a tube chosen by mistake,
        and held the tester for as long as that tube warms up; one of the
        Measure tab lost the wire to the reset, and failed."""
        if self._is_a_run_of_another_tab():
            self._stop_the_run_of_another_tab(reset_heater=False)
            return
        if self._heats_now() is not None:
            self.scan_ctrl.stop_preheat()
            self.preheat_start_btn.setEnabled(True)
            self.heater_row.ends(t('heat.Stopped'))
        self._reset_outputs_after_scan(reset_heater=False)

    def _on_preheat_progress(self, uh: float, ih: float, remaining: int) -> None:
        # Ignore stale progress delivered after the preheat worker was told
        # to stop (reset_outputs also clears _preheat_worker) — otherwise a
        # queued event would flip the status back to "Warmup remaining" after
        # we already showed "Stopped".
        worker = self.scan_ctrl.preheat_worker
        if worker is None or worker.told_to_stop is True:
            return
        whole_s = max(remaining, self._heating.warmup_s if self._heating is not None else 0)
        # (nothing remains while the heater is still brought up as well)
        if remaining > 0 or self.warm_up.left_s() is not None:
            self.warm_up.has_stood(uh, ih, whole_s - remaining, left_s=remaining)
        if remaining > 0:
            # (the bar counts the warm-up, and its end is told by the worker)
            self.heater_row.progress.setValue(int((whole_s - remaining) / whole_s * 100))
            self._preheat_says(t('heat.Warmup_remaining', remaining=remaining))
        self.heater_row.read(uh, ih)
        self._the_heater_is_driven_anew()

    def _on_preheat_finished(self) -> None:
        self.heater_row.progress.setValue(100)
        self._preheat_says(t('heat.Warmup_ready'))
        self.preheat_start_btn.setEnabled(True)
        self.preheat_done = True
        # a mark of its own for the test that waits: the one of this tab goes
        # with another tube chosen here, and the test waited to its deadline
        self._warmed_for_health = (self._heating is not None
                                   and self._heating.for_health)
        self.conn_mgr.set_poller_active(True)

    def _on_preheat_failed(self, message: str) -> None:
        self.heater_row.ends(t('heat.Preheat_error'))
        self.preheat_start_btn.setEnabled(True)
        self.conn_mgr.set_poller_active(True)
        worker = self.scan_ctrl.preheat_worker
        if worker is not None and worker.heater_commanded:
            # the heater stays where the preheat last set it: the top row
            # names it like any output a reset did not reach
            self._note_reset_outcome(left_live(by_preheat=True))
        # before the dialog: a test waiting for this preheat stops
        # waiting now, not when the dialog is closed
        self.health_tab.on_preheat_failed()
        QMessageBox.critical(self, t('msg.Preheat'), message)

    def _hw_busy_reason(self, exclude: str = "") -> Optional[str]:
        """Return a short token of the subsystem currently driving the device
        (``"scan"``/``"preheat"``/``"SRK"``/``"health"``) or ``None`` if free.

        ``exclude`` skips the caller's own subsystem so a start-path is blocked
        only by *other* owners. Single arbiter for hardware ownership: the
        firmware serialises individual commands but not logical sequences, so
        two subsystems writing at once corrupt each other's measurements and
        protection checks.
        """
        if exclude != HW_BUSY_SCAN and self.scan_ctrl.is_scanning:
            return HW_BUSY_SCAN
        pw = self.scan_ctrl.preheat_worker
        if exclude != HW_BUSY_PREHEAT and pw is not None and pw.isRunning():
            return HW_BUSY_PREHEAT
        if exclude != HW_BUSY_RESET and self.scan_ctrl.is_resetting:
            return HW_BUSY_RESET
        if exclude != HW_BUSY_SRK and self.srk.drives_the_tester:
            return HW_BUSY_SRK
        ht = getattr(self, "health_tab", None)
        if exclude != HW_BUSY_HEALTH and ht is not None and ht.drives_the_tester:
            return HW_BUSY_HEALTH
        return None

    def _may_drive_the_tester(self, own: str = "") -> bool:
        """Whether a run may command the tester: not after an emergency stop,
        without a port, nor beside another run (*own* - its own kind). The
        refusal is told.

        Asked before the questions of a run, and once more after them: under a
        question that waits the stop is pressed, and with "yes" a scan began
        over it."""
        title = t('msg.Not_sent_title')
        return (no_stop_holds(self, title, self._emergency_lock) and port_is_open(self, self.client)
                and nobody_else_drives(self, title, "Not started", self._hw_busy_reason(exclude=own)))

    def _can_send_heater(self) -> bool:
        """Whether the heater controls command the tester at all: not
        under the emergency lock, with the preheat enabled and the port
        open. Whether another subsystem drives the tester just now is
        asked where the value is sent (``_send_from_a_control``)."""
        if self._emergency_lock:
            return False
        if not self.preheat_enabled.isChecked():
            return False
        if not self.client or not self.client.is_open():
            return False
        return True

    def _send_from_a_control(self, name: str, code: int) -> bool:
        """A setpoint a control of the window sends straight to the
        tester — never while another subsystem drives it (the arbiter): a
        value written into a running scan, preheat, reset, S/R/K or Health
        test changes the tube under that run's readings. The refusal and a
        port in trouble are told in the status line (a port in trouble
        also in the connection lamp), not raised out of the slot, where
        they were lost."""
        busy = self._hw_busy_reason()
        if busy:
            log.warning("Setpoint %s=%s not sent — hardware busy: %s",
                        name, code, busy)
            self._watch_refusal(t('conn.Not_sent_busy', channel=name,
                                  owner=t(HW_BUSY_LABEL_KEYS[busy])))
            return False
        try:
            # (no button is heard until this returns, the emergency stop
            # among them: it waits for no reading of the poll)
            with self.client.goes_first():
                if name == PARAM_AN:
                    if put_on_anode(self.client, code):
                        self._say_it_is_off_for_the_anode(code)
                else:
                    send_by_hand(self.client, name, code)
        except ProtectionStands as trip:
            log.warning("Setpoint %s=%s refused: %s", name, code, trip)
            self._say_a_trip_stands(trip.error)
            return False
        except PORT_ERRORS as exc:
            log.warning("Setpoint %s=%s did not reach the tester: %s",
                        name, code, exc)
            self._on_write_failed(name, exc)
            return False
        self._on_written(name, code)
        return True

    # ── a refusal, while there is something to refuse for ─────

    def _watch_refusal(self, refusal: str) -> None:
        """Show ``refusal`` until the tester is free: it names the run that
        holds the tester, and left standing it says so of a tester nobody
        holds. Polling the arbiter rather than hooking the finish of every
        owner: it sees all of them."""
        self._line.say_for_now(ABOUT_A_REFUSAL, refusal)
        self._refusal_timer.start(_REFUSAL_POLL_MS)

    def _poll_refusal(self) -> None:
        if self._hw_busy_reason() is not None:
            return
        self._refusal_timer.stop()
        self._line.no_longer(ABOUT_A_REFUSAL)

    def _heater_field_says(self, channel: str, value: float) -> None:
        """A field of the heater was changed. Its figure goes to the tester at
        once; of those that follow it - an arrow held, the wheel - the last one,
        when the field has come to rest. The window hears no button while one
        is sent, and ten in a row held an emergency stop up for two seconds."""
        self.forget_the_heater_field()
        if not self._can_send_heater():
            return
        if self._heater_field_timer.isActive():
            self._heater_waits = (channel, value)
        else:
            self._send_the_heater(channel, value)
        self._heater_field_timer.start(_HEATER_FIELD_RESTS_MS)

    def forget_the_heater_field(self) -> None:
        """The figure that waits goes no more: a stop or a reset came before
        it."""
        self._heater_waits = None

    def _send_what_the_heater_field_holds(self) -> None:
        waits, self._heater_waits = self._heater_waits, None
        if waits is None or not self._can_send_heater() or self._hw_busy_reason() is not None:
            # (a run begun meanwhile has a heater of its own)
            return
        channel, value = waits
        field = self.uh_input if channel == PARAM_UH else self.ih_input
        if field.value() == value:          # (a card may have filled it since)
            self._send_the_heater(channel, value)

    def _on_uh_changed(self, value: float) -> None:
        self._heater_field_says(PARAM_UH, value)

    def _on_ih_changed(self, value: float) -> None:
        self._heater_field_says(PARAM_IH, value)

    def _send_the_heater(self, channel: str, value: float) -> None:
        # Working-point command → SET feedforward. Zero means
        # "heater off" — raw literal: apply_set(0) = offset would command
        # a non-zero voltage. The An selector below stays raw too.
        by_voltage = channel == PARAM_UH
        other = PARAM_IH if by_voltage else PARAM_UH
        if value <= 0.0:
            self._switch_off_by_a_field(channel, unless=other)
            return
        code = (encode_uh(self.calibration.apply_set(CHANNEL_UH, value)) if by_voltage
                else encode_ih(self.calibration.apply_set(CHANNEL_IH, value)))
        if self._send_from_a_control(channel, code):
            # one channel at a time (``release_other_heater_channel``)
            self._send_from_a_control(other, 0)

    def _switch_off_by_a_field(self, channel: str, *, unless: str) -> None:
        """Zero the heater channel of a field set to zero. The heater is off
        then, *unless* the other channel holds it, and whoever is told of a
        reset is told: the row of the preheat, the line of the Health tab
        ("heater still on"), the outputs named as not reset."""
        if not self._send_from_a_control(channel, 0):
            return
        try:
            with self.client.reads_first():
                held = self.client.get_param(unless, real=False) > 0
        except PORT_ERRORS as exc:
            log.warning("Whether %s holds the heater could not be read: %s",
                        unless, exc)
            return
        if not held:
            self._note_reset_outcome(ResetOutcome(zeroed=HEATER_OUTPUTS))

    def _on_anode_changed(self, an_id: int) -> None:
        if self.lamp_panel.anode() != an_id:
            (self.lamp_panel.anode_2 if an_id == 2 else self.lamp_panel.anode_1).setChecked(True)
        if (not self._emergency_lock and self.client and self.client.is_open()
                and not self._send_from_a_control(PARAM_AN, an_id)):
            # refused or lost on the way: the live panel keeps the anode
            # the tester is on
            return
        self.live_panel.set_an(an_id)

    def _reset_outputs_after_scan(self, reset_heater: bool = True) -> None:
        """Bring the outputs to rest, the heater too with *reset_heater*, in
        the one order of ``lm19.safe_reset``: a caller does not name the
        outputs -- a list of its own is a copy of the order that can go
        wrong by itself. Nothing is asked for by a run that ends while the
        window closes (it brings the outputs to rest itself) or lets the
        tester be as it stands."""
        if self._lets_the_tester_be:
            return
        reset_heater = reset_heater or self._heater_goes_with_the_run
        self._heater_goes_with_the_run = False
        dropped = self.scan_ctrl.reset_outputs(self.client, reset_heater)
        reached = dropped != RESET_DROPPED_PORT_CLOSED
        if reset_heater and reached and (
                self.preheat_done or not self.preheat_start_btn.isEnabled()):
            # a preheat that ran is gone with the heater, and it tells nobody
            # (the Health tab stopped it); one that was done is no more
            self.preheat_done = False
            self.preheat_start_btn.setEnabled(not self._emergency_lock)
            self.heater_row.ends(t('heat.Stopped'), readings=False)
        if not reached:
            # No way to zero the outputs — the operator must know
            # the tube keeps its last setpoints (failure-visibility rule).
            QMessageBox.critical(
                self, t('msg.Reset_all_title'),
                t('msg.Reset_dropped_port_closed'))
            self._note_reset_outcome(nothing_reset(reset_heater))

    def _on_reset_finished(self) -> None:
        self.conn_mgr.update_io_stats()

    def _on_reset_failed(self, message: str) -> None:
        self._line.say_for_now(ABOUT_THE_RESET, t('conn.Reset_error', message=message))

    def _on_compare_show_main_plot(self, selected_points: List[Dict],
                                   series_labels: Dict[int, str], series_colors: Dict[int, str],
                                   series_ug2_track: Optional[Dict[int, bool]] = None,
                                   series_meta: Optional[Dict[int, Dict]] = None) -> None:
        """Handle 'Show on main plot' signal from CompareTab.

        The selection replaces every overlay series while the current scan
        (sid 0) and its bookkeeping stay (``replace_overlay_series``).
        ``series_meta`` — the record of each shown measurement by its
        series: a report of a series is headed by its own record. The
        record of the current scan (``records.scan``) is the scan's
        and is not touched here.
        """
        pm = self.plot_mgr
        pm.replace_overlay_series(selected_points, series_labels,
                                  series_colors, series_ug2_track,
                                  series_meta=series_meta)
        self.working_line.invalidate()
        pm.refresh_lamp_combos()
        pm.refresh_ug2_combos(pm.points)
        pm.invalidate_cache()
        pm.render_all()
        self._widen_axes_to(selected_points)
        self.tabs.setCurrentIndex(0)

    def _lamp_of_data_on_plots(self, sid: int) -> Optional[LampConfig]:
        """The tube the series ``sid`` was measured on, when it is another
        tube than the one picked for the next run — the limit controls then
        hold the limits of the wrong tube."""
        lamp = self.amplifier.stage.lamp_of_series(sid)
        if lamp is None or lamp.tube_type == self.lamp_combo.currentText():
            return None
        return lamp

    def _what_to_ask_of_the_heater(self) -> str:
        """Of a run that does not set the heater itself: that it stands where
        another tube left it, too high for the tube chosen or too low (by the
        rule of the Health test, of the heater the fields hold: one set low by
        hand is meant), that the tube has not had its warm-up on it yet, that
        it is off - or that it was not read: of a tester that does not answer
        the first question is the last, for the window hears no button meanwhile.
        "" - the tube is warm on a heater of its own."""
        lamp = find_lamp(self.lamps, self.lamp_combo.currentText())
        if lamp is None or not self.client or not self.client.is_open():
            return t('msg.Heater_zero_confirm')
        uh, ih = self._heater_fields()
        least = (self.app_config.health_preheat_required_ratio
                 * (uh if lamp.uh > 0 else ih))
        try:
            stands = heater_of_another_tube(self.client, lamp, self.calibration,
                                            least=least)
            nothing_flows = nothing_flows_text(self.client, self.calibration)
            if nothing_flows:
                log.warning("A run on a heater that draws nothing")
                return nothing_flows
            told = (heater_of_another_tube_text(lamp, stands) if stands is not None
                    else unfinished_warm_up_text(self.client, lamp, self.calibration)
                    if self._warm_up_is_unfinished() else "")
            if told:
                log.warning("A run on a heater that is not ready for it: %s", told)
                return told + "\n\n" + t('msg.Measure_on_it_anyway')
            by_voltage = lamp.uh > 0
            if heater_is_on(read_heater_level(self.client, by_voltage, self.calibration), by_voltage):
                return ""
        except PORT_ERRORS as exc:
            log.warning("The heater could not be read before a run: %s", exc)
            return t('msg.Heater_unread_confirm', error=why_nothing_is_read(exc))
        return t('msg.Heater_zero_confirm')

    def _may_run_on_the_heater_as_it_is(self) -> bool:
        """Whether a run that does not set the heater itself may start: the
        user is asked where the heater is not ready for it."""
        doubt = self._what_to_ask_of_the_heater()
        return not doubt or QMessageBox.question(
            self, t('msg.Heater_warning'), doubt,
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def _measure_srk(self) -> None:
        """Start a manual SRK measurement via the controller."""
        if not self._may_drive_the_tester(HW_BUSY_SRK):
            return
        lamp = find_lamp(self.lamps, self.lamp_combo.currentText())
        if (not may_run_by_its_card(self, lamp, self.zone_ua_max.value(), self.lamp_panel.anode())
                or not self._may_run_on_the_heater_as_it_is()
                or not self._may_drive_the_tester(HW_BUSY_SRK)):
            return
        measured_on = MeasuredOn(self.lamp_combo.currentText(), self.lamp_panel.typed_id(), self.lamp_panel.anode(),
                                 self.measurement_name_edit.text().strip())
        if self.srk.measure(
            self.client, self._zone_dict(), self.app_config, self.calibration,
            self.ug2_track_radio.isChecked(), self.ug2_offset.value(),
            self.srk_repeats.value(),
            is_triode=self._is_triode,
            ug1_sweep=self.srk_sweep_cb.isChecked(),
            # the limits set for the scan hold for a measurement started
            # by hand as well: its zone is fitted under them
            limits=self._run_limits(),
            lamp=find_lamp(self.lamps, self.lamp_combo.currentText()),
            lamp_id=measured_on.lamp_id,
            an=self.lamp_panel.anode(),
        ):
            # (one that was refused leaves the results of the one before,
            # and they are of the lamp they were measured on)
            self.records.srk_measured_on = measured_on

    def _current_ug2_mode(self) -> str:
        """Canonical Ug2-mode string for the current UI state.

        Single source of truth for "triode" / "triode_connected" / "pentode" —
        used by scan-metadata writers and SPICE export so the fitter sees the
        real topology (a triode-connected scan must not be fit as a pentode).
        """
        if self._is_triode:
            return TOPOLOGY_TRIODE
        return (TOPOLOGY_TRIODE_CONNECTED if self.ug2_track_radio.isChecked()
                else TOPOLOGY_PENTODE)

    # ------------------------------------------------------------------
    # Operating point calculator
    # ------------------------------------------------------------------

    def _show_op_calculator(self) -> None:
        """The amplifier tab, with the line of its stage on the 2D plot."""
        idx = self.plot_tabs.indexOf(self.amplifier_tab)
        if idx >= 0:
            self.plot_tabs.setCurrentIndex(idx)
            self.tabs.setCurrentIndex(0)
            if not self.load_line_cb.isChecked():
                self.load_line_cb.setChecked(True)

    # ------------------------------------------------------------------
    # Model dialog
    # ------------------------------------------------------------------

    def _show_model_dialog(self) -> None:
        """Open ModelDialog and add the resulting model as a series."""
        from app.model_dialog import ModelDialog

        plots = self.plot_mgr
        # the series to be fitted; None - there is none on the plots
        fitted = self.lamp_calc_combo.currentData()
        points = [] if fitted is None else [
            p for p in plots.points if p.get("series_id", 0) == fitted]
        # The series being fitted says what was measured. The scan-setup
        # radio and the lamp selector describe the run armed next: a
        # triode-connected scan fitted while "sweep" is armed would come
        # out as a pentode with a family of screen voltages.
        topology = (self._current_ug2_mode() if fitted is None
                    else plots.series_topology(fitted))
        dlg = ModelDialog(
            self,
            points=points,
            scan_settings={
                "ua_start": self.ua_start.value(),
                "ua_stop": self.ua_stop.value(),
                "ua_step": self.ua_step.value(),
                "ug1_start": self.ug1_start.value(),
                "ug1_stop": self.ug1_stop.value(),
                "ug1_step": self.ug1_step.value(),
                "ug2_track_ua": topology == TOPOLOGY_TRIODE_CONNECTED,
                "ug2_offset": self.ug2_offset.value(),
                "ug2_start": self.ug2_start.value(),
                "ug2_stop": self.ug2_stop.value(),
                "ug2_step": self.ug2_step.value(),
                "uh": self.uh_input.value(),
                "ih": self.ih_input.value(),
            },
            is_triode=topology == TOPOLOGY_TRIODE,
            series_name="" if fitted is None else self.lamp_calc_combo.currentText(),
            tube=("" if fitted is None else plots.series_tube_type(fitted)) or self.lamp_combo.currentText(),
            ia_dead_thr=self.app_config.ia_dead_threshold,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        results = dlg.results_multi()
        if not results:
            return
        for model, grid, label in results:
            self._widen_axes_to(_add_a_model(
                plots, model, grid, label, of_series=fitted or 0, topology=topology, fitted_to=points))
        plots.invalidate_cache()
        plots.refresh_lamp_combos(keep_choice=True)
        plots.refresh_ug2_combos(plots.points, keep_choice=True)
        plots.render_all()

    # Import — delegated to ImportController (see app/import_controller.py)

    # ------------------------------------------------------------------
    # Graceful shutdown
    # ------------------------------------------------------------------

    def showEvent(self, event: QShowEvent) -> None:
        """First show only: size the Measure control column to its content.

        Guarded by a flag — later shows (restore from minimised, tab
        switches) must not undo a width the user chose by dragging.
        """
        super().showEvent(event)
        if not self._measure_splitter_fitted:
            self._measure_splitter_fitted = True
            self._fit_measure_splitter()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Nobody is left to press a button once the window is gone: whatever
        fails here is told, and the voltages go off and the port is let go
        all the same."""
        try:
            # (what is asked about the run and the heater stands from then on:
            # a window that stays after all must not hold it)
            if not self.calibration_tab.prompt_save_if_dirty() or not self._may_close():
                event.ignore()
                return
        except Exception:
            note_the_unexpected()
            # (nobody could be asked whether it is to stay on)
            self._heater_goes_with_the_run = True
        self._lets_the_tester_be = True
        # (the check in LTspice last: it may take seconds to end, and no voltage
        # is to stand on the tube for them)
        for step in (self._end_the_runs_for_good, self.amplifier.optimizer.shutdown, self._take_everything_off_for_good,
                     self._tell_what_stays_live, self.conn_mgr.shutdown, self.amplifier.verifier.shutdown):
            with whatever_fails():
                step()
        super().closeEvent(event)
        self.closed.emit()

    def _take_everything_off_for_good(self) -> None:
        """The last reset, at once and while the port is still open: the runs
        have ended, and the tester holds the setpoints they left - the reset a
        scan asks for at its end never comes to a window that closes. What this
        one does not say it has reached counts as not reset, however it
        ended."""
        heater = True
        with whatever_fails():
            heater = self._heater_goes_with_the_window()
        if self.client is not None and self.client.is_open():
            self._unreset_outputs.note(nothing_reset(heater))
        self._emergency_zero_outputs(reset_heater=heater, confirm=True)
