"""The amplifier tab: the analysis of the stage on its panel, and the tools that
look for a better one.

The window builds the panel, the tab and the plots, and hands them over with
what it knows of the tubes (:class:`AmplifierParts`). What is kept from one
press of a button to the next is kept here and in the parts of the controller:
the stage and its data (``stage``), whose card it is held to (``card``), its
line on the 2D plot (``working_line``), the optimizer, the check in LTspice
(``verifier``), the PDF report.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

import pyqtgraph as pg
from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QLabel, QMessageBox, QWidget

from app.amp_control_panel import OPT_RA_UNAVAILABLE_TIPS
from app.amp_report_export import ReportOfTheStage
from app.amplifier_report import analysis_error_html, why_no_load_sweep
from app.model_words import fitted_model_alert
from app.optimize_controller import OptimizerOfTheStage
from app.stage_card import CardOfTheStage
from app.stage_of_the_panel import StageOfThePanel
from app.stage_text import sweep_edge_mark
from app.stage_verifier import StageVerifier
from app.status_line import ABOUT_THE_LOAD, StatusLine
from app.widget_factory import LEFT_ALONE_MS, FilledFields, ask_number
from app.working_line import WorkingLineController
from i18n_setup import t
from lm19.amp_engine import VIEW_ERR_NEEDS_UG2
from lm19.amplifier.constants import CIRCUIT_SE_XFMR
from lm19.config import LampConfig
from lm19.constants import DEFAULT_UG2_V
from lm19.label_formats import as_set, limits_as_set

if TYPE_CHECKING:
    from app.amp_control_panel import AmpControlPanel
    from app.amplifier_tab import AmplifierTab
    from app.plot_manager import PlotManager
    from app.plot_records import RecordsOfThePlots
    from lm19.amp_engine import AmpParams, AmplifierEngine, AnalysisResult, LoadSweep
    from lm19.app_config import AppConfig

log = logging.getLogger(__name__)

# ── module local constants ──
# The screen voltages a user may give the analysis of data that read none, V:
# from the least a screen works at to well above what any takes (a KT88 600 V).
_UG2_ASKED_FROM_V, _UG2_ASKED_TO_V = 10.0, 2000.0
# A stage analysed in less than this, seconds of the processor, is analysed at
# every step of a field; a slower one once the field has been left alone for so
# long: each figure of "82", each step of an arrow held down, held the window
# for as long as an analysis takes, "Reset all" with the rest of it.
_AT_EVERY_STEP_S = 0.15


@dataclass(frozen=True)
class AmplifierParts:
    """What the amplifier tab is made of, and what it asks the window."""

    window: Optional[QWidget]           # its dialogs stand over it
    panel: "AmpControlPanel"
    tab: "AmplifierTab"
    engine: "AmplifierEngine"
    plots: "PlotManager"
    plot: pg.PlotWidget                 # the 2D one: the line is drawn on it...
    line_info: QLabel                   # ... and told of here
    screen_levels: QComboBox            # the measured levels of the screen
    config: "AppConfig"
    status: StatusLine
    filled: FilledFields                # what the cards have put into the fields
    lamps: Callable[[], List[LampConfig]]
    chosen_tube: Callable[[], str]      # ... for the next run
    scan_in_progress: Callable[[], bool]
    # the warnings of a category, for the sign of the window
    warn: Callable[[str, List[str]], None]
    records: "RecordsOfThePlots"        # whose the series on the plots are


class AmplifierController(QObject):
    """Analyses the stage on the panel whenever something of it changes."""

    def __init__(self, parts: AmplifierParts) -> None:
        super().__init__(parts.window)
        self._window = parts.window
        self.panel = parts.panel
        self.tab = parts.tab
        self._config = parts.config
        self._status = parts.status
        self._warn = parts.warn
        self.stage = StageOfThePanel(parts.panel, parts.engine, parts.plots, parts.lamps)
        self.card = CardOfTheStage(
            self.stage, parts.filled, lamps=parts.lamps, chosen_tube=parts.chosen_tube,
            scan_in_progress=parts.scan_in_progress, warn=parts.warn)
        self.working_line = WorkingLineController(
            parts.plot, parts.engine, self.stage.as_analysed, info_label=parts.line_info,
            renderer=parts.plots.renderer, whose=self.stage.whose,
            in_sight=parts.plots.renderer.keeps_curves)
        self.optimizer = OptimizerOfTheStage(
            self.stage, parts.tab, parts.screen_levels,
            analysis_now=self.analysis_now, warn=parts.warn, window=parts.window)
        self.verifier = StageVerifier(
            self.stage, parts.config, last_analysis=self._of_the_stage_set,
            chosen_tube=parts.chosen_tube, window=parts.window)
        self.report = ReportOfTheStage(
            self.stage, parts.tab, self.optimizer, self.verifier, parts.config,
            window=parts.window, last_analysis=self._of_the_stage_set, lamps=parts.lamps,
            chosen_tube=parts.chosen_tube, records=parts.records)
        # the stage analysed last; None — there is none
        self.result: Optional["AnalysisResult"] = None
        # the stage "Optimize Ra" has left a note of in the status line
        self._note_is_of: Optional[tuple] = None
        # how long the last analysis took, and what waits for the panel to be
        # left alone
        self._took_s = 0.0
        self._left_alone = QTimer(self)
        self._left_alone.setSingleShot(True)
        self._left_alone.setInterval(LEFT_ALONE_MS)
        self._left_alone.timeout.connect(self.update)
        self._wire()
        parts.screen_levels.currentIndexChanged.connect(self.working_line.schedule)

    def _wire(self) -> None:
        panel, tab = self.panel, self.tab
        panel.settings_changed.connect(self._take_the_change)
        panel.auto_q_requested.connect(self.auto_q)
        panel.ra_optimize_requested.connect(self.optimize_ra)
        panel.optimizer.optimize_requested.connect(self.optimizer.run)
        panel.optimizer.optimizer_ranges_changed.connect(self.optimizer.on_ranges_changed)
        panel.optimizer.optimizer_limits_changed.connect(self.optimizer.drop_the_result_of_another_stage)
        panel.optimizer.opt_pareto_btn.toggled.connect(self.optimizer.show_the_front)
        panel.optimizer.opt_cancel_btn.clicked.connect(self.optimizer.cancel)
        panel.optimizer.optimizer_apply_best.connect(self.optimizer.apply_best)
        panel.optimizer.optimizer_show_top_n.connect(self.optimizer.show_top_n)
        panel.export_pdf_requested.connect(self.report.export)
        panel.verify_requested.connect(self.verifier.start)
        panel.verify_cancel_requested.connect(self.verifier.cancel)
        panel.connect_params_changed(self.working_line.schedule)
        tab.ra_clicked.connect(self._take_the_load_clicked)
        tab.pareto_clicked.connect(self.optimizer.apply)

    # ── the analysis ──

    def _take_the_change(self) -> None:
        """Something on the panel was set."""
        if self._took_s < _AT_EVERY_STEP_S or not self._a_field_is_in_hand():
            self.update()
        else:
            self._left_alone.start()

    @staticmethod
    def _a_field_is_in_hand() -> bool:
        """Whether the user is at a field of numbers: the next figure, or the
        next step of its arrow, may be a tenth of a second away. All else
        changes the stage once."""
        return isinstance(QApplication.focusWidget(), QAbstractSpinBox)

    def _of_the_stage_set(self) -> Optional["AnalysisResult"]:
        """The last analysis. A change that waits is analysed first: a report,
        or a check in LTspice, was of the stage before it. (One a tool has made
        in a field is analysed by that field, and once.)"""
        if self._left_alone.isActive():
            self.update()
        return self.result

    def update(self) -> None:
        """AmpControlPanel settings changed → run engine → render."""
        self._left_alone.stop()
        self._tell_of_the_fits()
        self.optimizer.drop_the_result_of_another_stage()
        self._drop_the_note()
        engine = self.stage.engine
        if not engine.has_data:
            self.panel.show_results(t("amp.no_data"))
            self._forget_the_analysis()
            self.card.let_the_waiting_one_in()
            return

        # the models offered as sources are those of the series chosen
        self.panel.set_available_models(
            engine.models_for_series(self.panel.selected_series_id()))
        self.card.hold_the_analysis()
        # the stage at the screen level of the window (pentode)
        params = self.stage.as_analysed()
        self.panel.set_stage_has_screen(
            engine.has_its_own_screen(params),
            why_not="amp.screen_tied_tip" if engine.screen_is_tied(params) else "amp.no_screen_tip")
        self.optimizer.tell_the_mode(params)
        self.panel.set_ug2_display(params.ug2_filter)
        # Provide lamp config Ug2 as a fallback "suggested" if engine
        # needs to ask the user for one. This is the per-tube nominal
        # screen voltage from lamps.json — much closer to reality than
        # the global DEFAULT_UG2_V (e.g. 425V for KT88 vs 250V default) —
        # of the tube analysed, where its type is known.
        lamp = self.stage.lamp_of_series(params.series_id) or self.card.chosen_card()
        if lamp is not None and not lamp.is_triode and lamp.ug2 > 0:
            params.lamp_ug2_default = lamp.ug2

        began_s = time.thread_time()
        result = engine.analyze(params)
        self._took_s = time.thread_time() - began_s
        # Engine asks UI to obtain explicit Ug2 (pentode model but no
        # valid Ug2 in measurements).
        if result.error == VIEW_ERR_NEEDS_UG2:
            self._ask_for_the_screen(result, params)
            return
        self._show(result)

    def analysis_now(self) -> Optional["AnalysisResult"]:
        """The stage on the panel analysed anew; None — no analysis took
        place."""
        before = self.result
        self.update()
        return None if self.result is before else self.result

    def _show(self, result: "AnalysisResult") -> None:
        """An analysis has been made: its line, its figures and its warnings
        take the place of the last ones."""
        self.working_line.apply_full_result(result.working_line)
        self.result = result
        self.verifier.drop_the_check_of_another_stage()
        self.panel.show_results(self.tab.render(result))
        self._warn("analysis", self.tab.collect_warnings(result))

    def _forget_the_analysis(self) -> None:
        """The data the last analysis was made of are gone: its plots,
        its warnings, its check in LTspice and the result kept for the
        report go with them — a report or a warning of a tube no longer on
        the plot reads as one of the tube that is."""
        self.result = None
        self.verifier.drop_the_check_of_another_stage()
        self.tab.clear()
        self._warn("analysis", [])

    def _ask_for_the_screen(self, result: "AnalysisResult", params: "AmpParams") -> None:
        """Prompt the user to specify Ug2 for pentode analysis.

        Engine raised needs_ug2 because a pentode model was selected but
        the measurement points don't carry a valid screen voltage (sensor
        failure, mislabelled triode-mode export, etc.). We pre-fill with
        the lamp's nominal Ug2 from lamps.json, accept the user's value,
        then re-run the analysis with ``params.ug2_filter`` set.
        """
        suggested = result.suggested_ug2 or DEFAULT_UG2_V
        value, given = ask_number(
            self._window,
            t("amp.Needs_Ug2_title"),
            t("amp.Needs_Ug2_prompt", suggested=f"{suggested:.0f}"),
            float(suggested), _UG2_ASKED_FROM_V, _UG2_ASKED_TO_V, decimals=0)
        if not given:
            # no stage to show: the plots, the warnings and the report of
            # the last analysis are of another one. What stands in its place
            # says why there is none, to whoever is asked for a report of it.
            self._forget_the_analysis()
            self.result = result
            self.panel.show_results(analysis_error_html(result.error))
            return
        self.stage.take_the_voltage_given(value, params.series_id)
        params.ug2_filter = value
        self.panel.set_ug2_display(value)
        self.optimizer.tell_the_mode(params)
        self._show(self.stage.engine.analyze(params))

    def _tell_of_the_fits(self) -> None:
        """What is wrong with the fits of the models on the plots, an entry
        a model in the warning indicator: it comes with the model and leaves
        with it. A fit that raised nothing is no warning: its RMS stands in
        the label of the model series."""
        plots = self.stage.plots
        alerts = [fitted_model_alert(plots.series_labels.get(sid, ""), model)
                  for sid, model in plots.series_models.items()]
        self._warn("model_fit", [alert for alert in alerts if alert])

    # ── the card of the tube ──

    def take_the_tube_chosen(self, lamp: LampConfig) -> None:
        """Another tube is chosen for the next run (or its card read anew)."""
        if self.card.take_the_tube_chosen(lamp):
            self.update()

    def take_the_changed_cards(self, before: List[LampConfig]) -> None:
        """The cards have been read anew; ``before`` — what they were."""
        if self.card.take_its_changed_card(before):
            self.update()

    # ── the tools ──

    def auto_q(self) -> None:
        """Auto Q: sweep bias, find min THD, update Ug1 spinbox — of the
        stage the analysis computes."""
        tool = t("amp.auto_q")
        if self.stage.nothing_to_analyse(self._window, tool):
            return
        params = self.stage.as_analysed()
        if self._refused(tool, "Auto Q", params):
            return
        if self.stage.lacks_a_screen_voltage(params, self.stage.model(params)):
            log.warning("Auto Q: the model needs a screen voltage the "
                        "data do not hold and none was given — not run")
            QMessageBox.warning(self._window, tool, t("amp.Needs_Ug2_cancelled"))
            return
        found = self.stage.engine.bias_of_least_distortion(params)
        if not found:
            # a button that does nothing must say why
            log.warning("Auto Q: at no bias within the measured levels has "
                        "the stage figures and a tube at rest within %.4g W "
                        "(its screen: %.4g W)", params.pa_max, params.pg2_max)
            QMessageBox.warning(
                self._window, tool,
                t("msg.Auto_q_none_with_a_screen" if params.pg2_max
                  else "msg.Auto_q_none",
                  pa=limits_as_set(params.pa_max, params.pa_max_b),
                  pg2=limits_as_set(params.pg2_max, params.pg2_max_b)))
            return
        self.panel.ug1_spin.setValue(found["ug1"])
        log.info("Auto Q: Ug1=%.1f V, THD=%.2f%%", found["ug1"], found["thd"])
        self._of_the_stage_set()

    def _refused(self, tool: str, what: str, params: "AmpParams") -> bool:
        """Whether the pair on the panel is one the analysis refuses: a tool
        has nothing to look for in it. It is told (``what`` — the tool in the
        log)."""
        refusal = self.stage.engine.pair_refusal(params)
        if refusal is None:
            return False
        log.warning("%s not run: %s %s", what, refusal.code, refusal.figures)
        QMessageBox.warning(self._window, tool,
                            analysis_error_html(refusal.code, refusal.figures))
        return True

    def show_load_sweep(self) -> None:
        """The dialog of the distortion and the power against the load."""
        params = self.stage.as_analysed()
        engine = self.stage.engine
        if engine.has_data and self._refused(t('plot.Ra_sweep'), "Load sweep", params):
            return
        self.stage.plots.show_ra_sweep(self._window, params,
                                       plot_loads=engine.load_plot_loads(params))

    def _take_the_load_clicked(self, load_kohm: float) -> None:
        """Click on Ra plot → set Ra in spinbox. The plot's axis is the
        impedance of the anode winding; the field may hold another form."""
        self.panel.set_stage_load(load_kohm)

    def optimize_ra(self) -> None:
        """Optimize Ra: the least THD of the load plot of the panel over
        the loads of the tool, set as the load of the stage."""
        # a new press: the note of the last one is of no use any more
        self._drop_the_note(stale_only=False)
        if self.stage.nothing_to_analyse(self._window, t("amp.opt_ra")):
            return
        params = self.stage.as_analysed()
        if params.circuit in OPT_RA_UNAVAILABLE_TIPS:
            # no anode load of one tube to sweep: a sweep of one would
            # be the sweep of another stage
            return
        sweep = self._loads_swept(params)
        if sweep is None:
            return
        if not sweep.rows:
            # a button that does nothing must say why
            log.warning("Optimize Ra: no load of the sweep has figures "
                        "(left out: %s; reason at the load of the panel: "
                        "%s)", ", ".join(sorted(set(sweep.left_out)))
                        or "none", sweep.dist_error or "none")
            QMessageBox.warning(self._window, t("amp.opt_ra"), t(
                "msg.Ra_sweep_empty", reason=why_no_load_sweep(sweep)))
            return
        best = min(sweep.rows, key=lambda d: d["thd"])
        if params.circuit == CIRCUIT_SE_XFMR:
            # the swept value is the impedance of the anode winding
            self.panel.set_stage_load(best["ra"])
        else:
            self.panel.ra_spin.setValue(best["ra"])
        log.info("Optimize Ra: %.1f kΩ, THD=%.2f%%", best["ra"], best["thd"])
        self._of_the_stage_set()
        if sweep_edge_mark(sweep.rows, best, "ra", t):
            # the least THD of the swept loads at their end is no minimum
            # found: the curve may go on falling past it
            log.warning("Optimize Ra: the least THD is at the end of the "
                        "swept loads, %.1f kΩ", best["ra"])
            self._status.say_for_now(ABOUT_THE_LOAD, t(
                "amp.opt_ra_at_edge", ra=f"{best['ra']:.1f}"))
            # said of this stage: it leaves when the stage does
            self._note_is_of = self.stage.identity()

    def _loads_swept(self, params: "AmpParams") -> Optional["LoadSweep"]:
        """The load plot of the panel — its source, method and swing, the
        stage as the engine builds it — over the loads of the tool; None —
        there is no load to sweep, which is told."""
        low, high = (params.ra * factor for factor in self._factors_of_the_load())
        least, most = self._limits_of_the_load()
        # The even grid of the tool, and every load of the plot its factors do
        # not exclude, the load of the panel among them: a press does not move
        # off a load no swept load beats, nor falls behind the mark of the
        # plot. The absolute limits bound the grid only: a voltage stage above
        # them kept no load of its own.
        ra_min, ra_max = max(least, low), min(most, high)
        if ra_min > ra_max:
            # factors and limits that do not overlap leave no load: swept
            # from one end to the other, they set a load both exclude
            log.warning("Optimize Ra: no load to sweep — %.4g…%.4g kΩ of "
                        "the factors, limits %.4g…%.4g kΩ", low, high, least, most)
            QMessageBox.warning(self._window, t("amp.opt_ra"), t(
                "msg.Ra_range_empty", low=as_set(low), high=as_set(high),
                min=as_set(least), max=as_set(most)))
            return None
        engine = self.stage.engine
        return engine.load_sweep(
            params, ra_min=ra_min, ra_max=ra_max, steps=self._config.amp_opt_ra_steps,
            include=[load for load in engine.load_plot_loads(params)
                     if low <= load <= high])

    def _factors_of_the_load(self) -> Tuple[float, float]:
        """(whichever of two keys of the config holds the lower end)"""
        low, high = sorted((self._config.amp_opt_ra_min_factor, self._config.amp_opt_ra_max_factor))
        return low, high

    def _limits_of_the_load(self) -> Tuple[float, float]:
        """... in kΩ, the same way."""
        least, most = sorted((self._config.amp_opt_ra_min_abs_kohm, self._config.amp_opt_ra_max_abs_kohm))
        return least, most

    def _drop_the_note(self, stale_only: bool = True) -> None:
        """Take the note of "Optimize Ra" (its least THD at the end of the
        swept loads) off the status line: at the next press, or — with
        ``stale_only`` — once the stage or the data on the panel are not
        those it was said of; left standing, it spoke of another stage."""
        if self._note_is_of is None or (
                stale_only and self._note_is_of == self.stage.identity()):
            return
        self._note_is_of = None
        self._status.no_longer(ABOUT_THE_LOAD)
