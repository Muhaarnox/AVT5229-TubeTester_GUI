"""The optimizer of the amplifier panel: its runs and the result that stands.

A run is computed in a thread (``app.optimize_worker``) on the stage of the
panel. Its result belongs to the request it was made for: with another circuit,
series or data on the plots, computed on something else or held to other limits it
is dropped whole, for a click on a point of it would put the load and the bias of
another stage into the fields of this one.
"""
from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Callable, Dict, List, NamedTuple, Optional, Tuple

from PySide6.QtCore import QObject, QSignalBlocker
from PySide6.QtWidgets import QComboBox, QWidget

from app import optimize_worker
from app.amplifier_report import (
    analysis_error_html, method_label, optimizer_warning_texts, point_offered, source_label,
)
from app.stage_text import hd2_alone_mark, point_figures, point_takes, point_text
from i18n_setup import t
from lm19.amplifier.constants import CIRCUIT_PP
from lm19.constants import (
    MW_PER_W, SOURCE_MEASUREMENTS, TOPOLOGY_TRIODE, UG1_ROUND, UG2_ZONE_TOLERANCE,
)
from lm19.label_formats import as_set, limits_as_set, warned

if TYPE_CHECKING:
    from app.amplifier_tab import AmplifierTab
    from app.stage_of_the_panel import StageOfThePanel
    from lm19.amp_engine import AmpParams, AnalysisResult
    from lm19.optimizer import OptimizerConstraints, OptimizerResult, OptPoint
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

# ── module local constants ──
class _Modes(NamedTuple):
    """The texts of the mode line for what a run is computed on, by where its
    screen stands."""
    levels: str             # goes over the levels the tube was measured at
    fixed: str              # at the one voltage of the stage
    none: str               # the tube has none of its own


_ON_CURVES = _Modes("amp.opt_mode_measurements", "amp.opt_mode_measurements_ug2_fixed",
                    "amp.opt_mode_measurements_no_screen")
# ... on the model, over a range of the supply and at the one of the stage
_ON_MODEL = _Modes("amp.opt_mode_model", "amp.opt_mode_model_ug2_fixed", "amp.opt_mode_model_no_screen")
_ON_MODEL_AT_ONE_UB = _Modes("amp.opt_mode_model_one_ub", "amp.opt_mode_model_one_ub_ug2_fixed",
                             "amp.opt_mode_model_one_ub_no_screen")
# The modes of a run of the optimizer that leaves the range of the screen
# alone, and what the fields of the range then say of themselves (those of a
# tube without a screen say that: ``no_screen_tip``).
_SCREEN_RANGE_OFF = {
    _ON_CURVES.levels: "amp.opt_ug2_range_curves_tip",
    _ON_MODEL_AT_ONE_UB.levels: "amp.opt_ug2_range_curves_tip",
    _ON_CURVES.fixed: "amp.opt_ug2_range_tied_tip",
    _ON_MODEL.fixed: "amp.opt_ug2_range_tied_tip",
    _ON_MODEL_AT_ONE_UB.fixed: "amp.opt_ug2_range_tied_tip",
}
_NO_SCREEN_MODES = frozenset({_ON_CURVES.none, _ON_MODEL.none, _ON_MODEL_AT_ONE_UB.none})
# What a run is asked that does not say whose its result is; whatever else it is
# asked does. A front of the model stood under "mode: measurements", every point of
# it over the limit set since, and "apply best" put one on the panel.
_NOT_OF_THE_REQUEST = frozenset({
    # where to look for the stages,
    "ub_range", "ug2_range", "ug2_levels", "ug1_range", "ra_range",
    "ub_steps", "ug2_steps", "ug1_steps", "ra_steps", "swing_steps",
    "ul_tap_mode", "ul_tap_presets", "ul_tap_presets_enabled", "ul_tap_range", "ul_tap_steps",
    "cathode_winding_range", "cathode_winding_steps",
    # which of them to call the best (the front is the same),
    "target", "balanced_weight",
    # what a point of the result itself puts on the panel, how closely its fields hold it,
    "cf_rl", "pp_raa", "ul_tap_manual", "cathode_winding", "fields",
    # what else the stage is made of: the panel and the report say where it is not
    # the one that was found (``check_of``, ``holds_point``),
    "ra_dc", "cf_rk", "pp_ra_dc", "screen_resistor",
    # and what the run alone is told: it goes with the data
    "tube_has_screen",
})
# An applied optimizer point and the panel's own analysis of it agree
# when THD and power are within this share of the point's...
_APPLIED_POINT_AGREEMENT = 0.05
# ...and two THD figures closer than this (in percent of the signal)
# are the same figure whatever their ratio.
_APPLIED_THD_FLOOR_PCT = 0.05


def runs_on_model(model: Optional["TubeModelProtocol"], constraints: "OptimizerConstraints") -> bool:
    """A run of a single-tube stage goes over the supply on the model: there
    is one, and the supply is swept (the measured curves carry the
    supply they were taken at only through the load line)."""
    return model is not None and constraints.sweeps_the_supply


def agrees_with_point(dist: Dict, point: "OptPoint") -> bool:
    """The figures of an analysis are those of the optimizer point
    (see ``_APPLIED_POINT_AGREEMENT``)."""
    thd_gap = abs(dist["thd"] - point.thd)
    pout_gap = abs(dist["pout_mw"] - point.pout_mw)
    return (thd_gap <= max(_APPLIED_POINT_AGREEMENT * point.thd,
                           _APPLIED_THD_FLOOR_PCT)
            and pout_gap <= _APPLIED_POINT_AGREEMENT * point.pout_mw)


def screen_level_index(combo: QComboBox, ug2: float) -> int:
    """Index of the measured screen level of ``combo`` the voltage
    ``ug2`` belongs to — the nearest one within the tolerance the
    analysis reads a level with; -1 when it is none of them."""
    best, gap_best = -1, UG2_ZONE_TOLERANCE
    for index in range(combo.count()):
        gap = abs(combo.itemData(index) - ug2)
        if gap <= gap_best:
            best, gap_best = index, gap
    return best


class OptimizerOfTheStage(QObject):
    """Starts the runs, tells what they came to, applies their points."""

    def __init__(self, stage: "StageOfThePanel", tab: "AmplifierTab", screen_levels: QComboBox, *,
                 analysis_now: Callable[[], Optional["AnalysisResult"]],
                 warn: Callable[[str, List[str]], None], window: QWidget) -> None:
        """``screen_levels`` — the list of the measured screen levels the stage
        is computed at; ``analysis_now`` — analyses the stage of the panel (None:
        no analysis took place); ``warn`` — the warnings of a category, for the
        sign of the window."""
        super().__init__(window)
        self._window = window
        self._stage = stage
        self._panel = stage.panel
        self._section = stage.panel.optimizer
        self._tab = tab
        self._screen_levels = screen_levels
        self._analysis_now = analysis_now
        self._warn = warn
        # The run that goes on: its thread, what it is computed for and all it
        # was asked; whether it was stopped because its stage left the panel,
        # not by the user.
        self.worker: Optional[optimize_worker.OptimizeWorker] = None
        self.request: Optional[tuple] = None
        self.asked_now: Optional["OptimizerConstraints"] = None
        self._left = False
        # the result that stands, and what its run was asked
        self.result: Optional["OptimizerResult"] = None
        self.asked: Optional["OptimizerConstraints"] = None

    # ── whose the result is ──

    def request_key(self) -> tuple:
        """What an optimizer result is computed for: the circuit, the
        series (and the second tube of a pair) and the data on the
        plots, the model or the curves, the limits it is held to and the rest
        its run was asked (but ``_NOT_OF_THE_REQUEST``). The operating point is
        not part of it — applying a point of the result changes the operating
        point.

        The data are told by what they hold (``data_on_the_plots``)."""
        params, asked = self._stage.as_analysed(), self._panel.optimizer_constraints()
        # (a run of one tube goes over the levels it was measured at, and a point
        # of it puts its own on the panel)
        over_the_levels = params.circuit != CIRCUIT_PP and bool(self._stage.screen_levels(params))
        return (params.circuit, params.series_id, params.pp_matched,
                params.pp_tube_b_sid, self._stage.data_on_the_plots(),
                self._stage.model(params), None if over_the_levels else params.ug2_filter,
                *(getattr(asked, item.name) for item in dataclasses.fields(asked)
                  if item.name not in _NOT_OF_THE_REQUEST))

    def forget_the_result(self) -> None:
        """Drop the optimizer result — the Pareto plot, the points kept
        for "apply best", the Top-N list and its warnings — and say so in
        the status line."""
        self.result = self.asked = self.request = None
        self._tab.forget_pareto()
        self._section.set_result_available(False)
        self._press_the_front_button(False)
        self._section.set_status(t("amp.opt_result_dropped"))
        self._warn("optimizer", [])

    def drop_the_result_of_another_stage(self) -> None:
        """A result stays only while the panel asks for what it was computed
        for (:meth:`request_key`): a click on a point of another circuit
        would write its load and bias into the fields of this one."""
        if self.request is None or self.request == self.request_key():
            return
        self.forget_the_result()
        # a run that goes on for it has nobody to give its result to, whatever
        # is put on the panel next: it stops here, and another can be started
        if self.worker is not None and self.worker.isRunning():
            self._left = True
            self._section.set_status(t("amp.opt_run_left"))
            self.worker.cancel()

    # ── what a run would be computed on ──

    def on_ranges_changed(self) -> None:
        """With a range of Ub a run goes over to the model: the ranges of the
        optimizer say what it is computed on, the analysis they leave alone."""
        if self._stage.engine.has_data:
            self.tell_the_mode(self._stage.as_analysed())

    def tell_the_mode(self, params: "AmpParams") -> None:
        """What a run started now would be computed on — on the mode line and
        on the fields such a run leaves alone."""
        mode = self.mode_key(params)
        if mode in _NO_SCREEN_MODES:
            screen_range_off = ("amp.opt_ug2_range_tied_tip"
                                if self._stage.engine.has_screen(params)
                                else "amp.no_screen_tip")
        else:
            screen_range_off = _SCREEN_RANGE_OFF.get(mode, "")
        self._panel.set_optimizer_mode(
            mode, screen_range_off=screen_range_off,
            ug2=as_set(params.ug2_filter))

    def mode_key(self, params: "AmpParams") -> str:
        """The text of the mode line of the optimizer: what a run
        started now would be computed on — by the rules the run itself
        goes by, not by whether some model exists."""
        model = self._stage.model(params)
        if params.circuit == CIRCUIT_PP:
            return self._mode_of_a_pair(params, model)
        # where the screen of the run stands, by the rule the run takes it
        # by: the screen levels of the series analysed; else the voltage of
        # the stage, where it has one
        from lm19.optimizer import bias_sets_the_line, screen_off_measured_levels
        constraints = self._panel.optimizer_constraints()
        over_the_supply = runs_on_model(model, constraints)
        # (a transformer stage and a follower are computed on the model at one
        # supply as well: it is the way ``optimize_measurements`` takes them)
        on_model = over_the_supply or (model is not None and bias_sets_the_line(constraints))
        of = _ON_MODEL if over_the_supply else _ON_MODEL_AT_ONE_UB if on_model else _ON_CURVES
        constraints.ug2_levels = self._stage.screen_levels(params)
        if on_model and model.topology == TOPOLOGY_TRIODE:
            # a triode model runs without a screen whatever the data read
            return of.none
        if not constraints.ug2_levels:
            return of.none if params.ug2_filter is None else of.fixed
        if not over_the_supply:
            return of.levels
        if constraints.ug2_range is None:
            return of.fixed
        return "amp.opt_mode_model_ug2_range" if screen_off_measured_levels(constraints) else of.levels

    def _mode_of_a_pair(self, params: "AmpParams", model: Optional["TubeModelProtocol"]) -> str:
        from lm19.amp_engine import pair_method_runs_on_model, resolve_hd_method

        matched = params.pp_matched
        method = resolve_hd_method(
            params.hd_method, SOURCE_MEASUREMENTS,
            pair_model=model is not None and matched)
        stage = (self._stage.engine.stage_model(
            params, model, params.ug2_filter or 0.0)
            if model is not None else None)
        return ("amp.opt_mode_pair_model"
                if pair_method_runs_on_model(method, stage, matched)
                else "amp.opt_mode_pair_curves")

    # ── a run ──

    def run(self) -> None:
        """Run full multi-parameter optimization in background thread."""
        if self._stage.nothing_to_analyse(self._window, t("amp.section_optimizer")):
            return
        # Prevent double-start
        if self.worker is not None and self.worker.isRunning():
            return

        # the result of the run before belongs to another request: it
        # must not stay clickable while this one runs, nor after a
        # cancel
        self.forget_the_result()

        constraints = self._panel.optimizer_constraints()
        # the stage the analysis computes: the screen level of the window,
        # else the voltage the user gave a series whose points read none
        params = self._stage.as_analysed()
        points = self._stage.points(params)
        if not points:
            self._section.set_status(t("amp.opt_no_data"))
            return
        # Choose model or measurements path
        model = self._stage.model(params)
        refusal = self._why_not(params, model)
        if refusal:
            self._section.set_status(refusal)
            return

        biases = sorted({round(p["ug1"], UG1_ROUND) for p in points})
        # the screen levels of the series, by the rule its mode line says
        screens = self._stage.screen_levels(params) or None
        on_model = runs_on_model(model, constraints)
        self._tell_of_the_tube(constraints, params, model, biases, screens)
        self.worker = optimize_worker.OptimizeWorker(
            points=points,
            constraints=constraints,
            ub=params.ub,
            model=model,
            ug2_filter=params.ug2_filter,
            ug2_values=screens,
            ug1_values=biases,
            use_model_path=on_model,
            points_b=self._stage.engine.points_of_tube_b(params),
            parent=self._window,
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.finished_err.connect(self._on_error)
        self.worker.finished_cancelled.connect(self._on_cancelled)

        self.request = self.request_key()
        self._left = False
        # all this run was asked: its THD limit for its plot, the rest for
        # the report of its result
        self.asked_now = constraints
        self._section.set_running(True)
        self.worker.start()

    def _why_not(self, params: "AmpParams", model: Optional["TubeModelProtocol"]) -> str:
        """Why the stage of the panel is not run, for the status line; "" —
        nothing speaks against it."""
        if self._stage.lacks_a_screen_voltage(params, model):
            log.warning("Optimizer: the model needs a screen voltage the "
                        "data do not hold and none was given — not run")
            return t("amp.Needs_Ug2_cancelled")
        # the stage the panel refuses is no stage of the optimizer either
        refusal = self._stage.engine.pair_refusal(params)
        if refusal is None:
            return ""
        log.warning("Optimizer not run: %s %s", refusal.code, refusal.figures)
        return analysis_error_html(refusal.code, refusal.figures)

    def _tell_of_the_tube(self, constraints: "OptimizerConstraints", params: "AmpParams",
                          model: Optional["TubeModelProtocol"], biases: List[float],
                          screens: Optional[List[float]]) -> None:
        """What the run has to know of the tube besides the fields of the
        panel: where it was measured, what the cards say of it."""
        # the bias is searched where the tube was measured: the limits
        # of the bias field are those of a widget, and a grid laid over
        # them leaves two or three values inside the scan of a small
        # tube and stops short of the bias of a large one
        constraints.ug1_range = (biases[0], biases[-1])
        if screens is None or (
                model is not None and model.topology == TOPOLOGY_TRIODE):
            # a triode has no screen to sweep, and a series that read no
            # voltage of its screen no levels to sweep it over: the screen
            # stays where the stage has it, or the panel had no such point
            constraints.ug2_range = None
        # a model is swept over the screens the curves can show too
        constraints.ug2_levels = screens
        # ... and the run knows the tube as the analysis knows it, and of a
        # pair the card of the second: both anodes rest at one supply, and the
        # lower of their limits is that of the pair
        constraints.tube_has_screen = self._stage.engine.has_its_own_screen(params)
        constraints.pa_max_b_w, constraints.pg2_max_b_w = params.pa_max_b, params.pg2_max_b
        second = self._stage.card_of_tube_b(params)
        if second is not None and second.ua_max_limit:
            constraints.ua_max_v = min(constraints.ua_max_v or second.ua_max_limit,
                                       second.ua_max_limit)

    def cancel(self) -> None:
        """Stop the run that goes on.

        Connected once, when the parts are put together: with a connection
        for every run the finished workers stay within reach of the button
        for good, and a click of it goes to all of them."""
        if self.worker is not None:
            self.worker.cancel()

    # ── what a run comes to ──

    def _on_progress(self, pct: int, phase_key: str, left: Optional[float]) -> None:
        """Update progress bar from worker signal."""
        # Parse phase key — may contain "|current|total" for refine step
        if "|" in phase_key:
            parts = phase_key.split("|")
            phase_text = t(f"amp.{parts[0]}", current=parts[1], total=parts[2])
        else:
            phase_text = t(f"amp.{phase_key}")
        self._section.set_progress(pct, phase_text, left)

    def _let_the_worker_go(self) -> None:
        """The run is over for the panel. Without ``cleanup()`` the C++ worker
        object holds the connections to these slots, which accumulate over
        repeated runs."""
        self._section.set_running(False)
        if self.worker is not None:
            self.worker.cleanup()
        self.worker = None

    def _on_finished(self, result: "OptimizerResult") -> None:
        """Worker finished successfully — show results."""
        self._let_the_worker_go()
        if self.request != self.request_key():
            # the stage or the data changed while the run went on
            self.forget_the_result()
            return

        self._tab.render_pareto(result, thd_cap=self.asked_now.thd_max_pct)
        self._press_the_front_button(True)
        # Surface non-fatal warnings (e.g. dft requested but no model
        # fitted, refine-phase degradations) — in the status text AND the
        # status-bar indicator (failure-visibility rule).
        warnings = optimizer_warning_texts(
            result, feedback_on=bool(self._panel.params_snapshot().nfb_db))
        self._warn("optimizer", warnings)
        self._section.set_status("\n".join(
            [self._told_of(result), *map(warned, warnings)]))

        # Store result for Apply / Top-N actions and enable buttons
        offers = point_offered(result) is not None
        self.result = result if offers else None
        self.asked = self.asked_now if offers else None
        self._section.set_result_available(offers)

    def _told_of(self, result: "OptimizerResult") -> str:
        """What the status says of a result: how many points it tried, the
        best of them, the method its figures were read by."""
        text = t(
            "amp.opt_done",
            n_total=len(result.grid_points),
            n_valid=sum(1 for p in result.grid_points if p.valid),
            n_pareto=len(result.refined_pareto or result.pareto_front),
        )
        best = point_offered(result)
        if best is not None:
            # the best point is set by hand and judged from this text: it is told
            # by all it is given by, its windings among them, and by what it
            # costs the tube (the circuit is that of the run: checked above)
            circuit = self._panel.params_snapshot().circuit
            text += (f"  {point_figures(best, circuit, t)}\n{point_text(best, circuit, t)}"
                     f"\n{point_takes(best, t)}")
        # Show actual HD method used (may differ between grid and refined)
        method = method_label(best.hd_method) if best is not None else "?"
        return f"{text}\n{t('amp.opt_method_used', method=method)}"

    def _on_error(self, error: str, result: Optional["OptimizerResult"] = None) -> None:
        """The run has ended without a point to offer: ``error``, and what
        ``result`` was hindered by on its way there."""
        self._let_the_worker_go()
        # no result came of the run: a later change of the stage has
        # nothing to drop and must not replace the error text
        self.request = None
        # Known codes get a translated explanation with advice;
        # unknown text (worker exceptions) stays raw inside the generic
        # message — never hide the original cause. The texts name the loads and
        # the supplies the run went over and the limits of the card: of the
        # run, for the fields may have been changed since it was started.
        asked = self.asked_now
        ra_min, ra_max = asked.ra_range
        supplies = asked.ub_range or (self._panel.ub_spin.value(),)
        known = t(f"amp.opt_err_{error}",
                  ra_min=f"{ra_min:g}", ra_max=f"{ra_max:g}",
                  ub="–".join(f"{ub:g}" for ub in supplies),
                  ua_max=as_set(asked.ua_max_v),
                  pg2_max=limits_as_set(asked.pg2_max_w, asked.pg2_max_b_w))
        told = [known if known != f"amp.opt_err_{error}" else t("amp.opt_error", error=error)]
        if result is not None:
            told += [warned(text) for text in optimizer_warning_texts(result, feedback_on=False)]
        self._section.set_status("\n".join(told))

    def _on_cancelled(self) -> None:
        """Worker cancelled by the user — reset the UI out of the running state
        (neither finished_ok nor finished_err fires on cancel) and drop the
        worker. Without this the optimizer panel stays stuck showing Cancel +
        progress forever."""
        self._let_the_worker_go()
        self.request = None
        self._section.set_status(
            t("amp.opt_run_left" if self._left else "amp.opt_cancelled"))

    # ── the front ──

    def show_the_front(self, shown: bool) -> None:
        """Pareto toggle → switch left plot page. Without a front the button
        does not stay pressed over a plot of something else, and says what it
        waits for."""
        if not shown:
            self._tab.clear_pareto()
        elif not self._tab.show_pareto():
            self._press_the_front_button(False)
            self._section.append_status(
                t("amp.opt_no_pareto_yet", run=t("amp.opt_run")))

    def _press_the_front_button(self, pressed: bool) -> None:
        with QSignalBlocker(self._section.opt_pareto_btn):
            self._section.opt_pareto_btn.setChecked(pressed)

    def show_top_n(self) -> None:
        """Open Top-N candidates dialog from last optimizer result."""
        if self.result is None:
            return
        from app.optimizer_top_n_dialog import OptimizerTopNDialog
        # Prefer refined Pareto (more accurate via DFT) when available
        candidates = list(self.result.refined_pareto or self.result.pareto_front)
        if not candidates:
            return
        dlg = OptimizerTopNDialog(
            candidates, parent=self._window,
            best=point_offered(self.result),
            circuit=self._panel.params_snapshot().circuit)
        if dlg.exec() == dlg.DialogCode.Accepted and dlg.selected_point is not None:
            self.apply(dlg.selected_point)

    # ── a point on the panel ──

    def apply_best(self) -> None:
        """Apply best point from last optimizer result to manual params."""
        best = point_offered(self.result)
        if best is not None:
            self.apply(best)

    def apply(self, point: "OptPoint") -> None:
        """Apply an optimizer point to the panel and say so.

        ONE path for the Pareto click, "apply best" and the Top-N
        dialog: the point is applied whole, with the windings it was
        computed with — a caller that picked the fields itself could
        leave one out, and the panel would then show another stage.
        """
        # (the check that follows has the stage analysed, once: told of its
        # fields one by one, the panel has it analysed at each of them, and a
        # slow stage takes seconds for it)
        with self._panel.untold():
            screen_set = self._put_on_the_panel(
                point.ub, point.ug2, point.ug1, point.ra, point.half_swing,
                point.ul_tap, point.cathode_winding)
        circuit = self._panel.params_snapshot().circuit
        text = t("amp.opt_applied", point=point_text(point, circuit, t))
        if not screen_set:
            # the panel now shows another stage than the point: say so
            log.warning("optimizer point at Ug2=%.0f V applied to a panel "
                        "that has no such measured screen level",
                        point.ug2)
            text += "  " + t("amp.opt_applied_ug2_missed",
                             ug2=f"{point.ug2:.0f}")
        check = self.check_of(point)
        if check:
            text += "  " + check
        self._section.append_status(text)

    def _put_on_the_panel(
        self, ub: float, ug2: float, ug1: float, ra: float, swing: float,
        ul_tap: float = 0.0, cathode_winding: float = 0.0,
    ) -> bool:
        """Apply optimizer point values to manual analysis spinboxes —
        as precisely as each field holds them. Returns whether the
        screen voltage of the point is on the panel too (a point without
        one counts as set)."""
        panel = self._panel
        panel.ub_spin.setValue(ub)
        panel.ug1_spin.setValue(ug1)
        # The point's load belongs to the circuit that was optimized: Ra
        # for the single-ended circuits, Ra_aa for push-pull — and goes
        # into THAT field, in the form the field is read in, together
        # with the cathode winding the point was computed with.
        panel.set_stage_load(ra, cathode_winding=cathode_winding)
        if swing > 0:
            panel.swing_spin.setValue(swing)
        # The point's windings are part of the operating point — a stale
        # tap spin silently reproduces DIFFERENT physics (UL 43% vs
        # pentode: ~0.62× Pout, ~0.4× THD). Zero is applied too: an
        # optimum found at tap 0 must not inherit a non-zero spin.
        panel.windings.set_screen_tap(ul_tap)
        if ug2 <= 0:
            return True
        # The panel analyses at a MEASURED screen level: the point's
        # voltage is set when it is one of them.
        index = screen_level_index(self._screen_levels, ug2)
        if index >= 0:
            self._screen_levels.setCurrentIndex(index)
            return True
        # (the voltage the user gave a series that read none is in no list)
        stands = self._stage.as_analysed().ug2_filter
        return stands is not None and abs(stands - ug2) <= UG2_ZONE_TOLERANCE

    def check_of(self, point: "OptPoint") -> str:
        """What the panel makes of the point just applied, where that
        is not what the list said of it; empty when the two agree.

        The panel holds a point to the precision of its fields, reads a
        transformer stage without a model off another line than the
        optimizer, may stand on another screen level. Whatever the
        cause, the figures the user now looks at are not those he
        picked the point for, and he is told so with both pairs.
        """
        result = self._analysis_now()
        if result is None:
            # no analysis of the applied point took place
            return ""
        source, dist = self._figures_beside(result, point)
        if dist is None:
            log.warning("optimizer point applied, the panel has no "
                        "figures for it")
            return t("amp.opt_applied_no_figures")
        if agrees_with_point(dist, point):
            return ""
        log.warning("optimizer point applied: the panel computes (%s) THD "
                    "%.2f%% Pout %.0f mW, the point said %.2f%% and "
                    "%.0f mW", source, dist["thd"], dist["pout_mw"], point.thd,
                    point.pout_mw)
        return t("amp.opt_applied_differs",
                 source=source_label(source, result.reference_tubes),
                 thd=f"{dist['thd']:.2f}", hd2_only=hd2_alone_mark(dist, t),
                 pout=f"{dist['pout_mw'] / MW_PER_W:.3f}",
                 thd_list=f"{point.thd:.2f}",
                 pout_list=f"{point.pout_mw / MW_PER_W:.3f}")

    @staticmethod
    def _figures_beside(result: "AnalysisResult", point: "OptPoint") -> Tuple[str, Optional[Dict]]:
        """The figures of the panel an optimizer point is held against, and
        their source: the point is told by the column of the one it was
        computed on, and only where that is not shown — by the one that is (a
        point of the curves was held against the figures of the model beside
        them)."""
        if result.circuit == CIRCUIT_PP:
            figures = {result.pp_source: result.pp_dist}
        else:
            # (the power of a point is that of its load: the figures of a
            # follower are those of Rk and Rl side by side)
            figures = {name: source.dist and {
                **source.dist, "pout_mw": source.dist["pout_mw"]
                * (source.follower or {}).get("load_share", 1.0)}
                       for name, source in result.per_source.items()}
        figures = {name: dist for name, dist in figures.items() if dist is not None}
        source = result.tools_source if point.on_model else SOURCE_MEASUREMENTS
        if source not in figures:
            source = next(iter(figures), source)
        return source, figures.get(source)

    def stands_at_the_best_point(
            self, params: "AmpParams", run: "OptimizerConstraints") -> bool:
        """Whether the stage of ``params`` — the one on the panel — is the
        best point of the optimizer result that stands, found in ``run``:
        by all the point is given by, the screen voltage among it (a level
        is told from another as the analysis tells them)."""
        best = point_offered(self.result)
        if best is None or (best.ug2 > 0 and abs(
                (params.ug2_filter or 0.0) - best.ug2) > UG2_ZONE_TOLERANCE):
            return False
        return self._panel.holds_point(best, run)

    def shutdown(self) -> None:
        """Stop a run before the window closes.

        ``OptimizeWorker`` is a ``QThread`` child of the window operating on
        in-memory data (no serial client). If an optimization is still running
        at close, a live ``QThread`` freed by GC calls ``qFatal`` and aborts
        the process. ``cleanup()`` stops it (``cancel`` == ``stop``, polled
        inside the grid loops) and disconnects signals; keep the reference if
        it did not drain in time (``BaseWorker.cleanup`` contract).
        """
        if self.worker is not None and self.worker.cleanup():
            self.worker = None
