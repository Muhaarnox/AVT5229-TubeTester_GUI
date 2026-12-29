"""The check of the stage of the amplifier panel in LTspice: it is started here,
its table is shown beside the figures of the program, and it leaves with the
stage it is of (``app.stage_check``)."""
from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QMessageBox, QWidget

from app import amp_report_pdf, workers
from app.amp_report_pdf import EngineFigures, figures_of_the_stage
from app.amplifier_report import method_label, source_label, why_no_stage
from app.stage_check import StageCheck
from app.stage_text import hd2_alone_mark
from app.verify_words import verify_step_text
from i18n_setup import t
from lm19 import ltspice_verify
from lm19.amp_engine import numbers_lack_screen_resistor, numbers_lack_windings
from lm19.amplifier.constants import KEY_HD3_NOT_READ
from lm19.amplifier.distortion import KEY_IA_MEAN_TUBE_B
from lm19.constants import TOPOLOGY_TRIODE
from lm19.label_formats import warned
from lm19.ltspice_raw import LTSPICE_EXE
from lm19.plotting.grids import reads_a_screen
from lm19.tube_model_base import (
    MODEL_TYPE_DEMPWOLF, MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN, ScreenOnAnodeModel,
)
from lm19.tube_params import tube_of_reference_model

if TYPE_CHECKING:
    from app.stage_of_the_panel import StageOfThePanel
    from lm19.amp_engine import AmpParams, AnalysisResult
    from lm19.app_config import AppConfig
    from lm19.ltspice_verify import VerifyRequest, VerifyResult, VerifyTube

log = logging.getLogger(__name__)


class _CannotBeChecked(Exception):
    """Why the stage on the panel is not checked, in the words of the user."""


class StageVerifier(QObject):
    """One check at a time: its thread, and what it came to."""

    def __init__(self, stage: "StageOfThePanel", config: "AppConfig", *,
                 last_analysis: Callable[[], Optional["AnalysisResult"]],
                 chosen_tube: Callable[[], str], window: QWidget) -> None:
        """``last_analysis`` — the one that stands on the panel (None: there is
        none); ``chosen_tube`` — the tube of a series that does not tell its
        own."""
        super().__init__(window)
        self._window = window
        self._stage = stage
        self._panel = stage.panel
        self._config = config
        self._last_analysis = last_analysis
        self._chosen_tube = chosen_tube
        self.check = StageCheck()
        self.worker: Optional[workers.AmpVerifyWorker] = None

    # ── a check is started ──

    def start(self) -> None:
        """Start LTspice verification of the last amplifier analysis."""
        result = self._last_analysis()
        ltspice = self._config.ltspice_exe or LTSPICE_EXE
        try:
            request = self._request_for(result, ltspice)
            self._let_the_last_worker_go()
        except _CannotBeChecked as why:
            QMessageBox.warning(self._window, t("report.Verify_btn"), str(why))
            return
        workdir = ltspice_verify.resolve_verify_workdir(
            self._config.ltspice_verify_dir,
            Path(__file__).resolve().parents[1])
        worker = workers.AmpVerifyWorker(request, str(workdir),
                                         ltspice_exe=ltspice)
        worker.progress.connect(self._on_progress)
        worker.finished_result.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        self.worker = worker
        self.check.start(self._stage.identity(), result)
        self._panel.set_verify_running(True)
        self._on_progress({"code": ltspice_verify.VERIFY_STEP_MODEL})
        worker.start()

    def _let_the_last_worker_go(self) -> None:
        """Worker reattach canon: cleanup the old worker BEFORE
        reassignment; a stuck thread keeps its reference and is visible."""
        if self.worker is None:
            return
        if not self.worker.cleanup():
            raise _CannotBeChecked(t("report.Verify_worker_stuck"))
        self.worker = None

    def _request_for(self, result: Optional["AnalysisResult"], ltspice: str) -> "VerifyRequest":
        """What LTspice is asked to simulate: the stage of the analysis
        ``result``, or why it cannot be."""
        if result is None or not result.per_source or result.params is None:
            raise _CannotBeChecked(why_no_stage(result))
        if not ltspice_verify.ltspice_available(ltspice):
            raise _CannotBeChecked(t("report.Verify_no_ltspice", path=ltspice))
        params = result.params
        # The SAME series the analysis ran on — the plot may hold several
        # lamps (Compare overlays) and the panel selects one of them.
        points = self._stage.points(params)
        if not points:
            raise _CannotBeChecked(t("amp.no_data"))
        _name, dist, _source = figures_of_the_stage(result)
        half_swing = (dist or {}).get("half_swing") or params.half_swing or 0.0
        if half_swing <= 0:
            raise _CannotBeChecked(t("report.Verify_needs_swing"))
        screen = self._screen_voltage(params, points)
        model_type, loaded = self._model_to_simulate(params)
        tube = self._tube_to_simulate(params, points, model_type, loaded)
        # two tubes in the pair: each is simulated by a model of its own
        points_b = self._stage.engine.points_of_tube_b(params)
        tube_b = (None if points_b is None else self._tube_to_simulate(
            dataclasses.replace(params, series_id=params.pp_tube_b_sid),
            points_b, model_type, loaded))
        return ltspice_verify.VerifyRequest(
            circuit=params.circuit,
            tube_type=tube.tube_type, topology=tube.topology, points=points,
            model_type=model_type, model=tube.model, data_label=tube.data_label,
            tube_b=tube_b,
            ub=params.ub, ug1_bias=params.ug1_bias,
            half_swing=float(half_swing), ug2=screen,
            # load, winding resistance and windings of THIS circuit
            **ltspice_verify.stage_fields_from_analysis(params),
            amp_sweep=self._panel.verify_sweep_cb.isChecked(),
            imd=self._panel.verify_imd_cb.isChecked(),
        )

    def _screen_voltage(self, params: "AmpParams", points: List[Dict]) -> Optional[float]:
        """What the screen of the stage stands at: the level it is analysed
        at, else the middle of the readings; None — a triode has none."""
        if params.ug2_filter or self._stage.plots.series_topology(
                params.series_id or 0) == TOPOLOGY_TRIODE:
            return params.ug2_filter
        screens = sorted(p.get("ug2", 0.0) for p in points
                         if reads_a_screen(p))
        if not screens:
            raise _CannotBeChecked(t("report.Verify_needs_ug2"))
        return screens[len(screens) // 2]

    def _model_to_simulate(self, params: "AmpParams") -> Tuple[str, bool]:
        """The type of the model, and whether it is the one the analysis was
        made on: THAT model is verified then, not a refit."""
        # An explicit fitter choice in the combo overrides Auto: the user
        # asked for THAT fitter → always a fresh fit (never the loaded
        # model, even of the same type — the basis line says which).
        asked = self._panel.verify_fitter_combo.currentData()
        if asked:
            return asked, False
        model_type = next(
            (s for s in params.sources
             if s in (MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF, MODEL_TYPE_REEFMAN)),
            MODEL_TYPE_KOREN)
        return model_type, model_type in params.sources

    def _tube_to_simulate(self, params: "AmpParams", points: List[Dict],
                          model_type: str, loaded: bool) -> "VerifyTube":
        """The tube of the series of ``params`` as LTspice is handed it.

        The mode and the type are those of the series, not of the scan
        setup: a fit starts from the reference set of the tube, and from
        that of another one it may never arrive. ``loaded`` — by the model
        the analysis takes for that series (the same lookup); a series that
        has none of the type is fitted.
        """
        plots, sid = self._stage.plots, params.series_id or 0
        model = (self._stage.engine.model_for_source(model_type, params)
                 if loaded else None)
        if isinstance(getattr(model, "anode_model", model), ScreenOnAnodeModel):
            # its netlist would need the screen tied to the anode:
            # a fresh fit in the mode of the series is verified
            model = None
        # (a reference model is of the tube of the reference)
        of_reference = tube_of_reference_model(model) if model is not None else None
        return ltspice_verify.VerifyTube(
            tube_type=(of_reference or plots.series_tube_type(sid)
                       or self._chosen_tube()),
            topology=plots.series_topology(sid), points=points,
            data_label=self._stage.data_label(params), model=model)

    # ── what it comes to ──

    def drop_the_check_of_another_stage(self) -> bool:
        """The stage on the panel, or what it is computed on, may be another
        now, or there may be none: a check in LTspice leaves with the stage
        it is of, and its place says so. Whether one has left."""
        if self.check.result is None:
            return False
        analysis = self._last_analysis()
        if self.check.result is None:
            # (a change of the stage had waited to be analysed: the check has
            # left with it already)
            return True
        if not self.check.left_by(None if analysis is None else self._stage.identity()):
            return False
        log.info("The LTspice check is taken off: the stage it is of is no "
                 "longer the one on the panel")
        self._panel.show_verify_results(warned(t("report.Verify_stale")))
        return True

    def cancel(self) -> None:
        """Stable cancel slot: acts on the current worker."""
        if self.worker is not None:
            self.worker.stop()

    def _on_progress(self, step: Dict) -> None:
        self._panel.show_verify_results(
            t("report.Verify_running", stage=verify_step_text(step)))

    def _on_done(self, verify_result: "VerifyResult") -> None:
        self._panel.set_verify_running(False)
        # (kept as it came: a report builds the table in its own language)
        self.check.finish(verify_result)
        if not self.drop_the_check_of_another_stage():
            self._panel.show_verify_results(self.table_html())

    def _on_failed(self, message: str) -> None:
        self._panel.set_verify_running(False)
        self.check.fail()
        self._panel.show_verify_results("")
        QMessageBox.critical(self._window, t("report.Verify_btn"),
                             t("report.Verify_failed", error=message))

    def table_html(self, *, show_path: bool = True) -> str:
        """The figures of LTspice beside those of the analysis the check was
        started from (``show_path`` — see ``build_verify_table_html``)."""
        return amp_report_pdf.build_verify_table_html(
            self.check.result, reference_figures(self.check.analysis), show_path=show_path)

    def shutdown(self) -> None:
        """Stop a check in LTspice before the window closes: a live thread
        freed with it ends the process - and LTspice with it, which left to
        itself goes on with a simulation nobody waits for."""
        if self.worker is not None and self.worker.cleanup(workers.AMP_VERIFY_ENDS_WITHIN_MS):
            self.worker = None


def reference_figures(result: Optional["AnalysisResult"]) -> Optional[EngineFigures]:
    """Engine-side numbers of the analysis ``result`` for the comparison
    table, with their basis.

    Prefers a model source (tightest comparison against the fitted
    ``.sub``) and falls back to measurements; the basis label always
    names the source and HD method (method-visibility rule). ``None`` —
    there are no figures to compare with.
    """
    if result is None:
        return None
    name, dist, source = figures_of_the_stage(result)
    if dist is None or source is None:
        return None

    # what the engine's column is: the source and the method, in
    # the words of the interface
    basis = t("report.Verify_col_engine",
              source=source_label(name, result.reference_tubes),
              method=method_label(dist.get("method")
                                  or source.method_used or "?"))
    sweep_amp = source.sweep_amp
    if numbers_lack_screen_resistor(source):
        # same for a screen resistor the engine could not compute
        basis += ", " + t("plot.Wl_no_screen_resistor")
        sweep_amp = None
    if numbers_lack_windings(source):
        # The simulation has the windings the request asked for, the
        # engine's numbers do not (the panel says why): the column
        # is labelled, and a sweep of the stage without windings is
        # no reference at all.
        basis += ", " + t("plot.Wl_no_windings")
        sweep_amp = None
    if source.nfb:
        # The simulated circuit has no feedback loop, and the figures
        # compared are those without it: the THD the panel gives with
        # the loop is not what this table checks.
        loop = source.nfb_loop
        basis += ", " + (
            t("report.Verify_loop_not_checked",
              thd=f"{loop['thd']:.2f}", hd2_only=hd2_alone_mark(loop, t))
            if loop else t("report.Verify_no_loop"))
    return EngineFigures(
        basis=basis, thd=dist.get("thd"), hd2=dist.get("hd2"), hd3=dist.get("hd3"),
        hd3_not_read=bool(dist.get(KEY_HD3_NOT_READ)),
        pout_fund_mw=dist.get("pout_fund_mw") or dist.get("pout_mw"),
        pout_is_fund=dist.get("pout_fund_mw") is not None,
        ia_mean=dist.get("ia_mean"), ia_mean_tube_b=dist.get(KEY_IA_MEAN_TUBE_B),
        imd=source.imd, sweep_amp=sweep_amp)
