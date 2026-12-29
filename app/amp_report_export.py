"""The PDF report of the stage on the amplifier panel, from the button to the
file: what it may hold, what the user takes of that, and its parts put together
in the language of the documents (``app.amp_report_pdf`` lays them out)."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Set, Tuple

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from app import amp_report_pdf, export_manager, report_options_dialog
from app.amp_control_panel import OPT_RA_UNAVAILABLE_TIPS
from app.amp_report_pdf import figures_of_the_stage
from app.amp_results_text import swing_shown
from app.amplifier_report import method_label, source_label, why_no_stage
from app.export_manager import EXPORT_ERRORS, failure_text
from app.report import mode_word, section_word
from app.report_sections import (
    AMP_REPORT_SECTIONS, SECTION_AMP_LTSPICE, SECTION_AMP_PARETO, SECTION_AMP_RA_SWEEP,
    SECTION_AMP_RESULTS, SECTION_AMP_SPECTRUM, SECTION_AMP_THD_SWEEP,
)
from i18n_setup import locale_override, t
from lm19.config import LampConfig, find_lamp
from lm19.label_formats import PARTS_SEPARATOR

if TYPE_CHECKING:
    from app.amplifier_tab import AmplifierTab
    from app.optimize_controller import OptimizerOfTheStage
    from app.plot_records import RecordsOfThePlots
    from app.stage_of_the_panel import StageOfThePanel
    from app.stage_verifier import StageVerifier
    from lm19.amp_engine import AmpParams, AnalysisResult
    from lm19.app_config import AppConfig

log = logging.getLogger(__name__)


class ReportOfTheStage:
    """Makes a report of the analysis that stands on the panel."""

    def __init__(self, stage: "StageOfThePanel", tab: "AmplifierTab", optimizer: "OptimizerOfTheStage",
                 verifier: "StageVerifier", config: "AppConfig", *, window: QWidget,
                 last_analysis: Callable[[], Optional["AnalysisResult"]],
                 lamps: Callable[[], List[LampConfig]], chosen_tube: Callable[[], str],
                 records: "RecordsOfThePlots") -> None:
        """``chosen_tube`` — the tube of a scan that does not tell its own."""
        self._stage = stage
        self._tab = tab
        self._optimizer = optimizer
        self._verifier = verifier
        self._config = config
        self._window = window
        self._last_analysis = last_analysis
        self._lamps = lamps
        self._chosen_tube = chosen_tube
        self._records = records

    def export(self) -> None:
        """Export the last amplifier analysis as a PDF report."""
        title = t("msg.Export_PDF")
        result = self._last_analysis()
        if result is None or not result.per_source:
            QMessageBox.warning(self._window, title, why_no_stage(result))
            return
        opts = report_options_dialog.ask_report_options(
            self._window, self.missing(result), self._config,
            specs=AMP_REPORT_SECTIONS, session_key="amp")
        if opts is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self._window, title, "", t("msg.PDF_filter"))
        if not path:
            return
        try:
            # the DOCUMENT text follows the configured report language;
            # the panel keeps the UI language (report-language contract). The
            # THD/Ra/Pareto images are WYSIWYG screenshots of UI plots;
            # the spectrum is generated fresh inside the override.
            with locale_override(report_options_dialog.resolve_report_language(self._config)):
                self._write(path, result, opts.sections)
            QMessageBox.information(self._window, title, t("msg.PDF_saved", path=path))
        except EXPORT_ERRORS as exc:
            log.exception("Amplifier PDF export failed")
            QMessageBox.critical(self._window, title, t("msg.PDF_error", error=failure_text(exc)))

    def missing(self, result: "AnalysisResult") -> Dict[str, str]:
        """Of every section of the report why there is none of it — the key of
        the words, "" for one there is."""
        tab, dist = self._tab, figures_of_the_stage(result)[1]
        return {
            SECTION_AMP_RESULTS: "",
            SECTION_AMP_LTSPICE: self._verifier.check.why_not_printed,
            SECTION_AMP_SPECTRUM: "" if dist else "report.Na_no_spectrum",
            SECTION_AMP_THD_SWEEP: "" if tab.thd_pout_plot.rows else "report.Na_no_sweep",
            SECTION_AMP_RA_SWEEP: self._why_no_load_sweep(result.params),
            SECTION_AMP_PARETO: "" if tab.pareto_plot.points else "report.Na_no_pareto",
        }

    def _why_no_load_sweep(self, params: "AmpParams") -> str:
        """Why the plot of the distortion against the load cannot go
        into a report — the key of the reason — or "" when it can. A
        pair and a follower have no such sweep by their make-up: told to
        "run the analysis first", the user is sent for what never
        comes."""
        if self._tab.hd_ra_plot.rows:
            return ""
        if params.circuit in OPT_RA_UNAVAILABLE_TIPS:
            return "report.Na_no_ra_sweep"
        return "report.Na_no_sweep"

    # ── the parts of the document ──

    def _write(self, path: str, result: "AnalysisResult", sections: Set[str]) -> None:
        # the figures the report is about: of the pair for a pair
        name, dist, source = figures_of_the_stage(result)
        method = (dist or {}).get("method") or (
            source.method_used if source is not None else "")
        params = result.params
        amp_report_pdf.generate_amp_pdf_report(
            path,
            tube_type=self.title(params),
            header_lines=amp_report_pdf.build_amp_header_lines(
                params,
                data_label=self._stage.data_label(params),
                sources=amp_report_pdf.figures_computed_on(result),
                reference_tubes=result.reference_tubes,
                used_method=method,
                methods_by_source={
                    key: sr.dist.get("method") or sr.method_used
                    for key, sr in result.per_source.items() if sr.dist},
                # (of the figures in the text; the spectrum names its source)
                analysed_swing=swing_shown(result),
                tube_b=self._stage.name_of_tube_b(params)),
            results_html=(self._tab.format_results_html(result)
                          if SECTION_AMP_RESULTS in sections else ""),
            images=self._pictures(sections),
            # the document may leave the computer: the folder
            # of the simulation files is named, not its path
            verify_html=(self._verifier.table_html(show_path=False)
                         if SECTION_AMP_LTSPICE in sections
                         and not self._verifier.check.why_not_printed else ""),
            spectrum_html=(amp_report_pdf.build_spectrum_table_html(dist, PARTS_SEPARATOR.join((
                source_label(name, result.reference_tubes), method_label(method))))
                if SECTION_AMP_SPECTRUM in sections and dist else ""),
            optimizer_html=(self._what_the_optimizer_offers(params)
                            if SECTION_AMP_PARETO in sections else ""),
        )

    def _pictures(self, sections: Set[str]) -> List[Tuple[str, QPixmap]]:
        """The plots of the tab, each under its caption."""
        tab = self._tab
        return [(t(caption), export_manager.render_plot_pixmap(plot)) for section, caption, plot in (
            (SECTION_AMP_THD_SWEEP, "amp.thd_vs_amplitude", tab.thd_pout_plot),
            (SECTION_AMP_RA_SWEEP, "amp.hd_vs_ra", tab.hd_ra_plot),
            (SECTION_AMP_PARETO, "amp.pareto_title", tab.pareto_plot))
            if section in sections]

    def _what_the_optimizer_offers(self, params: "AmpParams") -> str:
        """The block of the optimizer: what the run was asked, not what the
        panel holds by now ("Pa max 6 W" stood over a point of 9.16 W)."""
        optimizer = self._optimizer
        asked = optimizer.asked or self._stage.panel.optimizer_constraints()
        return amp_report_pdf.build_optimizer_html(
            optimizer.result, asked,
            at_the_best=optimizer.stands_at_the_best_point(params, asked),
            feedback=bool(params.nfb_db))

    # ── what it is a report of ──

    def title(self, params: "AmpParams") -> str:
        """What an amplifier report is about, for its title: the tube,
        the lamp and the mode of the data analysed — and, for a pair of
        two different tubes, the second one."""
        tube, lamp_id = self.subject(params)
        sid = self._stage.analysed_series(params)
        parts = [tube, lamp_id,
                 section_word(self._records.record_of(sid), find_lamp(self._lamps(), tube), t),
                 mode_word(self._stage.plots.series_topology(sid), t)]
        title = PARTS_SEPARATOR.join(part for part in parts if part)
        tube_b = self._stage.name_of_tube_b(params)
        return f"{title} + {tube_b}" if tube_b else title

    def subject(self, params: "AmpParams") -> Tuple[str, str]:
        """``(tube type, lamp id)`` of the data an analysis ran on.

        The lamp selector and the lamp panel describe the NEXT run. The
        series analysed may be a measurement shown from Compare — of
        another tube and another lamp: its points carry both. The
        current scan is of the tube it was started on and of the lamp
        on the panel. A series of an unknown tube goes by its label.
        """
        sid = params.series_id or 0
        plots = self._stage.plots
        if sid == 0 or not any(p.get("series_id", 0) == sid
                               for p in plots.points):
            return (plots.scan_tube_type or self._chosen_tube(),
                    self._records.lamp_of_the_scan()[0])
        tube = plots.series_tube_type(sid)
        # (the label names the lamp already)
        return ((tube, plots.series_lamp_id(sid)) if tube
                else (self._stage.data_label(params), ""))
