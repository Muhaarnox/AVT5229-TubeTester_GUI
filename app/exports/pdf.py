"""The report of one measurement as a PDF: what it may hold, its pictures, its
file."""
from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING, Callable, ContextManager, Dict, List, Optional

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from app.exports.pictures import render_plot_pixmap
from app.exports.words import EXPORT_ERRORS, failure_text
from app.report_sections import (
    SECTION_DISTORTION,
    SECTION_NOMINAL,
    SECTION_PLOT_CURVES,
    SECTION_PLOT_TRANSFER,
    SECTION_QUALITY,
    SECTION_SCAN_SETTINGS,
    SECTION_SRK,
)
from i18n_setup import t
from lm19.analysis import average_srk
from lm19.app_config import AppConfig
from lm19.config import LampConfig
from lm19.quality import compute_quality

if TYPE_CHECKING:
    import pyqtgraph as pg

    from app.report import ReportStage, SrkBasis
    from app.report_options_dialog import ReportOptions

log = logging.getLogger(__name__)

# While a picture is taken the plots stand in it, and as they were after.
Context = Callable[[], ContextManager[None]]


def export_pdf(
    parent: QWidget,
    points: List[Dict],
    tube_type: str,
    lamp_id: str,
    lamp: Optional[LampConfig],
    srk_results: List[Dict],
    plot_widget: Optional["pg.PlotWidget"],
    transfer_widget: Optional["pg.PlotWidget"] = None,
    mfg_date: str = "",
    config: Optional[AppConfig] = None,
    scan_meta: Optional[Dict] = None,
    print_look: Optional[Context] = None,
    one_series: Optional[Context] = None,
    mode: Optional[str] = None,
    stage: Optional["ReportStage"] = None,
    srk_basis: Optional["SrkBasis"] = None,
    without_stage: Optional[Context] = None,
    why_no_stage: str = "report.Na_no_analysis",
    draw_curves: Optional[Callable[[], QPixmap]] = None,
) -> None:
    """Export the measurement report of ONE measurement as PDF.

    Args:
        parent: parent widget for dialogs.
        points: the points of the measurement the report is about.
        tube_type: lamp type name.
        lamp_id: unique lamp identifier.
        lamp: lamp configuration (optional).
        srk_results: list of SRK measurement dicts.
        plot_widget: 2D plot widget to render as image.
        transfer_widget: transfer plot widget (optional).
        mfg_date: manufacturing date "YYYY-MM" ("" = unknown).
        config: AppConfig for report defaults; None = silent full export
            (no options dialog — legacy/test path).
        scan_meta: measurement metadata for the scan-settings section.
        print_look: a context in which the plots are drawn for a
            black-and-white printer; given, the options dialog offers
            that choice, and the pictures of the report are taken inside
            it when the choice is made.
        one_series: a context in which the plots show the series of the
            report alone; the pictures are taken inside it. Without it
            the plots are pictured as they stand.
        mode: the mode the measurement was taken in — named in the
            title, and the catalogue values compared with are those of
            that mode.
        stage: the amplifier stage whose working line is on the plot,
            when that line belongs to the measurement of the report.
        srk_basis: where and how the S/R/K were obtained, when not as
            the record ``scan_meta`` says.
        without_stage: a context in which the plots carry no working
            line. The pictures are taken inside it whenever the report
            does not describe the stage: a line of a stage the text
            says nothing about belongs to no stage the reader can name.
        why_no_stage: the key of what the options say of the distortion
            when there is no ``stage``: how to get one here, or where.
        draw_curves: draws the curves of the measurement for the report
            itself, in the place of a picture of ``plot_widget``: a plot
            of a tab is laid out for the window, with whatever else is
            ticked on it.
    """
    from app.report import generate_pdf_report

    if not points:
        QMessageBox.warning(parent, t("msg.Export_PDF"), t("msg.Op_no_data"))
        return

    srk_data = average_srk(srk_results)
    available = {
        SECTION_NOMINAL: "" if lamp else "report.Na_no_lamp",
        SECTION_SCAN_SETTINGS: "" if scan_meta else "report.Na_no_meta",
        SECTION_SRK: "" if srk_data else "report.Na_no_srk",
        SECTION_QUALITY: "" if lamp else "report.Na_no_quality",
        SECTION_DISTORTION: "" if stage is not None else why_no_stage,
        SECTION_PLOT_CURVES: ("" if plot_widget is not None or draw_curves is not None
                              else "report.Na_no_image"),
        SECTION_PLOT_TRANSFER: ("" if transfer_widget is not None
                                else "report.Na_no_image"),
    }
    opts = _options(parent, available, config, bw_print_offered=print_look is not None)
    if opts is None:
        return

    path, _ = QFileDialog.getSaveFileName(
        parent, t("msg.Export_PDF"), "", t("msg.PDF_filter"),
    )
    if not path:
        return
    try:
        quality = (compute_quality(points, lamp, srk_data, mode=mode)
                   if lamp else None)
        described = stage if SECTION_DISTORTION in opts.sections else None

        for_print = (print_look() if opts.bw_print and print_look is not None
                     else nullcontext())
        alone = one_series() if one_series is not None else nullcontext()
        bare = (without_stage() if described is None
                and without_stage is not None else nullcontext())
        with bare, alone, for_print:
            plot_pixmap = (None if SECTION_PLOT_CURVES not in opts.sections
                           else draw_curves() if draw_curves is not None
                           else render_plot_pixmap(plot_widget))
            transfer_pixmap = (render_plot_pixmap(transfer_widget)
                               if transfer_widget is not None
                               and SECTION_PLOT_TRANSFER in opts.sections else None)

        generate_pdf_report(
            path=path,
            tube_type=tube_type,
            lamp_id=lamp_id,
            lamp_config=lamp,
            points=points,
            srk=srk_data,
            quality=quality,
            stage=described,
            plot_image=plot_pixmap,
            transfer_image=transfer_pixmap,
            mfg_date=mfg_date,
            sections=opts.sections,
            language=opts.language,
            scan_meta=scan_meta,
            mode=mode,
            srk_basis=srk_basis,
        )
        QMessageBox.information(
            parent, t("msg.Export_PDF"), t("msg.PDF_saved", path=path),
        )
    except EXPORT_ERRORS as exc:
        log.exception("PDF export failed")
        QMessageBox.critical(
            parent, t("msg.Export_PDF"),
            t("msg.PDF_error", error=failure_text(exc)),
        )


def _options(parent: QWidget, available: Dict[str, str], config: Optional[AppConfig], *,
             bw_print_offered: bool) -> Optional["ReportOptions"]:
    """What of the report is asked for: as the dialog of the options was
    answered (``None`` — it was given up) or, without a ``config``, all there
    is something to print in."""
    from app.report_options_dialog import ReportOptions, ask_report_options

    if config is None:
        return ReportOptions(
            sections={sid for sid, reason in available.items() if not reason},
            language="en")
    return ask_report_options(parent, available, config, bw_print_offered=bw_print_offered)
