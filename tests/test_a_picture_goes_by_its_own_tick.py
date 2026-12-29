"""A picture of a document is there when its own section is ticked, and only then.

Three documents have pictures: the report of a scan, the report of an amplifier
and the certificate of a match. Each asks for a section by its name, one line
from the next one's: the load sweep that goes by the tick of the drive is there
in every document that has both.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

import pytest
from PySide6.QtWidgets import QWidget

from app import amp_report_pdf, compare_matching, compare_tab, export_manager, main_window, match_certificate, report
from app import report_options_dialog
from app.exports import pdf
from app.main_window import MainWindow
from app.report_options_dialog import ReportOptions
from app.report_sections import (
    AMP_SECTION_IDS, CERT_SECTION_IDS, SECTION_AMP_PARETO, SECTION_AMP_RA_SWEEP, SECTION_AMP_THD_SWEEP,
    SECTION_CERT_PLOT, SECTION_IDS, SECTION_PLOT_CURVES, SECTION_PLOT_TRANSFER,
)
from i18n_setup import t
from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.tube_matching import MATCH_MODE_GROUPS, CurveMatchResult
from tests._fixtures import LawTriode, make_triode_points
from tests.test_match_certificate import _compare_group, _compare_setup

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture
def ticked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Set[str]:
    """The sections the user has ticked in the dialog before the document."""
    chosen: Set[str] = set()
    monkeypatch.setattr(report_options_dialog, "ask_report_options",
                        lambda *_args, **_more: ReportOptions(sections=set(chosen), language="en"))
    for module in (pdf, main_window, compare_matching):
        monkeypatch.setattr(module.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *_args, **_more: (str(tmp_path / "one.pdf"), "")))
        monkeypatch.setattr(module.QMessageBox, "information", staticmethod(lambda *_args, **_more: None))
        monkeypatch.setattr(module.QMessageBox, "critical", staticmethod(
            lambda _parent, _title, text, *_more: pytest.fail(f"the export failed: {text}")))
    return chosen


def _ways(picture: str, sections: Iterable[str]) -> List[Set[str]]:
    """It alone, and everything but it."""
    return [{picture}, set(sections) - {picture}]


@pytest.mark.parametrize("picture, image", [
    (SECTION_PLOT_CURVES, "plot_image"), (SECTION_PLOT_TRANSFER, "transfer_image")])
def test_of_the_report_of_a_scan(
        ticked: Set[str], monkeypatch: pytest.MonkeyPatch, picture: str, image: str) -> None:
    drawn: Dict[str, Any] = {}
    monkeypatch.setattr(pdf, "render_plot_pixmap", lambda widget: widget)
    monkeypatch.setattr(report, "generate_pdf_report", lambda **given: drawn.update(given))
    curves, transfer = QWidget(), QWidget()
    from lm19.app_config import AppConfig
    for there, sections in zip((True, False), _ways(picture, SECTION_IDS)):
        ticked.clear()
        ticked.update(sections)
        export_manager.export_pdf(
            parent=None, points=make_triode_points(), tube_type="6SN7", lamp_id="L1", lamp=None,
            srk_results=[], plot_widget=curves, transfer_widget=transfer, config=AppConfig())
        assert (drawn[image] is not None) is there, sections
        assert {"plot_image": drawn["plot_image"] in (None, curves),
                "transfer_image": drawn["transfer_image"] in (None, transfer)} == {
                    "plot_image": True, "transfer_image": True}


@pytest.mark.parametrize("picture, title", [
    (SECTION_AMP_THD_SWEEP, "amp.thd_vs_amplitude"), (SECTION_AMP_RA_SWEEP, "amp.hd_vs_ra"),
    (SECTION_AMP_PARETO, "amp.pareto_title")])
def test_of_the_report_of_an_amplifier(
        window: MainWindow, ticked: Set[str], monkeypatch: pytest.MonkeyPatch, picture: str, title: str) -> None:
    drawn: Dict[str, Any] = {}
    monkeypatch.setattr(export_manager, "render_plot_pixmap", lambda widget: widget)
    monkeypatch.setattr(amp_report_pdf, "generate_amp_pdf_report", lambda _path, **given: drawn.update(given))
    monkeypatch.setattr(window.amplifier_tab, "format_results_html", lambda _result: "")
    window.amplifier.result = AnalysisResult(
        per_source={SOURCE_MEASUREMENTS: SourceResult()}, params=AmpParams(ub=250.0, ra=10.0, ug1_bias=-5.0))
    of = {t("amp.thd_vs_amplitude"): window.amplifier_tab.thd_pout_plot,
          t("amp.hd_vs_ra"): window.amplifier_tab.hd_ra_plot, t("amp.pareto_title"): window.amplifier_tab.pareto_plot}
    for there, sections in zip((True, False), _ways(picture, AMP_SECTION_IDS)):
        ticked.clear()
        ticked.update(sections)
        window.amplifier.report.export()
        assert (t(title) in dict(drawn["images"])) is there, sections
        # ... and each under its own title
        assert all(widget is of[said] for said, widget in drawn["images"])


def test_of_a_certificate(ticked: Set[str], monkeypatch: pytest.MonkeyPatch) -> None:
    written: Dict[str, Any] = {}
    monkeypatch.setattr(export_manager, "render_group_overlay_pixmap", lambda _members, **_look: "the picture")
    monkeypatch.setattr(match_certificate, "generate_certificate_pdf", lambda _path, **given: written.update(given))
    tab = compare_tab.CompareTab()
    entries, pair_info = _compare_setup()
    tube = LawTriode()
    for entry in entries:
        entry["points"] = [{"ua": ua, "ug1": -8.0, "ia": tube.ia(ua, -8.0)} for ua in (200.0, 250.0)]
    tab.matching.entries = entries
    tab.matching.result = CurveMatchResult(
        mode=MATCH_MODE_GROUPS, groups=[_compare_group([0, 1], 3.0)], unmatched=[2], pair_info=pair_info)
    for there, sections in zip((True, False), _ways(SECTION_CERT_PLOT, CERT_SECTION_IDS)):
        ticked.clear()
        ticked.update(sections)
        tab.matching._export_certificate()
        assert written["image"] == ("the picture" if there else None), sections
