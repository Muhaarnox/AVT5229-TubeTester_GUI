"""The pages of an HTML-bodied PDF report, and what the amplifier
report says in its header.

A flowing document left the caption of a figure at the foot of one page
and the figure on the next, with one footer saying "p. 1" on the last
of four pages. The header named the tube of the lamp selector, the
lamp of the lamp panel and the anode load of a single tube — whatever
tube, lamp and circuit the analysed data were of.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from PySide6.QtCore import QSize
from PySide6.QtGui import QColor, QPdfWriter, QPixmap
from PySide6.QtPdf import QPdfDocument
from PySide6.QtWidgets import QApplication

import app.amp_report_pdf as amp_report_pdf
import app.report as report
import app.report_options_dialog as report_options_dialog
from app.amp_report_pdf import build_amp_header_lines
from app.amplifier_tab import source_label
from app.main_window import MainWindow
from app.pdf_doc import FIGURE_WIDTH_SHARE, print_html_pdf
from app.report import mode_word
from app.ui_theme import COLOR_WHITE
from i18n_setup import available_locales, t, translator_for
from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
from lm19.amplifier import PushPullLoadLine
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    HD_METHOD_5POINT,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
# a figure of the proportions a plot is exported with
PLOT_PX = (1600, 1000)
LINE = "<p>a line of the body</p>"
OVERLAY_SID = 1
# a page rendered to look for ink on it, and what counts as ink
PAGE_PICTURE_PX = (300, 424)
INK_LIGHTNESS = 200


def _figure(width: int = PLOT_PX[0], height: int = PLOT_PX[1]) -> QPixmap:
    pixmap = QPixmap(width, height)
    pixmap.fill(QColor(COLOR_WHITE))
    return pixmap


def _pages(path: Path) -> List[str]:
    """The text of every page of a PDF."""
    document = QPdfDocument()
    assert document.load(str(path)) == QPdfDocument.Error.None_
    return [document.getAllText(page).text()
            for page in range(document.pageCount())]


def _printed(tmp_path: Path, name: str, lines: int,
             figures: List[Tuple[str, QPixmap]],
             footer: bool = True) -> List[str]:
    path = tmp_path / f"{name}.pdf"
    print_html_pdf(
        str(path), [LINE * lines], figures,
        footer=(lambda page: f"<p>footer of page {page}</p>")
        if footer else None)
    return _pages(path)


# ── the printer ───────────────────────────────────────────────────────

class TestTheTablesOfTheReports:
    """One piece of markup opens the tables of every HTML report: one
    plain line between the cells. Left to the ``border`` attribute a
    table frames every cell on its own, embossed."""

    @staticmethod
    def _table(markup: str):
        from PySide6.QtGui import QTextDocument, QTextTable

        document = QTextDocument()
        document.setHtml(
            f"{markup}<tr><th>a</th><th>b</th></tr>"
            "<tr><td>1</td><td>2</td></tr></table>")
        (table,) = [frame for frame in document.rootFrame().childFrames()
                    if isinstance(frame, QTextTable)]
        return document, table

    @pytest.mark.parametrize("name", ["TABLE_OPEN", "TABLE_OPEN_WIDE"])
    def test_the_cells_share_one_plain_line(self, qapp: QApplication,
                                            name: str) -> None:
        from PySide6.QtGui import QTextFrameFormat

        import app.pdf_doc as pdf_doc

        # the document is kept: a table dies with it
        _document, table = self._table(getattr(pdf_doc, name))
        layout = table.format()
        assert layout.borderCollapse()
        assert layout.borderStyle() == (
            QTextFrameFormat.BorderStyle.BorderStyle_Solid)
        assert layout.border() == 1.0 and layout.cellSpacing() == 0.0

    def test_the_wide_table_takes_the_page(self, qapp: QApplication) -> None:
        from PySide6.QtGui import QTextLength

        import app.pdf_doc as pdf_doc

        _wide_doc, wide = self._table(pdf_doc.TABLE_OPEN_WIDE)
        _plain_doc, plain = self._table(pdf_doc.TABLE_OPEN)
        assert wide.format().width().type() == (
            QTextLength.Type.PercentageLength)
        assert wide.format().width().rawValue() == 100.0
        assert plain.format().width().type() != (
            QTextLength.Type.PercentageLength)

    def test_every_report_opens_its_tables_with_it(self) -> None:
        import app.compare_report as compare_report
        import app.match_certificate as match_certificate
        import app.pdf_doc as pdf_doc

        assert amp_report_pdf._TABLE_OPEN is pdf_doc.TABLE_OPEN
        assert match_certificate._TABLE_OPEN is pdf_doc.TABLE_OPEN
        assert compare_report._TABLE_OPEN is pdf_doc.TABLE_OPEN_WIDE


class TestEveryPageHasItsFooter:

    def test_with_its_own_number(self, qapp: QApplication,
                                 tmp_path: Path) -> None:
        pages = _printed(tmp_path, "long", 300, [])
        assert len(pages) >= 3
        for number, text in enumerate(pages, start=1):
            assert text.count("footer of page") == 1, number
            assert f"footer of page {number}" in text
            # every page carries its share of the body, none twice
            assert "a line of the body" in text, number
        assert sum(text.count("a line of the body") for text in pages) == 300

    def test_the_body_of_a_later_page_is_on_that_page(
            self, qapp: QApplication, tmp_path: Path) -> None:
        """The text of a PDF page is extracted wherever it was drawn,
        off the sheet too: only the picture of the page tells whether
        the reader sees it."""
        path = tmp_path / "ink.pdf"
        print_html_pdf(str(path), [LINE * 300], [])
        document = QPdfDocument()
        assert document.load(str(path)) == QPdfDocument.Error.None_
        assert document.pageCount() >= 3
        for page in range(document.pageCount() - 1):
            image = document.render(page, QSize(*PAGE_PICTURE_PX))
            # the upper half of a full page of text
            inked = sum(
                1 for y in range(0, PAGE_PICTURE_PX[1] // 2, 2)
                for x in range(0, PAGE_PICTURE_PX[0], 2)
                if image.pixelColor(x, y).alpha() > 0
                and image.pixelColor(x, y).lightness() < INK_LIGHTNESS)
            assert inked > 0, page

    def test_the_last_page_of_figures_too(self, qapp: QApplication,
                                          tmp_path: Path) -> None:
        figures = [(f"caption {n}", _figure()) for n in range(5)]
        pages = _printed(tmp_path, "figures", 3, figures)
        assert len(pages) >= 2
        assert f"footer of page {len(pages)}" in pages[-1]

    def test_the_body_does_not_run_into_it(self, qapp: QApplication,
                                           tmp_path: Path) -> None:
        """A page holds fewer lines when it has a footer to hold."""
        with_footer = _printed(tmp_path, "with", 400, [])
        without = _printed(tmp_path, "without", 400, [], footer=False)
        assert with_footer[0].count("a line of the body") < (
            without[0].count("a line of the body"))

    def test_no_footer_asked_no_footer_drawn(self, qapp: QApplication,
                                             tmp_path: Path) -> None:
        pages = _printed(tmp_path, "bare", 5, [], footer=False)
        assert "footer" not in "".join(pages)


class TestAFigureStaysUnderItsCaption:

    def _lines_that_leave_no_room(self, tmp_path: Path) -> int:
        """Lines of body after which a caption still fits the first
        page and its figure does not."""
        for lines in range(10, 200, 5):
            alone = _printed(tmp_path, f"alone{lines}", lines, [])
            both = _printed(tmp_path, f"both{lines}", lines,
                            [("the caption", _figure())])
            if len(alone) == 1 and len(both) == 2:
                return lines
        raise AssertionError("no such amount of text found")

    def test_the_caption_goes_to_the_next_page_with_it(
            self, qapp: QApplication, tmp_path: Path) -> None:
        lines = self._lines_that_leave_no_room(tmp_path)
        pages = _printed(tmp_path, "torn", lines,
                         [("the caption", _figure())])
        assert "the caption" not in pages[0]
        assert "the caption" in pages[1]
        assert pages[0].count("a line of the body") == lines

    def test_two_figures_share_a_page(self, qapp: QApplication,
                                      tmp_path: Path) -> None:
        pages = _printed(tmp_path, "two", 0, [
            ("first caption", _figure()), ("second caption", _figure())])
        assert len(pages) == 1
        assert pages[0].index("first caption") < pages[0].index(
            "second caption")

    def test_the_third_one_takes_the_next(self, qapp: QApplication,
                                          tmp_path: Path) -> None:
        pages = _printed(tmp_path, "three", 0, [
            (f"caption {n}", _figure()) for n in (1, 2, 3)])
        assert len(pages) == 2
        assert "caption 3" in pages[1] and "caption 3" not in pages[0]

    def test_a_figure_taller_than_a_page_is_made_to_fit_one(
            self, qapp: QApplication, tmp_path: Path) -> None:
        pages = _printed(tmp_path, "tall", 0,
                         [("a tall one", _figure(400, 4000))])
        assert len(pages) == 1 and "a tall one" in pages[0]

    def test_a_figure_does_not_take_the_whole_width(self) -> None:
        """Two plots have to fit a page: at full width they do not."""
        assert 0.5 < FIGURE_WIDTH_SHARE < 0.95

    def test_figures_follow_the_text(self, qapp: QApplication,
                                     tmp_path: Path) -> None:
        pages = _printed(tmp_path, "after", 3, [("the caption", _figure())])
        assert len(pages) == 1
        assert pages[0].rindex("a line of the body") < pages[0].index(
            "the caption")


# ── the header of the amplifier report ────────────────────────────────

class TestTheHeaderNamesTheLoadOfItsCircuit:

    def _header(self, circuit: str) -> str:
        return "\n".join(build_amp_header_lines(AmpParams(
            circuit=circuit, ub=300.0, ra=5.2, pp_raa=8.0, cf_rk=3.3,
            cf_rl=12.0, ug1_bias=-11.0, hd_method=HD_METHOD_5POINT)))

    def test_a_pair_has_its_anode_to_anode_load(self) -> None:
        header = self._header(CIRCUIT_PP)
        assert "Raa 8 k" in header
        assert "Ra 5.2 k" not in header

    def test_a_follower_has_its_two_resistors(self) -> None:
        header = self._header(CIRCUIT_CF)
        assert "Rk 3.3 k" in header and "Rl 12 k" in header
        assert "Ra 5.2 k" not in header and "Raa " not in header

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR])
    def test_a_single_tube_has_its_anode_load(self, circuit: str) -> None:
        header = self._header(circuit)
        assert "Ra 5.2 k" in header and "Raa " not in header

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_every_circuit_goes_by_its_name(self, circuit: str) -> None:
        assert t(f"amp.circuit_{circuit}") != circuit
        assert f"{t(f"amp.circuit_{circuit}")}, Ub 300 V" in self._header(circuit)

    def test_a_header_without_data_names_none(self) -> None:
        assert build_amp_header_lines(None) == []
        assert t("report.Amp_data", label="")[:4] not in self._header(
            CIRCUIT_SE)


# ── whose data the report is about ────────────────────────────────────

def _series(sid: int, **stamp: str) -> List[Dict]:
    return [{"ua": float(ua), "ug1": ug1, "series_id": sid,
             "ia": max(0.1, 0.1 * ua + 4.0 * (ug1 + 10.0)), **stamp}
            for ug1 in (-8.0, -6.0, -4.0, -2.0)
            for ua in (50.0, 150.0, 250.0)]


class TestTheReportIsAboutTheDataAnalysed:

    def test_a_series_shown_from_compare_brings_its_tube_and_lamp(
            self, window: MainWindow) -> None:
        window.plot_mgr.points = _series(
            OVERLAY_SID, lamp_type="6N6P", lamp_id="pair-B")
        window.plot_mgr.series_labels = {OVERLAY_SID: "6N6P pair-B"}
        assert window.lamp_combo.currentText() != "6N6P"
        subject = window.amplifier.report.subject(
            AmpParams(series_id=OVERLAY_SID))
        assert subject == ("6N6P", "pair-B")

    def test_the_current_scan_is_of_the_tube_it_was_started_on(
            self, window: MainWindow) -> None:
        window.plot_mgr.points = _series(0)
        window.plot_mgr.scan_tube_type = "EL84"
        window.lamp_panel.lamp_id_edit.setText("L7")
        assert window.amplifier.report.subject(AmpParams(series_id=0)) == (
            "EL84", "L7")
        assert window.amplifier.report.subject(AmpParams(series_id=None)) == (
            "EL84", "L7")

    def test_a_scan_without_a_stamp_is_of_the_selected_tube(
            self, window: MainWindow) -> None:
        window.plot_mgr.points = _series(0)
        window.plot_mgr.scan_tube_type = ""
        tube, _lamp = window.amplifier.report.subject(AmpParams(series_id=0))
        assert tube == window.lamp_combo.currentText()

    def test_a_series_of_an_unknown_tube_goes_by_its_label(
            self, window: MainWindow) -> None:
        window.plot_mgr.points = _series(OVERLAY_SID)
        window.plot_mgr.series_labels = {OVERLAY_SID: "a foreign scan"}
        window.plot_mgr.render_all()
        subject = window.amplifier.report.subject(
            AmpParams(series_id=OVERLAY_SID))
        assert subject == ("a foreign scan", "")

    def test_the_lamp_of_a_series_is_read_off_its_points(
            self, window: MainWindow) -> None:
        window.plot_mgr.points = _series(0) + _series(
            OVERLAY_SID, lamp_id="pair-B")
        assert window.plot_mgr.series_lamp_id(OVERLAY_SID) == "pair-B"
        assert window.plot_mgr.series_lamp_id(0) == ""
        assert window.plot_mgr.series_lamp_id(7) == ""


class TestTheDataAreNamedInWords:
    """A report never names data by the number a series has inside the
    program."""

    def _fed(self, window: MainWindow, labels: Dict[int, str]) -> None:
        window.plot_mgr.points = _series(0) + _series(OVERLAY_SID)
        window.plot_mgr.series_labels = dict(labels)
        window.plot_mgr.render_all()

    def test_the_current_scan_is_the_current_scan(
            self, window: MainWindow) -> None:
        self._fed(window, {})
        window.amp_engine._series_labels.pop(0, None)
        assert window.amplifier.stage.data_label(AmpParams(series_id=0)) == t(
            "report.Amp_data_current")
        assert window.amplifier.stage.data_label(AmpParams(series_id=None)) == t(
            "report.Amp_data_current")

    def test_a_series_without_a_label_is_a_series_in_words(
            self, window: MainWindow) -> None:
        self._fed(window, {})
        window.amp_engine._series_labels.pop(OVERLAY_SID, None)
        assert window.amplifier.stage.data_label(
            AmpParams(series_id=OVERLAY_SID)) == t(
                "report.Amp_data_series", n=OVERLAY_SID)

    def test_a_labelled_series_goes_by_its_label(
            self, window: MainWindow) -> None:
        self._fed(window, {OVERLAY_SID: "a foreign scan"})
        assert window.amplifier.stage.data_label(
            AmpParams(series_id=OVERLAY_SID)) == "a foreign scan"

    def test_the_second_tube_of_a_pair_is_named_by_its_series(
            self, window: MainWindow) -> None:
        self._fed(window, {OVERLAY_SID: "E2 pentode"})
        apart = AmpParams(circuit=CIRCUIT_PP, pp_matched=False,
                          pp_tube_b_sid=OVERLAY_SID)
        assert window.amplifier.stage.name_of_tube_b(apart) == "E2 pentode"
        assert window.amplifier.report.title(apart).endswith(" + E2 pentode")

    def test_a_second_tube_without_a_label_is_still_named(
            self, window: MainWindow) -> None:
        self._fed(window, {})
        window.plot_mgr.series_labels.pop(OVERLAY_SID, None)
        apart = AmpParams(circuit=CIRCUIT_PP, pp_matched=False,
                          pp_tube_b_sid=OVERLAY_SID)
        assert window.amplifier.stage.name_of_tube_b(apart) == t(
            "report.Amp_data_series", n=OVERLAY_SID)

    @pytest.mark.parametrize("stage", [
        dict(circuit=CIRCUIT_PP, pp_matched=True, pp_tube_b_sid=OVERLAY_SID),
        dict(circuit=CIRCUIT_PP, pp_matched=False, pp_tube_b_sid=None),
        dict(circuit=CIRCUIT_SE, pp_matched=False, pp_tube_b_sid=OVERLAY_SID),
    ])
    def test_any_other_stage_has_no_second_tube(
            self, window: MainWindow, stage: Dict) -> None:
        self._fed(window, {OVERLAY_SID: "E2 pentode"})
        params = AmpParams(**stage)
        assert window.amplifier.stage.name_of_tube_b(params) == ""
        assert "+" not in window.amplifier.report.title(params)

    def test_the_title_names_the_tube_the_lamp_and_the_mode(
            self, window: MainWindow) -> None:
        window.plot_mgr.points = _series(
            OVERLAY_SID, lamp_type="6N6P", lamp_id="pair-B")
        window.plot_mgr.series_labels = {OVERLAY_SID: "6N6P pair-B"}
        window.plot_mgr.render_all()
        params = AmpParams(series_id=OVERLAY_SID)
        assert window.amplifier.report.title(params) == " · ".join((
            "6N6P", "pair-B", mode_word(
                window.plot_mgr.series_topology(OVERLAY_SID), t)))


class TestThePanelNotesAreTranslated:
    """Notes of the results panel that used to be written into the code
    or left in English in a translated locale."""

    def test_the_way_the_figures_were_obtained_has_a_word(self) -> None:
        from app.amplifier_report import _format_method_tag

        for method in ("model", "numerical", "srk"):
            tag = _format_method_tag({"method": method})
            assert tag == t(f"amp.method_tag_{method}")
            assert tag != f"amp.method_tag_{method}"

    def test_a_way_without_a_word_stays_visible(self) -> None:
        from app.amplifier_report import _format_method_tag

        assert _format_method_tag({"method": "brand_new"}) == "[brand_new]"

    def test_the_word_is_the_one_of_the_language_not_the_code(self) -> None:
        """In English the word of a way reads like its code in brackets:
        only another language tells the word from the code."""
        import i18n_setup
        from app.amplifier_report import _format_method_tag

        told_apart = 0
        for locale in available_locales():
            word_of = translator_for(locale)
            with i18n_setup.locale_override(locale):
                for method in ("model", "numerical", "srk"):
                    word = word_of(f"amp.method_tag_{method}")
                    assert _format_method_tag({"method": method}) == word
                    told_apart += word != f"[{method}]"
        assert told_apart, "no language words a way otherwise than its code"

class TestTheExportPassesItOn:

    def _exported(self, window: MainWindow,
                  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                  result: AnalysisResult, sections: set) -> Dict:
        window.amplifier.result = result
        monkeypatch.setattr(window.amplifier_tab, "format_results_html",
                            lambda result: "<b>results</b>")
        asked: Dict = {}

        def options(parent: object, available: Dict, config: object,
                    **kwargs: object) -> object:
            asked.update(available=available)
            return report_options_dialog.ReportOptions(
                sections=sections, language="en")

        monkeypatch.setattr(report_options_dialog, "ask_report_options",
                            options)
        monkeypatch.setattr(
            "app.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "amp.pdf"), "")))
        monkeypatch.setattr("app.main_window.QMessageBox.information",
                            staticmethod(lambda *a, **k: None))
        captured: Dict = {}
        monkeypatch.setattr(amp_report_pdf, "generate_amp_pdf_report",
                            lambda path, **kwargs: captured.update(kwargs))
        window.amplifier.report.export()
        captured["available"] = asked["available"]
        return captured

    def test_the_title_and_the_lamp_are_those_of_the_series(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path) -> None:
        window.plot_mgr.points = _series(
            OVERLAY_SID, lamp_type="6N6P", lamp_id="pair-B")
        window.plot_mgr.series_labels = {OVERLAY_SID: "6N6P pair-B"}
        window.plot_mgr.render_all()
        params = AmpParams(circuit=CIRCUIT_SE, series_id=OVERLAY_SID)
        dist = {"hd2": 1.5, "hd3": 0.4, "thd": 1.6, "pout_mw": 1000.0,
                "ua_0": 250.0, "ia_0": 8.0, "ug1_0": -7.0}
        captured = self._exported(
            window, monkeypatch, tmp_path, AnalysisResult(
                per_source={SOURCE_MEASUREMENTS: SourceResult(dist=dist)},
                params=params), {"amp_results"})
        # the tube, the lamp and the mode of the data analysed
        assert captured["tube_type"] == " · ".join((
            "6N6P", "pair-B", mode_word(
                window.plot_mgr.series_topology(OVERLAY_SID), t)))
        assert captured["header_lines"][0] == t(
            "report.Amp_data_on", label="6N6P pair-B",
            sources=source_label(SOURCE_MEASUREMENTS))

    def test_the_second_tube_of_a_pair_is_named_in_its_header(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path) -> None:
        window.plot_mgr.points = _series(
            OVERLAY_SID, lamp_type="6N6P", lamp_id="pair-B")
        window.plot_mgr.series_labels = {OVERLAY_SID: "E2 pentode"}
        window.plot_mgr.render_all()
        captured = self._exported(
            window, monkeypatch, tmp_path, AnalysisResult(
                per_source={SOURCE_MEASUREMENTS: SourceResult()},
                pp_dist={"thd": 2.8, "pout_mw": 10000.0}, circuit=CIRCUIT_PP,
                load_line=PushPullLoadLine(300.0, 8.0),
                params=AmpParams(circuit=CIRCUIT_PP, pp_matched=False,
                                 pp_tube_b_sid=OVERLAY_SID)), {"amp_results"})
        assert any("E2 pentode" in line for line in captured["header_lines"])

    def test_the_drive_is_that_of_the_figures_in_the_text(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path) -> None:
        """Of two sources the spectrum is the model's, the figures of the text
        are the first one's: the header gave them the drive of the model."""
        window.plot_mgr.points = _series(OVERLAY_SID)
        window.plot_mgr.render_all()
        sources = {name: SourceResult(dist={
            "hd2": 1.5, "hd3": 0.4, "thd": 1.6, "pout_mw": 1000.0, "ua_0": 250.0, "ia_0": 8.0,
            "ug1_0": -7.0, "half_swing": drive})
            for name, drive in ((SOURCE_MEASUREMENTS, 3.25), (MODEL_TYPE_KOREN, 6.75))}
        header = self._exported(
            window, monkeypatch, tmp_path, AnalysisResult(
                per_source=sources, params=AmpParams(
                    circuit=CIRCUIT_SE, series_id=OVERLAY_SID, half_swing=None)),
            {"amp_results"})["header_lines"]
        drives = {v: any(t("report.Stage_drive_auto", v=v) in line for line in header)
                  for v in ("3.25", "6.75")}
        assert drives == {"3.25": True, "6.75": False}, header

    def test_a_pair_has_a_spectrum(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path) -> None:
        """Its figures are kept on the result, not on a source."""
        pair = {"hd2": 0.1, "hd3": 2.6, "hd4": 0.05, "hd5": 0.9,
                "thd": 2.8, "pout_mw": 10000.0, "balance_error": 0.1}
        captured = self._exported(
            window, monkeypatch, tmp_path, AnalysisResult(
                per_source={SOURCE_MEASUREMENTS: SourceResult()},
                pp_dist=pair, circuit=CIRCUIT_PP,
                load_line=PushPullLoadLine(300.0, 8.0),
                params=AmpParams(circuit=CIRCUIT_PP)),
            {"amp_results", "amp_spectrum"})
        assert captured["available"]["amp_spectrum"] == ""
        # a table of the harmonics, not a picture
        assert captured["images"] == []
        assert t("report.Amp_spectrum_title") in captured["spectrum_html"]
        assert "<th>HD5</th>" in captured["spectrum_html"]


def test_a_document_that_came_out_empty_is_an_error(qapp, tmp_path, monkeypatch) -> None:
    """Qt says nothing when it cannot write - of a full disk, of a folder that is
    gone -, and "saved" stood over a file of no bytes."""
    monkeypatch.setattr(report, "QPdfWriter", lambda _path: QPdfWriter(str(tmp_path / "elsewhere.pdf")))
    with pytest.raises(OSError, match="empty"):
        with report.pdf_on_paper(str(tmp_path / "asked.pdf")) as (_writer, painter):
            painter.drawText(100, 100, "a line")
