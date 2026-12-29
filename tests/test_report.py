"""Tests for PDF report generation (app.report).

Three layers:
- smoke: generator runs end-to-end and produces a non-trivial PDF file;
- content pins: ``build_report_lines`` is pure — its output is asserted
  directly (here the shape; what the report says —
  test_measurement_report_content.py);
- layout/call-site pins: wrapping, table columns, pagination, footer,
  failure visibility, and export_pdf/CompareTab argument marshalling
  (spy pins).
"""

from pathlib import Path

import pytest

from PySide6.QtGui import QPdfWriter, QPixmap
from PySide6.QtPdf import QPdfDocument
from PySide6.QtWidgets import QWidget

from app.report import (
    ReportStage,
    SrkBasis,
    _render_report,
    build_report_lines,
    generate_pdf_report,
)
from lm19.amp_engine import AmpParams
from lm19.amplifier.constants import CIRCUIT_SE_XFMR, HD_METHOD_CHEBYSHEV
from lm19.quality import QualityReport
from lm19.tube_sim import quick_pentode, quick_triode
from tests._tube_fixtures import lamp
from lm19.constants import (
    SRK_METHOD_MEASURED,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    VERDICT_GOOD,
    VERDICT_NA,
)
from i18n_setup import translator_for
from lm19.label_formats import NO_VALUE


EN = translator_for("en")


def _text_of(path) -> str:
    """The text of every page of a written PDF."""
    doc = QPdfDocument()
    assert doc.load(str(path)) == QPdfDocument.Error.None_, path
    return "\n".join(doc.getAllText(page).text()
                     for page in range(doc.pageCount()))


def _verdict_said(text: str) -> bool:
    return EN("report.Verdict_line").split("%{")[0].strip() in text
_TS = "2026-07-12 10:00:00"  # fixed date of the document for layout pins


EL84_CARD = lamp("EL84", socket="B")
ECC83_CARD = lamp("ECC83", socket="G", topology=TOPOLOGY_TRIODE, anodes=2, ug1=-2.0,
                  ug2=0.0, ia=1.2, ig2=0.0, s=1.6, r=62.5, k=100.0, pa=1.0)


def _stage() -> ReportStage:
    """A stage with distortion figures, as the working line gives it."""
    return ReportStage(
        params=AmpParams(circuit=CIRCUIT_SE_XFMR, ub=250.0, ra=5.2,
                         ug1_bias=-7.0),
        figures={"thd": 1.6, "hd2": 1.5, "hd3": 0.4, "pout_mw": 1800.0,
                 "ua_0": 250.0, "ia_0": 48.0, "ug1_0": -7.0,
                 "method": HD_METHOD_CHEBYSHEV})


def _make_pixmap() -> QPixmap:
    """Small non-null QPixmap that PDF generator can embed."""
    pm = QPixmap(120, 80)
    pm.fill()
    return pm


# ----------------------------------------------------------------------
# Golden path
# ----------------------------------------------------------------------


def test_generate_pdf_basic_pentode(qapp, tmp_path):
    """Pentode flow with all fields populated produces a valid PDF file."""
    _, points = quick_pentode("EL84")
    out = tmp_path / "report.pdf"
    generate_pdf_report(
        path=str(out),
        tube_type="EL84",
        lamp_id="L01",
        lamp_config=EL84_CARD,
        points=points,
        srk={"s": 11.0, "r": 38.0, "k": 418.0},
        quality=QualityReport(ia_pct=98.0, s_pct=102.0, r_pct=95.0,
                              verdict=VERDICT_GOOD, score=100.0),
        stage=_stage(),
        plot_image=_make_pixmap(),
        transfer_image=_make_pixmap(),
        mode=TOPOLOGY_PENTODE,
    )
    assert out.read_bytes().startswith(b"%PDF")
    text = _text_of(out)
    assert "EL84" in text and "L01" in text
    assert EN("report.Scan_points", n=len(points)) in text
    assert _verdict_said(text)


def test_generate_pdf_basic_triode(qapp, tmp_path):
    """Triode flow renders the triode-tagged nominal line without crashing."""
    _, points = quick_triode("12AX7")
    out = tmp_path / "triode.pdf"
    generate_pdf_report(
        path=str(out),
        tube_type="12AX7",
        lamp_id="T1",
        lamp_config=ECC83_CARD,
        points=points,
        srk={"s": 1.6, "r": 62.5, "k": 100.0},
        quality=QualityReport(ia_pct=95.0, s_pct=97.0, r_pct=None,
                              verdict=VERDICT_GOOD, score=96.0),
        stage=None,
        plot_image=_make_pixmap(),
    )
    text = _text_of(out)
    assert "12AX7" in text and "T1" in text
    assert EN("report.Scan_points", n=len(points)) in text


# ----------------------------------------------------------------------
# Edge cases — every optional field omitted independently
# ----------------------------------------------------------------------


@pytest.mark.parametrize("given, said", [
    (lambda: {}, []),
    (lambda: dict(points=[]), []),
    (lambda: dict(points=[{"ua": 100.0, "ug1": -1.0, "ia": 1.5}]), []),
    (lambda: dict(lamp_config=EL84_CARD,
                  srk={"s": 11.0, "r": None, "k": None}), ["11", NO_VALUE]),
    (lambda: dict(lamp_config=EL84_CARD,
                  quality=QualityReport(None, None, None, VERDICT_NA)), []),
    (lambda: dict(lamp_config=EL84_CARD, plot_image=QPixmap(),
                  transfer_image=QPixmap()), []),
], ids=["all but the tube", "no points", "a tube of no card", "part of S/R/K",
        "a comparison that gave no verdict", "pictures that did not come out"])
def test_a_report_without_some_of_its_parts(qapp, tmp_path, given, said):
    """The tube and the count of points are said whatever is missing, and
    no verdict is made up."""
    out = tmp_path / "report.pdf"
    parts = given()
    generate_pdf_report(path=str(out), tube_type="EL84", lamp_id="L-17", **parts)
    text = _text_of(out)
    for words in ["EL84", "L-17", *said,
                  EN("report.Scan_points", n=len(parts.get("points") or []))]:
        assert words in text
    assert not _verdict_said(text)


# ----------------------------------------------------------------------
# Content pins — build_report_lines is pure, assert its output directly
# (what the report SAYS is pinned in test_measurement_report_content.py;
# here: the shape every caller relies on)
# ----------------------------------------------------------------------


def _text(lines) -> str:
    return "\n".join(t for _, t in lines)


class TestBuildReportLines:
    def test_title_first_with_tube_type(self):
        # Native-script tube name ("6P14P-ER") — non-ASCII survives as-is.
        soviet_tube = ("6" + chr(0x41f) + "14" + chr(0x41f) + "-"
                       + chr(0x415) + chr(0x420))
        lines = build_report_lines(soviet_tube, "")
        assert lines[0] == ("title", f"Tube Test Report: {soviet_tube}")

    def test_lamp_id_follows_the_tube_in_the_title(self):
        # Non-ASCII lamp id ("Lampa-42") — free-text field survives as-is.
        nonascii_lamp_id = "".join(
            chr(code) for code in (0x41b, 0x430, 0x43c, 0x43f, 0x430)) + "-42"
        lines = build_report_lines("EL84", nonascii_lamp_id)
        assert lines[0] == (
            "title", f"Tube Test Report: EL84 · {nonascii_lamp_id}")

    def test_every_line_has_a_known_role(self):
        from app.report import _ROLE_ADVANCE

        lines = build_report_lines(
            "EL84", "X", EL84_CARD,
            [{"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 45.0}],
            {"s": 10.8, "r": 38.4, "k": 414.7},
            QualityReport(94.0, 98.0, 96.0, VERDICT_GOOD, score=96.0,
                          point={"ua": 250.0, "ug1": -7.3, "ug2": 250.0,
                                 "ia": 45.0}),
            _stage(), "1962-05",
            scan_meta={"name": "run", "timestamp": "2026-07-10T15:30:00"})
        roles = {role for role, _ in lines}
        assert roles <= set(_ROLE_ADVANCE)
        # the table, its footnotes and the plain text are all there
        assert {"title", "body", "head", "row", "note", "gap"} <= roles

    def test_a_row_has_a_cell_for_every_column(self):
        from app.report import _CELL_SEPARATOR, _TABLE_COLUMN_SHARES

        lines = build_report_lines(
            "EL84", "X", EL84_CARD, srk={"s": 10.8, "r": None, "k": None})
        table = [text for role, text in lines if role in ("head", "row")]
        assert len(table) == 4      # the heading and S, Ri, µ
        assert all(len(text.split(_CELL_SEPARATOR))
                   == len(_TABLE_COLUMN_SHARES) for text in table)

    @pytest.mark.parametrize("points,expected", [
        ([{"ua": 1.0}, {"ua": 2.0}, {"ua": 3.0}], "Points measured: 3"),
        (None, "Points measured: 0"),
        ([], "Points measured: 0"),
    ])
    def test_scan_point_count(self, points, expected):
        assert expected in _text(
            build_report_lines("EL84", "X", points=points))


# ----------------------------------------------------------------------
# Layout pins — wrapping, table columns, pagination, footer
# ----------------------------------------------------------------------


class _RecordingPainter:
    """Duck-typed painter capturing drawn text (QPainter is not spyable)."""

    def __init__(self) -> None:
        self.texts: list = []
        self.calls: list = []       # (x, y, text)
        self.pictures: list = []    # the rectangle of every picture

    def setFont(self, font) -> None:
        pass

    def drawText(self, x, y, text) -> None:
        self.texts.append(text)
        self.calls.append((x, y, text))

    def drawPixmap(self, rect, pixmap) -> None:
        self.pictures.append(rect)


def _tall_pixmap() -> QPixmap:
    pm = QPixmap(300, 2400)
    pm.fill()
    return pm


# The shape every picture of a report is taken in.
_PICTURE_SHAPE = (1600, 1000)


def _report_picture() -> QPixmap:
    pm = QPixmap(*_PICTURE_SHAPE)
    pm.fill()
    return pm


def _rendered(tmp_path, lines, *images) -> "_RecordingPainter":
    writer = QPdfWriter(str(tmp_path / "layout.pdf"))
    rec = _RecordingPainter()
    plot, transfer = (list(images) + [None, None])[:2]
    _render_report(rec, writer, lines, _TS, plot, transfer)
    rec.page_width = writer.width()
    rec.writer = writer
    return rec


class TestRenderLayout:
    def test_long_lamp_id_wrapped_not_cut(self, qapp, tmp_path):
        """Nothing of a line is dropped: a word wider than the page goes
        on to the next line, and no line runs off the page."""
        from PySide6.QtGui import QFont, QFontMetrics

        from app.report import _FONT_FAMILY, _TITLE_FONT_PT

        long_id = "W" * 300
        rec = _rendered(tmp_path, build_report_lines("EL84", long_id))
        drawn = [t for t in rec.texts if "W" in t]
        assert len(drawn) > 1, "the long title was not wrapped"
        assert "".join(drawn).count("W") == len(long_id)
        metrics = QFontMetrics(
            QFont(_FONT_FAMILY, _TITLE_FONT_PT, QFont.Weight.Bold),
            rec.writer)
        assert all(metrics.horizontalAdvance(t) <= rec.page_width
                   for t in drawn)

    def test_a_sentence_is_wrapped_at_its_words(self, qapp, tmp_path):
        sentence = " ".join(f"word{n}" for n in range(80))
        rec = _rendered(tmp_path, [("body", sentence)])
        drawn = [t for t in rec.texts if t.startswith("word")]
        assert len(drawn) > 1
        assert " ".join(drawn) == sentence

    def test_wrapped_lines_go_down_the_page(self, qapp, tmp_path):
        sentence = " ".join(f"word{n}" for n in range(80))
        rec = _rendered(tmp_path, [("body", sentence), ("body", "after")])
        ys = [y for _x, y, text in rec.calls
              if text.startswith("word") or text == "after"]
        assert ys == sorted(set(ys)), "two lines were drawn on one"

    def test_table_cells_stand_in_their_columns(self, qapp, tmp_path):
        from app.report import _TABLE_COLUMN_SHARES

        rec = _rendered(tmp_path, [
            ("head", "A\tB\tC\tD"),
            ("row", "a1\tb1\tc1\td1"),
            ("row", "a2\tb2\tc2\td2"),
        ])
        at = {text: (x, y) for x, y, text in rec.calls}
        columns = [int(rec.page_width * share)
                   for share in _TABLE_COLUMN_SHARES]
        assert columns == sorted(set(columns)), "columns must not overlap"
        for cells in ("ABCD", ("a1", "b1", "c1", "d1"),
                      ("a2", "b2", "c2", "d2")):
            assert [at[cell][0] for cell in cells] == columns
            assert len({at[cell][1] for cell in cells}) == 1
        assert at["A"][1] < at["a1"][1] < at["a2"][1]

    def test_a_cell_wider_than_its_column_is_cut_to_it(self, qapp,
                                                       tmp_path):
        wide = "9" * 200
        rec = _rendered(tmp_path, [("row", f"name\t{wide}\tnom\tpct")])
        assert wide not in rec.texts
        cut = [t for t in rec.texts if t.startswith("999")]
        assert len(cut) == 1 and cut[0].endswith("…")
        assert {"name", "nom", "pct"} <= set(rec.texts)

    def test_text_longer_than_a_page_goes_on_to_the_next(self, qapp,
                                                         tmp_path):
        # an A4 page holds some fifty body lines: seventy make two pages
        lines = [("body", f"line {n}") for n in range(70)]
        rec = _rendered(tmp_path, lines)
        assert [t for t in rec.texts if t.startswith("line ")] == [
            text for _, text in lines]
        footers = [t for t in rec.texts if "Generated by LM19" in t]
        assert [f.rsplit(" ", 1)[-1] for f in footers] == ["1", "2"]

    def test_footer_stamped_on_every_page(self, qapp, tmp_path):
        rec = _rendered(tmp_path, build_report_lines("EL84", "X"),
                        _tall_pixmap(), _tall_pixmap())
        footers = [t for t in rec.texts if "Generated by LM19" in t]
        assert [f.rsplit(" ", 1)[-1] for f in footers] == ["1", "2", "3"]

    def test_a_picture_is_drawn_across_the_page(self, qapp, tmp_path):
        rec = _rendered(tmp_path, [("body", "one line")], _report_picture())
        (rect,) = rec.pictures
        width, height = _PICTURE_SHAPE
        assert rect.left() == 0 and rect.width() == rec.page_width
        assert rect.height() == int(rec.page_width * height / width)
        assert rect.top() > 0, "the picture stands under the text"

    def test_two_pictures_that_fit_share_the_page(self, qapp, tmp_path):
        rec = _rendered(tmp_path, [("body", "one line")],
                        _report_picture(), _report_picture())
        first, second = rec.pictures
        assert first.size() == second.size()
        assert second.top() > first.bottom()
        footers = [t for t in rec.texts if "Generated by LM19" in t]
        assert len(footers) == 1

    def test_a_picture_is_not_shrunk_into_the_room_left(self, qapp,
                                                        tmp_path):
        """Shrunk to what is left of a page, a plot is too small to
        read: it goes to the next page at its full width."""
        # some forty lines leave less than the height of a picture
        lines = [("body", f"line {n}") for n in range(40)]
        rec = _rendered(tmp_path, lines, _report_picture(),
                        _report_picture())
        first, second = rec.pictures
        assert first.width() == second.width() == rec.page_width
        assert first.top() == 0, "the top of the next page"
        assert second.top() > first.bottom(), "two fit on a page"
        footers = [t for t in rec.texts if "Generated by LM19" in t]
        assert [f.rsplit(" ", 1)[-1] for f in footers] == ["1", "2"]

    def test_a_picture_taller_than_a_page_is_fitted_to_it(self, qapp,
                                                          tmp_path):
        rec = _rendered(tmp_path, [("body", "one line")], _tall_pixmap())
        (rect,) = rec.pictures
        tall = _tall_pixmap()
        assert rect.top() == 0
        assert rect.height() < rec.writer.height()
        assert rect.width() / rect.height() == pytest.approx(
            tall.width() / tall.height(), rel=0.01)

    def test_single_page_single_footer(self, qapp, tmp_path):
        rec = _rendered(tmp_path, build_report_lines("EL84", "X"))
        footers = [t for t in rec.texts if "Generated by LM19" in t]
        assert len(footers) == 1 and footers[0].endswith("p. 1")

    def test_the_document_date_stands_in_the_footer_alone(self, qapp,
                                                          tmp_path):
        rec = _rendered(tmp_path, build_report_lines("EL84", "X"))
        assert [t for t in rec.texts if _TS in t] == [
            t for t in rec.texts if "Generated by LM19" in t]


# ----------------------------------------------------------------------
# Failure visibility — write errors must not report success
# ----------------------------------------------------------------------


class TestWriteFailureVisibility:
    def test_missing_directory_raises_oserror(self, qapp, tmp_path):
        target = tmp_path / "no_such_dir" / "report.pdf"
        with pytest.raises(FileNotFoundError):
            generate_pdf_report(path=str(target), tube_type="EL84",
                                lamp_id="X")
        assert not target.exists()

    def test_export_pdf_write_error_reaches_user(self, qapp, tmp_path,
                                                 monkeypatch):
        """export_pdf must show critical (not success) when writing fails."""
        import app.exports.pdf as pdf
        import app.report as report_mod

        def _boom(**kwargs):
            raise OSError("boom-disk")

        monkeypatch.setattr(report_mod, "generate_pdf_report", _boom)
        monkeypatch.setattr(
            pdf.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "o.pdf"), "")))
        infos, criticals = [], []
        monkeypatch.setattr(pdf.QMessageBox, "information",
                            staticmethod(lambda *a, **k: infos.append(a)))
        monkeypatch.setattr(pdf.QMessageBox, "critical",
                            staticmethod(lambda *a, **k: criticals.append(a)))
        w = QWidget()
        pdf.export_pdf(parent=None, points=[{"ua": 1.0}], tube_type="EL84",
                      lamp_id="X", lamp=None, srk_results=[],
                      plot_widget=w)
        assert not infos, "success dialog shown despite write failure"
        assert criticals and "boom-disk" in str(criticals[0][2])


# ----------------------------------------------------------------------
# Call-site spy pins — export_pdf marshalling (call-site ≠ function)
# ----------------------------------------------------------------------


class TestExportPdfCallsite:
    def test_marshals_all_arguments(self, qapp, tmp_path, monkeypatch):
        import app.exports.pdf as pdf
        import app.report as report_mod

        captured: dict = {}
        monkeypatch.setattr(report_mod, "generate_pdf_report",
                            lambda **kw: captured.update(kw))
        monkeypatch.setattr(
            pdf.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "out.pdf"), "")))
        infos = []
        monkeypatch.setattr(pdf.QMessageBox, "information",
                            staticmethod(lambda *a, **k: infos.append(a)))

        pts = [{"ua": 10.0 * i, "ug1": -1.0, "ia": float(i)}
               for i in range(3)]
        stage = _stage()
        basis = SrkBasis(method=SRK_METHOD_MEASURED, runs=2)
        plot_w, transfer_w = QWidget(), QWidget()
        plot_w.resize(100, 60)
        transfer_w.resize(100, 60)

        pdf.export_pdf(
            parent=None, points=pts, tube_type="EL84", lamp_id="L77",
            lamp=None,
            srk_results=[{"s": 1.0, "r": 2.0, "k": 2.0},
                         {"s": 3.0, "r": 6.0, "k": 18.0}],
            plot_widget=plot_w, transfer_widget=transfer_w,
            mfg_date="1962-05",
            mode=TOPOLOGY_TRIODE_CONNECTED, stage=stage, srk_basis=basis,
        )
        assert captured["path"] == str(tmp_path / "out.pdf")
        assert captured["tube_type"] == "EL84"
        assert captured["lamp_id"] == "L77"
        assert captured["points"] is pts
        assert captured["mfg_date"] == "1962-05"
        # asymmetric inputs → averaging (not first/last picking) is pinned: of
        # the slopes, S and 1/R, whose quotient is K
        assert captured["srk"] == pytest.approx({"s": 2.0, "r": 3.0, "k": 6.0})
        assert captured["stage"] is stage
        assert captured["mode"] == TOPOLOGY_TRIODE_CONNECTED
        assert captured["srk_basis"] is basis
        assert captured["quality"] is None  # lamp=None → no quality
        assert not captured["plot_image"].isNull()
        assert not captured["transfer_image"].isNull()
        assert infos, "success dialog missing"

    def test_no_points_warns_and_skips_dialog(self, qapp, monkeypatch):
        import app.exports.pdf as pdf

        warns, saves = [], []
        monkeypatch.setattr(pdf.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warns.append(a)))
        monkeypatch.setattr(
            pdf.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: saves.append(a) or ("", "")))
        pdf.export_pdf(parent=None, points=[], tube_type="EL84", lamp_id="X",
                      lamp=None, srk_results=[],
                      plot_widget=QWidget())
        assert warns and not saves

    def test_cancelled_dialog_generates_nothing(self, qapp, monkeypatch):
        import app.exports.pdf as pdf
        import app.report as report_mod

        calls = []
        monkeypatch.setattr(report_mod, "generate_pdf_report",
                            lambda **kw: calls.append(kw))
        monkeypatch.setattr(pdf.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: ("", "")))
        pdf.export_pdf(parent=None, points=[{"ua": 1.0}], tube_type="EL84",
                      lamp_id="X", lamp=None, srk_results=[],
                      plot_widget=QWidget())
        assert calls == []


# ----------------------------------------------------------------------
# Call-site spy pins — CompareTab PDF paths
# ----------------------------------------------------------------------


class TestComparePdfCallsites:
    @staticmethod
    def _entry(lamp_id: str, *, entry_mfg: str = "",
               data_mfg: str = "", srk=None) -> dict:
        data: dict = {"topology": TOPOLOGY_PENTODE}
        if data_mfg:
            data["mfg_date"] = data_mfg
        if srk:
            data["srk"] = srk
        return {
            "lamp_type": "EL84", "lamp_id": lamp_id, "name": f"m_{lamp_id}",
            "mfg_date": entry_mfg,
            "points": [{"ua": 50.0, "ug1": -2.0, "ia": 5.0}],
            "data": data,
        }

    def test_single_marshals_saved_srk_and_data_mfg(self, qapp, monkeypatch):
        import app.compare_tab as ct
        from app import compare_exports
        tab = ct.CompareTab()
        captured: dict = {}
        monkeypatch.setattr(compare_exports, "export_pdf",
                            lambda **kw: captured.update(kw))
        srk = {"s": 5.0, "r": 6.0, "k": 7.0}
        entry = self._entry("A1", data_mfg="1961-03", srk=srk)
        monkeypatch.setattr(tab.rows, "ticked", lambda: [entry])
        tab.exports.pdf()
        assert captured["srk_results"] == [srk]
        assert captured["lamp"] is None
        assert captured["mfg_date"] == "1961-03"  # data-level fallback
        assert captured["points"] is entry["points"]
        assert captured["lamp_id"] == "A1"
        assert captured["scan_meta"] is entry["data"]
        assert captured["config"] is not None
        # the mode of the measurement itself, not of the tube type
        assert captured["mode"] == TOPOLOGY_PENTODE
        tied = self._entry("A2")
        tied["data"]["scan"] = {"ug2_mode": TOPOLOGY_TRIODE_CONNECTED}
        monkeypatch.setattr(tab.rows, "ticked", lambda: [tied])
        tab.exports.pdf()
        assert captured["mode"] == TOPOLOGY_TRIODE_CONNECTED

    def test_single_draws_its_own_curves(self, qapp, tmp_path, monkeypatch):
        """The plot of the tab went into the report as it stood in the window:
        its legend on the curves, the labels cut at the edge, and whatever
        else is ticked."""
        import app.compare_tab as ct
        import app.export_manager as em
        import app.exports.pdf as pdf
        import app.report as report_mod
        from lm19.plot_look import ViewDefaults

        chosen = ViewDefaults(line_width=3.0)
        tab = ct.CompareTab(get_view=lambda: chosen)
        entry = self._entry("A1")
        entry["data"]["scan"] = {"ug2_mode": TOPOLOGY_TRIODE_CONNECTED}
        monkeypatch.setattr(tab.rows, "ticked", lambda: [entry])
        monkeypatch.setattr(tab.exports, "_get_app_config", lambda: None)   # (no questions)
        drawn, written = [], {}
        picture = QPixmap(10, 10)
        monkeypatch.setattr(em, "render_points_pixmap", lambda points, **asked: (
            drawn.append((points, asked)), picture)[1])
        monkeypatch.setattr(pdf, "render_plot_pixmap", lambda _plot: pytest.fail("the tab's plot"))
        monkeypatch.setattr(report_mod, "generate_pdf_report", lambda **told: written.update(told))
        monkeypatch.setattr(pdf.QFileDialog, "getSaveFileName", staticmethod(
            lambda *_a, **_k: (str(tmp_path / "one.pdf"), "")))
        monkeypatch.setattr(pdf.QMessageBox, "information", staticmethod(lambda *_a, **_k: None))
        tab.exports.pdf()
        assert drawn == [(entry["points"], {
            "title": "A1", "view": chosen, "own_screen": False, "run": None})]
        assert written["plot_image"] is picture

    def test_single_is_compared_with_the_card_of_its_tube(self, qapp,
                                                          monkeypatch):
        """Twin of the test above, where the program knows no tube: a
        measurement of a known tube takes the card of ITS type — the
        nominal and the verdict of its report come from there."""
        import app.compare_tab as ct
        from app import compare_exports
        from lm19.config import LampConfig

        def card(tube_type: str) -> LampConfig:
            return LampConfig(
                tube_type=tube_type, socket="B", anodes=1, warmup_s=60,
                topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.76, ug1=-7.3,
                ua=250.0, ia=48.0, ug2=250.0, ig2=5.5, s=11.0, r=40.0,
                k=19.0, ranges={}, limits={})

        other, own = card("6P1P"), card("EL84")
        tab = ct.CompareTab(get_lamps=lambda: [other, own])
        captured: dict = {}
        monkeypatch.setattr(compare_exports, "export_pdf",
                            lambda **kw: captured.update(kw))
        monkeypatch.setattr(tab.rows, "ticked",
                            lambda: [self._entry("A1")])
        tab.exports.pdf()
        assert captured["lamp"] is own

    def test_separate_unique_paths_and_entry_mfg_priority(
            self, qapp, tmp_path, monkeypatch):
        """Colliding filenames must get _1/_2 suffixes (make_unique_path),
        and entry-level mfg_date must win over the saved-data one."""
        import app.compare_tab as ct
        from app import compare_files
        import app.report as report_mod
        import app.report_options_dialog as rod
        from app.report_sections import SECTION_IDS
        from lm19.plot_look import ViewDefaults
        chosen = ViewDefaults(marker_size=11, line_width=3.0)
        tab = ct.CompareTab(get_view=lambda: chosen)
        monkeypatch.setattr(
            rod, "ask_report_options",
            lambda *a, **k: rod.ReportOptions(sections=set(SECTION_IDS),
                                              language="en"))

        recorded: list = []

        def _fake_gen(**kw):
            recorded.append(kw)
            Path(kw["path"]).write_bytes(b"%PDF stub")

        monkeypatch.setattr(report_mod, "generate_pdf_report", _fake_gen)
        monkeypatch.setattr(
            compare_files.QFileDialog, "getExistingDirectory",
            staticmethod(lambda *a, **k: str(tmp_path)))
        monkeypatch.setattr(ct.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        rendered_pts: list = []
        views: list = []
        import app.export_manager as em
        monkeypatch.setattr(
            em, "render_points_pixmap",
            lambda pts, title="", view=None, own_screen=True, run=None: (
                rendered_pts.append(pts), views.append(view),
                QPixmap(10, 10))[2])
        (tmp_path / "EL84_A1_m_A1.pdf").write_bytes(b"%PDF existing")

        entries = [
            self._entry("A1", entry_mfg="1970-01", data_mfg="1960-01"),
            self._entry("A1", data_mfg="1955-11"),
        ]
        tab.exports._report_of_each(entries)

        paths = [Path(kw["path"]).name for kw in recorded]
        # (of one lamp, by one name and of no known time: nothing tells them)
        assert paths == ["EL84_A1_m_A1_1.pdf", "EL84_A1_m_A1_2.pdf"]
        assert recorded[0]["mfg_date"] == "1970-01"  # entry wins over data
        assert recorded[1]["mfg_date"] == "1955-11"  # data-level fallback
        # dialog choices reach every per-entry generate call
        assert recorded[0]["sections"] == set(SECTION_IDS)
        assert recorded[0]["language"] == "en"
        assert recorded[0]["scan_meta"] is entries[0]["data"]
        # per-lamp plots: each PDF renders ITS OWN points, not a shared
        # screenshot of the whole compare plot
        assert rendered_pts[0] is entries[0]["points"]
        assert rendered_pts[1] is entries[1]["points"]
        assert recorded[0]["plot_image"] is not recorded[1]["plot_image"]
        # drawn the way the user set the plots of the program
        assert views == [chosen, chosen]
        # a tube the program does not know: nothing to compare with
        assert recorded[0]["lamp_config"] is None
        assert recorded[0]["quality"] is None
        assert recorded[0]["mode"] == TOPOLOGY_PENTODE

    def test_separate_compares_a_known_tube_in_its_mode(
            self, qapp, tmp_path, monkeypatch):
        """Each report of the folder is compared with the catalogue
        values of ITS tube in ITS mode — a tied measurement of a pentode
        is not read against the pentode values."""
        import app.compare_tab as ct
        from app import compare_files
        import app.report as report_mod
        import app.report_options_dialog as rod
        import lm19.quality as quality_mod
        from app.report_sections import SECTION_IDS
        from lm19.config import find_lamp, load_lamps

        lamps = load_lamps()
        tab = ct.CompareTab(get_lamps=lambda: lamps)
        asked: dict = {}

        def _ask(parent, available, config, **kwargs):
            asked.update(available)
            return rod.ReportOptions(sections=set(SECTION_IDS),
                                     language="en")

        monkeypatch.setattr(rod, "ask_report_options", _ask)
        recorded: list = []

        def _fake_gen(**kw):
            recorded.append(kw)
            Path(kw["path"]).write_bytes(b"%PDF stub")

        monkeypatch.setattr(report_mod, "generate_pdf_report", _fake_gen)
        monkeypatch.setattr(
            compare_files.QFileDialog, "getExistingDirectory",
            staticmethod(lambda *a, **k: str(tmp_path)))
        monkeypatch.setattr(ct.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        import app.export_manager as em
        own_screens: list = []
        monkeypatch.setattr(
            em, "render_points_pixmap",
            lambda pts, title="", view=None, own_screen=True, run=None: (
                own_screens.append(own_screen), QPixmap(10, 10))[1])
        modes: list = []
        real = quality_mod.compute_quality

        def _spy(points, lamp, srk=None, mode=None, srk_points=None):
            modes.append((lamp.tube_type, mode))
            return real(points, lamp, srk, mode=mode, srk_points=srk_points)

        monkeypatch.setattr(quality_mod, "compute_quality", _spy)

        pentode = self._entry("A1", srk={"s": 5.0, "r": 6.0, "k": 7.0})
        tied = self._entry("A2")
        tied["data"]["scan"] = {"ug2_mode": TOPOLOGY_TRIODE_CONNECTED}
        unknown = self._entry("A3")
        unknown["lamp_type"] = "no such tube"
        tab.exports._report_of_each([pentode, tied, unknown])

        # the picture of each draws its curves in ITS mode: only a
        # screen on a supply of its own makes curves of its levels
        assert own_screens == [True, False, True]

        el84 = find_lamp(lamps, "EL84")
        assert [kw["lamp_config"] for kw in recorded] == [el84, el84, None]
        assert [kw["mode"] for kw in recorded] == [
            TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED, TOPOLOGY_PENTODE]
        assert modes == [("EL84", TOPOLOGY_PENTODE),
                         ("EL84", TOPOLOGY_TRIODE_CONNECTED)]
        assert recorded[0]["quality"].verdict != "N/A"
        assert recorded[2]["quality"] is None
        # the sections that need a known tube are offered: one is known
        assert asked["nominal"] == "" and asked["quality"] == ""

    def test_separate_draws_each_picture_in_the_mode_of_its_measurement(
            self, qapp, tmp_path, monkeypatch):
        """Only a screen on a supply of its own makes curves of its
        levels: a screen tied to the anode and an absent one read
        another voltage from point to point."""
        import app.compare_tab as ct
        from app import compare_files
        import app.export_manager as em
        import app.report as report_mod
        import app.report_options_dialog as rod
        from app.report_sections import SECTION_IDS

        tab = ct.CompareTab()
        monkeypatch.setattr(
            rod, "ask_report_options",
            lambda *a, **k: rod.ReportOptions(sections=set(SECTION_IDS),
                                              language="en"))
        monkeypatch.setattr(
            report_mod, "generate_pdf_report",
            lambda **kw: Path(kw["path"]).write_bytes(b"%PDF stub"))
        monkeypatch.setattr(
            compare_files.QFileDialog, "getExistingDirectory",
            staticmethod(lambda *a, **k: str(tmp_path)))
        monkeypatch.setattr(ct.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        own_screens: list = []
        monkeypatch.setattr(
            em, "render_points_pixmap",
            lambda pts, title="", view=None, own_screen=True, run=None: (
                own_screens.append(own_screen), QPixmap(10, 10))[1])

        pentode, tied, triode = (self._entry(name) for name in "PCT")
        tied["data"]["scan"] = {"ug2_mode": TOPOLOGY_TRIODE_CONNECTED}
        triode["data"]["topology"] = TOPOLOGY_TRIODE
        tab.exports._report_of_each([pentode, tied, triode])
        assert own_screens == [True, False, False]

    def test_separate_of_unknown_tubes_offers_no_comparison(
            self, qapp, monkeypatch):
        import app.compare_tab as ct
        import app.report_options_dialog as rod

        tab = ct.CompareTab()
        asked: dict = {}

        def _ask(parent, available, config, **kwargs):
            asked.update(available)
            return None

        monkeypatch.setattr(rod, "ask_report_options", _ask)
        tab.exports._report_of_each([self._entry("A1")])
        assert asked["nominal"] == "report.Na_no_lamp"
        assert asked["quality"] == "report.Na_no_quality"
