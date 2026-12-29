"""Several measurements in one document are compared, not merged.

Compare used to write "one report" of several checked measurements by
pouring their points together: the heading of the first lamp, the sum
of the points, one verdict for all the tubes. The document is now a
comparative report: a row of its table per measurement — each scored
against the catalogue values of its own tube in its own mode — and the
curves of all of them on one plot, a line per measurement.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, List, Optional

import pytest

from PySide6.QtGui import QPdfWriter, QPixmap, QTextDocument
from PySide6.QtPdf import QPdfDocument

from app.compare_report import (
    ComparedMeasurement,
    build_comparison_fragments,
    compared_measurement,
    drawn_curves,
    generate_comparison_pdf,
    legend_labels,
    overlay_members,
)
from app.report import _verdict_lines, score_text, verdict_scale
from app.report_sections import COMPARISON_SECTIONS, COMPARISON_SECTION_IDS
from app.plotting.legend import LEGEND_MODE_KEYS
from i18n_setup import available_locales, t, translator_for
from lm19.config import LampConfig, LampNominal
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    VERDICT_GOOD,
    VERDICT_REPLACE,
    VERDICT_STRONG,
    VERDICT_WEAK,
)
from lm19.label_formats import MINUS_SIGN, NO_VALUE
from lm19.measurements import TIMESTAMP_OF_THE_FILE, TIMESTAMP_SOURCE_KEY
from lm19.quality import (
    VERDICT_GOOD_MIN_PCT, VERDICT_STRONG_MIN_PCT, VERDICT_WEAK_MIN_PCT, QualityReport, verdict_of,
)
from lm19.version import APP_VERSION

EN = translator_for("en")
TIED = LampNominal(ua=250.0, ug1=-8.5, ug2=250.0, ia=36.0, ig2=0.0,
                   s=10.0, r=2.0, k=19.5)


def _pentode(**changed: object) -> LampConfig:
    card: Dict = dict(
        tube_type="PEN", socket="B", anodes=1, warmup_s=60,
        topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.76, ug1=-7.3, ua=250.0,
        ia=48.0, ug2=250.0, ig2=5.5, s=11.0, r=40.0, k=19.0,
        ranges={}, limits={})
    card.update(changed)
    return LampConfig(**card)


def _triode() -> LampConfig:
    return LampConfig(
        tube_type="TRI", socket="A", anodes=2, warmup_s=60,
        topology=TOPOLOGY_TRIODE, uh=12.6, ih=0.15, ug1=-2.0, ua=250.0,
        ia=1.2, ug2=0.0, ig2=0.0, s=1.6, r=62.5, k=100.0,
        ranges={}, limits={})


PENTODE_POINTS = [
    # measured at the catalogue points of the tube: of its pentode
    # values, and of its values with the screen tied to the anode
    {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 44.7, "ig2": 2.31},
    {"ua": 250.0, "ug1": -8.5, "ug2": 250.0, "ia": 30.0, "ig2": 1.9},
]
TRIODE_POINTS = [{"ua": 250.0, "ug1": -2.0, "ia": 0.952}]


def _entry(lamp_type: str, lamp_id: str, name: str, points: List[Dict],
           srk: Optional[Dict] = None,
           timestamp: str = "2026-11-25T06:16:43",
           mode: Optional[str] = None) -> Dict:
    data: Dict = {"timestamp": timestamp}
    if srk:
        data["srk"] = srk
    if mode:
        data["scan"] = {"ug2_mode": mode}
    return {"lamp_type": lamp_type, "lamp_id": lamp_id, "name": name,
            "timestamp": timestamp, "points": points, "data": data}


def _measurements() -> List[ComparedMeasurement]:
    """A pentode, the same tube triode-connected (its card gives no
    values of that connection), a triode of another type and a tube the
    program does not know."""
    lamp = _pentode()
    return [
        compared_measurement(
            _entry("PEN", "E1", "first", PENTODE_POINTS,
                   {"s": 8.02, "r": 45.1, "k": 362.0}),
            lamp, TOPOLOGY_PENTODE),
        compared_measurement(
            _entry("PEN", "E1", "tied", PENTODE_POINTS,
                   {"s": 9.1, "r": 2.2, "k": 20.0},
                   timestamp="2026-11-26T07:30:00"),
            lamp, TOPOLOGY_TRIODE_CONNECTED),
        compared_measurement(
            _entry("TRI", "T2", "the triode", TRIODE_POINTS,
                   {"s": 1.52, "r": 60.0, "k": 91.2}),
            _triode(), TOPOLOGY_TRIODE),
        compared_measurement(
            _entry("???", "X9", "a stranger", TRIODE_POINTS),
            None, TOPOLOGY_TRIODE),
    ]


class TestTwoSectionsOfOneTube:
    """One type, one lamp ID and one mode: the row and the line of the plot
    say which section was measured."""

    @staticmethod
    def _both() -> List[ComparedMeasurement]:
        entries = [_entry("TRI", "T2", "scan", TRIODE_POINTS) for _ in range(2)]
        for section, entry in enumerate(entries, start=1):
            entry["data"]["scan"] = {"ug2_mode": TOPOLOGY_TRIODE, "an": section}
        return [compared_measurement(entry, _triode(), TOPOLOGY_TRIODE)
                for entry in entries]

    def test_the_rows(self) -> None:
        rows = _cells(build_comparison_fragments(self._both(), tr=EN))[1:]
        assert [row[1] for row in rows] == ["TRI · T2\nsection 1", "TRI · T2\nsection 2"]

    def test_the_lines_of_the_plot(self) -> None:
        assert legend_labels(self._both(), EN) == [
            "TRI · T2 · section 1 · triode", "TRI · T2 · section 2 · triode"]


_CELL = re.compile(r"<(t[dh])([^>]*)>(.*?)</t[dh]>")
_LINE_BREAK = "<br>"


def _table(fragments: List[str]) -> str:
    return next(part for part in fragments if part.startswith("<table"))


def _cells(fragments: List[str]) -> List[List[str]]:
    """The cells of every row of the table of the report; the lines of
    a cell are joined by a line feed."""
    rows = _table(fragments).split("<tr>")[1:]
    return [[text.replace(_LINE_BREAK, "\n")
             for _tag, _style, text in _CELL.findall(row)]
            for row in rows]


def _unbroken(fragments: List[str]) -> List[List[bool]]:
    """Whether each cell of the table is kept from being broken."""
    rows = _table(fragments).split("<tr>")[1:]
    return [["white-space:nowrap" in style
             for _tag, style, _text in _CELL.findall(row)]
            for row in rows]


class TestTheMeasurementsOfAComparison:

    def test_a_measurement_carries_what_its_entry_says(self) -> None:
        first = _measurements()[0]
        assert (first.tube_type, first.lamp_id, first.name) == (
            "PEN", "E1", "first")
        assert first.taken == "2026-11-25T06:16:43"
        assert first.points == PENTODE_POINTS
        assert first.srk == {"s": 8.02, "r": 45.1, "k": 362.0}

    def test_each_is_scored_in_its_own_mode(self) -> None:
        pentode, tied, triode, stranger = _measurements()
        assert pentode.quality.ia_pct == pytest.approx(44.7 / 48.0 * 100.0)
        assert tied.quality.no_nominal and tied.nominal is None
        assert triode.quality.ia_pct == pytest.approx(0.952 / 1.2 * 100.0)
        assert stranger.quality is None and stranger.nominal is None

    def test_a_tied_tube_with_tied_values_is_compared_with_them(
        self,
    ) -> None:
        tied = compared_measurement(
            _entry("PEN", "E1", "tied", PENTODE_POINTS),
            _pentode(triode_connected=TIED), TOPOLOGY_TRIODE_CONNECTED)
        assert tied.nominal is TIED
        assert tied.quality.current_ma == pytest.approx(31.9)
        assert tied.quality.ia_pct == pytest.approx(31.9 / 36.0 * 100.0)

    def test_an_entry_without_a_record_is_still_a_row(self) -> None:
        bare = compared_measurement(
            {"lamp_type": "PEN", "lamp_id": "E7", "points": PENTODE_POINTS},
            _pentode(), TOPOLOGY_PENTODE)
        assert bare.srk is None and bare.taken == "" and bare.name == ""
        assert bare.quality.ia_pct is not None


class TestTheTableOfTheReport:

    def test_the_title_names_every_tube_type_once(self) -> None:
        parts = build_comparison_fragments(_measurements())
        assert parts[0] == (
            "<h2>Comparative Test Report: PEN, TRI, ???</h2>")
        assert parts[1] == "<p>Measurements compared: 4</p>"

    def test_the_headings_of_the_table(self) -> None:
        head = _cells(build_comparison_fragments(_measurements()))[0]
        assert [" ".join(cell.split()) for cell in head] == [
            "#", "Tube · lamp", "Measurement", "Taken", "Mode",
            "Read at Ua / Ug1 / Ug2, V", "Ia, mA", "S, mA/V", "Ri, kΩ", "µ",
            "% of nominal", "Verdict"]

    def test_a_row_per_measurement_in_their_order(self) -> None:
        rows = _cells(build_comparison_fragments(_measurements()))[1:]
        assert rows == [
            ["1", "PEN · E1", "first", "2026-11-25\n06:16", TOPOLOGY_PENTODE,
             f"250 / {MINUS_SIGN}7.30 / 250", "44.7\n93 %",
             "8.02\n73 %", "45.1", "362", "83 %", VERDICT_GOOD],
            ["2", "PEN · E1", "tied", "2026-11-26\n07:30",
             "triode-\nconnected", NO_VALUE, NO_VALUE,
             "9.10", "2.20", "20.0", NO_VALUE, NO_VALUE],
            ["3", "TRI · T2", "the triode", "2026-11-25\n06:16", TOPOLOGY_TRIODE,
             f"250 / {MINUS_SIGN}2.00", "0.952\n79 %",
             "1.52\n95 %", "60.0", "91.2", "87 %", VERDICT_GOOD],
            ["4", "??? · X9", "a stranger", "2026-11-25\n06:16", TOPOLOGY_TRIODE,
             NO_VALUE, NO_VALUE, NO_VALUE,
             NO_VALUE, NO_VALUE, NO_VALUE, NO_VALUE],
        ]

    def test_a_measurement_without_a_moment_has_a_dash(self) -> None:
        bare = compared_measurement(
            {"lamp_type": "PEN", "lamp_id": "E7", "points": PENTODE_POINTS},
            _pentode(), TOPOLOGY_PENTODE)
        row = _cells(build_comparison_fragments([bare]))[1]
        assert row[2:4] == [NO_VALUE, NO_VALUE]

    def test_only_the_words_of_the_user_are_broken_between_them(self) -> None:
        """A column too narrow for a number, a date or a heading would
        break it in the middle: those cells are kept whole. The ID of a lamp
        and the name of a measurement are free text and wrap."""
        rows = _unbroken(build_comparison_fragments(_measurements()))
        heads = _cells(build_comparison_fragments(_measurements()))[0]
        words = {heads.index(EN(key)) for key in ("report.Cmp_th_lamp", "report.Cmp_th_name")}
        for row in rows:
            assert row == [column not in words for column in range(len(row))]

    @pytest.mark.parametrize("imported", ["", "TUNGSRAM_EL84_L1_2026-08-01T14_24_52"], ids=["own", "imported"])
    @pytest.mark.parametrize("locale", available_locales())
    def test_no_word_is_broken_and_the_page_is_not_passed(
            self, qapp, tmp_path, monkeypatch, locale: str, imported: str) -> None:
        """"TUNGSRAM" came out as "TUNGSR" and "AM": the headings and the
        mode had taken the room. And what a long ID -- an import has the name
        of its file for one -- pushed past the edge was not on the paper."""
        import app.pdf_doc as pdf_doc

        laid: List[QTextDocument] = []
        document = pdf_doc._Pages._document

        def kept(pages: pdf_doc._Pages) -> QTextDocument:
            laid.append(document(pages))
            return laid[-1]

        monkeypatch.setattr(pdf_doc._Pages, "_document", kept)
        tr = translator_for(locale)
        first, tied = _measurements()[0], compared_measurement(
            _entry("PEN", "LUNA_L2", "6P14P-EV Triod(-50) 1-11", PENTODE_POINTS),
            _pentode(triode_connected=TIED), TOPOLOGY_TRIODE_CONNECTED)
        third = [replace(first, lamp_id=imported, name=imported)] if imported else []
        generate_comparison_pdf(str(tmp_path / "x.pdf"), tr=tr, fragments=build_comparison_fragments(
            [replace(first, name="MATSUSHITA-EL84 Pentod", lamp_id="TELEFUNKEN"), tied, *third], tr=tr))
        body = max(laid, key=lambda one: one.characterCount())
        # (a pixel or two is the line around the table)
        assert body.size().width() <= body.pageSize().width() + 3
        block, table = body.begin(), 0
        while block.isValid():
            text, lines = block.text(), block.layout()
            # the cells, not the notes; a word longer than its column is broken
            if len(text) < 80 and not (imported and imported in text):
                for number in range(lines.lineCount() - 1):
                    line = lines.lineAt(number)
                    at = line.textStart() + line.textLength()
                    assert not (text[at - 1].isalnum() and text[at].isalnum()), (text, at)
                    table += 1
            block = block.next()
        assert table >= 2, "no cell went on to the next line: nothing was looked at"

    def test_the_table_is_set_in_a_size_its_columns_fit_in(self) -> None:
        from app.compare_report import _TABLE_FONT_PT
        table = _table(build_comparison_fragments(_measurements()))
        sizes = set(re.findall(r"font-size:(\d+)pt", table))
        assert sizes == {str(_TABLE_FONT_PT)}
        assert 7 <= _TABLE_FONT_PT <= 9, "readable on paper, narrow enough"

    def test_a_row_has_a_cell_under_every_heading(self) -> None:
        rows = _cells(build_comparison_fragments(_measurements()))
        assert {len(row) for row in rows} == {len(rows[0])}

    def test_a_tied_tube_shows_its_cathode_current(self) -> None:
        tied = compared_measurement(
            _entry("PEN", "E1", "tied", PENTODE_POINTS),
            _pentode(triode_connected=TIED), TOPOLOGY_TRIODE_CONNECTED)
        row = _cells(build_comparison_fragments([tied]))[1]
        assert row[5:8] == [f"250 / {MINUS_SIGN}8.50", "31.9\n89 %", NO_VALUE]

    def test_what_each_kind_of_tube_is_compared_with(self) -> None:
        notes = build_comparison_fragments(_measurements())[-1]
        assert EN("report.Cmp_nominal", who="PEN · pentode",
                  point=f"Ua 250 V, Ug1 {MINUS_SIGN}7.3 V, Ug2 250 V",
                  ia="48") in notes
        assert EN("report.Cmp_nominal", who="TRI · triode",
                  point=f"Ua 250 V, Ug1 {MINUS_SIGN}2 V", ia="1.2") in notes
        assert EN("report.Cmp_no_nominal",
                  who="PEN · triode-connected") in notes
        assert EN("report.Cmp_no_nominal", who="??? · triode") in notes
        assert EN("report.Cmp_note_point") in notes
        assert EN("report.Cmp_note_srk") in notes
        assert verdict_scale("report.Cmp_note_verdict", EN) in notes

    def test_a_kind_of_tube_is_named_once(self) -> None:
        twice = _measurements()[:1] * 3
        notes = build_comparison_fragments(twice)[-1]
        assert notes.count("PEN · pentode") == 1

    def test_text_of_the_user_cannot_break_the_document(self) -> None:
        odd = compared_measurement(
            _entry("PEN", "<b>E1</b>", "a & b", PENTODE_POINTS),
            _pentode(), TOPOLOGY_PENTODE)
        html = "".join(build_comparison_fragments([odd]))
        assert "<b>E1</b>" not in html and "&lt;b&gt;E1&lt;/b&gt;" in html
        assert "a &amp; b" in html

    def test_without_the_table_section_only_the_heading_stays(self) -> None:
        parts = build_comparison_fragments(_measurements(),
                                           sections={"cmp_plot"})
        assert len(parts) == 2 and "<table" not in "".join(parts)

    def test_the_sections_are_the_table_and_the_plot(self) -> None:
        assert COMPARISON_SECTION_IDS == {"cmp_table", "cmp_plot"}
        assert [s.sid for s in COMPARISON_SECTIONS] == [
            "cmp_table", "cmp_plot"]

    @pytest.mark.parametrize("locale", available_locales())
    def test_no_key_and_no_placeholder_is_left_in_the_text(
        self, locale: str,
    ) -> None:
        tr = translator_for(locale)
        html = "".join(build_comparison_fragments(_measurements(), tr=tr))
        assert "report." not in html and "plot." not in html
        assert "%{" not in html
        for section in COMPARISON_SECTIONS:
            assert tr(section.label_key) != section.label_key
        assert tr("report.Cmp_caption") != "report.Cmp_caption"
        assert tr("compare.Multi_comparative") != (
            "compare.Multi_comparative")


class TestTheVerdictAndTheFigureBesideIt:
    """Beside the verdict stood the share of the current alone, and the
    verdict is given by the mean of the current and the slope: "93 %, Weak".
    What is printed there is the figure the verdict is given by, and it reads
    back to the same verdict by the scale printed under the table."""

    @staticmethod
    def _row(ia_pct: float, s_pct: Optional[float]) -> List[str]:
        """The row of a pentode with these shares of its nominal."""
        lamp = _pentode()
        points = [{"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": lamp.ia * ia_pct / 100.0, "ig2": 5.0}]
        srk = None if s_pct is None else {"s": lamp.s * s_pct / 100.0, "r": 40.0, "k": 440.0}
        return _cells(build_comparison_fragments([compared_measurement(
            _entry("PEN", "E1", "x", points, srk), lamp, TOPOLOGY_PENTODE)], tr=EN))[1]

    @pytest.mark.parametrize("ia_pct, s_pct, figure, verdict", [
        (93.0, 55.0, "74 %", VERDICT_WEAK), (72.0, 98.0, "85 %", VERDICT_GOOD),
        (40.0, 50.0, "45 %", VERDICT_REPLACE), (115.0, 113.0, "114 %", VERDICT_STRONG),
        (93.0, None, "93 %", VERDICT_GOOD)])
    def test_it_is_the_mean_of_the_two(self, ia_pct, s_pct, figure, verdict) -> None:
        row = self._row(ia_pct, s_pct)
        assert row[10:] == [figure, verdict]
        assert row[6].endswith(f"\n{ia_pct:.0f} %")
        assert row[7] == NO_VALUE if s_pct is None else row[7].endswith(f"\n{s_pct:.0f} %")

    def test_it_reads_back_to_the_verdict_wherever_it_stands(self) -> None:
        """Rounding carried 79.6 to the "80 %" that begins the next one."""
        for tenths in range(400, 1300):
            row = self._row(tenths / 10.0, None)
            figure = float(row[10].removesuffix(" %"))
            assert verdict_of(figure) == row[11], (tenths, row[10:])
            assert abs(figure - tenths / 10.0) <= 0.5

    @pytest.mark.parametrize("threshold", [
        VERDICT_STRONG_MIN_PCT, VERDICT_GOOD_MIN_PCT, VERDICT_WEAK_MIN_PCT])
    def test_a_hair_below_a_threshold_is_told_from_it(self, threshold: float) -> None:
        assert score_text(threshold) == f"{threshold:g}"
        for below in (threshold - 0.4, threshold - 0.04):
            assert float(score_text(below)) < threshold
        assert score_text(None) == NO_VALUE

    @pytest.mark.parametrize("score, words", [(79.6, "79.6"), (85.2, "85")])
    def test_the_report_of_one_lamp_says_the_same(self, score: float, words: str) -> None:
        verdict = verdict_of(score)
        (_body, line), (_note, scale) = _verdict_lines(
            QualityReport(score, score, 100.0, verdict, score=score), EN)
        assert line == EN("report.Verdict_line", verdict=EN(f"report.Verdict_{verdict}"), score=words,
                          parts=f"Ia {round(score)} %, S {round(score)} %")
        assert scale == verdict_scale("report.Verdict_scale", EN)


class TestTheNamesOnThePlot:

    def test_a_measurement_goes_by_its_tube_lamp_and_mode(self) -> None:
        assert legend_labels(_measurements()) == [
            "PEN · E1 · pentode", "PEN · E1 · triode-connected",
            "TRI · T2 · triode", "??? · X9 · triode"]

    def test_two_alike_are_told_apart_by_the_measurement(self) -> None:
        lamp = _pentode()
        pair = [compared_measurement(
            _entry("PEN", "E1", name, PENTODE_POINTS), lamp,
            TOPOLOGY_PENTODE) for name in ("monday", "friday")]
        other = compared_measurement(
            _entry("PEN", "E2", "monday", PENTODE_POINTS), lamp,
            TOPOLOGY_PENTODE)
        assert legend_labels(pair + [other]) == [
            "PEN · E1 · pentode · monday", "PEN · E1 · pentode · friday",
            "PEN · E2 · pentode"]

    def test_two_of_one_name_are_told_apart_by_their_number(self) -> None:
        lamp = _pentode()
        twins = [compared_measurement(
            _entry("PEN", "E1", "scan", PENTODE_POINTS), lamp,
            TOPOLOGY_PENTODE) for _ in range(2)]
        labels = legend_labels(twins)
        assert labels == ["PEN · E1 · pentode · scan · #1",
                          "PEN · E1 · pentode · scan · #2"]
        assert len(set(labels)) == len(labels)

    @pytest.mark.parametrize("locale", available_locales())
    def test_the_mode_is_said_in_the_language_of_the_report(
        self, locale: str,
    ) -> None:
        tr = translator_for(locale)
        labels = legend_labels(_measurements(), tr)
        assert labels[1].endswith(
            tr(LEGEND_MODE_KEYS[TOPOLOGY_TRIODE_CONNECTED]))


# ── what the plot draws ────────────────────────────────────────────────


def _levels(*volts: float) -> List[Dict]:
    """A pentode scanned at several screen voltages: two grid voltages
    at each, the readings of a level a little apart."""
    return [{"ua": 250.0, "ug1": grid, "ug2": level + noise,
             "ia": 40.0 + level / 10.0 + grid, "ig2": 2.0}
            for level in volts
            for grid, noise in ((-7.5, 0.2), (-9.0, -0.3))]


def _scan(points: List[Dict], lamp: Optional[LampConfig],
          mode: str = TOPOLOGY_PENTODE) -> ComparedMeasurement:
    return compared_measurement(
        _entry("PEN", "E1", "scan", points), lamp, mode)


class TestTheCurvesThePlotDraws:

    def test_a_scan_of_several_screen_levels_is_drawn_at_the_catalogue_one(
        self,
    ) -> None:
        """The level nearest to the catalogue point — neither the first
        nor the highest of them."""
        points = _levels(150.0, 200.0, 260.0, 300.0)
        kept, level = drawn_curves(_scan(points, _pentode()))
        assert level == pytest.approx(260.0, abs=0.5)
        assert kept == [p for p in points if abs(p["ug2"] - 260.0) < 1.0]
        assert len(kept) == 2

    def test_without_a_catalogue_level_the_highest_is_drawn(self) -> None:
        points = _levels(300.0, 150.0, 200.0)
        kept, level = drawn_curves(_scan(points, None))
        assert level == pytest.approx(300.0, abs=0.5)
        assert kept == [p for p in points if p["ug2"] > 290.0]

    def test_a_scan_of_one_level_is_drawn_whole(self) -> None:
        kept, level = drawn_curves(_scan(PENTODE_POINTS, _pentode()))
        assert kept == PENTODE_POINTS and level == 250.0

    def test_a_screen_that_follows_the_anode_is_no_level(self) -> None:
        """Left in the points, a screen reading that changes with every
        point would make a curve of each of them."""
        tied = _scan(_levels(100.0, 200.0), _pentode(triode_connected=TIED),
                     TOPOLOGY_TRIODE_CONNECTED)
        kept, level = drawn_curves(tied)
        assert level is None
        assert len(kept) == len(tied.points)
        assert all("ug2" not in point for point in kept)
        assert [(p["ua"], p["ug1"], p["ia"]) for p in kept] == [
            (p["ua"], p["ug1"], p["ia"]) for p in tied.points]
        # the measurement keeps its points as they were read
        assert all("ug2" in point for point in tied.points)

    def test_a_triode_is_drawn_whole(self) -> None:
        triode = compared_measurement(
            _entry("TRI", "T2", "the triode", TRIODE_POINTS), _triode(),
            TOPOLOGY_TRIODE)
        kept, level = drawn_curves(triode)
        assert level is None
        assert kept == TRIODE_POINTS

    def test_a_pentode_without_screen_readings_is_drawn_as_it_is(
        self,
    ) -> None:
        bare = [{"ua": 250.0, "ug1": -7.5, "ia": 44.7}]
        kept, level = drawn_curves(_scan(bare, _pentode()))
        assert kept == bare and level is None


class TestTheMembersOfThePlot:

    def test_a_line_names_the_measurement_and_its_screen_level(self) -> None:
        members = overlay_members(_measurements())
        assert [one.label for one in members] == [
            "PEN · E1 · pentode · Ug2 250 V",
            "PEN · E1 · triode-connected",
            "TRI · T2 · triode",
            "??? · X9 · triode"]

    def test_the_points_are_those_the_plot_draws(self) -> None:
        several = _scan(_levels(150.0, 250.0), _pentode())
        ((name, points, _run),) = overlay_members([several])
        assert name.endswith("Ug2 250 V")
        assert points == drawn_curves(several)[0]
        assert len(points) < len(several.points)

    def test_other_names_can_be_given(self) -> None:
        """A certificate calls its lamps by their IDs."""
        several = _scan(_levels(150.0, 250.0), _pentode())
        triode = compared_measurement(
            _entry("TRI", "T2", "the triode", TRIODE_POINTS), _triode(),
            TOPOLOGY_TRIODE)
        members = overlay_members([several, triode], labels=["E1", "T2"])
        assert [one.label for one in members] == ["E1 · Ug2 250 V",
                                                       "T2"]

    @pytest.mark.parametrize("locale", sorted(available_locales()))
    def test_the_level_is_said_in_the_language_of_the_report(
        self, locale: str,
    ) -> None:
        tr = translator_for(locale)
        ((name, _points, _run),) = overlay_members(
            [_scan(PENTODE_POINTS, _pentode())], tr)
        assert name.endswith(tr("report.Cmp_level", v="250"))
        assert "report." not in name and "%{" not in name


# ── the document ───────────────────────────────────────────────────────


class TestTheDocument:

    def test_the_report_is_a_pdf_one_can_read(self, qapp, tmp_path) -> None:
        out = tmp_path / "comparison.pdf"
        picture = QPixmap(400, 250)
        picture.fill()
        generate_comparison_pdf(
            str(out),
            fragments=build_comparison_fragments(_measurements()),
            image=picture, image_caption=EN("report.Cmp_caption"))
        doc = QPdfDocument()
        assert doc.load(str(out)) == QPdfDocument.Error.None_
        # a sentence wider than the page comes back in several lines
        text = " ".join("\n".join(
            doc.getAllText(page).text()
            for page in range(doc.pageCount())).split())
        for expected in ("Comparative Test Report", "E1", "T2", "X9",
                         "the triode", "44.7", EN("report.Cmp_caption"),
                         f"v{APP_VERSION}"):
            assert expected in text

    @pytest.mark.parametrize("locale", available_locales())
    def test_the_table_stands_inside_the_page(self, qapp, tmp_path, locale: str) -> None:
        """Every cell but the name is kept from being broken: one heading a
        word longer, and the verdicts are cut off at the edge of the paper."""
        from PySide6.QtGui import QPainter

        from app.pdf_doc import _Pages
        from app.report import _REPORT_DPI
        entry = _entry("6SN7GT", "TEST_12", "one of the longer names", TRIODE_POINTS,
                       {"s": 1.52, "r": 60.0, "k": 91.2})
        entry["data"].update({"scan": {"ug2_mode": TOPOLOGY_TRIODE, "an": 2},
                              TIMESTAMP_SOURCE_KEY: TIMESTAMP_OF_THE_FILE})
        rows = [*_measurements(), compared_measurement(entry, _triode(), TOPOLOGY_TRIODE)]
        writer = QPdfWriter(str(tmp_path / "table.pdf"))
        writer.setResolution(_REPORT_DPI)
        painter = QPainter(writer)
        try:
            pages = _Pages(writer, painter, None)
            laid = pages._html("".join(build_comparison_fragments(rows, tr=translator_for(locale))))
            laid.setTextWidth(pages.width)
            assert laid.size().width() <= pages.width * 1.01
        finally:
            painter.end()

    def test_a_file_that_cannot_be_written_is_an_error(
        self, qapp, tmp_path,
    ) -> None:
        with pytest.raises(OSError):
            generate_comparison_pdf(
                str(tmp_path / "no such folder" / "c.pdf"),
                fragments=build_comparison_fragments(_measurements()))

    def test_the_footer_of_every_report(self, qapp) -> None:
        from app.pdf_doc import report_footer

        footer = report_footer(EN, when="2026-11-28 10:00:00")
        assert footer(3) == (
            '<p style="color:' + footer(3).split('"color:')[1].split('"')[0]
            + '">' + EN("report.Footer", date="2026-11-28 10:00:00",
                        page=3, version=APP_VERSION) + "</p>")
        assert "p. 3" in footer(3) and "p. 4" in footer(4)

    def test_the_date_of_a_document_is_taken_once(
        self, qapp, monkeypatch,
    ) -> None:
        import app.pdf_doc as pdf_doc

        moments = iter(["2026-11-28 10:00:00", "2026-11-28 10:00:01"])

        class Clock:
            @staticmethod
            def now():
                class Moment:
                    @staticmethod
                    def strftime(_pattern: str) -> str:
                        return next(moments)
                return Moment()

        monkeypatch.setattr(pdf_doc.dt, "datetime", Clock)
        footer = pdf_doc.report_footer(EN)
        assert "10:00:00" in footer(1) and "10:00:00" in footer(2)

    def test_a_point_of_text_is_a_point_on_the_page(
        self, qapp, tmp_path,
    ) -> None:
        """A document left to itself counts a point in the pixels of the
        screen: ten points came out as six on the finer page."""
        from PySide6.QtGui import QFontMetricsF, QPainter

        from app.pdf_doc import _Pages
        from app.report import _REPORT_DPI, paper_font

        writer = QPdfWriter(str(tmp_path / "size.pdf"))
        writer.setResolution(_REPORT_DPI)
        painter = QPainter(writer)
        try:
            pages = _Pages(writer, painter, None)
            sample = "The quick brown fox jumps over the lazy dog"
            laid = pages._html(f"<p>{sample}</p>")
            on_paper = QFontMetricsF(paper_font(), writer)
            # the line is as long as the paper font makes it on the page
            assert laid.idealWidth() == pytest.approx(
                on_paper.horizontalAdvance(sample), rel=0.05)
            bare = QTextDocument()
            bare.setDefaultFont(paper_font())
            bare.setHtml(f"<p>{sample}</p>")
            device = laid.documentLayout().paintDevice()
            assert device is not None, "the document lays out for no device"
            assert device.logicalDpiX() == writer.logicalDpiX()
            assert laid.idealWidth() > bare.idealWidth() * 1.3
            assert laid.defaultFont().family() == paper_font().family()
            assert laid.defaultFont().pointSize() == (
                paper_font().pointSize())
        finally:
            painter.end()


# ── Compare writes it ──────────────────────────────────────────────────


class TestCompareWritesTheComparison:

    @staticmethod
    def _tab(qapp, lamps: Optional[List[LampConfig]] = None):
        import app.compare_tab as compare_tab

        return compare_tab.CompareTab(get_lamps=lambda: lamps or [])

    ENTRIES = [
        _entry("PEN", "E1", "first", PENTODE_POINTS,
               {"s": 8.02, "r": 45.1, "k": 362.0}, mode=TOPOLOGY_PENTODE),
        _entry("TRI", "T2", "the triode", TRIODE_POINTS,
               mode=TOPOLOGY_TRIODE),
    ]

    @staticmethod
    def _export(tab, monkeypatch, tmp_path, entries: List[Dict], *,
                sections: Optional[set] = None,
                language: str = "en", write=None) -> Dict:
        import app.compare_report as compare_report
        import app.compare_tab as compare_tab
        from app import compare_files
        import app.export_manager as export_manager
        import app.report_options_dialog as options

        sent: Dict = {"asked": [], "pictures": [], "told": []}

        def ask(parent, available, config, **kwargs):
            sent["asked"].append((dict(available), kwargs))
            return options.ReportOptions(
                sections=set(COMPARISON_SECTION_IDS
                             if sections is None else sections),
                language=language)

        def picture(members, title="", view=None):
            sent["pictures"].append(list(members))
            sent["views"] = sent.get("views", []) + [view]
            return QPixmap(10, 10)

        monkeypatch.setattr(options, "ask_report_options", ask)
        monkeypatch.setattr(export_manager, "render_group_overlay_pixmap",
                            picture)
        monkeypatch.setattr(
            compare_report, "generate_comparison_pdf",
            write or (lambda path, **kwargs: sent.update(kwargs, path=path)))
        monkeypatch.setattr(
            compare_files.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "c.pdf"), "")))
        for kind in ("information", "critical"):
            monkeypatch.setattr(
                compare_tab.QMessageBox, kind,
                staticmethod(lambda *a, kind=kind, **k:
                             sent["told"].append(kind)))
        tab.exports._report_of_all(entries)
        return sent

    def test_the_checked_measurements_go_into_one_comparison(
        self, qapp, monkeypatch,
    ) -> None:
        tab = self._tab(qapp)
        taken: List[List[Dict]] = []
        asked: List[Optional[str]] = []
        monkeypatch.setattr(tab.rows, "ticked",
                            lambda: list(self.ENTRIES))
        monkeypatch.setattr(
            tab.exports, "_ask_multi_mode",
            lambda title, label=None, tip=None: asked.extend((label, tip))
            or "combined")
        monkeypatch.setattr(tab.exports, "_report_of_all", taken.append)
        tab.exports.pdf()
        assert taken == [self.ENTRIES]
        # the one file of several measurements is named for what it is
        assert asked == [t("compare.Multi_comparative"), t("tip.Multi_comparative")]

    @pytest.mark.parametrize("export", ["pdf", "csv", "utd"])
    def test_with_nothing_checked_the_user_is_told_to_check(
        self, qapp, monkeypatch, export: str,
    ) -> None:
        """Compare holds stored measurements: "run a scan first" sends
        the user to the wrong place."""
        import app.compare_tab as compare_tab

        tab = self._tab(qapp)
        told: List[str] = []
        monkeypatch.setattr(tab.rows, "ticked", lambda: [])
        monkeypatch.setattr(
            compare_tab.QMessageBox, "warning",
            staticmethod(lambda parent, title, text, *a, **k:
                         told.append(text)))
        getattr(tab.exports, export)()
        assert told == [t("compare.Nothing_checked")]
        assert told != [t("msg.Op_no_data")]

    def test_tubes_of_different_modes_and_types_are_compared(
        self, qapp, monkeypatch,
    ) -> None:
        """Nothing is merged, so nothing has to be alike: the check a
        merge needs is not run."""
        tab = self._tab(qapp)
        taken: List[List[Dict]] = []
        monkeypatch.setattr(tab.rows, "ticked",
                            lambda: list(self.ENTRIES))
        monkeypatch.setattr(tab.exports, "_ask_multi_mode",
                            lambda *a, **k: "combined")
        monkeypatch.setattr(
            tab.exports, "_may_be_merged",
            lambda *a, **k: pytest.fail("a comparison is not a merge"))
        monkeypatch.setattr(tab.exports, "_report_of_all", taken.append)
        tab.exports.pdf()
        assert taken == [self.ENTRIES]

    def test_a_merge_of_other_kinds_of_export_is_still_checked(
        self, qapp, monkeypatch,
    ) -> None:
        tab = self._tab(qapp)
        checked: List[int] = []
        merged: List[List[Dict]] = []
        monkeypatch.setattr(tab.rows, "ticked",
                            lambda: list(self.ENTRIES))
        monkeypatch.setattr(tab.exports, "_ask_multi_mode",
                            lambda *a, **k: "combined")
        monkeypatch.setattr(
            tab.exports, "_may_be_merged",
            lambda entries, title: checked.append(len(entries)) or False)
        tab.exports._dispatch("title", lambda e: None, merged.append,
                                   lambda entries: None)
        assert checked == [2] and merged == []

    def test_the_separate_choice_still_writes_a_report_each(
        self, qapp, monkeypatch,
    ) -> None:
        tab = self._tab(qapp)
        apart: List[List[Dict]] = []
        monkeypatch.setattr(tab.rows, "ticked",
                            lambda: list(self.ENTRIES))
        monkeypatch.setattr(tab.exports, "_ask_multi_mode",
                            lambda *a, **k: "separate")
        monkeypatch.setattr(tab.exports, "_report_of_each", apart.append)
        monkeypatch.setattr(
            tab.exports, "_report_of_all",
            lambda entries: pytest.fail("separate was chosen"))
        tab.exports.pdf()
        assert apart == [self.ENTRIES]

    def test_the_question_names_the_file_it_is_asked_about(
        self, qapp, monkeypatch,
    ) -> None:
        from app import compare_exports

        shown: List[List[str]] = []

        def no_exec(dialog) -> int:
            shown.append([button.text() for button in dialog.findChildren(
                compare_exports.QRadioButton)])
            return compare_exports.QDialog.DialogCode.Rejected

        monkeypatch.setattr(compare_exports.QDialog, "exec", no_exec)
        tab = self._tab(qapp)
        assert tab.exports._ask_multi_mode("title", "one of its own") is None
        assert tab.exports._ask_multi_mode("title") is None
        assert shown == [
            ["one of its own", t("compare.Multi_separate")],
            [t("compare.Multi_combined"), t("compare.Multi_separate")]]

    def test_the_document_gets_a_row_and_a_line_per_measurement(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        tab = self._tab(qapp, [_pentode(), _triode()])
        sent = self._export(tab, monkeypatch, tmp_path, self.ENTRIES)
        rows = _cells(sent["fragments"])[1:]
        assert [row[1] for row in rows] == ["PEN · E1", "TRI · T2"]
        # each compared with its own tube: both are scored
        assert [row[6] for row in rows] == ["44.7\n93 %", "0.952\n79 %"]
        assert [row[10:] for row in rows] == [["83 %", VERDICT_GOOD], ["79 %", VERDICT_WEAK]]
        assert sent["pictures"] == [[
            ("PEN · E1 · pentode · Ug2 250 V", PENTODE_POINTS, None),
            ("TRI · T2 · triode", TRIODE_POINTS, None)]]
        assert sent["image"] is not None
        assert sent["image_caption"] == EN("report.Cmp_caption")
        assert sent["path"] == str(tmp_path / "c.pdf")
        assert sent["told"] == ["information"]

    def test_the_plot_gets_one_screen_level_of_a_scan(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        """What the picture is given is what the comparison says it
        draws — not every point of the measurement."""
        several = _entry("PEN", "E1", "levels", _levels(150.0, 250.0),
                         mode=TOPOLOGY_PENTODE)
        tab = self._tab(qapp, [_pentode()])
        sent = self._export(tab, monkeypatch, tmp_path, [several])
        ((name, points, _run),) = sent["pictures"][0]
        assert name == "PEN · E1 · pentode · Ug2 250 V"
        assert points == [p for p in several["points"] if p["ug2"] > 200.0]

    def test_the_mode_of_a_measurement_is_its_own(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        tied = _entry("PEN", "E1", "tied", PENTODE_POINTS,
                      mode=TOPOLOGY_TRIODE_CONNECTED)
        tab = self._tab(qapp, [_pentode()])
        sent = self._export(tab, monkeypatch, tmp_path,
                            [self.ENTRIES[0], tied])
        rows = _cells(sent["fragments"])[1:]
        assert [row[4] for row in rows] == [TOPOLOGY_PENTODE, "triode-\nconnected"]
        assert [row[6] for row in rows] == ["44.7\n93 %", NO_VALUE]

    def test_the_dialog_offers_the_sections_of_a_comparison(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        tab = self._tab(qapp)
        sent = self._export(tab, monkeypatch, tmp_path, self.ENTRIES)
        available, kwargs = sent["asked"][0]
        assert available == {"cmp_table": "", "cmp_plot": ""}
        assert kwargs["specs"] is COMPARISON_SECTIONS
        assert kwargs["session_key"] == "compare"

    def test_a_report_without_the_plot_takes_no_picture(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        tab = self._tab(qapp)
        sent = self._export(tab, monkeypatch, tmp_path, self.ENTRIES,
                            sections={"cmp_table"})
        assert sent["pictures"] == [] and sent["image"] is None
        assert "<table" in "".join(sent["fragments"])

    def test_a_report_without_the_table_has_none(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        """Twin of the test above: the sections chosen in the dialog
        reach the builder of the document."""
        tab = self._tab(qapp)
        sent = self._export(tab, monkeypatch, tmp_path, self.ENTRIES,
                            sections={"cmp_plot"})
        assert "<table" not in "".join(sent["fragments"])
        assert len(sent["pictures"]) == 1 and sent["image"] is not None

    def test_the_report_is_in_the_language_of_the_options(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        other = next(loc for loc in available_locales() if loc != "en"
                     and translator_for(loc)("report.Cmp_title", tubes="X")
                     != EN("report.Cmp_title", tubes="X"))
        tr = translator_for(other)
        tab = self._tab(qapp)
        sent = self._export(tab, monkeypatch, tmp_path, self.ENTRIES,
                            language=other)
        assert sent["fragments"][0] == (
            "<h2>" + tr("report.Cmp_title", tubes="PEN, TRI") + "</h2>")
        assert sent["image_caption"] == tr("report.Cmp_caption")
        assert sent["pictures"][0][0].label.endswith(" · ".join((
            tr(LEGEND_MODE_KEYS[TOPOLOGY_PENTODE]),
            tr("report.Cmp_level", v="250"))))
        assert sent["tr"]("report.Cmp_caption") == tr("report.Cmp_caption")

    def test_the_plot_is_drawn_the_way_the_user_set_the_plots(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        import app.compare_tab as compare_tab
        from lm19.plot_look import ViewDefaults

        chosen = ViewDefaults(marker_size=11, line_width=3.0)
        tab = compare_tab.CompareTab(get_view=lambda: chosen)
        sent = self._export(tab, monkeypatch, tmp_path, self.ENTRIES)
        assert sent["views"] == [chosen]

    def test_without_a_window_the_view_is_the_one_of_the_program(
        self, qapp,
    ) -> None:
        from lm19.plot_look import ViewDefaults

        assert self._tab(qapp).exports._get_view() == ViewDefaults()

    def test_a_cancelled_dialog_writes_nothing(
        self, qapp, monkeypatch,
    ) -> None:
        import app.compare_report as compare_report
        import app.compare_tab as compare_tab
        from app import compare_files
        import app.report_options_dialog as options

        monkeypatch.setattr(options, "ask_report_options",
                            lambda *a, **k: None)
        monkeypatch.setattr(
            compare_files.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: pytest.fail("no file is asked")))
        monkeypatch.setattr(
            compare_report, "generate_comparison_pdf",
            lambda *a, **k: pytest.fail("nothing is written"))
        self._tab(qapp).exports._report_of_all(self.ENTRIES)

    def test_no_file_chosen_writes_nothing(
        self, qapp, monkeypatch,
    ) -> None:
        import app.compare_report as compare_report
        import app.compare_tab as compare_tab
        from app import compare_files
        import app.report_options_dialog as options

        monkeypatch.setattr(
            options, "ask_report_options",
            lambda *a, **k: options.ReportOptions(
                sections=set(COMPARISON_SECTION_IDS), language="en"))
        monkeypatch.setattr(compare_files.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: ("", "")))
        monkeypatch.setattr(
            compare_report, "generate_comparison_pdf",
            lambda *a, **k: pytest.fail("nothing is written"))
        self._tab(qapp).exports._report_of_all(self.ENTRIES)

    def test_a_failed_write_reaches_the_user(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        def broken(path: str, **kwargs: object) -> None:
            raise OSError("the file is open elsewhere")

        sent = self._export(self._tab(qapp), monkeypatch, tmp_path,
                            self.ENTRIES, write=broken)
        assert sent["told"] == ["critical"]
