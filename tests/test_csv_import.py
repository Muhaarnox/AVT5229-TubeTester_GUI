"""Unit tests for lm19.csv_import module."""


import pytest

from lm19.csv_export import SERIES_COLUMN
from lm19.csv_import import (
    comments_as_written,
    detect_separator,
    detect_columns,
    parse_csv,
    skip_comment_lines,
)


# ======================================================================
# Sample CSV content
# ======================================================================

CSV_LM19_FLAT = """\
# LM19 Tube Tester Export
# Tube: 6P14P  ID: L1
# Points: 3
#
Ua;Ug1;Ug2;Ia;Ig2;Uh;Ih
130.0;-19.00;130.0;4.41;0.04;6.30;0.78
150.0;-19.00;150.0;6.12;0.08;6.30;0.78
170.0;-19.00;170.0;8.55;0.12;6.30;0.78
"""

CSV_COMMA = """\
Ua,Ug1,Ug2,Ia,Ig2,Uh,Ih
130.0,-19.00,130.0,4.41,0.04,6.30,0.78
150.0,-19.00,150.0,6.12,0.08,6.30,0.78
"""

CSV_TAB = """\
Ua\tUg1\tUg2\tIa\tIg2\tUh\tIh
130.0\t-19.00\t130.0\t4.41\t0.04\t6.30\t0.78
"""

CSV_UTRACER_STYLE = """\
Va,Vg,Ia,Is
100.0,-10.0,0.12,0.01
200.0,-10.0,0.45,0.03
300.0,-10.0,0.89,0.05
100.0,-8.0,0.23,0.02
200.0,-8.0,0.67,0.04
"""

CSV_PARTIAL_HEADERS = """\
Voltage;Current;Something
100.0;0.12;foo
200.0;0.45;bar
"""


@pytest.mark.parametrize("text, separator", [
    (CSV_LM19_FLAT, ";"), (CSV_COMMA, ","), (CSV_TAB, "\t"), ("", ",")],
    ids=["semicolon", "comma", "tab", "nothing to go by"])
def test_the_separator_of_a_file(text, separator):
    assert detect_separator(text) == separator


class TestDetectColumns:
    """Auto-mapping of column headers to LM19 keys."""

    def test_lm19_native(self):
        headers = ["Ua", "Ug1", "Ug2", "Ia", "Ig2", "Uh", "Ih"]
        mapping = detect_columns(headers)
        assert mapping == {0: "ua", 1: "ug1", 2: "ug2", 3: "ia", 4: "ig2", 5: "uh", 6: "ih"}

    def test_utracer_names(self):
        headers = ["Va", "Vg", "Ia", "Is"]
        mapping = detect_columns(headers)
        assert mapping == {0: "ua", 1: "ug1", 2: "ia", 3: "ig2"}

    def test_with_units(self):
        headers = ["Va (V)", "Ia (mA)", "Is (mA)"]
        mapping = detect_columns(headers)
        assert mapping == {0: "ua", 1: "ia", 2: "ig2"}

    def test_unknown_headers(self):
        headers = ["Voltage", "Current", "Something"]
        mapping = detect_columns(headers)
        assert mapping == {}

    def test_case_insensitive(self):
        headers = ["ua", "UG1", "Ia"]
        mapping = detect_columns(headers)
        assert 0 in mapping
        assert 1 in mapping
        assert 2 in mapping


class TestSkipComments:
    """Comment and empty line filtering."""

    def test_comments_removed(self):
        lines = [
            "# comment",
            "# another",
            "",
            "data line 1",
            "data line 2",
        ]
        result = skip_comment_lines(lines)
        assert result == ["data line 1", "data line 2"]

    @pytest.mark.parametrize("separator", [",", ";", "\t"])
    def test_a_name_that_begins_as_a_comment_is_a_row(self, separator):
        """"#2 after 10 h" is a name, and "#1" what the program calls a
        measurement without one. A comment a spreadsheet has saved is as wide
        as the table, and empty."""
        def line(*cells):
            return separator.join(cells)
        header, row, own = (line(SERIES_COLUMN, "Tube", "Ua", "Ia"), line("#2 after 10 h", "EL84", "100", "12.5"),
                            line("#1", "", "100", "12,5" if separator != "," else "12.5"))
        comments = ["# Tube: EL84", line("# the next run", "", "", ""), "#", "#2 by hand"]
        assert skip_comment_lines([comments[0], header, row, *comments[1:], own]) == [header, row, own]

    def test_a_reading_taken_out_of_a_foreign_file_stays_out(self):
        """Behind its "#" it went in, 999 mA of it."""
        text = "n,Ua,Ug1,Ia\n1,100,-5,10\n#2,150,-5,999\n3,200,-5,14\n"
        points = parse_csv(comments_as_written(text), {1: "ua", 2: "ug1", 3: "ia"})
        assert [point["ia"] for point in points] == [10.0, 14.0]

    def test_no_comments(self):
        lines = ["a", "b", "c"]
        result = skip_comment_lines(lines)
        assert result == ["a", "b", "c"]


class TestParseCsvFlat:
    """Parsing LM19 flat CSV export."""

    @pytest.mark.smoke
    @pytest.mark.smoke_data
    def test_lm19_flat(self):
        mapping = {0: "ua", 1: "ug1", 2: "ug2", 3: "ia", 4: "ig2", 5: "uh", 6: "ih"}
        points = parse_csv(CSV_LM19_FLAT, mapping, ";")
        assert len(points) == 3

        p0 = points[0]
        assert p0["ua"] == pytest.approx(130.0)
        assert p0["ug1"] == pytest.approx(-19.0)
        assert p0["ug2"] == pytest.approx(130.0)
        assert p0["ia"] == pytest.approx(4.41)
        assert p0["ig2"] == pytest.approx(0.04)
        assert p0["uh"] == pytest.approx(6.3)
        assert p0["ih"] == pytest.approx(0.78)


class TestParseCsvUtracer:
    """Parsing CSV exported from uTracer via Excel."""

    def test_utracer_csv(self):
        mapping = {0: "ua", 1: "ug1", 2: "ia", 3: "ig2"}
        points = parse_csv(CSV_UTRACER_STYLE, mapping, ",")
        assert len(points) == 5

        p0 = points[0]
        assert p0["ua"] == pytest.approx(100.0)
        assert p0["ug1"] == pytest.approx(-10.0)
        assert p0["ia"] == pytest.approx(0.12)
        assert p0["ig2"] == pytest.approx(0.01)
        # a column not mapped is no reading: the point does not carry it
        for key in ("ug2", "uh", "ih"):
            assert key not in p0

    def test_a_row_without_a_required_reading_is_left_out_and_counted(self):
        """An empty cell is no reading: of Ig2 the point goes without it; of
        Ug1 the row is no point, and the import says it left one out."""
        text = ("Va,Vg,Ia,Is\n150,-8,36.0,4.0\n200,,42.0,4.5\n"
                "250,-8,48.0,\n")
        stats = {}
        points = parse_csv(text, {0: "ua", 1: "ug1", 2: "ia", 3: "ig2"}, ",",
                           stats=stats)
        assert [p["ua"] for p in points] == [150.0, 250.0]
        assert points[0]["ig2"] == 4.0
        assert "ig2" not in points[1]
        assert (stats["skipped_rows"], stats["incomplete_rows"]) == (1, 1)


class TestPartialMapping:
    """Handling of partially recognized column names."""

    def test_no_recognized_columns(self):
        mapping = {}  # nothing mapped
        points = parse_csv(CSV_PARTIAL_HEADERS, mapping, ";")
        assert len(points) == 0  # no valid points

    def test_a_current_alone_is_no_point(self):
        """Only the current mapped: without the anode and grid voltages a
        row is no point, and both rows are counted as left out (they were
        points with Ua = 0 and Ug1 = 0 that nobody measured)."""
        stats = {}
        points = parse_csv(CSV_PARTIAL_HEADERS, {1: "ia"}, ";", stats=stats)
        assert points == []
        assert (stats["incomplete_rows"], stats["bad_cells"]) == (2, 0)


class TestParseCsvBadCell:
    """A mapped, non-empty cell that won't parse must drop the whole row and
    surface a warning — never leave a silent 0.0 (failure-visibility)."""

    _CSV = "Ua;Ug1;Ia\n130.0;-19.0;4.41\nabc;-19.0;6.12\n"
    _MAP = {0: "ua", 1: "ug1", 2: "ia"}

    def test_bad_mapped_cell_dropped(self):
        points = parse_csv(self._CSV, self._MAP, ";")
        # The 'abc' ua row is dropped; only the clean row survives.
        assert len(points) == 1
        assert points[0]["ua"] == pytest.approx(130.0)
        # No surviving point carries a silent 0.0 in the mapped ua slot.
        assert all(p["ua"] != 0.0 for p in points)

    def test_bad_cell_logs_warning(self, caplog):
        with caplog.at_level("WARNING", logger="lm19.csv_import"):
            parse_csv(self._CSV, self._MAP, ";")
        assert "skipped" in caplog.text

    def test_empty_cell_is_not_bad(self):
        """An empty mapped cell is no reading, not corruption: of the screen
        current the point goes without it; of the grid the row is no
        point -- left out as incomplete, not as corrupt."""
        stats = {}
        text = "Ua;Ug1;Ia;Ig2\n130.0;-19.0;4.41;\n140.0;;5.02;0.4\n"
        points = parse_csv(text, {**self._MAP, 3: "ig2"}, ";", stats=stats)
        assert [p["ua"] for p in points] == [130.0]
        assert "ig2" not in points[0]
        assert (stats["bad_cells"], stats["incomplete_rows"]) == (0, 1)


class TestParseCsvComma:
    """Comma-separated variant."""

    def test_comma_csv(self):
        mapping = {0: "ua", 1: "ug1", 2: "ug2", 3: "ia", 4: "ig2", 5: "uh", 6: "ih"}
        points = parse_csv(CSV_COMMA, mapping, ",")
        assert len(points) == 2
        assert points[0]["ua"] == pytest.approx(130.0)


class TestParseCsvTab:
    """Tab-separated variant."""

    def test_tab_csv(self):
        mapping = {0: "ua", 1: "ug1", 2: "ug2", 3: "ia", 4: "ig2", 5: "uh", 6: "ih"}
        points = parse_csv(CSV_TAB, mapping, "\t")
        assert len(points) == 1
        assert points[0]["ua"] == pytest.approx(130.0)


class TestParseCsvCommaDecimal:
    """European locales (de_DE, fr_FR, ru_RU, …) export CSVs with comma
    decimals (``12,5`` instead of ``12.5``). Without ``replace(',', '.')``
    in the parser, ``float('12,5')`` raises ``ValueError`` → field
    silently skipped → mostly-empty point dicts.

    Auto-detect of the field separator is a separate concern (covered
    by ``TestDetectSeparator``); these tests assume the user manually
    selected the correct separator via the import dialog.
    """

    def test_regional_semicolon_separator_with_comma_decimal(self):
        """Regional format: ``;`` field separator + ``,`` decimal."""
        text = (
            "Ua;Ug1;Ug2;Ia;Ig2;Uh;Ih\n"
            "130,5;-19,00;130,0;4,41;0,04;6,30;0,78\n"
            "150,0;-19,00;150,0;6,12;0,08;6,30;0,78\n"
        )
        mapping = {0: "ua", 1: "ug1", 2: "ug2", 3: "ia", 4: "ig2", 5: "uh", 6: "ih"}
        points = parse_csv(text, mapping, ";")
        assert len(points) == 2
        assert points[0]["ua"] == pytest.approx(130.5)
        assert points[0]["ug1"] == pytest.approx(-19.0)
        assert points[0]["ia"] == pytest.approx(4.41)
        assert points[1]["ua"] == pytest.approx(150.0)
        assert points[1]["ia"] == pytest.approx(6.12)

    def test_tab_separator_with_comma_decimal(self):
        """Some Excel exports use tab + comma decimal — also valid."""
        text = "Ua\tUg1\tIa\n130,5\t-2,5\t4,41\n"
        mapping = {0: "ua", 1: "ug1", 2: "ia"}
        points = parse_csv(text, mapping, "\t")
        assert len(points) == 1
        assert points[0]["ua"] == pytest.approx(130.5)
        assert points[0]["ug1"] == pytest.approx(-2.5)
        assert points[0]["ia"] == pytest.approx(4.41)

    def test_the_minus_of_a_text(self):
        """Put there by a word processor it is another sign than the one of the
        keyboard: "no points in the file"."""
        minus = "\N{MINUS SIGN}"
        points = parse_csv(f"Ua;Ug1;Ia\n100;{minus}8,5;12\n", {0: "ua", 1: "ug1", 2: "ia"}, ";")
        assert points == [{"ua": 100.0, "ug1": -8.5, "ia": 12.0}]

    def test_dot_decimal_unchanged(self):
        """Regression: English '.'-decimal CSV still parses identically.
        replace(',', '.') is a no-op when no comma is present in field."""
        text = (
            "Ua,Ug1,Ia\n"
            "130.5,-19.0,4.41\n"
            "150.0,-19.0,6.12\n"
        )
        mapping = {0: "ua", 1: "ug1", 2: "ia"}
        points = parse_csv(text, mapping, ",")
        assert len(points) == 2
        assert points[0]["ua"] == pytest.approx(130.5)
        assert points[1]["ia"] == pytest.approx(6.12)
