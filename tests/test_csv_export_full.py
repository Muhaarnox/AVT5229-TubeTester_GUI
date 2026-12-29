"""Unit tests for CSV export functions (format_csv, format_matrix, format_multi_csv, write_csv).
"""


import pytest

from lm19.constants import TOPOLOGY_TRIODE
from lm19.csv_export import (
    MATRIX_IA,
    MATRIX_IG2,
    MATRIX_QUANTITIES,
    SAID_DATE,
    SAID_DATE_OF_A_FILE,
    format_csv,
    format_matrix,
    format_multi_csv,
    write_csv,
)
from lm19.csv_import import (
    comments_as_written, detect_columns, own_measurements, parse_csv, skip_comment_lines, split_fields,
)


def _figure(cell: str) -> float:
    """A figure of a file by semicolons, which has a decimal comma."""
    assert "." not in cell
    return float(cell.replace(",", "."))


class TestCsvExport:
    """Test CSV export functions."""

    SAMPLE_POINTS = [
        {"ua": 100.0, "ug1": -1.0, "ug2": 170.0, "ia": 5.0,
         "ig2": 1.0, "uh": 6.3, "ih": 0.3},
        {"ua": 200.0, "ug1": -1.0, "ug2": 170.0, "ia": 12.0,
         "ig2": 2.0, "uh": 6.3, "ih": 0.3},
        {"ua": 100.0, "ug1": -2.0, "ug2": 170.0, "ia": 3.0,
         "ig2": 0.5, "uh": 6.3, "ih": 0.3},
        {"ua": 200.0, "ug1": -2.0, "ug2": 170.0, "ia": 8.0,
         "ig2": 1.2, "uh": 6.3, "ih": 0.3},
    ]

    def test_flat_csv_header(self):
        """Flat CSV should contain header comments and column names."""
        csv = format_csv(self.SAMPLE_POINTS, tube_type="6P14P",
                         lamp_id="L1", separator=";")
        assert "# LM19 Tube Tester Export" in csv
        assert "# Tube: 6P14P" in csv
        assert "Ua;Ug1;Ug2;Ia;Ig2;Uh;Ih;Pa;Pg2;Ik" in csv

    def test_flat_csv_row_count(self):
        """Should have one data row per point."""
        csv = format_csv(self.SAMPLE_POINTS, separator=";")
        lines = [l for l in csv.strip().split("\n")
                 if not l.startswith("#")]
        # First line is header, rest are data
        assert len(lines) == 1 + len(self.SAMPLE_POINTS)

    def test_flat_csv_computed_columns(self):
        """Pa, Pg2, Ik should be computed correctly."""
        csv = format_csv(self.SAMPLE_POINTS, separator=";",
                         include_computed=True)
        # First data point: Ua=100, Ia=5 → Pa=100*5/1000=0.5W
        lines = [l for l in csv.strip().split("\n")
                 if not l.startswith("#")]
        header = lines[0].split(";")
        first = dict(zip(header, map(_figure, lines[1].split(";"))))
        # Ua=100 V, Ia=5 mA, Ug2=170 V, Ig2=1 mA
        assert first["Pa"] == pytest.approx(0.500, abs=0.0005)
        assert first["Pg2"] == pytest.approx(0.170, abs=0.0005)
        assert first["Ik"] == pytest.approx(6.0, abs=0.0005)

    def test_flat_csv_no_computed(self):
        """Without computed columns, should have 7 columns."""
        csv = format_csv(self.SAMPLE_POINTS, separator=",",
                         include_computed=False)
        lines = [l for l in csv.strip().split("\n")
                 if not l.startswith("#")]
        header_cols = lines[0].split(",")
        assert len(header_cols) == 7
        assert "Pa" not in lines[0]

    def test_flat_csv_srk_in_header(self):
        """S/R/K values should appear in comments."""
        srk = {"s": 11.2, "r": 15.3, "k": 171.4}
        csv = format_csv(self.SAMPLE_POINTS, srk=srk)
        assert "S: 11.20 mA/V" in csv
        assert "R: 15.30 kOhm" in csv

    def test_matrix_format(self):
        """Matrix should have Ua columns and Ug1 rows."""
        csv = format_matrix(self.SAMPLE_POINTS, separator=";",
                            parameter=MATRIX_IA)
        assert "Ua:" in csv
        assert "Ug1=" in csv
        assert "Ug2=170.0V" in csv

    def test_matrix_names_its_measurement_like_the_table(self):
        """The blocks of two sections of one lamp differ in the name alone."""
        told = dict(tube_type="ECC82", lamp_id="L2", name="scan · 2")
        heads = [next(line for line in text.splitlines() if "Tube:" in line)
                 for text in (format_matrix(self.SAMPLE_POINTS, **told),
                              format_csv(self.SAMPLE_POINTS, **told))]
        assert heads == ["# Tube: ECC82  ID: L2  Name: scan · 2"] * 2
        unnamed = format_matrix(self.SAMPLE_POINTS, tube_type="ECC82", lamp_id="L2")
        assert "Name:" not in unnamed

    @pytest.mark.parametrize("of_a_file, says", [(True, SAID_DATE_OF_A_FILE), (False, SAID_DATE)])
    def test_both_say_whose_day_it_is(self, of_a_file, says):
        """That of a file is not the day the tube was measured."""
        for text in (format_matrix, format_csv):
            told = text(self.SAMPLE_POINTS, timestamp="2026-03-05T10:20:30", of_a_file=of_a_file)
            assert f"# {says}: 2026-03-05T10:20:30\n" in told, text.__name__

    def test_matrix_correct_values(self):
        """Matrix cells should contain correct Ia values."""
        csv = format_matrix(self.SAMPLE_POINTS, separator=";",
                            parameter=MATRIX_IA)
        lines = csv.strip().split("\n")
        uas = [_figure(v) for v in
               next(l for l in lines if l.startswith("Ua:")).split(";")[1:]]
        cell = {}
        for line in lines:
            if line.startswith("Ug1="):
                head, *values = line.split(";")
                for ua, value in zip(uas, values):
                    cell[(_figure(head[len("Ug1="):]), ua)] = _figure(value)
        # a row per Ug1, a column per Ua
        assert cell[(-1.0, 200.0)] == 12.0
        assert cell[(-1.0, 100.0)] == 5.0
        assert cell[(-2.0, 100.0)] == 3.0
        assert cell[(-2.0, 200.0)] == 8.0

    def test_matrix_empty_points(self):
        """Empty points should return empty string."""
        csv = format_matrix([], parameter=MATRIX_IA)
        assert csv == ""

    # the point at 200 V and -1 V: 12 mA, 2 mA of screen current, 2.4 W
    @pytest.mark.parametrize("quantity, told, unit", [
        ("Ia", "12.000", "mA"), ("Ig2", "2.000", "mA"), ("Pa", "2.400", "W")])
    def test_each_quantity_has_its_figures_and_its_unit(self, quantity, told, unit):
        csv = format_matrix(self.SAMPLE_POINTS, separator=";", parameter=quantity)
        assert f"# {quantity} ({unit})" in csv
        row = [line for line in csv.splitlines() if line.startswith("Ug1=-1")][0]
        assert row.split(";")[2] == told.replace(".", ","), row

    def test_those_are_all_the_quantities_there_are(self):
        assert MATRIX_QUANTITIES == ("Ia", "Ig2", "Pa")

    def test_another_is_an_error_and_not_a_matrix_without_figures(self):
        with pytest.raises(KeyError):
            format_matrix(self.SAMPLE_POINTS, parameter="ia")

    def test_multi_csv(self):
        """Multi-measurement CSV should have Series column."""
        entries = [
            {"lamp_type": "6P14P", "lamp_id": "L1", "name": "Test1",
             "points": self.SAMPLE_POINTS[:2]},
            {"lamp_type": "6P14P", "lamp_id": "L2", "name": "Test2",
             "points": self.SAMPLE_POINTS[2:]},
        ]
        csv = format_multi_csv(entries, separator=";")
        assert "Series;Lamp_Type;Lamp_ID;Mfg" in csv
        assert "Test1" in csv
        assert "Test2" in csv

    def test_mfg_date_in_flat_header(self):
        """mfg_date kwarg should add a Manufactured comment line."""
        csv = format_csv(self.SAMPLE_POINTS, tube_type="6P14P", lamp_id="L1",
                         mfg_date="1972-05", separator=";")
        assert "# Manufactured: 1972-05" in csv

    def test_mfg_date_omitted_no_header_line(self):
        """No mfg_date -> no Manufactured comment, no blank line."""
        csv = format_csv(self.SAMPLE_POINTS, tube_type="6P14P", lamp_id="L1",
                         separator=";")
        assert "Manufactured" not in csv

    def test_mfg_date_in_matrix_header(self):
        csv = format_matrix(self.SAMPLE_POINTS, tube_type="6P14P", lamp_id="L1",
                            mfg_date="1965-11", separator=";")
        assert "# Manufactured: 1965-11" in csv

    def test_multi_csv_mfg_column_always_present(self):
        """Mfg column appears in multi-CSV header regardless of data presence."""
        entries = [
            {"lamp_type": "T1", "lamp_id": "L1", "name": "A",
             "points": self.SAMPLE_POINTS[:1]},
            {"lamp_type": "T1", "lamp_id": "L2", "name": "B",
             "mfg_date": "1980-03", "points": self.SAMPLE_POINTS[1:2]},
        ]
        csv = format_multi_csv(entries, separator=";")
        lines = csv.strip().split("\n")
        header = next(l for l in lines if l.startswith("Series"))
        assert "Mfg" in header.split(";")

    def test_multi_csv_mfg_value_from_entry_root(self):
        entries = [
            {"lamp_type": "T1", "lamp_id": "L1", "name": "A",
             "mfg_date": "1972-05", "points": self.SAMPLE_POINTS[:1]},
        ]
        csv = format_multi_csv(entries, separator=";")
        data_rows = [l for l in csv.strip().split("\n")
                     if not l.startswith("#") and not l.startswith("Series")]
        assert any("1972-05" in r for r in data_rows)

    def test_multi_csv_mfg_value_from_entry_data(self):
        """Should also pick mfg_date from entry['data'] (compare flow)."""
        entries = [
            {"lamp_type": "T1", "lamp_id": "L1", "name": "A",
             "data": {"mfg_date": "1968-09"},
             "points": self.SAMPLE_POINTS[:1]},
        ]
        csv = format_multi_csv(entries, separator=";")
        assert "1968-09" in csv

    def test_multi_csv_empty_mfg_cell(self):
        """Entry without mfg_date should produce empty Mfg cell (not crash)."""
        entries = [
            {"lamp_type": "T1", "lamp_id": "L1", "name": "A",
             "points": self.SAMPLE_POINTS[:1]},
        ]
        csv = format_multi_csv(entries, separator=";")
        data_rows = [l for l in csv.strip().split("\n")
                     if not l.startswith("#") and not l.startswith("Series")]
        # Series;Lamp_Type;Lamp_ID;Mfg;... — Mfg cell is the 4th, empty between ;;
        assert any(";;" in r for r in data_rows)

    def test_multi_csv_row_count(self):
        """Total data rows should equal sum of all points."""
        entries = [
            {"lamp_type": "A", "lamp_id": "1", "name": "M1",
             "points": self.SAMPLE_POINTS[:2]},
            {"lamp_type": "A", "lamp_id": "2", "name": "M2",
             "points": self.SAMPLE_POINTS[2:]},
        ]
        csv = format_multi_csv(entries, separator=";")
        lines = [l for l in csv.strip().split("\n")
                 if not l.startswith("#")]
        assert len(lines) == 1 + 4  # header + 4 data rows

    def test_write_csv_file(self, tmp_path):
        """write_csv should create a file with correct content."""
        content = "header\ndata\n"
        path = str(tmp_path / "out.csv")
        for separator, mark in ((",", ""), ("\t", ""), (";", chr(0xFEFF))):
            write_csv(path, content, separator)
            with open(path, encoding="utf-8", newline="") as f:
                assert f.read() == mark + content


class TestATubeWithoutAScreen:
    """No column of a screen, whichever file is written."""

    POINTS = [{"ua": ua, "ug1": ug1, "ia": ia, "uh": 6.3, "ih": 0.3}
              for ug1, ias in ((-1.0, (5.0, 12.0)), (-2.0, (3.0, 8.0)))
              for ua, ia in zip((100.0, 200.0), ias)]
    COLUMNS = ["Ua", "Ug1", "Ia", "Uh", "Ih", "Pa"]

    @staticmethod
    def _header(text):
        return next(line for line in text.splitlines()
                    if not line.startswith("#")).split(";")

    def test_of_one_measurement(self):
        assert self._header(format_csv(self.POINTS, separator=";",
                                       is_triode=True)) == self.COLUMNS

    def test_of_several(self):
        entry = {"lamp_type": "ECC83", "lamp_id": "L1", "name": "T",
                 "points": self.POINTS}
        assert self._header(format_multi_csv([entry], separator=";", is_triode=True)) == [
            "Series", "Lamp_Type", "Lamp_ID", "Mfg", *self.COLUMNS]

    def test_of_a_matrix(self):
        text = format_matrix(self.POINTS, separator=";", mode=TOPOLOGY_TRIODE)
        assert "Ug2" not in text
        assert "Ug1=-1,00;5,000;12,000" in text.splitlines()


@pytest.mark.parametrize("separator", [";", ",", "\t"], ids=["semicolon", "comma", "tab"])
def test_the_columns_stand_between_the_separator_asked_for(separator):
    text = format_csv(TestCsvExport.SAMPLE_POINTS, separator=separator)
    header = next(line for line in text.splitlines() if not line.startswith("#"))
    assert header.split(separator) == ["Ua", "Ug1", "Ug2", "Ia", "Ig2", "Uh", "Ih",
                                       "Pa", "Pg2", "Ik"]


# three points of an EL84 curve at its screen voltage
_CURVE = [{"ua": 150.0 + 50.0 * i, "ug1": -8.0, "ug2": 250.0, "ia": 36.0 + 6.0 * i,
           "ig2": 4.0, "uh": 6.3, "ih": 0.76} for i in range(3)]


@pytest.mark.parametrize("separator", [";", ",", "\t"], ids=["semicolon", "comma", "tab"])
class TestAReadingThereIsNot:
    """It was written as a nought: in the table it read as a current that was
    measured, and the import of the program brought it back as one."""

    POINTS = [{"ua": 100.0, "ug1": -8.0, "ug2": 250.0, "ia": 12.5}, _CURVE[0]]

    def _texts(self, separator):
        one = {"lamp_type": "EL84", "lamp_id": "L1", "name": "run", "mfg_date": "1971-02"}
        return (format_csv(self.POINTS, separator=separator),
                format_multi_csv([{**one, "points": self.POINTS}], separator=separator))

    def test_is_an_empty_cell(self, separator):
        for text in self._texts(separator):
            header, first, second = (split_fields(line, separator)
                                     for line in skip_comment_lines(text.splitlines()))
            assert {title for title, cell in zip(header, first) if not cell} == {
                "Ig2", "Uh", "Ih", "Pg2", "Ik"}
            assert all(second)

    def test_comes_back_as_none(self, separator):
        for text in self._texts(separator):
            header = split_fields(skip_comment_lines(text.splitlines())[0], separator)
            assert parse_csv(text, detect_columns(header), separator) == self.POINTS

    def test_makes_no_cell_of_a_matrix(self, separator):
        text = format_matrix(self.POINTS, separator=separator, parameter=MATRIX_IG2)
        (row,) = [line.split(separator)[1:] for line in text.splitlines() if line.startswith("Ug1=")]
        assert [bool(cell) for cell in row] == [False, True]


class TestTheMultiMeasurementCsvComesBack:
    """A name or an ID that holds the separator -- or a quote -- is written
    in quotes, and the import of the program reads it back as one field:
    the readings stay in their columns."""

    @pytest.mark.parametrize("separator", [";", ",", "\t"],
                             ids=["semicolon", "comma", "tab"])
    def test_a_name_that_begins_as_a_comment(self, separator):
        """Of three written two came back, without a word."""
        names = ["#2 after 10 h", "", "the third"]
        text = format_multi_csv([{
            "lamp_type": "EL84", "lamp_id": f"L{number}", "name": name, "points": _CURVE}
            for number, name in enumerate(names, start=1)], separator=separator)
        back = own_measurements(comments_as_written(text), separator)
        assert [one.name for one in back] == ["#2 after 10 h", "#2", "the third"]
        assert [len(one.lines) for one in back] == [len(_CURVE) + 1] * 3      # (with the header)

    def test_a_name_with_a_space_at_its_end_keeps_its_date(self):
        entries = [{"lamp_type": "EL84", "lamp_id": "L1 ", "name": name, "timestamp": f"2026-12-0{day}T10:00:00",
                    "points": _CURVE} for day, name in ((1, "after 10 h "), (2, "after 10 h"))]
        back = own_measurements(comments_as_written(format_multi_csv(entries)), ";")
        assert [(one.name, one.lamp_id, one.taken[:10]) for one in back] == [
            ("after 10 h", "L1", "2026-12-01"), ("after 10 h", "L1", "2026-12-02")]

    @pytest.mark.parametrize("separator", [";", ",", "\t"],
                             ids=["semicolon", "comma", "tab"])
    def test_and_whose_last_cells_are_empty(self, separator):
        """A file of another tester gives no heater current: the blanks behind
        the last figure were taken for those a spreadsheet adds to a comment."""
        points = [{key: p[key] for key in ("ua", "ug1", "ug2", "ia")} for p in _CURVE]
        text = format_multi_csv([{"lamp_type": "EL84", "lamp_id": "L1", "name": "#2", "points": points}],
                                separator=separator)
        assert text.rstrip("\n").endswith(separator)
        (one,) = own_measurements(comments_as_written(text), separator)
        assert one.name == "#2" and len(one.lines) == len(points) + 1

    @pytest.mark.parametrize("separator", [";", ",", "\t"],
                             ids=["semicolon", "comma", "tab"])
    def test_a_name_with_the_separator_in_it(self, separator):
        name, lamp_id = f'EL84{separator} "run" 2', f"L{separator}1"
        text = format_multi_csv([{
            "lamp_type": "EL84", "lamp_id": lamp_id, "name": name,
            "timestamp": "2026-12-01T10:00:00", "points": _CURVE}],
            separator=separator)
        lines = skip_comment_lines(text.splitlines())
        header = split_fields(lines[0], separator)
        assert split_fields(lines[1], separator)[:3] == [name, "EL84", lamp_id]
        back = parse_csv(text, detect_columns(header), separator)
        keys = ("ua", "ug1", "ug2", "ia", "ig2", "uh", "ih")
        assert [tuple(point[key] for key in keys) for point in back] == [
            tuple(point[key] for key in keys) for point in _CURVE]
