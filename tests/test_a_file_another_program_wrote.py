"""What another program wrote is read as it is meant, or refused aloud.

A current written as text - ``"48.0"`` - went into the plots as it was, and
took the whole program down with it at the first tick in Compare, with the
tester left as it stood. A uTracer file taken over the screen or the heater
voltage was read for one over the grid: Ug1 of +150 to +250 V, without a word.
A CSV without a line of headings lost its first reading.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QPushButton

from app.compare_tab import CompareTab
from app.import_dialog import CsvImportDialog, ImportMetaDialog
from app.main_window import MainWindow
from i18n_setup import t
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.csv_import import detect_columns, names_the_columns, parse_csv
from lm19.measurements import MeasurementFileError, points_from_file, take_the_file
from lm19.utracer_import import UtdKindError, parse_utd, utd_to_lm19_points
from tests._main_window import trigger_menu_action
from tests._plots import curves_on
from tests.test_an_import_says_when_it_was_taken import SILENT

READINGS = ("ua", "ug1", "ug2", "ia", "ig2", "uh", "ih")


def _file(write: Callable[[object], object] = lambda value: value, **more: object) -> Dict:
    """A measurement of an EL84, its figures passed through ``write``."""
    points = [{key: write(value) for key, value in zip(READINGS, (
        ua, ug1, 250.0, 48.0 + ua / 10 + 4 * ug1, 5.5, 6.3, 0.76))}
        for ug1 in (-9.0, -7.0) for ua in (100.0, 200.0, 300.0)]
    return {"tube_type": "EL84", "lamp_id": "L1", "name": "ext", "timestamp": "2026-01-02T03:04:05",
            "points": points, "scan": {"ug2_mode": TOPOLOGY_PENTODE}, **more}


class TestAFigureWrittenAsText:

    @pytest.fixture
    def tab(self, told: List[tuple]) -> CompareTab:
        return CompareTab()

    @staticmethod
    def _load(tab: CompareTab, path: Path, data: object, monkeypatch: pytest.MonkeyPatch) -> None:
        """By the button of Compare."""
        path.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(path), ""))
        (button,) = [button for button in tab.findChildren(QPushButton)
                     if button.text() == t("compare.Load_external")]
        button.click()

    @pytest.mark.parametrize("write", [str, lambda value: f" {value:g} "], ids=["text", "with blanks"])
    def test_is_drawn_as_the_number_it_is(self, tab: CompareTab, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch, write: Callable) -> None:
        srk = {"s": write(11.3), "r": write(38.0), "k": write(430.0)}
        self._load(tab, tmp_path / "ext.json", _file(write, srk=srk), monkeypatch)
        (entry,) = tab.rows.entries
        assert entry["points"] == _file()["points"]
        assert entry["data"]["srk"] == {"s": 11.3, "r": 38.0, "k": 430.0}
        tab.table.item(0, 0).setCheckState(Qt.CheckState.Checked)       # the program went down here
        curves = curves_on(tab.curves.plot)
        assert [len(curve.y) for curve in curves] == [3, 3]
        assert all(curve.y.dtype.kind in "fi" for curve in curves)

    @pytest.mark.parametrize("key, text", [("ia", "n/a"), ("ug1", ""), ("ig2", [5.5]), ("uh", True)])
    def test_what_is_no_number_is_named_and_the_file_is_not_taken(
            self, tab: CompareTab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
            told: List[tuple], key: str, text: object) -> None:
        data = _file()
        data["points"][3][key] = text
        self._load(tab, tmp_path / "ext.json", data, monkeypatch)
        (kind, said), = told
        assert kind == "warning" and f"point 3: {key} is {text!r}" in said
        assert tab.rows.entries == []

    def test_a_reading_that_is_none_is_no_reading(self) -> None:
        """Some write a "not a number" where others write a null."""
        data = _file()
        data["points"][0]["ig2"] = float("nan")
        assert "ig2" not in points_from_file(data["points"])[0]
        data["points"][0]["ia"] = float("nan")
        with pytest.raises(MeasurementFileError):
            points_from_file(data["points"])

    @pytest.mark.parametrize("name", ["scan", "zone", "_zone", "srk", "conditions"])
    def test_the_other_parts_of_the_file(self, name: str) -> None:
        """A null in the place of one, or a word, was an error at the first
        look into the record."""
        data = _file(**{name: None})
        take_the_file(data)
        assert name not in data
        with pytest.raises(MeasurementFileError, match=name):
            take_the_file(_file(**{name: "none"}))

    def test_a_label_that_is_no_text(self, stores: Path) -> None:
        """A cell of the table takes neither a null nor a number."""
        folder = stores / "measurements" / "EL84"
        folder.mkdir(parents=True)
        (folder / "x.json").write_text(json.dumps(
            _file(lamp_id=7, name=None, timestamp=None, mfg_date=None)), encoding="utf-8")
        tab = CompareTab()
        tab.files.reload()
        (entry,) = tab.rows.entries
        assert {entry[key] for key in ("name", "timestamp", "mfg_date")} == {""} and entry["lamp_id"] == "7"
        assert tab.table.rowCount() == 1


# ── the kinds of a uTracer measurement ──
OVER_THE_ANODE = "Va (V) Ia (mA) \n Vg = -8 V  Vg = -4 V\n100 2.0 9.5\n200 12.0 33.2\n250 24.9 48.0\n"
OVER_THE_GRID = "Vg (V) Ia (mA) \n Va = 150 V  Va = 250 V\n-8 2.0 24.9\n-6 5.5 38.0\n-4 9.5 48.0\n"
OTHER_KINDS = {
    "screens stepped": ("Va (V) Ia (mA) Is (mA) \n Vs = 150 V  Vs = 150 V  Vs = 250 V  Vs = 250 V\n"
                        "50 12.1 3.0 25.5 7.1\n100 14.0 2.0 30.2 5.0\n", ("Va", "Vs")),
    "over the screen": ("Vs (V) Ia (mA) \n Vg = -10 V  Vg = -5 V\n50 0.1 5.5\n100 2.0 18.2\n", ("Vs", "Vg")),
    "over the heater": ("Vh (V) Ia (mA) \n Vg = -10 V  Vg = -5 V\n4.0 3.1 9.5\n6.3 14.9 48.0\n", ("Vh", "Vg")),
    "heater and anode": ("Vh (V) Ia (mA) \n Va = 100 V  Va = 250 V\n4.0 3.1 9.5\n6.3 14.9 48.0\n", ("Vh", "Va")),
}


class TestAMeasurementOfTheUTracer:

    @pytest.fixture
    def take_in(self, window: MainWindow, told: List[tuple], written: Callable,
                monkeypatch: pytest.MonkeyPatch) -> Callable[[str], List[Dict]]:
        """Imports a text by the item of the menu; what stands in Compare."""
        monkeypatch.setattr(ImportMetaDialog, "exec", lambda _dialog: ImportMetaDialog.DialogCode.Accepted)

        def take_in(text: str) -> List[Dict]:
            path = written(text, ".utd")
            monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (path, ""))
            assert trigger_menu_action(window.menuBar(), t("menu.Import_uTracer"))
            return window.compare_tab.rows.entries
        return take_in

    @pytest.mark.parametrize("kind", OTHER_KINDS)
    def test_of_another_kind_is_refused_with_what_it_is(
            self, take_in: Callable, told: List[tuple], stores: Path, kind: str) -> None:
        text, (running, stepped) = OTHER_KINDS[kind]
        assert take_in(text) == []
        assert list((stores / "measurements").rglob("*.json")) == []
        assert told == [("warning", t("msg.Import_utd_other_kind", running=running, stepped=stepped))]

    @pytest.mark.parametrize("text", [OVER_THE_ANODE, OVER_THE_GRID], ids=["over Va", "over Vg"])
    def test_over_the_anode_and_the_grid_is_taken(self, take_in: Callable, told: List[tuple],
                                                  text: str) -> None:
        (entry,) = take_in(text)
        points = entry["points"]
        assert len(points) == 6 and told == []
        assert {point["ug1"] for point in points} <= {-8.0, -6.0, -4.0}
        assert {point["ua"] for point in points} <= {100.0, 150.0, 200.0, 250.0}
        assert next(point["ia"] for point in points if (point["ua"], point["ug1"]) == (250.0, -4.0)) == 48.0

    def test_a_screen_on_the_anode_is_told_by_the_file(self, take_in: Callable) -> None:
        """"Va=Vs": the voltage of the dialog is of no use then."""
        (entry,) = take_in(OVER_THE_ANODE.replace("Va (V)", "Va=Vs (V)"))
        assert all(point["ug2"] == point["ua"] for point in entry["points"])
        assert entry["data"]["scan"]["ug2_mode"] == TOPOLOGY_TRIODE_CONNECTED

    def test_a_line_that_holds_no_numbers_is_counted(
            self, take_in: Callable, told: List[tuple]) -> None:
        (entry,) = take_in(OVER_THE_ANODE.replace("200 12.0 33.2", "200 --- 33.2") + "300 1.0\n")
        assert len(entry["points"]) == 4
        assert told == [("warning", t("msg.Import_rows_skipped", count=2))]

    @pytest.mark.parametrize("header, step", [("Is (mA) x", " Vg = -8 V"), ("Va (V)", " Rk = 100 V"), ("Va", "")])
    def test_what_names_no_voltages_is_no_measurement(self, written: Callable, header: str, step: str) -> None:
        with pytest.raises(ValueError):
            parse_utd(written(f"{header}\n{step}\n100 1.0\n200 2.0\n", ".utd"))

    def test_the_kind_says_both_voltages(self, written: Callable) -> None:
        with pytest.raises(UtdKindError) as said:
            parse_utd(written(OTHER_KINDS["over the heater"][0], ".utd"))
        assert (said.value.running, said.value.stepped) == ("Vh", "Vg")

    def test_the_two_ways_of_one_measurement_agree(self, written: Callable) -> None:
        """The curves over the anode and those over the grid meet in the
        points they share."""
        anode, grid = ({(point["ua"], point["ug1"]): point["ia"] for point in utd_to_lm19_points(
            parse_utd(written(text, ".utd")))} for text in (OVER_THE_ANODE, OVER_THE_GRID))
        shared = set(anode) & set(grid)
        assert shared == {(250.0, -8.0), (250.0, -4.0)}
        assert all(anode[at] == grid[at] for at in shared)


class TestACsvWithoutHeadings:

    ROWS = "100;-8;12.0\n200;-8;24.9\n250;-8;30.1\n"
    MAPPING = {0: "ua", 1: "ug1", 2: "ia"}

    def test_keeps_its_first_reading(self) -> None:
        wanted = [(100.0, 12.0), (200.0, 24.9), (250.0, 30.1)]
        for text in (self.ROWS, "Ua;Ug1;Ia\n" + self.ROWS, "# a remark\n" + self.ROWS):
            points = parse_csv(text, self.MAPPING, ";")
            assert [(point["ua"], point["ia"]) for point in points] == wanted

    def test_from_the_menu_to_the_file(self, window: MainWindow, told: List[tuple],
                                       written: Callable, stores: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
        def choose(dialog: CsvImportDialog) -> int:
            """The columns have no names to go by: the user picks them."""
            for combo, name in zip(dialog._mapping_combos, ("ua", "ug1", "ia")):
                combo.setCurrentIndex(combo.findData(name))
            return CsvImportDialog.DialogCode.Accepted
        monkeypatch.setattr(CsvImportDialog, "exec", choose)
        monkeypatch.setattr(ImportMetaDialog, "exec", lambda _dialog: ImportMetaDialog.DialogCode.Accepted)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (written(self.ROWS, ".csv"), ""))
        assert trigger_menu_action(window.menuBar(), t("menu.Import_CSV"))
        (path,) = (stores / "measurements").rglob("*.json")
        assert [point["ia"] for point in json.loads(path.read_text(encoding="utf-8"))["points"]] == [
            12.0, 24.9, 30.1]
        assert told == []

    @pytest.mark.parametrize("fields, read, headings", [
        (["Ua", "Ug1", "Ia"], None, True), (["100", "-8", "12"], None, False),
        (["Ua", "-8 V", "12,5"], None, False),
        # a number in a column nobody reads is part of a heading
        (["1", "Ua", "Ia"], [1, 2], True), (["1", "Ua", "Ia"], [0], False)])
    def test_a_line_of_headings_has_no_number(self, fields, read, headings) -> None:
        assert names_the_columns(fields, read) is headings

    def test_a_cell_that_is_nan_is_no_reading(self) -> None:
        """... and an infinity is no reading either: the file was then refused
        by the program that had written it."""
        text = "Ua;Ug1;Ug2;Ia\n100;-8;nan;12.0\n200;-8;250;inf\n250;-8;NaN;30.1\n"
        stats: Dict[str, Any] = {}
        points = parse_csv(text, detect_columns(["Ua", "Ug1", "Ug2", "Ia"]), ";", stats=stats)
        assert [("ug2" in point, point["ua"]) for point in points] == [(False, 100.0), (False, 250.0)]
        assert stats["skipped_rows"] == 1 and points_from_file(points) == points


class TestWhatWasLeftOutIsSaid:
    """Every import counts the lines it could not use, and the window says so."""

    # what stands at the end of the file, and how many lines of it that is
    BROKEN: Dict[str, Tuple[str, int]] = {
        "menu.Import_uTracer": ("300 1.0\n", 1),
        "menu.Import_CSV": ("250;-8;---\n", 1),
        "menu.Import_CurveTraceData": ("15.00 0.025 cut off\nnonsense\n", 2),
        "menu.Import_eTracer": ("7,1.0,2.0,nan\n7,0.1,0.2,nan\n", 2),
    }

    @pytest.mark.parametrize("item", SILENT)
    def test_by_every_import(self, window: MainWindow, told: List[tuple], written: Callable,
                             monkeypatch: pytest.MonkeyPatch, item: str) -> None:
        (ending, text), (broken, count) = SILENT[item], self.BROKEN[item]
        for dialog in (CsvImportDialog, ImportMetaDialog):
            monkeypatch.setattr(dialog, "exec", lambda _dialog: ImportMetaDialog.DialogCode.Accepted)
        path = written(text + broken, ending)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (path, ""))
        assert trigger_menu_action(window.menuBar(), t(item))
        assert told == [("warning", t("msg.Import_rows_skipped", count=count))]
        assert len(window.compare_tab.rows.entries) == 1
