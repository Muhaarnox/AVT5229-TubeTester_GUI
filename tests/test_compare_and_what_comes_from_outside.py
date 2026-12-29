"""Compare and the files that come into it from outside or go out of it.

A file that is no measurement added an empty row, or said nothing; a null some
converters write for what they do not have broke the table until it was read
again. "Reload" took every tick away, and the colours with them. A long name
pushed the window past the edge of the screen. And a disk that was full stopped
the saving of the ticked measurements halfway, without a word.
"""
from __future__ import annotations

import errno
import json
from pathlib import Path
from typing import Dict, Iterator, List

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QFileDialog

import app.compare_exports as compare_exports
from app import compare_files
from app.compare_tab import CompareTab
from app.compare_table import _COL_COLOR, _COL_SHOW
from app.export_manager import CsvOptionsDialog, refusal_text, safe_stem
from app.report_options_dialog import ReportOptions
from app.report_sections import SECTION_DISTORTION
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.constants import TOPOLOGY_TRIODE
from lm19.io_utils import write_json
from lm19.tube_sim import load_model
from tests._tubes_to_match import button_of, press

_EL84 = load_model("EL84")


def _record(lamp: str, day: int = 1, **more: object) -> Dict:
    """A measurement of an EL84 as its file holds it."""
    points = [{"ua": ua, "ug1": ug1, "ug2": 250.0, "ia": round(_EL84.ia(ua, ug1, 250.0), 3),
               "ig2": round(_EL84.ig2(ua, ug1, 250.0), 3)}
              for ug1 in (-10.0, -7.0) for ua in (50.0, 150.0, 250.0)]
    return {"tube_type": "EL84", "lamp_id": lamp, "name": f"scan of {lamp}",
            "timestamp": f"2026-05-{day:02d}T10:00:00", "points": points, **more}


@pytest.fixture
def tab(stores: Path, told: List[tuple]) -> Iterator[CompareTab]:
    folder = stores / "measurements" / "EL84"
    folder.mkdir(parents=True)
    for day, lamp in enumerate("abc", start=1):
        write_json(folder / f"{lamp}.json", _record(lamp, day))
    tab = CompareTab()
    press(tab, "compare.Reload_measurements")
    yield tab
    tab.close()


def _ticked(tab: CompareTab) -> List[str]:
    return [entry["lamp_id"] for entry in tab.rows.ticked()]


def _row(tab: CompareTab, lamp: str) -> int:
    return [entry["lamp_id"] for entry in tab.rows._rendered].index(lamp)


def _tick(tab: CompareTab, *lamps: str) -> None:
    for lamp in lamps:
        tab.table.item(_row(tab, lamp), _COL_SHOW).setCheckState(Qt.CheckState.Checked)


class TestAFileFromOutside:

    def _load(self, tab: CompareTab, monkeypatch: pytest.MonkeyPatch, path: Path, text: str) -> None:
        path.write_text(text, encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(path), ""))
        press(tab, "compare.Load_external")

    @pytest.mark.parametrize("text, key, said", [
        ("[1, 2]", "File_item_not_a_record", {"item": 1}), ("[]", "File_not_a_record", {}),
        ("{}", "File_without_points", {}), ('{"points": null}', "File_without_points", {}),
        ('{"points": 5}', "File_points_not_a_list", {}),
        ('{"points": [], "scan": 4}', "File_part_not_a_record", {"name": "scan"}),
        ('{"points": [{"ua": 100, "ug1": -8, "ia": "x"}]}', "File_point_not_a_number",
         {"point": 0, "name": "ia", "value": "'x'"}),
        ('{"points": [', "File_not_json", {"line": 1, "column": 13})])
    def test_of_no_measurement_is_refused_with_a_reason(
            self, tab: CompareTab, told: List[tuple], tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch, text: str, key: str, said: Dict) -> None:
        self._load(tab, monkeypatch, tmp_path / "x.json", text)
        assert len(tab.rows.entries) == tab.table.rowCount() == 3
        assert told == [("warning", t("msg.Failed_to_load", error=t(f"msg.{key}", **said)))]

    def test_what_no_reader_foresaw_is_not_quoted(self) -> None:
        assert refusal_text(KeyError("ua")) == t("msg.File_not_understood")

    @pytest.mark.parametrize("parts", [
        {"scan": None}, {"srk": None}, {"zone": None}, {"conditions": None},
        {"scan": {"uh": None, "ih": None, "ug2_mode": None, "an": None,
                  "ua": None, "ug1": {"start": None, "stop": None, "step": None}}},
        {"srk": {"s": None, "r": None, "k": None}}, {"zone": {"ua_min": None}}], ids=str)
    def test_with_nulls_in_its_parts_is_a_row_like_any_other(
            self, tab: CompareTab, told: List[tuple], tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch, parts: Dict) -> None:
        self._load(tab, monkeypatch, tmp_path / "x.json", json.dumps(_record("x", 9, **parts)))
        assert told == [] and tab.table.rowCount() == 4
        header = tab.table.horizontalHeader()
        for column in range(tab.table.columnCount()):
            header.sectionClicked.emit(column)
            assert sorted(entry["lamp_id"] for entry in tab.rows._rendered) == list("abcx")
        for lamp in "axb":
            tab.table.selectRow(_row(tab, lamp))
            assert tab.details.lamp.text() == f"EL84 / {lamp}"
            assert tab.details.name.text() == f"scan of {lamp}" and tab.details.points.text() == "6"
            assert "None" not in tab.details.srk.text() + tab.details.heater.text() + tab.details.zone.text()

    def test_is_drawn_at_once_and_loaded_again_stays_as_it_was_left(
            self, tab: CompareTab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self._load(tab, monkeypatch, tmp_path / "x.json", json.dumps(_record("x")))
        assert _ticked(tab) == [entry["lamp_id"] for entry in tab.curves.drawn] == ["x"]
        tab.table.item(_row(tab, "x"), _COL_SHOW).setCheckState(Qt.CheckState.Unchecked)
        self._load(tab, monkeypatch, tmp_path / "x.json", json.dumps(_record("x", name="again")))
        assert _ticked(tab) == [] and tab.table.rowCount() == 4


class TestReload:

    def test_leaves_the_ticks_and_the_colours(self, tab: CompareTab, stores: Path) -> None:
        folder = stores / "measurements" / "EL84"
        _tick(tab, "a", "c")
        colour = QColor(1, 2, 3).name()
        tab.table.item(_row(tab, "c"), _COL_COLOR).setText(colour)
        tab.table.item(_row(tab, "c"), _COL_COLOR).setBackground(QBrush(QColor(colour)))
        # another reading of one of them, and one measurement more
        write_json(folder / "c.json", _record("c", 3, name="cleaned"))
        write_json(folder / "d.json", _record("d", 4))
        press(tab, "compare.Reload_measurements")
        assert tab.table.rowCount() == 4 and sorted(_ticked(tab)) == ["a", "c"]
        assert tab.table.item(_row(tab, "c"), _COL_COLOR).text() == colour
        assert sorted(entry["name"] for entry in tab.curves.drawn) == ["cleaned", "scan of a"]

    def test_a_measurement_gone_from_the_store_leaves_the_plot(
            self, tab: CompareTab, monkeypatch: pytest.MonkeyPatch) -> None:
        _tick(tab, "a", "c")
        entries = [entry for entry in compare_files.list_measurement_entries() if entry["lamp_id"] != "c"]
        monkeypatch.setattr(compare_files, "list_measurement_entries", lambda: entries)
        press(tab, "compare.Reload_measurements")
        assert _ticked(tab) == [entry["lamp_id"] for entry in tab.curves.drawn] == ["a"]


class TestSavingTheTickedMeasurements:

    @pytest.mark.parametrize("fails", [set(), {1}, {0, 1, 2}], ids=["none", "one", "all"])
    def test_says_how_many_and_why_not_the_rest(
            self, tab: CompareTab, told: List[tuple], tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch, fails: set) -> None:
        turn = iter(range(3))

        def write(path: Path, record: Dict) -> None:
            if next(turn) in fails:
                raise OSError(errno.ENOSPC, "No space left on device", str(path))
            write_json(path, record)

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(tmp_path))
        monkeypatch.setattr(compare_files, "write_json", write)
        _tick(tab, "a", "b", "c")
        press(tab, "compare.Save_selected")
        written = 3 - len(fails)
        assert len(list(tmp_path.glob("*.json"))) == written
        ((kind, text),) = told
        assert kind == {0: "information", 1: "warning", 3: "critical"}[len(fails)]
        assert text.count(t("msg.File_no_room")) == len(fails)
        assert (t("msg.Saved_measurements", count=written) in text) is bool(written)


class TestAnExportOfSeveral:

    @pytest.fixture
    def each_apart(self, tab: CompareTab, monkeypatch: pytest.MonkeyPatch) -> CompareTab:
        """Two ticked, and every dialog answered: a file each."""
        def separately(dialog: CsvOptionsDialog) -> int:
            dialog.rb_separate.click()
            return CsvOptionsDialog.DialogCode.Accepted

        monkeypatch.setattr(CsvOptionsDialog, "exec", separately)
        monkeypatch.setattr(tab.exports, "_ask_multi_mode", lambda *_a, **_k: "separate")
        monkeypatch.setattr("app.report_options_dialog.ask_report_options", lambda _parent, available, *_a, **_k:
                            ReportOptions({part for part, lacks in available.items() if not lacks}, "en"))
        _tick(tab, "a", "b")
        return tab

    @pytest.mark.parametrize("export, end", [("csv", "csv"), ("pdf", "pdf")])
    @pytest.mark.parametrize("refused", [set(), {"b"}, {"a", "b"}], ids=["none", "one", "all"])
    def test_says_how_many_and_why_not_the_rest(
            self, each_apart: CompareTab, told: List[tuple], tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch, export: str, end: str, refused: set) -> None:
        """Into a folder that is not there it said "Saved 0 file(s)"."""
        folder = tmp_path / "out"
        folder.mkdir()
        # (a name taken by a folder is one no file can be written under)
        monkeypatch.setattr(compare_exports, "make_unique_path", lambda path: path)
        monkeypatch.setattr("app.exports.tables.make_unique_path", lambda path: path)
        for lamp in refused:
            (folder / f"EL84_{lamp}{'_scan of ' + lamp if end == 'csv' else ''}.{end}".replace(" ", "_")).mkdir()
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(folder))
        getattr(each_apart.exports, export)()
        assert len([path for path in folder.iterdir() if path.is_file()]) == 2 - len(refused)
        ((kind, text),) = told
        assert kind == {0: "information", 1: "warning", 2: "critical"}[len(refused)]
        assert text.count(t("msg.File_denied")) == len(refused)

    def test_a_file_of_its_own_has_the_srk_of_its_lamp(
            self, each_apart: CompareTab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        slopes = {"a": 11.25, "b": 9.75}
        for entry in each_apart.rows.ticked():
            entry["data"]["srk"] = {"s": slopes[entry["lamp_id"]]}
        folder = tmp_path / "out"
        folder.mkdir()
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(folder))
        each_apart.exports.csv()
        said = {lamp: (folder / f"EL84_{lamp}_scan_of_{lamp}.csv").read_text(encoding="utf-8-sig") for lamp in slopes}
        assert {lamp: [value for value in slopes.values() if f"S: {value:.2f} mA/V" in text]
                for lamp, text in said.items()} == {lamp: [value] for lamp, value in slopes.items()}

    def test_a_triode_beside_a_pentode_has_no_columns_of_a_screen(
            self, each_apart: CompareTab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        one, other = each_apart.rows.ticked()
        one["data"]["scan"] = {"ug2_mode": TOPOLOGY_TRIODE}
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(tmp_path))
        each_apart.exports.csv()
        heads = {lamp: next(line for line in (tmp_path / f"EL84_{lamp}_scan_of_{lamp}.csv").read_text(
            encoding="utf-8-sig").splitlines() if not line.startswith("#")) for lamp in "ab"}
        assert ["Ug2" in heads[entry["lamp_id"]] for entry in (one, other)] == [False, True]

    @pytest.mark.parametrize("ticked", ["a", "ab"])
    def test_a_report_does_not_send_for_a_working_line_there_is_none_of(
            self, tab: CompareTab, monkeypatch: pytest.MonkeyPatch, ticked: str) -> None:
        offered: Dict[str, str] = {}
        monkeypatch.setattr("app.report_options_dialog.ask_report_options",
                            lambda _parent, available, _config, **_more: offered.update(available))
        monkeypatch.setattr(tab.exports, "_get_app_config", AppConfig)
        monkeypatch.setattr(tab.exports, "_ask_multi_mode", lambda *_a, **_k: "separate")
        _tick(tab, *ticked)
        tab.exports.pdf()
        assert offered[SECTION_DISTORTION] == "report.Na_stage_elsewhere"
        assert t(offered[SECTION_DISTORTION]) != offered[SECTION_DISTORTION]

    def test_an_import_is_called_after_its_file_once(self) -> None:
        assert safe_stem("EL84", "EL84_L1", "", "EL84_L1") == "EL84_L1"
        assert safe_stem("EL84", "L1", "section2", "scan") == "EL84_L1_section2_scan"


class TestTheButtonOfTheMainPlot:

    def test_takes_the_rows_selected_and_says_so(self, tab: CompareTab) -> None:
        """It promised the ticked ones."""
        sent: List[List[str]] = []
        tab.show_on_main_plot.connect(lambda _points, labels, *_more: sent.append(list(labels.values())))
        _tick(tab, "a")
        tab.table.selectRow(_row(tab, "b"))
        press(tab, "compare.Show_on_main_plot")
        assert sent == [["scan of b"]]
        tip = button_of(tab, "compare.Show_on_main_plot").toolTip()
        assert "selected in the table" in tip and "not the ticked" in tip


class TestALongName:
    NAME = "TUNGSRAM_" * 8

    def test_does_not_push_the_window_wider(self, tab: CompareTab) -> None:
        tab.table.selectRow(_row(tab, "a"))
        before = tab.minimumSizeHint().width()
        tab.rows.entries[_row(tab, "b")].update(name=self.NAME, lamp_id=self.NAME)
        tab.table.selectRow(1)
        assert tab.details.name.text() == tab.details.name.toolTip() == self.NAME
        assert tab.minimumSizeHint().width() <= before
