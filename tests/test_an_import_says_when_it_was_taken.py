"""An imported measurement is dated by its file, and is a file of the program.

It was dated by the day it was imported: a curve taken five years ago stood in
a match as the latest of its lamp. The date is the one the file names or, where
it names none, the date the file has on the disk - and the record says which;
the day it came in is kept beside it.

The table of Compare did not know which file of the store the import went into:
what was done to the measurement there - the points of an empty screen cleaned
away - came back at the next reading of the store.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox

from app.compare_report import build_comparison_fragments, compared_measurement
from app.compare_tab import CompareTab
from app.exports.tables import CsvOptionsDialog, export_csv, export_csv_multi
from app.import_dialog import CsvImportDialog, ImportMetaDialog
from app.main_window import MainWindow
from app.match_certificate import _measurements_table
from app.report import build_report_lines
from i18n_setup import t, translator_for
from lm19.constants import TOPOLOGY_PENTODE
from lm19.csv_export import format_csv
from lm19.import_helpers import (
    IMPORTED_AT_KEY, date_in_columns, date_in_comments, moment_of, when_taken,
)
from lm19.io_utils import write_json
from lm19.label_formats import when_text
from lm19.measurements import (
    TIMESTAMP_OF_THE_FILE, TIMESTAMP_OF_THE_MEASUREMENT, TIMESTAMP_SOURCE_KEY, dated_by_its_file)
from tests._main_window import trigger_menu_action
from tests._tubes_to_match import press
from tests.test_curvetracedata_import import SAMPLE_DAT
from tests.test_etracer_import import TRIODE_CSV

EN = translator_for("en")
# the file was last written then, five years before it was imported
WRITTEN = dt.datetime(2021, 5, 4, 12, 30, 15)
CURVES = "Ua;Ug1;Ia\n100;-8;12.0\n200;-8;24.9\n250;-8;30.1\n"
UTD = "Va (V) Ia (mA) \n Vg = -8 V  Vg = -4 V\n100 2.0 9.5\n200 12.0 33.2\n250 24.9 48.0\n"
# every import of the menu: its item, the end of its files, and a file that
# does not say when it was taken
SILENT = {
    "menu.Import_uTracer": (".utd", UTD),
    "menu.Import_CSV": (".csv", CURVES),
    "menu.Import_CurveTraceData": (".dat", SAMPLE_DAT.replace("% * Date / time: ", "% * Room: ")),
    "menu.Import_eTracer": (".csv", TRIODE_CSV),
}


@pytest.fixture
def take_in(window: MainWindow, stores: Path, told: List[tuple], tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> Callable[..., Tuple[Dict, Path]]:
    """Imports a text by an item of the menu, the dialogs accepted as they
    open: the record on the disk, and its file."""
    window.dialogs = []

    def accept(dialog: ImportMetaDialog) -> int:
        window.dialogs.append(dialog)
        return ImportMetaDialog.DialogCode.Accepted

    monkeypatch.setattr(CsvImportDialog, "exec", lambda _dialog: CsvImportDialog.DialogCode.Accepted)
    monkeypatch.setattr(ImportMetaDialog, "exec", accept)

    def take_in(item: str, text: str, name: str = "EL84_curves") -> Tuple[Dict, Path]:
        path = tmp_path / f"{name}{SILENT[item][0]}"
        path.write_text(text, encoding="utf-8")
        os.utime(path, (WRITTEN.timestamp(), WRITTEN.timestamp()))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(path), ""))
        before = set((stores / "measurements").rglob("*.json"))
        assert trigger_menu_action(window.menuBar(), t(item))
        (saved,) = set((stores / "measurements").rglob("*.json")) - before
        return json.loads(saved.read_text(encoding="utf-8")), saved
    return take_in


class TestTheDateOfAnImport:

    @pytest.mark.parametrize("item", SILENT)
    def test_a_file_that_names_none_has_the_date_of_the_disk(
            self, window: MainWindow, take_in: Callable, item: str) -> None:
        record, _path = take_in(item, SILENT[item][1])
        assert record["timestamp"] == WRITTEN.isoformat()
        assert record[TIMESTAMP_SOURCE_KEY] == TIMESTAMP_OF_THE_FILE
        now = dt.datetime.now()
        assert now - dt.timedelta(minutes=1) < dt.datetime.fromisoformat(record[IMPORTED_AT_KEY]) <= now
        # ... said where the user agrees to it, in the record, and in the table
        (dialog,) = window.dialogs
        assert dialog.taken_label.text() == t("import.Taken_of_the_file", when="2021-05-04 12:30")
        assert WRITTEN.isoformat() in record["description"]
        table = window.compare_tab.table
        (cell,) = [cell for column in range(table.columnCount())
                   if (cell := table.item(0, column)) is not None
                   and cell.toolTip() == t("tip.Compare_date_of_the_file")]
        assert cell.text().startswith("2021-05-04")

    @pytest.mark.parametrize("item, text, moment", [
        ("menu.Import_CSV", "# Date: 2019-08-01T14:24:52\n" + CURVES, "2019-08-01T14:24:52"),
        ("menu.Import_CSV", "Ua;Ug1;Ia;Date;Time\n" + "".join(
            f"{ua};-8;{ia};2018-02-03;10:11:12\n" for ua, ia in ((100, 12.0), (200, 24.9))),
         "2018-02-03T10:11:12"),
        ("menu.Import_CurveTraceData", SAMPLE_DAT, "2025-01-29T22:34:13"),
        ("menu.Import_eTracer", "# Date: 2020-03-28\n" + TRIODE_CSV, "2020-03-28"),
    ], ids=["a comment", "a column", "CurveTraceData", "eTracer"])
    def test_a_file_that_names_one_has_it(
            self, window: MainWindow, take_in: Callable, item: str, text: str, moment: str) -> None:
        record, _path = take_in(item, text)
        assert record["timestamp"] == moment
        assert record[TIMESTAMP_SOURCE_KEY] == TIMESTAMP_OF_THE_MEASUREMENT
        assert not dated_by_its_file(record)
        (dialog,) = window.dialogs
        assert dialog.taken_label.text() == t(
            "import.Taken_named", when=moment.replace("T", " ")[:16])

    def test_a_measurement_of_ones_own_comes_back_with_its_date(
            self, window: MainWindow, take_in: Callable) -> None:
        """Exported by the program, and read by it again."""
        points = [{"ua": ua, "ug1": -8.0, "ia": ia, "ug2": 250.0, "ig2": 3.0}
                  for ua, ia in ((100.0, 12.0), (200.0, 24.9), (250.0, 30.1))]
        record, _path = take_in("menu.Import_CSV", format_csv(
            points, tube_type="EL84", lamp_id="L1", timestamp="2026-08-01T14:24:52"))
        assert record["timestamp"] == "2026-08-01T14:24:52"
        assert record[TIMESTAMP_SOURCE_KEY] == TIMESTAMP_OF_THE_MEASUREMENT

    @pytest.mark.parametrize("several", [False, True], ids=["alone", "in a file of several"])
    @pytest.mark.parametrize("source", [TIMESTAMP_OF_THE_FILE, TIMESTAMP_OF_THE_MEASUREMENT])
    def test_the_date_of_a_file_is_no_date_of_the_measurement_after_it(
            self, window: MainWindow, stores: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
            take_in: Callable, source: str, several: bool) -> None:
        """Written out by the window and read back, it was "named in the file"."""
        monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Yes)
        points = [{"ua": ua, "ug1": -8.0, "ia": ia, "ug2": 250.0, "ig2": 3.0}
                  for ua, ia in ((100.0, 12.0), (200.0, 24.9), (250.0, 30.1))]
        when = "2019-03-04T05:06:07"
        entry = {"lamp_type": "EL84", "lamp_id": "L1", "name": "old", "timestamp": when, "points": points,
                 "data": {TIMESTAMP_SOURCE_KEY: source}}
        monkeypatch.setattr(CsvOptionsDialog, "exec", lambda _dialog: CsvOptionsDialog.DialogCode.Accepted)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(tmp_path / "out.csv"), ""))
        if several:
            export_csv_multi(None, [entry, dict(entry, lamp_id="L2")])
        else:
            export_csv(None, points, "EL84", lamp_id="L1", timestamp=when, data=entry["data"])
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(tmp_path / "out.csv"), ""))
        assert trigger_menu_action(window.menuBar(), t("menu.Import_CSV"))
        assert [(row["timestamp"], row["data"][TIMESTAMP_SOURCE_KEY]) for row in window.compare_tab.rows.entries] == [
            (when, source)] * (2 if several else 1)

    def test_an_import_of_before_is_left_as_it_is(self, window: MainWindow, stores: Path) -> None:
        """Dated by the day it came in, and nobody knows of what day the
        measurement is: neither the file nor the table is dated anew."""
        folder = stores / "measurements" / "EL84"
        folder.mkdir(parents=True)
        old = {"tube_type": "EL84", "lamp_id": "L1", "name": "old", "source": "CSV",
               "timestamp": "2026-01-02T03:04:05",
               "points": [{"ua": 100.0, "ug1": -8.0, "ia": 12.0}, {"ua": 200.0, "ug1": -8.0, "ia": 24.9}]}
        write_json(folder / "old.json", old)
        before = (folder / "old.json").read_bytes()
        window.compare_tab.files.reload()
        (entry,) = window.compare_tab.rows.entries
        assert entry["timestamp"] == "2026-01-02T03:04:05" and entry["data"] == old
        assert not dated_by_its_file(entry["data"])
        assert (folder / "old.json").read_bytes() == before


class TestTheDocumentsSayWhoseDateItIs:
    """A date of the file printed as that of the measurement would be a guess
    in the place of a fact."""

    RECORD = {"name": "x", "timestamp": WRITTEN.isoformat(), TIMESTAMP_SOURCE_KEY: TIMESTAMP_OF_THE_FILE}
    WHEN = "2021-05-04 12:30"

    def test_the_report_of_a_lamp(self) -> None:
        def said(record: Dict) -> str:
            return next(text for kind, text in build_report_lines("EL84", "L1", scan_meta=record)
                        if self.WHEN in text)
        assert said(self.RECORD) == EN("report.Meas_line", name="x", ts=EN(
            "report.Taken_by_the_file", when=self.WHEN))
        del (named := dict(self.RECORD))[TIMESTAMP_SOURCE_KEY]
        assert said(named) == EN("report.Meas_line", name="x", ts=self.WHEN)

    def test_the_comparison(self) -> None:
        def row(record: Dict) -> str:
            entry = {"lamp_type": "EL84", "lamp_id": "L1", "name": "x", "points": [],
                     "timestamp": record["timestamp"], "data": record}
            return "".join(build_comparison_fragments(
                [compared_measurement(entry, None, TOPOLOGY_PENTODE)], tr=EN))
        mark = EN("report.Cmp_date_of_the_file")
        assert mark in row(self.RECORD) and mark not in row({**self.RECORD, TIMESTAMP_SOURCE_KEY: ""})

    def test_the_certificate_of_a_pair(self) -> None:
        def row(record: Dict) -> str:
            entry = {"lamp_type": "EL84", "lamp_id": "L1", "name": "x", "points": [],
                     "timestamp": record["timestamp"], "data": record}
            return _measurements_table([("L1", entry)], lambda _entry: None, lambda _entry: TOPOLOGY_PENTODE, EN)
        told = EN("report.Taken_by_the_file", when=self.WHEN)
        assert told in row(self.RECORD)
        assert told not in (named := row({**self.RECORD, TIMESTAMP_SOURCE_KEY: ""})) and self.WHEN in named

    @pytest.mark.parametrize("stamp, text", [
        ("2021-05-04T12:30:15", "2021-05-04 12:30"), ("2021-05-04", "2021-05-04"),
        ("2021-05-04T12:30:15.123456", "2021-05-04 12:30"), ("last week", "last week"), ("", "")])
    def test_a_day_without_an_hour_has_none(self, stamp: str, text: str) -> None:
        """"00:00" would be an hour nobody measured at."""
        assert when_text(stamp) == text


class TestTheDateAFileNames:

    @pytest.mark.parametrize("text, moment", [
        ("2026-08-01T14:24:52", "2026-08-01T14:24:52"), ("2025-01-29 22:34:13.446470", "2025-01-29T22:34:13"),
        ("2026-08-01", "2026-08-01"), (' "2026-08-01" ', "2026-08-01"),
        ("28.03.2020 13:06", "2020-03-28T13:06:00"), ("2020/03/28", "2020-03-28"),
        # a day and a month parted by slashes stand in either order
        ("03/04/2020", None), ("28 March", None), ("", None), ("6.3", None)])
    def test_is_taken_where_it_can_be_read_in_one_way(self, text: str, moment: Any) -> None:
        assert moment_of(text) == moment

    def test_two_of_them_are_none(self) -> None:
        """A file of several measurements: whose would it be?"""
        one, other = "# Date: 2026-08-01T14:24:52\n", "# Date: 2026-08-02T10:00:00\n"
        assert date_in_comments(one + CURVES + one) == "2026-08-01T14:24:52"
        assert date_in_comments(one + CURVES + other) is None

    def test_a_line_that_is_no_comment_names_none(self) -> None:
        assert date_in_comments("Date: 2026-08-01\n" + CURVES) is None
        assert date_in_columns("Ua;Ug1;Ia;Day\n100;-8;12.0;2026-08-01\n") is None

    def test_the_disk_is_asked_only_when_the_file_says_nothing(self, tmp_path: Path) -> None:
        path = tmp_path / "x.csv"
        path.write_text(CURVES, encoding="utf-8")
        os.utime(path, (WRITTEN.timestamp(), WRITTEN.timestamp()))
        assert when_taken(str(path), "2020-01-01").timestamp == "2020-01-01"
        assert when_taken(str(path), None).timestamp == WRITTEN.isoformat()


def _dead_screen() -> str:
    """Curves of a pentode; a protection tripped as its screen went up."""
    rows = [(ua, ug1, ug2, *((30.0 + ua / 20 + 5 * ug1, 3.0) if ug2 < 300.0 else (0.0, 0.0)))
            for ug2 in (250.0, 300.0) for ug1 in (-3.0, -2.0, -1.0) for ua in range(50, 301, 50)]
    return "Ua;Ug1;Ug2;Ia;Ig2\n" + "".join(";".join(map(str, row)) + "\n" for row in rows)


class TestWhatIsDoneInCompareGoesIntoTheFile:

    @pytest.fixture(autouse=True)
    def _agreed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *_a, **_k: QMessageBox.Yes))

    @staticmethod
    def _tick_the_first(tab: CompareTab) -> None:
        tab.table.item(0, 0).setCheckState(Qt.CheckState.Checked)

    def test_of_an_import(self, window: MainWindow, take_in: Callable, told: List[tuple]) -> None:
        """The points of the empty screen came back at the next reading, and
        "not written: there is no file" was said of a file just written."""
        tab = window.compare_tab
        record, path = take_in("menu.Import_CSV", _dead_screen())
        assert len(record["points"]) == 36
        assert Path(tab.rows.entries[0]["path"]) == path
        self._tick_the_first(tab)
        press(tab, "dead_data.Clean_btn")
        kept = json.loads(path.read_text(encoding="utf-8"))
        assert len(kept["points"]) == 18
        assert kept[TIMESTAMP_SOURCE_KEY] == TIMESTAMP_OF_THE_FILE       # the rest is as it was
        assert "source path" not in str(told)
        press(tab, "compare.Reload_measurements")
        assert [len(entry["points"]) for entry in tab.rows.entries] == [18]

    def test_of_a_scan_that_has_just_ended(self, window: MainWindow, stores: Path) -> None:
        """... whose row in the table knew no more of its file."""
        points = [{"ua": float(ua), "ug1": -8.0, "ug2": 250.0, "ia": ua / 10, "ig2": 3.0,
                   "uh": 6.3, "ih": 0.76} for ua in range(100, 301, 50)]
        window.lamp_combo.setCurrentText("EL84")
        window.scan_ctrl.reset_outputs = MagicMock(return_value=None)       # there is no tester
        window.run_labels.freeze()
        window._on_scan_finished(points)
        (entry,) = window.compare_tab.rows.entries
        (saved,) = (stores / "measurements").rglob("*.json")
        assert Path(entry["path"]) == saved
