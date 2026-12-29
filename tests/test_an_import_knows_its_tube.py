"""An imported measurement is of a tube the program knows, in the connection it
was taken in, and once.

The type was taken as it was typed: a tube under its native name went into a
folder nobody looks in, and neither the reference nor a match found it. A tube
in a file without a word of a screen was offered as a pentode at a screen
voltage of zero. A file the program had written itself came back under the name
of the file, several lamps of it as one. And the same file, brought in twice,
was two measurements of the store.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox, QPushButton

from app.compare_tab import CompareTab
from app.import_dialog import CsvImportDialog, ImportMetaDialog
from app.main_window import MainWindow
from app.tube_card_builder import kind_label
from i18n_setup import available_locales, set_locale, t, translator_for
from lm19 import io_utils, measurements
from lm19.config import load_lamps
from lm19.constants import (
    TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED, UG2_MODES)
from lm19.csv_export import EXPORT_MARK, format_csv, format_matrix, format_multi_csv, write_csv
from lm19.csv_import import own_measurements
from lm19.import_helpers import grid_lacks_its_minus, of_the_screen
from lm19.measurements import get_section, get_ug2_mode
from lm19.plotting.grids import GridSteps, grid_steps_of
from lm19.tube_catalog import KIND_PENTODE, catalogue
from lm19.tube_reference import build_records, tubes_called
from lm19.tube_sim import load_model
from tests._main_window import trigger_menu_action
from tests.test_an_import_says_when_it_was_taken import SILENT

NATIVE_P = chr(0x41F)
NATIVE_EL84 = f"6{NATIVE_P}14{NATIVE_P}"
CSV, UTD, DAT = "menu.Import_CSV", "menu.Import_uTracer", "menu.Import_CurveTraceData"
MODEL = load_model("EL84")


class Importer:
    """Somebody at the items of the import menu: what the dialogs are answered,
    and what they were."""

    def __init__(self, window: MainWindow, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.window, self.folder, self._patch = window, folder, monkeypatch
        self.dialogs: List[ImportMetaDialog] = []
        self.asked: List[str] = []
        self.agrees = True
        self.fill: Callable[[ImportMetaDialog], None] = lambda _dialog: None

        def answer(dialog: ImportMetaDialog) -> int:
            self.dialogs.append(dialog)
            self.fill(dialog)
            return ImportMetaDialog.DialogCode.Accepted

        def question(_parent: object, _title: str, text: str, *_more: object) -> object:
            self.asked.append(text)
            return QMessageBox.StandardButton.Yes if self.agrees else QMessageBox.StandardButton.No

        monkeypatch.setattr(ImportMetaDialog, "exec", answer)
        monkeypatch.setattr(CsvImportDialog, "exec", lambda _dialog: CsvImportDialog.DialogCode.Accepted)
        monkeypatch.setattr(QMessageBox, "question", staticmethod(question))

    @property
    def rows(self) -> List[Dict]:
        return self.window.compare_tab.rows.entries

    def take(self, item: str, content: object, name: str = "curves", written: Optional[int] = None) -> Optional[Dict]:
        """The last row of Compare after a file of this text -- or of these
        bytes -- was brought in by an item of the menu. ``written`` -- when it
        was last written to, for a file that names no date."""
        path = self.folder / f"{name}{SILENT[item][0]}"
        text = content if isinstance(content, bytes) else str(content).encode("utf-8")
        if not path.exists() or path.read_bytes() != text:      # (a file is dated by its last writing)
            path.write_bytes(text)
        if written is not None:
            os.utime(path, (written, written))
        self._patch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(path), ""))
        assert trigger_menu_action(self.window.menuBar(), t(item))
        return self.rows[-1] if self.rows else None


@pytest.fixture
def importer(window: MainWindow, stores: Path, told: List[tuple], tmp_path: Path,
             monkeypatch: pytest.MonkeyPatch) -> Importer:
    return Importer(window, tmp_path, monkeypatch)


def _stored(stores: Path) -> List[Path]:
    return sorted((stores / "measurements").rglob("*.json"))


class TestTheTubeOfAnImport:

    @pytest.mark.parametrize("typed", ["EL84", "el84", "6BQ5", NATIVE_EL84, " EL-84 "])
    def test_goes_by_the_type_of_its_card_under_any_name(
            self, importer: Importer, stores: Path, typed: str) -> None:
        importer.fill = lambda dialog: dialog.tube_type_edit.setText(typed)
        entry = importer.take(CSV, SILENT[CSV][1])
        assert entry["lamp_type"] == entry["data"]["tube_type"] == "EL84"
        (path,) = _stored(stores)
        assert path.parent.name == "EL84"
        (dialog,) = importer.dialogs
        assert dialog.tube_note.text() == t(
            "import.Tube_known", tube="EL84", kind=kind_label(KIND_PENTODE, full=True))

    def test_every_name_of_the_reference_is_of_a_tube_of_it(self) -> None:
        """... of its own card, where the name is the type of one: an ECC81 is
        not the ECC801 that stands in for it."""
        records = build_records(load_lamps(), catalogue())
        for record in records:
            assert tubes_called(record.key, records, catalogue().search) == [record]
            for name in record.names:
                found = tubes_called(name, records, catalogue().search)
                assert record in found or found and all(row.key in record.names for row in found), name
                assert len({row.tube.key for row in found}) == 1, name

    def test_a_name_of_two_cards_is_asked_about(self, importer: Importer) -> None:
        importer.fill = lambda dialog: dialog.tube_type_edit.setText("ECL82")
        entry = importer.take(CSV, SILENT[CSV][1])
        assert importer.dialogs[0].tube_note.text() == t(
            "import.Tube_several", tubes="ECL82P, ECL82T")
        assert entry["lamp_type"] == "ECL82"            # nobody has said which

    def test_a_tube_nobody_knows_is_said_so(self, importer: Importer) -> None:
        importer.fill = lambda dialog: dialog.tube_type_edit.setText("32B")
        assert importer.take(CSV, SILENT[CSV][1])["lamp_type"] == "32B"
        assert importer.dialogs[0].tube_note.text() == t("import.Tube_unknown")

    @pytest.mark.parametrize("name", ["EL84_L1_scan", f"{NATIVE_EL84}_L1"])
    def test_the_name_of_the_file_begins_with_it(self, importer: Importer, name: str) -> None:
        entry = importer.take(UTD, SILENT[UTD][1], name=name)
        assert entry["lamp_type"] == "EL84" and entry["lamp_id"] == name


class TestAGridWrittenWithoutItsMinus:
    """"7.3" for -7.3 V: taken as it is, the curves lay the wrong way round, and
    not a word was said of it."""

    DEEP = (0.0, 2.0, 4.0, 6.0)

    @staticmethod
    def _file(rows: List[Tuple[float, float, float]]) -> str:
        return "Ua;Ug1;Ia\n" + "".join(f"{ua:g};{ug1:g};{ia:.3f}\n" for ua, ug1, ia in rows)

    def _curves(self, written: float) -> str:
        """Those of an EL84, the grid times ``written``."""
        return self._file([(ua, written * ug1, MODEL.ia(ua, -ug1, 250.0)) for ug1 in self.DEEP
                           for ua in (50.0, 100.0, 200.0, 250.0)])

    @staticmethod
    def _grids(entry: Dict) -> List[float]:
        return sorted({point["ug1"] for point in entry["points"]})

    def test_is_asked_about_and_has_it(self, importer: Importer) -> None:
        entry = importer.take(CSV, self._curves(1.0))
        assert importer.asked == [t("msg.Import_grid_without_minus", low="0", high="6")]
        assert self._grids(entry) == [-6.0, -4.0, -2.0, 0.0]
        assert str(max(self._grids(entry))) == "0.0"            # (and no "-0.0")
        assert t("import.Desc_grid_below_zero") in entry["data"]["description"]

    def test_told_no_it_stays_as_it_is_written(self, importer: Importer) -> None:
        importer.agrees = False
        entry = importer.take(CSV, self._curves(1.0))
        assert self._grids(entry) == [0.0, 2.0, 4.0, 6.0]
        assert t("import.Desc_grid_below_zero") not in entry["data"]["description"]

    def test_one_that_has_it_is_not_asked_about(self, importer: Importer) -> None:
        importer.take(CSV, self._curves(-1.0))
        assert importer.asked == []

    @pytest.mark.parametrize("rows, lacks", [
        # driven above zero, a grid raises the current
        ([(100.0, 0.0, 5.0), (100.0, 5.0, 40.0), (200.0, 0.0, 20.0), (200.0, 5.0, 90.0)], False),
        # ... and under a low anode voltage takes it from the anode: a minus before it says it is written
        ([(20.0, -2.0, 3.0), (20.0, 5.0, 9.0), (20.0, 10.0, 7.0), (20.0, 15.0, 5.0)], False),
        # one curve has nothing to say of it
        ([(100.0, 7.3, 5.0), (200.0, 7.3, 20.0)], False),
        ([(100.0, 0.0, 5.0), (200.0, 0.0, 20.0)], False),
        # an anode read a little off its setting at each grid
        ([(99.6, 2.0, 40.0), (100.3, 4.0, 22.0), (100.1, 6.0, 9.0), (10.0, 2.0, 0.01), (10.0, 4.0, 0.02)], True),
        # the current at another anode voltage is no word of the grid
        ([(100.0, 2.0, 5.0), (200.0, 4.0, 2.0), (300.0, 6.0, 1.0)], False)])
    def test_goes_by_the_current(self, rows: List[Tuple[float, float, float]], lacks: bool) -> None:
        assert grid_lacks_its_minus([dict(ua=ua, ug1=ug1, ia=ia) for ua, ug1, ia in rows]) is lacks

    def test_at_one_screen_voltage_at_a_time(self) -> None:
        """A higher screen beside a deeper grid gives more current."""
        readings = [(ug1, ug2, MODEL.ia(200.0, -ug1, ug2)) for ug1, ug2 in ((4.0, 150.0), (5.0, 150.0), (4.5, 300.0), (5.5, 300.0))]
        points = [dict(ua=200.0, ug1=ug1, ug2=ug2, ia=ia) for ug1, ug2, ia in readings]
        assert grid_lacks_its_minus(points)


class TestTheConnectionOfAnImport:

    @pytest.mark.parametrize("item", [CSV, UTD, DAT])
    def test_without_a_word_of_a_screen_a_tube_is_a_triode(self, importer: Importer, item: str) -> None:
        text = SILENT[item][1].replace("EL34", "32B").replace("EL84", "32B")
        entry = importer.take(item, text, name="32B")
        assert importer.dialogs[0].ug2_mode == get_ug2_mode(entry) == TOPOLOGY_TRIODE
        assert importer.dialogs[0].ug2_note.isHidden()
        assert not any("ug2" in point for point in entry["points"])

    @pytest.mark.parametrize("item", [CSV, UTD])
    def test_a_pentode_is_asked_for_its_screen_voltage(self, importer: Importer, item: str) -> None:
        def give_it(dialog: ImportMetaDialog) -> None:
            assert dialog.ug2_mode == TOPOLOGY_PENTODE and not dialog.ug2_note.isHidden()
            dialog.ug2_spin.setValue(250.0)
            assert dialog.ug2_note.isHidden()
        importer.fill = give_it
        entry = importer.take(item, SILENT[item][1], name="EL84")
        assert {point["ug2"] for point in entry["points"]} == {250.0}
        assert get_ug2_mode(entry) == TOPOLOGY_PENTODE

    @pytest.mark.parametrize("item", [CSV, UTD])
    def test_tied_to_the_anode_the_screen_stands_where_the_anode_does(
            self, importer: Importer, item: str) -> None:
        """Without the voltage the main window took the tube for a triode."""
        importer.fill = lambda dialog: dialog.topology_combo.setCurrentIndex(
            dialog.topology_combo.findData(TOPOLOGY_TRIODE_CONNECTED))
        entry = importer.take(item, SILENT[item][1], name="EL84")
        assert all(point["ug2"] == point["ua"] for point in entry["points"])
        window = importer.window
        window.compare_tab.table.selectRow(0)
        (button,) = [button for button in window.compare_tab.findChildren(QPushButton)
                     if button.text() == t("compare.Show_on_main_plot")]
        button.click()
        (sid,) = window.plot_mgr.series_list()
        assert window.plot_mgr.series_topology(sid) == TOPOLOGY_TRIODE_CONNECTED

    def test_the_type_brings_the_connection_and_the_heater(self, importer: Importer) -> None:
        def type_it(dialog: ImportMetaDialog) -> None:
            assert (dialog.ug2_mode, dialog.uh) == (TOPOLOGY_TRIODE, 0.0)
            dialog.tube_type_edit.setText("EL84")
            assert (dialog.ug2_mode, dialog.uh) == (TOPOLOGY_PENTODE, 6.3)
            # ... but not over what the user has set
            dialog.topology_combo.setCurrentIndex(
                dialog.topology_combo.findData(TOPOLOGY_TRIODE_CONNECTED))
            dialog.uh_spin.setValue(5.7)
            dialog.tube_type_edit.setText("ECC83")
            assert (dialog.ug2_mode, dialog.uh) == (TOPOLOGY_TRIODE_CONNECTED, 5.7)
        importer.fill = type_it
        importer.take(CSV, SILENT[CSV][1], name="today")

    @pytest.mark.parametrize("points, named, guessed, is_triode, mode", [
        ([], None, 0.0, None, TOPOLOGY_TRIODE), ([], None, 0.0, False, TOPOLOGY_PENTODE),
        ([], None, 0.0, True, TOPOLOGY_TRIODE),
        # something of a screen, though not at what voltage it stood
        ([{"ua": 100.0, "ig2": 2.0}], None, 0.0, None, TOPOLOGY_PENTODE),
        ([], None, 250.0, None, TOPOLOGY_PENTODE), ([], None, 1.0, None, TOPOLOGY_TRIODE),
        ([], None, 250.0, True, TOPOLOGY_TRIODE),
        # what the file reads, or says, goes before the tube
        ([{"ua": ua, "ug2": 250.0} for ua in (50.0, 150.0, 250.0)], None, 0.0, True, TOPOLOGY_PENTODE),
        ([{"ua": ua, "ug2": ua} for ua in (50.0, 150.0, 250.0)], None, 0.0, False, TOPOLOGY_TRIODE_CONNECTED),
        ([], TOPOLOGY_TRIODE_CONNECTED, 0.0, False, TOPOLOGY_TRIODE_CONNECTED),
        # the nought a triode reads on the channel of the screen is no voltage of one
        ([{"ua": ua, "ug2": 0.0} for ua in (50.0, 150.0)], None, 0.0, None, TOPOLOGY_TRIODE)])
    def test_what_is_offered(self, points: List[Dict], named: Optional[str], guessed: float,
                             is_triode: Optional[bool], mode: str) -> None:
        assert of_the_screen(points, named, guessed).connection_to_offer(is_triode) == mode


def _curves(mode: str) -> List[Dict]:
    """An EL84 -- a triode of its curves -- to the decimals of the file."""
    points = []
    for ug1 in (-10.0, -8.0, -6.0):
        for ua in (50.0, 150.0, 250.0):
            ug2 = {TOPOLOGY_PENTODE: 250.0}.get(mode, ua)
            point = {"ua": ua, "ug1": ug1, "ia": round(MODEL.ia(ua, ug1, ug2), 3), "uh": 6.3, "ih": 0.76}
            if mode != TOPOLOGY_TRIODE:
                point.update(ug2=ug2, ig2=round(MODEL.ig2(ua, ug1, ug2), 3))
            points.append(point)
    return points


class TestAFileOfTheProgramsOwn:

    MODES = sorted(UG2_MODES)
    TAKEN = "2026-08-01T14:24:52"
    RUN = GridSteps(-10.05, 2.0)

    @pytest.mark.parametrize("separator", [";", ",", "\t"], ids=["semicolon", "comma", "tab"])
    @pytest.mark.parametrize("mode", MODES)
    def test_comes_back_as_what_it_was(self, importer: Importer, tmp_path: Path, mode: str,
                                       separator: str) -> None:
        write_csv(str(tmp_path / "out.csv"), format_csv(
            _curves(mode), tube_type="ECC82" if mode == TOPOLOGY_TRIODE else "EL84", lamp_id="L 1/2",
            section=2, name="Tungsram  ID: x", timestamp=self.TAKEN, mfg_date="1971-02", mode=mode,
            run=self.RUN, separator=separator, is_triode=mode == TOPOLOGY_TRIODE), separator)
        entry = importer.take(CSV, (tmp_path / "out.csv").read_bytes(), name="another name")
        assert (entry["lamp_type"], entry["lamp_id"], entry["name"], entry["timestamp"]) == (
            "ECC82" if mode == TOPOLOGY_TRIODE else "EL84", "L 1/2", "Tungsram  ID: x", self.TAKEN)
        assert (get_ug2_mode(entry), get_section(entry), entry["data"]["mfg_date"]) == (mode, 2, "1971-02")
        assert entry["data"]["scan"]["ug1"] == {"start": -10.05, "stop": -6.05, "step": 2.0}
        assert entry["points"] == _curves(mode)

    @pytest.mark.parametrize("name", ["scan", 'the "good" one'])
    def test_comes_back_after_a_spreadsheet_has_saved_it(self, importer: Importer, name: str) -> None:
        """Every comment is a row of its own there, as wide as the table."""
        text = format_csv(_curves(TOPOLOGY_PENTODE), tube_type="EL84", lamp_id="L1", name=name,
                          timestamp=self.TAKEN, mode=TOPOLOGY_PENTODE)
        saved = []
        for line in text.splitlines():
            if line.startswith("#"):
                line = ('"' + line.replace('"', '""') + '"' if '"' in line else line) + ";" * 9
            saved.append(line)
        entry = importer.take(CSV, "\r\n".join(saved) + "\r\n")
        assert (entry["lamp_type"], entry["lamp_id"], entry["name"], entry["timestamp"], get_ug2_mode(entry)) == (
            "EL84", "L1", name, self.TAKEN, TOPOLOGY_PENTODE)
        assert entry["points"] == _curves(TOPOLOGY_PENTODE)
        assert ";;" not in entry["data"]["description"]

    def _of_two(self, separator: str = ";") -> str:
        return format_multi_csv([
            {"lamp_type": "EL84", "lamp_id": "L1", "name": "scan", "timestamp": self.TAKEN,
             "points": _curves(TOPOLOGY_PENTODE), "mode": TOPOLOGY_PENTODE, "section": None,
             "data": {"scan": {"ug1": {"start": -10.05, "stop": -6.05, "step": 2.0}}}},
            {"lamp_type": "EL84", "lamp_id": "L2", "name": "scan", "timestamp": "2026-08-02T10:00:00",
             "points": _curves(TOPOLOGY_TRIODE_CONNECTED), "mode": TOPOLOGY_TRIODE_CONNECTED, "section": 2,
             "mfg_date": "1971-02"}], separator=separator)

    @pytest.mark.parametrize("separator", [";", ",", "\t"], ids=["semicolon", "comma", "tab"])
    def test_several_lamps_come_back_as_several(self, importer: Importer, stores: Path,
                                                separator: str) -> None:
        importer.take(CSV, self._of_two(separator))
        assert [(e["lamp_id"], e["timestamp"], get_ug2_mode(e), get_section(e)) for e in importer.rows] == [
            ("L1", self.TAKEN, TOPOLOGY_PENTODE, None),
            ("L2", "2026-08-02T10:00:00", TOPOLOGY_TRIODE_CONNECTED, 2)]
        assert importer.rows[0]["points"] == _curves(TOPOLOGY_PENTODE)
        assert importer.rows[1]["points"] == _curves(TOPOLOGY_TRIODE_CONNECTED)
        assert importer.rows[1]["data"]["mfg_date"] == "1971-02"
        assert [grid_steps_of(entry["data"]) for entry in importer.rows] == [self.RUN, None]
        assert len(_stored(stores)) == 2
        # one question for all of them, which names each, and no dialog
        (asked,) = importer.asked
        assert importer.dialogs == [] and "L1" in asked and "L2" in asked

    @pytest.mark.parametrize("lamps", [None, 1, 2], ids=["one", "one in a file of several", "several"])
    def test_the_mode_and_the_date_are_those_it_names(self, importer: Importer, lamps: Optional[int]) -> None:
        """Taken at one anode voltage, a screen on the anode reads as one on a
        supply of its own: only the comment knows it was not."""
        points = [point for point in _curves(TOPOLOGY_TRIODE_CONNECTED) if point["ua"] == 150.0]
        assert of_the_screen(points).connection_to_offer(None) == TOPOLOGY_PENTODE
        record = {"lamp_type": "EL84", "name": "scan", "timestamp": self.TAKEN, "points": points,
                  "mode": TOPOLOGY_TRIODE_CONNECTED, "section": None}
        text = (format_multi_csv([dict(record, lamp_id=f"L{number}") for number in range(lamps)]) if lamps
                else format_csv(points, tube_type="EL84", lamp_id="L0", name="scan", timestamp=self.TAKEN,
                                mode=TOPOLOGY_TRIODE_CONNECTED))
        importer.take(CSV, text)
        assert [entry["lamp_id"] for entry in importer.rows] == [f"L{number}" for number in range(lamps or 1)]
        for entry in importer.rows:
            assert (get_ug2_mode(entry), entry["timestamp"]) == (TOPOLOGY_TRIODE_CONNECTED, self.TAKEN)
            assert entry["points"] == points

    def test_each_has_its_own_comment_in_any_order_of_the_rows(self) -> None:
        """... of a table sorted in a spreadsheet."""
        lines = self._of_two().splitlines()
        header, *rows = [line for line in lines if not line.startswith("#")]
        said = [line for line in lines if line.startswith("#")]
        found = {one.lamp_id: (one.taken, one.mode, one.section)
                 for one in own_measurements("\n".join([*said, header, *rows[::-1]]), ";")}
        assert found == {"L1": (self.TAKEN, TOPOLOGY_PENTODE, None),
                         "L2": ("2026-08-02T10:00:00", TOPOLOGY_TRIODE_CONNECTED, 2)}

    def test_the_date_a_lamp_was_made_outlives_a_spreadsheet(self) -> None:
        """It takes "1971-02" for a date of its own and writes that back; the
        comment it leaves alone."""
        text = self._of_two()
        saved = "\n".join(line if line.startswith("#") else line.replace(";1971-02;", ";Feb 71;")
                          for line in text.splitlines())
        assert "Feb 71" in saved
        assert [one.mfg_date for one in own_measurements(saved, ";")] == ["", "1971-02"]

    def test_or_not_at_all(self, importer: Importer, stores: Path) -> None:
        importer.agrees = False
        importer.take(CSV, self._of_two())
        assert importer.rows == [] and not _stored(stores)

    def test_one_written_before_its_comments_said_so_much(self) -> None:
        old = (f"# {EXPORT_MARK} (multi-measurement)\n# Measurements: 2\n"
               f"# Date: {self.TAKEN}  Series: scan\n# Date: 2026-08-02T10:00:00  Series: scan\n#\n"
               "Series;Lamp_Type;Lamp_ID;Mfg;Ua;Ug1;Ia\nscan;EL84;L1;;100.0;-8.00;12.000\n"
               "scan;EL84;L2;1971-02;100.0;-8.00;13.000\nscan;EL84;L1;;200.0;-8.00;24.000\n")
        one, other = own_measurements(old, ";")
        assert (one.lamp_id, one.taken, len(one.lines)) == ("L1", self.TAKEN, 3)
        assert (other.lamp_id, other.taken, other.mfg_date, len(other.lines)) == (
            "L2", "2026-08-02T10:00:00", "1971-02", 2)

    @pytest.mark.parametrize("said, run", [
        ("-12.3 V by 1 V", GridSteps(-12.3, 1.0)), ("0 V by 0.25 V", GridSteps(0.0, 0.25)),
        ("-12.3 V by 0 V", None), ("-12.3 V", None), ("1.2.3 V by 1 V", None), ("by hand", None), ("", None)])
    def test_what_the_grid_was_set_to_is_what_it_says_whole(self, said: str, run: Optional[GridSteps]) -> None:
        (one,) = own_measurements(f"# {EXPORT_MARK}\n# Ug1 set: {said}\n#\nUa;Ug1;Ia\n100;-8;12\n", ";")
        assert one.run == run

    def test_a_file_of_somebody_else_says_nothing_of_the_kind(self) -> None:
        text = self._of_two()
        assert len(own_measurements(text, ";")) == 2
        assert own_measurements(text.replace(EXPORT_MARK, "Tester X"), ";") == []
        assert own_measurements("Ua;Ug1;Ia\n100;-8;12\n", ";") == []


class TestTheSameFileAgain:

    def _twice(self, importer: Importer, between: Callable[[], None] = lambda: None,
               second: Optional[str] = None) -> None:
        importer.take(CSV, SILENT[CSV][1])
        between()
        importer.take(CSV, second or SILENT[CSV][1])

    def test_is_the_same_measurement(self, importer: Importer, stores: Path) -> None:
        self._twice(importer)
        assert len(importer.rows) == len(_stored(stores)) == 1 and importer.asked == []

    @pytest.mark.parametrize("agrees, kept", [(True, 1), (False, 2)])
    def test_with_other_readings_in_it_is_asked_about(
            self, importer: Importer, stores: Path, agrees: bool, kept: int) -> None:
        importer.agrees = agrees
        self._twice(importer, second=SILENT[CSV][1].replace("24.9", "25.1"))
        assert len(importer.rows) == len(_stored(stores)) == kept and len(importer.asked) == 1
        assert importer.rows[-1]["points"][1]["ia"] == 25.1

    @pytest.mark.parametrize("copied", [False, True], ids=["as it was", "copied anew"])
    def test_of_two_versions_kept_it_is_the_same_or_the_last(
            self, importer: Importer, stores: Path, copied: bool) -> None:
        """Both were kept, and the second came once more: asked about the first
        and told "yes", the program wrote it over with a copy of the second. (A
        copy of a file has a later date: it is asked about its own readings.)"""
        def kept() -> List[float]:
            return sorted(json.loads(path.read_text(encoding="utf-8"))["points"][1]["ia"] for path in _stored(stores))

        first = SILENT[CSV][1]
        second, third = (first.replace("24.9", ia) for ia in ("25.1", "26.3"))
        importer.agrees = False
        importer.take(CSV, first, written=1_600_000_000)
        importer.take(CSV, second, written=1_600_000_100)
        assert kept() == [24.9, 25.1] and len(importer.asked) == 1
        importer.agrees = True
        for turn, (again, at) in enumerate(((second, 1_600_000_100), (first, 1_600_000_000)), start=1):
            importer.take(CSV, again, written=at + (1_000 if copied else 0))
            assert kept() == [24.9, 25.1] and len(importer.asked) == 1 + (turn if copied else 0)
        asked = len(importer.asked)
        importer.take(CSV, third, written=1_600_009_000)
        assert len(importer.asked) == asked + 1 and len(kept()) == 2 and 26.3 in kept()

    def test_what_was_done_to_it_is_not_lost_without_a_word(self, importer: Importer, stores: Path) -> None:
        """Points cleaned out of it in Compare came back."""
        def clean() -> None:
            (path,) = _stored(stores)
            record = json.loads(path.read_text(encoding="utf-8"))
            record["points"] = record["points"][1:]
            io_utils.write_json(path, record)
        importer.agrees = False
        self._twice(importer, between=clean)
        assert len(importer.asked) == 1 and len(_stored(stores)) == 2

    def test_only_records_that_may_be_it_are_taken_apart(self, stores: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Each of the fifty measurements of a file had the fifty before it
        read: twenty seconds of a deaf window."""
        folder = stores / "measurements" / "EL84"
        folder.mkdir(parents=True)
        for number in range(1, 6):
            io_utils.write_json(folder / f"L{number}__import_csv__all.json", {
                "source_file": "all.csv", "tube_type": "EL84", "lamp_id": f"L{number}", "name": f"run {number}",
                "points": []})
        read: List[str] = []
        real = measurements.read_record
        monkeypatch.setattr(measurements, "read_record", lambda path: read.append(path.name) or real(path))
        ((path, record),) = measurements.earlier_imports(
            {"source_file": "all.csv", "tube_type": "EL84", "lamp_id": "L3", "name": "run 3"})
        assert record["name"] == "run 3" and path.name == read[0] and len(read) == 1

    def test_of_another_lamp_is_another_measurement(self, importer: Importer, stores: Path) -> None:
        """A tester that calls every file "export" would lose the first lamp."""
        def next_lamp() -> None:
            importer.fill = lambda dialog: dialog.lamp_id_edit.setText("L2")
        self._twice(importer, between=next_lamp)
        assert len(importer.rows) == len(_stored(stores)) == 2 and importer.asked == []


class TestAnImportIsInSight:

    @pytest.mark.parametrize("item", SILENT)
    def test_ticked_and_drawn(self, importer: Importer, item: str) -> None:
        """The window went to Compare and showed an empty plot."""
        importer.take(item, SILENT[item][1])
        tab: CompareTab = importer.window.compare_tab
        assert importer.window.tabs.currentWidget() is tab
        assert tab.table.item(0, 0).checkState() == Qt.CheckState.Checked
        assert tab.curves.drawn == importer.rows
        drawn = [curve.getData()[0] for curve in tab.curves.plot.listDataItems()]
        assert any(ua is not None and len(ua) for ua in drawn)


class TestTheTextOfAFileOfAnotherProgram:

    WORD = "".join(map(chr, (0x41B, 0x430, 0x43C, 0x43F, 0x430)))       # a word of another script
    TEXT = f"# Tube: {WORD}\n" + SILENT[CSV][1]

    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1251"])
    def test_reads_as_it_was_written(self, importer: Importer, monkeypatch: pytest.MonkeyPatch,
                                     encoding: str) -> None:
        monkeypatch.setattr(io_utils.locale, "getencoding", lambda: "cp1251")
        entry = importer.take(CSV, self.TEXT.encode(encoding))
        assert f"- Tube: {self.WORD}" in entry["data"]["description"].splitlines()
        assert len(entry["points"]) == 3

    def test_the_other_importers_read_it_so_too(self, importer: Importer,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(io_utils.locale, "getencoding", lambda: "cp1251")
        text = SILENT[DAT][1].replace("Sample: ", f"Sample: {self.WORD} ")
        assert self.WORD in importer.take(DAT, text.encode("cp1251"))["data"]["description"]


class TestWhatIsSaidOfAnImport:

    @pytest.mark.parametrize("locale", available_locales())
    @pytest.mark.parametrize("item", SILENT)
    def test_its_description_is_in_the_language_of_the_window(
            self, importer: Importer, item: str, locale: str) -> None:
        """... a line each: the field took them for a page of the web, and ran
        them together."""
        set_locale(locale)
        try:
            entry = importer.take(item, SILENT[item][1])
        finally:
            set_locale("en")
        lines = entry["data"]["description"].splitlines()
        own = translator_for(locale)
        assert len(lines) >= 4 and lines[1] == own("import.Desc_file", name=f"curves{SILENT[item][0]}")
        assert lines[0].startswith(own("import.Desc_source", source="")[:4])
        english = translator_for("en")("import.Desc_file", name="").strip(": ")
        assert locale == "en" or english not in entry["data"]["description"]
        assert "import.Desc" not in entry["data"]["description"] and "%{" not in entry["data"]["description"]

    def test_the_heater_of_its_points_is_in_the_details(self, importer: Importer) -> None:
        """The record of an import does not say what it was set to: a dash stood
        there over points that all read 6.3 V."""
        importer.take(CSV, "Ua;Ug1;Ia;Uh\n100;-8;12;6.31\n200;-8;24.9;6.29\n250;-8;30.1;6.3\n")
        table = importer.window.compare_tab
        table.table.selectRow(0)
        assert table.details.heater.text() == t("compare.Heater_Uh", value=6.3)

    def test_a_matrix_of_the_program_is_refused_in_words(self, importer: Importer, told: List[tuple]) -> None:
        """... and not after a dialog with "no data points found"."""
        assert importer.take(CSV, format_matrix(_curves(TOPOLOGY_PENTODE), tube_type="EL84")) is None
        assert told == [("warning", t("msg.Import_is_a_matrix"))] and importer.dialogs == []

    @pytest.mark.parametrize("item, program", [
        (UTD, "uTracer"), (DAT, "CurveTraceData"), ("menu.Import_eTracer", "eTracer")])
    def test_a_file_without_curves_is_refused_in_words(
            self, importer: Importer, told: List[tuple], item: str, program: str) -> None:
        assert importer.take(item, "a letter\nof somebody\nto somebody else\n") is None
        assert told[-1] == ("warning", t("msg.Failed_to_load", error=t(
            "msg.File_without_curves", program=program)))

    def test_one_cut_short_says_so(self, importer: Importer, told: List[tuple]) -> None:
        assert importer.take(UTD, "Va (V) Ia (mA) \n Vg = -8 V  Vg = -4 V\n100 2.0\n200 12.0\n") is None
        assert told[-1] == ("warning", t("msg.Failed_to_load", error=t("msg.File_cut_short", columns=2)))
