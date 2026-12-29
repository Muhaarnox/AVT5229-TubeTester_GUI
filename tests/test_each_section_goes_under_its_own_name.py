"""What is exported says which section of a double tube it is of.

Both sections carry the type and the ID of the one lamp. Written each into a
file of its own, they were called "ECC83_L1" and "ECC83_L1_1" - and "_1" was
the second section, which at the end of a .utd name reads as a screen voltage;
inside a .utd, a .sub and a .csv nothing said it at all.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from PySide6.QtWidgets import QDialog, QFileDialog, QRadioButton

import app.report_options_dialog as report_options_dialog
from app.compare_tab import CompareTab
from app.export_manager import CsvOptionsDialog, SpiceModelDialog, UtdExportDialog
from app.exports.names import measurement_stems, utd_stems
from app.main_window import MainWindow
from app.report_sections import SECTION_IDS
from i18n_setup import t
from lm19.config import find_lamp, load_lamps
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.measurements import section_of_two
from lm19.tube_sim import quick_triode
from tests._main_window import trigger_menu_action
from tests.test_a_matrix_has_the_levels_of_the_scan import choose_export, tick

DOUBLE, SINGLE = "ECC83", "EL84"


def _points(share: float) -> List[Dict]:
    """The curves of a triode, the current this share of the catalogue's."""
    _model, points = quick_triode(DOUBLE)
    return [dict(point, ia=point["ia"] * share) for point in points]


def _entry(section: Optional[int], *, tube: str = DOUBLE, lamp_id: str = "L1", name: str = "scan",
           when: str = "2026-12-01T10:00:00", mode: str = TOPOLOGY_TRIODE) -> Dict:
    scan = {"ug2_mode": mode, **({} if section is None else {"an": section})}
    points = _points(0.5 * (section or 1))
    return {"lamp_type": tube, "lamp_id": lamp_id, "name": name, "timestamp": when, "points": points,
            "data": {"tube_type": tube, "lamp_id": lamp_id, "name": name, "timestamp": when,
                     "topology": mode, "scan": scan, "points": points}}


def _lamp_of(entry: Dict) -> Any:
    return find_lamp(load_lamps(), entry["lamp_type"])


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, told: List[tuple]) -> Path:
    """Where the files go; every dialog agrees to a file for each measurement."""
    out = tmp_path / "out"
    out.mkdir()

    def separate(dialog: QDialog) -> int:
        for button in dialog.findChildren(QRadioButton):
            if button.text() in (t("compare.Multi_separate"), t("csv.Separate_files")):
                button.setChecked(True)
        return QDialog.DialogCode.Accepted

    for dialog in (QDialog, CsvOptionsDialog, UtdExportDialog, SpiceModelDialog):
        monkeypatch.setattr(dialog, "exec", separate)
    monkeypatch.setattr(report_options_dialog, "ask_report_options", lambda *_a, **_k: (
        report_options_dialog.ReportOptions(sections=set(SECTION_IDS), language="en")))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(out))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda _parent, _title, name="", *_a, **_k: (
        str(out / (Path(name).name or "one.csv")), ""))
    return out


class TestCompare:

    @pytest.fixture
    def tab(self, folder: Path) -> CompareTab:
        """The two sections of one lamp, measured under one name."""
        lamps = load_lamps()
        tab = CompareTab(get_lamps=lambda: lamps)
        for section in (1, 2):
            tab.add_entry(_entry(section))
        tick(tab, 0, 1)
        return tab

    def _written(self, folder: Path, ending: str) -> Dict[int, Path]:
        """The two files, by the section their names say."""
        files = sorted(folder.iterdir())
        assert len(files) == 2 and {path.suffix for path in files} == {ending}
        named = {int(re.search(r"section.?(\d)", path.stem, re.IGNORECASE).group(1)): path
                 for path in files}
        assert set(named) == {1, 2}
        return named

    def test_utracer(self, tab: CompareTab, folder: Path) -> None:
        """... and each file has the readings of the section it is called by."""
        choose_export(tab, "utd.Export_utd")
        files = self._written(folder, ".utd")
        top = {section: max(float(cell) for line in path.read_text(encoding="utf-8").splitlines()[2:]
                            for cell in line.split()[1:]) for section, path in files.items()}
        assert top[2] == pytest.approx(2 * top[1], rel=0.01)

    def test_csv(self, tab: CompareTab, folder: Path) -> None:
        choose_export(tab, "csv.Export_CSV")
        for section, path in self._written(folder, ".csv").items():
            said = [line for line in path.read_text(encoding="utf-8-sig").splitlines()
                    if line.startswith(("# Tube:", "# Mode:"))]
            assert said == [f"# Tube: ECC83  ID: L1  Section: {section}  Name: scan", "# Mode: triode"]
            assert path.stem.endswith("_scan")

    def test_csv_again_into_the_same_folder(self, tab: CompareTab, folder: Path) -> None:
        """The files of the export before stay as they were."""
        choose_export(tab, "csv.Export_CSV")
        before = {path.name: path.read_bytes() for path in folder.iterdir()}
        for path in folder.iterdir():
            path.write_bytes(b"mine")
        choose_export(tab, "csv.Export_CSV")
        after = {path.name: path.read_bytes() for path in folder.iterdir()}
        assert len(before) == 2 and len(after) == 4
        assert all(after[name] == b"mine" for name in before)

    def test_spice(self, tab: CompareTab, folder: Path) -> None:
        """The subcircuit is called after its file."""
        choose_export(tab, "msg.Spice_export")
        for section, path in self._written(folder, ".sub").items():
            assert re.search(rf"^\.SUBCKT \S*section{section}\b", path.read_text(encoding="utf-8"),
                             re.IGNORECASE | re.MULTILINE)

    def test_a_report(self, tab: CompareTab, folder: Path) -> None:
        choose_export(tab, "msg.Export_PDF")
        self._written(folder, ".pdf")


class TestTheMainPlot:

    @staticmethod
    def _show(window: MainWindow, *entries: Dict) -> None:
        shown = dict(enumerate(entries, start=1))
        window._on_compare_show_main_plot(
            [dict(point, series_id=sid, lamp_type=entry["lamp_type"], lamp_id=entry["lamp_id"])
             for sid, entry in shown.items() for point in entry["points"]],
            {sid: entry["lamp_id"] for sid, entry in shown.items()}, {},
            {sid: True for sid in shown}, {sid: entry["data"] for sid, entry in shown.items()})

    @pytest.mark.parametrize("sections, names", [
        ((1, 2), ["ECC83_L1_section1.utd", "ECC83_L1_section2.utd"]), ((2,), ["ECC83_section2.utd"])],
        ids=["both", "one"])
    def test_utracer(self, window: MainWindow, folder: Path, sections, names) -> None:
        self._show(window, *map(_entry, sections))
        assert trigger_menu_action(window.menuBar(), t("menu.Export_uTracer"))
        assert sorted(path.name for path in folder.iterdir()) == names

    def test_csv(self, window: MainWindow, folder: Path) -> None:
        self._show(window, _entry(2))
        assert trigger_menu_action(window.menuBar(), t("csv.Export_CSV"))
        (path,) = folder.iterdir()
        said = path.read_text(encoding="utf-8-sig").splitlines()
        assert "  Section: 2  " in said[1] and "# Date: 2026-12-01T10:00:00" in said
        assert [line for line in said if line.startswith("# Mode:")] == ["# Mode: triode"]


class TestTheNames:

    def test_a_tube_of_one_section_is_not_named_by_it(self) -> None:
        """Its records say "anode 1", as those of a double tube do."""
        entries = [_entry(1, tube=SINGLE, lamp_id=lamp_id, mode=TOPOLOGY_PENTODE) for lamp_id in ("L1", "L2")]
        assert measurement_stems(entries, _lamp_of) == ["EL84_L1", "EL84_L2"]
        assert utd_stems(entries[:1], _lamp_of) == ["EL84"]
        # (with a sign no file can have: "there is no such file or folder")
        assert utd_stems([{**entries[0], "lamp_type": "EL84/6BQ5"}], lambda _entry: None) == ["EL84_6BQ5"]
        assert section_of_two(entries[0], 1) is None

    def test_a_tube_nobody_has_a_card_of(self) -> None:
        """Its second section tells that there are two of them."""
        entries = [_entry(section, tube="6N99") for section in (1, 2)]
        assert measurement_stems(entries, _lamp_of) == ["6N99_L1", "6N99_L1_section2"]

    def test_two_measurements_of_one_section_go_by_more(self) -> None:
        """... by their names, and by their time where these are the same."""
        named = [_entry(1, name="morning"), _entry(1, name="evening")]
        assert measurement_stems(named, _lamp_of) == [
            "ECC83_L1_section1_morning", "ECC83_L1_section1_evening"]
        timed = [_entry(1), _entry(1, when="2026-12-02T10:00:00"), _entry(2)]
        assert measurement_stems(timed, _lamp_of) == [
            "ECC83_L1_section1_scan_2026-12-01T10_00_00", "ECC83_L1_section1_scan_2026-12-02T10_00_00",
            "ECC83_L1_section2"]

    def test_two_names_that_differ_in_case_are_one_file(self) -> None:
        entries = [_entry(1, lamp_id="a1", name="x"), _entry(1, lamp_id="A1", name="y")]
        assert measurement_stems(entries, _lamp_of) == ["ECC83_a1_section1_x", "ECC83_A1_section1_y"]
