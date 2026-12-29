"""The matrix of a CSV export has the levels a scan was taken at.

Its rows and columns were made of the readings: the instrument reads the same
250 V as 249 on one curve and as 250 on the next, and the same grid a few
hundredths apart. A scan of 3 screens, 7 grids and 26 anode voltages came out
as a dozen matrices, half of their cells empty and some readings in two of
them; one with the screen on the anode - as a matrix of one column for every
anode voltage.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QMenu

from app.compare_tab import CompareTab
from app.exports.tables import CsvOptionsDialog
from app.main_window import MainWindow
from i18n_setup import t
from lm19.constants import (
    MW_PER_W, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.csv_export import MATRIX_IA, MATRIX_IG2, MATRIX_PA, format_matrix
from lm19.plotting.grouping import build_curves_2d, level_tables
from tests._main_window import trigger_menu_action


def _levels(start: float, stop: float, step: float) -> List[float]:
    return [round(start + i * step, 3) for i in range(round((stop - start) / step) + 1)]


UA, UG1, UG2 = _levels(50, 300, 10), _levels(-14, -2, 2), _levels(200, 300, 50)


def _current(ua: float, ug1: float, ug2: float) -> float:
    """Another one at every setpoint of a scan."""
    return round(1.0 + ua / 10 + (ug1 + 20) * 3 + ug2 / 7, 3)


def _scan(mode: str, ua: Sequence[float] = UA, ug1: Sequence[float] = UG1,
          ug2: Sequence[float] = UG2, away: float = 0.0) -> List[Dict]:
    """The points of a scan as the instrument reads them: an anode a volt low
    here and there, a grid some hundredths low, a screen of its own noise."""
    points = []
    screens = ug2 if mode == TOPOLOGY_PENTODE else [None]
    for screen in screens:
        for j, grid in enumerate(ug1):
            for i, anode in enumerate(ua):
                k = i + 5 * j
                stands = {TOPOLOGY_PENTODE: screen, TOPOLOGY_TRIODE_CONNECTED: anode + away}.get(mode)
                point = {"ua": anode - (1.0 if k % 3 == 0 else 0.0), "ug1": grid - 0.03 - 0.01 * (k % 6),
                         "ia": _current(anode, grid, screen or 0.0), "uh": 6.3, "ih": 0.76}
                if stands is not None:
                    point.update(ug2=stands - (k % 2), ig2=round(_current(anode, grid, stands) / 10, 3))
                points.append(point)
    return points


class _Block(NamedTuple):
    head: str
    ua: List[float]
    rows: Dict[float, List[Optional[float]]]


def _blocks(text: str, separator: str = ";") -> List[_Block]:
    """The matrices of a file. (One by semicolons has a decimal comma.)"""
    def figure(cell: str) -> float:
        return float(cell.replace(",", "."))

    blocks: List[_Block] = []
    head = ""
    for line in text.splitlines():
        if re.match(r"# (Ia|Ig2|Pa) ", line):
            head = line
        elif line.startswith("Ua:"):
            blocks.append(_Block(head, [figure(cell) for cell in line.split(separator)[1:]], {}))
        elif line.startswith("Ug1="):
            level, *cells = line.split(separator)
            blocks[-1].rows[figure(level[4:])] = [figure(cell) if cell else None for cell in cells]
    return blocks


class TestTheMatrix:

    def test_of_a_pentode_is_one_for_every_screen_and_full(self) -> None:
        blocks = _blocks(format_matrix(_scan(TOPOLOGY_PENTODE), mode=TOPOLOGY_PENTODE))
        assert len(blocks) == len(UG2)
        for screen, block in zip(UG2, blocks):
            named = float(re.search(r"at Ug2=([\d.]+)V", block.head).group(1))
            assert abs(named - screen) <= 1.0
            assert [abs(a - b) <= 1.0 for a, b in zip(block.ua, UA)] == [True] * len(UA)
            assert list(block.rows) == sorted(block.rows) and len(block.rows) == len(UG1)
            for grid, row in zip(UG1, block.rows.values()):
                assert row == [_current(anode, grid, screen) for anode in UA], (screen, grid)

    @pytest.mark.parametrize("mode, away, says", [
        (TOPOLOGY_TRIODE, 0.0, ""), (TOPOLOGY_TRIODE_CONNECTED, 0.0, "at Ug2=Ua"),
        (TOPOLOGY_TRIODE_CONNECTED, 15.0, "at Ug2=Ua+15V")])
    def test_of_a_tube_without_a_screen_of_its_own_is_one(
            self, mode: str, away: float, says: str) -> None:
        """A screen on the anode reads another voltage at every point."""
        (block,) = _blocks(format_matrix(_scan(mode, away=away), mode=mode))
        assert block.head.removeprefix("# Ia (mA)").strip() == says
        assert len(block.ua) == len(UA)
        assert [row == [_current(anode, grid, 0.0) for anode in UA]
                for grid, row in zip(UG1, block.rows.values())] == [True] * len(UG1)

    def test_steps_finer_than_the_plots_tell_apart_are_kept_apart(self) -> None:
        """A grid by 0.2 V and an anode by 2 V: two setpoints in one cell would
        be a reading lost."""
        ua, ug1 = _levels(100, 130, 2), _levels(-3, -1, 0.2)
        points = [{"ua": anode, "ug1": grid, "ug2": 250.0, "ia": _current(anode, grid, 250.0)}
                  for grid in ug1 for anode in ua]
        (block,) = _blocks(format_matrix(points, mode=TOPOLOGY_PENTODE))
        assert (len(block.rows), len(block.ua)) == (len(ug1), len(ua))
        assert None not in [cell for row in block.rows.values() for cell in row]

    def test_repeated_readings_are_a_mean_and_are_said_to_be(self) -> None:
        points = [{"ua": 100.0, "ug1": -8.0, "ia": ia} for ia in (10.0, 11.0)] + [
            {"ua": 200.0, "ug1": -8.0, "ia": 20.0}]
        text = format_matrix(points, mode=TOPOLOGY_TRIODE)
        (block,) = _blocks(text)
        assert block.rows == {-8.0: [10.5, 20.0]}
        assert "# the mean of repeated readings in 1 cell(s)" in text.splitlines()
        assert "mean" not in format_matrix(points[1:], mode=TOPOLOGY_TRIODE)

    def test_a_reading_that_is_not_there_is_no_zero(self) -> None:
        points = [{"ua": ua, "ug1": -8.0, "ug2": 250.0, "ia": 40.0, **more} for ua, more in (
            (100.0, {"ig2": 5.0}), (200.0, {}))]
        (block,) = _blocks(format_matrix(points, mode=TOPOLOGY_PENTODE, parameter=MATRIX_IG2))
        assert block.rows == {-8.0: [5.0, None]}

    @pytest.mark.parametrize("parameter, value", [
        (MATRIX_IA, lambda point: point["ia"]), (MATRIX_IG2, lambda point: point["ig2"]),
        (MATRIX_PA, lambda point: point["ua"] * point["ia"] / MW_PER_W)])
    def test_each_quantity_is_that_of_its_point(self, parameter: str, value: Callable) -> None:
        points = _scan(TOPOLOGY_PENTODE, ua=[100.0, 200.0], ug1=[-8.0], ug2=[250.0])
        (block,) = _blocks(format_matrix(points, mode=TOPOLOGY_PENTODE, parameter=parameter))
        assert next(iter(block.rows.values())) == [pytest.approx(value(point), abs=1e-3) for point in points]

    def test_its_rows_are_the_curves_of_the_plot(self) -> None:
        """One grouping for what is drawn and what is written."""
        points = [dict(point, series_id=0) for point in _scan(TOPOLOGY_PENTODE)]
        curves = build_curves_2d(points)
        tables = level_tables(points, own_screen=True)
        assert len(curves) == sum(len(table.ug1) for table in tables) == len(UG1) * len(UG2)

    def test_a_scan_without_points_has_none(self) -> None:
        assert level_tables([], own_screen=True) == level_tables([], own_screen=False) == []


# ── from the button to the file ──

@pytest.fixture
def matrix_asked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The options of the export: a matrix; where its file goes."""
    def exec_(dialog: CsvOptionsDialog) -> int:
        dialog.rb_matrix.setChecked(True)
        if dialog.rb_separate is not None:
            dialog.rb_separate.setChecked(True)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(CsvOptionsDialog, "exec", exec_)
    folder = tmp_path / "out"
    folder.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(folder / "m.csv"), ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(folder))
    return folder


def _entry(mode: str, lamp_id: str = "L1") -> Dict:
    points = _scan(mode)
    return {"lamp_type": "EL84", "lamp_id": lamp_id, "name": mode, "timestamp": "2026-12-01T10:00:00",
            "points": points, "data": {"scan": {"ug2_mode": mode}, "points": points,
                                       "timestamp": "2026-12-01T10:00:00"}}


MODES: Tuple[Tuple[str, int], ...] = ((TOPOLOGY_PENTODE, len(UG2)), (TOPOLOGY_TRIODE_CONNECTED, 1))


def tick(tab: CompareTab, *rows: int) -> None:
    """Tick these rows of the table and no others."""
    for row in range(tab.table.rowCount()):
        tab.table.item(row, 0).setCheckState(
            Qt.CheckState.Checked if row in rows else Qt.CheckState.Unchecked)


def choose_export(tab: CompareTab, key: str) -> None:
    """Choose an item of the "Export" button."""
    (action,) = [action for menu in tab.findChildren(QMenu) for action in menu.actions()
                 if action.text() == t(key)]
    action.trigger()


class TestTheFile:

    @pytest.fixture
    def tab(self, told: List[tuple]) -> CompareTab:
        tab = CompareTab()
        for number, (mode, _blocks_of) in enumerate(MODES, start=1):
            tab.add_entry(_entry(mode, f"L{number}"))
        return tab

    @pytest.mark.parametrize("row", range(len(MODES)), ids=[mode for mode, _count in MODES])
    def test_of_one_measurement_of_compare(self, tab: CompareTab, matrix_asked: Path, row: int) -> None:
        mode, count = MODES[row]
        tick(tab, row)
        assert [entry["name"] for entry in tab.rows.ticked()] == [mode]
        choose_export(tab, "csv.Export_CSV")
        (path,) = matrix_asked.iterdir()
        blocks = _blocks(path.read_text(encoding="utf-8-sig"))
        assert [len(block.rows) for block in blocks] == [len(UG1)] * count

    def test_of_each_of_several_in_its_own_mode(self, tab: CompareTab, matrix_asked: Path) -> None:
        tick(tab, 0, 1)
        choose_export(tab, "csv.Export_CSV")
        found = {path.stem: len(_blocks(path.read_text(encoding="utf-8-sig")))
                 for path in matrix_asked.iterdir()}
        assert found == {f"EL84_L{number}_{mode}": count
                         for number, (mode, count) in enumerate(MODES, start=1)}

    @pytest.mark.parametrize("mode, count", MODES)
    def test_of_what_stands_on_the_main_plot(
            self, window: MainWindow, matrix_asked: Path, told: List[tuple],
            mode: str, count: int) -> None:
        entry = _entry(mode)
        window._on_compare_show_main_plot(
            [dict(point, series_id=1, lamp_type="EL84", lamp_id="L1") for point in entry["points"]],
            {1: "EL84 L1"}, {}, {1: mode != TOPOLOGY_PENTODE}, {1: entry["data"]})
        assert trigger_menu_action(window.menuBar(), t("csv.Export_CSV"))
        (path,) = matrix_asked.iterdir()
        assert len(_blocks(path.read_text(encoding="utf-8-sig"))) == count
