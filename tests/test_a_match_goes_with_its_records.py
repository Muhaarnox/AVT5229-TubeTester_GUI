"""A match holds no longer than the measurements it was made of.

With its records deleted, the groups stayed: the summary listed lamps that
were nowhere in the table, and the certificate button would issue a document
of them. A group that lost a tube is none any more -- its distance was of them
all -- and what is left of it stands among the tubes without one, with a word
why; with nothing left there is no match. A file loaded again is another
measurement, too, and the plot shows it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import pytest
from PySide6.QtCore import Qt

from app.compare_tab import CompareTab
from app.compare_table import _COL_COLOR, _COL_GRP, _COL_SHOW
from app.health_history import FILTER_ALL, FILTER_UNMATCHED
from app.health_tab import HealthTab
from app.match_panel import TAKEN_MARK
from i18n_setup import t
from lm19.constants import TOPOLOGY_PENTODE
from lm19.io_utils import lamp_key
from lm19.tube_matching import ANCHOR_ERR_NOT_CHOSEN, MATCH_MODE_GROUPS, MATCH_MODE_SIMILAR
from tests._plots import curves_on
from tests._tubes_to_match import (
    IA_MA,
    S_MA_V,
    anode_current,
    compare_tab,
    groups,
    health_record,
    health_tab,
    match_all,
    measurement,
    of_the_store,
    said_of,
    saved_rows,
    scan,
    srk_alone,
    summary,
)

pytestmark = pytest.mark.usefixtures("qapp")

# two pairs and a tube too far from either of them
BOX = {"L1": 1.00, "L2": 1.01, "L3": 1.30, "L4": 1.31, "L5": 0.60}


class TestInTheHistoryOfHealth:

    @pytest.fixture
    def disk(self) -> List[Dict]:
        return [health_record(lamp, IA_MA * k, S_MA_V * k, day=day)
                for day, (lamp, k) in enumerate(BOX.items(), start=1)]

    @pytest.fixture
    def tab(self, disk: List[Dict], monkeypatch: pytest.MonkeyPatch) -> HealthTab:
        built = health_tab(disk, monkeypatch, health_matching_max_delta=10.0)
        match_all(built)
        assert groups(built) == [["L3", "L4"], ["L1", "L2"]]
        yield built
        built.close()

    def _delete(self, tab: HealthTab, disk: List[Dict], *lamps: str) -> None:
        """The records go from the disk, and the history is read again."""
        disk[:] = [entry for entry in disk if entry["lamp_id"] not in lamps]
        tab.history.reload()

    def test_a_group_that_lost_a_tube_is_no_group(
            self, tab: HealthTab, disk: List[Dict], tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._delete(tab, disk, "L1")
        assert groups(tab) == [["L3", "L4"]]
        assert "L1" in said_of("L2", summary(tab))
        assert "removed" in said_of("L2", summary(tab))
        rows = saved_rows(tab, tmp_path, monkeypatch)
        assert [row["Lamp ID"] for row in rows] == [
            *[record.lamp_id for record in tab.matching.result.groups[0].records], "L2", "L5"]
        # 4 lamps by 4 measurements are what the match is of by now
        assert t("health.match_Lamps_found", count=4, total=4) in summary(tab)

    def test_what_was_said_by_the_one_that_went_is_said_no_more(
            self, tab: HealthTab, disk: List[Dict]) -> None:
        """L5 came the nearest to L1; it may well be the pair of L2 now."""
        assert "L1" in said_of("L5", summary(tab)) and "Max Δ" in said_of("L5", summary(tab))
        self._delete(tab, disk, "L1")
        assert "removed" in summary(tab).split("L5")[1]

    def test_a_tube_whose_nearest_is_free_again_is_not_told_it_is_taken(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """X came the nearest to L2, and L2 was in a group with L1: with L1
        gone the two may be a pair."""
        disk = [health_record(lamp, IA_MA * k, S_MA_V * k, day=day)
                for day, (lamp, k) in enumerate((("L1", 1.00), ("L2", 1.01), ("X", 1.05)), start=1)]
        tab = health_tab(disk, monkeypatch)
        match_all(tab)
        assert groups(tab) == [["L1", "L2"]] and "L2" in said_of("X", summary(tab))
        self._delete(tab, disk, "L1")
        lines = [line for line in summary(tab).splitlines() if "X" in line]
        assert len(lines) == 1 and "L1 was removed" in lines[0] and "group" not in lines[0]
        tab.close()

    def test_the_filter_by_a_group_stays_while_the_group_does(
            self, tab: HealthTab, disk: List[Dict]) -> None:
        combo = tab.history.filter_group_combo
        combo.setCurrentIndex(combo.findData("g1"))
        self._delete(tab, disk, "L1")
        assert combo.currentData() == "g1"
        assert [combo.itemData(at) for at in range(combo.count())] == [
            FILTER_ALL, "g1", FILTER_UNMATCHED]
        self._delete(tab, disk, "L3")
        assert combo.currentData() == FILTER_ALL and combo.findData("g1") < 0

    def test_with_all_of_them_gone_there_is_no_match(
            self, tab: HealthTab, disk: List[Dict]) -> None:
        self._delete(tab, disk, *BOX)
        panel = tab.match_panel
        assert tab.matching.result is None
        assert not panel.certificate_btn.isEnabled() and not panel.export_btn.isEnabled()
        assert panel.group_lines() == [] and tab.history.filter_group_combo.isHidden()

    def test_a_new_test_of_a_matched_tube_leaves_the_match(
            self, tab: HealthTab, disk: List[Dict]) -> None:
        before = summary(tab)
        disk.append(health_record("L1", IA_MA * 0.9, day=20))
        tab.history.reload()
        assert groups(tab) == [["L3", "L4"], ["L1", "L2"]] and summary(tab) == before

    def test_a_ranking_goes_with_the_tube_it_is_around(
            self, tab: HealthTab, disk: List[Dict]) -> None:
        anchor = next(entry for entry in disk if entry["lamp_id"] == "L1")
        tab.matching.find_similar(anchor)
        assert groups(tab) == [["L2"]]
        self._delete(tab, disk, "L4")
        assert groups(tab) == [["L2"]] and "L4" not in summary(tab)
        self._delete(tab, disk, "L1")
        assert tab.matching.result is None
        assert tab.matching.anchor is None

    def test_a_tube_asked_about_before_is_not_asked_about_once_it_is_gone(
            self, tab: HealthTab, disk: List[Dict]) -> None:
        """Groups are on the screen, and the tube of an earlier search is
        deleted: a new search asks which, instead of missing that one."""
        tab.matching.find_similar(next(entry for entry in disk if entry["lamp_id"] == "L1"))
        modes = tab.match_panel.mode_combo
        modes.setCurrentIndex(modes.findData(MATCH_MODE_GROUPS))
        match_all(tab)
        self._delete(tab, disk, "L1")
        modes.setCurrentIndex(modes.findData(MATCH_MODE_SIMILAR))
        tab.table.clearSelection()
        match_all(tab)
        assert tab.matching.result.anchor_error == ANCHOR_ERR_NOT_CHOSEN

    def test_a_measurement_picked_for_the_match_goes_with_its_record(
            self, tab: HealthTab, disk: List[Dict], caplog: pytest.LogCaptureFixture) -> None:
        tab.matching.picks = {(lamp_key(lamp), 1): f"2026-05-0{day}T10:00:00" for day, lamp in ((1, "L1"), (2, "L2"))}
        self._delete(tab, disk, "L1")
        assert tab.matching.picks == {(lamp_key("L2"), 1): "2026-05-02T10:00:00"}
        match_all(tab)
        assert "pick" not in caplog.text


# ── on Compare ──

def _box_of_scans() -> List[Dict]:
    return of_the_store([measurement(lamp, scan(strength=k), day=day)
                         for day, (lamp, k) in enumerate(BOX.items(), start=1)])


@pytest.fixture
def tab() -> CompareTab:
    built = compare_tab(_box_of_scans())
    built.matching.max_delta_spin.setValue(10.0)
    match_all(built)
    assert sorted(groups(built)) == [["L1", "L2"], ["L3", "L4"]]
    yield built
    built.close()


def _row_of(tab: CompareTab, lamp: str) -> int:
    return next(row for row, entry in enumerate(tab.rows.entries) if entry["lamp_id"] == lamp)


def _taken_away(tab: CompareTab) -> None:
    tab.table.selectRow(_row_of(tab, "L1"))
    tab.rows.remove_selected()


def _cleaned(tab: CompareTab) -> None:
    """Its dead points went: it is not the measurement that was matched."""
    entry = tab.rows.entries[_row_of(tab, "L1")]
    entry["points"] = entry["data"]["points"] = entry["points"][:-3]
    tab.rows.render()


class TestInTheTableOfCompare:

    @pytest.mark.parametrize("away", [_taken_away, _cleaned])
    def test_a_group_that_lost_a_tube_is_no_group(
            self, away: Callable[[CompareTab], None], tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        number = next(group.number for group in tab.matching.result.groups
                      if {"L1", "L2"} == {tab.matching.entries[record.entry["_index"]]["lamp_id"]
                                          for record in group.records})
        away(tab)
        assert groups(tab) == [["L3", "L4"]]
        why = said_of("L2", summary(tab))
        assert "L1" in why and "removed or changed" in why
        assert tab.table.item(_row_of(tab, "L2"), _COL_GRP).toolTip() == why
        assert tab.rows.filter_group_combo.findData(f"g{number}") < 0
        rows = saved_rows(tab, tmp_path, monkeypatch)
        assert sorted(row["Lamp ID"] for row in rows) == ["L2", "L3", "L4", "L5"]

    def test_the_mark_of_a_group_goes_from_the_row_that_is_left(self, tab: CompareTab) -> None:
        fill = tab.table.item(_row_of(tab, "L2"), 2).background().color().name()
        _taken_away(tab)
        cell = tab.table.item(_row_of(tab, "L2"), _COL_GRP)
        assert cell.text() == "—"
        assert tab.table.item(_row_of(tab, "L2"), 2).background().color().name() != fill

    def test_with_all_of_them_gone_there_is_no_match(self, tab: CompareTab) -> None:
        for lamp in BOX:
            tab.table.selectRow(_row_of(tab, lamp))
            tab.rows.remove_selected()
        assert tab.matching.result is None
        assert tab.matching.summary.isHidden() and not tab.matching.clear_btn.isEnabled()
        assert tab.table.isColumnHidden(_COL_GRP) and tab.rows.filter_group_combo.isHidden()

    def test_reload_reads_other_measurements(
            self, tab: CompareTab, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.compare_files.list_measurement_entries", _box_of_scans)
        tab.files.reload()
        assert tab.matching.result is None and tab.matching.summary.isHidden()

    def test_a_tube_whose_nearest_is_free_again_is_not_told_it_is_taken(self) -> None:
        """Nor that the nearest one is gone: it is the other of its group."""
        tab = compare_tab([measurement(lamp, scan(strength=k), day=day) for day, (lamp, k) in enumerate(
            (("L1", 1.00), ("L2", 1.01), ("X", 1.05)), start=1)])
        match_all(tab)
        assert groups(tab) == [["L1", "L2"]] and "L2" in said_of("X", summary(tab))
        _taken_away(tab)
        lines = [line for line in summary(tab).splitlines() if "X" in line]
        assert len(lines) == 1 and "L1 was removed" in lines[0] and "group" not in lines[0]
        tab.close()

    def test_the_sort_of_a_column_changes_nothing(self, tab: CompareTab) -> None:
        """Nor for a lamp in it whose record has no points at all."""
        tab.add_entry(srk_alone("L6", day=6))
        match_all(tab)
        assert said_of("L6", summary(tab)) == t("compare.match_Apart_no_curves")
        before = summary(tab)
        for column in (2, 2, _COL_GRP):
            tab.rows.sort_by(column)
        assert summary(tab) == before and len(groups(tab)) == 2

    def test_nor_do_new_rows(self, tab: CompareTab) -> None:
        before = summary(tab)
        tab.add_entry(measurement("L9", scan(), day=9))
        assert summary(tab) == before

    def test_a_ranking_goes_with_the_tube_it_is_around(self, tab: CompareTab) -> None:
        tab.matching.find_similar(_row_of(tab, "L1"))
        tab.table.selectRow(_row_of(tab, "L4"))
        tab.rows.remove_selected()
        assert groups(tab) == [["L2"]] and "L4" not in summary(tab)
        _taken_away(tab)
        assert tab.matching.result is None


class TestAFileLoadedAgain:

    @pytest.fixture
    def loaded(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
        """The tab with a file of two lamps in it, both ticked and matched,
        and what writes the file and loads it."""
        path = tmp_path / "two.json"
        monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getOpenFileName",
                            staticmethod(lambda *_a, **_k: (str(path), "")))
        tab = compare_tab([])

        def load(**strengths: float) -> CompareTab:
            path.write_text(json.dumps([
                {"tube_type": "EL84", "lamp_id": lamp, "timestamp": "2026-05-01",
                 "scan": {"ug2_mode": TOPOLOGY_PENTODE}, "points": scan(strength=k)}
                for lamp, k in strengths.items()]), encoding="utf-8")
            tab.files.load_a_file()
            return tab

        load(A=1.0, B=1.02)
        for row in range(2):
            tab.table.item(row, _COL_SHOW).setCheckState(Qt.CheckState.Checked)
        tab.table.item(0, _COL_COLOR).setText("#123456")
        match_all(tab)
        assert groups(tab) == [["A", "B"]]
        yield load
        tab.close()

    def _highest(self, tab: CompareTab) -> float:
        """The most any curve of the plot shows, mA."""
        return max(float(max(curve.y)) for curve in curves_on(tab.curves.plot))

    def _ticked(self, tab: CompareTab) -> List[str]:
        return [tab.rows.entries[row]["lamp_id"] for row in range(tab.table.rowCount())
                if tab.table.item(row, _COL_SHOW).checkState() == Qt.CheckState.Checked]

    def test_the_new_measurement_keeps_the_tick_and_the_colour_and_is_drawn(
            self, loaded: Callable[..., CompareTab]) -> None:
        top = anode_current(300.0, -1.0)
        tab = loaded(A=2.0, B=1.02)
        assert self._ticked(tab) == ["A", "B"]
        assert tab.table.item(0, _COL_COLOR).text() == "#123456"
        assert self._highest(tab) == pytest.approx(2.0 * top, rel=1e-3)

    def test_the_match_was_of_the_measurement_before(
            self, loaded: Callable[..., CompareTab]) -> None:
        tab = loaded(A=2.0, B=1.02)
        assert groups(tab) == []
        assert "A was removed or changed" in said_of("B", summary(tab))

    def test_a_file_that_reads_as_it_did_changes_nothing(
            self, loaded: Callable[..., CompareTab]) -> None:
        tab = loaded(A=1.0, B=1.02)
        assert groups(tab) == [["A", "B"]] and self._ticked(tab) == ["A", "B"]
        marks = [tab.table.item(row, column).text() for row in range(2)
                 for column in range(tab.table.columnCount())]
        assert marks.count(TAKEN_MARK) == 2

    def test_a_measurement_the_file_does_not_hold_any_more_leaves_the_plot(
            self, loaded: Callable[..., CompareTab]) -> None:
        tab = loaded(B=1.02)
        assert [entry["lamp_id"] for entry in tab.rows.entries] == ["B"]
        assert self._highest(tab) == pytest.approx(1.02 * anode_current(300.0, -1.0), rel=1e-3)
