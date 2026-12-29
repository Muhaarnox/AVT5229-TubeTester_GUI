"""What the filter fields beside a table say is what the table shows.

The history of Health and the table of Compare are filled anew by many
things: a new test, the Reload button, a header, a row taken away, a match
cleared, another tube. A table filled anew has every row in sight — or, in
Health, the rows hidden BY PLACE, whatever stands there now — while the
fields beside it still say "Weak" or "EL84": the rows read there, and the
"visible" rows a match takes, were not the ones asked for.

The records are given indices, names and connections such that every filter
keeps rows of its own, and each way to fill a table puts a row on top: the
rows hidden by place are then the wrong ones.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import inspect
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox, QTableWidget

import app.compare_tab as compare_tab
from app import compare_files, compare_table
import app.health_tab as health_tab
from app import health_history_table
from app.compare_tab import CompareTab
from app.health_history import (
    COL_GRP,
    COL_SEL,
    FILTER_ALL,
    FILTER_UNMATCHED,
    table_to_tsv,
)
from app.health_tab import HealthTab
from app.match_panel import (
    MATCH_SOURCE_ALL,
    MATCH_SOURCE_SELECTED,
    MATCH_SOURCE_VISIBLE,
    TAKEN_MARK,
)
from i18n_setup import available_locales, locale_override, t, translator_for
from lm19.app_config import AppConfig
from lm19.config import LampConfig, load_lamps
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.health import HEALTH_VERDICT_WEAK
from lm19.io_utils import write_json
from lm19.label_formats import NO_VALUE
from lm19.tube_matching import SECTIONS_BOTH, SECTIONS_MEAN
from tests.test_compare_matches_lamps_not_measurements import (
    _tied,
    _tied_points,
)
from tests._health_rig import make_health_tab
from tests._match_shelf import SHELF, shelf_entry
from tests._tubes_to_match import of_the_store

APP_DIR = Path(health_tab.__file__).resolve().parent
TUBE, OTHER_TUBE = "EL84", "ECC83"


def _rows_in_sight(table: QTableWidget) -> List[int]:
    return [row for row in range(table.rowCount())
            if not table.isRowHidden(row)]


# ── the history of Health ───────────────────────────────────────────────

# lamp: (index, connection)
HISTORY = {
    "a": (95.0, TOPOLOGY_PENTODE),
    "b": (60.0, TOPOLOGY_TRIODE_CONNECTED),
    "c": (80.0, TOPOLOGY_TRIODE_CONNECTED),
    "d": (58.0, TOPOLOGY_PENTODE),
}
NEW_ON_TOP = {"n": (97.0, TOPOLOGY_PENTODE)}
# what another tube was measured like: weak ones of both connections, so
# that no filter leaves its history empty by itself
OF_ANOTHER_TUBE = {
    "x": (99.0, TOPOLOGY_PENTODE),
    "ad": (57.0, TOPOLOGY_TRIODE_CONNECTED),
    "z": (56.0, TOPOLOGY_PENTODE),
}
_CFG = AppConfig()
WEAK_FROM = _CFG.health_verdict_weak_min
WEAK_BELOW = _CFG.health_verdict_good_min


def _record(lamp: str, index: float, mode: str, day: int,
            tube: str = TUBE) -> Dict:
    record = shelf_entry(lamp, None, SHELF["A"][0], mode=mode,
                         when=f"2026-03-{day:02d}T10:00:00",
                         health={"index": index})
    record["tube_type"] = tube
    record["_file_path"] = f"{lamp}.json"
    return record


def _records(of: Dict[str, Any], tube: str = TUBE,
             first_day: int = 1) -> List[Dict]:
    return [_record(lamp, index, mode, first_day + at, tube)
            for at, (lamp, (index, mode)) in enumerate(of.items())]


def _choose(combo: Any, data: object) -> None:
    at = combo.findData(data)
    assert at >= 0, f"{data!r} is not offered"
    combo.setCurrentIndex(at)


# field of the tab: (how it is set, which records it keeps)
HEALTH_FILTERS: Dict[str, Any] = {
    "filter_search": (
        lambda tab: tab.history.filter_search.setText("a|d"),
        lambda lamp, index, mode: "a" in lamp or "d" in lamp),
    "filter_mode_combo": (
        lambda tab: _choose(tab.history.filter_mode_combo, TOPOLOGY_TRIODE_CONNECTED),
        lambda lamp, index, mode: mode == TOPOLOGY_TRIODE_CONNECTED),
    "filter_verdict_combo": (
        lambda tab: _choose(tab.history.filter_verdict_combo, HEALTH_VERDICT_WEAK),
        lambda lamp, index, mode: WEAK_FROM <= index < WEAK_BELOW),
}


@pytest.fixture
def disk(monkeypatch: pytest.MonkeyPatch) -> Dict[str, List[Dict]]:
    """The records of every tube type, as the files would give them."""
    stored = {TUBE: _records(HISTORY),
              OTHER_TUBE: _records(OF_ANOTHER_TUBE, OTHER_TUBE, 10)}
    monkeypatch.setattr(health_history_table, "list_health_entries",
                        lambda tube: list(stored.get(tube, [])))
    return stored


@pytest.fixture
def lamps() -> List[LampConfig]:
    cards = {lamp.tube_type: lamp for lamp in load_lamps()}
    return [cards[TUBE], cards[OTHER_TUBE]]


@pytest.fixture
def health(disk: Dict[str, List[Dict]],
           lamps: List[LampConfig]) -> Iterator[HealthTab]:
    tab = make_health_tab()
    tab.ctx.get_lamps = lambda: lamps
    tab.refresh_lamps()
    assert tab.tube_combo.currentText() == TUBE
    yield tab
    tab.close()


def _history_in_sight(tab: HealthTab) -> List[str]:
    """The lamps of the rows in sight, by name."""
    return sorted(
        tab.table.item(row, 0).data(Qt.ItemDataRole.UserRole)["lamp_id"]
        for row in _rows_in_sight(tab.table))


def _a_new_test(tab: HealthTab, disk: Dict[str, List[Dict]]) -> str:
    disk[TUBE][:0] = _records(NEW_ON_TOP, first_day=9)
    tab.history.reload()            # what a saved measurement ends with
    return TUBE


def _the_reload_button(tab: HealthTab, disk: Dict[str, List[Dict]]) -> str:
    disk[TUBE][:0] = _records(NEW_ON_TOP, first_day=9)
    tab.history.reload_btn.click()
    return TUBE


def _a_letter_of_the_lamp_id(tab: HealthTab,
                             disk: Dict[str, List[Dict]]) -> str:
    tab.history.entries[:0] = _records(NEW_ON_TOP, first_day=9)
    tab.lamp_id_edit.setText("L")
    return TUBE


def _the_match_cleared(tab: HealthTab, disk: Dict[str, List[Dict]]) -> str:
    disk[TUBE][:0] = _records(NEW_ON_TOP, first_day=9)
    tab.match_panel.clear_requested.emit()
    return TUBE


def _another_tube(tab: HealthTab, disk: Dict[str, List[Dict]]) -> str:
    tab.tube_combo.setCurrentText(OTHER_TUBE)
    return OTHER_TUBE


WAYS_TO_FILL_THE_HISTORY = (
    _a_new_test, _the_reload_button, _a_letter_of_the_lamp_id,
    _the_match_cleared, _another_tube)


class TestTheHistoryOfHealth:

    def test_every_filter_field_is_tried_here(self, health: HealthTab) -> None:
        """The fields are the history's own list: the lamp list narrows the
        rows themselves, the group list needs a match (below)."""
        fields = {name for name in vars(health.history) if name.startswith("filter_")}
        assert fields == set(HEALTH_FILTERS) | {"filter_lamp_combo",
                                                "filter_group_combo"}

    @pytest.mark.parametrize("field", HEALTH_FILTERS)
    @pytest.mark.parametrize("fill", WAYS_TO_FILL_THE_HISTORY)
    def test_the_rows_in_sight_are_those_the_field_asks_for(
            self, health: HealthTab, disk: Dict[str, List[Dict]],
            fill: Callable[..., str], field: str) -> None:
        set_it, keeps = HEALTH_FILTERS[field]
        set_it(health)
        before = _history_in_sight(health)
        assert before == sorted(
            lamp for lamp, (index, mode) in HISTORY.items()
            if keeps(lamp, index, mode))

        tube = fill(health, disk)
        shown = {r["lamp_id"]: (r["health"]["index"],
                                r["conditions"]["ug2_mode"])
                 for r in health.history.entries}
        assert len(shown) == (len(OF_ANOTHER_TUBE) if tube == OTHER_TUBE
                              else len(HISTORY) + 1)
        assert _history_in_sight(health) == sorted(
            lamp for lamp, (index, mode) in shown.items()
            if keeps(lamp, index, mode))
        assert _history_in_sight(health), "an empty answer proves nothing"

    def test_one_lamp_of_the_list_is_filtered_too(
            self, health: HealthTab) -> None:
        """The rows of one lamp stand where others stood before."""
        _choose(health.history.filter_verdict_combo, HEALTH_VERDICT_WEAK)
        _choose(health.history.filter_lamp_combo, "d")
        assert _history_in_sight(health) == ["d"]
        _choose(health.history.filter_lamp_combo, "a")
        assert _history_in_sight(health) == []

    @pytest.mark.parametrize("order", (Qt.SortOrder.AscendingOrder,
                                       Qt.SortOrder.DescendingOrder))
    def test_a_header_moves_the_rows_with_what_hides_them(
            self, health: HealthTab, order: Qt.SortOrder) -> None:
        _choose(health.history.filter_verdict_combo, HEALTH_VERDICT_WEAK)
        for column in range(health.table.columnCount()):
            health.table.sortItems(column, order)
            assert _history_in_sight(health) == ["b", "d"], column


# ── a match of Health in the filter of groups ───────────────────────────

def _alike(lamp: str, day: int, figures: Any, an: Any = None,
           tube: str = TUBE) -> Dict:
    record = shelf_entry(lamp, an, figures, mode=TOPOLOGY_TRIODE,
                         when=f"2026-04-{day:02d}T1{an or 0}:00:00")
    record["tube_type"] = tube
    record["_file_path"] = f"{lamp}{an or ''}.json"
    return record


def _one_row_a_lamp(tube: str = TUBE, names: str = "ABCD") -> List[Dict]:
    return [_alike(name, at + 1, SHELF[lamp][0], tube=tube)
            for at, (name, lamp) in enumerate(zip(names, SHELF))]


def _two_rows_a_lamp() -> List[Dict]:
    return [_alike(lamp, at + 1, SHELF[lamp][an - 1], an)
            for at, lamp in enumerate(SHELF) for an in (1, 2)]


def _match(tab: HealthTab, **other: object) -> None:
    tab.matching.run(replace(tab.match_panel.get_config(), **other))


def _groups(tab: HealthTab) -> List[List[str]]:
    assert tab.matching.result is not None
    return [sorted(record.lamp_id for record in group.records)
            for group in tab.matching.result.groups]


def _marks(tab: HealthTab) -> List[str]:
    """What the two columns of a match say, row by row."""
    return [tab.table.item(row, column).text()
            for row in range(tab.table.rowCount())
            for column in (COL_SEL, COL_GRP)
            if tab.table.item(row, column) is not None]


class TestTheGroupsOfAMatchInTheHistory:

    @pytest.fixture
    def matched(self, health: HealthTab,
                disk: Dict[str, List[Dict]]) -> HealthTab:
        disk[TUBE] = _one_row_a_lamp()
        disk[OTHER_TUBE] = _one_row_a_lamp(OTHER_TUBE, "wxyz")
        health.history.reload()
        _match(health)
        assert len(_groups(health)) == 2
        _choose(health.history.filter_group_combo, "g1")
        assert _history_in_sight(health) == _groups(health)[0]
        return health

    def test_a_new_test_leaves_the_group_in_sight(
            self, matched: HealthTab, disk: Dict[str, List[Dict]]) -> None:
        disk[TUBE][:0] = [_alike("N", 9, SHELF["A"][0])]
        matched.history.reload()
        assert _history_in_sight(matched) == _groups(matched)[0]

    @pytest.mark.parametrize("hide_inactive", (False, True))
    def test_the_history_of_another_tube_is_not_empty(
            self, matched: HealthTab, hide_inactive: bool) -> None:
        """The groups are of lamps that history does not hold: by one of
        them, or by "hide those not matched", it showed no row at all."""
        matched.match_panel.hide_inactive_cb.setChecked(hide_inactive)
        matched.tube_combo.setCurrentText(OTHER_TUBE)
        assert _history_in_sight(matched) == list("wxyz")
        assert matched.matching.result is None
        assert matched.history.filter_group_combo.isHidden()
        assert matched.history.filter_group_combo.currentData() == FILTER_ALL

    def test_the_lamp_list_read_anew_is_no_other_tube(
            self, matched: HealthTab) -> None:
        groups = _groups(matched)
        matched.refresh_lamps()
        assert matched.matching.result is not None
        assert _history_in_sight(matched) == groups[0]

    def test_the_panel_without_a_match_says_what_it_said_before_one(
            self, health: HealthTab, disk: Dict[str, List[Dict]]) -> None:
        """Cleared, it called the match it had just shown too short of
        measurements, and kept its count."""
        panel = health.match_panel

        def said() -> List[str]:
            return [panel.info_label.text(), panel.conditions_label.text(),
                    panel.summary_info.text(), *panel.group_lines()]

        disk[TUBE] = _one_row_a_lamp()
        health.history.reload()
        at_first = said()
        _match(health)
        assert said() != at_first
        panel.clear_requested.emit()
        assert said() == at_first
        assert not panel.clear_btn.isEnabled()

    @pytest.mark.parametrize("source, how_many", (
        (MATCH_SOURCE_SELECTED, "health.match_Source_selected"),
        (MATCH_SOURCE_VISIBLE, "health.match_Source_filtered")))
    def test_a_match_of_no_rows_leaves_nothing_of_the_one_before(
            self, matched: HealthTab, source: str, how_many: str) -> None:
        matched.table.clearSelection()
        if source == MATCH_SOURCE_VISIBLE:
            matched.history.filter_search.setText("no such lamp")
            assert _history_in_sight(matched) == []
        _match(matched, source=source)
        matched.history.filter_search.clear()

        panel = matched.match_panel
        assert t("health.match_No_data") in "\n".join(panel.group_lines())
        assert panel.info_label.text() == (
            t("health.match_Lamps_found", count=0, total=0)
            + f"  [{t(how_many, count=0)}]")
        assert matched.history.filter_group_combo.isHidden()
        assert _history_in_sight(matched) == list("ABCD")
        assert not any(_marks(matched))

    def test_a_pick_outlives_a_match_of_no_rows(
            self, matched: HealthTab) -> None:
        """A pick is what the user puts INTO a match, not what comes out."""
        matched.matching.picks[("A", 1)] = "2026-04-01T10:00:00"
        matched.table.clearSelection()
        _match(matched, source=MATCH_SOURCE_SELECTED)
        assert matched.matching.picks == {("A", 1): "2026-04-01T10:00:00"}

    @pytest.mark.parametrize("sections", (SECTIONS_BOTH, SECTIONS_MEAN))
    def test_a_double_tube_of_a_group_is_two_rows(
            self, health: HealthTab, disk: Dict[str, List[Dict]],
            sections: str) -> None:
        """A tube taken as a whole stands for a measurement of each of its
        sections; the group showed the later one and hid the other."""
        disk[TUBE] = _two_rows_a_lamp() + [
            _alike("E", 9, tuple(3.0 * f for f in SHELF["A"][0]), 1),
            _alike("E", 9, tuple(3.0 * f for f in SHELF["A"][1]), 2)]
        health.history.reload()
        _match(health, sections=sections, max_delta=60.0)
        groups = _groups(health)
        assert len(groups) == 2
        for number, lamps_of_it in enumerate(groups, start=1):
            _choose(health.history.filter_group_combo, f"g{number}")
            assert _history_in_sight(health) == sorted(lamps_of_it * 2)
        _choose(health.history.filter_group_combo, FILTER_UNMATCHED)
        assert _history_in_sight(health) == ["E", "E"]


# ── what "the selected rows" are ────────────────────────────────────────

class _Menu(QMenu):
    """A context menu whose last entry is chosen at once."""

    offered: List[str] = []

    def exec(self, *_args: object) -> QAction:    # noqa: A003
        type(self).offered = [a.text() for a in self.actions() if a.text()]
        return self.actions()[-1]


class TestOnlyRowsInSightAreActedOn:
    """"Select all" takes the rows a filter hides as well."""

    def _weak_ones_selected(self, tab: HealthTab) -> None:
        _choose(tab.history.filter_verdict_combo, HEALTH_VERDICT_WEAK)
        tab.table.selectAll()
        everything = {i.row() for i in
                      tab.table.selectionModel().selectedRows()}
        assert len(everything) == len(HISTORY), (
            "the hidden rows are selected too — that is the trap")

    def test_the_files_of_hidden_rows_are_not_deleted(
            self, health: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[str] = []
        deleted: List[str] = []
        monkeypatch.setattr(health_history_table, "QMenu", _Menu)
        monkeypatch.setattr(
            health_tab.QMessageBox, "question",
            lambda *args, **_k: (asked.append(args[2]),
                                 QMessageBox.StandardButton.Yes)[1])
        monkeypatch.setattr(health_history_table, "delete_health_measurement",
                            lambda path: deleted.append(path) or True)
        self._weak_ones_selected(health)
        health.history._show_the_menu(QPoint(0, 0))
        assert sorted(deleted) == ["b.json", "d.json"]
        assert _Menu.offered == [t("health.ctx_Delete_selected", count=2)]
        assert len(asked) == 1 and t("health.ctx_Delete_confirm",
                                     count=2) in asked[0]

    def test_the_question_of_many_keeps_its_buttons_on_the_screen(
            self, health: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        """Seventy lines of it were taller than the screen."""
        asked: List[str] = []
        monkeypatch.setattr(health_tab.QMessageBox, "question", lambda *args, **_k: (
            asked.append(args[2]), QMessageBox.StandardButton.No)[1])
        health.history._delete([{"timestamp": f"2026-05-{day:02d}", "lamp_id": f"L{day}", "_file_path": "x"}
                                for day in range(1, 71)])
        assert t("health.ctx_Delete_confirm", count=70) in asked[0]
        assert len(asked[0].split("\n")) < 30 and asked[0].endswith("…")

    def test_a_match_of_the_selected_rows_takes_those_in_sight(
            self, health: HealthTab) -> None:
        self._weak_ones_selected(health)
        taken = health.matching.entries_of(MATCH_SOURCE_SELECTED)
        assert sorted(e["lamp_id"] for e in taken) == ["b", "d"]

    @pytest.mark.parametrize("selected_only", (False, True))
    def test_a_copy_of_the_table_holds_those_in_sight(
            self, health: HealthTab, selected_only: bool) -> None:
        self._weak_ones_selected(health)
        lines, count = table_to_tsv(health.table, selected_only)
        assert count == 2 and len(lines) == 3

    def test_nobody_else_asks_the_selection_itself(self) -> None:
        """In a module that hides rows, the selection is asked through
        ``rows_selected_in_sight``; the panel of details, which acts on
        nothing, reads its row directly."""
        direct = {}
        for path in sorted(APP_DIR.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            calls = {node.func.attr for node in ast.walk(tree)
                     if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute)}
            if "setRowHidden" not in calls:
                continue
            for function in ast.walk(tree):
                if not isinstance(function, ast.FunctionDef):
                    continue
                asks = [node for node in ast.walk(function)
                        if isinstance(node, ast.Attribute) and node.attr in
                        ("selectedRows", "selectedIndexes", "selectedItems",
                         "selectedRanges")]
                if asks:
                    direct[f"{path.name}:{function.name}"] = len(asks)
        assert direct == {"compare_table.py:_on_selection_changed": 1}


# ── the table of Compare ────────────────────────────────────────────────

# lamp: (tube type, how much current)
TABLE = {"a": (TUBE, 1.00), "b": (OTHER_TUBE, 1.30),
         "c": (TUBE, 1.02), "d": ("6N1P", 1.32)}


def _rows_of_the_table() -> List[Dict]:
    return [_tied(lamp, scale, tube=tube)
            for lamp, (tube, scale) in TABLE.items()]


def _matchable() -> List[Dict]:
    """Two pairs of one type, and a lamp unlike them all."""
    return of_the_store([_tied("a", 1.00), _tied("b", 1.30), _tied("c", 1.02),
                         _tied("d", 1.32), _tied("e", 3.00)])


COMPARE_FILTERS: Dict[str, Any] = {
    "filter_type_combo": (
        lambda tab: _choose(tab.rows.filter_type_combo, TUBE),
        lambda entry: entry["lamp_type"] == TUBE),
    "filter_search": (
        lambda tab: tab.rows.filter_search.setText("a|d"),
        lambda entry: entry["lamp_id"] in ("a", "d", "ad")),
}


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> List[Dict]:
    """The measurements the Reload button reads."""
    entries: List[Dict] = []
    monkeypatch.setattr(compare_files, "list_measurement_entries",
                        lambda: list(entries))
    return entries


@pytest.fixture
def compare(qapp: QApplication, stored: List[Dict],
            monkeypatch: pytest.MonkeyPatch) -> Iterator[CompareTab]:
    monkeypatch.setattr(compare_tab.QMessageBox, "warning",
                        staticmethod(lambda *_a, **_k: None))
    monkeypatch.setattr(compare_tab.QMessageBox, "information",
                        staticmethod(lambda *_a, **_k: None))
    tab = CompareTab()
    yield tab
    tab.close()


def _show(tab: CompareTab, entries: Sequence[Dict]) -> None:
    for entry in entries:
        tab.add_entry(entry)


def _in_sight(tab: CompareTab) -> List[str]:
    return sorted(tab.rows.entries[row]["lamp_id"]
                  for row in _rows_in_sight(tab.table))


def _a_header(tab: CompareTab, stored: List[Dict]) -> None:
    header = tab.table.horizontalHeader()
    header.sectionClicked.emit(2)
    header.sectionClicked.emit(2)               # the lamps downwards


def _reload(tab: CompareTab, stored: List[Dict]) -> None:
    stored[:] = [_tied("ad", 1.1, tube=TUBE)] + _rows_of_the_table()
    tab.files.reload()


def _a_row_taken_away(tab: CompareTab, stored: List[Dict]) -> None:
    tab.table.selectRow(_rows_in_sight(tab.table)[0])
    tab.rows.remove_selected()


def _a_finished_scan(tab: CompareTab, stored: List[Dict]) -> None:
    tab.add_entry(_tied("new", 1.2, tube="6P14P"))


WAYS_TO_DRAW_THE_TABLE = (
    _a_header, _reload, _a_row_taken_away, _a_finished_scan)


class TestTheTableOfCompare:

    def test_every_filter_field_is_tried_here(
            self, compare: CompareTab) -> None:
        fields = {name for name in vars(compare.rows) if name.startswith("filter_")}
        assert fields == set(COMPARE_FILTERS) | {"filter_group_combo"}

    @pytest.mark.parametrize("field", COMPARE_FILTERS)
    @pytest.mark.parametrize("draw", WAYS_TO_DRAW_THE_TABLE)
    def test_the_rows_in_sight_are_those_the_field_asks_for(
            self, compare: CompareTab, stored: List[Dict],
            draw: Callable[..., None], field: str) -> None:
        set_it, keeps = COMPARE_FILTERS[field]
        _show(compare, _rows_of_the_table())
        set_it(compare)
        wanted = sorted(e["lamp_id"] for e in compare.rows.entries
                        if keeps(e))
        assert _in_sight(compare) == wanted and len(wanted) == 2

        draw(compare, stored)
        wanted = sorted(e["lamp_id"] for e in compare.rows.entries
                        if keeps(e))
        assert wanted and len(wanted) < len(compare.rows.entries)
        assert _in_sight(compare) == wanted

    def test_the_search_looks_at_the_name_too(
            self, compare: CompareTab) -> None:
        rows = _rows_of_the_table()
        rows[1]["name"] = "after the burn-in"
        _show(compare, rows)
        compare.rows.filter_search.setText("BURN")
        assert _in_sight(compare) == ["b"]

    def test_a_type_the_table_no_longer_holds_hides_nothing(
            self, compare: CompareTab, stored: List[Dict]) -> None:
        _show(compare, of_the_store(_rows_of_the_table()))
        _choose(compare.rows.filter_type_combo, "6N1P")
        stored[:] = [_tied("a"), _tied("b")]
        compare.files.reload()
        assert compare.rows.filter_type_combo.currentData() == FILTER_ALL
        assert _in_sight(compare) == ["a", "b"]


    def test_rows_of_external_files_stay_over_a_reload(
            self, compare: CompareTab, stored: List[Dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Loaded from a folder, ticked and matched, they were gone with "Reload
        measurements": the store does not know of them."""
        for name in ("x", "y"):
            write_json(tmp_path / f"{name}.json", {"tube_type": TUBE, "lamp_id": name, "points": _tied(name)["points"]})
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(tmp_path))
        compare.files.load_a_folder()
        assert _in_sight(compare) == ["x", "y"]
        compare.table.item(0, compare_table._COL_SHOW).setCheckState(Qt.CheckState.Checked)
        ticked = [entry["lamp_id"] for entry in compare.rows.ticked()]
        stored[:] = of_the_store([_tied("a"), _tied("b")])
        for _ in range(2):
            compare.files.reload()
            assert _in_sight(compare) == ["a", "b", "x", "y"]
            assert [entry["lamp_id"] for entry in compare.rows.ticked()] == ticked

    @pytest.mark.parametrize("elsewhere", [None, "D:/elsewhere/new.json"], ids=["refused", "saved elsewhere"])
    def test_a_scan_that_is_not_in_the_store_stays_too(
            self, compare: CompareTab, stored: List[Dict], elsewhere: Optional[str]) -> None:
        """The disk was full. "It stays in Compare until the program is closed",
        the program had said, and it was nowhere else."""
        scan = _tied("new")
        if elsewhere:
            scan["path"] = elsewhere
        stored[:] = of_the_store([_tied("a"), _tied("b")])
        _show(compare, [*stored, scan])
        compare.rows.tick([scan])
        stored[:] = of_the_store([_tied("b")])         # (the file of the other was deleted)
        for _ in range(2):
            compare.files.reload()
            assert _in_sight(compare) == ["b", "new"]
            assert [entry["lamp_id"] for entry in compare.rows.ticked()] == ["new"]


def _members(tab: CompareTab, number: int) -> List[str]:
    result = tab.matching.result
    assert result is not None
    return sorted(
        tab.matching.entries[(record.entry or {})["_index"]]["lamp_id"]
        for group in result.groups if group.number == number
        for record in group.records)


def _marked(tab: CompareTab) -> Set[str]:
    return {entry["lamp_id"]
            for row, entry in enumerate(tab.rows.entries)
            if tab.table.item(row, compare_table._COL_SEL).text() == TAKEN_MARK}


class TestTheGroupsOfAMatchInCompare:

    @pytest.fixture
    def matched(self, compare: CompareTab) -> CompareTab:
        _show(compare, _matchable())
        compare.matching.max_delta_spin.setValue(12.0)
        compare.matching.run(source=MATCH_SOURCE_ALL)
        assert [_members(compare, n) for n in (1, 2)] in (
            [["a", "c"], ["b", "d"]], [["b", "d"], ["a", "c"]])
        assert _marked(compare) == set("abcde")
        return compare

    @pytest.mark.parametrize("draw", (_a_header, _a_finished_scan))
    @pytest.mark.parametrize("group", ("g1", "g2", FILTER_UNMATCHED))
    def test_the_group_and_the_marks_stay(
            self, matched: CompareTab, stored: List[Dict],
            draw: Callable[..., None], group: str) -> None:
        """The marks of a match go with the rows as the filter does: a
        group shown without its numbers is not the group."""
        _choose(matched.rows.filter_group_combo, group)
        before = _in_sight(matched)
        assert before == (["e"] if group == FILTER_UNMATCHED
                          else _members(matched, int(group[1:])))
        draw(matched, stored)
        assert _in_sight(matched) == before
        assert matched.rows.filter_group_combo.currentData() == group
        assert _marked(matched) == set("abcde")

    @pytest.mark.parametrize("group", ("g1", "g2", FILTER_UNMATCHED))
    def test_a_row_taken_away_takes_its_group_with_it(
            self, matched: CompareTab, group: str) -> None:
        """The other of the two has no pair any more: a filter by that pair
        goes back to every row, one by anything else stays."""
        _choose(matched.rows.filter_group_combo, group)
        other_group = _members(matched, 2)
        first, second = _members(matched, 1)
        at = next(row for row, e in enumerate(matched.rows.entries)
                  if e["lamp_id"] == first)
        matched.table.setRowHidden(at, False)
        matched.table.selectRow(at)
        matched.rows.remove_selected()
        assert _in_sight(matched) == {
            "g1": sorted({second, "e", *other_group}), "g2": other_group,
            FILTER_UNMATCHED: sorted({second, "e"})}[group]
        assert _marked(matched) == set("abcde") - {first}

    def test_rows_read_anew_are_of_no_group(
            self, matched: CompareTab, stored: List[Dict]) -> None:
        """Reload gives the same lamps as other measurements: by a group
        of the match before, none of them would be in sight."""
        _choose(matched.rows.filter_group_combo, "g1")
        stored[:] = _matchable()
        matched.files.reload()
        assert _in_sight(matched) == list("abcde")
        assert matched.rows.filter_group_combo.isHidden()
        assert matched.rows.filter_group_combo.count() == 1
        assert matched.rows.filter_group_combo.currentData() == FILTER_ALL

    def _again(self, tab: CompareTab) -> None:
        tab.matching.run(source=MATCH_SOURCE_ALL)

    def _alike(self, tab: CompareTab) -> None:
        tab.matching.find_similar(0)

    @pytest.mark.parametrize("match", (_again, _alike))
    def test_a_new_match_begins_with_every_row(
            self, matched: CompareTab, match: Callable[..., None]) -> None:
        """Its groups are others: the list goes back to all of them, and
        the rows hidden by a group of the match before come back."""
        _choose(matched.rows.filter_group_combo, "g2")
        assert _in_sight(matched) == _members(matched, 2)
        match(self, matched)
        assert matched.rows.filter_group_combo.currentData() == FILTER_ALL
        assert _in_sight(matched) == list("abcde")

    def test_a_cleared_match_gives_its_rows_back(
            self, matched: CompareTab) -> None:
        _choose(matched.rows.filter_group_combo, "g1")
        matched.matching.clear_btn.click()
        assert _in_sight(matched) == list("abcde")
        assert _marked(matched) == set()

    def test_the_word_for_a_group_is_of_the_language(
            self, matched: CompareTab, qapp: QApplication) -> None:
        in_english = translator_for("en")("compare.match_Group_prefix")
        tried = 0
        for code in available_locales():
            tr = translator_for(code)
            word = tr("compare.match_Group_prefix")
            if word == in_english:
                continue
            tried += 1
            with locale_override(code):
                matched.rows.take_the_match(matched.matching._marks())
                matched.matching._copy()
            assert matched.rows.filter_group_combo.itemText(1).startswith(
                f"{word} 1 (")
            copied = qapp.clipboard().text().splitlines()
            assert copied[0].startswith(f"{word} 1: ")
            assert f"{tr('compare.match_Unmatched_label')}: {TUBE} e" in copied
        assert tried, "no locale translates the word"


class TestWhatTheUserBringsInIsInSight:
    """A file loaded and hidden by a filter reads as one that did not
    load; a filter it passes is left as it stands."""

    def _a_file(self, tab: CompareTab, folder: Path, lamp: str, tube: str,
                patch: pytest.MonkeyPatch) -> None:
        path = folder / f"{lamp}.json"
        write_json(path, self._measurement(lamp, tube))
        patch.setattr(compare_files.QFileDialog, "getOpenFileName",
                      lambda *_a, **_k: (str(path), ""))
        tab.files.load_a_file()

    def _a_folder(self, tab: CompareTab, folder: Path, lamp: str, tube: str,
                  patch: pytest.MonkeyPatch) -> None:
        write_json(folder / f"{lamp}.json", self._measurement(lamp, tube))
        patch.setattr(compare_files.QFileDialog, "getExistingDirectory",
                      lambda *_a, **_k: str(folder))
        tab.files.load_a_folder()

    def _an_import(self, tab: CompareTab, folder: Path, lamp: str, tube: str,
                   patch: pytest.MonkeyPatch) -> None:
        tab.add_imported_entries([_tied(lamp, tube=tube)])

    @staticmethod
    def _measurement(lamp: str, tube: str) -> Dict:
        return {"tube_type": tube, "lamp_id": lamp, "name": lamp,
                "timestamp": "2026-01-01T00:00:00",
                "points": _tied_points()}

    WAYS = (_a_file, _a_folder, _an_import)

    @pytest.mark.parametrize("bring", WAYS)
    @pytest.mark.parametrize("lamp, tube, type_stays, search_stays", (
        ("ad", TUBE, True, True),
        ("zz", TUBE, True, False),
        ("ad", "6P14P", False, True),
        ("zz", "6P14P", False, False)))
    def test_only_a_filter_that_hides_it_is_taken_off(
            self, compare: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch, bring: Callable[..., None],
            lamp: str, tube: str, type_stays: bool,
            search_stays: bool) -> None:
        _show(compare, _rows_of_the_table())
        _choose(compare.rows.filter_type_combo, TUBE)
        compare.rows.filter_search.setText("a|d")
        assert _in_sight(compare) == ["a"]

        bring(self, compare, tmp_path, lamp, tube, monkeypatch)
        assert lamp in _in_sight(compare)
        assert compare.rows.filter_type_combo.currentData() == (
            TUBE if type_stays else FILTER_ALL)
        assert compare.rows.filter_search.text() == ("a|d" if search_stays else "")
        # and what is shown is what the fields say now
        assert _in_sight(compare) == sorted(
            e["lamp_id"] for e in compare.rows.entries
            if (not type_stays or e["lamp_type"] == TUBE)
            and (not search_stays or e["lamp_id"] in ("a", "d", "ad")))

    @pytest.mark.parametrize("bring", WAYS)
    def test_it_is_of_no_group_of_the_match_shown(
            self, compare: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            bring: Callable[..., None]) -> None:
        _show(compare, _matchable())
        compare.matching.max_delta_spin.setValue(12.0)
        compare.matching.run(source=MATCH_SOURCE_ALL)
        _choose(compare.rows.filter_group_combo, "g1")
        bring(self, compare, tmp_path, "zz", TUBE, monkeypatch)
        assert _in_sight(compare) == [*"abcde", "zz"]
        assert compare.rows.filter_group_combo.currentData() == FILTER_ALL
        # the match itself stays: its groups are still offered
        assert compare.rows.filter_group_combo.findData("g1") > 0


class TestTheSelectedRowsOfCompare:

    @pytest.fixture
    def selected(self, compare: CompareTab) -> CompareTab:
        _show(compare, _rows_of_the_table())
        _choose(compare.rows.filter_type_combo, TUBE)
        compare.table.selectAll()
        assert len(compare.table.selectionModel().selectedRows()) == 4
        return compare

    def test_a_hidden_row_is_not_taken_away(
            self, selected: CompareTab) -> None:
        selected.rows.remove_selected()
        assert [e["lamp_id"] for e in selected.rows.entries] == ["b", "d"]

    def test_a_hidden_row_is_not_drawn_on_the_main_plot(
            self, selected: CompareTab) -> None:
        shown: List[Dict[int, str]] = []
        selected.show_on_main_plot.connect(
            lambda _points, labels, *_rest: shown.append(dict(labels)))
        selected._show_selected_on_main_plot()
        assert [sorted(labels.values()) for labels in shown] == [["a", "c"]]

    def test_a_hidden_row_is_not_matched(self, selected: CompareTab) -> None:
        taken = selected.rows.entries_selected()
        assert [e["lamp_id"] for e in taken] == ["a", "c"]

    def test_the_menu_is_of_the_one_row_in_sight(
            self, selected: CompareTab,
            monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[int] = []
        monkeypatch.setattr(compare_table, "QMenu", _Menu)
        monkeypatch.setattr(selected.matching, "find_similar", asked.append)
        selected.rows.filter_search.setText("c")
        selected.table.selectAll()
        _Menu.offered = []
        selected.rows._show_the_menu(QPoint(0, 0))
        assert _Menu.offered == [t("compare.ctx_Find_similar")]


class TestTheDetailsBesideTheTable:
    """They are of the row selected last. A table drawn anew has none selected,
    and tells nobody: they stood on over a measurement that was gone."""

    @pytest.fixture
    def told(self, compare: CompareTab, stored: List[Dict]) -> CompareTab:
        stored[:] = of_the_store([_tied("a"), _tied("b")])
        _show(compare, stored)
        compare.table.selectRow(1)
        assert compare.details.lamp.text() == f"{TUBE} / b"
        return compare

    def test_a_row_taken_away_is_told_of_no_more(self, told: CompareTab) -> None:
        told.rows.remove_selected()
        assert [entry["lamp_id"] for entry in told.rows.entries] == ["a"]
        assert told.details.lamp.text() == NO_VALUE

    def test_nor_one_whose_file_is_gone(self, told: CompareTab, stored: List[Dict]) -> None:
        stored.pop()
        told.files.reload()
        assert told.details.lamp.text() == NO_VALUE

    def test_one_read_anew_is_told_of_as_it_reads(self, told: CompareTab, stored: List[Dict]) -> None:
        stored[:] = [dict(entry, name="after the burn-in") for entry in stored]
        told.files.reload()
        assert (told.details.lamp.text(), told.details.name.text()) == (f"{TUBE} / b", "after the burn-in")

    def test_one_that_is_still_there_stays(self, told: CompareTab) -> None:
        said: List[object] = []
        told.rows.chosen.connect(said.append)
        told.table.horizontalHeader().sectionClicked.emit(2)
        told.add_entry(_tied("c"))
        assert told.details.lamp.text() == f"{TUBE} / b" and said == []


def test_one_place_fills_the_table_of_compare() -> None:
    """The marks and the filters are put back by the one function that
    draws the rows: another way to fill the table would lose them."""
    source = inspect.getsource(compare_table)
    tree = ast.parse(source)
    callers = [function.name for function in ast.walk(tree)
               if isinstance(function, ast.FunctionDef)
               for node in ast.walk(function)
               if isinstance(node, ast.Attribute)
               and node.attr in ("_fill", "setRowCount", "insertRow")]
    assert callers == ["render", "_fill", "_fill"]
