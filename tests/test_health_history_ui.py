"""Health history/match UI: data and state correctness.

Pins:
- an entry with ``health: null`` (broken/hand-edited JSON)
  does not crash row extraction;
- Timestamp/Mfg — short display, sorting by the FULL string
  (a plain QTableWidgetItem aliases EditRole<->DisplayRole — setText
  clobbered the key; a 1955 vintage must sort BEFORE a 2026 one);
- uh80_stabilizing carries ``ua`` — Pa is computed from the
  event, not by parsing QLabel text;
- CSV quotes cells containing ';', hidden (filtered-out)
  rows are not exported;
- a repeated Match washes the previous row fill/dimming;
- the Grp column sorts numerically (2 < 10), unmatched last;
- mode repopulation does NOT reset weights when the mode is
  unchanged, but a real mode change refreshes the defaults.
"""

from __future__ import annotations

import csv
import re

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidget

from app.health_columns import HistoryColumn
from app.health_history import COL_DBIAS, _format_cell
from i18n_setup import t
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.label_formats import NO_VALUE
from tests._health_rig import make_health_tab
from tests._match_shelf import shelf


class TestNullHealthEntry:

    def test_null_sections_do_not_crash(self, qapp):
        from app.health_history import extract_row_values
        entry = {"timestamp": "2026-07-05T10:00:00", "lamp_id": "L1",
                 "health": None, "srk": None, "conditions": None}
        from app.health_columns import HISTORY_COLUMNS
        vals = extract_row_values(entry)
        assert len(vals) == len(HISTORY_COLUMNS) - 2
        assert vals[1] == "L1"


class TestSortKeySurvivesDisplay:

    def test_mfg_vintage_sorts_before_modern(self, qapp):
        from app.health_history import _format_cell
        vintage = _format_cell(3, "1955-06")
        modern = _format_cell(3, "2026-07")
        # (shown as "55-06" and "26-07" the older one was the newer)
        assert (vintage.text(), modern.text()) == ("1955-06", "2026-07")
        assert vintage < modern

    def test_timestamp_editrole_full_iso(self, qapp):
        from app.health_history import _format_cell
        item = _format_cell(0, "2026-07-05T10:20:30")
        assert item.data(Qt.ItemDataRole.EditRole) == "2026-07-05T10:20:30"
        assert item.text() == "2026-07-05 10:20"


class TestCsvExportCorrectness:

    def _table(self, qapp) -> QTableWidget:
        t = QTableWidget(3, 2)
        t.setHorizontalHeaderLabels(["Name", "Val"])
        from PySide6.QtWidgets import QTableWidgetItem
        cells = [["plain", "1"], ["with;semi", "2"], ["hidden", "3"]]
        for r, row in enumerate(cells):
            for c, v in enumerate(row):
                t.setItem(r, c, QTableWidgetItem(v))
        t.setRowHidden(2, True)  # filtered out
        return t

    @pytest.mark.parametrize("column, value, shown", [
        (HistoryColumn.UA, 250.4, "250"), (HistoryColumn.UG1, -7.35, "-7.3"), (COL_DBIAS, 0.42, "+0.42"),
        (HistoryColumn.S_PCT, 97.6, "98"), (HistoryColumn.MU_G2, 19.04, "19.0"),
        (HistoryColumn.EMISSION, 0.8254, "0.825"), (HistoryColumn.IA, 48.123, "48.12")])
    def test_each_figure_to_the_places_it_is_good_to(self, qapp, column, value, shown):
        assert _format_cell(column, value).text() == shown

    def test_hidden_rows_excluded(self, qapp):
        from app.health_history import table_to_tsv
        lines, count = table_to_tsv(self._table(qapp), selected_only=False)
        assert count == 2
        assert not any("hidden" in line for line in lines)

    @pytest.mark.parametrize("name", ["a\ttab", "a line\nand another"],
                             ids=["a tab", "a line break"])
    def test_a_copied_row_has_a_cell_for_every_heading(self, qapp, name):
        """Copied rows are parted by tabs and lines: either inside a name
        would move the figures after it under the wrong headings."""
        from app.health_history import table_to_tsv
        table = self._table(qapp)
        table.item(0, 0).setText(name)
        lines, _count = table_to_tsv(table, selected_only=False)
        assert lines[1].split("\t") == [" ".join(name.split()), "1"]
        assert "\n" not in lines[1]

    @pytest.mark.parametrize("name", [
        "with;semi", 'said "good"', "a\ttab", "a line\nand another"],
        ids=["a semicolon", "quotes", "a tab", "a line break"])
    def test_a_cell_of_the_file_is_a_cell_of_the_table(
            self, qapp, monkeypatch, tmp_path, name):
        """The button of the history writes the columns that are in sight, each
        cell in one of its own, whatever was typed or pasted into the name.
        (A tab may come out as a blank.) What is not there is empty, a moment
        is whole, and the last column is for the notes."""
        import app.health_tab as health_tab
        from app import health_matching

        def cell(text):
            return " ".join(text.split())

        def in_the_file(text):
            """(a figure has the decimal comma that goes with the semicolons)"""
            if text == NO_VALUE:
                return ""
            return text.replace(".", ",") if re.fullmatch(r"-?\d+\.\d+", text) else text

        told = []
        monkeypatch.setattr(health_matching.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *_a, **_k: (str(tmp_path / "history.csv"), "")))
        monkeypatch.setattr(health_tab.QMessageBox, "information",
                            staticmethod(lambda _parent, _title, text: told.append(text)))
        tab = make_health_tab()
        tab.history.entries = [{**entry, "name": name} for entry in shelf()]
        tab.history.fill()
        tab.history.export_btn.click()
        with open(tmp_path / "history.csv", encoding="utf-8-sig", newline="") as written:
            rows = [[cell(text) for text in row] for row in csv.reader(written, delimiter=";")]
        table = tab.table
        columns = [col for col in range(table.columnCount())
                   if not (table.isColumnHidden(col) and col in (HistoryColumn.SEL, HistoryColumn.GRP))]
        assert rows[0] == [*(cell(table.horizontalHeaderItem(col).text()) for col in columns),
                           t("health.col_Note")]
        for number, row in enumerate(rows[1:]):
            shown = [cell(table.item(number, col).text()) for col in columns]
            entry = table.item(number, 0).data(Qt.ItemDataRole.UserRole)
            assert row[0] == entry["timestamp"]
            assert row[1:-1] == [in_the_file(text) for text in shown[1:]]
        assert sum(cell(name) in row for row in rows) == len(shelf())
        assert told == [t("csv.CSV_rows_saved", count=len(shelf()), path=str(tmp_path / "history.csv"))]


# ── match colors + Grp sort ──────────────────────────────────────────

@pytest.fixture
def shelf_tab(qapp):
    """A Health tab showing both sections of four tubes."""
    tab = make_health_tab()
    tab.history.entries = shelf()
    tab.history.fill()
    yield tab
    tab.close()


def _record_of(entry):
    from lm19.tube_matching import TubeRecord
    return TubeRecord(lamp_id=entry["lamp_id"], timestamp=entry["timestamp"],
                      an=entry["conditions"].get("an", 1), ia=7.0, s=4.2, r=8.6)


def _apply(tab, groups):
    from app.health_history import build_match_active
    from lm19.tube_matching import MATCH_MODE_GROUPS, MatchResult
    result = MatchResult(mode=MATCH_MODE_GROUPS, groups=groups, unmatched=[])
    tab.history.show_the_match(result, build_match_active(result))


def _entries(tab):
    return [tab.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            for row in range(tab.table.rowCount())]


def _row_of(tab, entry):
    key = (entry["lamp_id"], entry["timestamp"])
    for row, shown in enumerate(_entries(tab)):
        if (shown["lamp_id"], shown["timestamp"]) == key:
            return row
    raise AssertionError(f"no row of {key}")


class TestGrpNumericSort:

    def test_group_numbers_sort_numerically(self, qapp):
        """Pin on __lt__: a group-2 item < a group-10 item
        (lexicographically '10 (...)' < '2 (...)')."""
        from app.widget_factory import FormattedNumericItem
        g2 = FormattedNumericItem(2.0, "2 (1.5)")
        g10 = FormattedNumericItem(10.0, "10 (3.0)")
        unmatched = FormattedNumericItem(float("inf"), "—")
        assert g2 < g10
        assert not (g10 < g2)
        assert g2 < unmatched and g10 < unmatched

    def test_the_groups_stand_in_the_order_of_their_numbers(self, shelf_tab):
        """The table is sorted by its group column: the row of group 2
        comes before the row of group 10 (as text, "10" sorts first)."""
        from lm19.tube_matching import MatchGroup, TubeRecord
        first, second = _entries(shelf_tab)[:2]
        groups = [MatchGroup(number=n, records=[TubeRecord(
            lamp_id=f"X{n}", timestamp="2026-01-01T00:00:00", an=1,
            ia=7.0, s=4.2, r=8.6)], delta=0.5) for n in range(1, 11)]
        groups[1] = MatchGroup(number=2, records=[_record_of(second)], delta=0.5)
        groups[9] = MatchGroup(number=10, records=[_record_of(first)], delta=0.5)
        _apply(shelf_tab, groups)
        assert _row_of(shelf_tab, second) < _row_of(shelf_tab, first)


class TestMatchWash:

    def test_a_new_match_washes_the_colours_of_the_last(self, shelf_tab):
        """A row in a group of the last match and out of the new one gets
        back the tint of its verdict; a row dimmed by the last match and
        in the new one gets back its text colour."""
        from lm19.tube_matching import MatchGroup
        from app.ui_theme import HEALTH_MATCH_GROUP_COLORS
        first, second = _entries(shelf_tab)[:2]
        _apply(shelf_tab, [MatchGroup(number=1, records=[_record_of(first)],
                                      delta=0.5)])
        assert (shelf_tab.table.item(_row_of(shelf_tab, second), 1)
                .data(Qt.ItemDataRole.ForegroundRole) is not None)
        _apply(shelf_tab, [MatchGroup(number=1, records=[_record_of(second)],
                                      delta=0.5)])
        verdict = shelf_tab.history._color_of_the_verdict(first)
        cell_first = shelf_tab.table.item(_row_of(shelf_tab, first), 1)
        cell_second = shelf_tab.table.item(_row_of(shelf_tab, second), 1)
        assert verdict is not None
        assert cell_first.background().color() == verdict
        assert cell_first.background().color() != HEALTH_MATCH_GROUP_COLORS[0]
        assert cell_second.data(Qt.ItemDataRole.ForegroundRole) is None


class TestModeRepopulateKeepsWeights:

    @pytest.fixture()
    def panel(self, qapp):
        from app.match_panel import MatchPanel
        return MatchPanel()

    def test_same_mode_keeps_user_weights(self, panel):
        panel.set_available_modes({TOPOLOGY_PENTODE: 3}, default_mode=TOPOLOGY_PENTODE)
        panel.weight_ia_spin.setValue(0.7)  # user edit
        panel.set_available_modes({TOPOLOGY_PENTODE: 5}, default_mode=TOPOLOGY_PENTODE)
        assert panel.weight_ia_spin.value() == pytest.approx(0.7), \
            "repopulation with the SAME mode must not stomp user weights"

    def test_real_mode_change_updates_defaults(self, panel):
        from lm19.tube_matching import default_weights_for_mode
        panel.set_available_modes({TOPOLOGY_PENTODE: 3}, default_mode=TOPOLOGY_PENTODE)
        panel.weight_ia_spin.setValue(0.7)
        panel.set_available_modes({TOPOLOGY_TRIODE: 2}, default_mode=TOPOLOGY_TRIODE)
        expected = default_weights_for_mode(TOPOLOGY_TRIODE)["ia"]
        assert panel.weight_ia_spin.value() == pytest.approx(expected), \
            "an actual mode transition must refresh the default weights"
