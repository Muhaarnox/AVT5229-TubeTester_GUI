"""Tests for app.health_history module — includes pytest-qt widget tests."""

import pytest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem
from PySide6.QtGui import QColor

from app.health_history import (
    _format_cell,
    verdict_color,
    table_to_tsv,
    extract_row_values,
    populate_history_table,
    format_match_groups_text,
    format_match_csv_rows,
    COL_IA_PCT,
    COL_INDEX,
    COL_K_PCT,
    COL_R_PCT,
    COL_S_PCT,
    COL_SEL,
    COL_GRP,
    COL_SECTION_SPREAD,
    EARLIER_CARD_MARK,
    earlier_card_notes,
)
from app.health_columns import HISTORY_COLUMNS, TIP_INDEX, HistoryColumn
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.config import LampConfig, LampNominal
from lm19.health import BIAS_SERVO_DISABLED, BIAS_SERVO_OK, STEP_BIAS_SERVO_OP
from lm19.tube_matching import MATCH_MODE_GROUPS, MatchGroup, MatchResult, TubeRecord
from app.ui_theme import (
    HEALTH_VERDICT_STRONG_BG,
    HEALTH_VERDICT_GOOD_BG,
    HEALTH_VERDICT_WEAK_BG,
    HEALTH_VERDICT_REPLACE_BG,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.health_refs import REFERENCE_SOURCE_DATASHEET
from lm19.label_formats import WARNING_MARK
from tests._health_rig import make_health_tab


# ---------------------------------------------------------------------------
# verdict_color
# ---------------------------------------------------------------------------

class TestVerdictColor:

    @pytest.mark.parametrize("index, colour", [
        (90, HEALTH_VERDICT_STRONG_BG),
        (85.0, HEALTH_VERDICT_STRONG_BG), (84.99, HEALTH_VERDICT_GOOD_BG),
        (65.0, HEALTH_VERDICT_GOOD_BG), (64.99, HEALTH_VERDICT_WEAK_BG),
        (40.0, HEALTH_VERDICT_WEAK_BG), (39.99, HEALTH_VERDICT_REPLACE_BG),
        (None, None), ("N/A", None)],
        ids=["strong", "strong at its edge", "under it", "good at its edge",
             "under that", "weak at its edge", "under that one", "no index",
             "a word"])
    def test_an_index_at_an_edge_takes_the_better_colour(self, index, colour):
        cfg = AppConfig(health_verdict_strong_min=85, health_verdict_good_min=65, health_verdict_weak_min=40)
        assert verdict_color({"health": {"index": index}}, cfg) == colour

    def test_a_worn_cathode_has_the_colour_of_its_verdict(self):
        worn = {"health": {"index": 101.0, "metrics": {"emission_ratio": 0.3}}}
        assert verdict_color(worn, AppConfig()) == HEALTH_VERDICT_WEAK_BG


# ---------------------------------------------------------------------------
# table_to_tsv (requires qtbot for QTableWidget)
# ---------------------------------------------------------------------------

class TestTableToTsv:
    def _make_table(self, qtbot, rows, cols, headers=None, data=None):
        table = QTableWidget(rows, cols)
        qtbot.addWidget(table)
        if headers:
            table.setHorizontalHeaderLabels(headers)
        if data:
            for r, row_data in enumerate(data):
                for c, val in enumerate(row_data):
                    table.setItem(r, c, QTableWidgetItem(str(val)))
        return table

    def test_empty_table(self, qtbot):
        table = self._make_table(qtbot, 0, 3, ["A", "B", "C"])
        lines, count = table_to_tsv(table)
        assert lines == []
        assert count == 0

    def test_basic(self, qtbot):
        table = self._make_table(
            qtbot, 2, 3,
            headers=["Type", "ID", "Index"],
            data=[
                ["6L6", "L1", "85"],
                ["EL34", "L2", "72"],
            ],
        )
        lines, count = table_to_tsv(table)
        assert count == 2
        assert len(lines) == 3  # header + 2 data rows
        assert lines[0] == "Type\tID\tIndex"
        assert lines[1] == "6L6\tL1\t85"
        assert lines[2] == "EL34\tL2\t72"

    def test_selected_only_no_selection(self, qtbot):
        table = self._make_table(
            qtbot, 2, 2,
            headers=["A", "B"],
            data=[["1", "2"], ["3", "4"]],
        )
        lines, count = table_to_tsv(table, selected_only=True)
        assert lines == []
        assert count == 0

    def test_missing_items(self, qtbot):
        """Cells without QTableWidgetItem should produce empty string."""
        table = QTableWidget(1, 2)
        qtbot.addWidget(table)
        table.setHorizontalHeaderLabels(["A", "B"])
        table.setItem(0, 0, QTableWidgetItem("val"))
        # col 1 has no item
        lines, count = table_to_tsv(table)
        assert count == 1
        assert lines[1] == "val\t"


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# extract_row_values (pure logic, no Qt needed)
# ---------------------------------------------------------------------------

class TestExtractRowValues:
    def test_full_entry(self):
        entry = {
            "timestamp": "2024-01-15T10:00:00",
            "mfg_date": "1972-05",
            "lamp_id": "L1",
            "name": "test",
            "conditions": {"an": 1, "ug2_mode": TOPOLOGY_PENTODE,
                            "ua": 250.0, "ug1": -7.3, "ug2": 250.0},
            "health": {
                "index": 82,
                "metrics": {"ia_pct": 95, "s_pct": 88, "r_pct": 75, "k_pct": None,
                             "emission_ratio": 0.95},
                "raw": {"ia_op": 48.5},
                "reference_mode": "type",
            },
            "srk": {"s": 8.2, "r": 22.5, "k": None, "mu_g1g2": 4.1},
        }
        vals = extract_row_values(entry)
        # Column order: Timestamp, Lamp ID, Name, Mfg, An, Mode,
        #               Ua, Ug1, Ug2, Δbias, Index, Ia%, S%, R%, K%, Ia, S, R, K, µg2, Em, Ref
        assert len(vals) == len(HISTORY_COLUMNS) - 2
        assert vals[COL_SECTION_SPREAD] is None
        assert vals[0] == "2024-01-15T10:00:00"
        assert vals[1] == "L1"
        assert vals[2] == "test"
        assert vals[3] == "1972-05"  # mfg_date
        assert vals[4] == 1  # an
        assert vals[6] == 250.0  # Ua
        assert vals[7] == -7.3   # Ug1
        assert vals[8] == 250.0  # Ug2
        assert vals[9] is None  # no servo -> empty Δbias
        assert vals[10] == 82  # index
        assert vals[HistoryColumn.S] == 8.2
        assert vals[HistoryColumn.REF] == t("health.RefMode_type")  # reference_mode

    def test_empty_entry(self):
        vals = extract_row_values({})
        assert len(vals) == len(HISTORY_COLUMNS) - 2
        assert vals[0] == ""  # timestamp
        assert vals[3] == ""  # mfg_date
        assert vals[6] is None  # Ua absent
        assert vals[7] is None  # Ug1 absent
        assert vals[8] is None  # Ug2 absent
        assert vals[10] is None  # index
        assert vals[HistoryColumn.REF] == ""  # reference_mode

    def test_missing_optional_fields(self):
        entry = {
            "timestamp": "2024-01-01",
            "lamp_id": "L2",
            "name": "",
            "conditions": {"ug2_mode": TOPOLOGY_TRIODE},
            "health": {},
            "srk": {},
        }
        vals = extract_row_values(entry)
        assert vals[3] == ""  # mfg_date absent -> ""
        assert vals[4] == ""  # an is None -> ""
        assert vals[6] is None  # Ua absent -> None
        assert vals[10] is None  # no index

    def test_mfg_date_absent_returns_empty(self):
        entry = {"timestamp": "2024-01-01", "lamp_id": "L3"}
        vals = extract_row_values(entry)
        assert vals[3] == ""


# ---------------------------------------------------------------------------
# populate_history_table (requires qtbot)
# ---------------------------------------------------------------------------

# A stand-in for the reserve explanation: these tests are about the table,
# the explanation's own text is pinned where it is composed.
_RESERVE_TIP = "reserve explanation"


def _populate(table, entries, **kwargs) -> None:
    kwargs.setdefault("reserve_tooltip", _RESERVE_TIP)
    populate_history_table(table, entries, **kwargs)


class TestPopulateHistoryTable:
    def test_populates_rows(self, qtbot):
        table = QTableWidget(0, 23)
        qtbot.addWidget(table)
        entries = [
            {
                "timestamp": "2024-01-01T10:00:00",
                "lamp_id": "L1",
                "name": "scan",
                "conditions": {"an": 1, "ug2_mode": TOPOLOGY_PENTODE},
                "health": {"index": 85, "metrics": {}, "raw": {}, "reference_mode": ""},
                "srk": {},
            },
            {
                "timestamp": "2024-01-02T10:00:00",
                "lamp_id": "L2",
                "name": "test",
                "conditions": {"an": 2, "ug2_mode": TOPOLOGY_TRIODE},
                "health": {"index": 50, "metrics": {}, "raw": {}, "reference_mode": ""},
                "srk": {},
            },
        ]
        _populate(table, entries)
        assert table.rowCount() == 2
        # First column stores entry as UserRole
        item0 = table.item(0, 0)
        assert item0 is not None
        stored = item0.data(Qt.ItemDataRole.UserRole)
        assert isinstance(stored, dict)

    def test_empty_entries(self, qtbot):
        table = QTableWidget(0, 23)
        qtbot.addWidget(table)
        _populate(table, [])
        assert table.rowCount() == 0

    def test_color_function_applied(self, qtbot):
        table = QTableWidget(0, 23)
        qtbot.addWidget(table)
        green = QColor(0, 255, 0)
        entries = [{
            "timestamp": "t1", "lamp_id": "L1", "name": "",
            "conditions": {}, "health": {"index": 90, "metrics": {}, "raw": {}},
            "srk": {},
        }]
        _populate(table, entries, color_fn=lambda _: green)
        item = table.item(0, 1)
        assert item.background().color() == green

    def test_sel_grp_columns_empty(self, qtbot):
        table = QTableWidget(0, len(HISTORY_COLUMNS))
        qtbot.addWidget(table)
        entries = [{
            "timestamp": "t1", "lamp_id": "L1", "name": "",
            "conditions": {}, "health": {"metrics": {}, "raw": {}},
            "srk": {},
        }]
        _populate(table, entries)
        sel_item = table.item(0, COL_SEL)
        grp_item = table.item(0, COL_GRP)
        assert sel_item is not None
        assert sel_item.text() == ""
        assert grp_item is not None


# ---------------------------------------------------------------------------
# format_match_groups_text / format_match_csv_rows (pure logic)
# ---------------------------------------------------------------------------

def _rec(lamp_id, ia=50.0, s=8.0, r=20.0, ts="t1"):
    return TubeRecord(lamp_id=lamp_id, timestamp=ts, an=1, ia=ia, s=s, r=r)


class TestFormatMatchGroupsText:
    def test_empty_result(self):
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])
        lines = format_match_groups_text(result)
        assert lines == []

    def test_one_group(self):
        g = MatchGroup(number=1, records=[_rec("L1"), _rec("L2")], delta=3.5)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g], unmatched=[])
        lines = format_match_groups_text(result, group_label="Grp")
        assert len(lines) == 1
        assert "Grp 1" in lines[0]
        assert "Δ=3.5%" in lines[0]
        assert "L1" in lines[0]
        assert "L2" in lines[0]

    def test_groups_and_unmatched(self):
        g = MatchGroup(number=1, records=[_rec("L1"), _rec("L2")], delta=2.0)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g], unmatched=[_rec("L3")])
        lines = format_match_groups_text(result, unmatched_label="Unm")
        assert len(lines) == 2
        assert "Unm: L3" in lines[1]

    def test_multiple_groups(self):
        g1 = MatchGroup(number=1, records=[_rec("L1"), _rec("L2")], delta=1.0)
        g2 = MatchGroup(number=2, records=[_rec("L3"), _rec("L4")], delta=4.5)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g1, g2], unmatched=[])
        lines = format_match_groups_text(result)
        assert len(lines) == 2

    def test_shared_group_carries_iq_imbalance(self):
        g = MatchGroup(number=1, records=[_rec("L1"), _rec("L2")], delta=2.0,
                       iq_imbalance_ma=4.5)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g], unmatched=[])
        lines = format_match_groups_text(result)
        assert "δIq≈4.5 mA" in lines[0]

    def test_strict_group_has_no_iq_text(self):
        g = MatchGroup(number=1, records=[_rec("L1"), _rec("L2")], delta=2.0)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g], unmatched=[])
        assert "δIq" not in format_match_groups_text(result)[0]


class TestFormatMatchCsvRows:
    def test_empty_result(self):
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])
        rows = format_match_csv_rows(result)
        assert rows == []

    def test_one_group(self):
        g = MatchGroup(number=1, records=[_rec("L1", ia=50.12, s=8.123, r=20.5)], delta=3.5)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g], unmatched=[])
        rows = format_match_csv_rows(result)
        # Columns: Group, Lamp ID, Mfg, Ia, S, R, Δ, ±
        assert len(rows) == 1
        assert rows[0][0] == "1"  # group number
        assert rows[0][1] == "L1"
        assert rows[0][2] == ""    # mfg empty by default
        assert rows[0][3] == "50.12"  # ia
        assert rows[0][4] == "8.123"  # s
        assert rows[0][6] == "3.5"  # delta

    def test_unmatched_uses_dash(self):
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[_rec("L5")])
        rows = format_match_csv_rows(result)
        assert len(rows) == 1
        assert rows[0][0] == "—"
        assert rows[0][6] == "—"

    def test_mfg_pulled_from_entry(self):
        rec = _rec("L1")
        rec.entry = {"mfg_date": "1972-05"}
        g = MatchGroup(number=1, records=[rec], delta=1.0)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g], unmatched=[])
        rows = format_match_csv_rows(result)
        assert rows[0][2] == "1972-05"

    def test_mixed(self):
        g = MatchGroup(number=1, records=[_rec("L1"), _rec("L2")], delta=2.0)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g], unmatched=[_rec("L3")])
        rows = format_match_csv_rows(result)
        assert len(rows) == 3  # 2 in group + 1 unmatched

    def test_iq_column_stable_schema(self):
        # The δIq column exists in EVERY row: a value for shared-protocol
        # groups, an em-dash for strict groups and unmatched tubes.
        g_shared = MatchGroup(number=1, records=[_rec("L1")], delta=2.0,
                              iq_imbalance_ma=3.2)
        g_strict = MatchGroup(number=2, records=[_rec("L2")], delta=2.0)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g_shared, g_strict],
                             unmatched=[_rec("L3")])
        rows = format_match_csv_rows(result)
        assert len({len(r) for r in rows}) == 1
        assert rows[0][8] == "3.2"
        assert rows[1][8] == "—"
        assert rows[2][8] == "—"

class TestNumericFormatting:
    """Pin: trailing zeros must survive ``setData(EditRole, float)``.

    Qt's ``QTableWidgetItem.text()`` coerces DisplayRole from EditRole
    when EditRole is numeric, stripping ``"-7.0"`` to ``"-7"`` and
    ``"0.950"`` to ``"0.95"``. ``_format_cell`` works around this by
    calling ``setText`` BEFORE ``setData(EditRole, …)`` — these tests
    catch any regression in that ordering.
    """

    def test_ua_integer_format(self, qtbot):
        from app.health_history import _format_cell
        # col 6 = Ua, integer V
        assert _format_cell(6, 250.0).text() == "250"
        assert _format_cell(6, 285.0).text() == "285"

    def test_ug1_tenths_with_trailing_zero(self, qtbot):
        from app.health_history import _format_cell
        # col 7 = Ug1, one decimal V — trailing zero must show
        assert _format_cell(7, -7.0).text() == "-7.0"
        assert _format_cell(7, -7.3).text() == "-7.3"
        assert _format_cell(7, -2.2).text() == "-2.2"

    def test_ug2_integer_format(self, qtbot):
        from app.health_history import _format_cell
        # col 8 = Ug2, integer V
        assert _format_cell(8, 250.0).text() == "250"
        assert _format_cell(8, 175.0).text() == "175"

    def test_emission_three_decimals(self, qtbot):
        from app.health_history import _format_cell
        # 3 decimals: trailing zero must survive
        assert _format_cell(HistoryColumn.EMISSION, 0.95).text() == "0.950"
        assert _format_cell(HistoryColumn.EMISSION, 1.0).text() == "1.000"

    def test_edit_role_remains_float_for_sorting(self, qtbot):
        from app.health_history import _format_cell
        # Sort key (EditRole) must be the original float — not the
        # display string — so external consumers (CSV, copy-paste,
        # inline edit) see a number.
        item = _format_cell(7, -7.0)
        assert item.data(Qt.ItemDataRole.EditRole) == -7.0

    def test_numeric_sort_more_negative_first(self, qtbot):
        """Sort must be numeric, not lexical: −10.0 < −7.3 < −7.0."""
        from app.health_history import _format_cell
        a = _format_cell(7, -10.0)
        b = _format_cell(7, -7.3)
        c = _format_cell(7, -7.0)
        assert a < b  # lex would give False (-10 vs -7)
        assert b < c
        assert a < c

    def test_numeric_sort_mixed_width(self, qtbot):
        """Ua sort: 99 < 100 (numeric), not lex '100' < '99'."""
        from app.health_history import _format_cell
        a = _format_cell(6, 99.0)
        b = _format_cell(6, 100.0)
        assert a < b  # numeric: yes; lex: '99' > '100' (no)


class TestAColumnOfNumbersAndDashesSorts:
    """Not every row has a value in every column: a bias shift only
    after a servo run, a reserve only after an emission sweep. Such a
    column sorted the same upwards and downwards — the dash compared as
    a string with numbers that compared as numbers."""

    # the bias shifts of five rows, two of them without one; the texts
    # of the numbers are chosen so that sorted as strings they come out
    # in another order
    SHIFTS = [0.5, None, -1.25, 10.0, None, 2.0]

    @staticmethod
    def _sorted(values, order):
        from PySide6.QtWidgets import QTableWidget
        from app.health_history import COL_DBIAS, _format_cell
        table = QTableWidget(len(values), 1)
        for row, value in enumerate(values):
            table.setItem(row, 0, _format_cell(COL_DBIAS, value))
        table.sortByColumn(0, order)        # what a click on the header does
        return [table.item(row, 0).text() for row in range(len(values))]

    def test_upwards_the_numbers_rise_and_the_dashes_come_last(self, qtbot):
        from lm19.label_formats import NO_VALUE
        assert self._sorted(self.SHIFTS, Qt.SortOrder.AscendingOrder) == [
            "-1.25", "+0.50", "+2.00", "+10.00", NO_VALUE, NO_VALUE]

    def test_downwards_the_numbers_fall_and_the_dashes_still_come_last(self, qtbot):
        """Sorted for its best, the table does not open with a screen of
        dashes."""
        from lm19.label_formats import NO_VALUE
        assert self._sorted(self.SHIFTS, Qt.SortOrder.DescendingOrder) == [
            "+10.00", "+2.00", "+0.50", "-1.25", NO_VALUE, NO_VALUE]

    def test_whatever_order_the_rows_come_in(self, qtbot):
        from lm19.label_formats import NO_VALUE
        expected = ["-1.25", "+0.50", "+2.00", "+10.00", NO_VALUE, NO_VALUE]
        for turn in range(len(self.SHIFTS)):
            rows = self.SHIFTS[turn:] + self.SHIFTS[:turn]
            assert self._sorted(rows, Qt.SortOrder.AscendingOrder) == expected

    def test_a_cell_without_a_value_is_before_nothing(self, qtbot):
        from app.health_history import COL_DBIAS, _format_cell
        from app.widget_factory import NoValueItem
        dash, other_dash = (_format_cell(COL_DBIAS, None),
                            _format_cell(COL_DBIAS, ""))
        number = _format_cell(COL_DBIAS, -99.0)
        assert isinstance(dash, NoValueItem)
        assert isinstance(other_dash, NoValueItem)
        assert number < dash and not dash < number
        assert not dash < other_dash and not other_dash < dash

    def test_a_number_shown_with_a_sign_is_before_a_missing_one_too(
            self, qtbot):
        """A reserve the sweep only bounds from below is shown as "≥90":
        as a string that sorts after the dash."""
        from app.widget_factory import FormattedNumericItem, NoValueItem
        bounded = FormattedNumericItem(90.0, "≥90")
        assert not "≥90" < NoValueItem().text()
        assert bounded < NoValueItem() and not NoValueItem() < bounded

    def test_a_date_stands_before_a_missing_one(self, qtbot):
        """The same in a column of texts with a sort key of their own."""
        from app.health_history import _format_cell
        made = _format_cell(3, "1958-04")
        unknown = _format_cell(3, None)
        assert made < unknown and not unknown < made
        assert _format_cell(3, "2031-12") < unknown


class TestHighlightedColumns:
    """Index (col 10) and Ia (col 15) are styled as the headline result
    cells: bold font + distinct background. The verdict-row tint must
    NOT override their background (see ``populate_history_table``)."""

    def test_index_cell_is_bold(self, qtbot):
        from app.health_history import _format_cell
        item = _format_cell(10, 82.0)
        assert item.font().bold(), "Index column must use bold font"

    def test_ia_cell_is_bold(self, qtbot):
        from app.health_history import _format_cell
        item = _format_cell(15, 48.5)
        assert item.font().bold(), "Ia column must use bold font"

    def test_index_cell_has_highlight_background(self, qtbot):
        from app.health_history import _format_cell
        from app.ui_theme import HEALTH_HISTORY_HIGHLIGHT_BG
        item = _format_cell(10, 82.0)
        assert item.background().color() == HEALTH_HISTORY_HIGHLIGHT_BG

    def test_non_highlight_cell_is_not_bold(self, qtbot):
        from app.health_history import _format_cell
        # Ug1 (col 7) — not in HEALTH_HISTORY_HIGHLIGHT_COLS
        item = _format_cell(7, -7.0)
        assert not item.font().bold()

    def test_populate_restores_resize_to_contents(self, qtbot):
        """Pin: populate must leave auto-size columns in ResizeToContents.

        ``populate_history_table`` temporarily switches them to Interactive
        for the bulk insert (avoids O(N²) column-width recalc). If the
        restore in the ``finally`` block ever breaks, columns would stay
        Interactive and stop auto-fitting their content.
        """
        from PySide6.QtWidgets import QHeaderView
        from app.health_history import populate_history_table
        table = QTableWidget(0, 23)
        qtbot.addWidget(table)
        hh = table.horizontalHeader()
        # Match the production setup: most cols ResizeToContents, a few Interactive.
        for c in range(23):
            hh.setSectionResizeMode(
                c,
                QHeaderView.ResizeMode.Interactive if c in (1, 2, 20)
                else QHeaderView.ResizeMode.ResizeToContents,
            )
        _populate(table, [{
            "timestamp": "2026-05-13T10:00:00", "lamp_id": "L1", "name": "",
            "conditions": {}, "health": {"metrics": {}, "raw": {}}, "srk": {},
        }])
        # All non-text columns must be back to ResizeToContents.
        for c in range(23):
            expected = (QHeaderView.ResizeMode.Interactive if c in (1, 2, 20)
                        else QHeaderView.ResizeMode.ResizeToContents)
            assert hh.sectionResizeMode(c) == expected, (
                f"col {c} resize mode {hh.sectionResizeMode(c)} != {expected}"
            )

    def test_verdict_row_color_skips_highlight_cells(self, qtbot):
        """Verdict tint colours the whole row except Index/Ia."""
        from app.health_history import populate_history_table
        from app.ui_theme import (
            HEALTH_VERDICT_GOOD_BG, HEALTH_HISTORY_HIGHLIGHT_BG,
        )
        from PySide6.QtGui import QColor
        table = QTableWidget(0, 23)
        qtbot.addWidget(table)
        entries = [{
            "timestamp": "2026-05-13T10:00:00", "lamp_id": "L1", "name": "",
            "conditions": {"an": 1, "ug2_mode": TOPOLOGY_PENTODE,
                            "ua": 250.0, "ug1": -7.0, "ug2": 250.0},
            "health": {
                "index": 82,
                "metrics": {"ia_pct": 90, "s_pct": 85, "r_pct": 80, "k_pct": 80},
                "raw": {"ia_op": 48.0},
            },
            "srk": {"s": 8.0, "r": 22.0, "k": 18.0},
        }]
        _populate(table, entries, color_fn=lambda _: HEALTH_VERDICT_GOOD_BG)
        # A "normal" result column gets the verdict tint
        assert table.item(0, 11).background().color() == HEALTH_VERDICT_GOOD_BG  # Ia%
        # Highlight columns keep their own background
        assert table.item(0, 10).background().color() == HEALTH_HISTORY_HIGHLIGHT_BG   # Index
        assert table.item(0, 15).background().color() == HEALTH_HISTORY_HIGHLIGHT_BG  # Ia


class TestDateFormatters:
    """The time of a record and the date of a tube as the table shows them:
    without the century; what is no date is left as it is."""

    @pytest.mark.parametrize("stored, shown", [
        ("2026-05-13T12:34:56", "2026-05-13 12:34"),
        ("2026-05-13 12:34:56", "2026-05-13 12:34"),
        ("2026-05-13T12:34", "2026-05-13 12:34"),
        ("2024-01-15", "2024-01-15"),
        ("not-a-date", "not-a-date"),
    ], ids=["whole", "a space for the T", "no seconds", "no time", "a word"])
    def test_the_time_of_a_record(self, stored, shown):
        cell = _format_cell(HistoryColumn.TIMESTAMP, stored)
        assert cell.text() == shown
        # ... and is sorted by all it says
        assert cell.data(Qt.ItemDataRole.EditRole) == stored


class TestConstants:
    def test_col_sel(self):
        # the two match columns stand after every data column
        assert COL_SEL == len(HISTORY_COLUMNS) - 2

    def test_col_grp(self):
        assert COL_GRP == len(HISTORY_COLUMNS) - 1


class TestDbiasColumn:
    """Col 9: the bias-servo shift. The Ug1 condition column shows the
    PLAN bias (the matching protocol), so this column is the only
    table-level marker that the row was measured at a shifted point."""

    def _servo_entry(self):
        return {
            "timestamp": "2026-08-02T10:00:00", "lamp_id": "L1", "name": "s",
            "conditions": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0,
                           "bias_servo": True},
            "health": {"index": 90.0,
                       "metrics": {"bias_shift_v": 1.6},
                       "raw": {"ia_op": 46.9},
                       "bias_servo": {"status": BIAS_SERVO_OK, "ug1": -5.7}},
            "srk": {},
        }

    def test_extract_places_shift_at_col_9(self):
        vals = extract_row_values(self._servo_entry())
        assert vals[9] == 1.6

    def test_plain_run_has_empty_dbias(self):
        vals = extract_row_values({
            "timestamp": "t", "lamp_id": "L", "name": "",
            "conditions": {}, "health": {"metrics": {}}, "srk": {},
        })
        assert vals[9] is None

    def test_format_carries_explicit_sign(self, qtbot):
        from app.health_history import _format_cell, COL_DBIAS
        assert _format_cell(COL_DBIAS, 1.6).text() == "+1.60"
        assert _format_cell(COL_DBIAS, -0.85).text() == "-0.85"

    def test_populated_cell_has_actual_ug1_tooltip(self, qtbot):
        from app.health_history import COL_DBIAS
        table = QTableWidget(0, len(HISTORY_COLUMNS))
        qtbot.addWidget(table)
        _populate(table, [self._servo_entry()])
        cell = table.item(0, COL_DBIAS)
        assert cell.text() == "+1.60"
        assert "-5.70" in cell.toolTip(), "hover must reveal the actual Ug1"

    def test_plain_cell_has_no_tooltip(self, qtbot):
        from app.health_history import COL_DBIAS
        table = QTableWidget(0, len(HISTORY_COLUMNS))
        qtbot.addWidget(table)
        _populate(table, [{
            "timestamp": "t", "lamp_id": "L", "name": "",
            "conditions": {}, "health": {"metrics": {}}, "srk": {},
        }])
        cell = table.item(0, COL_DBIAS)
        assert cell.text() == "—"
        assert cell.toolTip() == ""


class TestReserveColumn:
    """Col 21: cathode reserve from the emission sweep. A bare
    percentage does not say whether it is good or bad, so the cell
    must carry the interpretation tooltip."""

    def _sweep_entry(self, reserve=15.0, below_range=False):
        return {
            "timestamp": "2026-08-02T12:00:00", "lamp_id": "L1", "name": "s",
            "conditions": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0},
            "health": {"index": 85.0,
                       "metrics": {"emission_ratio": 0.7,
                                   "emission_reserve_pct": reserve},
                       "raw": {"ia_op": 46.9},
                       "emission_sweep": {"knee_below_range": below_range}},
            "srk": {},
        }

    def test_the_reserve_stands_in_its_column(self):
        vals = extract_row_values(self._sweep_entry(reserve=15.0))
        assert vals[HistoryColumn.RESERVE] == 15.0

    def test_single_point_run_has_empty_reserve(self):
        vals = extract_row_values({
            "timestamp": "t", "lamp_id": "L", "name": "",
            "conditions": {}, "health": {"metrics": {}}, "srk": {},
        })
        assert vals[HistoryColumn.RESERVE] is None

    def test_cell_carries_the_interpretation_tooltip(self, qtbot):
        from app.health_history import COL_RESERVE
        table = QTableWidget(0, len(HISTORY_COLUMNS))
        qtbot.addWidget(table)
        from app.health_columns import reserve_tooltip
        explanation = reserve_tooltip(AppConfig())
        _populate(table, [self._sweep_entry()], reserve_tooltip=explanation)
        cell = table.item(0, COL_RESERVE)
        assert cell.text() == "15"
        tip = cell.toolTip()
        assert tip == explanation, "the cell carries what the caller built"
        # Miram-method bands: floor / healthy / watch boundaries.
        assert "50" in tip and "30" in tip and "15" in tip, \
            "bands must be in the hint"

    def test_a_record_of_a_spent_cathode_is_not_told_the_best_of_all(self, qtbot):
        """Made when a line twice as steep passed for a plateau: "50 or more"
        stood beside the tube that had nothing left."""
        from app.health_history import COL_RESERVE
        table = QTableWidget(0, len(HISTORY_COLUMNS))
        qtbot.addWidget(table)
        entry = self._sweep_entry(reserve=50.0, below_range=True)
        entry["srk"] = {"s": 1.66}
        entry["health"]["raw"]["ia_op"] = 8.24
        entry["health"]["emission_sweep"].update(
            plateau_slope_ma_per_v=2.2,
            curve=[{"uh": 6.3, "ia": 8.2}, {"uh": 3.15, "ia": 1.4}])
        _populate(table, [entry])
        # (told as an estimate: the knee lies between two points far apart)
        assert table.item(0, COL_RESERVE).text() == f"0 {WARNING_MARK}"

    def test_below_range_shows_a_lower_bound(self, qtbot):
        from app.health_history import COL_RESERVE
        table = QTableWidget(0, len(HISTORY_COLUMNS))
        qtbot.addWidget(table)
        _populate(table, [self._sweep_entry(reserve=30.0,
                                                         below_range=True)])
        cell = table.item(0, COL_RESERVE)
        assert cell.text() == "≥30"
        # Numeric sort key survives the decorated display.
        assert cell.data(Qt.ItemDataRole.EditRole) == 30.0


# ---------------------------------------------------------------------------
# percentages taken against a card that has other values by now
# ---------------------------------------------------------------------------

def _card(**values) -> LampConfig:
    """A 6P1P as its card is now."""
    base = dict(tube_type="6P1P", socket="B", anodes=1, warmup_s=60, topology=TOPOLOGY_PENTODE,
                uh=6.3, ih=0.0, ug1=-12.5, ua=250.0, ia=45.0, ug2=250.0, ig2=4.5,
                s=4.9, r=42.5, k=0.0, limits={}, ranges={})
    base.update(values)
    return LampConfig(**base)


def _run_of(s_pct=117.0, r_pct=90.0, ia_pct=100.0, *, ua=250.0, kind=REFERENCE_SOURCE_DATASHEET,
            mode=TOPOLOGY_PENTODE, servo=False, screen_score=80.0, **health) -> dict:
    """A run whose S was 117 % of the 4.1 mA/V the card had. The screen took
    5.625 mA: 80 % is the score of the card's 4.5 of 45."""
    return {"timestamp": "2026-04-14T02:10:16", "lamp_id": "P1_L2", "tube_type": "6P1P",
            "conditions": {"an": 1, "ua": ua, "ug1": -12.5, "ug2": 250.0, "ug2_mode": mode,
                           "bias_servo": servo},
            "measurement_points": [{"step": "op", "ia": 45.0, "ig2": 5.625}],
            "srk": {"s": 4.797, "r": 45.0, "k": 215.9, "mu_g1g2": 9.0},
            "health": {"index": 113.0, "reference_mode": kind, "raw": {"ia_op": 45.0},
                       "metrics": {"ia_pct": ia_pct, "s_pct": s_pct, "r_pct": r_pct,
                                   "k_pct": None, "screen_score": screen_score},
                       "bias_servo": {"status": BIAS_SERVO_OK if servo else BIAS_SERVO_DISABLED}, **health}}


class TestAPercentageOfAnEarlierCard:
    """A record keeps its percentages. The card of a 6P1P had the S of a
    6V6, 4.1 mA/V; corrected to 4.9, the same tube reads 98 % beside its
    117 of before, and the history tells the reader to look for wear."""

    def test_the_column_says_what_it_was_taken_against_and_what_it_would_be(self):
        notes = earlier_card_notes(_run_of(), _card())
        assert set(notes) == {COL_S_PCT, COL_R_PCT, COL_INDEX}
        unit = " " + t("health.Unit_s")
        value = t("health.Earlier_card_value", was="4.1" + unit, now="4.9" + unit)
        assert notes[COL_S_PCT] == value + " " + t("health.Earlier_card_percent", pct="98")
        assert "50 " in notes[COL_R_PCT] and "106" in notes[COL_R_PCT]
        assert notes[COL_INDEX].splitlines() == [
            t("health.Earlier_card_index"),
            t("health.Earlier_card_columns", mark=EARLIER_CARD_MARK)]

    def test_a_run_against_the_card_as_it_is_has_none(self):
        now = _run_of(s_pct=100.0 * 4.797 / 4.9, r_pct=100.0 * 45.0 / 42.5)
        assert earlier_card_notes(now, _card()) == {}
        # kept whole, a percentage is off by its rounding
        assert earlier_card_notes(_run_of(s_pct=98.0, r_pct=106.0), _card()) == {}

    @pytest.mark.parametrize("card, columns, part_of_the_index", [
        (dict(ia=50.0, ig2=5.0), {COL_IA_PCT}, True),      # the current
        (dict(s=5.5), {COL_S_PCT}, True),                  # S
        (dict(r=60.0), {COL_R_PCT}, False)])               # R is shown, not counted
    def test_the_index_is_marked_for_what_it_is_made_of(self, card, columns, part_of_the_index):
        notes = earlier_card_notes(_run_of(s_pct=98.0, r_pct=106.0), _card(**card))
        assert set(notes) == columns | ({COL_INDEX} if part_of_the_index else set())

    def test_the_share_of_the_screen_marks_the_index_alone(self):
        """No column shows it. A 6P18P had an Ig2 of 2 mA on its card, its
        sheet gives 10: its index gained by a tenth."""
        notes = earlier_card_notes(_run_of(s_pct=98.0, r_pct=106.0), _card(ig2=9.0))
        assert notes == {COL_INDEX: "\n".join((
            t("health.Earlier_card_index"),
            t("health.Earlier_card_screen", was="10", now="20")))}
        # a share above what a score at its ceiling allows tells nothing,
        # and a triode has no screen
        at_the_top = _run_of(s_pct=98.0, r_pct=106.0, screen_score=130.0)
        assert earlier_card_notes(at_the_top, _card(ig2=9.0)) == {}
        triode = _run_of(s_pct=98.0, r_pct=106.0, mode=TOPOLOGY_TRIODE)
        assert earlier_card_notes(triode, _card(ig2=9.0, topology=TOPOLOGY_TRIODE)) == {}

    def test_a_value_the_card_lacked_is_named_and_marks_no_column(self):
        notes = earlier_card_notes(
            _run_of(s_pct=None, r_pct=None, screen_score=None), _card())
        assert set(notes) == {COL_INDEX}
        # R was missing too, and is no part of the index
        assert notes[COL_INDEX].splitlines() == [
            t("health.Earlier_card_index"), t("health.Earlier_card_lacked", values="S, Ig2")]

    @pytest.mark.parametrize("more, lamp", [
        (dict(kind="type"), _card()),                       # another reference than the card
        # compared as that connection is, and the card gives none for it
        (dict(mode=TOPOLOGY_TRIODE_CONNECTED, cathode_current=True), _card()),
        ({}, None)])                                        # no card at all
    def test_what_was_not_compared_with_the_card_has_none(self, more, lamp):
        assert earlier_card_notes(_run_of(**more), lamp) == {}

    def test_a_run_compared_with_the_values_of_the_pentode_says_so(self):
        """With the screen on the anode R stood at 4 %, and the index at 113
        beside the runs marked."""
        run = _run_of(mode=TOPOLOGY_TRIODE_CONNECTED, r_pct=4.0)
        notes = earlier_card_notes(run, _card())
        assert set(notes) == {COL_IA_PCT, COL_S_PCT, COL_R_PCT, COL_INDEX}
        assert set(notes.values()) == {t("health.Earlier_card_pentode")}
        # the same of a card with values for the connection: they were not used
        tied = LampNominal(ua=250.0, ug1=-12.5, ug2=0.0, ia=49.5, ig2=0.0, s=5.0, r=1.9, k=9.5)
        assert earlier_card_notes(run, _card(triode_connected=tied)) == notes
        # a triode has no other connection
        triode = _card(topology=TOPOLOGY_TRIODE)
        assert t("health.Earlier_card_pentode") not in earlier_card_notes(run, triode).values()

    def test_a_run_of_that_connection_is_read_against_its_own_values(self):
        tied = LampNominal(ua=250.0, ug1=-12.5, ug2=0.0, ia=60.0, ig2=0.0, s=4.9, r=0.0, k=0.0)
        # 45 mA of the anode and 5.625 of the screen: 100 % of 50.625
        run = _run_of(mode=TOPOLOGY_TRIODE_CONNECTED, s_pct=98.0, r_pct=None, cathode_current=True,
                      cathode_slopes=True)
        run["srk"]["s_both"] = 4.797
        notes = earlier_card_notes(run, _card(triode_connected=tied))
        assert set(notes) == {COL_IA_PCT, COL_INDEX}
        assert "50.6 " in notes[COL_IA_PCT] and "60 " in notes[COL_IA_PCT]
        assert t("health.Earlier_card_percent", pct="84") in notes[COL_IA_PCT]

    @pytest.mark.parametrize("why", [
        dict(reference_no_values_for=TOPOLOGY_TRIODE_CONNECTED),
        dict(reference_screen_away_v=-50.0)])
    def test_a_run_compared_with_nothing_has_none(self, why):
        """"The card had no Ia then" was told of a card that has it."""
        tied = LampNominal(ua=250.0, ug1=-12.5, ug2=0.0, ia=49.5, ig2=0.0, s=5.0, r=1.9, k=9.5)
        run = _run_of(mode=TOPOLOGY_TRIODE_CONNECTED, ia_pct=None, s_pct=None, r_pct=None,
                      screen_score=None, cathode_current=True, **why)
        assert earlier_card_notes(run, _card(triode_connected=tied)) == {}

    def test_the_gain_of_a_pentode_is_that_to_its_screen(self):
        run = _run_of(s_pct=98.0, r_pct=106.0, reference_kind=REFERENCE_SOURCE_DATASHEET)
        run["health"]["metrics"]["k_pct"] = 90.0            # 9.0 of 10
        assert earlier_card_notes(run, _card(k=10.0)) == {}
        notes = earlier_card_notes(run, _card(k=8.0))
        assert set(notes) == {COL_K_PCT}
        assert t("health.Earlier_card_value", was="10", now="8") in notes[COL_K_PCT]

    @pytest.mark.parametrize("more, card, percent", [
        ({}, {}, "90"),                         # 9.0 of the 10 of the card
        (dict(ua=170.0), {}, None),             # at another point than the card's
        ({}, dict(ia=90.0), None)])             # both systems on the card, one in the run
    def test_one_taken_of_the_anode_says_what_it_is_of(self, more, card, percent):
        """Before a record named the kind of its reference, S x R of the
        anode - 216 - was divided by the 10 of the card: ">=130 %". Divided
        back into the gain to the screen it gave an "earlier card value" the
        card never had, another one in every record."""
        run = _run_of(s_pct=98.0, r_pct=106.0, **more)
        run["health"]["metrics"]["k_pct"] = 130.0
        said = t("health.Earlier_card_gain")
        if percent:
            said += " " + t("health.Earlier_card_gain_percent", pct=percent)
        assert earlier_card_notes(run, _card(k=10.0, **card))[COL_K_PCT] == said
        # no part of the index
        assert set(earlier_card_notes(_run_of(s_pct=98.0, r_pct=106.0), _card(k=10.0))) == set()

    def test_one_taken_of_the_anode_is_no_word_on_the_card(self):
        """Read as a K of 5.4 the card had, it made the card one of another
        thing, and the other figures lost what they would be now."""
        run = _run_of(s_pct=117.0, r_pct=106.0)
        run["health"]["metrics"]["k_pct"] = 130.0
        run["srk"]["mu_g1g2"] = 7.0
        notes = earlier_card_notes(run, _card(k=10.0))
        assert t("health.Earlier_card_percent", pct="98") in notes[COL_S_PCT]
        assert t("health.Earlier_card_gain_percent", pct="70") in notes[COL_K_PCT]

    def test_the_gain_of_the_anode_is_told_where_there_is_something_to_compare(self):
        run = _run_of(s_pct=98.0, r_pct=106.0)
        run["health"]["metrics"]["k_pct"] = 130.0
        assert earlier_card_notes(run, _card(k=0.0)) == {}          # the card gives none
        del run["srk"]["mu_g1g2"]                                   # the screen was not measured
        assert earlier_card_notes(run, _card(k=10.0)) == {COL_K_PCT: t("health.Earlier_card_gain")}
        triode = _run_of(s_pct=98.0, r_pct=106.0, mode=TOPOLOGY_TRIODE)
        triode["health"]["metrics"]["k_pct"] = 80.0                 # 215.9 of 269.9
        notes = earlier_card_notes(triode, _card(k=216.0, topology=TOPOLOGY_TRIODE))
        assert "270" in notes[COL_K_PCT]                            # that was its own figure
        assert t("health.Earlier_card_gain") not in notes[COL_K_PCT]

    def test_a_figure_at_its_ceiling_tells_the_most_the_card_can_have_had(self):
        """A 6P18P read ">=130 %" of a card with 53 mA and 102 % of one with 73:
        beside each other the tube had lost a quarter of its current."""
        notes = earlier_card_notes(_run_of(s_pct=130.0, r_pct=106.0), _card())
        assert set(notes) == {COL_S_PCT, COL_INDEX}
        unit = " " + t("health.Unit_s")
        assert notes[COL_S_PCT] == (
            t("health.Earlier_card_at_most", was="3.69" + unit, now="4.9" + unit)
            + " " + t("health.Earlier_card_percent", pct="98"))
        # a tube above the ceiling of the card it has now tells nothing
        assert earlier_card_notes(_run_of(s_pct=130.0, r_pct=106.0), _card(s=3.6)) == {}

    def test_the_share_of_the_screen_at_its_ceiling_tells_the_least(self):
        run = _run_of(s_pct=98.0, r_pct=106.0, screen_score=130.0)
        assert earlier_card_notes(run, _card()) == {COL_INDEX: "\n".join((
            t("health.Earlier_card_index"),
            t("health.Earlier_card_screen_at_least", was="16.2", now="10")))}

    def test_the_current_is_judged_with_the_servo_as_without(self):
        """Every record names the servo, used or not."""
        for servo in (False, True):
            notes = earlier_card_notes(_run_of(ia_pct=60.0, servo=servo), _card())
            assert COL_IA_PCT in notes, servo

    def test_a_servo_that_sought_another_current_gives_no_new_percentage(self):
        """It would bring the tube to another point now, and S with it."""
        percent = t("health.Earlier_card_percent", pct="98")
        base = dict(s_pct=117.0, r_pct=106.0, servo=True)
        assert percent in earlier_card_notes(_run_of(**base), _card())[COL_S_PCT]
        moved = earlier_card_notes(_run_of(**base), _card(ia=50.0, ig2=5.0))
        assert percent not in moved[COL_S_PCT] and COL_IA_PCT in moved

    def test_the_screen_is_read_where_the_servo_left_the_tube(self):
        """The first reading is of the plan bias, the score of the last."""
        run = _run_of(s_pct=98.0, r_pct=106.0, servo=True)
        run["measurement_points"] = [
            {"step": "op", "ia": 30.0, "ig2": 2.0}, {"step": "bias_servo", "ia": 40.0, "ig2": 4.0},
            {"step": STEP_BIAS_SERVO_OP, "ia": 45.0, "ig2": 5.625}]
        assert earlier_card_notes(run, _card()) == {}
        assert COL_INDEX in earlier_card_notes(run, _card(ig2=9.0))

    @pytest.mark.parametrize("run, lamp", [
        (_run_of(ua=170.0), _card()),                       # another point than the card's
        (_run_of(), _card(ia=90.0))])                       # both systems on the card, one in the run
    def test_where_the_two_do_not_compare_no_new_percentage_is_given(self, run, lamp):
        notes = earlier_card_notes(run, lamp)
        unit = " " + t("health.Unit_s")
        assert notes[COL_S_PCT] == t("health.Earlier_card_value", was="4.1" + unit,
                                     now="4.9" + unit)

    def test_the_table_marks_them(self, qtbot):
        table = QTableWidget(0, len(HISTORY_COLUMNS))
        qtbot.addWidget(table)
        _populate(table, [_run_of()], lamps=[_card()])
        texts = {col: table.item(0, col).text() for col in (COL_INDEX, COL_IA_PCT, COL_S_PCT)}
        assert texts == {COL_INDEX: "113" + EARLIER_CARD_MARK, COL_IA_PCT: "100",
                         COL_S_PCT: "117" + EARLIER_CARD_MARK}
        assert "98" in table.item(0, COL_S_PCT).toolTip()
        assert table.item(0, COL_INDEX).toolTip().startswith(t("health.Earlier_card_index"))
        # the figure sorts as the number it is
        assert table.item(0, COL_S_PCT).data(Qt.ItemDataRole.EditRole) == 117.0
        _populate(table, [_run_of()])           # without the cards nothing is said
        assert table.item(0, COL_S_PCT).text() == "117"

    def test_the_columns_are_those_of_the_table(self):
        tips = [column.tip_key for column in HISTORY_COLUMNS]
        assert [tips[col] for col in (COL_IA_PCT, COL_S_PCT, COL_R_PCT, COL_K_PCT)] == [
            "tip.Health_col_ia_pct", "tip.Health_col_s_pct", "tip.Health_col_r_pct",
            "tip.Health_col_k_pct"]
        assert tips[COL_INDEX] == TIP_INDEX

    def test_the_tab_hands_its_cards_over(self, qtbot, monkeypatch):
        """The call site: without the cards the table marks nothing."""
        from app import health_history_table
        monkeypatch.setattr(health_history_table, "list_health_entries", lambda tube_type: [_run_of()])
        tab = make_health_tab()
        qtbot.addWidget(tab)
        tab.ctx.get_lamps = lambda: [_card()]
        tab.refresh_lamps()
        assert tab.tube_combo.currentText() == "6P1P"
        tab.history.reload()
        assert tab.table.item(0, COL_S_PCT).text() == "117" + EARLIER_CARD_MARK
