"""The tube reference window: search, filters, the table and its link to
the card.

The world is ``tests/_tube_fixtures.py``: seven rows where every filter
keeps a different set. Expected row sets are written out by hand from
that world, not computed with the filter functions under test.
"""
from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from app.tube_browser import (
    COL_FOUND_BY,
    COL_KIND,
    COLUMNS,
    GROUP_BUTTONS,
    SOCKET_NONE,
    TubeBrowser,
    load_reference_data,
)
from app.tube_card_builder import kind_label
from app.ui_theme import COLOR_TUBES_REFERENCE_ONLY
from app.widget_factory import NoValueItem
from lm19.label_formats import NO_VALUE
from i18n_setup import t
from lm19.config import load_lamps
from lm19.tube_bases import BASE_NOVAL, BASE_OCTAL, BASE_UX4
from lm19.tube_reference import (
    GROUP_DUAL_TRIODES,
    GROUP_PENTODES,
    GROUP_TRIODE_PENTODES,
    GROUP_TRIODES,
    HEATER_12V6,
    HEATER_6V3,
    HEATER_OTHER,
    HEATER_SERIES,
    KIND_GROUPS,
    TABLE_FIELDS,
)
from tests._tube_fixtures import SOVIET_6P14P, keys_sorted, world_data
from tests._ui_probe import tooltip_complaints

pytestmark = pytest.mark.usefixtures("qapp")


def test_a_letter_typed_in_the_search_fills_no_card_anew(browser, monkeypatch):
    """The row stays the one selected: with thirty scans laid over its model
    each letter held the window for a second."""
    browser.select_key(browser.current_key())
    filled = []
    monkeypatch.setattr(browser.card, "_fill_models", lambda record: filled.append(record.key))
    key = browser.current_key()
    for text in (key[:1], key[:2], key):
        browser.search_edit.setText(text)
        assert browser.current_key() == key
    assert filled == []
    other = next(record.key for record in browser._data.records if record.key != key)
    browser.search_edit.setText("")
    browser.select_key(other)
    assert filled == [other]


@pytest.fixture()
def browser(tmp_path):
    widget = TubeBrowser(world_data(tmp_path))
    yield widget
    widget.close()


def _column_index(code: str) -> int:
    return [c.code for c in COLUMNS].index(code)


def _set_combo(combo, value) -> None:
    index = combo.findData(value)
    assert index >= 0, value
    combo.setCurrentIndex(index)


class TestRows:
    def test_every_row_is_shown_in_key_order_at_first(self, browser):
        assert browser.shown_keys() == keys_sorted()
        assert browser.current_key() == keys_sorted()[0]

    def test_the_columns_are_the_type_columns_then_the_table_fields(self):
        assert tuple(c.code for c in COLUMNS[-len(TABLE_FIELDS):]) == TABLE_FIELDS
        assert tuple(g for g, _ in GROUP_BUTTONS[1:]) == KIND_GROUPS

    def test_every_column_title_explains_itself(self, browser):
        for i in range(browser.table.columnCount()):
            tip = browser.table.horizontalHeaderItem(i).toolTip()
            assert tip and not tip.startswith("tip."), i

    def test_rows_for_calculation_only_are_violet(self, browser):
        for i, key in enumerate(browser.shown_keys()):
            color = browser.table.item(i, 0).foreground().color()
            violet = color == QColor(COLOR_TUBES_REFERENCE_ONLY)
            assert violet == (key in ("BIGDHT", "SMALLDHT")), key

    def test_a_missing_value_is_a_dash_that_sorts_last(self, browser):
        column = _column_index("ug2")
        row = browser.shown_keys().index("ECC82")
        assert browser.table.item(row, column).text() == NO_VALUE
        browser.table.sortItems(column, Qt.SortOrder.AscendingOrder)
        dashes = [isinstance(browser.table.item(i, column), NoValueItem)
                  for i in range(browser.table.rowCount())]
        assert True in dashes and False in dashes
        assert dashes == sorted(dashes), "a dash stands before a value"

    def test_a_value_column_sorts_by_number(self, browser):
        column = _column_index("ia")
        browser.table.sortItems(column, Qt.SortOrder.AscendingOrder)
        values = [browser.table.item(i, column).data(Qt.ItemDataRole.EditRole)
                  for i in range(browser.table.rowCount())]
        numbers = [v for v in values if isinstance(v, float)]
        assert numbers == sorted(numbers) and len(numbers) >= 4


    def test_an_order_chosen_by_a_header_ends_with_new_words(self, browser):
        """... and not with every filter and every visit to another tab: sorted
        by slope for the steepest pentode, the table went back to the alphabet."""
        in_order = browser.shown_keys()
        browser.table.sortByColumn(_column_index("ia"), Qt.SortOrder.DescendingOrder)     # (a click on its header)
        by_current = browser.shown_keys()
        assert by_current != in_order
        browser.marked_check.setChecked(True)
        browser.marked_check.setChecked(False)
        assert browser.shown_keys() == by_current
        browser.set_search_text("e")
        browser.set_search_text("")
        assert browser.shown_keys() == in_order


def test_a_kind_cut_by_its_column_is_told_whole(browser):
    column, row = _column_index(COL_KIND), browser.shown_keys().index("EL84")
    cell = browser.table.item(row, column)
    kind = browser._by_key["EL84"].kind
    assert (cell.text(), cell.toolTip()) == (kind_label(kind), kind_label(kind, full=True))


class TestSearch:
    def test_another_name_finds_its_row_and_says_which(self, browser):
        browser.set_search_text("6p14p")
        assert browser.shown_keys() == ["EL84"]
        column = _column_index(COL_FOUND_BY)
        assert not browser.table.isColumnHidden(column)
        assert browser.table.item(0, column).text() == t("tubes.found_name", name=SOVIET_6P14P)

    def test_a_search_by_type_hides_the_found_by_column(self, browser):
        browser.set_search_text("el8")
        assert browser.shown_keys() == ["EL84"]
        assert browser.table.isColumnHidden(_column_index(COL_FOUND_BY))

    def test_type_hits_come_before_hits_on_other_names(self, browser):
        browser.set_search_text("ecc8")
        assert browser.shown_keys()[:2] == ["ECC82", "ECC83"]

    def test_clearing_the_search_brings_every_row_back(self, browser):
        browser.set_search_text("6bq5")
        browser.set_search_text("")
        assert browser.shown_keys() == keys_sorted()


class TestFilters:
    @pytest.mark.parametrize("group, expected", [
        (None, keys_sorted()),
        (GROUP_TRIODES, ["BIGDHT", "SMALLDHT"]),
        (GROUP_DUAL_TRIODES, ["6SC7", "ECC82", "ECC83"]),
        (GROUP_PENTODES, ["6P18X", "EL84"]),
        (GROUP_TRIODE_PENTODES, []),
    ])
    def test_each_kind_button_keeps_its_rows(self, browser, group, expected):
        index = [g for g, _ in GROUP_BUTTONS].index(group)
        browser.group_buttons.button(index).click()
        assert browser.shown_keys() == expected

    @pytest.mark.parametrize("value, expected", [
        ("B", ["6P18X", "EL84"]), ("G", ["ECC82", "ECC83"]), ("J", ["6SC7"]),
        (SOCKET_NONE, ["BIGDHT", "SMALLDHT"]),
    ])
    def test_the_socket_filter(self, browser, value, expected):
        _set_combo(browser.socket_combo, value)
        assert browser.shown_keys() == expected

    @pytest.mark.parametrize("value, expected", [
        (BASE_NOVAL, ["6P18X", "ECC82", "EL84"]), (BASE_OCTAL, ["6SC7"]),
        (BASE_UX4, ["BIGDHT", "SMALLDHT"]),
    ])
    def test_the_base_filter(self, browser, value, expected):
        _set_combo(browser.base_combo, value)
        assert browser.shown_keys() == expected

    @pytest.mark.parametrize("value, expected", [
        (HEATER_6V3, ["6P18X", "6SC7", "ECC83", "EL84"]), (HEATER_12V6, ["ECC82"]),
        (HEATER_OTHER, ["BIGDHT", "SMALLDHT"]), (HEATER_SERIES, []),
    ])
    def test_the_heater_filter(self, browser, value, expected):
        _set_combo(browser.heater_combo, value)
        assert browser.shown_keys() == expected

    def test_the_heater_items_and_their_tooltip_name_the_voltages_of_the_classes(self, browser):
        combo = browser.heater_combo
        items = [combo.itemText(i) for i in range(1, combo.count())]
        assert items[:2] == [t("tubes.value_v", v="6.3"), t("tubes.value_v", v="12.6")]
        assert "%{" not in combo.toolTip()
        assert t("tubes.value_v", v="6.3") in combo.toolTip()
        assert t("tubes.value_v", v="12.6") in combo.toolTip()

    def test_my_measurements_and_the_tester_filters(self, browser):
        browser.mine_check.setChecked(True)
        assert browser.shown_keys() == ["ECC82", "EL84"]
        browser.mine_check.setChecked(False)
        browser.tester_check.setChecked(True)
        assert "BIGDHT" not in browser.shown_keys() and "SMALLDHT" in browser.shown_keys()

    def test_the_triode_view_shows_the_tied_values(self, browser):
        column = _column_index("ua")
        _set_combo(browser.mode_combo, True)
        keys = browser.shown_keys()
        assert browser.table.item(keys.index("EL84"), _column_index("ug1")).text() == \
            chr(0x2212) + "9.2"
        assert isinstance(browser.table.item(keys.index("6P18X"), column), NoValueItem)

    def test_the_status_counts_shown_of_total(self, browser):
        _set_combo(browser.socket_combo, "J")
        assert browser.status_label.text() == t("tubes.status", shown=1, total=7)


class TestSelection:
    def test_the_card_follows_the_row_selected(self, browser):
        seen = []
        browser.row_selected.connect(seen.append)
        assert browser.select_key("6SC7")
        assert browser.card.record().key == "6SC7" and seen[-1] == "6SC7"

    def test_the_selection_stays_while_its_row_is_shown(self, browser):
        browser.select_key("EL84")
        browser.set_search_text("el")
        assert browser.current_key() == "EL84"

    def test_a_row_filtered_out_hands_the_card_to_the_first_shown(self, browser):
        browser.select_key("EL84")
        _set_combo(browser.socket_combo, "G")
        assert browser.current_key() == "ECC82"
        assert browser.card.record().key == "ECC82"

    def test_no_row_empties_the_card(self, browser):
        browser.set_search_text("nothing-like-this")
        assert browser.shown_keys() == [] and browser.card.record() is None

    def test_activating_a_row_reports_its_key(self, browser):
        seen = []
        browser.row_activated.connect(seen.append)
        row = browser.shown_keys().index("ECC82")
        browser.table.itemActivated.emit(browser.table.item(row, 2))
        assert seen == ["ECC82"]

    def test_a_restriction_shows_only_the_rows_given(self, browser):
        browser.set_row_restriction(["EL84", "ECC83"])
        assert browser.shown_keys() == ["ECC83", "EL84"]
        assert browser.status_label.text() == t("tubes.status", shown=2, total=2)
        browser.set_row_restriction(None)
        assert browser.shown_keys() == keys_sorted()


class TestNewData:
    def test_new_rows_refill_the_filters_and_keep_what_is_chosen(self, browser, tmp_path):
        from dataclasses import replace
        _set_combo(browser.socket_combo, "G")
        world = world_data(tmp_path)
        without_j = replace(world, records=tuple(r for r in world.records if r.socket != "J"))
        browser.set_data(without_j)
        sockets = [browser.socket_combo.itemData(i) for i in range(browser.socket_combo.count())]
        assert "J" not in sockets and browser.socket_combo.currentData() == "G"
        assert browser.shown_keys() == ["ECC82", "ECC83"]
        assert browser.card.record().key == "ECC82"

    def test_the_card_takes_its_analogs_from_the_new_rows(self, browser, tmp_path):
        from dataclasses import replace
        world = world_data(tmp_path)
        browser.set_data(replace(world, records=tuple(
            r for r in world.records if r.key != "6P18X")))
        browser.select_key("EL84")
        names = [browser.card.w.analogs_table.item(i, 0).text()
                 for i in range(browser.card.w.analogs_table.rowCount())]
        assert "6P18X" not in names and "6BQ5" in names

    def test_a_chosen_socket_the_new_rows_lack_falls_back_to_any(self, browser, tmp_path):
        from dataclasses import replace
        _set_combo(browser.socket_combo, "J")
        world = world_data(tmp_path)
        browser.set_data(replace(world, records=tuple(
            r for r in world.records if r.socket != "J")))
        assert browser.socket_combo.currentData() is None
        assert len(browser.shown_keys()) == 6


class TestTexts:
    def test_every_control_has_a_tooltip(self, browser):
        assert tooltip_complaints(browser) == []

    def test_unread_catalogue_entries_are_said(self, tmp_path):
        from dataclasses import replace
        data = replace(world_data(tmp_path), problems=("basing X: bad", "tube Y: bad"))
        widget = TubeBrowser(data)
        assert not widget.problems_label.isHidden()
        assert widget.problems_label.text() == t("tubes.data_problems", count=2)
        assert TubeBrowser(world_data(tmp_path)).problems_label.isHidden()


def test_the_shipped_data_loads_with_the_user_stores_read_only():
    data = load_reference_data(load_lamps())
    assert data.problems == ()
    keys = {r.key for r in data.records}
    assert {"EL84", "6SN7", "ECC82"} <= keys
    assert all(r.measurements == 0 and r.health_records == 0 for r in data.records)
