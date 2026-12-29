"""Tube types side by side in the reference window: the marks in the table
and the comparison that takes the card's place.

Built on the small world of ``tests/_tube_fixtures.py``. Expected texts
come from the locale through ``t()`` with the values the test chose, and
expected colours from the theme's tokens, never from the code under test.
"""
from __future__ import annotations

import dataclasses
from typing import List

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

import app.tube_browser as tb
from app.tube_browser import COL_MARK, COLUMNS, VIEW_CARD, VIEW_COMPARISON, TubeBrowser
from app.tube_card_text import DOT_JOINER, MINUS, number_text
from app.tube_compare import (
    TypeComparison,
    BASE_BADGE,
    COMPARE_PAGES,
    PAGE_MODES,
    PINOUT_BADGES,
    ROW_LABEL_KEYS,
    ROW_SOURCE_KEYS,
    TUBE_DASHES,
    change_text,
    mode_values_text,
)
from app.pinout_view import SECTION_MARKS
from app.ui_theme import COLOR_WARN_BG, badge_stylesheet
from i18n_setup import available_locales, locale_override, t
from lm19.constants import MODEL_TYPE_KOREN
from lm19.plot_style import COMPARE_PA_COLOR, MODEL_PLOT_POINT_COLOR, REFERENCE_LEVEL_COLORS
from lm19.tube_catalog import (
    ELECTRODE_ANODE,
    ELECTRODE_GRID1,
    MODE_CIRCUIT_PUSH_PULL,
    SECTION_SECOND,
    SIGNAL_A1,
    catalogue,
    panel,
)
from lm19.tube_reference_compare import (
    COMPARE_MAX,
    COMPARE_MIN,
    DIFFERENCE_SHOWN_REL,
    PARAM_ROWS,
    PINOUT_DIFFERS_FROM_BASE,
    PINOUT_NOT_KNOWN,
    PINOUT_OTHER_BASE,
    PINOUT_SAME_AS_BASE,
    ROW_HEATER,
    ROW_IA,
    ROW_PA_MAX,
    analogs_to_mark,
    compare_pinout,
    curve_plan,
    load_reference_model,
    mode_kinds,
)
from lm19.config import load_lamps
from lm19.tube_reference import build_records
from tests._tube_fixtures import world_data

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture()
def browser(tmp_path):
    widget = TubeBrowser(world_data(tmp_path))
    yield widget
    widget.close()


def _mark_item(browser: TubeBrowser, key: str):
    row = browser.shown_keys().index(key)
    return browser.table.item(row, COLUMNS.index(next(c for c in COLUMNS if c.code == COL_MARK)))


def _tick(browser: TubeBrowser, key: str, on: bool = True) -> None:
    """Tick a row the way a click does: the item's check state changes."""
    _mark_item(browser, key).setCheckState(Qt.CheckState.Checked if on
                                           else Qt.CheckState.Unchecked)


def _ticked_rows(browser: TubeBrowser) -> List[str]:
    return [key for key in browser.shown_keys()
            if _mark_item(browser, key).checkState() == Qt.CheckState.Checked]


class TestTheMarks:
    def test_a_tick_marks_the_row_and_the_first_is_the_base(self, browser):
        _tick(browser, "EL84")
        _tick(browser, "6P18X")
        assert browser.marks() == ["EL84", "6P18X"]
        _tick(browser, "EL84", on=False)
        assert browser.marks() == ["6P18X"]

    def test_the_marks_stay_through_search_and_filters(self, browser):
        browser.set_search_text("EL84")
        _tick(browser, "EL84")
        browser.set_search_text("6P18")
        _tick(browser, "6P18X")
        browser.set_search_text("")
        browser.tester_check.setChecked(True)
        browser.tester_check.setChecked(False)
        assert browser.marks() == ["EL84", "6P18X"]
        assert sorted(_ticked_rows(browser)) == ["6P18X", "EL84"]

    def test_only_marked_shows_the_marked_rows(self, browser):
        browser.set_marks(["ECC82", "EL84"])
        browser.marked_check.setChecked(True)
        assert sorted(browser.shown_keys()) == ["ECC82", "EL84"]
        _tick(browser, "ECC82", on=False)
        assert "ECC82" in browser.shown_keys()      # (its cell is not taken out of the table inside its own signal)
        QApplication.processEvents()
        assert browser.shown_keys() == ["EL84"]
        browser.marked_check.setChecked(False)
        assert len(browser.shown_keys()) == len(browser.records())

    def test_a_tick_past_the_limit_is_refused_and_said(self, browser):
        keys = [r.key for r in browser.records()][:COMPARE_MAX + 1]
        for key in keys[:COMPARE_MAX]:
            _tick(browser, key)
        _tick(browser, keys[COMPARE_MAX])
        assert browser.marks() == keys[:COMPARE_MAX]
        assert _mark_item(browser, keys[COMPARE_MAX]).checkState() == Qt.CheckState.Unchecked
        assert browser.marks_label.text() == t("tubes.marks_full", max=COMPARE_MAX)

    def test_the_comparison_needs_two_marks(self, browser):
        assert not browser.compare_view_button.isEnabled()
        assert browser.compare_view_button.text() == t("tubes.view_compare", count=0)
        assert browser.marks_label.text() == t("tubes.marks_none", min=COMPARE_MIN,
                                               max=COMPARE_MAX)
        _tick(browser, "EL84")
        assert not browser.compare_view_button.isEnabled()
        browser.show_comparison(True)
        assert browser.stack.currentIndex() == VIEW_CARD
        _tick(browser, "ECC82")
        assert browser.compare_view_button.isEnabled()
        assert browser.compare_view_button.text() == t("tubes.view_compare", count=2)

    def test_the_line_names_the_marks_the_base_in_bold(self, browser):
        browser.set_marks(["ECC82", "EL84"])
        assert browser.marks_label.text() == t(
            "tubes.marks_line", tubes=DOT_JOINER.join(["<b>ECC82</b>", "EL84"]))

    def test_the_toggle_shows_the_marked_tubes_in_their_order(self, browser):
        browser.set_marks(["ECC82", "EL84", "6SC7"])
        browser.compare_view_button.click()
        assert browser.stack.currentIndex() == VIEW_COMPARISON and browser.comparison_shown()
        assert [r.key for r in browser.comparison.records()] == ["ECC82", "EL84", "6SC7"]
        browser.card_view_button.click()
        assert browser.stack.currentIndex() == VIEW_CARD

    def test_the_comparison_follows_a_new_mark_and_falls_back_below_two(self, browser):
        browser.set_marks(["ECC82", "EL84"])
        browser.show_comparison(True)
        _tick(browser, "6SC7")
        assert [r.key for r in browser.comparison.records()] == ["ECC82", "EL84", "6SC7"]
        _tick(browser, "EL84", on=False)
        _tick(browser, "6SC7", on=False)
        assert browser.stack.currentIndex() == VIEW_CARD
        assert browser.card_view_button.isChecked()

    def test_mark_analogs_ticks_the_selected_and_its_analogs(self, browser, monkeypatch):
        calls = []
        real = tb.analogs_to_mark

        def spy(record, records, limit):
            calls.append((record.key, limit))
            return real(record, records, limit)

        monkeypatch.setattr(tb, "analogs_to_mark", spy)
        browser.select_key("EL84")
        browser.mark_analogs_button.click()
        assert calls == [("EL84", COMPARE_MAX)]
        expected = analogs_to_mark(browser.record("EL84"), browser.records(), COMPARE_MAX)
        assert browser.marks() == expected and expected[0] == "EL84" and len(expected) > 1
        assert sorted(_ticked_rows(browser)) == sorted(expected)

    def test_clear_marks_unticks_everything(self, browser):
        browser.set_marks(["ECC82", "EL84"])
        assert browser.clear_marks_button.isEnabled()
        browser.clear_marks_button.click()
        assert browser.marks() == [] and _ticked_rows(browser) == []
        assert not browser.clear_marks_button.isEnabled()

    def test_new_data_keeps_the_marks_of_the_rows_it_still_has(self, browser, tmp_path):
        browser.set_marks(["ECC82", "EL84"])
        data = world_data(tmp_path)
        fewer = type(data)(records=tuple(r for r in data.records if r.key != "ECC82"),
                           tables=data.tables, panel=data.panel, limits=data.limits,
                           datasheets=data.datasheets, problems=())
        browser.set_data(fewer)
        assert browser.marks() == ["EL84"]

    def test_set_marks_takes_known_rows_once_and_at_most_the_limit(self, browser):
        browser.set_marks(["EL84", "NOPE", "EL84", "ECC82", "6SC7", "6P18X", "ECC83"])
        assert browser.marks() == ["EL84", "ECC82", "6SC7", "6P18X"][:COMPARE_MAX]

    def test_every_control_explains_itself(self, browser):
        for widget in (browser.card_view_button, browser.compare_view_button,
                       browser.mark_analogs_button, browser.clear_marks_button,
                       browser.marked_check):
            tip = widget.toolTip()
            assert tip and not tip.startswith("tip.") and "%{" not in tip


def _comparison(tmp_path, keys: List[str]) -> TypeComparison:
    data = world_data(tmp_path)
    by_key = {r.key: r for r in data.records}
    widget = TypeComparison(panel())
    widget.set_records([by_key[k] for k in keys])
    return widget


def _texts(table, column: int) -> List[str]:
    return [table.item(i, column).text() for i in range(table.rowCount())]


class TestTheParametersPage:
    def test_every_row_has_a_title_and_a_source(self):
        assert set(ROW_LABEL_KEYS) == set(PARAM_ROWS)
        assert set(ROW_SOURCE_KEYS) == set(PARAM_ROWS)

    def test_the_rows_and_columns(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6P18X", "ECC82"])
        table = widget.params_table
        assert _texts(table, 0) == [t(ROW_LABEL_KEYS[code]) for code in PARAM_ROWS]
        titles = [table.horizontalHeaderItem(j).text() for j in range(table.columnCount())]
        assert titles == ["", t("tubes.cmp_base_column", tube="EL84"), "6P18X", "ECC82"]
        assert table.item(0, 1).font().bold() and not table.item(0, 2).font().bold()

    def test_a_value_apart_from_the_base_is_tinted_with_its_change(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6P18X"])
        table = widget.params_table
        ia_row, pa_row = PARAM_ROWS.index(ROW_IA), PARAM_ROWS.index(ROW_PA_MAX)
        ia = table.item(ia_row, 2)
        # 70 mA against 48 mA: +46 %
        assert ia.text() == t("tubes.cmp_change", value="70", change="+46")
        assert ia.background().color() == QColor(COLOR_WARN_BG)
        pa = table.item(pa_row, 2)
        assert pa.text() == "12" and pa.background().color() != QColor(COLOR_WARN_BG)
        assert table.item(ia_row, 1).text() == "48"

    def test_the_change_of_a_heater_says_it_is_of_its_power(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6P18X"])
        row = PARAM_ROWS.index(ROW_HEATER)
        text = widget.params_table.item(row, 2).text()
        assert text == t("tubes.cmp_change_power", change="+18",
                         value=t("tubes.heater_volts_amps", uh="6.3", ih="0.9"))

    def test_each_cell_tells_where_its_value_comes_from(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6P18X"])
        table = widget.params_table
        for i, code in enumerate(PARAM_ROWS):
            for j in range(table.columnCount()):
                assert table.item(i, j).toolTip() == t(ROW_SOURCE_KEYS[code]), (code, j)

    def test_the_note_says_how_a_difference_is_marked(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6SC7"])
        assert widget.params_note.text() == t(
            "tubes.cmp_note_params", share=number_text(100.0 * DIFFERENCE_SHOWN_REL))

    def test_a_tube_given_by_the_pair_is_named_under_the_table(self, tmp_path):
        """Its current, S and limits stand beside those of single tubes."""
        widget = _comparison(tmp_path, ["EL84", "ECC82", "6SC7"])
        single = widget._records
        pair = [dataclasses.replace(r, lamp=dataclasses.replace(r.lamp, anodes=1))
                if r.key == "6SC7" else r for r in single]
        assert [r.key for r in pair if r.systems_together] == ["6SC7"]
        words = t("tubes.cmp_note_pair", tubes="6SC7")
        assert words not in widget.params_note.text()
        widget.set_records(pair)
        assert widget.params_note.text().endswith(" " + words)
        # the note is of the tubes compared now
        widget.set_records(single)
        assert words not in widget.params_note.text()

    @pytest.mark.parametrize("change, text", [(0.456, "+46"), (-0.064, MINUS + "6"),
                                              (0.004, ""), (-0.004, "")])
    def test_a_change_is_a_whole_signed_percentage(self, change, text):
        assert change_text(change) == text


class TestThePinoutsPage:
    def test_a_column_per_tube_with_what_its_pinout_means(self, tmp_path):
        keys = ["EL84", "6P18X", "ECC82", "6SC7", "ECC83"][:COMPARE_MAX]
        widget = _comparison(tmp_path, keys)
        data = {r.key: r for r in world_data(tmp_path).records}
        assert [c.title.text().split(DOT_JOINER)[0] for c in widget.pinout_columns] == keys
        base = data["EL84"]
        assert widget.pinout_columns[0].verdict.text() == t("tubes.cmp_pin_base")
        assert widget.pinout_columns[0].verdict.styleSheet() == badge_stylesheet(*BASE_BADGE)
        verdicts = {}
        for column, key in zip(widget.pinout_columns[1:], keys[1:]):
            comparison = compare_pinout(base, data[key], panel())
            verdicts[key] = comparison.verdict
            assert column.verdict.styleSheet() == badge_stylesheet(
                *PINOUT_BADGES[comparison.verdict]), key
        assert verdicts == {"6P18X": PINOUT_SAME_AS_BASE, "ECC82": PINOUT_DIFFERS_FROM_BASE,
                            "6SC7": PINOUT_OTHER_BASE}
        same, differs, other = (c.verdict.text() for c in widget.pinout_columns[1:4])
        assert same == t("tubes.cmp_pin_same_socket", base="EL84", socket="B")
        assert other == t("tubes.cmp_pin_other_base_socket", base=t("tubes.base_octal"),
                          socket="B")
        # ECC82 on EL84's socket: the anode supply of pin 7 meets its grid
        grid = ELECTRODE_GRID1 + SECTION_MARKS[SECTION_SECOND]
        assert t("tubes.cmp_pin_one", pin=7, base=ELECTRODE_ANODE, other=grid) in differs
        assert t("tubes.cmp_pin_signal", pin=7, signal=SIGNAL_A1, other=grid) in differs

    def test_a_pinout_the_reference_lacks(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "ECC83"])
        column = widget.pinout_columns[1]
        assert column.verdict.text() == t("tubes.cmp_pin_unknown")
        assert column.verdict.styleSheet() == badge_stylesheet(*PINOUT_BADGES[PINOUT_NOT_KNOWN])
        assert column.view.layout_shown() is None
        assert widget.pinout_columns[0].view.layout_shown() is not None

    def test_the_heater_against_the_base(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6P18X"])
        assert widget.pinout_columns[0].heater.text() == t(
            "tubes.cmp_heater_base", heater=t("tubes.heater_volts_amps", uh="6.3", ih="0.76"))
        assert widget.pinout_columns[1].heater.text() == t(
            "tubes.cmp_heater_other", heater=t("tubes.heater_volts_amps", uh="6.3", ih="0.9"),
            base="EL84", base_heater=t("tubes.heater_volts_amps", uh="6.3", ih="0.76"))

    def test_new_tubes_replace_the_columns(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6P18X", "ECC82"])
        old = [c.frame for c in widget.pinout_columns]
        data = {r.key: r for r in world_data(tmp_path).records}
        widget.set_records([data["ECC82"], data["EL84"]])
        assert len(widget.pinout_columns) == 2
        assert all(frame.parent() is None for frame in old)


class TestTheModesPage:
    def test_the_tester_row_then_a_row_per_kind(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "SMALLDHT", "6P18X"])
        data = {r.key: r for r in world_data(tmp_path).records}
        kinds = mode_kinds([data["EL84"], data["SMALLDHT"], data["6P18X"]])
        assert widget.modes_table.rowCount() == 1 + len(kinds)
        assert widget.modes_table.item(0, 0).text() == t("tubes.mode_tester")
        tester = widget.modes_table.item(0, 1).text()
        assert tester.startswith(mode_values_text({"ua": 250.0, "ug2": 250.0, "ug1": -7.3,
                                                   "ia": 48.0}))
        assert widget.modes_table.item(0, 2).text() == t("tubes.cmp_mode_no_card")
        # EL84's pentode class A mode, from its sheet, with the source on the next line
        first = widget.modes_table.item(1, 1).text().split("\n")
        assert first[0] == mode_values_text(data["EL84"].tube.modes[0].values)
        assert first[1] == t("tubes.source_page", doc="Sheet 1969", page=2)
        # the class A mode of the triode stands beside it
        assert widget.modes_table.item(1, 2).text().split("\n")[0] == mode_values_text(
            data["SMALLDHT"].tube.modes[0].values)
        # 6P18X has a catalogue entry without modes; a triode has no screen to tie
        assert widget.modes_table.item(1, 3).text() == t("tubes.cmp_mode_none_of_kind")
        assert widget.modes_table.item(2, 2).text() == t("tubes.cmp_mode_none_of_kind")

    @pytest.mark.parametrize("locale", available_locales())
    def test_the_rows_of_the_shipped_tubes_have_names_of_their_own(self, locale):
        """A pentode, a triode and the triode half of a triode-pentode: two
        rows were called "Characteristic point", each empty for some."""
        with locale_override(locale):
            data = tb.load_reference_data()
            rows = {r.key: r for r in data.records}
            widget = TypeComparison(data.panel)
            widget.set_records([rows[key] for key in ("KT88", "ECC83", "ECL82T")])
            titles = [widget.modes_table.item(i, 0).text()
                      for i in range(widget.modes_table.rowCount())]
            assert len(titles) == len(set(titles)) > 3
            point = titles.index(t("tubes.mode_point"))
            cells = [widget.modes_table.item(point, j).text() for j in (1, 2, 3)]
            assert t("tubes.cmp_mode_none_of_kind") not in cells
            # no watts of the pentode beside its triode
            assert not any(t("tubes.cmp_mode_pout", pout="3.3") in text
                           for text in _texts(widget.modes_table, 3))
            widget.close()

    def test_a_tube_the_reference_lacks(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "ECC83"])
        texts = _texts(widget.modes_table, 2)
        assert texts[1:] and all(text == t("tubes.cmp_mode_not_in_reference")
                                 for text in texts[1:])

    def test_a_mode_line_names_what_the_sheet_gives(self):
        text = mode_values_text({"ua": 250.0, "ug2": 250.0, "ug1": -7.3, "ia": 48.0,
                                 "ra": 5200.0, "pout": 5.7, "thd": 10.0})
        assert text == DOT_JOINER.join([
            t("tubes.cmp_mode_point", volts="250/250/" + MINUS + "7.3", ia="48"),
            t("tubes.cmp_mode_ra", ra="5.2"), t("tubes.cmp_mode_pout", pout="5.7"),
            t("tubes.cmp_mode_thd", thd="10")])
        push_pull = mode_values_text({"ua": 300.0, "ug1": -61.0, "ra": 4000.0},
                                     MODE_CIRCUIT_PUSH_PULL)
        assert t("tubes.cmp_mode_raa", ra="4") in push_pull
        assert t("tubes.cmp_mode_volts", volts="300/" + MINUS + "61") in push_pull

    def test_the_rows_follow_the_widths_of_their_columns(self, tmp_path):
        # the columns get their widths once the page shows: the heights of
        # the rows must be measured again then, not kept from the hidden fill
        widget = _comparison(tmp_path, ["EL84", "6P18X", "ECC82"])
        table = widget.modes_table
        fitted: List[int] = []
        table.resizeRowsToContents = lambda: fitted.append(1)
        header = table.horizontalHeader()
        for section in (1, 2, 3):           # one resize reports every section
            header.sectionResized.emit(section, 40, 400)
        assert fitted == []                 # measured once the header settles
        QApplication.processEvents()
        assert fitted == [1]

    def test_widened_the_rows_are_as_tall_as_their_text(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6P18X", "ECC82"])
        widget.resize(420, 700)
        widget.show()
        widget.tabs.setCurrentIndex(PAGE_MODES)
        QApplication.processEvents()
        narrow = [widget.modes_table.rowHeight(i) for i in range(widget.modes_table.rowCount())]
        widget.resize(1700, 700)
        QApplication.processEvents()
        table = widget.modes_table
        shown = [table.rowHeight(i) for i in range(table.rowCount())]
        table.resizeRowsToContents()
        assert shown == [table.rowHeight(i) for i in range(table.rowCount())]
        assert sum(shown) < sum(narrow)
        widget.close()

    def test_a_value_the_sheet_does_not_print_carries_the_mark(self):
        text = mode_values_text({"ua": 250.0, "ug1": -9.2, "ia": 34.0, "thd": 9.0},
                                computed={"ug1", "thd"})
        assert text == DOT_JOINER.join([
            t("tubes.cmp_mode_point", volts="250/" + MINUS + "9.2*", ia="34"),
            t("tubes.cmp_mode_thd", thd="9*")])

    def test_the_table_marks_a_value_the_sheet_does_not_print(self, tmp_path):
        # EL84's triode-connected mode gives Ug1 derived from Rk and Ia
        widget = _comparison(tmp_path, ["EL84", "6P18X"])
        table = widget.modes_table
        texts = [table.item(i, 1).text() for i in range(1, table.rowCount())]
        assert any(MINUS + "9.2*" in text for text in texts)

    def test_a_cell_carries_the_datasheet_notes_of_its_modes(self):
        from lm19.tube_catalog import parse_catalogue
        from lm19.tube_reference import build_records
        from tests._tube_fixtures import COUNTS, catalogue_dict, world_lamps
        data = catalogue_dict()
        data["tubes"]["EL84"]["modes"][0]["note"] = "ia and ig2 per tube"
        records = {r.key: r for r in build_records(world_lamps(), parse_catalogue(data),
                                                   dict(COUNTS))}
        widget = TypeComparison(panel())
        widget.set_records([records["EL84"], records["6P18X"]])
        table = widget.modes_table
        tips = [table.item(i, 1).toolTip() for i in range(1, table.rowCount())]
        assert tips.count("ia and ig2 per tube") == 1
        assert all(table.item(i, 2).toolTip() == "" for i in range(table.rowCount()))
        assert widget.modes_note.text() == t("tubes.cmp_note_modes", mark="*")


def _curves(widget: TypeComparison):
    return [item for item in widget.curves_plot.getPlotItem().listDataItems()
            if item.xData is not None and len(item.xData) > 1]


class TestTheCurvesPage:
    def test_each_model_once_on_the_common_levels_and_screen(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6P18X", "ECC82"])
        plan = widget.plan
        assert plan == curve_plan(widget.records())
        model_lines = [c for c in _curves(widget)
                       if c.opts["pen"].color().name() in REFERENCE_LEVEL_COLORS]
        # EL84 and ECC82 drawn on every level; 6P18X shares EL84's model
        assert len(model_lines) == 2 * len(plan.levels)
        el84 = [c for c in model_lines if c.opts["pen"].style() == TUBE_DASHES[0]]
        assert len(el84) == len(plan.levels)
        assert not any(c.opts["pen"].style() == TUBE_DASHES[1] for c in model_lines)
        model = load_reference_model("EL84", MODEL_TYPE_KOREN)
        level_colors = list(REFERENCE_LEVEL_COLORS)
        for curve in el84:
            level = plan.levels[level_colors.index(curve.opts["pen"].color().name())]
            expected = np.clip(model.ia_array(curve.xData, level, plan.screen), 0.0, None)
            assert np.allclose(curve.yData, expected)

    def test_the_legend_names_the_tubes_and_the_levels(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6P18X"])
        names = [label.text for _, label in widget.legend.items]
        assert names[0] == t("tubes.cmp_base_column", tube="EL84") + " (Koren)"
        assert "6P18X" in names
        for level in widget.plan.levels:
            assert t("tubes.cmp_level", ug1=number_text(level)) in names

    def test_pa_max_and_the_tester_points(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "ECC82"])
        grey = [c for c in _curves(widget) if c.opts["pen"].color() == QColor(COMPARE_PA_COLOR)]
        assert {c.opts["pen"].style() for c in grey} == {TUBE_DASHES[0], TUBE_DASHES[1]}
        for curve in grey:
            pa = 12.0 if curve.opts["pen"].style() == TUBE_DASHES[0] else 2.75
            assert np.allclose(curve.xData * curve.yData, pa * 1000.0)
            # (to the end of the curves it stands among)
            assert curve.xData[-1] == pytest.approx(widget.plan.ua_end)
        points = [item for item in widget.curves_plot.getPlotItem().listDataItems()
                  if item.opts.get("symbol") == "o" and item.xData is not None
                  and len(item.xData) == 1]
        assert sorted((float(p.xData[0]), float(p.yData[0])) for p in points) == [
            (250.0, 10.5), (250.0, 48.0)]
        assert all(QColor(p.opts["symbolBrush"]) == QColor(MODEL_PLOT_POINT_COLOR)
                   for p in points)

    def test_a_power_triode_does_not_lay_the_others_on_the_axis(self):
        # 6S19P runs to two amperes as far as the pentodes are drawn, and
        # may carry a twentieth of that
        records = {r.key: r for r in build_records(load_lamps(), catalogue())}
        widget = TypeComparison(panel())
        widget.set_records([records[key] for key in ("EL84", "6P1P", "6V6S", "6S19P")])
        (low, top) = widget.curves_plot.getViewBox().viewRange()[1]
        points = {tube.key: tube.point[1] for tube in widget.plan.tubes}
        assert low == 0.0 and max(points.values()) < top < 4 * max(points.values())
        assert points["EL84"] > 0.2 * top
        assert t("tubes.cmp_curves_cut") in widget.curves_note.text()
        widget.set_records([records["EL84"], records["6P1P"]])
        model = load_reference_model("EL84", MODEL_TYPE_KOREN)
        ua = np.linspace(1.0, widget.plan.ua_end, 400)
        curve = model.ia_array(ua, widget.plan.levels[0], widget.plan.screen)
        assert widget.curves_plot.getViewBox().viewRange()[1][1] >= max(
            curve[ua * curve <= records["EL84"].lamp.pa_max * 1000.0])

    def test_the_note_names_the_screen_and_what_is_not_drawn(self, tmp_path):
        widget = _comparison(tmp_path, ["EL84", "6P18X", "BIGDHT"])
        note = widget.curves_note.text()
        assert t("tubes.cmp_curves_screen", ug2="250") in note
        assert t("tubes.cmp_curves_how") in note
        assert t("tubes.cmp_curves_same_model", tube="6P18X", other="EL84") in note
        assert t("tubes.cmp_curves_no_model", tube="BIGDHT") in note

    def test_no_point_to_draw_around(self, tmp_path):
        data = {r.key: r for r in world_data(tmp_path).records}
        bare = type(data["ECC83"])(**{**data["ECC83"].__dict__, "lamp": None, "tube": None})
        widget = TypeComparison(panel())
        widget.set_records([bare, bare])
        assert widget.curves_note.text() == t("tubes.cmp_curves_none")
        assert _curves(widget) == []


class TestAModelThatDoesNotLoad:
    def test_the_comparison_says_so_and_keeps_the_tube_in_the_legend(self, tmp_path, monkeypatch):
        import app.tube_compare as tcm
        monkeypatch.setattr(tcm, "load_reference_model", lambda key, model_type: None)
        widget = _comparison(tmp_path, ["EL84", "ECC82"])
        note = widget.curves_note.text()
        assert t("tubes.cmp_curves_failed", tube="EL84") in note
        assert t("tubes.cmp_curves_failed", tube="ECC82") in note
        names = [item.name() for item in widget.curves_plot.getPlotItem().listDataItems()]
        assert t("tubes.cmp_base_column", tube="EL84") in names and "ECC82" in names
        # only the Pa max lines of the two are left: no curve of a model
        lines = _curves(widget)
        assert len(lines) == 2
        assert {QColor(i.opts["pen"].color()).name() for i in lines} == {
            QColor(COMPARE_PA_COLOR).name()}


class TestNumberText:
    @pytest.mark.parametrize("value, text", [
        (12.0, "12"), (0.25, "0.25"), (-7.3, MINUS + "7.3"), (12345.6, "12346"),
        (0.0001234, "0.0001234"),                 # still the plain %g form
        (5.947e-05, "0.00005947"),                # where %g would write 5.947e-05
        (-1e-05, MINUS + "0.00001"), (0.0, "0")])
    def test_a_value_is_never_written_in_exponent_form(self, value, text):
        assert number_text(value) == text


class TestPinoutVerdictText:
    def test_a_match_found_by_renumbering_the_systems_says_so(self, tmp_path):
        from app.tube_compare import pinout_verdict_text
        from lm19.tube_reference_compare import PinoutComparison
        data = {r.key: r for r in world_data(tmp_path).records}
        base, other = data["ECC82"], data["6SC7"]
        plain = pinout_verdict_text(base, other,
                                    PinoutComparison(PINOUT_SAME_AS_BASE, (), False))
        flipped = pinout_verdict_text(base, other,
                                      PinoutComparison(PINOUT_SAME_AS_BASE, (), False, True))
        assert t("tubes.cmp_pin_renumbered") not in plain
        assert flipped == plain + " " + t("tubes.cmp_pin_renumbered")


class TestThePages:
    def test_every_page_has_a_title_and_a_tooltip(self):
        widget = TypeComparison(panel())
        assert widget.tabs.count() == len(COMPARE_PAGES)
        for index, (title_key, tip_key) in enumerate(COMPARE_PAGES):
            assert widget.tabs.tabText(index) == t(title_key)
            assert widget.tabs.tabToolTip(index) == t(tip_key)
        for table in (widget.params_table, widget.modes_table):
            assert table.toolTip() and not table.toolTip().startswith("tip.")
