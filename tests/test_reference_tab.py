"""The Reference tab: built empty, filled when shown, and its actions that
take a tube to the Measure, Tube health and Compare tabs of the window.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import lm19.measurements as measurement_store
from app.compare_tab import CompareTab
from app.hw_ownership import HW_BUSY_LABEL_KEYS, HW_BUSY_TOKENS
from app.reference_tab import ReferenceTab
from i18n_setup import available_locales, locale_override, t
from lm19.tube_reference import user_scan_files
from tests._tube_fixtures import world_data
from tests._tubes_to_match import of_the_store
from tests._ui_probe import tooltip_complaints
from tests.test_compare_tab_smoke import _pentode_entry, _triode_entry

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture()
def world(tmp_path):
    return world_data(tmp_path)


def _tab(world, calls: List[int]) -> ReferenceTab:
    def loader():
        calls.append(1)
        return world
    return ReferenceTab(data_loader=loader)


class TestTheTab:
    def test_it_reads_no_rows_until_it_is_shown(self, world):
        calls: List[int] = []
        tab = _tab(world, calls)
        assert calls == [] and tab.browser.shown_keys() == []

    def test_showing_it_reads_the_rows_again_each_time(self, world):
        calls: List[int] = []
        tab = _tab(world, calls)
        tab.showEvent(None)
        tab.showEvent(None)
        assert len(calls) == 2 and "EL84" in tab.browser.shown_keys()

    def test_the_search_and_the_row_selected_survive_a_reload(self, world):
        tab = _tab(world, [])
        tab.reload()
        tab.browser.set_search_text("ecc")
        tab.browser.select_key("ECC83")
        tab.reload()
        assert tab.browser.search_text() == "ecc" and tab.browser.current_key() == "ECC83"

    @pytest.mark.parametrize("key, measure, compare", [
        ("EL84", True, True), ("6SC7", True, False), ("SMALLDHT", False, False)])
    def test_the_actions_are_offered_where_they_can_act(self, world, key, measure, compare):
        tab = _tab(world, [])
        tab.reload()
        tab.browser.select_key(key)
        assert tab.measure_button.isEnabled() == measure
        assert tab.health_button.isEnabled() == measure
        assert tab.compare_button.isEnabled() == compare

    def test_each_action_asks_for_the_tube_selected(self, world):
        tab = _tab(world, [])
        tab.reload()
        tab.browser.select_key("EL84")
        asked: List[tuple] = []
        tab.measure_requested.connect(lambda key: asked.append(("measure", key)))
        tab.health_requested.connect(lambda key: asked.append(("health", key)))
        tab.compare_requested.connect(
            lambda key, files: asked.append(("compare", key, files)))
        tab.measure_button.click()
        tab.health_button.click()
        tab.compare_button.click()
        assert asked == [("measure", "EL84"), ("health", "EL84"), ("compare", "EL84", [])]

    def test_the_actions_sit_in_the_header_of_the_card(self, world):
        tab = _tab(world, [])
        header = tab.browser.card.w.actions
        buttons = [header.itemAt(i).widget() for i in range(header.count())]
        assert buttons == [tab.measure_button, tab.health_button, tab.compare_button]
        assert tooltip_complaints(tab) == []

    def test_the_overlay_page_opens_its_ticked_scans(self, world):
        """The tab has a Compare to open them in, so the page offers it."""
        tab = _tab(world, [])
        overlay = tab.browser.card.w.overlay
        assert not overlay.open_button.isHidden()
        asked: List[tuple] = []
        tab.compare_requested.connect(lambda key, files: asked.append((key, files)))
        files = [Path("b.json"), Path("a.json")]
        overlay.open_requested.emit("EL84", files)
        assert asked == [("EL84", files)]


@pytest.mark.parametrize("locale", available_locales())
def test_the_tab_does_not_widen_the_window(locale, world):
    """The Compare tab is the widest of the window; the Reference tab
    must not need more width than it, in any language."""
    with locale_override(locale):
        tab = ReferenceTab(data_loader=lambda: world)
        tab.reload()
        compare = CompareTab()
        assert tab.minimumSizeHint().width() <= compare.minimumSizeHint().width()


class TestCompareShowsTheScansOfAType:
    def _shown_types(self, tab: CompareTab) -> List[str]:
        types = [entry["lamp_type"] for entry in tab.rows.entries]
        return [types[row] for row in range(tab.table.rowCount())
                if not tab.table.isRowHidden(row)]

    def test_the_scans_are_read_and_narrowed_to_the_type(self, monkeypatch):
        entries = of_the_store([_pentode_entry("L1"), _triode_entry("T1"), _pentode_entry("L2")])
        monkeypatch.setattr("app.compare_files.list_measurement_entries",
                            lambda: [dict(e) for e in entries])
        tab = CompareTab()
        tab.show_measurements_of("12AX7")
        assert self._shown_types(tab) == ["12AX7"]
        assert tab.rows.filter_type_combo.currentData() == "12AX7"
        tab.show_measurements_of("12AX7")          # read again, the filter stood there
        assert self._shown_types(tab) == ["12AX7"]

    def test_the_scans_asked_for_are_ticked_and_drawn_once(self, monkeypatch):
        entries = [dict(_pentode_entry(f"L{n}"), path=f"store/L{n}.json")
                   for n in range(1, 5)]
        monkeypatch.setattr("app.compare_files.list_measurement_entries",
                            lambda: [dict(e) for e in entries])
        drawn: List[int] = []
        real = CompareTab._draw
        # (on the class and before the tab is there: its table is connected to
        # the method as it is built, and a tick draws by that connection)
        monkeypatch.setattr(CompareTab, "_draw",
                            lambda tab, *a: drawn.append(1) or real(tab, *a))
        tab = CompareTab()
        tab.show_measurements_of("EL84", [Path("store/L3.json"), Path("store/L1.json")])
        ticked = [tab.table.item(row, 2).text() for row in range(tab.table.rowCount())
                  if tab.table.item(row, 0).checkState() == Qt.CheckState.Checked]
        assert sorted(ticked) == ["L1", "L3"]
        assert drawn == [1]
        assert {p["lamp_id"] for p in tab.curves.points} == {"L1", "L3"}

    def test_what_was_searched_before_does_not_hide_them(self, monkeypatch):
        entries = of_the_store([_pentode_entry(f"L{n}") for n in (1, 2)])
        monkeypatch.setattr("app.compare_files.list_measurement_entries",
                            lambda: [dict(e) for e in entries])
        tab = CompareTab()
        tab.show_measurements_of("EL84")
        tab.rows.filter_search.setText("no such lamp")
        tab.rows.filter_group_combo.addItem("a group", f"g{1}")
        tab.rows.filter_group_combo.setCurrentIndex(1)
        assert self._shown_types(tab) == []
        tab.show_measurements_of("EL84", [Path(entries[1]["path"])])
        assert self._shown_types(tab) == ["EL84", "EL84"]
        assert tab.rows.filter_search.text() == "" and tab.rows.filter_group_combo.currentIndex() == 0

    def test_the_field_emptied_hides_its_clear_button(self, monkeypatch):
        entries = [dict(_pentode_entry("L1"), path="store/L1.json")]
        monkeypatch.setattr("app.compare_files.list_measurement_entries",
                            lambda: [dict(e) for e in entries])
        tab = CompareTab()
        told: List[str] = []
        tab.rows.filter_search.textChanged.connect(told.append)
        tab.rows.filter_search.setText("SOVTEK")
        tab.show_measurements_of("EL84")
        # the button follows this signal; silenced, it stayed in the empty field
        assert told == ["SOVTEK", ""]

    def test_the_first_of_them_is_in_sight(self, monkeypatch):
        entries = [dict(_pentode_entry(f"L{n:02}"), path=f"store/L{n:02}.json")
                   for n in range(1, 61)]
        monkeypatch.setattr("app.compare_files.list_measurement_entries",
                            lambda: [dict(e) for e in entries])
        tab = CompareTab()
        tab.resize(1200, 700)
        tab.show()
        tab.show_measurements_of("EL84", [Path("store/L50.json"), Path("store/L40.json")])
        QApplication.processEvents()
        row = next(r for r in range(tab.table.rowCount())
                   if tab.table.item(r, 2).text() == "L40")
        seen = tab.table.visualItemRect(tab.table.item(row, 0))
        assert tab.table.viewport().rect().contains(seen.center())
        tab.close()

    def test_a_file_the_reference_lists_is_a_row_of_the_table(self):
        """The reference reads the names in the store, the table the files:
        a scan is the same one to both by its path."""
        for lamp_id in ("L1", "L2", "L3"):
            entry = _pentode_entry(lamp_id)
            measurement_store.save_measurement("EL84", lamp_id, {
                "tube_type": "EL84", "lamp_id": lamp_id, "name": entry["name"],
                "timestamp": entry["timestamp"], "points": entry["points"], **entry["data"]})
        listed = {scan.lamp_id: scan.path for scan in user_scan_files("EL84")}
        tab = CompareTab()
        tab.show_measurements_of("EL84", [listed["L2"]])
        ticked = [tab.table.item(row, 2).text() for row in range(tab.table.rowCount())
                  if tab.table.item(row, 0).checkState() == Qt.CheckState.Checked]
        assert sorted(listed) == ["L1", "L2", "L3"] and ticked == ["L2"]

    def test_without_files_nothing_is_ticked(self, monkeypatch):
        entries = [dict(_pentode_entry("L1"), path="store/L1.json")]
        monkeypatch.setattr("app.compare_files.list_measurement_entries",
                            lambda: [dict(e) for e in entries])
        tab = CompareTab()
        tab.show_measurements_of("EL84")
        assert tab.table.item(0, 0).checkState() == Qt.CheckState.Unchecked


# the two requests of the reference that switch a tube; they share the
# refusal, so each owner of the tester is asked once, the requests in turn
_SWITCH_REQUESTS = (("measure_requested", "lamp_panel"),
                    ("health_requested", "health_lamp_panel"))
_REFUSALS = [(owner,) + _SWITCH_REQUESTS[i % len(_SWITCH_REQUESTS)]
             for i, owner in enumerate(sorted(HW_BUSY_TOKENS))]


class TestTheWindow:
    def test_the_tab_is_the_last_one(self, window):
        assert window.tabs.widget(window.tabs.count() - 1) is window.reference_tab
        assert window.tabs.tabText(window.tabs.count() - 1) == t("tab.Reference")

    def test_measure_sets_the_tube_the_way_choosing_it_does(self, window):
        combo = window.lamp_panel.tube_combo
        target = next(combo.itemText(i) for i in range(combo.count())
                      if combo.itemText(i) != combo.currentText())
        lamp = next(lamp for lamp in window.lamps if lamp.tube_type == target)
        # the action is taken from the Reference tab; Measure is the first tab
        # of a new window, so the switch is only seen from somewhere else
        window.tabs.setCurrentWidget(window.reference_tab)
        window.reference_tab.measure_requested.emit(target)
        assert combo.currentText() == target
        assert window.tabs.currentWidget() is window.measure_tab
        assert window.lamp_panel.socket_label.text() == (lamp.socket or chr(0x2014))

    def test_health_sets_the_tube_of_its_own_panel(self, window):
        combo = window.health_tab.lamp_panel.tube_combo
        target = next(combo.itemText(i) for i in range(combo.count())
                      if combo.itemText(i) != combo.currentText())
        measure_before = window.lamp_panel.tube_combo.currentText()
        window.reference_tab.health_requested.emit(target)
        assert combo.currentText() == target
        assert window.tabs.currentWidget() is window.health_tab
        assert window.lamp_panel.tube_combo.currentText() == measure_before

    def test_compare_shows_the_scans_of_the_type(self, window, monkeypatch):
        shown: List[tuple] = []
        monkeypatch.setattr(window.compare_tab, "show_measurements_of",
                            lambda tube, files: shown.append((tube, files)))
        files = [Path("one.json")]
        window.reference_tab.compare_requested.emit("EL84", files)
        assert shown == [("EL84", files)]
        assert window.tabs.currentWidget() is window.compare_tab

    def test_a_type_the_list_lacks_changes_nothing(self, window):
        before = window.tabs.currentWidget()
        window.reference_tab.measure_requested.emit("NO-SUCH-TUBE")
        assert window.tabs.currentWidget() is before

    @pytest.mark.parametrize("owner, signal, panel", _REFUSALS)
    def test_no_tube_is_switched_under_a_run_that_drives_the_tester(self, window, monkeypatch,
                                                                    owner, signal, panel):
        monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="": owner)
        combo = (window.lamp_panel if panel == "lamp_panel"
                 else window.health_tab.lamp_panel).tube_combo
        before = combo.currentText()
        target = next(combo.itemText(i) for i in range(combo.count())
                      if combo.itemText(i) != before)
        window.tabs.setCurrentWidget(window.reference_tab)
        getattr(window.reference_tab, signal).emit(target)
        assert combo.currentText() == before
        assert window.tabs.currentWidget() is window.reference_tab
        assert window.status_label.text() == t(
            "tubes.switch_busy", owner=t(HW_BUSY_LABEL_KEYS[owner]))
