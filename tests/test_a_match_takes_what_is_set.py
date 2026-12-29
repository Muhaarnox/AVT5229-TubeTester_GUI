"""A match is made with what the panel shows.

"Similar to..." was ranked around whichever tube stood first in the history,
whatever row was selected; a group size typed over the list gave the size
chosen before it; the weights of the configuration were replaced as soon as
the history was shown.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFocusEvent, QKeyEvent
from PySide6.QtWidgets import QApplication, QComboBox

from app import compare_matching, health_matching
from app.health_history import COL_SEL
from app.health_tab import HealthTab
from app.match_controls import GroupSizeBox
from app.match_panel import MatchPanel
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.tube_matching import (
    DEFAULT_WEIGHTS_TRIODE,
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
    MatchResult,
)
from tests._tubes_to_match import (
    IA_MA,
    S_MA_V,
    compare_tab,
    groups,
    health_record,
    health_tab,
    match_all,
    measurement,
    saved_rows,
    scan,
    summary,
)

pytestmark = pytest.mark.usefixtures("qapp")

STRENGTHS = {"P1": 1.00, "P2": 1.02, "P3": 1.30, "P4": 1.33}


# ── around which tube ──

class TestSimilarToTheSelectedTube:

    @pytest.fixture
    def tab(self, monkeypatch: pytest.MonkeyPatch) -> HealthTab:
        """The latest record, which stands first, is of P4."""
        built = health_tab([health_record(lamp, IA_MA * k, S_MA_V * k, day=day)
                            for day, (lamp, k) in enumerate(STRENGTHS.items(), start=1)], monkeypatch)
        combo = built.match_panel.mode_combo
        combo.setCurrentIndex(combo.findData(MATCH_MODE_SIMILAR))
        yield built
        built.close()

    def _row(self, tab: HealthTab, lamp: str) -> int:
        return next(row for row in range(tab.table.rowCount())
                    if tab.table.item(row, 0).data(Qt.ItemDataRole.UserRole)["lamp_id"] == lamp)

    def _nearest_first(self, tab: HealthTab) -> List[str]:
        return [group.records[0].lamp_id for group in tab.matching.result.groups]

    @pytest.mark.parametrize("lamp, nearest", [("P1", "P2"), ("P3", "P4")])
    def test_the_tubes_are_ranked_around_it_and_it_is_named(
            self, lamp: str, nearest: str, tab: HealthTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        tab.table.selectRow(self._row(tab, lamp))
        match_all(tab)
        assert tab.matching.result.anchor.lamp_id == lamp
        assert self._nearest_first(tab)[0] == nearest
        assert f"Similar to {lamp}." in summary(tab)
        marked, *others = saved_rows(tab, tmp_path, monkeypatch)
        assert (marked["Lamp ID"], marked["Note"]) == (lamp, t("common.match_Ranked_against"))
        assert [row["Lamp ID"] for row in others] == self._nearest_first(tab)
        tab.matching._copy()
        assert f"Similar to {lamp}." in QApplication.clipboard().text().splitlines()[0]

    def test_with_no_row_selected_it_asks_which(self, tab: HealthTab) -> None:
        tab.table.clearSelection()
        match_all(tab)
        assert groups(tab) == []
        assert t("health.match_Anchor_not_chosen", menu=t("health.ctx_Find_similar")) in summary(tab)

    def test_rows_of_two_tubes_say_no_more_than_none(self, tab: HealthTab) -> None:
        """The one the menu was asked for stays the one."""
        tab.matching.find_similar(tab.table.item(self._row(tab, "P1"), 0).data(Qt.ItemDataRole.UserRole))
        tab.table.setSelectionMode(tab.table.SelectionMode.MultiSelection)
        tab.table.clearSelection()
        for lamp in ("P2", "P3"):
            tab.table.selectRow(self._row(tab, lamp))
        match_all(tab)
        assert tab.matching.result.anchor.lamp_id == "P1"

    def test_a_measurement_asked_about_by_itself_stays_the_one(self, tab: HealthTab) -> None:
        """Pressing the button again, with other weights, asks about the same
        one; a click on another row of the lamp asks about the lamp."""
        entry = tab.table.item(self._row(tab, "P1"), 0).data(Qt.ItemDataRole.UserRole)
        tab.matching.find_similar(entry, this_measurement=True)
        tab.table.selectRow(self._row(tab, "P1"))
        match_all(tab)
        assert tab.matching.anchor.timestamp == entry["timestamp"]
        tab.table.selectRow(self._row(tab, "P2"))
        match_all(tab)
        assert (tab.matching.anchor.lamp_id, tab.matching.anchor.timestamp) == ("P2", None)

    def test_a_click_that_picks_a_measurement_does_not_move_it(self, tab: HealthTab) -> None:
        """The click selects its row as well, and the match runs again."""
        tab.table.selectRow(self._row(tab, "P1"))
        match_all(tab)
        row = self._row(tab, "P3")
        tab.table.selectRow(row)
        tab.matching._on_cell_clicked(row, COL_SEL)
        assert tab.matching.result.anchor.lamp_id == "P1"

    def test_the_groups_do_not_ask_for_a_row(self, tab: HealthTab) -> None:
        combo = tab.match_panel.mode_combo
        combo.setCurrentIndex(combo.findData(MATCH_MODE_GROUPS))
        tab.table.clearSelection()
        match_all(tab)
        assert len(groups(tab)) == 2


def test_compare_names_the_one_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tab = compare_tab([measurement(lamp, scan(strength=k), day=day)
                       for day, (lamp, k) in enumerate(STRENGTHS.items(), start=1)])
    tab.matching.find_similar(2)
    assert groups(tab)[0] == ["P4"]
    assert summary(tab).splitlines()[0].startswith(
        t("compare.match_Similar_to", anchor="P3", count=len(groups(tab))))
    marked, *_others = saved_rows(tab, tmp_path, monkeypatch)
    assert (marked["Lamp ID"], marked["Note"]) == ("P3", t("common.match_Ranked_against"))
    tab.matching._copy()
    assert "P3" in QApplication.clipboard().text().splitlines()[0]
    tab.close()


# ── how many tubes ──

def _press_enter(box: QComboBox) -> None:
    for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
        QApplication.sendEvent(box.lineEdit(), QKeyEvent(
            kind, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))


def _leave(box: QComboBox) -> None:
    QApplication.sendEvent(box.lineEdit(), QFocusEvent(QEvent.Type.FocusOut))


class TestTheSizeOfAGroup:

    @pytest.fixture(params=["health", "compare"])
    def tab(self, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
        """Neither tab matches anything here: what each asks for is noted."""
        self.asked: List[int] = []

        def of_health(_entries: List[Dict], **settings: Any) -> MatchResult:
            self.asked.append(settings["group_size"])
            return MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])

        monkeypatch.setattr(health_matching, "match_tubes", of_health)
        monkeypatch.setattr(compare_matching, "match_curves", lambda _entries, _labels, **settings:
                            self.asked.append(settings["group_size"]))
        built = (health_tab([health_record("L1"), health_record("L2")], monkeypatch)
                 if request.param == "health"
                 else compare_tab([measurement("L1", scan()), measurement("L2", scan())]))
        yield built
        built.close()

    def _box(self, tab: Any) -> QComboBox:
        return (tab.match_panel.group_size_combo if hasattr(tab, "match_panel")
                else tab.matching.group_size_combo)

    @pytest.mark.parametrize("typed, taken", [("6", 6), ("12", 8), ("1", 2), ("0", 2)])
    def test_the_number_typed_is_the_one_taken_and_shown(
            self, typed: str, taken: int, tab: Any) -> None:
        box = self._box(tab)
        box.setCurrentIndex(box.findData(4))
        box.setEditText(typed)
        match_all(tab)
        assert self.asked == [taken]
        assert box.currentText() == str(taken)

    @pytest.mark.parametrize("typed", ["", "four", "4.5", "-3"])
    def test_what_is_no_number_leaves_the_size_there_was(self, typed: str, tab: Any) -> None:
        box = self._box(tab)
        box.setCurrentIndex(box.findData(4))
        box.setEditText(typed)
        match_all(tab)
        assert self.asked == [4] and box.currentText() == "4"

    def test_a_size_chosen_in_the_list_after_one_was_typed(self, tab: Any) -> None:
        box = self._box(tab)
        box.setEditText("5")
        box.setCurrentIndex(box.findData(3))
        match_all(tab)
        assert self.asked == [3]


@pytest.mark.parametrize("finish", [_press_enter, _leave])
def test_the_field_shows_what_is_taken_as_soon_as_the_typing_is_done(finish: Any) -> None:
    box = GroupSizeBox()
    offered = box.count()
    box.setEditText("12")
    assert box.currentText() == "12", "a number half typed is left alone"
    finish(box)
    assert box.currentText() == "8" and box.size_set() == 8
    assert box.count() == offered, "a size typed is no new item of the list"
    box.close()


def test_the_size_of_the_configuration_is_brought_into_the_range(
        caplog: pytest.LogCaptureFixture) -> None:
    panel = MatchPanel()
    with caplog.at_level(logging.WARNING):
        panel.load_from_config(AppConfig(health_matching_group_size=12))
    assert panel.get_config().group_size == 8 and panel.group_size_combo.currentText() == "8"
    assert "matching_group_size" in caplog.text
    panel.close()


# ── by what weights ──

ASKED = {"ia": 0.8, "s": 0.1, "r": 0.1}
SETTINGS = {f"health_matching_weight_{key}": weight for key, weight in ASKED.items()}


class TestTheWeightsOfTheConfiguration:

    def _records(self, mode: str) -> List[Dict]:
        return [health_record(lamp, IA_MA * k, mode=mode, day=day)
                for day, (lamp, k) in enumerate(STRENGTHS.items(), start=1)]

    def test_a_pentode_is_matched_by_them(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab(self._records(TOPOLOGY_PENTODE), monkeypatch, **SETTINGS)
        assert tab.match_panel.get_config().weights == ASKED
        match_all(tab)
        assert tab.matching.result.weights == ASKED
        tab.close()

    @pytest.mark.parametrize("mode", [TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED])
    def test_a_triode_by_the_ones_of_the_program(
            self, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """The keys of the file are of a pentode; the anode resistance of a
        triode weighs whatever they say."""
        tab = health_tab(self._records(mode), monkeypatch, **SETTINGS)
        assert tab.match_panel.get_config().weights == DEFAULT_WEIGHTS_TRIODE
        tab.close()

    def test_they_come_back_with_the_pentodes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab(self._records(TOPOLOGY_PENTODE)
                         + self._records(TOPOLOGY_TRIODE_CONNECTED), monkeypatch, **SETTINGS)
        combo = tab.match_panel.tube_mode_combo
        shown: Dict[Optional[str], Dict] = {}
        for mode in (TOPOLOGY_TRIODE_CONNECTED, TOPOLOGY_PENTODE):
            combo.setCurrentIndex(combo.findData(mode))
            shown[mode] = tab.match_panel.get_config().weights
        assert shown == {TOPOLOGY_TRIODE_CONNECTED: DEFAULT_WEIGHTS_TRIODE, TOPOLOGY_PENTODE: ASKED}
        tab.close()

    def test_a_weight_set_by_hand_stays_while_the_history_is_read_again(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab(self._records(TOPOLOGY_PENTODE), monkeypatch, **SETTINGS)
        tab.match_panel.weight_ia_spin.setValue(0.35)
        tab.history.reload()
        assert tab.match_panel.get_config().weights["ia"] == 0.35
        tab.close()
