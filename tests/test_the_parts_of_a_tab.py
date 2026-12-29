"""The tabs of Health and Compare are made of parts, and some of those are no
widgets: the tab lays out what they show. Such a part goes with its tab all the
same, and what it waits by with it: a timer that outlives its tab asks a
tester nobody looks at. And it goes after the widgets of the tab: a list that
is taken down says that nothing is chosen in it, and speaks to the part.

A part stands by itself as well: it is asked and answers without the tab
around it (those that have no tests of their own elsewhere are tried here)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
import shiboken6
from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QCheckBox, QLabel, QMessageBox, QToolButton, QWidget

from app import compare_files, compare_tab as compare_tab_module
from app.compare_dead_data import Cleaned
from app.compare_details import DetailsBox
from app.compare_exports import CompareExports
from app.compare_plot import ComparePlot
from app.compare_table import _COL_GRP, ShownRow
from app.health_columns import HistoryColumn
from app.health_heater import HeaterAnswer, HeaterStands, answer_of_the_heater
from app.health_history import entry_at
from app.match_panel import TAKEN_MARK
from i18n_setup import t
from lm19.constants import (
    TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED, UG1_CLUSTER_THR, UG2_CLUSTER_THR,
)
from lm19.label_formats import NO_VALUE
from lm19.quality import AMP_CLASS_A
from tests._health_rig import health_lamp, make_health_tab
from tests._plots import curves_on
from tests._tubes_to_match import (
    ANODES, UG2_V, WHOLE_VOLTS, compare_tab, groups, health_record, health_tab, match_all, measurement, of_the_store,
    scan,
)

pytestmark = pytest.mark.usefixtures("qapp")


# ── a part and its tab ──

@pytest.fixture(params=["Health", "Compare"])
def tab(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Two lamps in its table, matched, and a row of it chosen."""
    built = (health_tab([health_record("L1", day=1), health_record("L2", day=2)], monkeypatch)
             if request.param == "Health"
             else compare_tab([measurement("L1", scan(), day=1), measurement("L2", scan(strength=0.98), day=2)]))
    match_all(built)
    built.table.selectRow(0)
    yield built
    if shiboken6.isValid(built):
        built.close()


def _no_widgets(tab: QWidget) -> List[QObject]:
    return [part for part in vars(tab).values()
            if isinstance(part, QObject) and not isinstance(part, QWidget)
            and type(part).__module__.startswith("app.")]


def test_a_part_that_is_no_widget_belongs_to_its_tab(tab: QWidget) -> None:
    parts = _no_widgets(tab)
    assert parts, "the tab has none: nothing is checked"
    assert [type(part).__name__ for part in parts if part.parent() is not tab] == []


def test_and_outlives_what_speaks_to_it(tab: QWidget) -> None:
    parts, gone = _no_widgets(tab), []
    for part in parts:
        part.destroyed.connect(lambda *_, name=type(part).__name__: gone.append(name))
    tab.table.destroyed.connect(lambda *_: gone.append("its table"))
    shiboken6.delete(tab)
    assert gone[0] == "its table" and len(gone) == 1 + len(parts)


def test_what_a_part_shows_stands_in_the_tab(tab: QWidget) -> None:
    """A widget of a part that the tab has not laid out is a control nobody
    can reach: the tick of the preheat stands in the box of another part."""
    parts = [part for part in vars(tab).values() if type(part).__module__.startswith("app.")]
    lost = {f"{type(part).__name__}.{name}" for part in parts for name, shown in vars(part).items()
            if isinstance(shown, QWidget) and shown is not tab and not tab.isAncestorOf(shown)}
    assert lost == set()


def test_the_wait_for_a_preheat_goes_with_the_tab() -> None:
    tab = make_health_tab()
    assert tab.run._preheat_poll in tab.findChildren(QTimer)
    tab.close()


# ── what passes between the parts of Health ──

class TestTheMenuOverATest:

    def test_similar_to_the_measurement_is_not_similar_to_its_lamp(self, monkeypatch: pytest.MonkeyPatch) -> None:
        older = health_record("L1", day=1)
        tab = health_tab([older, health_record("L2", day=2), health_record("L1", day=3)], monkeypatch)
        offered = dict(tab.history.of_one_test)
        for key, when in (("health.ctx_Find_similar", None), ("health.ctx_Find_similar_meas", older["timestamp"])):
            offered[key](older)
            assert (tab.matching.anchor.lamp_id, tab.matching.anchor.timestamp) == ("L1", when)
        tab.close()


def test_a_match_asked_for_by_the_menu_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    """The panel of the match stands under another heading than the test."""
    records = [health_record("L1", day=1), health_record("L2", day=2)]
    tab = health_tab(records, monkeypatch)
    assert not tab.match_panel.isVisibleTo(tab)
    tab.matching.find_similar(records[0])
    assert tab.match_panel.isVisibleTo(tab)
    tab.close()


def test_a_click_in_the_column_of_the_choice_picks_the_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    older = health_record("L1", 40.0, day=1)
    tab = health_tab([older, health_record("L1", 48.0, day=3), health_record("L2", day=2)], monkeypatch)
    match_all(tab)
    row = next(row for row in range(tab.table.rowCount()) if entry_at(tab.table, row) == older)
    tab.table.cellClicked.emit(row, HistoryColumn.SEL)
    assert list(tab.matching.picks.values()) == [older["timestamp"]]
    tab.close()


def test_the_rows_a_match_took_are_marked(monkeypatch: pytest.MonkeyPatch) -> None:
    """One tested in another connection is not among them."""
    tab = health_tab([health_record("L1", day=1), health_record("L2", day=2),
                      health_record("L3", day=3, mode=TOPOLOGY_TRIODE_CONNECTED)], monkeypatch)
    tab.match_panel.take_mode(TOPOLOGY_PENTODE)
    match_all(tab)
    marks = {tab.table.item(row, HistoryColumn.LAMP_ID).text(): tab.table.item(row, HistoryColumn.SEL).text()
             for row in range(tab.table.rowCount())}
    assert marks == {"L1": TAKEN_MARK, "L2": TAKEN_MARK, "L3": ""}
    tab.match_panel.hide_inactive_cb.setChecked(True)
    assert [entry["lamp_id"] for entry in tab.history.entries_in_sight()] == ["L2", "L1"]
    tab.close()


def test_the_history_is_of_the_tube_chosen(monkeypatch: pytest.MonkeyPatch) -> None:
    tab = health_tab([health_record("L1", day=1)], monkeypatch)
    monkeypatch.setattr("app.health_history_table.list_health_entries",
                        lambda tube: [health_record("L9", day=2)] if tube == "ECC83" else [])
    tab.tube_combo.addItem("ECC83")
    tab.tube_combo.setCurrentText("ECC83")
    assert [entry["lamp_id"] for entry in tab.history.entries_in_sight()] == ["L9"]
    tab.close()


def test_a_match_goes_with_its_tube_and_not_before(monkeypatch: pytest.MonkeyPatch) -> None:
    tab = health_tab([health_record("L1", day=1), health_record("L2", day=2)], monkeypatch)
    match_all(tab)
    tab._on_tube_changed(tab.tube_combo.currentText())      # (its card was read anew)
    assert groups(tab) == [["L1", "L2"]]
    tab._on_tube_changed("ECC83")
    assert tab.matching.result is None
    tab.close()


def test_the_table_of_compare_says_how_far_apart_its_groups_are() -> None:
    tab = compare_tab([measurement("L1", scan(), day=1), measurement("L2", scan(strength=0.9), day=2)])
    match_all(tab)
    far, = (group.delta for group in tab.matching.result.groups)
    assert far > 1.0
    for row in range(tab.table.rowCount()):
        assert tab.table.item(row, _COL_GRP).text().startswith(f"1 (Δ={far:.1f}%")
    tab.close()


# ── what the buttons of Compare ask its parts for ──

class TestThePartsOfCompareTellEachOther:

    def test_what_is_imported_is_ticked_and_drawn(self) -> None:
        tab = compare_tab([measurement("L1", scan(), day=1)])
        brought = measurement("L2", scan(strength=0.98), day=2)
        tab.add_imported_entries([brought])
        assert tab.rows.ticked() == tab.curves.drawn == [brought]
        tab.close()

    def test_a_level_without_its_tick_leaves_the_plot_of_the_tab(self) -> None:
        tab = compare_tab([measurement("L1", [*scan(), *scan(ug2=UG2_V - 50.0)])])
        tab.rows.tick(tab.rows.entries)
        assert tab.curves.points
        tab.curves.levels.check_all(False)
        assert tab.curves.points == []
        tab.close()

    def test_those_of_a_tube_open_with_none_ticked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """... but for the files named."""
        kept = of_the_store([measurement(f"L{day}", scan(), day=day) for day in (1, 2)])
        monkeypatch.setattr(compare_files, "list_measurement_entries", lambda: list(kept))
        monkeypatch.setattr(compare_files, "measurement_files_not_read", lambda _entries: [])
        tab = compare_tab([])
        tab.files.reload()
        tab.rows.tick(kept)
        tab.show_measurements_of("EL84")
        assert tab.rows.ticked() == []
        tab.show_measurements_of("EL84", [Path(kept[1]["path"])])
        assert tab.rows.ticked() == [kept[1]]
        tab.close()

    def test_a_match_does_not_outlive_the_points_it_was_made_of(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Cleaned of its dead points a measurement is another one."""
        entries = [measurement("L1", scan(), day=1), measurement("L2", scan(strength=0.98), day=2)]
        tab = compare_tab(entries)
        match_all(tab)
        tab.rows.tick(entries[:1])
        count = len(tab.curves.points)

        def cleaned(_parent: Any, asked: List[Dict], _threshold: float) -> Cleaned:
            asked[0]["points"] = asked[0]["points"][:-4]
            return Cleaned(found=1, removed=4)

        monkeypatch.setattr(compare_tab_module, "clean_entries", cleaned)
        monkeypatch.setattr(compare_tab_module, "tell_what_was_cleaned", lambda *_said: None)
        assert groups(tab) == [["L1", "L2"]]
        tab._clean_dead_data()
        assert groups(tab) == [] and len(tab.curves.points) == count - 4
        tab.close()


class TestWhatTheButtonsOfCompareAskFor:

    @staticmethod
    def _of_two(**given: Any) -> Any:
        """Two measurements, both ticked."""
        tab = compare_tab([measurement("L1", scan(), day=1), measurement("L2", scan(strength=0.98), day=2)], **given)
        tab.rows.tick(tab.rows.entries)
        return tab

    def test_an_export_writes_its_own_kind(self, monkeypatch: pytest.MonkeyPatch) -> None:
        kinds = {"csv.Export_CSV": "csv", "utd.Export_utd": "utd", "msg.Spice_export": "spice", "msg.Export_PDF": "pdf"}
        written: List[str] = []
        for kind in kinds.values():
            monkeypatch.setattr(CompareExports, kind, lambda _self, kind=kind: written.append(kind))
        tab = compare_tab([])
        menu = next(button.menu() for button in tab.findChildren(QToolButton) if button.text() == t("compare.Export"))
        assert [action.text() for action in menu.actions()] == [t(key) for key in kinds]
        for action in menu.actions():
            action.trigger()
        assert written == list(kinds.values())
        tab.close()

    def test_dead_data_are_told_by_the_threshold_of_the_program(self, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[Tuple[int, float]] = []
        monkeypatch.setattr(compare_tab_module, "clean_entries", lambda _parent, entries, threshold: (
            asked.append((len(entries), threshold)), Cleaned())[1])
        monkeypatch.setattr(compare_tab_module, "tell_what_was_cleaned", lambda *_said: None)
        tab = self._of_two(ia_dead_thr=0.07)
        tab._clean_dead_data()
        assert asked == [(2, 0.07)]
        tab.close()

    def test_two_are_set_beside_each_other_as_the_tab_is_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        shown: Dict[str, Any] = {}
        monkeypatch.setattr(compare_tab_module, "show_delta_of_two", lambda _parent, first, second, **how: shown.update(
            how, two=[first["lamp_id"], second["lamp_id"]]))
        tab = self._of_two()
        classes = tab.matching.amp_class_combo
        classes.setCurrentIndex(classes.findData(AMP_CLASS_A))
        tab.curves.line_width.setValue(3.5)
        tab._show_matching()
        assert shown["two"] == ["L1", "L2"] and all(lamp in name for lamp, name in zip(shown["two"], shown["names"]))
        assert (shown["amp_class"], shown["class_name"], shown["line_width"]) == (AMP_CLASS_A, classes.currentText(), 3.5)
        tab.close()


# ── the details of a row of Compare ──

class TestTheDetails:

    @staticmethod
    def _figures(box: DetailsBox) -> Dict[str, str]:
        return {name: value.text() for name, value in vars(box).items()
                if isinstance(value, QLabel) and not name.startswith("_")}

    def test_are_those_of_the_row(self) -> None:
        box = DetailsBox()
        entry = measurement("L7", scan(), srk={"s": 11.3, "r": 38.0, "k": 430.0})
        entry["data"].update(description="from the shelf", zone={"ua_min": 200.0, "ua_max": 260.0, "ug1_min": -8.0, "ug1_max": -6.0})
        entry["data"]["scan"].update(uh=6.3, ua={"start": 50, "stop": 300, "step": 25})
        box.show_entry(entry)
        said = self._figures(box)
        assert "L7" in said["lamp"] and said["name"] == entry["name"]
        assert said["points"] == str(len(entry["points"]))
        assert "6.3" in said["heater"] and "300" in said["ua"] and "11.3" in said["srk"] and "260" in said["zone"]
        assert box.description.toPlainText() == "from the shelf"

    def test_of_no_row_are_none(self) -> None:
        box = DetailsBox()
        box.show_entry(measurement("L7", scan()))
        box.show_entry(None)
        assert set(self._figures(box).values()) == {NO_VALUE} == {box.description.toPlainText()}

    @pytest.mark.parametrize("mode, hidden", [(TOPOLOGY_TRIODE, True), (None, False)])
    def test_a_triode_has_no_screen(self, mode: Optional[str], hidden: bool) -> None:
        box = DetailsBox()
        box.show_entry(measurement("L7", scan(), **({"mode": mode} if mode else {})))
        assert box.ug2.isHidden() is hidden and box._ug2_label.isHidden() is hidden


# ── the plot of Compare ──

class TestThePlot:

    LEVELS = (UG2_V, UG2_V - 50.0)

    @pytest.fixture
    def plot(self) -> ComparePlot:
        """Of one tube at two screen levels."""
        made = ComparePlot(15, UG1_CLUSTER_THR, UG2_CLUSTER_THR)
        self.entry = measurement("L1", [point for level in self.LEVELS for point in scan(ug2=level)])
        made.asked_anew.connect(lambda: made.draw([ShownRow(0, self.entry, "#336699")]))
        made.asked_anew.emit()
        return made

    def test_draws_what_it_is_given(self, plot: ComparePlot) -> None:
        assert plot.drawn == [self.entry]
        assert len(plot.points) == len(self.LEVELS) * len(ANODES) * len(WHOLE_VOLTS)
        assert {point["lamp_id"] for point in plot.points} == {"L1"}

    def test_and_not_the_level_without_a_tick(self, plot: ComparePlot) -> None:
        """Nor is the marker led to it."""
        lowest = plot.levels.findChildren(QCheckBox)[0]
        lowest.click()
        assert {point["ug2"] for point in plot.points} == {max(self.LEVELS)}
        plot.levels.check_all(True)
        assert {point["ug2"] for point in plot.points} == set(self.LEVELS)

    def test_nothing_is_left_of_what_was_drawn(self, plot: ComparePlot) -> None:
        assert len(curves_on(plot.plot)) == len(self.LEVELS) * len(WHOLE_VOLTS)
        plot.draw([])
        assert plot.drawn == plot.points == curves_on(plot.plot) == []


# ── the heater a Health test begins on ──

def _stands(now: float = 6.3, *, left_on: Optional[Tuple[float, float]] = None, nothing_flows: str = "",
            is_told: bool = True) -> HeaterStands:
    return HeaterStands(now=now, required=4.7, unit="V", left_on=left_on, nothing_flows=nothing_flows, is_told=is_told)


YES, NO = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
OF_ITSELF = None


class TestTheAnswerOfTheHeater:

    @pytest.mark.parametrize("stands, unfinished, auto, preheated, says, answer", [
        (_stands(), False, True, False, OF_ITSELF, HeaterAnswer.MEASURE),
        # off: heated at once, or at the word of the user; and never twice of itself
        (_stands(0.0, is_told=False), False, True, False, OF_ITSELF, HeaterAnswer.HEAT),
        (_stands(0.0, is_told=False), False, False, False, YES, HeaterAnswer.HEAT),
        (_stands(0.0, is_told=False), False, False, False, NO, HeaterAnswer.GIVE_UP),
        (_stands(0.0, is_told=False), False, True, True, NO, HeaterAnswer.GIVE_UP),
        # what another tube has left on it
        (_stands(left_on=(12.6, 0.0)), False, True, False, OF_ITSELF, HeaterAnswer.HEAT),
        (_stands(left_on=(12.6, 0.0)), False, False, False, NO, HeaterAnswer.GIVE_UP),
        # a voltage nothing draws from is asked of whatever is ticked
        (_stands(nothing_flows="?"), False, True, False, YES, HeaterAnswer.MEASURE),
        (_stands(nothing_flows="?"), False, True, False, NO, HeaterAnswer.GIVE_UP),
        # at its level, and not there for long
        (_stands(), True, True, False, OF_ITSELF, HeaterAnswer.HEAT),
        (_stands(), True, False, False, YES, HeaterAnswer.MEASURE_UNWARMED),
        (_stands(), True, False, False, NO, HeaterAnswer.GIVE_UP),
        (_stands(), True, True, True, OF_ITSELF, HeaterAnswer.MEASURE),
        # low
        (_stands(4.0, is_told=False), False, True, False, OF_ITSELF, HeaterAnswer.HEAT),
        (_stands(4.0, is_told=False), False, False, False, YES, HeaterAnswer.MEASURE),
        (_stands(4.0, is_told=False), False, False, False, NO, HeaterAnswer.GIVE_UP)])
    def test_goes_by_what_stands_and_by_the_user(
            self, monkeypatch: pytest.MonkeyPatch, stands: HeaterStands, unfinished: bool, auto: bool,
            preheated: bool, says: Any, answer: HeaterAnswer) -> None:
        asked: List[str] = []

        def question(_parent: Any, _title: str, text: str, *_more: Any) -> Any:
            asked.append(text)
            return says

        monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
        monkeypatch.setattr("app.health_heater.unfinished_warm_up_text", lambda *_asked: "not warm yet")
        lamp = health_lamp()
        ctx = SimpleNamespace(warm_up_is_unfinished=lambda _lamp: unfinished, get_preheat_target=lambda of: of.uh,
                              get_calibration=lambda: None)
        assert answer_of_the_heater(QWidget(), ctx, MagicMock(), lamp, stands,
                                    auto_preheat=auto, preheated=preheated) is answer
        assert len(asked) == (says is not OF_ITSELF)

    def test_a_heater_no_preheat_brings_up_is_asked_of(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The preheat goes to what the user has set by hand, and that is low."""
        asked: List[str] = []
        monkeypatch.setattr(QMessageBox, "question", staticmethod(
            lambda _parent, _title, text, *_more: asked.append(text) or NO))
        ctx = SimpleNamespace(warm_up_is_unfinished=lambda _lamp: False, get_preheat_target=lambda _lamp: 4.0,
                              get_calibration=lambda: None)
        lamp = health_lamp()
        assert answer_of_the_heater(QWidget(), ctx, MagicMock(), lamp, _stands(4.0, is_told=False),
                                    auto_preheat=True, preheated=False) is HeaterAnswer.GIVE_UP
        low = t("health.Heater_low_confirm", now="4.00", required="4.70", unit="V", pct=f"{int(4.0 / lamp.uh * 100)}")
        assert asked == [low]
        # of a test that drives the heater itself it is said where to
        answer_of_the_heater(QWidget(), ctx, MagicMock(), lamp, _stands(4.0, is_told=False),
                             auto_preheat=True, preheated=False, emission=True)
        assert asked[1:] == [low + "\n\n" + t("health.Heater_low_emission", whole=f"{lamp.uh:g}", unit="V")]

    @pytest.mark.parametrize("emission", [False, True])
    def test_of_one_heated_from_elsewhere_there_is_no_emission(
            self, monkeypatch: pytest.MonkeyPatch, emission: bool) -> None:
        asked: List[str] = []
        monkeypatch.setattr(QMessageBox, "question", staticmethod(
            lambda _parent, _title, text, *_more: asked.append(text) or YES))
        ctx = SimpleNamespace(warm_up_is_unfinished=lambda _lamp: False)
        assert answer_of_the_heater(QWidget(), ctx, MagicMock(), health_lamp(), _stands(nothing_flows="Elsewhere?"),
                                    auto_preheat=True, preheated=False, emission=emission) is HeaterAnswer.MEASURE
        assert asked == ["Elsewhere?" + (f" {t('health.Heated_elsewhere_no_emission')}" if emission else "")]
