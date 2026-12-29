"""Measurements shown side by side are told apart by their lamps.

The name of a measurement is free text: every unsaved scan is called
"scan", and a brand typed into the name is shared by several lamps. The
legend of Compare and the lists of series of the main window went by
that name — two anodes of one double triode read "scan" and "scan (2)",
two lamps read as one line twice. A line now names the lamp; lines that
still read alike are told apart by the section, then by the name of the
measurement, then by their turn.
"""
from __future__ import annotations

from typing import Dict, List, Optional
from unittest.mock import MagicMock

import pytest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.checkable_combo import CheckableComboBox
from app.compare_tab import CompareTab
from app.compare_words import legend_names
from app.plotting.legend import (
    measurement_labels,
    section_caption,
    tube_caption,
)
from lm19.constants import TOPOLOGY_TRIODE
from lm19.plotting.grids import RUN_SECTION_KEY
from tests._plots import names_in_the_legend
from tests.test_plot_manager import (
    _StubCalcCombo,
    _make_pm,
)

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
TUBE = "ECC82"
SEPARATOR = " · "


def _points(lamp: str, sid: int, section: Optional[int] = None,
            tube: str = TUBE) -> List[Dict]:
    points = [{"ua": ua, "ug1": ug1, "ia": 0.04 * ua + ug1,
               "series_id": sid, "lamp_type": tube, "lamp_id": lamp}
              for ug1 in (-4.0, -2.0) for ua in (100.0, 200.0)]
    if section is not None:
        for point in points:
            point[RUN_SECTION_KEY] = section
    return points


def _entry(lamp: str, name: str, section: Optional[int] = None,
           tube: str = TUBE, **more: object) -> Dict:
    scan: Dict = {"ug2_mode": TOPOLOGY_TRIODE}
    if section is not None:
        scan["an"] = section
    entry = {"lamp_id": lamp, "lamp_type": tube, "name": name,
             "timestamp": "2026-03-01T10:00:00",
             "points": [{"ua": ua, "ug1": ug1, "ia": 0.04 * ua + ug1}
                        for ug1 in (-4.0, -2.0) for ua in (100.0, 200.0)],
             "data": {"scan": scan}}
    entry.update(more)
    return entry


class TestWhatTellsMeasurementsApart:
    """``measurement_labels``."""

    def test_different_lamps_are_called_by_their_tubes(self) -> None:
        assert measurement_labels(["EL84 L1", "EL84 L2"], [None, None],
                                  ["scan", "scan"]) == ["EL84 L1", "EL84 L2"]

    def test_a_measurement_of_no_known_tube_goes_by_its_name(self) -> None:
        assert measurement_labels(["", "EL84 L2", ""], [None, None, 1],
                                  ["from a file", "scan", ""]) == [
            "from a file", "EL84 L2", "?"]

    def test_two_sections_of_one_lamp_are_told_by_the_section(self) -> None:
        """Not by their names — both are called "scan"."""
        assert measurement_labels(
            ["ECC82 L2", "ECC82 L2"], [1, 2], ["scan", "scan"]) == [
            section_caption("ECC82 L2", 1), section_caption("ECC82 L2", 2)]
        assert section_caption("ECC82 L2", 2) == f"ECC82 L2{SEPARATOR}2"

    def test_two_runs_of_one_section_are_told_by_their_names(self) -> None:
        assert measurement_labels(
            ["EL84 L1", "EL84 L1"], [1, 1], ["warm", "cold"]) == [
            f"EL84 L1{SEPARATOR}warm", f"EL84 L1{SEPARATOR}cold"]
        assert measurement_labels(
            ["EL84 L1", "EL84 L1"], [None, None], ["warm", "cold"]) == [
            f"EL84 L1{SEPARATOR}warm", f"EL84 L1{SEPARATOR}cold"]

    def test_two_runs_of_one_name_are_told_by_their_turn(self) -> None:
        assert measurement_labels(
            ["EL84 L1", "EL84 L1", "EL84 L1"], [None] * 3,
            ["scan"] * 3) == [f"EL84 L1{SEPARATOR}scan",
                              f"EL84 L1{SEPARATOR}scan (2)",
                              f"EL84 L1{SEPARATOR}scan (3)"]
        # nameless ones go by the turn alone
        assert measurement_labels(["", ""], [None, None],
                                  ["scan", "scan"]) == ["scan", "scan (2)"]

    def test_the_section_comes_before_the_name(self) -> None:
        """Two runs of the first section and one of the second: the
        section tells the second apart, the names tell the two runs."""
        assert measurement_labels(
            ["ECC82 L2"] * 3, [1, 1, 2], ["warm", "cold", "scan"]) == [
            f"ECC82 L2{SEPARATOR}1{SEPARATOR}warm",
            f"ECC82 L2{SEPARATOR}1{SEPARATOR}cold",
            f"ECC82 L2{SEPARATOR}2"]

    def test_a_line_without_a_section_among_two_with_one_stays_bare(
        self,
    ) -> None:
        """Three lines of one lamp, two of them of its two sections: the
        third names none, and is the lamp alone."""
        assert measurement_labels(
            ["ECC82 L2"] * 3, [1, 2, None], ["a", "b", "c"]) == [
            f"ECC82 L2{SEPARATOR}1", f"ECC82 L2{SEPARATOR}2", "ECC82 L2"]

    def test_one_section_named_among_alike_lines_is_no_telling(
        self,
    ) -> None:
        """The same section on both, or a section on one of them only,
        tells nothing: the names do."""
        assert measurement_labels(
            ["ECC82 L2", "ECC82 L2"], [2, 2], ["a", "b"]) == [
            f"ECC82 L2{SEPARATOR}a", f"ECC82 L2{SEPARATOR}b"]
        assert measurement_labels(
            ["ECC82 L2", "ECC82 L2"], [1, None], ["a", "b"]) == [
            f"ECC82 L2{SEPARATOR}a", f"ECC82 L2{SEPARATOR}b"]

    def test_a_lamp_shown_once_is_not_named_with_its_section(self) -> None:
        assert measurement_labels(["ECC82 L2", "ECC82 L3"], [1, 2],
                                  ["scan", "scan"]) == ["ECC82 L2",
                                                        "ECC82 L3"]

    def test_the_order_of_the_measurements_is_kept(self) -> None:
        labels = measurement_labels(
            ["B", "A", "B"], [2, None, 1], ["x", "y", "z"])
        assert labels == [f"B{SEPARATOR}2", "A", f"B{SEPARATOR}1"]


@pytest.fixture
def tab(qapp: QApplication) -> CompareTab:
    built = CompareTab()
    yield built
    built.close()


def _legend(tab: CompareTab) -> List[str]:
    return [label.text for _sample, label in tab.curves.legend.items]


def _show_checked(tab: CompareTab, entries: List[Dict]) -> None:
    tab.rows.entries = list(entries)
    tab.rows.render()
    for row in range(tab.table.rowCount()):
        tab.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
    tab._draw()


class TestTheLegendOfCompare:

    def test_two_anodes_of_one_lamp_called_scan(self, tab) -> None:
        _show_checked(tab, [_entry("LUNA_L2", "scan", 1),
                            _entry("LUNA_L2", "scan", 2)])
        assert _legend(tab) == [
            section_caption(tube_caption(TUBE, "LUNA_L2"), 1),
            section_caption(tube_caption(TUBE, "LUNA_L2"), 2)]

    def test_two_lamps_under_one_name(self, tab) -> None:
        _show_checked(tab, [_entry("TU_L1", "PSVANE 1-11", tube="EL84"),
                            _entry("PS_L2", "PSVANE 1-11", tube="EL84")])
        assert _legend(tab) == ["EL84 TU_L1", "EL84 PS_L2"]

    def test_a_file_that_names_no_tube_goes_by_its_measurement(
        self, tab,
    ) -> None:
        _show_checked(tab, [
            _entry("", "curve tracer export", tube="unknown",
                   type_unknown=True),
            _entry("L1", "scan", tube="EL84")])
        assert _legend(tab) == ["curve tracer export", "EL84 L1"]

    def test_a_name_is_read_as_it_is_written(self, tab) -> None:
        """A line of a legend is HTML: "Ua<200" and "Ua<300" were "Ua" both."""
        _show_checked(tab, [_entry("L2", "Ua<200"), _entry("L2", "Ua<300")])
        named = names_in_the_legend(tab.curves.plot)
        assert named == legend_names(tab.rows.entries) and "Ua<200" in named[0]

    def test_the_names_of_the_tab_are_those_of_the_function(self) -> None:
        entries = [_entry("L2", "scan", 1), _entry("L2", "scan", 2),
                   _entry("L3", "warm"), _entry("L3", "cold")]
        assert legend_names(entries) == measurement_labels(
            [tube_caption(TUBE, "L2")] * 2 + [tube_caption(TUBE, "L3")] * 2,
            [1, 2, None, None], ["scan", "scan", "warm", "cold"])


class TestTheSeriesShownOnTheMainPlots:

    def test_the_points_carry_the_section_of_their_measurement(
        self, tab,
    ) -> None:
        tab.rows.entries = [_entry("L2", "scan", 2), _entry("L3", "scan")]
        tab.rows.render()
        tab.table.selectAll()
        sent = []
        tab.show_on_main_plot.connect(lambda *args: sent.append(args))
        tab._show_selected_on_main_plot()
        (points, _labels, _colors, _track, _meta), = sent
        by_series = {}
        for point in points:
            by_series.setdefault(point["series_id"], set()).add(
                point.get(RUN_SECTION_KEY))
        assert by_series == {1: {2}, 2: {None}}

    def test_two_sections_of_a_lamp_are_named_with_them_in_the_legend(
        self,
    ) -> None:
        pm = _make_pm()
        pm.series_models, pm.series_model_parents = {}, {}
        pm.points = _points("L2", 1, 1) + _points("L2", 2, 2) + _points(
            "L3", 3, 1)
        assert pm.series.section(1) == 1 and pm.series.section(2) == 2
        assert pm.series.tubes_in_a_legend(pm.points) == {
            1: section_caption(tube_caption(TUBE, "L2"), 1),
            2: section_caption(tube_caption(TUBE, "L2"), 2),
            3: tube_caption(TUBE, "L3")}

    def test_one_section_of_a_lamp_needs_no_section_in_its_name(
        self,
    ) -> None:
        pm = _make_pm()
        pm.series_models, pm.series_model_parents = {}, {}
        pm.points = _points("L2", 1, 2) + _points("L3", 2, 2)
        assert pm.series.tubes_in_a_legend(pm.points) == {
            1: tube_caption(TUBE, "L2"), 2: tube_caption(TUBE, "L3")}
        # two runs of one section are twins still: their names tell them
        pm.points = _points("L2", 1, 1) + _points("L2", 2, 1)
        assert pm.series.tubes_in_a_legend(pm.points) == {
            1: tube_caption(TUBE, "L2"), 2: tube_caption(TUBE, "L2")}

    def test_a_series_without_a_section_has_none(self) -> None:
        pm = _make_pm()
        pm.points = _points("L2", 1)
        assert pm.series.section(1) is None
        assert pm.series.section(7) is None


class TestTheListsOfSeries:

    @staticmethod
    def _lists(points: List[Dict], labels: Dict[int, str],
               models: Optional[Dict] = None) -> List[str]:
        pm = _make_pm()
        pm.series_models = models or {}
        pm.series_model_parents = {}
        pm.w["lamp_display_combo"] = CheckableComboBox()
        pm.w["lamp_calc_combo"] = _StubCalcCombo()
        pm.w["_source_label"] = MagicMock()
        pm.w["_calc_lamp_label"] = MagicMock()
        pm.points = points
        pm.series_labels = dict(labels)
        pm.refresh_lamp_combos()
        calc = pm.w["lamp_calc_combo"]
        shown = [calc.itemText(i) for i in range(calc.count())]
        display = pm.w["lamp_display_combo"]
        # the list of what is shown says the same as the list of what
        # is analysed
        assert [display.itemText(i) for i in range(display.count())] == shown
        return shown

    def test_two_lamps_under_one_name_are_two_lines(self) -> None:
        shown = self._lists(_points("TU_L1", 1) + _points("PS_L2", 2),
                            {1: "PSVANE 1-11", 2: "PSVANE 1-11"})
        assert shown == [f"TU_L1{SEPARATOR}PSVANE 1-11",
                         f"PS_L2{SEPARATOR}PSVANE 1-11"]

    def test_two_sections_called_scan_are_told_by_the_section(self) -> None:
        shown = self._lists(_points("L2", 1, 1) + _points("L2", 2, 2),
                            {1: "scan", 2: "scan"})
        assert shown == [f"L2{SEPARATOR}scan{SEPARATOR}1",
                         f"L2{SEPARATOR}scan{SEPARATOR}2"]

    def test_two_runs_of_one_name_are_told_by_their_turn(self) -> None:
        shown = self._lists(_points("L2", 1) + _points("L2", 2),
                            {1: "scan", 2: "scan"})
        assert shown == [f"L2{SEPARATOR}scan", f"L2{SEPARATOR}scan (2)"]

    def test_a_name_that_says_the_lamp_already_is_left_alone(self) -> None:
        shown = self._lists(_points("L2", 1) + _points("L3", 2),
                            {1: "L2 after burn-in", 2: "cold"})
        assert shown == ["L2 after burn-in", f"L3{SEPARATOR}cold"]

    def test_the_current_scan_and_a_model_keep_their_labels(self) -> None:
        scan = [dict(point, lamp_id="", lamp_type="")
                for point in _points("", 0)]
        model = _points("L2", 5)
        shown = self._lists(scan + _points("L2", 1) + model,
                            {0: "Current scan", 1: "cold", 5: "Koren (cold)"},
                            models={5: object()})
        assert shown == ["Current scan", f"L2{SEPARATOR}cold",
                         "Koren (cold)"]
