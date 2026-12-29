"""A word chosen in a list, sent by a button or returned by a calculation
takes the branch it names.

``test_words_two_modules_agree_on.py`` keeps the words themselves: one home,
a list that offers the whole registry. Here is the other end - the place that
compares the word. A wrong word there fails nothing: every tube of the table
is matched instead of those selected, the least distortion is looked for
instead of the most power, a fit that is poor passes for a good one.
"""
from __future__ import annotations

from dataclasses import asdict, fields
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Sequence, Set

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QMessageBox, QTableWidget, QToolButton,
)

from app import compare_dialogs, compare_files, compare_matching, compare_table
import app.health_protection_dialog as protection_dialog
from app import health_matching
import app.match_certificate as match_certificate
import app.report_options_dialog as report_options_dialog
from app.amp_control_panel import AmpControlPanel
from app.calibration_tab import _CHANNEL_ROWS, CalibrationTab
from app.compare_tab import CompareTab
from app.exports.utd import UtdExportDialog
from app.health_history import FILTER_ALL, FILTER_UNMATCHED
from app.health_tab import HealthTab
from app.live_panel import LIVE_COMPACT, LIVE_GROUPED, LivePanel
from app.main_window import MainWindow
from app.model_dialog import ModelDialog
from app.plotting.curve_families import _SCREEN_Y_PARAMS, read_values
from app.plotting.delta_plot import DELTA_IN_MA, DELTA_IN_PERCENT, DELTA_MODES, draw_matching_curves
from app.ui_theme import MODEL_COMPARE_BEST_BG
from i18n_setup import t
from lm19.amplifier.constants import (
    CIRCUIT_PP, 
    TAP_SWEEP_CUSTOM, TAP_SWEEP_OFF, TAP_SWEEP_PRESETS, TAP_SWEEP_PRESETS_CUSTOM, TAP_SWEEPS,
)
from lm19.app_config import AppConfig
from lm19.calibration import (
    ALL_READ_CHANNELS, ALL_SET_CHANNELS, CAL_READ, CAL_SET, IA_RANGE_CHANNELS, CalibrationData,
)
from lm19.config import load_lamps
from lm19.constants import TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.curve_data import CURVE_QUANTITIES, CURVE_READ_OFF_POINTS
from lm19.health_planning import compute_planned_steps
from lm19.model_compare import (
    FIT_FAILED, FIT_NOT_FOR_THE_TUBE, FIT_OK, FIT_OUTCOMES, FIT_WARNED, CompareRow,
)
from lm19.quality import AMP_CLASSES, compute_matching_curves
from lm19.scan.exceptions import PROTECTION_KINDS, PROTECTION_OF_THE_ANODE
from lm19.tube_matching import (
    MATCH_MODE_GROUPS, MATCH_MODE_SIMILAR, MATCH_USE_BEST, MATCH_USE_LATEST, MatchResult,
    match_tubes,
)
from lm19.tube_model_base import (
    FIT_QUALITIES, MODEL_REGISTRY, MODEL_TYPE_KOREN, ModelFitResult,
)
from lm19.tube_sim import quick_triode
from lm19.utracer_export import UTD_FORMATS, UTD_OUTPUT, UTD_TRANSFER, format_utd
from lm19.utracer_import import parse_utd
from tests.test_compare_matches_lamps_not_measurements import _tied
from tests.test_health_planning import CONFIG, _basic_plan, _make_lamp
from tests.test_ui_warnings import _make_payload
from tests._health_rig import make_health_tab
from tests._match_shelf import SHELF, WEIGHTS, shelf_entry
from tests._sim_rig import wait_for

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
TUBE = "EL84"
FAR_FROM_ALL = (20.0, 9.0, 3.0)         # (Ia, S, R) of a tube no other of the shelf is near
#: what the currents of one tube exceed those of the other by, per cent of their mean
APART_PCT = 100.0 * 0.04 / 1.02
EARLIER, LATER = "2026-03-01T10:00:00", "2026-03-05T10:00:00"


@pytest.fixture(autouse=True)
def _no_dialog_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    def asked(_parent: Any, _title: str, text: str, *_more: Any) -> Any:
        raise AssertionError(f"a question was asked: {text}")

    monkeypatch.setattr(QMessageBox, "question", staticmethod(asked))
    for kind in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(lambda *_a, **_k: None))


@pytest.fixture
def health() -> Iterator[HealthTab]:
    tab = make_health_tab(lamps=load_lamps())
    yield tab
    tab.close()


@pytest.fixture
def compare() -> Iterator[CompareTab]:
    """Two pairs of tubes alike and a fifth like none of them."""
    tab = CompareTab()
    for lamp, scale in (("a", 1.00), ("b", 1.01), ("c", 1.30), ("d", 1.31), ("e", 3.00)):
        tab.add_entry(_tied(lamp, scale))
    tab.rows.render()
    yield tab
    tab.close()


def _shelf() -> List[Dict]:
    """Four tubes in two pairs and a fifth near none of them."""
    return [shelf_entry(lamp, None, figures[0]) for lamp, figures in SHELF.items()] + [
        shelf_entry("E", None, FAR_FROM_ALL)]


def _fill(tab: HealthTab, entries: List[Dict]) -> None:
    tab.history.entries = entries
    tab.history.fill()
    assert tab.table.rowCount() == len(entries)


def _select(table: QTableWidget, rows: Sequence[int]) -> None:
    for row in rows:
        table.selectionModel().select(
            table.model().index(row, 1),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)


def _choose(combo: QComboBox, data: Any) -> None:
    index = combo.findData(data)
    assert index >= 0, data
    combo.setCurrentIndex(index)


class TestWhoseMeasurementsAreMatched:
    """All of the table, the rows its filters leave in sight, the rows
    selected."""

    CHOSEN = (1, 3)

    def test_in_health(self, health: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        taken: List[Set[str]] = []

        def noted(entries: List[Dict], **_more: Any) -> MatchResult:
            taken.append({entry["lamp_id"] for entry in entries})
            return MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])

        monkeypatch.setattr(health_matching, "match_tubes", noted)
        _fill(health, _shelf())
        rows = [health.table.item(row, 1).text() for row in range(health.table.rowCount())]
        health.history.filter_search.setText("[^A]")
        _select(health.table, self.CHOSEN)
        panel = health.match_panel
        for button in (panel.calc_all_btn, panel.calc_filtered_btn, panel.calc_selected_btn):
            button.click()
        assert taken == [{"A", "B", "C", "D", "E"}, {"B", "C", "D", "E"},
                         {rows[row] for row in self.CHOSEN}]

    def test_in_compare(self, compare: CompareTab, monkeypatch: pytest.MonkeyPatch) -> None:
        taken: List[Set[str]] = []
        monkeypatch.setattr(
            compare.matching, "_match_with_progress",
            lambda entries, _labels, **_more: taken.append({e["lamp_id"] for e in entries}))
        compare.rows.filter_search.setText("[^a]")
        _select(compare.table, self.CHOSEN)
        rows = [entry["lamp_id"] for entry in compare.rows.entries]
        (menu,) = [button.menu() for button in compare.findChildren(QToolButton)
                   if button.text() == t("compare.Match_groups")]
        said = {action.text(): action for action in menu.actions()}
        for key in ("compare.Match_all", "compare.Match_visible", "compare.Match_selected"):
            said.pop(t(key)).trigger()
        assert not said
        assert taken == [{"a", "b", "c", "d", "e"}, {"b", "c", "d", "e"},
                         {rows[row] for row in self.CHOSEN}]


class TestTheSettingsOfAMatch:
    """What is chosen beside the button is what the match goes by."""

    def test_in_health(self, health: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        """Every setting of the panel, each taken off its first choice: the
        settings are those the panel hands over, a new one among them."""
        asked: Dict[str, Any] = {}

        def noted(_entries: List[Dict], **settings: Any) -> MatchResult:
            asked.update(settings)
            return MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])

        monkeypatch.setattr(health_matching, "match_tubes", noted)
        # the tubes in another connection, most of them at one anode voltage
        # and one at a lower one
        _fill(health, _shelf() + [
            shelf_entry(lamp, None, SHELF["C"][0], mode=TOPOLOGY_TRIODE_CONNECTED, ua=ua)
            for lamp, ua in (("F", 250.0), ("G", 250.0), ("H", 200.0))])
        panel = health.match_panel
        first = panel.get_config()
        for combo in (panel.tube_mode_combo, panel.mode_combo, panel.use_combo, panel.sections_combo,
                      panel.algorithm_combo, panel.protocol_combo, panel.group_size_combo, panel.pool_combo,
                      panel.grouping.rule_combo):
            assert combo.count() > 1
            combo.setCurrentIndex((combo.currentIndex() + 1) % combo.count())
        panel.max_delta_spin.setValue(7.5)
        for spin, weight in ((panel.weight_ia_spin, 0.55), (panel.weight_s_spin, 0.3), (panel.weight_r_spin, 0.15)):
            spin.setValue(weight)
        chosen = panel.get_config()
        # (the source is asked for by the button pressed)
        assert [one.name for one in fields(first) if getattr(chosen, one.name) == getattr(first, one.name)] == ["source"]
        assert (chosen.mode, chosen.group_size, chosen.max_delta, chosen.weights) == (
            MATCH_MODE_SIMILAR, 3, 7.5, {"ia": 0.55, "s": 0.3, "r": 0.15})
        assert chosen.conditions[:4] == (200.0, -8.0, 0.0, TOPOLOGY_TRIODE_CONNECTED)
        panel.calc_all_btn.click()
        # the connection goes with the conditions of the pool
        assert chosen.tube_mode == asked["conditions"][3]
        told = {name: value for name, value in asdict(chosen).items() if name not in ("tube_mode", "source")}
        assert {name: asked[name] for name in told} == told

    @pytest.mark.parametrize("chosen", AMP_CLASSES)
    def test_the_amplifier_class_of_compare(
            self, chosen: str, compare: CompareTab, monkeypatch: pytest.MonkeyPatch) -> None:
        """A match of groups, a search for similar tubes, the colours and the
        summary they get, the certificate of a group: all by the class of
        the Match row."""
        weighed: List[str] = []
        graded: List[str] = []
        real_match, real_grade = compare_matching.match_curves, compare_matching.delta_quality

        def match(*args: Any, **settings: Any) -> Any:
            weighed.append(settings["amp_class"])
            return real_match(*args, **settings)

        def grade(delta: float, amp_class: Any = None) -> str:
            graded.append(amp_class)
            return real_grade(delta, amp_class)

        monkeypatch.setattr(compare_matching, "match_curves", match)
        for module in (compare_matching, compare_table):
            monkeypatch.setattr(module, "delta_quality", grade)
        _choose(compare.matching.amp_class_combo, chosen)
        compare.matching.run()
        assert compare.matching.result.groups
        compare.matching.find_similar(0)
        assert weighed == [chosen, chosen]
        graded.clear()
        compare.rows._mark_the_match()
        assert graded and set(graded) == {chosen}
        graded.clear()
        compare.matching.update_the_summary()
        assert graded and set(graded) == {chosen}

    @pytest.mark.parametrize("chosen", AMP_CLASSES)
    def test_the_amplifier_class_of_a_certificate(
            self, chosen: str, compare: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        written: List[str] = []

        def fragments(_group: Any, **said: Any) -> List[str]:
            written.append(said["amp_class"])
            return []

        monkeypatch.setattr(match_certificate, "build_compare_cert_fragments", fragments)
        monkeypatch.setattr(match_certificate, "generate_certificate_pdf", lambda *_a, **_k: None)
        monkeypatch.setattr(match_certificate, "pick_match_group",
                            lambda _parent, result, _names: result.groups[0])
        monkeypatch.setattr(report_options_dialog, "ask_report_options", lambda *_a, **_k:
                            SimpleNamespace(language="en", sections=frozenset()))
        monkeypatch.setattr(compare_files.QFileDialog, "getSaveFileName", staticmethod(
            lambda *_a, **_k: (str(tmp_path / "pair.pdf"), "")))
        _choose(compare.matching.amp_class_combo, chosen)
        compare.matching.run()
        compare.matching._export_certificate()
        assert written == [chosen]


class TestTheTubesWithoutAPair:
    """The filter of the groups shows them, a group, or every row."""

    def test_in_health(self, health: HealthTab) -> None:
        _fill(health, _shelf())
        health.match_panel.max_delta_spin.setValue(20.0)
        health.match_panel.calc_all_btn.click()
        seen = self._seen(health.table, 1, health.history.filter_group_combo)
        assert seen[FILTER_ALL] == {"A", "B", "C", "D", "E"} and seen[FILTER_UNMATCHED] == {"E"}
        assert {frozenset(seen["g1"]), frozenset(seen["g2"])} == {
            frozenset("AC"), frozenset("BD")}

    def test_in_compare(self, compare: CompareTab) -> None:
        compare.matching.run()
        column = next(col for col in range(compare.table.columnCount())
                      if compare.table.item(0, col) is not None
                      and compare.table.item(0, col).text() == "a")
        seen = self._seen(compare.table, column, compare.rows.filter_group_combo)
        assert seen[FILTER_ALL] == {"a", "b", "c", "d", "e"} and seen[FILTER_UNMATCHED] == {"e"}
        assert {frozenset(seen["g1"]), frozenset(seen["g2"])} == {
            frozenset("ab"), frozenset("cd")}

    @staticmethod
    def _seen(table: QTableWidget, column: int, combo: QComboBox) -> Dict[str, Set[str]]:
        """The tubes left in sight by each choice of the filter."""
        seen = {}
        for index in range(combo.count()):
            combo.setCurrentIndex(index)
            seen[combo.itemData(index)] = {
                table.item(row, column).text() for row in range(table.rowCount())
                if not table.isRowHidden(row)}
        return seen


class TestWhichMeasurementStandsForATube:

    @pytest.mark.parametrize("use, anode_v, like_it", [
        (MATCH_USE_BEST, 200.0, "B"), (MATCH_USE_LATEST, 250.0, "C")])
    def test_tubes_like_it_are_looked_for_around_that_one(
            self, use: str, anode_v: float, like_it: str) -> None:
        """The pool is of the working point it was taken at: the best of "A"
        at 200 V, its latest at 250 V."""
        entries = [
            shelf_entry("A", None, SHELF["A"][0], when=EARLIER, ua=200.0, health={"index": 95.0}),
            shelf_entry("A", None, SHELF["A"][1], when=LATER, ua=250.0, health={"index": 70.0}),
            shelf_entry("B", None, SHELF["B"][0], ua=200.0), shelf_entry("C", None, SHELF["C"][0], ua=250.0)]
        result = match_tubes(entries, mode=MATCH_MODE_SIMILAR, use=use, anchor_lamp_id="A",
                             weights=dict(WEIGHTS))
        assert result.conditions_used[0] == anode_v
        assert {r.lamp_id for group in result.groups for r in group.records} - {"A"} == {like_it}


class TestTheOptimizer:

    ROWS_OF_A_SWEEP = {TAP_SWEEP_OFF: (False, False), TAP_SWEEP_PRESETS: (True, False),
                       TAP_SWEEP_CUSTOM: (False, True), TAP_SWEEP_PRESETS_CUSTOM: (True, True)}

    def test_a_tap_sweep_shows_the_rows_it_goes_by(self) -> None:
        assert set(self.ROWS_OF_A_SWEEP) == TAP_SWEEPS
        panel = AmpControlPanel()
        _choose(panel.circuit_combo, CIRCUIT_PP)
        for mode, rows in self.ROWS_OF_A_SWEEP.items():
            _choose(panel.sweeps.ul_sweep_mode_combo, mode)
            assert panel.sweeps.ul_preset_cbs
            presets = {not box.isHidden() for box in panel.sweeps.ul_preset_cbs.values()}
            assert presets == {rows[0]} == {not panel.sweeps._ul_presets_label.isHidden()}, mode
            assert not panel.sweeps._ul_custom_label.isHidden() is rows[1], mode
        panel.close()


class TestTheCalibration:

    GAIN, OFFSET, METER_PCT = 1.05, 0.2, 0.4

    @staticmethod
    def _tab(calibration: CalibrationData) -> CalibrationTab:
        return CalibrationTab(
            get_client=lambda: None, get_calibration=lambda: calibration,
            app_config=AppConfig(),
            get_write_locked=lambda: False, get_hw_busy=lambda: None)

    def _corrected(self, calibration: CalibrationData) -> Set[str]:
        return {channel for channel in IA_RANGE_CHANNELS
                if calibration.get_channel(channel, CAL_READ).gain == pytest.approx(self.GAIN)
                and calibration.meter_accuracy_pct[channel] == pytest.approx(self.METER_PCT)}

    @pytest.mark.parametrize("both", [True, False])
    @pytest.mark.parametrize("chosen", IA_RANGE_CHANNELS)
    def test_of_one_current_range_or_of_both(self, chosen: str, both: bool) -> None:
        calibration = CalibrationData()
        tab = self._tab(calibration)
        tab.coeff_table.setCurrentCell(_CHANNEL_ROWS.index((chosen, CAL_READ)), 0)
        tab.gain_spin.setValue(self.GAIN)
        tab.offset_spin.setValue(self.OFFSET)
        tab.meter_spin.setValue(self.METER_PCT)
        tab.both_ia_cb.setChecked(both)
        tab.apply_btn.click()
        asked = set(IA_RANGE_CHANNELS) if both else {chosen}
        assert self._corrected(calibration) == asked
        # and taken back the same way
        for channel in IA_RANGE_CHANNELS:
            calibration.set_channel(channel, CAL_READ, self.GAIN, self.OFFSET)
            calibration.meter_accuracy_pct[channel] = self.METER_PCT
        tab.both_ia_cb.setChecked(both)
        tab.reset_one_btn.click()
        assert self._corrected(calibration) == set(IA_RANGE_CHANNELS) - asked

    def test_the_table_has_a_row_for_every_coefficient(self) -> None:
        """The readings (the anode current in its two ranges) and the
        commands, each once and under its own name."""
        read = [channel for channel in ALL_READ_CHANNELS if channel != "ia"]
        expected = [(channel, CAL_READ) for channel in (*read, *IA_RANGE_CHANNELS)] + [
            (channel, CAL_SET) for channel in ALL_SET_CHANNELS]
        assert sorted(_CHANNEL_ROWS) == sorted(expected)
        tab = self._tab(CalibrationData())
        shown = [(tab.coeff_table.item(row, 0).text(), tab.coeff_table.item(row, 1).text())
                 for row in range(tab.coeff_table.rowCount())]
        assert len(set(shown)) == len(shown) == len(expected)


class TestHowWellAModelFits:

    @pytest.mark.parametrize("quality", sorted(FIT_QUALITIES))
    def test_the_verdict_is_said_in_words(
            self, quality: str, monkeypatch: pytest.MonkeyPatch) -> None:
        model, points = quick_triode("12AU7")
        fitted = ModelFitResult(
            model_type=MODEL_TYPE_KOREN, topology=TOPOLOGY_TRIODE, params={}, rms_error=0.4,
            max_error=1.1, n_points=len(points), model=model, quality=quality)
        monkeypatch.setitem(MODEL_REGISTRY, MODEL_TYPE_KOREN, dataclasses.replace(
            MODEL_REGISTRY[MODEL_TYPE_KOREN], fitter=lambda _points, _topology: fitted))
        monkeypatch.setattr(ModelDialog, "accept", lambda _self: None)
        dialog = ModelDialog(points=points, is_triode=True)
        _choose(dialog.model_type_combo, MODEL_TYPE_KOREN)
        dialog.fit_radio.setChecked(True)
        dialog._on_accept()
        wait_for(lambda: dialog._fit_worker is None)
        assert t(f"model.Quality_{quality}") in dialog.fit_info.text()

    def test_only_a_model_that_was_fitted_can_be_taken(self) -> None:
        """The table of all the models: the least error is marked among the
        fitted ones, and a box to tick is live at them alone."""
        _, points = quick_triode("12AU7")

        def row(outcome: str, error: float) -> CompareRow:
            return CompareRow(
                model_type=MODEL_TYPE_KOREN, label=f"{outcome} {error}", n_params=5, rms_ia=error,
                max_ia=None, rms_ig2=None, max_ig2=None, rms_gm=None, spice_support=True,
                status=outcome, fit_result=SimpleNamespace(warnings=[]))

        rows = [row(FIT_OK, 0.9), row(FIT_WARNED, 0.5), row(FIT_FAILED, 0.1),
                row(FIT_NOT_FOR_THE_TUBE, 0.2)]
        assert {r.status for r in rows} == set(FIT_OUTCOMES)
        dialog = ModelDialog(points=points, is_triode=True)
        dialog._fill_compare_table(rows)
        assert [box.isEnabled() for box in dialog._compare_checkboxes] == [
            True, True, False, False]
        table = dialog._compare_table
        marked = {row for row in range(table.rowCount()) for col in range(table.columnCount())
                  if table.item(row, col) is not None
                  and table.item(row, col).background().color() == MODEL_COMPARE_BEST_BG}
        assert marked == {1}

    def test_those_taken_are_called_by_the_lamp_they_were_fitted_to(self) -> None:
        """"Koren fit (RMS 0.90)" stood on the plots twice, for two lamps."""
        model, points = quick_triode("12AU7")
        rows = [CompareRow(model_type=MODEL_TYPE_KOREN, label=label, rms_ia=error, status=FIT_OK,
                           fit_result=SimpleNamespace(warnings=[], model=model))
                for label, error in (("Koren", 0.9), ("Reefman", 0.5), ("Dempwolf", 0.7))]
        dialog = ModelDialog(points=points, is_triode=True, series_name="T2 of the drawer")
        dialog._on_compare_done(rows)
        for row in (0, 2):
            dialog._compare_checkboxes[row].setChecked(True)
        dialog._add_selected_btn.click()
        assert [label for _model, _grid, label in dialog.results_multi()] == [
            t("model.Label_fit", type=f"T2 of the drawer, {kind}", rms=rms)
            for kind, rms in (("Koren", "0.90"), ("Dempwolf", "0.70"))]


class TestTheHealthTest:

    @pytest.mark.parametrize("ua, ug2, moved", [
        (250.0, 200.0, set()), (290.0, 200.0, {"R-", "R+"}), (250.0, 295.0, {"Sg2-", "Sg2+"}),
        (290.0, 295.0, {"R-", "R+", "Sg2-", "Sg2+"})])
    def test_a_step_around_another_point_says_so(
            self, ua: float, ug2: float, moved: Set[str]) -> None:
        """A step that would pass the 300 V of the instrument is taken
        around a point moved off it."""
        steps = compute_planned_steps(
            plan=_basic_plan(ua=ua, ug2=ug2), lamp=_make_lamp(), emission_enabled=False,
            uh_ratio_default=0.8, cfg=CONFIG)
        said = t("health.step_shifted_suffix")
        assert said.strip()
        assert {step["step"] for step in steps if said in step["details"]} == moved

    def test_the_plan_warns_of_it(self, health: HealthTab) -> None:
        index = health.tube_combo.findText(TUBE)
        health.tube_combo.setCurrentIndex(index)
        health._on_tube_changed(TUBE)
        health.plan.ug1_target.setValue(-12.0)      # (a step too wide for the tube is told of as such)
        health.plan.delta_ua.setValue(25.0)
        health.plan.delta_ug2.setValue(13.0)
        of_the_anode = t("health.Plan_warn_shifted_r", center=275, low=250, high=300)
        of_the_screen = t("health.Plan_warn_shifted_sg2", center=287)
        for ua, ug2, told in ((250.0, 250.0, set()), (290.0, 250.0, {of_the_anode}),
                              (250.0, 295.0, {of_the_screen}),
                              (290.0, 295.0, {of_the_anode, of_the_screen})):
            health.plan.ua_target.setValue(ua)
            health.plan.ug2_target.setValue(ug2)
            assert health._validate_plan()
            text = health.plan.validation_label.text()
            assert {line for line in (of_the_anode, of_the_screen) if line in text} == told

    @pytest.mark.parametrize("kind", sorted(PROTECTION_KINDS))
    def test_a_trip_names_the_limit_it_was(
            self, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
        of_the_anode = kind == PROTECTION_OF_THE_ANODE
        shown: List[QMessageBox] = []
        monkeypatch.setattr(QMessageBox, "exec", lambda self: shown.append(self))
        protection_dialog.show_health_protection_dialog(None, _make_payload(kind=kind))
        (box,) = shown
        own, other = t("health.Protect_kind_pa"), t("health.Protect_kind_pg2")
        if not of_the_anode:
            own, other = other, own
        for text in (box.text(), box.informativeText()):
            assert own in text and other not in text
        assert box.windowTitle() == t("health.Protect_title_pa" if of_the_anode
                                      else "health.Protect_title_pg2")


class TestWhatAFileAndAPlotAreOf:

    @pytest.mark.parametrize("chosen, along_x", [(UTD_OUTPUT, "Va"), (UTD_TRANSFER, "Vg")])
    def test_the_matrix_chosen_is_the_one_written(
            self, chosen: str, along_x: str, tmp_path: Path) -> None:
        dialog = UtdExportDialog()
        buttons = {UTD_OUTPUT: dialog.rb_output, UTD_TRANSFER: dialog.rb_transfer}
        assert set(buttons) == set(UTD_FORMATS)
        buttons[chosen].setChecked(True)
        _, points = quick_triode("12AU7")
        path = tmp_path / "chosen.utd"
        path.write_text(format_utd(points, fmt=dialog.fmt), encoding="utf-8")
        read = parse_utd(str(path))
        assert (read["format"], read["x_name"]) == (chosen, along_x)

    def test_a_difference_is_drawn_in_milliamperes_and_in_per_cent(
            self, compare: CompareTab, monkeypatch: pytest.MonkeyPatch) -> None:
        one, other = _tied("a", 1.04), _tied("b", 1.00)
        shown: List[QDialog] = []
        monkeypatch.setattr(compare_dialogs.QDialog, "exec", lambda self: shown.append(self))
        monkeypatch.setattr(compare.rows, "ticked", lambda: [one, other])
        compare._show_matching()
        (dialog,) = shown
        most: Dict[str, float] = {}
        for plot in dialog.findChildren(pg.PlotWidget):
            item = plot.getPlotItem()
            # (no share is drawn of a current too small to have one)
            most[item.getAxis("left").labelText] = max(
                float(np.nanmax(curve.getOriginalDataset()[1])) for curve in item.listDataItems())
        apart_ma = 0.04 * max(point["ia"] for point in other["points"])
        assert abs(apart_ma - APART_PCT) > 1.0
        assert most == {t("plot.Delta_Ia_mA"): pytest.approx(apart_ma, rel=0.02),
                        t("plot.Delta_Ia_pct"): pytest.approx(APART_PCT, rel=0.02)}

    @pytest.mark.parametrize("mode, axis", [
        (DELTA_IN_MA, "plot.Delta_Ia_mA"), (DELTA_IN_PERCENT, "plot.Delta_Ia_pct")])
    def test_the_way_a_difference_is_drawn_names_its_axis(
            self, qapp: QApplication, mode: str, axis: str) -> None:
        plot = pg.PlotWidget()
        draw_matching_curves(plot, compute_matching_curves(
            _tied("a", 1.04)["points"], _tied("b", 1.00)["points"]), mode=mode)
        assert plot.getPlotItem().getAxis("left").labelText == t(axis)

    def test_every_way_to_draw_a_difference_is_tried(self) -> None:
        assert {DELTA_IN_MA, DELTA_IN_PERCENT} == DELTA_MODES

    def test_the_quantities_of_the_screen_are_those_its_current_moves(self) -> None:
        """They are not drawn for a tube without one."""
        point = {"ua": 250.0, "ug1": -7.3, "ug2": 200.0, "ia": 48.0, "ig2": 5.0}
        more = dict(point, ig2=6.0)
        moved = {quantity for quantity in CURVE_READ_OFF_POINTS
                 if read_values([point], quantity)
                 != read_values([more], quantity)}
        assert set(_SCREEN_Y_PARAMS) == moved


class TestTheWindow:

    def test_the_readings_stand_in_the_layout_of_their_tab(self, window: MainWindow) -> None:
        panels = {layout: LivePanel(layout_mode=layout) for layout in (LIVE_COMPACT, LIVE_GROUPED)}
        rows = {layout: panel.layout().rowCount() for layout, panel in panels.items()}
        assert rows[LIVE_COMPACT] < rows[LIVE_GROUPED]
        stand = [panel.layout().rowCount() for panel in (
            window.live_panel, window.health_tab.live_panel, window.manual_tab.live_panel)]
        assert stand == [rows[LIVE_COMPACT], rows[LIVE_COMPACT], rows[LIVE_GROUPED]]

    def test_the_curves_plot_offers_every_quantity_and_explains_it(
            self, window: MainWindow) -> None:
        combo = window.curves_y_combo
        assert [combo.itemText(i) for i in range(combo.count())] == list(CURVE_QUANTITIES)
        explained = [combo.itemData(i, Qt.ItemDataRole.ToolTipRole) for i in range(combo.count())]
        assert all(explained) and len(set(explained)) == len(explained)
