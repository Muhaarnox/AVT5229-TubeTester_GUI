"""Behavior pins for dialog option logic.

Six dialog classes (SpiceExportDialog / CsvOptionsDialog /
UtdExportDialog / ImportMetaDialog / CsvImportDialog / ClearSeriesDialog)
and the plan box of Health were never constructed by any test — their
option semantics (circuit switching, separators, column mapping,
series selection) reached export files and import mappings without
a single pin. All checks are observable contracts (accessors /
visibility via isHidden), non-degenerate data, twins covered
one by one.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import pytest
from PySide6.QtWidgets import QPushButton, QScrollArea


from lm19.amplifier.constants import (
    CIRCUIT_SE,
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE_XFMR,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_REEFMAN,
)
from lm19.csv_export import MATRIX_QUANTITIES
from lm19.import_helpers import NAMELESS_TUBE, OfTheScreen
from lm19.tube_model_base import (
    MODEL_TYPE_KOREN,
)
from lm19.utracer_export import UTD_OUTPUT
from tests._sim_rig import wait_for


# ═══════════════════════════════════════════════════════════════════
#  ClearSeriesDialog — series selection for removal
# ═══════════════════════════════════════════════════════════════════

def _series_info() -> List[Dict]:
    # Unsorted sids (7, 3, 12): the checkbox->sid mapping must not
    # depend on ordering.
    return [
        {"series_id": 7, "label": "Scan A", "n_points": 120},
        {"series_id": 3, "label": "Overlay B", "n_points": 45},
        {"series_id": 12, "label": "Import C", "n_points": 88},
    ]


class TestClearSeriesDialog:

    @pytest.mark.parametrize("count", [3, 15, 49])
    def test_its_buttons_stay_on_the_screen(self, qapp, count):
        """With thirty series they were below the edge of a screen of 864."""
        from app.clear_dialog import ClearSeriesDialog
        dlg = ClearSeriesDialog([dict(_series_info()[0], series_id=sid, label=f"EL84 L{sid}") for sid in range(count)])
        assert dlg.sizeHint().height() < 700
        assert (dlg.findChild(QScrollArea) is not None) is (count > 15)
        assert len(dlg._checks) == count and all(box.toolTip() for box, _sid in dlg._checks)
        assert all(button.toolTip() for button in dlg.findChildren(QPushButton))

    def test_defaults_nothing_selected_button_disabled(self, qapp):
        from app.clear_dialog import ClearSeriesDialog
        dlg = ClearSeriesDialog(_series_info())
        assert dlg.selected_series_ids == []
        assert dlg.is_remove_all is False
        assert not dlg._remove_sel_btn.isEnabled()

    def test_button_enables_and_disables_with_selection(self, qapp):
        """Both ends: enabled on first check, disabled on uncheck."""
        from app.clear_dialog import ClearSeriesDialog
        dlg = ClearSeriesDialog(_series_info())
        cb0 = dlg._checks[0][0]
        cb0.setChecked(True)
        assert dlg._remove_sel_btn.isEnabled()
        cb0.setChecked(False)
        assert not dlg._remove_sel_btn.isEnabled()

    def test_selected_ids_follow_checked_boxes(self, qapp):
        from app.clear_dialog import ClearSeriesDialog
        dlg = ClearSeriesDialog(_series_info())
        dlg._checks[0][0].setChecked(True)   # sid 7
        dlg._checks[2][0].setChecked(True)   # sid 12
        assert dlg.selected_series_ids == [7, 12]

    def test_remove_selected_accepts_without_remove_all(self, qapp):
        from app.clear_dialog import ClearSeriesDialog
        dlg = ClearSeriesDialog(_series_info())
        dlg._checks[1][0].setChecked(True)
        dlg._remove_sel_btn.click()
        assert dlg.result() == dlg.DialogCode.Accepted
        assert dlg.is_remove_all is False
        assert dlg.selected_series_ids == [3]

    def test_remove_all_needs_no_selection(self, qapp):
        """Negative space: Remove All works with zero checks."""
        from app.clear_dialog import ClearSeriesDialog
        dlg = ClearSeriesDialog(_series_info())
        dlg._on_remove_all()
        assert dlg.result() == dlg.DialogCode.Accepted
        assert dlg.is_remove_all is True
        assert dlg.selected_series_ids == []

    def test_empty_series_info(self, qapp):
        from app.clear_dialog import ClearSeriesDialog
        dlg = ClearSeriesDialog([])
        assert dlg.selected_series_ids == []
        assert not dlg._remove_sel_btn.isEnabled()


# ═══════════════════════════════════════════════════════════════════
#  SpiceExportDialog — model/circuit selection, circuit switching
# ═══════════════════════════════════════════════════════════════════

_TWO_SERIES = {1: "Series #1", 2: "Series #2"}


class TestSpiceExportDialog:

    def _dlg(self, series=None):
        from app.export_manager import SpiceExportDialog
        return SpiceExportDialog(series_labels=series or _TWO_SERIES)

    def test_defaults(self, qapp):
        dlg = self._dlg()
        assert dlg.model_type == MODEL_TYPE_KOREN
        assert dlg.generate_test_schematic is True
        assert dlg.generate_amp_schematic is False
        assert dlg.amp_circuit == CIRCUIT_SE
        assert dlg.r_load == "8"
        assert dlg.f_low == 20.0

    @pytest.mark.parametrize("idx,expected", [
        (1, MODEL_TYPE_DEMPWOLF), (2, MODEL_TYPE_REEFMAN), (0, MODEL_TYPE_KOREN),
    ])
    def test_model_type_follows_radio(self, qapp, idx, expected):
        dlg = self._dlg()
        dlg._model_radios[idx].setChecked(True)
        assert dlg.model_type == expected

    @pytest.mark.parametrize("circuit,xfmr_hidden,pp_hidden", [
        (CIRCUIT_SE, True, True),
        (CIRCUIT_SE_XFMR, False, True),
        (CIRCUIT_CF, True, True),
        (CIRCUIT_PP, False, False),
    ])
    def test_circuit_visibility_matrix(self, qapp, circuit,
                                       xfmr_hidden, pp_hidden):
        """All 4 circuits (twins): xfmr fields visible for se_xfmr/pp,
        Tube B — only for pp."""
        dlg = self._dlg()
        idx = dlg.amp_circuit_combo.findData(circuit)
        assert idx >= 0
        dlg.amp_circuit_combo.setCurrentIndex(idx)
        assert dlg.amp_circuit == circuit
        assert all(w.isHidden() == xfmr_hidden
                   for w in dlg._xfmr_widgets), circuit
        assert all(w.isHidden() == pp_hidden
                   for w in dlg._pp_widgets), circuit

    def test_source_label_says_tube_a_only_for_pp(self, qapp):
        dlg = self._dlg()
        dlg.amp_circuit_combo.setCurrentIndex(
            dlg.amp_circuit_combo.findData(CIRCUIT_PP))
        assert dlg._source_label.text() == "Tube A:" != dlg._pp_label_b.text() == "Tube B:"
        dlg.amp_circuit_combo.setCurrentIndex(
            dlg.amp_circuit_combo.findData(CIRCUIT_SE))
        assert dlg._source_label.text() != "Tube A:"

    @pytest.mark.parametrize("idx,expected", [(0, "4"), (2, "16")])
    def test_r_load_follows_combo(self, qapp, idx, expected):
        dlg = self._dlg()
        dlg.rload_combo.setCurrentIndex(idx)
        assert dlg.r_load == expected

    def test_pp_tube_b_defaults_to_matched_none(self, qapp):
        """Negative space: Tube B default = matched (None)."""
        dlg = self._dlg()
        assert dlg.pp_tube_b_sid is None
        assert dlg.pp_tube_a_sid == 1            # first sid by default
        dlg.pp_tube_b_combo.setCurrentIndex(1)   # the other one
        assert dlg.pp_tube_b_sid == 2

    def test_a_tube_makes_no_pair_with_itself(self, qapp):
        """The source is not among the second tubes; made the source, the
        one chosen leaves the matched pair."""
        dlg = self._dlg()
        combo = dlg.pp_tube_b_combo

        def offered():
            return [combo.itemData(i) for i in range(combo.count())]

        assert offered() == [None, 2]
        combo.setCurrentIndex(1)
        dlg.pp_tube_a_combo.setCurrentIndex(1)   # tube B is the source now
        assert dlg.pp_tube_a_sid == 2
        assert offered() == [None, 1]
        assert dlg.pp_tube_b_sid is None

    def test_it_starts_on_the_second_tube_of_the_panel(self, qapp):
        from app.export_manager import SpiceExportDialog
        three = {**_TWO_SERIES, 3: "third"}
        assert SpiceExportDialog(
            series_labels=three, source_sid=2, tube_b_sid=3).pp_tube_b_sid == 3
        # (no such pair on the panel; a second tube that is the source)
        for tube_b in (None, 2):
            assert SpiceExportDialog(
                series_labels=three, source_sid=2,
                tube_b_sid=tube_b).pp_tube_b_sid is None

    def test_single_series_hides_source_row(self, qapp):
        """has_series boundary: >1 -> visible, 1 -> hidden."""
        dlg_multi = self._dlg(_TWO_SERIES)
        assert all(not w.isHidden() for w in dlg_multi._source_widgets)
        dlg_single = self._dlg({1: "only"})
        assert all(w.isHidden() for w in dlg_single._source_widgets)

    def test_model_type_falls_back_when_nothing_checked(self, qapp):
        """The defensive fallback branch, unreachable through the UI.

        Radio auto-exclusion keeps one button checked, so this return is
        never taken in normal use -- and an edit that changed it to a
        different model type would ship silently.
        """
        dlg = self._dlg()
        for rb in dlg._model_radios:
            rb.setAutoExclusive(False)
            rb.setChecked(False)
        assert dlg.model_type == MODEL_TYPE_KOREN


# ===================================================================
#  ModelDialog._get_topology -- fit topology, all three branches
# ===================================================================

class _StopFit(Exception):
    """Sentinel: abort _on_accept once the topology has been captured."""


class TestModelDialogTopology:
    """Both halves of the dedup: the resolver AND its call site.

    ``triode_connected`` must reach the fitter as itself (it routes to the
    triode fitter, unlike a true pentode), so each branch is pinned; the
    spy then proves the fit path consumes the resolver's answer instead of
    deciding for itself again -- the exact shape this dedup removed.
    """

    _POINTS = [{"ua": 100.0, "ug1": -2.0, "ia": 5.0, "ug2": 100.0, "ig2": 0.5},
               {"ua": 200.0, "ug1": -2.0, "ia": 12.0, "ug2": 200.0, "ig2": 1.1}]

    def test_the_reference_models_open_on_the_tube_of_the_plots(self, qapp):
        """They opened on the first of the alphabet, a 12AX7."""
        from app.model_dialog import ModelDialog
        from lm19.tube_model_base import list_all_tubes
        dlg = ModelDialog(tube="EL84")
        types, offered = dlg.model_type_combo, dlg.tube_combo

        def each_opens_on(tube):
            """... where it has a model of it, whatever stood there before."""
            having = 0
            for turn in range(types.count()):
                types.setCurrentIndex(turn)
                known = tube in list_all_tubes(types.currentData())
                assert offered.currentText() == tube if known else offered.currentIndex() == 0, types.currentText()
                having += known
            assert having >= 2
        each_opens_on("EL84")
        offered.setCurrentText("EL34")              # (the user takes another)
        each_opens_on("EL34")

    @pytest.mark.parametrize("card, model", [
        ("ECC83", "12AX7"), ("ECC88", "6DJ8"), ("6L6G", "6L6"), ("ECL82T", "ECL82_triode"), ("6N2P", "12AX7"),
        ("EL84", "EL84"), ("300B", "300B"), ("a tube nobody knows", None)])
    def test_by_whatever_name_its_model_goes(self, qapp, card, model):
        """The cards call a tube as it is written on it, the models as their
        sources do: for 18 cards the list stood on the first of the alphabet."""
        from app.model_dialog import ModelDialog
        dlg = ModelDialog(tube=card)
        dlg.model_type_combo.setCurrentIndex(dlg.model_type_combo.findData(MODEL_TYPE_KOREN))
        assert dlg.tube_combo.currentText() == (model or dlg.tube_combo.itemText(0))

    def _dlg(self, *, is_triode: bool, track: bool):
        from app.model_dialog import ModelDialog
        return ModelDialog(points=list(self._POINTS), is_triode=is_triode,
                           scan_settings={"ug2_track_ua": track})

    @pytest.mark.parametrize("is_triode,track,expected", [
        (True, False, TOPOLOGY_TRIODE),
        (True, True, TOPOLOGY_TRIODE),        # true triode outranks track
        (False, True, TOPOLOGY_TRIODE_CONNECTED),
        (False, False, TOPOLOGY_PENTODE),
    ])
    def test_resolver_branches(self, qapp, is_triode, track, expected):
        dlg = self._dlg(is_triode=is_triode, track=track)
        assert dlg._get_topology() == expected

    @pytest.mark.parametrize("is_triode,track,expected", [
        (False, True, TOPOLOGY_TRIODE_CONNECTED),
        (False, False, TOPOLOGY_PENTODE),
        (True, False, TOPOLOGY_TRIODE),
    ])
    def test_fit_path_passes_resolved_topology(self, qapp, monkeypatch,
                                               is_triode, track, expected):
        """Call-site spy on the first consumer of the resolved topology.

        A unit pin on the resolver does not prove the caller uses it: the
        scenarios differ (a pentode and a triode-connected scan resolve to
        different values), so a hardcoded argument here fails.
        """
        import app.model_dialog as md
        dlg = self._dlg(is_triode=is_triode, track=track)
        seen = {}

        def spy(points, **kwargs):
            seen["topology"] = kwargs.get("topology")
            raise _StopFit

        monkeypatch.setattr(md, "detect_dead_data", spy)
        with pytest.raises(_StopFit):
            dlg._on_accept()
        assert seen["topology"] == expected

    def test_a_range_the_other_way_round_is_that_range(self, qapp):
        """0 V to -12 V was a grid of no point: the window closed, and nothing
        was drawn."""
        dlg = self._dlg(is_triode=True, track=False)
        for field, value in zip((*dlg._ua, *dlg._ug1), (300.0, 0.0, 10.0, 0.0, -12.0, 1.0)):
            field.setValue(value)
        grid = dlg._build_grid()
        assert (grid.ua, grid.ug1) == ((0.0, 300.0, 10.0), (-12.0, 0.0, 1.0))

    @pytest.mark.parametrize("answer, fitted_to", [("Yes", ["clean"]), ("No", ["clean", "dead"]), ("Cancel", None)])
    def test_a_fit_is_made_to_the_points_the_user_lets_it_have(
            self, qapp, monkeypatch, answer: str, fitted_to) -> None:
        """Those a protection has left dead are asked about; the fit can be
        given up over them."""
        import app.model_dialog as md
        from lm19.quality import DeadDataReport
        dlg, handed = self._dlg(is_triode=True, track=False), []
        dlg._points = ["clean", "dead"]
        monkeypatch.setattr(md, "detect_dead_data", lambda points, **_k: DeadDataReport(
            len(points), 1, dead_ug2_levels=[250.0]))
        monkeypatch.setattr(md, "clean_dead_points", lambda points, report: points[:1])
        monkeypatch.setattr(md.QMessageBox, "warning", lambda *_a: getattr(md.QMessageBox.StandardButton, answer))

        def fit(points, _topology):
            handed.append(points)
            raise ValueError("no more is asked here")

        kind = dlg.model_type_combo.currentData()
        monkeypatch.setitem(md.MODEL_REGISTRY, kind, replace(md.MODEL_REGISTRY[kind], fitter=fit))
        dlg._on_accept()
        wait_for(lambda: dlg._fit_worker is None)
        assert handed == ([] if fitted_to is None else [fitted_to])
        assert dlg.results_multi() == []


# ═══════════════════════════════════════════════════════════════════
#  CsvOptionsDialog — format/separator/computed/multi
# ═══════════════════════════════════════════════════════════════════

class TestCsvOptionsDialog:

    def _dlg(self, multi=False):
        from app.export_manager import CsvOptionsDialog
        return CsvOptionsDialog(multi=multi)

    def test_defaults(self, qapp):
        dlg = self._dlg()
        assert dlg.is_matrix is False
        assert dlg.separator == ";"
        assert dlg.include_computed is True
        assert dlg.separate_files is False
        assert dlg.matrix_param_combo.isHidden()
        assert dlg.cb_computed.isEnabled()

    @pytest.mark.parametrize("radio,expected", [
        ("rb_comma", ","), ("rb_tab", "\t"), ("rb_semi", ";"),
    ])
    def test_separator_twins(self, qapp, radio, expected):
        dlg = self._dlg()
        getattr(dlg, radio).setChecked(True)
        assert dlg.separator == expected

    def test_matrix_toggle_both_directions(self, qapp):
        """Matrix: parameter widgets visible, computed disabled; and
        restored on the way back (both ends)."""
        dlg = self._dlg()
        dlg.rb_matrix.setChecked(True)
        assert dlg.is_matrix is True
        assert not dlg.matrix_param_combo.isHidden()
        assert not dlg.cb_computed.isEnabled()
        dlg.rb_flat.setChecked(True)
        assert dlg.is_matrix is False
        assert dlg.matrix_param_combo.isHidden()
        assert dlg.cb_computed.isEnabled()

    def test_matrix_parameter_follows_combo(self, qapp):
        dlg = self._dlg()
        for at, quantity in enumerate(MATRIX_QUANTITIES):
            dlg.matrix_param_combo.setCurrentIndex(at)
            assert dlg.matrix_parameter == quantity
        assert dlg.matrix_param_combo.count() == len(MATRIX_QUANTITIES)

    def test_multi_mode_separate_files(self, qapp):
        dlg = self._dlg(multi=True)
        assert dlg.separate_files is False       # single file by default
        dlg.rb_separate.setChecked(True)
        assert dlg.separate_files is True

    def test_single_mode_has_no_multi_radios(self, qapp):
        """Negative space: without multi no radios and no crash."""
        dlg = self._dlg(multi=False)
        assert dlg.rb_separate is None
        assert dlg.separate_files is False


# ═══════════════════════════════════════════════════════════════════
#  UtdExportDialog — matrix orientation
# ═══════════════════════════════════════════════════════════════════

class TestUtdExportDialog:

    def _dlg(self):
        from app.export_manager import UtdExportDialog
        # 13 != 5 — a row/column swap is distinguishable.
        return UtdExportDialog(n_ua=13, n_ug1=5)

    def test_default_output_matrix_info(self, qapp):
        dlg = self._dlg()
        assert dlg.fmt == UTD_OUTPUT
        info = dlg.matrix_info.text()
        assert "13" in info and "5" in info
        assert "Va" in info
        assert info.index("13") < info.index("5")   # rows=Ua first

    def test_transfer_swaps_rows_cols(self, qapp):
        dlg = self._dlg()
        dlg.rb_transfer.setChecked(True)
        assert dlg.fmt == "transfer"
        info = dlg.matrix_info.text()
        assert "Vg" in info
        assert info.index("5") < info.index("13")   # rows=Ug1 first


# ═══════════════════════════════════════════════════════════════════
#  ImportMetaDialog — import metadata
# ═══════════════════════════════════════════════════════════════════

class TestImportMetaDialog:

    def _dlg(self, defaults=None, count=42, connection=None):
        from app.import_dialog import ImportMetaDialog
        return ImportMetaDialog(defaults=defaults, point_count=count, screen=OfTheScreen(connection))

    def test_defaults_flow_into_fields(self, qapp):
        dlg = self._dlg(defaults={
            "tube_type": "6P1P", "lamp_id": "L-07", "name": "run3",
            "description": "  padded  ", "vs": 215.0, "vh": 6.3,
        }, connection=TOPOLOGY_PENTODE)
        assert dlg.tube_type == "6P1P"
        assert dlg.lamp_id == "L-07"
        assert dlg.name == "run3"
        assert dlg.description == "padded"        # strip
        assert dlg.ug2_mode == TOPOLOGY_PENTODE
        assert dlg.ug2 == 215.0
        assert dlg.uh == 6.3

    def test_a_field_left_empty_has_the_label_of_the_file(self, qapp):
        dlg = self._dlg(defaults={"lamp_id": "curves_7", "name": "curves_7"})
        for field in (dlg.tube_type_edit, dlg.lamp_id_edit, dlg.name_edit):
            field.setText("  ")
        assert (dlg.tube_type, dlg.lamp_id, dlg.name) == (NAMELESS_TUBE, "curves_7", "curves_7")

    @pytest.mark.parametrize("mode", [TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED,
                                      TOPOLOGY_PENTODE])
    def test_all_modes_selectable(self, qapp, mode):
        assert self._dlg(connection=mode).ug2_mode == mode
        dlg = self._dlg()
        dlg.topology_combo.setCurrentIndex(dlg.topology_combo.findData(mode))
        assert dlg.ug2_mode == mode

    def test_only_a_pentode_has_a_screen_voltage_to_give(self, qapp):
        """The field took a voltage for a triode, and it went nowhere."""
        dlg = self._dlg(defaults={"vs": 215.0})
        for mode, enabled in ((TOPOLOGY_TRIODE, False), (TOPOLOGY_PENTODE, True),
                              (TOPOLOGY_TRIODE_CONNECTED, False)):
            dlg.topology_combo.setCurrentIndex(dlg.topology_combo.findData(mode))
            assert dlg.ug2_spin.isEnabled() is enabled
            assert dlg.ug2 == (215.0 if enabled else 0.0)


# ═══════════════════════════════════════════════════════════════════
#  CsvImportDialog — separator + column mapping
# ═══════════════════════════════════════════════════════════════════

_CSV_TEXT = "Ua;Ug1;Ia;banana\n100;-2;10.5;x\n150;-2;15.1;y\n"


class TestCsvImportDialog:

    def _dlg(self, text=_CSV_TEXT):
        from app.import_dialog import CsvImportDialog
        return CsvImportDialog(text=text)

    def test_auto_separator_detects_semicolon(self, qapp):
        dlg = self._dlg()
        assert dlg.rb_auto.isChecked()
        assert dlg.separator == ";"

    @pytest.mark.parametrize("radio,expected", [
        ("rb_semi", ";"), ("rb_comma", ","), ("rb_tab", "\t"),
    ])
    def test_manual_separator_twins(self, qapp, radio, expected):
        dlg = self._dlg()
        getattr(dlg, radio).setChecked(True)
        assert dlg.separator == expected

    def test_auto_mapping_detects_known_and_skips_unknown(self, qapp):
        """A banana column (negative space) stays out of the mapping;
        known headers are detected by position."""
        dlg = self._dlg()
        mapping = dlg.column_mapping
        assert mapping[0] == "ua"
        assert mapping[1] == "ug1"
        assert mapping[2] == "ia"
        assert 3 not in mapping

    def test_manual_remap_overrides(self, qapp):
        dlg = self._dlg()
        combo = dlg._mapping_combos[3]
        idx = combo.findData("ug2")
        assert idx >= 0
        combo.setCurrentIndex(idx)
        assert dlg.column_mapping[3] == "ug2"

    def test_separator_switch_reparses_preview(self, qapp):
        """Switch call site: changing the radio must re-parse (the
        column count changes)."""
        text = "a,b,c\n1,2,3\n"
        dlg = self._dlg(text=text)
        dlg.rb_semi.setChecked(True)
        assert dlg.preview_table.columnCount() == 1   # 'a,b,c' whole
        dlg.rb_comma.setChecked(True)
        assert dlg.preview_table.columnCount() == 3
        assert len(dlg._mapping_combos) == 3

    @pytest.mark.parametrize("text, marked", [
        ("Ua;Ug1;Ia\n100;-5;10\n", [True, False]), ("100;-5;10\n200;-5;20\n", [False, False])],
        ids=["with headings", "without"])
    def test_the_row_that_names_the_columns_is_marked(self, qapp, text: str, marked: List[bool]) -> None:
        from app.ui_theme import IMPORT_PREVIEW_HEADER_BG
        table = self._dlg(text=text).preview_table
        assert [table.item(row, 0).background().color() == IMPORT_PREVIEW_HEADER_BG
                for row in range(table.rowCount())] == marked

    def test_comment_lines_skipped_in_preview(self, qapp):
        text = "# comment line\nUa;Ia\n100;10\n"
        dlg = self._dlg(text=text)
        assert dlg.preview_table.item(0, 0).text() == "Ua"
        assert dlg.preview_table.item(0, 1).text() == "Ia"


# ═══════════════════════════════════════════════════════════════════
#  health_plan — the plan by itself
# ═══════════════════════════════════════════════════════════════════

class TestHealthPlanBox:

    def test_ug2_mode_is_another_plan(self, qapp):
        """Call site vs function: toggling the track radio must reach
        the Health tab (planned-steps preview)."""
        from tests._health_panel import plan_box
        plan = plan_box()
        fired: list = []
        plan.changed.connect(lambda: fired.append(plan.is_tied))
        plan.ug2_track_radio.setChecked(True)
        assert fired and fired[-1] is True
        plan.ug2_independent_radio.setChecked(True)
        assert fired[-1] is False
