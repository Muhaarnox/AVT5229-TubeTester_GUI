"""Smoke tests for CompareTab table population and matching flow: adding
entries, rendering the table, running curve matching, and clearing match
state. They fail loudly where a change of the tab breaks the column layout of
the table or the wiring of the match row.
"""

import json

import pytest
from PySide6.QtCore import Qt

from app.compare_tab import CompareTab
from app.compare_table import _COL_AN, _COL_GRP, _COL_MODE, _COL_SEL, _COL_SRK, _COL_TS, _HEADERS
from app.compare_dead_data import Cleaned, clean_entries, persist_cleaned_entry
from app.health_columns import short_mode_word
from i18n_setup import t
from lm19.io_utils import write_json
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.tube_matching import (
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
    PAIR_ALGORITHM_GREEDY,
    PAIR_ALGORITHM_OPTIMAL,
)
from PySide6.QtWidgets import QTableWidgetItem

pytestmark = [pytest.mark.smoke_ui]


# ── Module local helpers ──

def _pentode_entry(lamp_id: str, *, ua_max: float = 250.0,
                   ia_at_ua_max: float = 12.0,
                   timestamp: str = "2026-02-25T12:00:00") -> dict:
    """Build a minimal pentode measurement entry for the table."""
    points = []
    for ug1 in (-7.0, -5.0, -3.0):
        for ua in (50.0, 100.0, 150.0, 200.0, ua_max):
            ia = max(0.1, ia_at_ua_max * (ua / ua_max) * (1.0 + (ug1 + 7) / 8))
            points.append({
                "ua": ua, "ug1": ug1, "ug2": 250.0, "ia": ia,
                "ig2": 0.3, "uh": 6.3, "ih": 0.7,
            })
    return {
        "lamp_type": "EL84",
        "lamp_id": lamp_id,
        "name": f"run_{lamp_id}",
        "timestamp": timestamp,
        "points": points,
        "data": {"topology": TOPOLOGY_PENTODE, "scan": {"an": 1}},
    }


def _triode_entry(lamp_id: str) -> dict:
    points = []
    for ug1 in (-3.0, -2.0, -1.0):
        for ua in (50.0, 100.0, 150.0, 200.0, 250.0):
            ia = max(0.05, 1.5 * (ua / 250.0) * (1.0 + (ug1 + 3) / 4))
            points.append({
                "ua": ua, "ug1": ug1, "ug2": 0.0, "ia": ia,
                "ig2": 0.0, "uh": 6.3, "ih": 0.3,
            })
    return {
        "lamp_type": "12AX7",
        "lamp_id": lamp_id,
        "name": f"run_t_{lamp_id}",
        "timestamp": "2026-02-25T13:00:00",
        "points": points,
        "data": {"topology": TOPOLOGY_TRIODE},
    }


# ----------------------------------------------------------------------
# Construction & basic API
# ----------------------------------------------------------------------


class TestTheScreenLevelPanel:
    def test_its_buttons_hold_their_words_in_the_longest_language(self, qapp):
        """"Wszystkie" was cut to "szystl" at the width meant for "All"."""
        from PySide6.QtWidgets import QPushButton
        from app.widget_factory import BUTTON_TEXT_MARGIN_PX
        from i18n_setup import available_locales, locale_override, translator_for
        longest = max(available_locales(), key=lambda loc: len(translator_for(loc)("health.All")))
        with locale_override(longest):
            tab = CompareTab()
        try:
            buttons = tab.curves.levels.findChildren(QPushButton)
            assert len(buttons) == 2
            for button in buttons:
                text = button.fontMetrics().horizontalAdvance(button.text())
                assert button.minimumWidth() >= text + BUTTON_TEXT_MARGIN_PX
            # and the panel holds them both
            assert tab.curves.levels.minimumWidth() >= sum(b.minimumWidth() for b in buttons)
        finally:
            tab.close()


class TestConstruction:

    def test_constructs_with_default_args(self, qapp):
        tab = CompareTab()
        try:
            assert tab.rows.entries == []
            assert tab.table is not None
            assert tab.table.columnCount() == len(_HEADERS)
        finally:
            tab.close()

    def test_match_columns_hidden_initially(self, qapp):
        """Sel/Grp columns must be hidden until matching runs."""
        tab = CompareTab()
        try:
            assert tab.table.isColumnHidden(_COL_SEL)
            assert tab.table.isColumnHidden(_COL_GRP)
        finally:
            tab.close()


# ----------------------------------------------------------------------
# Table population — add_entry / clear / _render_table
# ----------------------------------------------------------------------


class TestTablePopulation:

    def test_add_entry_appends_row(self, qapp):
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("L1"))
            assert len(tab.rows.entries) == 1
            assert tab.table.rowCount() == 1
            tab.add_entry(_pentode_entry("L2"))
            assert tab.table.rowCount() == 2
        finally:
            tab.close()

    def test_render_table_populates_metadata_columns(self, qapp):
        """An, Mode, SRK, Timestamp cells must be filled from entry data."""
        tab = CompareTab()
        try:
            entry = _pentode_entry("L1")
            entry["data"].update(scan={"an": 2}, srk={"s": 11.3, "r": 38.0, "k": 429.4})
            tab.add_entry(entry)
            tab.rows.render()
            assert {column: tab.table.item(0, column).text()
                    for column in (_COL_AN, _COL_MODE, _COL_SRK, _COL_TS)} == {
                _COL_AN: "2", _COL_MODE: short_mode_word(TOPOLOGY_PENTODE),
                _COL_SRK: t("compare.SRK_compact", s="11.30", r="38.00", k="429.40"),
                _COL_TS: "2026-02-25 12:00"}
        finally:
            tab.close()

    def test_render_table_with_mixed_topology(self, qapp):
        """Pentode + triode entries render side-by-side without crash."""
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_triode_entry("T1"))
            tab.rows.render()
            assert tab.table.rowCount() == 2
        finally:
            tab.close()


# ----------------------------------------------------------------------
# Sorting by the Show column (Qt.CheckState ordering)
# ----------------------------------------------------------------------


@pytest.mark.usefixtures("qapp")
class TestSortByShowColumn:

    def test_sort_by_show_does_not_raise(self, qapp):
        """Clicking the Show header must not crash: Qt.CheckState enums are not
        orderable on PySide6, so the sort key has to coerce them to bool."""
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("L1"))
            tab.add_entry(_pentode_entry("L2"))
            tab.rows.render()
            tab.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
            tab.table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
            # Unfixed: compare_entries.sort() raises TypeError comparing CheckState.
            tab.rows.sort_by(0)
            # Ascending → unchecked first, checked last.
            last = tab.table.rowCount() - 1
            assert tab.table.item(last, 0).checkState() == Qt.CheckState.Checked
            assert tab.table.item(0, 0).checkState() == Qt.CheckState.Unchecked
            # Second click → descending toggle → checked first.
            tab.rows.sort_by(0)
            assert tab.table.item(0, 0).checkState() == Qt.CheckState.Checked
        finally:
            tab.close()

    def test_sort_by_an_mixed_types_does_not_crash(self):
        """A file says the anode by its number, by the same as text, or not at
        all — the key must coerce to str so it never compares a number with a
        text (TypeError)."""
        tab = CompareTab()
        try:
            for lamp_id, data in (("L1", {"scan": {"an": 2}}), ("L2", {"conditions": {"an": "1"}}), ("L3", {})):
                entry = _pentode_entry(lamp_id)
                entry["data"] = {"topology": TOPOLOGY_PENTODE, **data}
                tab.add_entry(entry)
            tab.rows.render()
            tab.rows.sort_by(_COL_AN)
            # (the one that says nothing after those that do)
            assert [tab.table.item(row, 2).text() for row in range(3)] == ["L2", "L1", "L3"]
        finally:
            tab.close()


# ----------------------------------------------------------------------
# Show on main plot — signal payload
# ----------------------------------------------------------------------


class TestShowOnMainPlot:

    def test_emits_with_correct_payload(self, qapp):
        tab = CompareTab(marker_lock_px=10)
        try:
            payloads = []
            tab.show_on_main_plot.connect(
                lambda points, labels, colors, tracks: payloads.append(
                    (points, labels, colors, tracks))
            )
            tab.add_entry(_pentode_entry("L1"))
            tab.table.selectRow(0)
            tab._show_selected_on_main_plot()

            assert len(payloads) == 1
            points, labels, colors, _tracks = payloads[0]
            assert len(points) > 0
            assert all("series_id" in p for p in points)
            assert labels  # at least one entry mapped to a label
        finally:
            tab.close()

    def test_the_points_carry_the_mode_their_run_recorded(self, qapp):
        """Whether the series has a screen is told by that record
        before its readings."""
        from lm19.measurements import get_ug2_mode
        from lm19.plotting.grids import RUN_MODE_KEY, recorded_mode_of

        tab = CompareTab(marker_lock_px=10)
        try:
            payloads = []
            tab.show_on_main_plot.connect(
                lambda points, *_rest: payloads.append(points))
            entry = _pentode_entry("L1")
            tab.add_entry(entry)
            tab.table.selectRow(0)
            tab._show_selected_on_main_plot()
            (points,) = payloads
            recorded = get_ug2_mode(entry)
            assert recorded
            assert all(p[RUN_MODE_KEY] == recorded for p in points)
            assert recorded_mode_of(points) == recorded
        finally:
            tab.close()


# ----------------------------------------------------------------------
# Curve matching flow
# ----------------------------------------------------------------------


class TestCurveMatchingFlow:

    def _populate_two_pentodes(self, tab) -> None:
        tab.add_entry(_pentode_entry("L1", ia_at_ua_max=12.0))
        tab.add_entry(_pentode_entry("L2", ia_at_ua_max=12.5))
        tab.rows.render()

    def test_run_match_with_too_few_entries_does_not_crash(self, qapp,
                                                            monkeypatch):
        """1 entry → message shown, no crash, no match_result set."""
        from app import compare_tab as ct

        msgs = []
        monkeypatch.setattr(
            ct.QMessageBox, "information",
            lambda *a, **kw: msgs.append(a[2] if len(a) > 2 else None),
        )
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("L1"))
            tab.rows.render()
            tab.matching.run(source="all")
            assert tab.matching.result is None
            assert msgs == [t("compare.match_No_data", count=1, lamps=1)]
        finally:
            tab.close()

    def test_run_match_pair_populates_state(self, qapp):
        tab = CompareTab()
        try:
            self._populate_two_pentodes(tab)
            tab.matching.run(source="all")
            assert tab.matching.result is not None
            assert tab.matching.result.mode == MATCH_MODE_GROUPS
            # Sel/Grp columns become visible
            assert not tab.table.isColumnHidden(_COL_SEL)
            assert not tab.table.isColumnHidden(_COL_GRP)
            # Each entry has a group assignment
            assert [mark.group for mark in tab.rows._marks.rows.values()] == [1, 1]

        finally:
            tab.close()

    def test_apply_curve_match_to_table_writes_grp_cells(self, qapp):
        tab = CompareTab()
        try:
            self._populate_two_pentodes(tab)
            tab.matching.run(source="all")
            # Both rows must have a non-empty Grp cell
            grp_items = [tab.table.item(r, _COL_GRP)
                         for r in range(tab.table.rowCount())]
            assert all(item is not None for item in grp_items)
            grp_texts = [item.text() for item in grp_items]
            assert all(grp_texts)

        finally:
            tab.close()

    def test_clear_match_resets_state_and_hides_columns(self, qapp):
        tab = CompareTab()
        try:
            self._populate_two_pentodes(tab)
            tab.matching.run(source="all")
            assert tab.matching.result is not None
            tab.matching.clear()
            assert tab.matching.result is None
            assert tab.rows._marks is None
            assert tab.table.isColumnHidden(_COL_SEL)
            assert tab.table.isColumnHidden(_COL_GRP)
        finally:
            tab.close()


# ----------------------------------------------------------------------
# Mode filter — "pentode" should drop triode entries before matching
# ----------------------------------------------------------------------


class TestMatchModeFilter:

    def test_pentode_filter_excludes_triodes(self, qapp):
        """Mode filter set to 'pentode' must skip triode entries."""
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.add_entry(_triode_entry("T1"))
            tab.rows.render()

            # Force mode filter to "pentode"
            for i in range(tab.matching.mode_combo.count()):
                if tab.matching.mode_combo.itemData(i) == TOPOLOGY_PENTODE:
                    tab.matching.mode_combo.setCurrentIndex(i)
                    break
            tab.matching.run(source="all")
            assert tab.matching.result is not None
            # match_entries holds the input slice; no triode in it
            for e in tab.matching.entries:
                assert e.get("data", {}).get("topology") != TOPOLOGY_TRIODE
        finally:
            tab.close()

    def test_triode_filter_excludes_pentodes(self, qapp, monkeypatch):
        """Mode filter set to 'triode' with only one triode → no-data warning."""
        from app import compare_tab as ct
        warnings_seen = []
        monkeypatch.setattr(
            ct.QMessageBox, "information",
            lambda *a, **kw: warnings_seen.append(True),
        )
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.add_entry(_triode_entry("T1"))
            tab.rows.render()

            for i in range(tab.matching.mode_combo.count()):
                if tab.matching.mode_combo.itemData(i) == TOPOLOGY_TRIODE:
                    tab.matching.mode_combo.setCurrentIndex(i)
                    break
            tab.matching.run(source="all")
            # Only 1 triode in set → match_curves rejects (< 2 entries)
            assert tab.matching.result is None
            assert warnings_seen
        finally:
            tab.close()


@pytest.mark.usefixtures("qapp")
class TestMatchAlgorithmDropdown:
    """Pair-matching algorithm dropdown in Compare tab."""

    def test_dropdown_exists_with_two_options(self):
        tab = CompareTab()
        try:
            assert hasattr(tab.matching, "algorithm_combo")
            assert tab.matching.algorithm_combo.count() == 2
        finally:
            tab.close()

    def test_default_is_optimal_backward_compat(self):
        """No-arg CompareTab — the optimal (min-sum) pairing."""
        tab = CompareTab()
        try:
            assert tab.matching.algorithm_combo.currentData() == PAIR_ALGORITHM_OPTIMAL
        finally:
            tab.close()

    def test_constructor_applies_match_algorithm(self):
        tab = CompareTab(match_algorithm=PAIR_ALGORITHM_GREEDY)
        try:
            assert tab.matching.algorithm_combo.currentData() == PAIR_ALGORITHM_GREEDY
        finally:
            tab.close()

    def test_constructor_ignores_unknown_algorithm(self, caplog):
        """A value of the config the list does not offer keeps the default
        of Compare -- not the first item of the list -- and is said."""
        import logging
        with caplog.at_level(logging.WARNING):
            tab = CompareTab(match_algorithm="xyz_nonsense")
        try:
            assert tab.matching.algorithm_combo.currentData() == PAIR_ALGORITHM_OPTIMAL
            assert any("xyz_nonsense" in record.getMessage()
                       for record in caplog.records
                       if record.levelno >= logging.WARNING)
        finally:
            tab.close()

    def test_algorithm_flows_to_match_curves_call(self, monkeypatch):
        """Selected algorithm reaches match_curves() in groups mode."""
        from app import compare_matching
        captured = {}

        def fake_match_curves(*args, **kwargs):
            captured.update(kwargs)
            from lm19.tube_matching import CurveMatchResult
            return CurveMatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=None)

        monkeypatch.setattr(compare_matching, "match_curves", fake_match_curves)
        tab = CompareTab(match_algorithm=PAIR_ALGORITHM_GREEDY)
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.rows.render()
            tab.matching.run(source="all")
            assert captured.get("algorithm") == PAIR_ALGORITHM_GREEDY
        finally:
            tab.close()

    def test_runtime_selection_picked_up_by_next_match(self, monkeypatch):
        """Changing the dropdown after construction applies to subsequent runs."""
        from app import compare_matching
        captured = []

        def fake_match_curves(*args, **kwargs):
            captured.append(kwargs.get("algorithm"))
            from lm19.tube_matching import CurveMatchResult
            return CurveMatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=None)

        monkeypatch.setattr(compare_matching, "match_curves", fake_match_curves)
        tab = CompareTab(match_algorithm=PAIR_ALGORITHM_OPTIMAL)
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.rows.render()
            tab.matching.run(source="all")
            # User switches the dropdown to greedy
            idx = tab.matching.algorithm_combo.findData(PAIR_ALGORITHM_GREEDY)
            tab.matching.algorithm_combo.setCurrentIndex(idx)
            tab.matching.run(source="all")
            assert captured == [PAIR_ALGORITHM_OPTIMAL, PAIR_ALGORITHM_GREEDY]
        finally:
            tab.close()

    def test_similar_mode_does_not_pass_algorithm(self, monkeypatch):
        """Similar mode is a ranking — algorithm has no meaning there.

        Verifies the call site explicitly does NOT pass ``algorithm``,
        so it stays gracefully ignored (uses match_curves' own default).
        """
        from app import compare_matching
        captured = {}

        def fake_match_curves(*args, **kwargs):
            captured.update(kwargs)
            from lm19.tube_matching import CurveMatchResult
            return CurveMatchResult(mode=MATCH_MODE_SIMILAR, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=0)

        monkeypatch.setattr(compare_matching, "match_curves", fake_match_curves)
        # Even though dropdown is set to "greedy", similar-mode call must
        # not forward it.
        tab = CompareTab(match_algorithm=PAIR_ALGORITHM_GREEDY)
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.rows.render()
            tab.matching.find_similar(0)
            assert captured.get("mode") == MATCH_MODE_SIMILAR
            assert "algorithm" not in captured, (
                "Similar mode call must not pass `algorithm` kwarg "
                "(gracefully ignored — verified by absence)"
            )
        finally:
            tab.close()

    def test_appconfig_default_matches_dropdown_option(self):
        """``AppConfig().compare_matching_algorithm`` must be a valid dropdown
        item. Catches regressions where the default drifts out of sync."""
        from lm19.app_config import AppConfig
        tab = CompareTab()
        try:
            default = AppConfig().compare_matching_algorithm
            idx = tab.matching.algorithm_combo.findData(default)
            assert idx >= 0, (
                f"AppConfig default {default!r} is not a Compare dropdown option"
            )
        finally:
            tab.close()


@pytest.mark.usefixtures("qapp")
class TestMatchProgressDialog:
    """``_run_curve_matching`` wraps match_curves with a QProgressDialog
    so the UI stays responsive without a worker thread. These tests pin
    the wiring: callback forwarded, cancel handled, no result update on
    cancel."""

    def test_progress_callback_forwarded(self, monkeypatch):
        """The dialog's progress callback reaches match_curves."""
        from app import compare_matching
        captured = {}

        def fake_match_curves(*args, **kwargs):
            captured["progress"] = kwargs.get("progress")
            from lm19.tube_matching import CurveMatchResult
            # Drive the callback so the dialog gets at least one tick
            if captured["progress"] is not None:
                captured["progress"](0, 2)
                captured["progress"](1, 2)
            return CurveMatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=None)

        monkeypatch.setattr(compare_matching, "match_curves", fake_match_curves)
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.rows.render()
            tab.matching.run(source="all")
            # Callback must be passed (not None) and be callable
            assert captured.get("progress") is not None
            assert callable(captured["progress"])
        finally:
            tab.close()

    def test_cancel_does_not_update_match_result(self, monkeypatch):
        """When the user cancels, ``_match_result`` stays at its old value."""
        from app import compare_matching
        from lm19.tube_matching import MatchCancelled

        def fake_match_curves(*args, **kwargs):
            raise MatchCancelled()

        monkeypatch.setattr(compare_matching, "match_curves", fake_match_curves)
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.rows.render()
            # Pre-set a sentinel so we can detect that _run did NOT overwrite it.
            tab.matching.result = "sentinel"
            tab.matching.run(source="all")
            assert tab.matching.result == "sentinel", (
                "cancel must not overwrite the previous match result"
            )
        finally:
            tab.close()

    def test_match_running_flag_cleared_on_success(self, monkeypatch):
        """After a normal match completion the re-entrancy flag resets."""
        from app import compare_matching
        from lm19.tube_matching import CurveMatchResult

        def fake_match_curves(*args, **kwargs):
            return CurveMatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=None)

        monkeypatch.setattr(compare_matching, "match_curves", fake_match_curves)
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.rows.render()
            tab.matching.run(source="all")
            assert tab.matching._is_running is False
        finally:
            tab.close()

    def test_match_running_flag_cleared_on_cancel(self, monkeypatch):
        """The flag must reset even on cancel (finally clause)."""
        from app import compare_matching
        from lm19.tube_matching import MatchCancelled

        def fake_match_curves(*args, **kwargs):
            raise MatchCancelled()

        monkeypatch.setattr(compare_matching, "match_curves", fake_match_curves)
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.rows.render()
            tab.matching.run(source="all")
            assert tab.matching._is_running is False, (
                "MatchCancelled in finally must still clear the flag"
            )
        finally:
            tab.close()

    def test_reentrant_match_call_returns_immediately(self, monkeypatch):
        """A re-entrant ``_run_curve_matching`` from inside the progress
        callback (simulating a stray Match button click) must no-op."""
        from app import compare_matching
        from lm19.tube_matching import CurveMatchResult

        call_count = [0]
        reentrant_call_observed = [False]

        def fake_match_curves(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                # Simulate the user (or processEvents) re-triggering Match
                # while we're still inside it.
                tab.matching.run("all")
                # If guard works, _run returns silently without calling
                # match_curves again (call_count stays at 1).
                reentrant_call_observed[0] = (call_count[0] == 1)
            return CurveMatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=None)

        monkeypatch.setattr(compare_matching, "match_curves", fake_match_curves)
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.rows.render()
            tab.matching.run(source="all")
            assert reentrant_call_observed[0], (
                "Re-entrant _run_curve_matching call was not blocked"
            )
            assert call_count[0] == 1, (
                f"match_curves called {call_count[0]} times; expected 1"
            )
        finally:
            tab.close()

    def test_progress_bar_format_shows_count_and_percent(self, monkeypatch):
        """Bar must show ``done / total  %`` instead of the Qt default
        percent-only format. We capture the dialog the tab builds and
        inspect its internal QProgressBar."""
        from PySide6.QtWidgets import QProgressBar, QProgressDialog
        from app import compare_matching
        from lm19.tube_matching import CurveMatchResult

        captured_dlg: list = []
        real_dialog_init = QProgressDialog.__init__

        def init_spy(self, *args, **kwargs):
            real_dialog_init(self, *args, **kwargs)
            captured_dlg.append(self)

        monkeypatch.setattr(QProgressDialog, "__init__", init_spy)

        def fake_match_curves(*args, **kwargs):
            return CurveMatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=None)

        monkeypatch.setattr(compare_matching, "match_curves", fake_match_curves)
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.rows.render()
            tab.matching.run(source="all")
            assert captured_dlg, "QProgressDialog was not created"
            dlg = captured_dlg[0]
            bar = dlg.findChild(QProgressBar)
            assert bar is not None
            assert bar.format() == "%v / %m  %p%", (
                f"bar.format()={bar.format()!r} — expected '%v / %m  %p%'"
            )
        finally:
            tab.close()

    def test_clear_during_match_is_no_op(self, monkeypatch):
        """Clear must not race with a match in progress."""
        from app import compare_matching
        from lm19.tube_matching import CurveMatchResult

        cleared_during_match = [False]

        def fake_match_curves(*args, **kwargs):
            # Simulate Clear button click while match is running
            tab.matching.clear()
            # If guard works, _match_result stays alive (Clear was no-op)
            cleared_during_match[0] = (tab.matching.result == "sentinel")
            return CurveMatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=None)

        monkeypatch.setattr(compare_matching, "match_curves", fake_match_curves)
        tab = CompareTab()
        try:
            tab.add_entry(_pentode_entry("P1"))
            tab.add_entry(_pentode_entry("P2"))
            tab.rows.render()
            tab.matching.result = "sentinel"
            tab.matching.run(source="all")
            assert cleared_during_match[0], (
                "Clear during match must be ignored (re-entrancy guard)"
            )
        finally:
            tab.close()


class TestDeadDataPersistVisibility:
    """A cleanup that did not reach the disk (external entry with
    no source path / write failure) must be surfaced — in-memory-only
    cleanups silently revert on the next reload."""

    def test_persist_without_path_returns_false_and_warns(self, qapp, caplog):
        import logging
        entry = {"name": "ext1", "points": [{"ua": 1.0}]}
        with caplog.at_level(logging.WARNING, logger="app.compare_dead_data"):
            ok = persist_cleaned_entry(entry, [])
        assert ok is False
        assert any("not persisted" in r.getMessage()
                   for r in caplog.records),             "pathless entry cleaned without any warning"
        # in-memory update still applied
        assert entry["points"] == []

    # a curve of an EL84 with a dead point at its end
    _RECORD = {"tube_type": "EL84", "lamp_id": "L1", "srk": {"s": 10.4},
               "points": [{"ua": 150.0, "ug1": -8.0, "ia": 36.0},
                          {"ua": 200.0, "ug1": -8.0, "ia": 0.0}]}

    def _entry(self, path):
        data = json.loads(json.dumps(self._RECORD))
        return {"name": "run", "path": str(path), "data": data,
                "points": data["points"]}

    def test_the_cleaned_points_are_written_over_the_old(self, qapp, tmp_path):
        """What else the record holds stays, and the file keeps LF."""
        path = tmp_path / "L1__2026-12-01T10_00_00__run.json"
        write_json(path, self._RECORD)
        kept = [dict(self._RECORD["points"][0])]
        assert persist_cleaned_entry(self._entry(path), kept) is True
        assert json.loads(path.read_bytes()) == dict(self._RECORD, points=kept)
        assert b"\r" not in path.read_bytes()

    def test_a_write_that_fails_is_said(self, qapp, tmp_path, monkeypatch, caplog):
        import logging
        path = tmp_path / "L1__run.json"
        write_json(path, self._RECORD)

        def refuse(where, data):
            raise OSError("the disk is full")

        monkeypatch.setattr("app.compare_dead_data.write_json", refuse)
        with caplog.at_level(logging.WARNING, logger="app.compare_dead_data"):
            assert persist_cleaned_entry(self._entry(path), []) is False
        assert any("the disk is full" in r.getMessage() for r in caplog.records)
        assert json.loads(path.read_bytes()) == self._RECORD

    def test_a_file_that_is_gone_is_said_and_not_made_anew(
            self, qapp, tmp_path, caplog):
        import logging
        gone = tmp_path / "gone.json"
        with caplog.at_level(logging.WARNING, logger="app.compare_dead_data"):
            assert persist_cleaned_entry(self._entry(gone), []) is False
        assert any("gone.json" in r.getMessage() for r in caplog.records)
        assert not gone.exists()

    def test_a_measurement_without_points_has_none_to_lose(self, qapp):
        assert clean_entries(None, [{"name": "empty", "points": []}], 0.3) == Cleaned()


class TestTheCheckedRecordsSavedIntoAFolder:

    @pytest.fixture
    def tab(self, qapp, monkeypatch, tmp_path):
        """Two records in the table, and a folder that is always chosen."""
        made = CompareTab()
        made.rows.entries = [
            {"lamp_type": "EL84", "lamp_id": f"L{n}", "name": "run", "timestamp": f"2026-12-0{n}T10:00:00",
             "points": [], "data": {"lamp_id": f"L{n}", "name": "run", "timestamp": f"2026-12-0{n}T10:00:00"}}
            for n in (1, 2)]
        made.rows.render()
        self.told, self.asked = [], []
        monkeypatch.setattr("app.compare_files.QFileDialog.getExistingDirectory",
                            lambda *_a: self.asked.append(1) or str(tmp_path))
        for kind in ("information", "warning", "critical"):
            monkeypatch.setattr(f"app.compare_tab.QMessageBox.{kind}",
                                lambda _parent, _title, text, _kind=kind: self.told.append((_kind, text)))
        return made

    @staticmethod
    def _check(tab, *rows):
        for row in range(tab.table.rowCount()):
            tab.table.item(row, 0).setCheckState(
                Qt.CheckState.Checked if row in rows else Qt.CheckState.Unchecked)

    def test_with_none_checked_no_folder_is_asked_for(self, tab):
        """It asked for one, and said "0 measurements saved"."""
        self._check(tab)
        tab.files.save_the_ticked()
        assert self.asked == [] and self.told == [("warning", t("compare.Nothing_checked"))]

    def test_they_are_written(self, tab, tmp_path):
        self._check(tab, 1)
        tab.files.save_the_ticked()
        assert [json.loads(path.read_bytes())["lamp_id"] for path in tmp_path.iterdir()] == ["L2"]
        assert self.told == [("information", t("msg.Saved_measurements", count=1))]

    def test_a_folder_that_takes_nothing_is_told(self, tab, monkeypatch):
        def refuse(_path, _data):
            raise OSError("the disk is full")

        monkeypatch.setattr("app.compare_files.write_json", refuse)
        self._check(tab, 0, 1)
        tab.files.save_the_ticked()
        assert self.told == [("critical", "the disk is full")]


class TestThePlotIsDrawnForWhatIsShown:
    """Every cell the program fills drew the plot anew: with fifty rows and two
    curves shown, "Class" changed in the middle of a scan held the window for
    forty seconds, and the emergency stop was not heard."""

    @pytest.fixture
    def drawn(self, monkeypatch, qapp):
        from app.compare_tab import CompareTab
        tab, count = CompareTab(), []
        monkeypatch.setattr(tab, "_draw", lambda: count.append(1))
        tab.table.setRowCount(50)
        return tab, count

    def test_not_for_a_figure(self, drawn):
        from app.compare_table import _COL_SHOW
        tab, count = drawn
        for row in range(50):
            for column in range(tab.table.columnCount()):
                if column != _COL_SHOW:
                    tab.table.setItem(row, column, QTableWidgetItem("1.0"))
        assert count == []

    def test_but_for_a_row_that_is_shown_or_not(self, drawn):
        from app.compare_table import _COL_SHOW
        tab, count = drawn
        box = QTableWidgetItem()
        box.setCheckState(Qt.CheckState.Unchecked)
        tab.table.setItem(7, _COL_SHOW, box)
        count.clear()
        for state in (Qt.CheckState.Checked, Qt.CheckState.Unchecked):
            box.setCheckState(state)
        assert count == [1, 1]
