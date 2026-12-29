"""Compare tab: state survives re-render.

Pins:
- Show checkmarks and user colors survive ANY re-render
  (add entry, sort, extend), not just sorting;
- An sorting reads the same path as the renderer
  (scan.an -> conditions.an), and a file without one sorts first;
- track-curve points stay in the snap marker under an active
  Ug2 filter (curves draw unfiltered — the marker must see them);
- a repeated Match washes the previous result's row fill.
"""

from __future__ import annotations

from typing import Dict, List

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QProgressDialog
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.measurements import measurement_folder
from lm19.tube_matching import MATCH_MODE_SIMILAR


def _entry(lamp_id: str, an=None, track: bool = False,
           n_pts: int = 12) -> Dict:
    """A measurement of this lamp; the day of it is its own."""
    pts: List[Dict] = []
    for i in range(n_pts):
        ua = 50.0 + 20.0 * i
        pts.append({
            "ua": ua, "ug1": -2.0 - (i % 3), "ia": 5.0 + i,
            "ug2": (ua + 20.0) if track else 250.0,
        })
    return {
        "lamp_type": "EL84", "lamp_id": lamp_id, "name": f"run_{lamp_id}",
        "timestamp": f"2026-07-{sum(map(ord, lamp_id)) % 28 + 1:02}T10:00:00",
        "points": pts,
        "data": {"topology": TOPOLOGY_PENTODE,
                 "scan": ({"an": an} if an is not None else {})
                 | ({"ug2_mode": TOPOLOGY_TRIODE_CONNECTED} if track
                    else {"ug2_mode": TOPOLOGY_PENTODE})},
    }


@pytest.fixture()
def tab(qapp):
    from app.compare_tab import CompareTab
    return CompareTab()


# -- Find similar via progress + settings -----------------------------

class TestFindSimilarProgressAndSettings:
    """Find similar must run behind the shared progress+Cancel
    dialog and honor the Match-row Max Δ / Min pts (both were ignored)."""

    def test_find_similar_routes_through_progress_helper(self, tab, monkeypatch):
        seen = {}

        def fake_helper(entries, labels, **kw):
            seen["kw"] = kw
            seen["n"] = len(entries)
            from lm19.tube_matching import CurveMatchResult
            return CurveMatchResult(mode=MATCH_MODE_SIMILAR, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=kw.get("anchor_idx"))
        monkeypatch.setattr(tab.matching, "_match_with_progress", fake_helper)
        for lid in ("L1", "L2", "L3"):
            tab.add_entry(_entry(lid))
        tab.matching.max_delta_spin.setValue(7.5)
        tab.matching.min_overlap_spin.setValue(9)
        tab.matching.find_similar(0)
        assert seen, "find similar must call the progress helper"
        assert seen["kw"]["mode"] == MATCH_MODE_SIMILAR
        assert seen["kw"]["max_delta"] == 7.5
        assert seen["kw"]["min_overlap"] == 9

    def test_helper_forwards_live_progress_callback(self, tab, monkeypatch):
        """The helper hands the progress on to match_curves: the answer is to
        go on until its dialog is cancelled, and to stop from then on."""
        answers = []

        def fake_match_curves(entries, labels, progress=None, **kw):
            dialog, = tab.findChildren(QProgressDialog)
            answers.append((progress(1, 3), dialog.value(), dialog.maximum()))
            dialog.cancel()
            answers.append(progress(2, 3))
            from lm19.tube_matching import CurveMatchResult
            return CurveMatchResult(mode=MATCH_MODE_SIMILAR, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=0)
        monkeypatch.setattr("app.compare_matching.match_curves", fake_match_curves)
        entries = [_entry("L1"), _entry("L2")]
        labels = ["L1", "L2"]
        tab.matching._match_with_progress(entries, labels, mode=MATCH_MODE_SIMILAR,
                                        anchor_idx=0)
        assert answers == [(True, 1, 3), False]

    def test_find_similar_passes_filtered_anchor_idx(self, tab, monkeypatch):
        """Row 2 with a track-mode entry in between makes the filtered index
        (1) differ from the row (2), and from the default (0)."""
        seen = {}

        def fake_helper(entries, labels, **kw):
            seen["kw"] = kw
            from lm19.tube_matching import CurveMatchResult
            return CurveMatchResult(mode=MATCH_MODE_SIMILAR, groups=[], unmatched=[],
                                    pair_info={}, anchor_idx=kw.get("anchor_idx"))
        monkeypatch.setattr(tab.matching, "_match_with_progress", fake_helper)
        tab.add_entry(_entry("L1"))
        tab.add_entry(_entry("L2", track=True))   # different ug2_mode
        tab.add_entry(_entry("L3"))
        tab.matching.find_similar(2)                # L3: filtered idx = 1
        assert seen["kw"].get("anchor_idx") == 1, (
            "anchor must be the index WITHIN the mode-filtered entries")

    def test_find_similar_cancel_is_graceful(self, tab, monkeypatch):
        """A search cancelled from its progress dialog changes nothing: the
        result shown before it stays."""
        monkeypatch.setattr(tab.matching, "_match_with_progress",
                            lambda *a, **k: None)
        for lid in ("L1", "L2"):
            tab.add_entry(_entry(lid))
        before = object()
        tab.matching.result = before
        tab.matching.find_similar(0)
        assert tab.matching.result is before


class TestStateSurvivesRerender:

    def test_check_and_color_survive_add(self, tab):
        from app.compare_table import _COL_COLOR
        tab.add_entry(_entry("L1"))
        tab.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        color_item = tab.table.item(0, _COL_COLOR)
        color_item.setText("#123456")
        # any re-render: adding a second entry
        tab.add_entry(_entry("L2"))
        assert tab.table.item(0, 0).checkState() == Qt.CheckState.Checked
        assert tab.table.item(0, _COL_COLOR).text() == "#123456"
        assert tab.table.item(1, 0).checkState() == Qt.CheckState.Unchecked

    def test_a_colour_picked_stays_with_a_measurement_read_anew(self, tab, monkeypatch):
        """The same colour as another row has, on purpose: "Reload" took it
        for one handed out in turn and changed it."""
        from app import compare_files, compare_table
        stored = [dict(_entry(lamp), path=str(measurement_folder() / "EL84" / f"{lamp}.json")) for lamp in ("A", "B")]
        monkeypatch.setattr(compare_files, "list_measurement_entries", lambda: [dict(entry) for entry in stored])
        tab.files.reload()
        of_the_first = tab.table.item(0, compare_table._COL_COLOR).text()
        monkeypatch.setattr(compare_table.QColorDialog, "getColor", lambda *_a: compare_table.QColor(of_the_first))
        tab.rows._edit_color(1, compare_table._COL_COLOR)
        tab.rows.tick(tab.rows.entries)
        for _ in range(3):
            tab.files.reload()
            assert [shown.color for shown in tab.rows.shown()] == [of_the_first] * 2

    def test_state_follows_entry_through_sort(self, tab):
        tab.add_entry(_entry("B"))
        tab.add_entry(_entry("A"))
        tab.table.item(0, 0).setCheckState(Qt.CheckState.Checked)  # lamp B
        tab.rows.sort_by(2)  # sort by Lamp ID → A first
        ids = [tab.rows.entries[r]["lamp_id"] for r in range(2)]
        assert ids == ["A", "B"]
        checked = {ids[r]: tab.table.item(r, 0).checkState()
                   for r in range(2)}
        assert checked["B"] == Qt.CheckState.Checked
        assert checked["A"] == Qt.CheckState.Unchecked


class TestAnSortMatchesRender:

    def test_sort_order_uses_render_path(self, tab):
        """The key must read scan.an -> conditions.an (like the renderer)
        and order by the DISPLAYED value — a key reading the wrong path
        gives all entries the same key and a stable (original) order."""
        from app.compare_table import _COL_AN
        tab.add_entry(_entry("L1", an=2))              # scan.an
        health = _entry("L2")
        health["data"]["conditions"] = {"an": 1}       # health-style path
        tab.add_entry(health)
        tab.add_entry(_entry("L3"))                    # no an anywhere
        tab.rows.sort_by(_COL_AN)
        order = [tab.rows.entries[r]["lamp_id"] for r in range(3)]
        # ascending, and what has no value after every value
        assert order == ["L2", "L1", "L3"], order
        # and the cells mirror the same path
        texts = [tab.table.item(r, _COL_AN).text() for r in range(3)]
        assert texts == ["1", "2", ""]


class TestMarkerKeepsTrackPoints:

    def test_track_points_survive_ug2_filter(self, tab):
        tab.add_entry(_entry("SW", track=False))   # sweep 250 V
        tab.add_entry(_entry("TR", track=True))    # track: ug2 = ua + 20
        for row in range(2):
            tab.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
        tab._draw()
        # Ug2-filter panel exists with the sweep's 250 V level; disable it
        assert tab.curves.levels.checked, "ug2 panel must have levels"
        for k in list(tab.curves.levels.checked):
            tab.curves.levels.checked[k] = False
        tab._draw()
        kinds = {p.get("lamp_id") for p in tab.curves.points}
        assert "TR" in kinds, \
            "track-curve points must survive the Ug2 filter (drawn unfiltered)"
        assert "SW" not in kinds, \
            "sweep points at the disabled level must be filtered"


class TestMatchWashesStaleFill:

    def test_regrouped_row_loses_old_background(self, tab, qapp):
        from app.compare_table import _COL_GRP, MatchMarks, RowMark
        from lm19.quality import AMP_CLASS_AB
        tab.add_entry(_entry("L1"))
        tab.add_entry(_entry("L2"))
        e1, e2 = tab.rows.entries

        # first match: both in group 1
        one = RowMark(group=1, delta=1.0, points=30)
        tab.rows.show_the_match(MatchMarks(
            rows={id(e1): one, id(e2): one}, group_names=[("1 (L1, L2)", 1)], is_ranking=False, amp_class=AMP_CLASS_AB))
        bg_before = tab.table.item(0, 2).background().color().name()
        assert tab.table.item(0, _COL_GRP).data(Qt.ItemDataRole.ForegroundRole) is not None

        # second match: NOTHING matched, nothing is even flagged unmatched —
        # fills must wash off
        tab.rows.show_the_match(MatchMarks(rows={}, group_names=[], is_ranking=False, amp_class=AMP_CLASS_AB))
        item = tab.table.item(0, 2)
        assert item.background().color().name() != bg_before or \
            item.background().style() == Qt.BrushStyle.NoBrush, \
            "stale group fill must be washed on re-match"
        assert tab.table.item(0, _COL_GRP).text() == ""
        assert tab.table.item(0, _COL_GRP).data(Qt.ItemDataRole.ForegroundRole) is None
