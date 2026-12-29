"""Tests for Ug2-tracking flag propagation.

Covers:
- SeriesOnThePlots.follows / following
- build_curves_2d with mixed track_sids
- compare_tab series_ug2_track construction logic
"""


import pytest

from lm19.plotting.grouping import build_curves_2d
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from tests._plots import checked, plot_manager


# ---------------------------------------------------------------------------
# Helper: lightweight PlotManager mock (no Qt import needed)
# ---------------------------------------------------------------------------

def _make_plot_manager(is_triode=False, ug2_track_radio_checked=False,
                       series_ug2_track=None):
    """A manager with the box that says the screen follows the anode."""
    return plot_manager({"ug2_track_radio": checked(ug2_track_radio_checked)},
                        is_triode=is_triode, series_ug2_track=series_ug2_track or {})


# ---------------------------------------------------------------------------
# Tests: follows
# ---------------------------------------------------------------------------

class TestIsSidUg2Track:
    """SeriesOnThePlots.follows: per-series track flag resolution."""

    def test_sid0_no_radio_widget_returns_false(self):
        pm = _make_plot_manager()
        pm.w = {}
        assert pm.series.follows(0) is False

# ---------------------------------------------------------------------------
# Tests: the recorded scan flag outranks the scan-setup widgets
# ---------------------------------------------------------------------------

class TestScanTrackFlagRecorded:
    """sid 0 grouping follows the data on the plot, not the next run.

    The scan-setup radio and the lamp selector describe the run being
    ARMED; the plotted curves were measured in whatever mode was active
    when they were taken.  Re-arming the other mode must not regroup
    them (a triode-connected scan regrouped by (Ug1, Ug2) has one point
    per group and renders as loose symbols instead of curves).
    """

    def test_recorded_track_outranks_unchecked_radio(self):
        pm = _make_plot_manager(ug2_track_radio_checked=False,
                                series_ug2_track={0: True})
        assert pm.series.follows(0) is True

    def test_recorded_pentode_outranks_checked_radio(self):
        pm = _make_plot_manager(ug2_track_radio_checked=True,
                                series_ug2_track={0: False})
        assert pm.series.follows(0) is False

    def test_recorded_pentode_outranks_triode_lamp_selection(self):
        """Selecting a triode lamp after a pentode scan must not regroup it."""
        pm = _make_plot_manager(is_triode=True, series_ug2_track={0: False})
        assert pm.series.follows(0) is False

    def test_get_track_sids_uses_recorded_flag(self):
        """The recorded flag reaches ``following``, not just the predicate."""
        pm = _make_plot_manager(ug2_track_radio_checked=False,
                                series_ug2_track={0: True})
        pts = [{"series_id": 0, "ua": 100, "ug2": 100}]
        assert pm.series.following(pts) == {0}

    def test_set_scan_ug2_track_records_and_invalidates(self):
        pm = _make_plot_manager(ug2_track_radio_checked=False)
        pm.set_scan_ug2_track(True)
        assert pm.series_ug2_track[0] is True
        assert pm.series.follows(0) is True
        pm.renderer.invalidate_cache.assert_called_once()

    def test_set_scan_ug2_track_stores_bool_not_truthy(self):
        """A falsy record must stay distinguishable from "no record"."""
        pm = _make_plot_manager(ug2_track_radio_checked=True)
        pm.set_scan_ug2_track(0)
        assert pm.series_ug2_track[0] is False
        assert pm.series.follows(0) is False

    def test_set_scan_ug2_track_leaves_overlays_alone(self):
        pm = _make_plot_manager(series_ug2_track={1: True, 2: False})
        pm.set_scan_ug2_track(False)
        assert pm.series_ug2_track == {0: False, 1: True, 2: False}


# ---------------------------------------------------------------------------
# Tests: following
# ---------------------------------------------------------------------------

class TestGetTrackSids:
    """SeriesOnThePlots.following: the series among the points whose
    screen follows the anode (or that have none)."""

    @pytest.mark.parametrize("shown, sids, tied", [
        (dict(is_triode=False, ug2_track_radio_checked=False), [0], set()),
        (dict(is_triode=True), [0], {0}),
        (dict(is_triode=False, ug2_track_radio_checked=True,
              series_ug2_track={1: False, 2: True}), [0, 1, 2], {0, 2}),
        (dict(series_ug2_track={1: True, 2: False, 3: True}), [1, 2, 3], {1, 3}),
        (dict(is_triode=True), [None], {0}),
        (dict(), [], set()),
    ], ids=["a pentode", "a triode", "a scan and two of Compare",
            "three of Compare", "points without a series", "no points"])
    def test_the_series_among_the_points(self, shown, sids, tied):
        points = [{"ua": 100} if sid is None else {"ua": 100, "series_id": sid}
                  for sid in sids]
        assert _make_plot_manager(**shown).series.following(points) == tied


# ---------------------------------------------------------------------------
# Tests: build_curves_2d with mixed track_sids
# ---------------------------------------------------------------------------

class TestBuildCurves2dMixed:
    """build_curves_2d: mixed pentode + triode-connected series."""

    def test_mixed_pentode_and_track(self):
        """Pentode series groups by Ug2; track series collapses Ug2."""
        pentode_pts = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 200, "series_id": 1},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 200, "series_id": 1},
            {"ua": 100, "ia": 4.0, "ug1": -1.0, "ug2": 250, "series_id": 1},
            {"ua": 200, "ia": 8.0, "ug1": -1.0, "ug2": 250, "series_id": 1},
        ]
        track_pts = [
            {"ua": 100, "ia": 6.0, "ug1": -1.0, "ug2": 100, "series_id": 2},
            {"ua": 200, "ia": 11.0, "ug1": -1.0, "ug2": 200, "series_id": 2},
        ]
        all_pts = pentode_pts + track_pts
        curves = build_curves_2d(all_pts, track_sids={2})

        sid1_curves = [c for c in curves if any(
            p.get("series_id") == 1
            for p in pentode_pts
            if abs(p["ug1"] - float(c.extra["Ug1"][0])) < 0.01
        )]
        sid2_curves = [c for c in curves if len(c.x) == 2 and
                       abs(float(c.extra["Ug2"][0]) - 100) < 1 or
                       abs(float(c.extra["Ug2"][1]) - 200) < 1]

        pentode_count = sum(1 for c in curves
                            if len(c.x) == 2 and
                            abs(float(c.extra["Ug2"][0]) - float(c.extra["Ug2"][1])) < 1)
        track_count = sum(1 for c in curves
                          if len(c.x) == 2 and
                          abs(float(c.extra["Ug2"][0]) - float(c.extra["Ug2"][1])) > 1)
        assert pentode_count == 2, "Pentode series should have 2 curves (Ug2=200, Ug2=250)"
        assert track_count == 1, "Track series should have 1 curve (Ug2 collapsed)"

    def test_all_tracked(self):
        """When all series are tracked, every series collapses Ug2."""
        pts = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 100, "series_id": 0},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 200, "series_id": 0},
            {"ua": 100, "ia": 6.0, "ug1": -1.0, "ug2": 100, "series_id": 1},
            {"ua": 200, "ia": 11.0, "ug1": -1.0, "ug2": 200, "series_id": 1},
        ]
        curves = build_curves_2d(pts, track_sids={0, 1})
        assert len(curves) == 2, "Each series gets one curve (Ug1=-1, Ug2 collapsed)"

    def test_no_tracked(self):
        """Without tracking, all Ug2 values create separate groups."""
        pts = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 200, "series_id": 0},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 200, "series_id": 0},
            {"ua": 100, "ia": 4.0, "ug1": -1.0, "ug2": 250, "series_id": 0},
            {"ua": 200, "ia": 8.0, "ug1": -1.0, "ug2": 250, "series_id": 0},
        ]
        curves = build_curves_2d(pts)
        assert len(curves) == 2


# ---------------------------------------------------------------------------
# Tests: compare_tab ug2_mode → series_ug2_track mapping
# ---------------------------------------------------------------------------

class TestCompareUg2TrackFlag:
    """Verify ug2_mode → is_track mapping used in compare_tab emit."""

    def test_compare_tells_the_main_plot_which_series_track(self, qapp):
        """The flags Compare sends with the rows it shows: a series
        tracks (one curve per Ug1) where its screen is on the anode or it
        has none -- by the record of each measurement."""
        from app.compare_tab import CompareTab

        def points(ug1, ia_at, screen_at):
            return [{"ua": ua, "ug1": ug1, "ia": ia_at(ua), "ug2": screen_at(ua)}
                    for ua in (100.0, 150.0, 200.0)]

        measurements = (
            # the screen at 250 V of its own: flat above the knee
            ("EL84", "P", {"scan": {"ug2_mode": TOPOLOGY_PENTODE}},
             points(-8.0, lambda ua: 40.0 + 0.02 * ua, lambda ua: 250.0)),
            # the screen on the anode
            ("EL84", "TC", {"scan": {"ug2_track_ua": True}},
             points(-8.0, lambda ua: 0.2 * ua, lambda ua: ua)),
            # no screen
            ("12AX7", "T", {"topology": TOPOLOGY_TRIODE},
             points(-1.0, lambda ua: 0.006 * ua, lambda ua: 0.0)),
        )
        tab = CompareTab()
        try:
            for lamp_type, lamp_id, data, pts in measurements:
                tab.add_entry({"lamp_type": lamp_type, "lamp_id": lamp_id,
                               "name": lamp_id, "timestamp": "2026-07-01T10:00:00",
                               "points": pts, "data": data})
            tab.table.selectAll()
            sent = []
            tab.show_on_main_plot.connect(lambda *args: sent.append(args))
            tab._show_selected_on_main_plot()
        finally:
            tab.close()
        (payload,) = sent
        shown, _labels, _colours, track, _meta = payload
        sid_of = {p["lamp_id"]: p["series_id"] for p in shown}
        assert track == {sid_of["P"]: False, sid_of["TC"]: True,
                         sid_of["T"]: True}
