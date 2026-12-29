"""Tests for track_sids propagation across all rendering paths.

Covers:
- _groups_of with non-empty track_sids (mixed overlay)
- RendererContext.at_no_level
- set_ug2_visibility (mock items)
- filter_ug2_slice / filter_ug2_multi with triode_eff for tracking data
- the map of the anode current with tracking data
"""

from typing import Optional, Tuple
from unittest.mock import MagicMock

import pytest

from app.plotting import PlotRenderer
from app.plotting.context import RendererContext
from app.plotting.heat_map import Picture, current_map
from app.plotting.legend import screens_text
from app.plotting.line_plot import SeriesShown
from lm19.plotting.grids import filter_ug2_slice, filter_ug2_multi
from tests._plots import line_renderer, texts_on

pytestmark = pytest.mark.usefixtures("qapp")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pt(ua, ug1, ug2, ia=5.0, series_id=0,
        lamp_type="6P14P", lamp_id="scan"):
    return {
        "ua": ua, "ug1": ug1, "ug2": ug2, "ia": ia,
        "ig2": 0.1, "uh": 6.3, "ih": 0.3,
        "series_id": series_id,
        "lamp_type": lamp_type, "lamp_id": lamp_id,
    }


def _tracking_points(n_ua=5, ug1=-1.0, series_id=0, **kw):
    """Triode-connected pentode: ug2 = ua (tracking)."""
    return [_pt(ua=50 + i * 50, ug1=ug1, ug2=50 + i * 50,
                ia=5.0 + i, series_id=series_id, **kw)
            for i in range(n_ua)]


def _pentode_points(ug2=200.0, n_ua=5, n_ug1=3, series_id=0, **kw):
    pts = []
    for g1 in range(n_ug1):
        ug1 = -1.0 * g1
        for a in range(n_ua):
            ua = 50 + a * 50
            ia = max(0, 10 + ug1 * 2 + ua * 0.05)
            pts.append(_pt(ua=ua, ug1=ug1, ug2=ug2, ia=ia,
                           series_id=series_id, **kw))
    return pts


def _make_renderer(track_sids=()):
    r = line_renderer(ua_cluster_thr=1.0, ug1_cluster_thr=0.3, ug2_cluster_thr=2.0)
    r.track_sids = set(track_sids)
    return r


def _map(r, points, select) -> Tuple[Optional[Picture], str]:
    """The map of the anode current of these points, and what it says of the
    screen they were taken at."""
    subset, details = r._slice_of(points, select, whose="")
    return current_map(subset, r.ctx), details


# ===========================================================================
# at_no_level
# ===========================================================================

class TestIsTriodeEff:

    def test_triode_scan_is_tracking_via_track_sids(self):
        """The normal true-triode path: PlotManager puts sid 0 in."""
        ctx = RendererContext(track_sids={0})
        assert ctx.at_no_level([_pt(100, -1, 0.0)]) is True

    def test_pure_pentode(self):
        ctx = RendererContext()
        assert ctx.at_no_level([_pt(100, -1, 200)]) is False

    def test_all_tracking(self):
        ctx = RendererContext(track_sids={0})
        pts = [_pt(100, -1, 100, series_id=0)]
        assert ctx.at_no_level(pts) is True

    def test_mixed_returns_false(self):
        ctx = RendererContext(track_sids={1})
        pts = [
            _pt(100, -1, 200, series_id=0),
            _pt(100, -1, 100, series_id=1),
        ]
        assert ctx.at_no_level(pts) is False

    def test_empty_points(self):
        ctx = RendererContext(track_sids={0})
        assert ctx.at_no_level([]) is True

    def test_only_tracking_overlay(self):
        ctx = RendererContext(track_sids={1, 2})
        pts = [
            _pt(100, -1, 100, series_id=1),
            _pt(200, -1, 200, series_id=2),
        ]
        assert ctx.at_no_level(pts) is True


# ===========================================================================
# _groups_of with track_sids
# ===========================================================================

class TestEnsure2dCacheTracking:

    def test_overlay_tracking_excluded_from_ug1_ug2(self):
        """Tracking overlay should not be parted by its screen."""
        r = _make_renderer()
        scan = _pentode_points(ug2=200, series_id=0)
        overlay = _tracking_points(series_id=1, lamp_type="EL34", lamp_id="ol")
        groups = r._groups_of(scan + overlay, SeriesShown(following={1}))
        assert groups.beside[1].by_grid_and_screen == {}, \
            "Tracking overlay should have empty by_grid_and_screen"

    def test_overlay_tracking_has_by_ug1(self):
        """Tracking overlay should be parted by its grid."""
        r = _make_renderer()
        scan = _pentode_points(ug2=200, series_id=0)
        overlay = _tracking_points(series_id=1, lamp_type="EL34", lamp_id="ol")
        groups = r._groups_of(scan + overlay, SeriesShown(following={1}))
        per_sid_ug1 = groups.beside[1].by_grid
        assert list(per_sid_ug1) == [-1.0]
        assert [p["ua"] for p in per_sid_ug1[-1.0]] == [50, 100, 150, 200, 250]
        # a tracking series is one curve per Ug1, not split by its screen
        assert groups.beside[1].by_grid_and_screen == {}

    def test_compare_ug2_values_exclude_tracking(self):
        """screens_beside should only contain non-tracking Ug2."""
        r = _make_renderer()
        overlay_pent = _pentode_points(ug2=200, series_id=1,
                                       lamp_type="X", lamp_id="a")
        overlay_track = _tracking_points(series_id=2,
                                         lamp_type="Y", lamp_id="b")
        groups = r._groups_of(overlay_pent + overlay_track, SeriesShown(following={2}))
        # the tracking series would add a level at each of its anode
        # voltages
        assert groups.screens_beside == [200.0]

    def test_no_tracking_normal_grouping(self):
        r = _make_renderer()
        pts = _pentode_points(ug2=200, series_id=0)
        groups = r._groups_of(pts, SeriesShown())
        assert len(groups.scan.screens) == 1
        assert len(groups.scan.by_grid_and_screen) > 0


# ===========================================================================
# the map of the anode current by at_no_level
# ===========================================================================

class TestGridFromPointsTracking:

    def test_all_tracking_returns_grid(self):
        """All tracking → at no level → filter_ug2_slice gets all pts."""
        r = _make_renderer(track_sids={0})
        pts = _tracking_points(n_ua=5)
        for p in pts:
            p["ug1"] = -1.0
        pts2 = _tracking_points(n_ua=5)
        for p in pts2:
            p["ug1"] = -2.0
        grid, details = _map(r, pts + pts2, lambda _: 0.0)
        assert grid is not None
        assert details == ""
        assert len(grid.ua) == 5 and len(grid.ug1) == 2

    def test_pentode_returns_grid_at_ug2(self):
        r = _make_renderer()
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3)
        grid, details = _map(r, pts, lambda _: 200.0)
        assert grid is not None
        assert details == screens_text([200.0])

    def test_mixed_uses_pentode_ug2(self):
        """Mixed tracking+pentode → at levels → uses select_ug2_slice."""
        r = _make_renderer(track_sids={1})
        pent = _pentode_points(ug2=200, series_id=0)
        track = _tracking_points(series_id=1,
                                 lamp_type="X", lamp_id="x")
        grid, details = _map(r, pent + track, lambda _: 200.0)
        assert grid is not None
        assert details == screens_text([200.0])


# ===========================================================================
# filter_ug2_multi with is_triode_eff
# ===========================================================================

class TestFilterUg2MultiTracking:

    def test_triode_eff_returns_single_group(self):
        pts = _tracking_points(n_ua=10)
        groups = filter_ug2_multi(pts, is_triode=True)
        assert len(groups) == 1
        assert 0.0 in groups
        assert len(groups[0.0]) == len(pts)

    def test_tracking_data_as_pentode_creates_many_groups(self):
        """Without triode flag, tracking data creates many tiny groups."""
        pts = _tracking_points(n_ua=10)
        groups = filter_ug2_multi(pts, is_triode=False)
        assert len(groups) >= 5, \
            "Tracking data without triode flag should create many Ug2 groups"


# ===========================================================================
# filter_ug2_slice with triode_eff
# ===========================================================================

class TestFilterUg2SliceTracking:

    def test_triode_returns_all(self):
        pts = _tracking_points(n_ua=10)
        result = filter_ug2_slice(pts, is_triode=True,
                                  select_ug2_slice=lambda _: 0.0)
        assert len(result) == len(pts)


# ===========================================================================
# set_ug2_visibility
# ===========================================================================

class TestSetUg2Visibility:

    def _mock_items(self):
        items = {}
        for ug2 in [100.0, 200.0, 300.0]:
            mock = MagicMock()
            items[ug2] = [mock]
        return items

    def test_show_checked_hide_unchecked(self):
        r = _make_renderer()
        r.on_2d.by_screen = self._mock_items()
        r.on_transfer.by_screen = {}
        r.on_curves.by_screen = {}

        r.set_ug2_visibility([100.0, 300.0], ug2_cluster_thr=2.0)

        r.on_2d.by_screen[100.0][0].setVisible.assert_called_with(True)
        r.on_2d.by_screen[200.0][0].setVisible.assert_called_with(False)
        r.on_2d.by_screen[300.0][0].setVisible.assert_called_with(True)

    def test_empty_checked_hides_all(self):
        r = _make_renderer()
        r.on_2d.by_screen = self._mock_items()
        r.on_transfer.by_screen = {}
        r.on_curves.by_screen = {}

        r.set_ug2_visibility([], ug2_cluster_thr=2.0)

        for items in r.on_2d.by_screen.values():
            items[0].setVisible.assert_called_with(False)

    def test_affects_all_three_stores(self):
        r = _make_renderer()
        r.on_2d.by_screen = {200.0: [MagicMock()]}
        r.on_transfer.by_screen = {200.0: [MagicMock()]}
        r.on_curves.by_screen = {200.0: [MagicMock()]}

        r.set_ug2_visibility([200.0], ug2_cluster_thr=2.0)

        r.on_2d.by_screen[200.0][0].setVisible.assert_called_with(True)
        r.on_transfer.by_screen[200.0][0].setVisible.assert_called_with(True)
        r.on_curves.by_screen[200.0][0].setVisible.assert_called_with(True)

    def test_cluster_threshold_matching(self):
        """Ug2 within threshold of checked value should be visible."""
        r = _make_renderer()
        r.on_2d.by_screen = {201.0: [MagicMock()]}
        r.on_transfer.by_screen = {}
        r.on_curves.by_screen = {}

        r.set_ug2_visibility([200.0], ug2_cluster_thr=2.0)
        r.on_2d.by_screen[201.0][0].setVisible.assert_called_with(True)


# ===========================================================================
# which of the two plots of families is drawn
# ===========================================================================

@pytest.mark.usefixtures("qapp")
class TestTheTwoPlotsOfFamilies:
    """Each is drawn by itself, and keeps its own curves."""

    def test_the_curves_plot(self):
        r = line_renderer()
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_curves(pts, y_param="Ia", x_param="Ua")
        assert r.on_curves.by_series and not r.on_transfer.by_series

    def test_the_transfer_plot(self):
        r = line_renderer()
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_transfer(pts)
        assert r.on_transfer.by_series and not r.on_curves.by_series

    def test_transfer_target_stores_in_ug2_transfer_items(self):
        r = line_renderer()
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_transfer(pts)
        assert list(r.on_transfer.by_screen) == [200.0]
        assert len(r.on_curves.by_screen) == 0

    def test_curves_target_stores_in_ug2_curves_items(self):
        r = line_renderer()
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_curves(pts, y_param="Ia", x_param="Ua")
        assert list(r.on_curves.by_screen) == [200.0]
        assert len(r.on_transfer.by_screen) == 0

    def test_transfer_labels_in_transfer_list(self):
        r = line_renderer()
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_transfer(pts)
        assert len(texts_on(r.transfer_plot)) > 0
        assert len(texts_on(r.curves_plot)) == 0

    def test_none_plots_returns_early(self):
        import pyqtgraph as pg
        r = PlotRenderer(
            plot=pg.PlotWidget(),
            contour_plot=pg.PlotWidget(),
            contour_image=pg.ImageItem(),
            transfer_plot=None,
            curves_plot=None,
        )
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        on_the_2d_plot = r.plot.getPlotItem().listDataItems()
        r.render_curves(pts, y_param="Ia", x_param="Ua")
        assert r.plot.getPlotItem().listDataItems() == on_the_2d_plot
        assert (r.on_curves, r.on_transfer) == (None, None)


# ===========================================================================
# render_curves tracking + pentode mix
# ===========================================================================

@pytest.mark.usefixtures("qapp")
class TestRenderCurvesTrackingMix:
    """Triode-connected + pentode data via track_sids."""

    def test_tracking_series_not_in_ug2_store(self):
        """Tracking series items should NOT be stored in ug2 items."""
        r = line_renderer()
        track = _tracking_points(n_ua=5, ug1=-1.0, series_id=1,
                                 lamp_type="EL34", lamp_id="t")
        r.render_curves(track, y_param="Ia", x_param="Ua", series=SeriesShown(following={1}))
        assert len(r.on_curves.by_screen) == 0

    def test_pentode_series_in_ug2_store(self):
        """Pentode series items SHOULD be stored in ug2 items."""
        r = line_renderer()
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_curves(pts, y_param="Ia", x_param="Ua")
        import pyqtgraph as pg
        # the curves themselves, not only their labels: a curve per Ug1
        curves = [item for item in r.on_curves.by_screen[200.0]
                  if isinstance(item, pg.PlotDataItem)
                  and item.xData is not None and len(item.xData) >= 2]
        assert len(curves) >= 3

    def test_mixed_tracking_and_pentode(self):
        """Mixed data: the one level of the pentode in the store, and none
        of the voltages the screen of the tracking series went through."""
        r = line_renderer()
        pent = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        track = _tracking_points(n_ua=5, series_id=1,
                                 lamp_type="EL34", lamp_id="t")
        r.render_curves(pent + track, y_param="Ia", x_param="Ua", series=SeriesShown(following={1}))
        assert list(r.on_curves.by_screen) == [200.0]


# ===========================================================================
# render_curves load-line conditional
# ===========================================================================

@pytest.mark.usefixtures("qapp")
class TestRenderCurvesLoadLine:
    """Load-line intersections/Q-point drawn for Ia vs Ug1/Ua."""

    @staticmethod
    def _count_diamond_items(plot_widget):
        """Count plot data items that use diamond ('d') symbol."""
        count = 0
        for item in plot_widget.getPlotItem().listDataItems():
            opts = item.opts
            if opts.get("symbol") == "d":
                count += 1
        return count

    def test_load_line_drawn_for_ia_vs_ug1(self):
        r = line_renderer()
        r._load_line_intersections = [
            {"ug1": -1.0, "ua": 200.0, "ia": 10.0},
            {"ug1": -2.0, "ua": 230.0, "ia": 5.0},
            {"ug1": -3.0, "ua": 260.0, "ia": 2.0},
        ]
        r._load_line_analysis = {"ug1_0": -2.0, "ua_0": 230.0, "ia_0": 5.0}
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_curves(pts, y_param="Ia", x_param="Ug1")
        assert self._count_diamond_items(r.curves_plot) >= 1

    def test_load_line_drawn_for_ia_vs_ua(self):
        r = line_renderer()
        r._load_line_intersections = [
            {"ug1": -1.0, "ua": 200.0, "ia": 10.0},
            {"ug1": -2.0, "ua": 230.0, "ia": 5.0},
        ]
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_curves(pts, y_param="Ia", x_param="Ua")
        assert self._count_diamond_items(r.curves_plot) >= 1

    def test_no_load_line_for_gm(self):
        r = line_renderer()
        r._load_line_intersections = [
            {"ug1": -1.0, "ua": 200.0, "ia": 10.0},
            {"ug1": -2.0, "ua": 230.0, "ia": 5.0},
        ]
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_curves(pts, y_param="Gm", x_param="Ug1")
        assert self._count_diamond_items(r.curves_plot) == 0

    def test_load_line_on_transfer_target(self):
        r = line_renderer()
        r._load_line_intersections = [
            {"ug1": -1.0, "ua": 200.0, "ia": 10.0},
            {"ug1": -2.0, "ua": 230.0, "ia": 5.0},
            {"ug1": -3.0, "ua": 260.0, "ia": 2.0},
        ]
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_transfer(pts)
        assert self._count_diamond_items(r.transfer_plot) >= 1
        assert self._count_diamond_items(r.curves_plot) == 0

    def test_no_load_line_when_empty_intersections(self):
        r = line_renderer()
        r._load_line_intersections = []
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_curves(pts, y_param="Ia", x_param="Ug1")
        assert self._count_diamond_items(r.curves_plot) == 0

    def test_no_load_line_when_single_intersection(self):
        """One crossing is marked as a point: there is no chord to draw
        through it (the dotted straight line takes two)."""
        r = line_renderer()
        r._load_line_intersections = [{"ug1": -1.0, "ua": 200.0, "ia": 10.0}]
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_curves(pts, y_param="Ia", x_param="Ug1")
        diamonds = [item for item in r.curves_plot.getPlotItem().listDataItems()
                    if item.opts.get("symbol") == "d"]
        assert len(diamonds) == 1 and len(diamonds[0].xData) == 1
        assert self._count_chords(r.curves_plot) == 0

    def test_two_crossings_have_their_chord(self):
        r = line_renderer()
        r._load_line_intersections = [
            {"ug1": -1.0, "ua": 200.0, "ia": 10.0},
            {"ug1": -2.0, "ua": 230.0, "ia": 5.0},
        ]
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_curves(pts, y_param="Ia", x_param="Ug1")
        assert self._count_chords(r.curves_plot) == 1

    @staticmethod
    def _count_chords(plot_widget):
        """The dotted straight line through the end crossings."""
        from PySide6.QtCore import Qt
        return sum(1 for item in plot_widget.getPlotItem().listDataItems()
                   if hasattr(item.opts.get("pen"), "style")
                   and item.opts["pen"].style() == Qt.PenStyle.DotLine)

    @pytest.mark.parametrize("x_param, at_volts", [("Ug1", -1.6), ("Ua", 218.0)])
    def test_q_point_drawn_with_crosshair(self, x_param, at_volts):
        """The operating point is marked where it stands, between two
        crossings here, with a line through it to either axis."""
        import pyqtgraph as pg
        r = line_renderer()
        r._load_line_intersections = [
            {"ug1": -1.0, "ua": 200.0, "ia": 10.0},
            {"ug1": -2.0, "ua": 230.0, "ia": 5.0},
        ]
        r._load_line_analysis = {"ug1_0": -1.6, "ua_0": 218.0, "ia_0": 7.0}
        pts = _pentode_points(ug2=200, n_ua=5, n_ug1=3, series_id=0)
        r.render_curves(pts, y_param="Ia", x_param=x_param)
        plot = r.curves_plot.getPlotItem()
        assert [(list(item.xData), list(item.yData))
                for item in plot.listDataItems()
                if item.opts.get("symbol") == "x"] == [([at_volts], [7.0])]
        lines = [(item.angle, item.value()) for item in plot.items
                 if isinstance(item, pg.InfiniteLine)]
        assert (90, at_volts) in lines and (0, 7.0) in lines


# ===========================================================================
# Ug2 visibility for the items of the Transfer plot
# ===========================================================================

class TestUg2VisibilityTransferItems:
    """A screen level hidden is hidden on the Transfer plot too."""

    def test_visibility_toggle_on_transfer_store(self):
        r = _make_renderer()
        mock_item_200 = MagicMock()
        mock_item_300 = MagicMock()
        r.on_2d.by_screen = {}
        r.on_transfer.by_screen = {200.0: [mock_item_200], 300.0: [mock_item_300]}
        r.on_curves.by_screen = {}
        r.set_ug2_visibility([200.0], ug2_cluster_thr=2.0)
        mock_item_200.setVisible.assert_called_with(True)
        mock_item_300.setVisible.assert_called_with(False)

    @pytest.mark.usefixtures("qapp")
    def test_transfer_tracking_items_not_toggled(self):
        """The screen of a tracking series goes with its anode: its slices
        are drawn, and no level of the screen filter holds any of them."""
        r = line_renderer()
        track = [_pt(ua=ua, ug1=ug1, ug2=ua, ia=0.6 * (ua / 10 + ug1) ** 1.5)
                 for ua in (50, 100, 150, 200) for ug1 in (-1.0, -2.0, -3.0)]
        r.render_transfer(track, SeriesShown(following={0}))
        assert sorted(r.on_transfer.by_anode) == [50.0, 100.0, 150.0, 200.0]
        assert r.on_transfer.by_screen == {}
