"""Tests for heatmap improvement features:
- HeatmapMarker aux_grids
- draw_qpoint_on_heatmap / draw_swing_range_lines
"""
from __future__ import annotations

import pytest


import numpy as np

pytestmark = pytest.mark.usefixtures("qapp")


# ── HeatmapMarker aux_grids (Qt-dependent, use fixture) ──────────

class TestHeatmapMarkerAux:

    def _make_marker(self):
        from app.heatmap_marker import HeatmapMarker
        import pyqtgraph as pg
        return HeatmapMarker(pg.PlotWidget(), "Z", "unit", ".1f")

    def test_set_aux_grids_clears(self):
        m = self._make_marker()
        m.set_aux_grids([("A", "u", ".1f", np.ones((3, 3)),
                          np.array([0, 1, 2.0]), np.array([0, 1, 2.0]))])
        assert len(m._aux) == 1
        m.set_aux_grids([])
        assert len(m._aux) == 0

    def test_clear_resets_aux(self):
        m = self._make_marker()
        m.set_aux_grids([("A", "u", ".1f", np.ones((3, 3)),
                          np.array([0, 1, 2.0]), np.array([0, 1, 2.0]))])
        m.clear()
        assert m._aux == []

    def test_set_grid_then_aux(self):
        m = self._make_marker()
        z = np.array([[1, 2], [3, 4]], dtype=float)
        x = np.array([0, 1.0])
        y = np.array([0, 1.0])
        m.set_grid(z, x, y)
        m.set_aux_grids([("Ia", "mA", ".2f", z, x, y)])
        assert m._z_grid is not None
        assert len(m._aux) == 1


# ── Q-point overlay ──────────────────────────────────────────────

class TestQpointOverlay:

    def _make_plot(self):
        import pyqtgraph as pg
        return pg.PlotWidget()

    @staticmethod
    def _marks(items) -> set:
        """The points the markers stand at, (Ua, Ug1)."""
        import pyqtgraph as pg
        return {(float(x), float(y)) for item in items
                if isinstance(item, pg.ScatterPlotItem)
                for x, y in zip(*item.getData())}

    def test_qpoint_on_heatmap_returns_items(self):
        """The rest point and the ends of the swing stand where the
        analysis puts them on the axes Ua x Ug1, and the swing runs from
        one end through the rest point to the other."""
        import pyqtgraph as pg
        from app.plotting.overlays import draw_qpoint_on_heatmap
        analysis = {
            "ua_0": 200.0, "ug1_0": -8.0, "ia_0": 40.0,
            "pt_neg": {"ua": 260, "ug1": -12, "ia": 10},
            "pt_pos": {"ua": 140, "ug1": -4, "ia": 70},
        }
        plot = self._make_plot()
        items = draw_qpoint_on_heatmap(plot, analysis)
        assert len(items) == 4
        assert all(item in plot.getPlotItem().items for item in items)
        assert self._marks(items) == {(200.0, -8.0), (260.0, -12.0), (140.0, -4.0)}
        (swing,) = [item for item in items if isinstance(item, pg.PlotCurveItem)]
        xs, ys = swing.getData()
        assert list(xs) == [260.0, 200.0, 140.0] and list(ys) == [-12.0, -8.0, -4.0]

    def test_the_marks_of_a_driven_cathode_stand_at_the_grid_of_the_tube(self):
        """A cathode winding takes back a part of the drive: 9 V of it leave
        the grid 3 V from its rest, and that is what the axes are of."""
        from app.plotting.overlays import draw_qpoint_on_heatmap, draw_swing_range_lines
        analysis = {
            "ua_0": 200.0, "ug1_0": -8.0, "ia_0": 40.0,
            "pt_neg": {"ua": 260, "ug1": -17, "ugk": -11, "ia": 10},
            "pt_pos": {"ua": 140, "ug1": 1, "ugk": -5, "ia": 70},
        }
        items = draw_qpoint_on_heatmap(self._make_plot(), analysis)
        assert self._marks(items) == {(200.0, -8.0), (260.0, -11.0), (140.0, -5.0)}
        items = draw_swing_range_lines(self._make_plot(), analysis, x_param="Ug1")
        assert self._range_and_rest(items) == ((-11.0, -5.0), -8.0)
        items = draw_swing_range_lines(self._make_plot(), analysis, x_param="Ua")
        assert self._range_and_rest(items) == ((140.0, 260.0), 200.0)

    @pytest.mark.parametrize("x_param, along", [("Ug1", [-11.0, -8.0, -5.0]), ("Ua", [260.0, 200.0, 140.0])])
    def test_so_does_its_load_line(self, x_param, along):
        """It ran from -17 V to +1 V through curves that end at -11 and -5."""
        from app.plotting.overlays import StageOnThePlots, draw_load_line
        from tests._plots import curves_on
        crossings = [{"ua": 260.0, "ug1": -17.0, "ugk": -11.0, "ia": 10.0}, {"ua": 200.0, "ug1": -8.0, "ia": 40.0},
                     {"ua": 140.0, "ug1": 1.0, "ugk": -5.0, "ia": 70.0}]
        plot = self._make_plot()
        draw_load_line(plot, StageOnThePlots(crossings), 2.0, x_param)
        lines = [list(curve.x) for curve in curves_on(plot)]
        assert lines == [along, along, [along[0], along[-1]]]       # (its halo, itself, the straight one)

    def test_qpoint_on_heatmap_no_swing(self):
        from app.plotting.overlays import draw_qpoint_on_heatmap
        analysis = {"ua_0": 200.0, "ug1_0": -8.0, "ia_0": 40.0}
        items = draw_qpoint_on_heatmap(self._make_plot(), analysis)
        assert len(items) == 2
        assert self._marks(items) == {(200.0, -8.0)}

    def test_qpoint_on_heatmap_none_coords(self):
        from app.plotting.overlays import draw_qpoint_on_heatmap
        items = draw_qpoint_on_heatmap(
            self._make_plot(), {"ua_0": None, "ug1_0": -8.0})
        assert items == []

    def test_swing_range_lines_ug1(self):
        from app.plotting.overlays import draw_swing_range_lines
        analysis = {
            "ug1_0": -8.0,
            "pt_neg": {"ua": 260, "ug1": -12, "ia": 10},
            "pt_pos": {"ua": 140, "ug1": -4, "ia": 70},
        }
        items = draw_swing_range_lines(self._make_plot(), analysis, x_param="Ug1")
        assert self._range_and_rest(items) == ((-12.0, -4.0), -8.0)

    def test_swing_range_lines_ua(self):
        from app.plotting.overlays import draw_swing_range_lines
        analysis = {
            "ua_0": 200.0,
            "pt_neg": {"ua": 260, "ug1": -12, "ia": 10},
            "pt_pos": {"ua": 140, "ug1": -4, "ia": 70},
        }
        items = draw_swing_range_lines(self._make_plot(), analysis, x_param="Ua")
        assert self._range_and_rest(items) == ((140.0, 260.0), 200.0)

    @staticmethod
    def _range_and_rest(items) -> tuple:
        """The span the swing shades and the line at the rest point."""
        import pyqtgraph as pg
        (region,) = [i for i in items if isinstance(i, pg.LinearRegionItem)]
        (rest,) = [i for i in items if isinstance(i, pg.InfiniteLine)]
        assert len(items) == 2
        return tuple(float(v) for v in region.getRegion()), float(rest.value())

    def test_swing_range_no_swing_pts(self):
        from app.plotting.overlays import draw_swing_range_lines
        items = draw_swing_range_lines(
            self._make_plot(), {"ug1_0": -8.0}, x_param="Ug1")
        assert items == []
