"""A renderer with little to draw: plots that are not there, scans without
points."""

from __future__ import annotations

import pytest

from app.plotting.line_plot import SeriesShown
from lm19.curve_data import CURVE_IA
from tests._plots import line_renderer

pytestmark = pytest.mark.usefixtures("qapp")


class TestHeatmapMixinExtraction:
    """The maps on a renderer built on the plots of lines: it has the image
    of the contour and none of the others. The contour goes with its points,
    and a map that has no image is passed over."""

    def test_render_contour_empty_points_clears(self) -> None:
        """A contour drawn before goes when there are no points."""
        from lm19.tube_sim import quick_triode
        _, points = quick_triode("12AU7")
        r = line_renderer()
        r.render_contour(points, select_ug2_slice=lambda _pts: 0.0)
        assert r.maps[CURVE_IA].image.image is not None
        r.render_contour([], select_ug2_slice=lambda _pts: 0.0)
        assert r.maps[CURVE_IA].image.image is None

    @staticmethod
    def _with_a_contour():
        """A renderer whose contour is drawn, and the points it shows."""
        from lm19.tube_sim import quick_triode
        _, points = quick_triode("12AU7")
        r = line_renderer()
        r.render_contour(points, select_ug2_slice=lambda _pts: 0.0)
        return r, points, r.maps[CURVE_IA].image.image

    def test_render_gm_rp_no_gm_image_returns(self) -> None:
        """Points come, and there is no image for their slopes: nothing is
        drawn of them, and the contour stays as it was."""
        r, points, contour = self._with_a_contour()
        assert set(r.maps) == {CURVE_IA}
        r.render_gm_rp(points, lambda _pts: 0.0, nominal_s=2.2)
        assert r.maps[CURVE_IA].bar.isVisible() and r.maps[CURVE_IA].marks == []
        assert r.maps[CURVE_IA].image.image is contour

    def test_render_pa_map_no_pa_image_returns(self) -> None:
        """... nor for their dissipation."""
        r, points, contour = self._with_a_contour()
        assert set(r.maps) == {CURVE_IA}
        r.render_pa_map(points, lambda _pts: 0.0, pa_max=2.75)
        assert r.maps[CURVE_IA].bar.isVisible() and r.maps[CURVE_IA].marks == []
        assert r.maps[CURVE_IA].image.image is contour


class TestTheLevelsOfTheScreen:
    """The screen reads a little to either side of the voltage it was set to,
    and its readings are of one level as far apart as the renderer is told."""

    READ_AT = {50.0: 249.5, 150.0: 250.0, 300.0: 250.5}      # at the anode voltage

    @pytest.mark.parametrize("spread_v, levels", [(2.0, 1), (0.4, 3)])
    def test_readings_within_the_spread_are_one_level(
            self, spread_v: float, levels: int) -> None:
        r = line_renderer()
        r.ug2_cluster_thr = spread_v
        points = [{"ua": ua, "ug1": ug1, "ug2": ug2, "ia": (ua / 40.0) * (5.0 + ug1), "series_id": 0}
                  for ua, ug2 in self.READ_AT.items() for ug1 in (-1.0, -2.0, -4.0)]
        r.render_transfer(points)
        assert len(r.on_transfer.by_screen) == levels


class TestPlot2DMixinExtraction:
    """The 2-D plot with nothing to draw: no points, and no analysis of a
    load line for the marks of the operating point, which read the one
    ``render_plot_2d`` leaves in ``_load_line_analysis``."""

    def test_render_plot_2d_smoke_empty(self) -> None:
        """``render_plot_2d`` with no points completes without raising."""
        r = line_renderer()
        r.render_plot_2d([], SeriesShown(families=False, legend_hidden=True))
        # Cache populated; analysis cleared
        assert r._groups is not None
        assert r._load_line_analysis is None

    def test_draw_qpoint_all_no_analysis_clears(self) -> None:
        """``draw_qpoint_all`` with no analysis is a safe no-op."""
        r = line_renderer()
        # No load_line_analysis set yet; must clear without raising
        r._load_line_analysis = None
        r.draw_qpoint_all()
        assert r._qpoint_items == {}
