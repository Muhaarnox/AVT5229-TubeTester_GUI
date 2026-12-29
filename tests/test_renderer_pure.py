"""Tests for the pure logic behind PlotRenderer.

Covers functions that contain real logic (not thin wrappers around amplifier):
  - extra_of_cells: build extra arrays for grid curves (over Ua and over Ug1)
  - extra_of_points: build extra arrays from raw measurement points
  - read_values: extract Y values for all param branches
  - LineFilters.curves_in_sight: what the screen filter leaves of the curves
  - current_map: grid building with triode/pentode logic
"""

from typing import Optional, Tuple

import numpy as np
import pytest

from app.plotting import PlotRenderer
from app.plotting.curve_families import extra_of_cells, extra_of_points, read_values
from app.plotting.heat_map import Picture, current_map
from app.plotting.legend import screens_text
from tests._plots import line_renderer
from lm19.curve_data import CurveData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pt(ua=100.0, ug1=-2.0, ug2=200.0, ia=10.0, ig2=1.0):
    return {"ua": ua, "ug1": ug1, "ug2": ug2, "ia": ia,
            "ig2": ig2, "uh": 6.3, "ih": 0.3, "series_id": 0}


def _make_points(n_ug1=3, n_ua=5, ug2=250.0):
    pts = []
    for g in range(n_ug1):
        ug1 = -1.0 * g
        for a in range(n_ua):
            ua = 50.0 + a * 50.0
            ia = max(0.0, 10.0 + ug1 * 2 + ua * 0.05)
            pts.append(_pt(ua=ua, ug1=ug1, ug2=ug2, ia=ia, ig2=0.5))
    return pts


# ---------------------------------------------------------------------------
# extra_of_cells, over Ua
# ---------------------------------------------------------------------------

class TestGridExtra:
    """extra_of_cells builds arrays for grid curves (x=Ua)."""

    def test_pa_calculation(self):
        xs = [100.0, 200.0]
        ia_list = [10.0, 20.0]
        d = extra_of_cells(xs, -1.0, ia_list)
        # Pa = Ua * Ia / 1000; a curve without a screen names none
        assert {name: list(values) for name, values in d.items()} == {
            "Ua": xs, "Ug1": [-1.0, -1.0], "Ia": ia_list, "Pa": [1.0, 4.0]}

    def test_ug1_filled(self):
        xs = [50.0, 100.0]
        d = extra_of_cells(xs, -3.5, [1.0, 2.0])
        np.testing.assert_array_equal(d["Ug1"], [-3.5, -3.5])

    def test_with_ug2(self):
        xs = [100.0]
        d = extra_of_cells(xs, -1.0, [5.0], 250.0)
        assert "Ug2" in d
        np.testing.assert_array_equal(d["Ug2"], [250.0])

    def test_empty(self):
        d = extra_of_cells([], -1.0, [])
        assert len(d["Ua"]) == 0
        assert len(d["Pa"]) == 0


# ---------------------------------------------------------------------------
# extra_of_cells, over Ug1
# ---------------------------------------------------------------------------

class TestGridExtraUa:
    """extra_of_cells builds arrays for grid curves (x=Ug1)."""

    def test_pa_calculation(self):
        xs = [-1.0, -2.0]
        ia_list = [10.0, 5.0]
        d = extra_of_cells(200.0, xs, ia_list)
        # Pa = ua_val * Ia / 1000
        assert {name: list(values) for name, values in d.items()} == {
            "Ua": [200.0, 200.0], "Ug1": xs, "Ia": ia_list, "Pa": [2.0, 1.0]}

    def test_with_ug2(self):
        xs = [-1.0]
        d = extra_of_cells(150.0, xs, [8.0], 300.0)
        assert "Ug2" in d
        np.testing.assert_array_equal(d["Ug2"], [300.0])

    def test_without_ug2(self):
        xs = [-1.0]
        d = extra_of_cells(150.0, xs, [8.0])
        assert "Ug2" not in d


# ---------------------------------------------------------------------------
# extra_of_points
# ---------------------------------------------------------------------------

class TestRawExtra:
    """extra_of_points builds extra arrays from raw points."""

    def test_values(self):
        pts = [_pt(ua=100, ug1=-2, ug2=200, ia=10, ig2=1.5),
               _pt(ua=200, ug1=-3, ug2=250, ia=20, ig2=2.0)]
        d = extra_of_points(pts)
        assert {name: list(values) for name, values in d.items()} == {
            "Ua": [100.0, 200.0], "Ug1": [-2.0, -3.0], "Ug2": [200.0, 250.0],
            "Ia": [10.0, 20.0], "Ig2": [1.5, 2.0], "Pa": [1.0, 4.0]}

    def test_pa_calculation(self):
        pts = [_pt(ua=200, ia=15)]
        d = extra_of_points(pts)
        np.testing.assert_allclose(d["Pa"], [3.0])  # 200*15/1000

    def test_empty(self):
        d = extra_of_points([])
        assert len(d["Ua"]) == 0

    def test_missing_fields_default_zero(self):
        pts = [{"uh": 6.3}]  # no ua, ia, etc.
        d = extra_of_points(pts)
        assert d["Ua"][0] == pytest.approx(0.0)
        assert d["Ia"][0] == pytest.approx(0.0)
        assert d["Pa"][0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# read_values
# ---------------------------------------------------------------------------

class TestTheQuantityOfARawCurve:
    """What a curve drawn from the readings themselves shows."""

    @pytest.mark.parametrize("quantity, values", [
        ("Ia", [10.0, 20.0]), ("Ig2", [2.0, 5.0]), ("Pa", [1.0, 4.0]),
        ("Pig2", [0.4, 1.25]), ("Ia/Ig2", [5.0, 4.0]), ("Unknown", [0.0, 0.0])])
    def test_of_two_readings(self, quantity, values):
        readings = [_pt(ua=100, ia=10, ug2=200, ig2=2.0),
                    _pt(ua=200, ia=20, ug2=250, ig2=5.0)]
        assert read_values(readings, quantity) == pytest.approx(values)

    @pytest.mark.parametrize("ig2, ratio", [
        (0.005, float("nan")), (0.01, float("nan")), (0.02, 500.0)],
        ids=["under a count", "a count", "over it"])
    def test_a_ratio_needs_a_screen_current(self, ig2, ratio):
        """One count of the screen current is no current to divide by: there
        is no ratio, and no ratio is not a ratio of nought."""
        assert read_values([_pt(ia=10, ig2=ig2)], "Ia/Ig2") == \
            pytest.approx([ratio], nan_ok=True)

    def test_no_readings(self):
        assert read_values([], "Ia") == []


# ---------------------------------------------------------------------------
# curves_in_sight
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level, checked, shown", [
    (200.0, [200.0], True), (201.5, [200.0], True), (205.0, [200.0], False),
    (300.0, [200.0, 300.0], True), (200.0, [], False), (None, [200.0], True),
], ids=["its level", "within the spread", "another level", "one of two",
        "nothing checked", "a curve without a screen"])
def test_a_curve_is_shown_at_a_checked_screen_level(qapp, level, checked, shown):
    renderer = line_renderer()
    renderer.set_ug2_visibility(checked, 2.0)
    curve = CurveData(x=np.array([1.0, 2.0]), y=np.array([3.0, 4.0]),
                      screen_level=level)
    assert (renderer.filters.curves_in_sight([curve]) == [curve]) is shown


# ---------------------------------------------------------------------------
# current_map
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("qapp")
class TestGridFromPoints:
    """The map of the anode current: its grid, and the screen voltage it says
    it is of."""

    def _make_renderer(self) -> PlotRenderer:
        return line_renderer(ua_cluster_thr=2.0, ug1_cluster_thr=0.3, ug2_cluster_thr=2.0)

    @staticmethod
    def _map(r, points, select_ug2_slice) -> Tuple[Optional[Picture], str]:
        subset, details = r._slice_of(points, select_ug2_slice, whose="")
        return current_map(subset, r.ctx), details

    def test_triode_returns_grid(self):
        """A series without a screen: every point in the grid, at no screen
        voltage, whatever level the list of screen levels stands at."""
        r = self._make_renderer()
        r.track_sids = {0}
        pts = _make_points(n_ug1=3, n_ua=5, ug2=0.0)
        g, details = self._map(r, pts, select_ug2_slice=lambda p: 250.0)
        assert g is not None
        assert len(g.ua) == 5
        assert len(g.ug1) == 3
        assert g.values.size == 15
        assert details == ""

    def test_empty_returns_none(self):
        r = self._make_renderer()
        assert self._map(r, [], lambda p: 0.0) == (None, "")

    def test_pentode_with_ug2(self):
        r = self._make_renderer()
        pts = _make_points(n_ug1=3, n_ua=5, ug2=250.0)
        g, details = self._map(r, pts, select_ug2_slice=lambda p: 250.0)
        assert g is not None
        assert details == screens_text([250.0])

    def test_tracking_treated_as_triode(self):
        """A series whose screen follows the anode is not cut by screen
        level, whatever the lamp selector says: its grid takes every point,
        at no screen voltage. The same points of a series with a screen of
        its own are cut at the level asked for, which leaves one anode
        voltage -- no map."""
        pts = [dict(p, ug2=p["ua"] + 10.0)
               for p in _make_points(n_ug1=3, n_ua=5, ug2=0.0)]
        level = pts[0]["ug2"]
        tracking = self._make_renderer()
        tracking.track_sids = {0}
        g, details = self._map(tracking, pts, select_ug2_slice=lambda p: level)
        assert g is not None
        assert details == ""
        assert len(g.ua) == len({p["ua"] for p in pts})
        own = self._make_renderer()
        assert self._map(own, pts, select_ug2_slice=lambda p: level)[0] is None
