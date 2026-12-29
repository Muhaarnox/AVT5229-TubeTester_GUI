"""Tests for PlotRenderer grouping cache.

Verifies that:
  - _groups_of returns consistent groupings
  - invalidate_cache clears the cache
  - Repeated calls with same data reuse the cache
  - Cache is invalidated when data length changes
"""

import pytest

from app.plotting import PlotRenderer
from app.plotting.groups_2d import SeriesCurves
from app.plotting.line_plot import SeriesShown
from tests._plots import line_renderer

pytestmark = pytest.mark.usefixtures("qapp")


def _make_points(n_ug1=3, n_ua=5, ug2=250.0, series_id=0):
    """Generate simple triode-like points."""
    pts = []
    for ug1_idx in range(n_ug1):
        ug1 = -1.0 * ug1_idx
        for ua_idx in range(n_ua):
            ua = 50.0 + ua_idx * 50.0
            ia = max(0, 10.0 + ug1 * 2 + ua * 0.05)
            pts.append({"ua": ua, "ia": ia, "ug1": ug1, "ug2": ug2,
                         "ig2": 0.1, "uh": 6.3, "ih": 0.3,
                         "series_id": series_id})
    return pts


class TestEnsure2dCache:
    """Test _groups_of grouping and caching."""

    def _make_renderer(self) -> PlotRenderer:
        return line_renderer(ua_cluster_thr=2.0, ug1_cluster_thr=0.3, ug2_cluster_thr=2.0)

    def test_groups_by_ug1(self):
        r = self._make_renderer()
        pts = _make_points(n_ug1=3, n_ua=5)
        scan = r._groups_of(pts, SeriesShown()).scan
        assert len(scan.grid_levels) == 3
        assert len(scan.by_grid) == 3
        for ug1, grouped in scan.by_grid.items():
            assert len(grouped) == 5
            uas = [p["ua"] for p in grouped]
            assert uas == sorted(uas)

    def test_groups_by_ug1_ug2(self):
        r = self._make_renderer()
        pts = _make_points(n_ug1=2, n_ua=4, ug2=200)
        pts += [dict(p, ug2=300) for p in _make_points(n_ug1=2, n_ua=4)]
        scan = r._groups_of(pts, SeriesShown()).scan
        assert len(scan.screens) == 2
        assert len(scan.by_grid_and_screen) > 0

    def test_cache_reuse(self):
        r = self._make_renderer()
        pts = _make_points()
        c1 = r._groups_of(pts, SeriesShown())
        c2 = r._groups_of(pts, SeriesShown())
        assert c1 is c2

    def test_invalidate_clears(self):
        r = self._make_renderer()
        pts = _make_points()
        r._groups_of(pts, SeriesShown())
        assert r._groups is not None
        r.invalidate_cache()
        assert r._groups is None

    def test_new_data_recomputes(self):
        r = self._make_renderer()
        pts = _make_points(n_ug1=2, n_ua=3)
        c1 = r._groups_of(pts, SeriesShown())
        pts.append({"ua": 999, "ia": 1, "ug1": -5, "ug2": 250,
                     "ig2": 0, "uh": 6.3, "ih": 0.3})
        c2 = r._groups_of(pts, SeriesShown())
        assert c1 is not c2

    def test_cache_keyed_by_identity_not_id(self):
        """Two distinct same-length lists must not share a cache even when id()
        collides (a freed list's address can be reused). The cache is keyed by
        object identity (`is`), not id()."""
        from unittest import mock
        r = self._make_renderer()
        a = _make_points(n_ug1=3, n_ua=5, ug2=250.0)
        b = _make_points(n_ug1=3, n_ua=5, ug2=999.0)  # same length, diff Ug2
        # Force the id() collision the bug relies on; the fixed code uses `is`
        # (no id() call), so this patch is a no-op for it but makes the old
        # id()+len path deterministically serve A's stale cache for B.
        with mock.patch("app.plotting.groups_2d.id",
                        return_value=12345, create=True):
            ca = r._groups_of(a, SeriesShown())
            cb = r._groups_of(b, SeriesShown())
        assert ca is not cb
        assert 999.0 in cb.scan.screens
        assert 250.0 not in cb.scan.screens

    def test_compare_pts_split(self):
        r = self._make_renderer()
        pts = _make_points(n_ug1=2, n_ua=3, series_id=0)
        compare = _make_points(n_ug1=1, n_ua=3, series_id=1)
        all_pts = pts + compare
        groups = r._groups_of(all_pts, SeriesShown())
        assert sum(map(len, groups.beside[1].by_grid.values())) == 3
        assert sum(map(len, groups.scan.by_grid.values())) == 6
        assert set(groups.beside) == {1}

    def test_a_series_of_no_screen_level_has_curves_without_one(self) -> None:
        """A screen that follows the anode reads another voltage at every
        point: parted by it, each point would be a curve of its own."""
        following = [dict(p, ug2=p["ua"]) for p in _make_points(n_ug1=2, n_ua=4)]
        curves = SeriesCurves.of(following, 0.3, 2.0, at_levels=False).curves(by_screen=False)
        assert [(ug1, ug2, len(points)) for ug1, ug2, points in curves] == [(-1.0, None, 4), (0.0, None, 4)]

    def test_a_series_at_levels_has_a_curve_for_each(self) -> None:
        pts = [dict(p, ug2=ug2) for ug2 in (300.0, 200.0) for p in _make_points(n_ug1=2, n_ua=4)]
        curves = SeriesCurves.of(pts, 0.3, 2.0).curves(by_screen=True)
        assert [(ug1, ug2, len(points)) for ug1, ug2, points in curves] == [
            (-1.0, 200.0, 4), (-1.0, 300.0, 4), (0.0, 200.0, 4), (0.0, 300.0, 4)]
