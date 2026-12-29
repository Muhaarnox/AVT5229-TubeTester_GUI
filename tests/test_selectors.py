"""Tests for lamp & Ug2 selector logic in PlotManager."""



from lm19.analysis import select_analysis_points, get_available_series


def _pts(n=5, series_id=0, ug2=150.0):
    """Generate simple test points with series_id (default 0 = scan)."""
    out = []
    for i in range(n):
        p = {"ua": 50.0 + i * 50, "ug1": -1.0, "ia": 5.0 + i, "ug2": ug2,
             "ig2": 0.1, "uh": 6.3, "ih": 0.3, "series_id": series_id}
        out.append(p)
    return out


class TestSelectAnalysisPoints:

    def test_current_scan_preferred(self):
        pts = _pts(3, series_id=0) + _pts(2, series_id=1)
        result = select_analysis_points(pts)
        assert len(result) == 3
        assert all(p.get("series_id") == 0 for p in result)

    def test_specific_series(self):
        pts = _pts(2, series_id=0) + _pts(3, series_id=1)
        result = select_analysis_points(pts, series_id=1)
        assert len(result) == 3
        assert all(p["series_id"] == 1 for p in result)

    def test_fallback_all(self):
        pts = _pts(2, series_id=1) + _pts(3, series_id=2)
        result = select_analysis_points(pts)
        assert len(result) == 5

    def test_empty(self):
        assert select_analysis_points([]) == []


class TestGetAvailableSeries:

    def test_current_and_series(self):
        pts = _pts(2, series_id=0) + _pts(3, series_id=1)
        labels = {1: "EL84"}
        sources = get_available_series(pts, labels)
        assert len(sources) == 2
        assert sources[0]["series_id"] == 0
        assert sources[0]["n_points"] == 2
        assert sources[1]["series_id"] == 1
        assert sources[1]["label"] == "EL84"

    def test_multiple_series(self):
        pts = _pts(2, series_id=0) + _pts(3, series_id=1)
        sources = get_available_series(pts)
        assert len(sources) == 2
        assert sources[0]["series_id"] == 0
        assert sources[1]["series_id"] == 1

    def test_empty(self):
        assert get_available_series([]) == []


class TestPointInSeries:
    """Test _point_in_series module-level function."""

    def test_scan_point_matches_zero(self):
        from app.plot_lists import _point_in_series
        p = {"ua": 100, "ug1": -1, "ia": 5, "series_id": 0}
        assert _point_in_series(p, [0, 1])
        assert not _point_in_series(p, [1, 2])

    def test_series_id_matches(self):
        from app.plot_lists import _point_in_series
        p = {"ua": 100, "ug1": -1, "ia": 5, "series_id": 2}
        assert _point_in_series(p, [2, 3])
        assert not _point_in_series(p, [0, 1])


class TestFilterBySeries:
    """Test filter_by_series pure function."""

    def test_all_checked_returns_all(self):
        from app.plot_lists import filter_by_series
        pts = _pts(3, series_id=0) + _pts(2, series_id=1)
        result = filter_by_series(pts, [0, 1], total_count=2)
        assert len(result) == 5

    def test_partial_selection(self):
        from app.plot_lists import filter_by_series
        pts = _pts(3, series_id=0) + _pts(2, series_id=1) + _pts(4, series_id=2)
        result = filter_by_series(pts, [0, 2], total_count=3)
        assert len(result) == 7
        for p in result:
            assert p["series_id"] in (0, 2)

    def test_none_checked_returns_all(self):
        from app.plot_lists import filter_by_series
        pts = _pts(5)
        result = filter_by_series(pts, None, total_count=1)
        assert len(result) == 5

    def test_only_current_scan(self):
        from app.plot_lists import filter_by_series
        pts = _pts(3, series_id=0) + _pts(2, series_id=1)
        result = filter_by_series(pts, [0], total_count=2)
        assert len(result) == 3
        assert all(p["series_id"] == 0 for p in result)

    def test_only_series(self):
        from app.plot_lists import filter_by_series
        pts = _pts(3, series_id=0) + _pts(2, series_id=1)
        result = filter_by_series(pts, [1], total_count=2)
        assert len(result) == 2
        assert all(p.get("series_id") == 1 for p in result)

    def test_empty_points(self):
        from app.plot_lists import filter_by_series
        assert filter_by_series([], [0], total_count=1) == []


class TestFilterByCalcSeries:
    """Test filter_by_calc_series pure function."""

    def test_none_returns_empty(self):
        from app.plot_lists import filter_by_calc_series
        pts = _pts(3, series_id=0) + _pts(2, series_id=1)
        result = filter_by_calc_series(pts, None)
        assert len(result) == 0

    def test_zero_returns_current_scan(self):
        from app.plot_lists import filter_by_calc_series
        pts = _pts(3, series_id=0) + _pts(2, series_id=1)
        result = filter_by_calc_series(pts, 0)
        assert len(result) == 3
        assert all(p["series_id"] == 0 for p in result)

    def test_specific_series(self):
        from app.plot_lists import filter_by_calc_series
        pts = _pts(3, series_id=0) + _pts(4, series_id=1)
        result = filter_by_calc_series(pts, 1)
        assert len(result) == 4
        assert all(p.get("series_id") == 1 for p in result)

    def test_nonexistent_series_fallback(self):
        from app.plot_lists import filter_by_calc_series
        pts = _pts(3, series_id=0)
        result = filter_by_calc_series(pts, 99)
        assert len(result) == 3

    def test_empty_points(self):
        from app.plot_lists import filter_by_calc_series
        assert filter_by_calc_series([], None) == []
        assert filter_by_calc_series([], 0) == []


class TestUg2Clustering:
    """The screen levels the selectors offer: one per cluster of readings."""

    def test_cluster_averaging(self):
        """The levels of the readings: a level per cluster, named by the
        mean of its readings (not by its first reading or its median), to
        a tenth of a volt, from the lowest."""
        from lm19.plotting.grids import clustered_levels
        low = [149.4, 149.5, 150.6]
        high = [199.6, 200.0, 200.2]
        levels = clustered_levels(high + low, threshold=2.0)
        assert levels == [round(sum(low) / len(low), 1), round(sum(high) / len(high), 1)]
