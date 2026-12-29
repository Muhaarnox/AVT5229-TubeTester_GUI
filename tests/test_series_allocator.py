"""Tests for PlotManager series_id allocation and removal."""

from unittest.mock import MagicMock

from tests._plots import plot_manager


def _make_pm():
    pm = plot_manager()
    pm.renderer.ug2_cluster_thr = 5.0
    pm.render_all = pm._render_transfer = pm._render_curves = MagicMock()
    return pm


class TestAllocateSeriesId:
    """allocate_series_id returns unique IDs."""

    def test_empty_returns_1(self):
        pm = _make_pm()
        assert pm.allocate_series_id() == 1

    def test_skips_existing_scan(self):
        pm = _make_pm()
        pm.points = [
            {"ua": 100, "ug1": -2, "ia": 5, "series_id": 0},
            {"ua": 100, "ug1": -2, "ia": 5, "series_id": 1},
        ]
        assert pm.allocate_series_id() == 2

    def test_skips_model_series(self):
        pm = _make_pm()
        pm.series_models[1] = MagicMock()
        assert pm.allocate_series_id() == 2

    def test_skips_both_points_and_models(self):
        pm = _make_pm()
        pm.points = [
            {"ua": 100, "ug1": -2, "ia": 5, "series_id": 1},
        ]
        pm.series_models[2] = MagicMock()
        assert pm.allocate_series_id() == 3

    def test_no_collision_after_remove(self):
        pm = _make_pm()
        pm.points = [
            {"ua": 100, "ug1": -2, "ia": 5, "series_id": 1},
        ]
        pm.series_labels[1] = "test"
        # After remove, id 1 becomes available again
        pm.clear_series([1])
        assert pm.allocate_series_id() == 1


class TestClearSeries:
    """... takes every trace of a series with it."""

    def test_removes_points(self):
        pm = _make_pm()
        pm.points = [
            {"ua": 100, "ug1": -2, "ia": 5, "series_id": 0},
            {"ua": 100, "ug1": -2, "ia": 5, "series_id": 1},
            {"ua": 200, "ug1": -4, "ia": 10, "series_id": 1},
        ]
        pm.series_labels[1] = "test"
        pm.series_colors[1] = "#ff0000"
        pm.series_ug2_track[1] = False
        pm.series_models[1] = MagicMock()
        pm.series_grids[1] = MagicMock()

        pm.clear_series([1])

        assert len(pm.points) == 1
        assert pm.points[0]["series_id"] == 0
        assert 1 not in pm.series_labels
        assert 1 not in pm.series_colors
        assert 1 not in pm.series_ug2_track
        assert 1 not in pm.series_models
        assert 1 not in pm.series_grids

    def test_remove_nonexistent_is_safe(self):
        """A series that is not there takes nothing with it."""
        pm = _make_pm()
        kept = {"ua": 100, "ug1": -2, "ia": 5, "series_id": 1}
        pm.points = [dict(kept)]
        pm.series_labels[1] = "test"
        pm.clear_series([99])
        assert pm.points == [kept]
        assert pm.series_labels == {1: "test"}

    def test_preserves_other_series(self):
        pm = _make_pm()
        pm.points = [
            {"ua": 100, "ug1": -2, "ia": 5, "series_id": 1},
            {"ua": 100, "ug1": -2, "ia": 5, "series_id": 2},
        ]
        pm.series_labels[1] = "A"
        pm.series_labels[2] = "B"

        pm.clear_series([1])

        assert len(pm.points) == 1
        assert pm.points[0]["series_id"] == 2
        assert 2 in pm.series_labels
        assert pm.series_labels[2] == "B"


class TestClearAll:
    """clear_all clears model series too."""

    def test_clears_models_and_grids(self):
        pm = _make_pm()
        pm.series_models[1] = MagicMock()
        pm.series_grids[1] = MagicMock()
        pm.renderer.clear = MagicMock()

        pm.clear_all()

        assert pm.series_models == {}
        assert pm.series_grids == {}
