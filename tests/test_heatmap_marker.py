"""A map read between its cells (``lm19.heatmap_interp.interp_bilinear``):
the value the marker of a map shows."""
from __future__ import annotations

import numpy as np
import pytest

from lm19.heatmap_interp import interp_bilinear

NAN = float("nan")
UA = np.array([0.0, 10.0, 20.0, 30.0])
UG1 = np.array([0.0, 5.0, 10.0])
# no two steps of a row or of a column are alike: a weight that belongs to
# the other axis, or to the corner across, reads another value
MAP = np.array([[1.0, 2.0, 5.0, 11.0],
                [3.0, 8.0, 13.0, 24.0],
                [4.0, 21.0, 34.0, 55.0]])


class TestInsideTheMap:

    @pytest.mark.parametrize("ua, ug1, value", [
        (0, 0, 1.0), (10, 5, 8.0), (30, 10, 55.0),
        (5, 0, 1.5), (0, 2.5, 2.0),
        (2.5, 2.5, 2.75), (25, 6, 23.7),
    ], ids=["the first node", "a node inside", "the last node",
            "between two columns", "between two rows", "inside a cell",
            "inside another"])
    def test_by_the_corners_of_the_cell(self, ua, ug1, value):
        """(2.5, 2.5) stands a quarter along and half up its cell: the lower
        side reads 1.25, the upper 4.25, the middle of them 2.75."""
        assert interp_bilinear(MAP, UA, UG1, ua, ug1) == pytest.approx(value)

    def test_cells_of_different_widths(self):
        """The middle of a cell 40 V wide and 4 V high."""
        ua, ug1 = np.array([0.0, 10.0, 50.0]), np.array([0.0, 1.0, 5.0])
        assert interp_bilinear(MAP[:, :3], ua, ug1, 30, 3) == pytest.approx(
            (8.0 + 13.0 + 21.0 + 34.0) / 4)

    @pytest.mark.parametrize("ua, ug1", [(-0.1, 5), (30.1, 5), (10, -0.1), (10, 10.1)],
                             ids=["left of it", "right of it", "under it", "over it"])
    def test_outside_there_is_no_value(self, ua, ug1):
        assert interp_bilinear(MAP, UA, UG1, ua, ug1) is None


class TestACornerThatWasNotMeasured:
    """The nearest corner that was measured stands in."""

    @pytest.mark.parametrize("corners, ua, ug1, value", [
        ((NAN, 2.0, 3.0, 4.0), 1, 2, 3.0),
        ((1.0, 2.0, 3.0, NAN), 9, 8, 2.0),
        ((1.0, 2.0, NAN, 4.0), 1, 2, 1.0),
        ((NAN, NAN, 3.0, 4.0), 4, 5, 3.0),
        ((NAN, NAN, NAN, NAN), 4, 5, None),
    ], ids=["the nearest is missing", "the one across is missing",
            "a far one is missing", "two are missing", "all are"])
    def test_the_nearest_of_the_others(self, corners, ua, ug1, value):
        """Corners in the order (0, 0), (10, 0), (0, 10), (10, 10)."""
        cell = np.array(corners).reshape(2, 2)
        side = np.array([0.0, 10.0])
        assert interp_bilinear(cell, side, side, ua, ug1) == value


@pytest.mark.parametrize("grid, ua_values, ug1_values, ua, ug1, value", [
    (np.array([[1.0, 2.0, 4.0]]), [100.0, 150.0, 200.0], [-5.0], 175.0, -5.0, 3.0),
    (np.array([[1.0, NAN, 4.0]]), [100.0, 150.0, 200.0], [-5.0], 120.0, -5.0, 1.0),
    (np.array([[1.0], [2.0]]), [100.0], [-6.0, -4.0], 100.0, -5.0, 1.5),
    (np.array([[7.0]]), [100.0], [-5.0], 100.0, -5.0, 7.0),
    (np.array([[1.0, 2.0, 4.0]]), [100.0, 150.0, 200.0], [-5.0], 210.0, -5.0, None),
], ids=["a row", "a row with a hole", "a column", "a cell", "past its end"])
def test_a_map_of_one_row_is_read_along_it(grid, ua_values, ug1_values, ua, ug1, value):
    """A scan of two grid levels has a Gm map of one row, and the marker
    over it was silent."""
    assert interp_bilinear(grid, np.array(ua_values), np.array(ug1_values), ua, ug1) == (
        None if value is None else pytest.approx(value))


@pytest.mark.parametrize("grid, ua_values, ug1_values", [
    (np.array([[1.0, 2.0], [3.0, 4.0]]), [0.0, 1.0, 2.0], [0.0, 1.0]),
    (np.empty((0, 0)), [], []),
    (None, None, None),
], ids=["axes of another map", "an empty map", "no map"])
def test_what_is_no_map_has_no_value(grid, ua_values, ug1_values):
    axes = [None if v is None else np.array(v) for v in (ua_values, ug1_values)]
    assert interp_bilinear(grid, *axes, 0.0, 0.0) is None
