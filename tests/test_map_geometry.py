"""Where a map and the lines on it are drawn.

Two things were off. The iso-lines of a map (the nominal slope on Gm,
the dissipation limit on Pa) were handed an array with holes where the
scan took no point: a comparison with NaN reads a hole as "above the
level", so the edge of the data was drawn as a crossing, with ends at
NaN that the plot joined by straight strokes across the hole. And an
image of n pixels was stretched from the first node of its grid to the
last, which stands every pixel centre off the voltage its cell was
measured at — by half a pixel at both edges of an even grid, by several
steps where a scan carries extra points between its steps or lacks one.
A map is drawn cell by cell: each around its voltage, of its own width.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

import pyqtgraph as pg
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from app.plotting.heat_map import HeatMap, Picture, map_levels
from app.plotting.line_plot import SeriesShown
from app.plotting.overlays import draw_qpoint_on_heatmap
from app.plotting.renderer import PlotRenderer
from lm19.constants import (
    IA_HW_SCALE,
    SLOPE_MIN_CURRENT_COUNTS,
    UA_CLUSTER_THR,
    UG1_CLUSTER_THR,
)
from lm19.curve_data import CURVE_GM, CURVE_IA, CURVE_MU, CURVE_PA, CURVE_RP, CURVE_UA, CURVE_UG1
from lm19.plot_style import HEATMAP_LEVEL_PERCENTILES
from lm19.plotting.grids import (
    RASTER_PER_CELL,
    build_ia_grid,
    cell_edges,
    compute_gm_rp_grids,
    iso_segments,
    percentile_levels,
    raster_cells,
    slopes_at_the_centres,
)
from tests._plots import triode_renderer

FIXTURES = Path(__file__).resolve().parent / "spice_test_data" / "converted"

# ── module local constants ──
MU = 8.0
PERVEANCE = 0.05
UA_NODES = [50.0 + 25.0 * k for k in range(9)]          # 50 .. 250 V
UG1_NODES = [-8.0 + 1.0 * k for k in range(7)]          # -8 .. -2 V
PIXEL_CENTRE = 0.5
PA_LIMIT_W = 3.0
RANDOM_SEED = 20


def _ia_ma(ua: float, ug1: float) -> float:
    drive = ug1 + ua / MU
    return PERVEANCE * drive ** 1.5 * 10.0 if drive > 0 else 0.0


def _pa_w(ua: float, ug1: float) -> float:
    return ua * _ia_ma(ua, ug1) / 1000.0


def _scan(ua_nodes=UA_NODES, ug1_nodes=UG1_NODES,
          pa_stop_w: float = math.inf) -> List[Dict]:
    """A triode scan; each curve stops where the dissipation passes
    ``pa_stop_w`` — the corner of the grid above it is never measured."""
    points = []
    for ug1 in ug1_nodes:
        for ua in ua_nodes:
            if _pa_w(ua, ug1) > pa_stop_w:
                break
            points.append({"ua": ua, "ug1": ug1, "ia": _ia_ma(ua, ug1),
                           "series_id": 0})
    return points


def _draw_all(renderer: PlotRenderer, points: List[Dict], *,
              pa_max: float = None, nominal_s: float = None) -> None:
    renderer.render_contour(points, lambda _points: 0.0)
    renderer.render_gm_rp(points, lambda _points: 0.0, nominal_s=nominal_s)
    renderer.render_pa_map(points, lambda _points: 0.0, pa_max=pa_max)


def _mids(nodes: List[float]) -> List[float]:
    return [(a + b) / 2.0 for a, b in zip(nodes, nodes[1:])]


def _in_view(image: pg.ImageItem, i: float, j: float) -> Tuple[float, float]:
    """Image coordinates (pixels) -> the coordinates of the plot."""
    at = image.mapToParent(QPointF(i, j))
    return at.x(), at.y()


# A scan with points added between its steps near the knee, and one
# that lacks a step.
REFINED_UA = [0.0, 10.0, 12.5, 15.0, 17.5, 20.0, 25.0, 30.0, 40.0, 50.0]
GAPPED_UA = [50.0, 75.0, 100.0, 150.0, 175.0, 200.0]


class TestCellEdges:

    def test_an_even_grid_has_its_nodes_in_the_middle_of_its_cells(
            self) -> None:
        edges = cell_edges([0.0, 10.0, 20.0])
        assert edges == pytest.approx([-5.0, 5.0, 15.0, 25.0])

    @pytest.mark.parametrize("nodes", [UA_NODES, UG1_NODES, REFINED_UA,
                                       GAPPED_UA, [0.0, 10.0]])
    def test_an_edge_stands_halfway_between_two_nodes(
            self, nodes: List[float]) -> None:
        edges = cell_edges(nodes)
        assert len(edges) == len(nodes) + 1
        assert edges[1:-1] == pytest.approx(
            [(a + b) / 2.0 for a, b in zip(nodes, nodes[1:])])
        for node, low, high in zip(nodes, edges, edges[1:]):
            assert low < node < high

    def test_the_end_cells_reach_as_far_out_as_in(self) -> None:
        edges = cell_edges(REFINED_UA)
        assert REFINED_UA[0] - edges[0] == pytest.approx(
            edges[1] - REFINED_UA[0])
        assert edges[-1] - REFINED_UA[-1] == pytest.approx(
            REFINED_UA[-1] - edges[-2])

    def test_a_single_node_takes_the_width_it_is_given(self) -> None:
        assert cell_edges([7.0], lone_step=2.0) == pytest.approx([6.0, 8.0])

    def test_the_width_given_is_not_used_when_the_nodes_tell_it(self) -> None:
        assert cell_edges([0.0, 10.0], lone_step=99.0) == pytest.approx(
            [-5.0, 5.0, 15.0])


class TestRasterCells:

    def test_cells_of_one_width_take_a_column_each(self) -> None:
        for nodes in (UA_NODES, UG1_NODES, [0.0, 10.0], [7.0]):
            columns = raster_cells(cell_edges(nodes, lone_step=1.0))
            assert list(columns) == list(range(len(nodes)))

    @pytest.mark.parametrize("nodes", [REFINED_UA, GAPPED_UA])
    def test_uneven_cells_keep_their_places_and_widths(
            self, nodes: List[float]) -> None:
        edges = cell_edges(nodes)
        columns = raster_cells(edges)
        count = len(columns)
        width = (edges[-1] - edges[0]) / count
        narrowest = float(np.min(np.diff(edges)))
        assert width <= narrowest / RASTER_PER_CELL * 1.0001
        centres = edges[0] + (np.arange(count) + 0.5) * width
        for cell, (low, high) in enumerate(zip(edges, edges[1:])):
            inside = centres[columns == cell]
            assert inside.size >= RASTER_PER_CELL
            assert low <= inside.min() and inside.max() <= high
            # the cell is drawn over its whole width, to a column
            assert inside.min() - low < width and high - inside.max() < width

    def test_the_raster_is_fine_enough_to_place_an_edge(self) -> None:
        """An edge between two cells stands within half a column of
        where it belongs: with this many columns to the narrowest cell
        that is a small share of it."""
        assert RASTER_PER_CELL >= 4

    def test_every_cell_is_shown_and_none_out_of_order(self) -> None:
        columns = raster_cells(cell_edges(REFINED_UA))
        assert sorted(set(columns)) == list(range(len(REFINED_UA)))
        assert list(columns) == sorted(columns)


class TestIsoSegments:

    def test_a_plane_gives_a_straight_line_at_the_level(self) -> None:
        grid = np.array([[float(i)] * 4 for i in range(5)])
        segments = iso_segments(grid, 2.5)
        assert segments.shape == (3, 2, 2)
        assert segments[:, :, 0] == pytest.approx(2.5)
        covered = sorted(tuple(sorted(pair)) for pair in segments[:, :, 1])
        assert covered == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]

    def test_the_crossing_is_interpolated_between_the_nodes(self) -> None:
        grid = np.array([[0.0, 0.0], [10.0, 10.0]])
        (segment,) = iso_segments(grid, 2.5)
        assert segment[:, 0] == pytest.approx(0.25)

    def test_a_node_on_the_level_counts_as_reaching_it(self) -> None:
        grid = np.array([[0.0, 0.0], [1.0, 1.0]])
        (segment,) = iso_segments(grid, 1.0)
        assert segment[:, 0] == pytest.approx(1.0)

    def test_no_crossing_no_segments(self) -> None:
        grid = np.ones((4, 4))
        for level in (0.5, 2.0):
            assert iso_segments(grid, level).shape == (0, 2, 2)

    def test_the_edge_of_the_data_is_not_a_crossing(self) -> None:
        """Everything measured lies below the level; the hole beside it
        must not be read as lying above."""
        grid = np.ones((5, 5))
        grid[3:, 3:] = np.nan
        assert iso_segments(grid, 2.0).shape == (0, 2, 2)
        assert iso_segments(grid, 0.5).shape == (0, 2, 2)

    def test_a_cell_touching_a_hole_gives_no_segment(self) -> None:
        grid = np.array([[float(i)] * 4 for i in range(5)])
        grid[2, 1] = np.nan
        segments = iso_segments(grid, 2.5)
        assert np.all(np.isfinite(segments))
        # of the three cells the line crosses, the two that touch the
        # hole are left out
        assert segments.shape == (1, 2, 2)
        assert sorted(segments[0, :, 1]) == pytest.approx([2.0, 3.0])

    def test_ends_are_always_finite(self) -> None:
        rng = np.random.default_rng(RANDOM_SEED)
        for _ in range(20):
            grid = rng.normal(size=(8, 9))
            grid[rng.random(grid.shape) < 0.25] = np.nan
            assert np.all(np.isfinite(iso_segments(grid, 0.1)))

    def test_a_circle(self) -> None:
        size, centre, radius = 41, 20.0, 12.0
        ii, jj = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        grid = np.hypot(ii - centre, jj - centre)
        segments = iso_segments(grid, radius)
        ends = segments.reshape(-1, 2)
        assert len(segments) > 60
        assert np.hypot(ends[:, 0] - centre, ends[:, 1] - centre) == (
            pytest.approx(radius, abs=0.02))
        # a closed line: every end is shared by exactly two segments
        counts: Dict[Tuple[float, float], int] = {}
        for end in ends:
            key = (round(float(end[0]), 6), round(float(end[1]), 6))
            counts[key] = counts.get(key, 0) + 1
        assert set(counts.values()) == {2}

    @pytest.mark.parametrize("middle_high", [True, False])
    def test_a_saddle_joins_the_corners_the_middle_sides_with(
            self, middle_high: bool) -> None:
        """Two corners above the level across the diagonal: joined
        through the middle of the cell when the middle is above too."""
        high, low = (9.0, 0.0) if middle_high else (1.0, -9.0)
        grid = np.array([[high, low], [low, high]])
        assert ((high + low) / 2.0 >= 0.5) is middle_high
        segments = iso_segments(grid, 0.5)
        assert segments.shape == (2, 2, 2)
        for segment in segments:
            middle = segment.mean(axis=0)
            nearest = (int(round(middle[0])), int(round(middle[1])))
            # each stroke cuts off one corner: a low one when the high
            # corners are joined, a high one when they are apart
            assert bool(grid[nearest] < 0.5) is middle_high


class TestAnRpCellNeedsAResolvedCurrentStep:
    """A plate resistance is the voltage step over the current step. A
    current step of a few counts of the reading is its quantisation:
    one count over 10 V reads as a megohm whatever the tube does."""

    def _rp(self, step_counts: float, base_ma: float = 12.29,
            ua_step: float = 10.0) -> float:
        """The Rp cell of two readings ``step_counts`` counts apart."""
        ia = np.array([[base_ma, base_ma + step_counts * IA_HW_SCALE],
                       [base_ma + 5.0, base_ma + 6.0]])
        _gm, rp = compute_gm_rp_grids([100.0, 100.0 + ua_step], [-2.0, -1.0],
                                      ia)
        return float(rp[0, 0])

    def test_the_floor_is_a_few_counts(self) -> None:
        assert 2 <= SLOPE_MIN_CURRENT_COUNTS <= 10
        assert IA_HW_SCALE == pytest.approx(0.01)

    @pytest.mark.parametrize("counts", range(0, SLOPE_MIN_CURRENT_COUNTS + 1))
    def test_a_step_within_the_floor_carries_no_value(
            self, counts: int) -> None:
        assert math.isnan(self._rp(counts))
        assert math.isnan(self._rp(-counts))

    def test_one_count_more_carries_one(self) -> None:
        counts = SLOPE_MIN_CURRENT_COUNTS + 1
        expected = 10.0 / (counts * IA_HW_SCALE)
        assert self._rp(counts) == pytest.approx(expected)
        assert math.isnan(self._rp(-counts))    # (a curve that falls has none)

    def test_the_count_is_read_through_float_noise(self) -> None:
        """12.34 - 12.29 is not 0.05 in binary; it is five counts."""
        for base in (12.29, 0.07, 33.33, 150.01):
            assert math.isnan(self._rp(SLOPE_MIN_CURRENT_COUNTS, base)), base
            assert not math.isnan(
                self._rp(SLOPE_MIN_CURRENT_COUNTS + 1, base)), base

    def test_a_steep_slope_is_untouched(self) -> None:
        assert self._rp(200.0) == pytest.approx(10.0 / 2.0)

    def test_mu_has_no_value_where_neither_curve_has_one(self) -> None:
        nodes, levels = [100.0, 110.0, 120.0], [-2.0, -1.0]
        ia = np.array([[10.00, 10.02, 12.0], [15.0, 15.02, 18.0]])
        _gm, rp = compute_gm_rp_grids(nodes, levels, ia)
        gm_mid, rp_mid = slopes_at_the_centres(nodes, levels, ia)
        assert np.isnan(rp[:, 0]).all() and math.isnan((gm_mid * rp_mid)[0, 0])
        assert not math.isnan((gm_mid * rp_mid)[0, 1])


class TestPercentileLevels:

    def test_the_ends_are_the_percentiles_of_the_values(self) -> None:
        grid = np.arange(101, dtype=float).reshape(1, 101)
        assert percentile_levels(grid, (5.0, 95.0)) == pytest.approx(
            (5.0, 95.0))
        assert percentile_levels(grid, (10.0, 50.0)) == pytest.approx(
            (10.0, 50.0))

    def test_cells_without_a_value_do_not_count(self) -> None:
        grid = np.full((4, 51), np.nan)
        grid[1, :] = np.arange(51, dtype=float) * 2.0
        assert percentile_levels(grid, (5.0, 95.0)) == pytest.approx(
            (5.0, 95.0))

    def test_a_map_without_values_has_no_scale(self) -> None:
        assert percentile_levels(np.full((3, 3), np.nan), (5.0, 95.0)) is None

    def test_an_outlier_does_not_stretch_the_scale(self) -> None:
        grid = np.full((1, 100), 10.0)
        grid[0, -1] = 1e6
        assert percentile_levels(grid, (5.0, 95.0)) == pytest.approx(
            (10.0, 10.0))


class TestTheScaleOfRpAndMu:

    def test_the_percentiles_are_five_and_ninety_five(self) -> None:
        assert HEATMAP_LEVEL_PERCENTILES == (5.0, 95.0)

    def test_both_maps_are_scaled_by_them_and_hold_what_was_computed(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        points = _scan()
        _draw_all(renderer, points)
        ia = np.array([[_ia_ma(ua, ug1) for ua in UA_NODES]
                       for ug1 in UG1_NODES])
        _gm, rp = compute_gm_rp_grids(UA_NODES, UG1_NODES, ia)
        gm_mid, rp_mid = slopes_at_the_centres(UA_NODES, UG1_NODES, ia)
        for image, grid in ((renderer.maps[CURVE_RP].image, rp),
                            (renderer.maps[CURVE_MU].image, gm_mid * rp_mid)):
            assert np.isfinite(grid).sum() > 10
            assert tuple(image.getLevels()) == pytest.approx(
                percentile_levels(grid, HEATMAP_LEVEL_PERCENTILES))
            shown = image.image.T
            both = np.isfinite(shown) & np.isfinite(grid)
            assert both.sum() > 10
            assert shown[both] == pytest.approx(grid[both])
            # some of what is shown lies past the top of the scale
            assert np.nanmax(shown) > image.getLevels()[1]

    def test_a_locked_scale_outranks_the_percentiles(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        _draw_all(renderer, _scan())
        renderer.set_heatmap_scale_locked(True)
        locked = tuple(renderer.maps[CURVE_RP].image.getLevels())
        _draw_all(renderer, _scan(ua_nodes=UA_NODES[:5]))
        assert tuple(renderer.maps[CURVE_RP].image.getLevels()) == pytest.approx(locked)


class TestGmAndRpBesideMuAreThoseItIsMadeOf:
    """The hint of the mu map names mu, Gm and Rp in one line; the mu
    curves are the rows and the columns of that map."""

    @staticmethod
    def _mu() -> np.ndarray:
        ia = np.array([[_ia_ma(ua, ug1) for ua in UA_NODES]
                       for ug1 in UG1_NODES])
        gm_mid, rp_mid = slopes_at_the_centres(UA_NODES, UG1_NODES, ia)
        return gm_mid * rp_mid

    def test_the_hint_multiplies_to_its_mu(self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        _draw_all(renderer, _scan())
        marker = renderer.maps[CURVE_MU].marker
        beside = {name: (grid, list(xs), list(ys))
                  for name, _unit, _fmt, grid, xs, ys in marker._aux}
        gm, rp = beside["Gm"], beside["Rp"]
        for grid, xs, ys in (gm, rp):
            assert (xs, ys) == (_mids(UA_NODES), _mids(UG1_NODES))
            assert grid.shape == marker._z_grid.shape
        both = np.isfinite(marker._z_grid)
        assert both.sum() > 20
        assert (gm[0] * rp[0])[both] == pytest.approx(marker._z_grid[both])

    @pytest.mark.parametrize("along", (CURVE_UA, CURVE_UG1))
    def test_the_curves_are_the_lines_of_the_map(
            self, qapp: QApplication, along: str) -> None:
        renderer = triode_renderer()
        renderer.render_curves(_scan(), y_param=CURVE_MU, x_param=along, series=SeriesShown(following={0}))
        mu = self._mu()
        rows = mu if along == CURVE_UA else mu.T
        nodes = _mids(UA_NODES if along == CURVE_UA else UG1_NODES)
        expected = [[(x, value) for x, value in zip(nodes, row)
                     if np.isfinite(value)] for row in rows]
        drawn = [list(zip(*item.getData()))
                 for item in renderer.curves_plot.listDataItems()
                 if item.getData()[0] is not None and len(item.getData()[0])]
        expected = sorted(line for line in expected if line)
        assert len(expected) >= 5
        assert len(drawn) == len(expected)
        for line, meant in zip(sorted(drawn), expected):
            assert np.array(line, dtype=float) == pytest.approx(
                np.array(meant))


class TestTheMapsOfARealScan:
    """The scans of the instrument itself: what the floor is for."""

    def _grids(self, name: str) -> Tuple[np.ndarray, np.ndarray, List[float]]:
        points = json.loads((FIXTURES / name).read_text(
            encoding="utf-8"))["points"]
        grid = build_ia_grid(points, UG1_CLUSTER_THR, UA_CLUSTER_THR)
        taken = grid["ua_vals"], grid["ug1_vals"], grid["ia_grid"]
        _gm, rp = compute_gm_rp_grids(*taken)
        gm_mid, rp_mid = slopes_at_the_centres(*taken)
        return rp, gm_mid * rp_mid, grid["ua_vals"]

    @pytest.mark.parametrize("name, mu_low, mu_high", [
        ("triode_6P1P_real.json", 7.0, 14.0),
        ("triode_EL84_ER_L1_real.json", 16.0, 27.0),
        ("triode_EL84_SOVTEK_L1_real.json", 16.0, 27.0),
    ])
    def test_the_mu_of_a_triode_connected_tube_is_its_mu(
            self, name: str, mu_low: float, mu_high: float) -> None:
        rp, mu, ua_vals = self._grids(name)
        values = mu[np.isfinite(mu)]
        assert values.size > 100
        low, middle = np.percentile(values, [5, 50])
        assert mu_low < middle < mu_high
        # the bulk of the map stands at the tube's mu: before the floor
        # a twentieth of it stood at a third of that and less
        assert low > 0.75 * middle
        largest_step = float(np.max(np.diff(ua_vals)))
        ceiling = largest_step / (
            (SLOPE_MIN_CURRENT_COUNTS + 1) * IA_HW_SCALE)
        assert np.nanmax(rp) <= ceiling * 1.001


class TestTheMapsStandOnTheirNodes:

    def _nodes_of_the_maps(self) -> Dict[str, Tuple[List[float], List[float]]]:
        return {
            CURVE_IA: (UA_NODES, UG1_NODES),
            CURVE_GM: (UA_NODES, _mids(UG1_NODES)),
            CURVE_RP: (_mids(UA_NODES), UG1_NODES),
            CURVE_MU: (_mids(UA_NODES), _mids(UG1_NODES)),
            CURVE_PA: (UA_NODES, UG1_NODES),
        }

    def test_every_map_is_covered(self, qapp: QApplication) -> None:
        assert set(triode_renderer().maps) == set(
            self._nodes_of_the_maps())

    def test_the_centre_of_a_pixel_is_the_node_it_shows(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        _draw_all(renderer, _scan())
        for key, image in ((key, heat_map.image) for key, heat_map in renderer.maps.items()):
            x_nodes, y_nodes = self._nodes_of_the_maps()[key]
            assert image.image.shape == (len(x_nodes), len(y_nodes)), key
            for i, j in ((0, 0), (len(x_nodes) - 1, len(y_nodes) - 1),
                         (2, 3)):
                assert _in_view(image, i + PIXEL_CENTRE, j + PIXEL_CENTRE) == (
                    pytest.approx((x_nodes[i], y_nodes[j]))), key

    def test_a_map_between_two_levels_has_their_distance_for_height(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        levels = [-6.0, -4.0]
        _draw_all(renderer, _scan(ug1_nodes=levels))
        image = renderer.maps[CURVE_GM].image
        assert image.image.shape[1] == 1
        bottom = _in_view(image, 0.0, 0.0)[1]
        top = _in_view(image, 0.0, 1.0)[1]
        assert (bottom, top) == pytest.approx((levels[0], levels[1]))

    def test_a_map_between_two_anode_steps_has_their_distance_for_width(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        steps, levels = [100.0, 150.0], [-6.0, -4.0]
        _draw_all(renderer, _scan(ua_nodes=steps, ug1_nodes=levels))
        # Rp stands between the anode steps; mu between both
        for image, rows in ((renderer.maps[CURVE_RP].image, len(levels)),
                            (renderer.maps[CURVE_MU].image, 1)):
            assert image.image.shape == (1, rows)
            left = _in_view(image, 0.0, 0.0)[0]
            right = _in_view(image, 1.0, 0.0)[0]
            assert (left, right) == pytest.approx((steps[0], steps[1]))
        bottom = _in_view(renderer.maps[CURVE_MU].image, 0.0, 0.0)[1]
        top = _in_view(renderer.maps[CURVE_MU].image, 0.0, 1.0)[1]
        assert (bottom, top) == pytest.approx((levels[0], levels[1]))


class TestTheIsoLineKeepsToTheData:

    def _line(self, items: list) -> List[pg.PlotCurveItem]:
        return [item for item in items if isinstance(item, pg.PlotCurveItem)]

    def test_the_scan_has_a_corner_it_did_not_measure(self) -> None:
        full, cut = _scan(), _scan(pa_stop_w=PA_LIMIT_W * 1.1)
        assert 0 < len(cut) < len(full)
        assert max(_pa_w(p["ua"], p["ug1"]) for p in cut) > PA_LIMIT_W

    def test_the_limit_is_drawn_where_the_dissipation_reaches_it(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        _draw_all(renderer, _scan(pa_stop_w=PA_LIMIT_W * 1.1),
                  pa_max=PA_LIMIT_W)
        (line,) = self._line(renderer.maps[CURVE_PA].marks)
        assert line in renderer.maps[CURVE_PA].plot.getPlotItem().items
        # strokes, each with its own two ends: a stroke is never joined
        # to the next across a cell that gave none
        assert line.opts["connect"] == "pairs"
        xs, ys = line.getData()
        assert len(xs) >= 4 and len(xs) % 2 == 0
        assert np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))
        for ua, ug1 in zip(xs, ys):
            assert UA_NODES[0] <= ua <= UA_NODES[-1]
            assert UG1_NODES[0] <= ug1 <= UG1_NODES[-1]
            assert _pa_w(ua, ug1) == pytest.approx(PA_LIMIT_W, rel=0.08)

    def test_a_limit_the_scan_never_reaches_draws_no_line(
            self, qapp: QApplication) -> None:
        """The curves stop short of the limit: all the map knows lies
        below it, and the unmeasured corner is no evidence of reaching
        it."""
        renderer = triode_renderer()
        stop = PA_LIMIT_W * 0.6
        points = _scan(pa_stop_w=stop)
        assert len(points) < len(_scan())
        _draw_all(renderer, points, pa_max=PA_LIMIT_W)
        assert self._line(renderer.maps[CURVE_PA].marks) == []

    def test_the_nominal_slope_is_drawn_through_measured_cells_only(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        points = _scan(pa_stop_w=PA_LIMIT_W * 1.1)
        slopes = [abs(_ia_ma(ua, hi) - _ia_ma(ua, lo)) / (hi - lo)
                  for ua in UA_NODES
                  for lo, hi in zip(UG1_NODES, UG1_NODES[1:])
                  if _pa_w(ua, hi) <= PA_LIMIT_W * 1.1]
        nominal = float(np.median(slopes))
        _draw_all(renderer, points, nominal_s=nominal)
        (line,) = self._line(renderer.maps[CURVE_GM].marks)
        xs, ys = line.getData()
        assert np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))
        measured = {(p["ua"], p["ug1"]) for p in points}
        for k in range(0, len(xs), 2):
            ua = (xs[k] + xs[k + 1]) / 2.0
            ug1 = (ys[k] + ys[k + 1]) / 2.0
            below = max(v for v in UG1_NODES if v <= ug1)
            above = min(v for v in UG1_NODES if v > ug1)
            left = max(v for v in UA_NODES if v <= ua)
            assert (left, below) in measured and (left, above) in measured

    def test_the_nominal_slope_stands_between_the_levels_it_was_read_off(
            self, qapp: QApplication) -> None:
        """A current quadratic in the grid voltage: the slope between
        two levels is that of their middle, ``Ug1 + 10`` mA/V, and the
        line of a given slope is a horizontal cut at the grid voltage
        where the tube has it — not half a level lower."""
        renderer = triode_renderer()
        points = [{"ua": ua, "ug1": ug1, "series_id": 0,
                   "ia": 0.5 * (ug1 + 10.0) ** 2}
                  for ug1 in UG1_NODES for ua in UA_NODES]
        nominal = 4.25
        _draw_all(renderer, points, nominal_s=nominal)
        (line,) = self._line(renderer.maps[CURVE_GM].marks)
        xs, ys = line.getData()
        assert ys == pytest.approx(nominal - 10.0)
        assert min(xs) == pytest.approx(UA_NODES[0])
        assert max(xs) == pytest.approx(UA_NODES[-1])

    def test_the_line_leaves_with_the_next_map(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        cut = _scan(pa_stop_w=PA_LIMIT_W * 1.1)
        _draw_all(renderer, cut, pa_max=PA_LIMIT_W)
        (first,) = self._line(renderer.maps[CURVE_PA].marks)
        _draw_all(renderer, cut, pa_max=PA_LIMIT_W)
        (second,) = self._line(renderer.maps[CURVE_PA].marks)
        assert first is not second
        on_the_plot = renderer.maps[CURVE_PA].plot.getPlotItem().items
        assert first not in on_the_plot and second in on_the_plot

    def test_the_line_does_not_move_the_view(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        _draw_all(renderer, _scan(pa_stop_w=PA_LIMIT_W * 1.1),
                  pa_max=PA_LIMIT_W)
        (line,) = self._line(renderer.maps[CURVE_PA].marks)
        box = renderer.maps[CURVE_PA].plot.getPlotItem().getViewBox()
        assert line not in box.addedItems

    def test_between_uneven_nodes_it_stands_at_the_voltage_of_the_level(
            self, qapp: QApplication) -> None:
        """The dissipation of a flat current depends on Ua alone: the
        line is a vertical cut at the Ua where it reaches the limit —
        wherever the nodes on both sides of it stand."""
        renderer = triode_renderer()
        current_ma, limit_w = 20.0, 2.5
        points = [{"ua": ua, "ug1": ug1, "ia": current_ma, "series_id": 0}
                  for ug1 in UG1_NODES for ua in GAPPED_UA]
        renderer.render_pa_map(points, lambda _points: 0.0, pa_max=limit_w)
        (line,) = self._line(renderer.maps[CURVE_PA].marks)
        xs, ys = line.getData()
        assert xs == pytest.approx(limit_w * 1000.0 / current_ma)
        assert min(ys) == pytest.approx(UG1_NODES[0])
        assert max(ys) == pytest.approx(UG1_NODES[-1])


class TestTheLineOfALevelOnItsPlot:
    """The line a level makes on a map: its place among the other things
    drawn there, and its end."""

    @staticmethod
    def _line_at_half(widget: pg.PlotWidget) -> HeatMap:
        """The current halfway from nothing to 1 mA between 100 and 200 V."""
        ua, ug1 = [100.0, 200.0], [-4.0, -2.0]
        heat_map = HeatMap(CURVE_IA, widget, pg.ImageItem())
        heat_map.draw_a_limit(Picture(
            np.array([[0.0, 1.0], [0.0, 1.0]]), ua, ug1, map_levels(ua, ug1)), 0.5, "half")
        return heat_map

    def test_it_lies_over_the_map_and_under_the_operating_point(
            self, qapp: QApplication) -> None:
        widget = pg.PlotWidget()
        line, _name = self._line_at_half(widget).marks
        marks = draw_qpoint_on_heatmap(widget, {
            "ua_0": 150.0, "ug1_0": -3.0, "pt_neg": {"ua": 180.0, "ug1": -4.0},
            "pt_pos": {"ua": 120.0, "ug1": -2.0}})
        assert line.getData()[0] == pytest.approx([150.0, 150.0])
        assert marks and pg.ImageItem().zValue() < line.zValue() < min(
            mark.zValue() for mark in marks)
        widget.close()

    def test_it_goes_with_the_render_that_drew_it(self, qapp: QApplication) -> None:
        widget = pg.PlotWidget()
        heat_map = self._line_at_half(widget)
        line, name = heat_map.marks
        items = widget.getPlotItem().items
        assert line in items and name in items
        heat_map.clear()
        assert heat_map.marks == [] and line not in items and name not in items
        widget.close()


class TestAMapWithUnevenCells:
    """A scan with extra points between its steps, a scan that lacks a
    step: every cell is drawn around the voltage it was measured at."""

    def _shown_at(self, image: pg.ImageItem, x: float, y: float) -> float:
        at = image.mapFromParent(QPointF(x, y))
        return float(image.image[int(at.x()), int(at.y())])

    @pytest.mark.parametrize("ua_nodes", [REFINED_UA, GAPPED_UA])
    def test_the_value_of_a_node_is_shown_at_its_voltages(
            self, qapp: QApplication, ua_nodes: List[float]) -> None:
        renderer = triode_renderer()
        points = [{"ua": ua, "ug1": ug1, "series_id": 0,
                   "ia": 3.0 * ua + 7.0 * ug1 + 100.0}
                  for ug1 in UG1_NODES for ua in ua_nodes]
        renderer.render_contour(points, lambda _points: 0.0)
        image = renderer.maps[CURVE_IA].image
        assert image.image.shape[0] > len(ua_nodes)
        for ua in ua_nodes:
            for ug1 in (UG1_NODES[0], UG1_NODES[3], UG1_NODES[-1]):
                assert self._shown_at(image, ua, ug1) == pytest.approx(
                    3.0 * ua + 7.0 * ug1 + 100.0), (ua, ug1)

    def test_a_cell_ends_halfway_to_its_neighbour(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        points = [{"ua": ua, "ug1": ug1, "series_id": 0, "ia": ua}
                  for ug1 in UG1_NODES for ua in GAPPED_UA]
        renderer.render_contour(points, lambda _points: 0.0)
        image = renderer.maps[CURVE_IA].image
        ug1 = UG1_NODES[2]
        # 100 V and 150 V are neighbours across the missing step: the
        # cell of each reaches to 125 V
        assert self._shown_at(image, 123.0, ug1) == pytest.approx(100.0)
        assert self._shown_at(image, 127.0, ug1) == pytest.approx(150.0)
        # 75 V and 100 V are a regular step apart
        assert self._shown_at(image, 86.0, ug1) == pytest.approx(75.0)
        assert self._shown_at(image, 89.0, ug1) == pytest.approx(100.0)

    def test_the_map_covers_its_end_cells(self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        points = [{"ua": ua, "ug1": ug1, "series_id": 0, "ia": ua}
                  for ug1 in UG1_NODES for ua in REFINED_UA]
        renderer.render_contour(points, lambda _points: 0.0)
        image = renderer.maps[CURVE_IA].image
        left = _in_view(image, 0.0, 0.0)[0]
        right = _in_view(image, float(image.image.shape[0]), 0.0)[0]
        edges = cell_edges(REFINED_UA)
        assert (left, right) == pytest.approx((edges[0], edges[-1]))

    def test_every_map_is_drawn_the_same_way(
            self, qapp: QApplication) -> None:
        renderer = triode_renderer()
        points = [{"ua": ua, "ug1": ug1, "series_id": 0,
                   "ia": _ia_ma(ua + 60.0, ug1)}
                  for ug1 in UG1_NODES for ua in GAPPED_UA]
        _draw_all(renderer, points)
        x_nodes = {CURVE_IA: GAPPED_UA, CURVE_GM: GAPPED_UA,
                   CURVE_PA: GAPPED_UA, CURVE_RP: _mids(GAPPED_UA),
                   CURVE_MU: _mids(GAPPED_UA)}
        images = {key: heat_map.image for key, heat_map in renderer.maps.items()}
        assert set(images) == set(x_nodes)
        for key, image in images.items():
            edges = cell_edges(x_nodes[key])
            left = _in_view(image, 0.0, 0.0)[0]
            right = _in_view(image, float(image.image.shape[0]), 0.0)[0]
            assert (left, right) == pytest.approx((edges[0], edges[-1])), key
            assert image.image.shape[0] > len(x_nodes[key]), key
