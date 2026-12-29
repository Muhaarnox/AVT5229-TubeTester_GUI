"""A curve is known between its measured points: the maps and the
slices read it there instead of showing a hole.

A scan ends a curve short of a limit at a voltage of its own, and a
refined curve carries points the others do not. The maps took every
anode voltage any curve was measured at for a column, and a curve
without a point there showed a hole in the middle of what was measured;
Transfer took the same voltages for slices, and a slice at a voltage of
one curve was a single point. Now a curve gives the point of the
straight line between its two measured neighbours, never past its ends,
and a family is sliced only where most of its curves were measured.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pytest

import pyqtgraph as pg
from PySide6.QtCore import QPointF

import app.export_manager as export_manager
from app.plot_manager import PlotManager
from app.plotting import PlotRenderer, curve_families, heat_map
from app.plotting.line_plot import SeriesShown
from lm19.constants import (
    IA_HW_SCALE,
    IA_RANGE_20MA,
    SLOPE_MIN_CURRENT_COUNTS,
    UA_CLUSTER_THR,
)
from lm19.plotting import grids
from lm19.curve_data import CURVE_GM, CURVE_IA, CURVE_MU, CURVE_PA, CURVE_RP
from lm19.plotting.grids import (
    BETWEEN_KEY,
    build_ia_grid,
    build_ia_grid_averaged,
    build_pa_grid,
    compute_gm_rp_grids,
    curves_of,
    fill_along_ua,
    shared_ua_levels,
    slice_points,
)
from lm19.utracer_export import (
    STAT_POINTS_LEFT_OUT,
    format_utd,
    points_of_the_matrix,
    utd_matrix_shape,
    UTD_OUTPUT,
)
from tests._plots import curves_on, triode_renderer

# ── module local constants ──
MU = 8.0
PERVEANCE = 0.05
MW_PER_W = 1000.0
# Each curve at voltages of its own, on top of a grid of 50 / 100 / 150
# / 200 V: one lacks a grid step, one carries a point the others do not,
# one ends short of the grid at a voltage of its own.
CURVE_LACKING_A_STEP = -6.0
CURVE_WITH_A_POINT_OF_ITS_OWN = -4.0
CURVE_ENDING_SHORT = -2.0
UA_OF_THE_CURVES = {
    CURVE_LACKING_A_STEP: [50.0, 150.0, 200.0],
    CURVE_WITH_A_POINT_OF_ITS_OWN: [50.0, 100.0, 150.0, 170.0, 200.0],
    CURVE_ENDING_SHORT: [50.0, 100.0, 130.0],
}
EVERY_UA = [50.0, 100.0, 130.0, 150.0, 170.0, 200.0]
SHARED_UA = [50.0, 100.0, 150.0, 200.0]
SCREEN_V = 250.0


def _ia_ma(ua: float, ug1: float) -> float:
    drive = ug1 + ua / MU
    return PERVEANCE * drive ** 1.5 * 10.0 if drive > 0 else 0.0


def _point(ua: float, ug1: float, **more: float) -> Dict:
    return {"ua": ua, "ug1": ug1, "ia": _ia_ma(ua, ug1), "series_id": 0,
            **more}


def _scan(**more: float) -> List[Dict]:
    """The three curves, in an order that is not that of the voltages."""
    points = [_point(ua, ug1, **more)
              for ug1, uas in UA_OF_THE_CURVES.items() for ua in uas]
    return points[::-1]


def _on_the_line(ug1: float, below: float, above: float, ua: float) -> float:
    """The current of the straight line between two measured points."""
    share = (ua - below) / (above - below)
    return _ia_ma(below, ug1) + share * (_ia_ma(above, ug1)
                                         - _ia_ma(below, ug1))


def _cell(grid: Dict, key: str, ug1: float, ua: float) -> float:
    row = grid["ug1_vals"].index(ug1)
    column = grid["ua_vals"].index(ua)
    return float(grid[key][row, column])


class TestARowIsFilledBetweenItsMeasuredCells:

    def test_a_cell_between_takes_the_line_by_voltage_not_by_index(
        self,
    ) -> None:
        """Uneven steps: the middle column of three is a quarter of the
        way, not a half."""
        filled, measured = fill_along_ua(
            [0.0, 5.0, 20.0], np.array([[1.0, np.nan, 5.0]]))
        assert filled[0].tolist() == pytest.approx([1.0, 2.0, 5.0])
        assert measured[0].tolist() == [True, False, True]

    def test_nothing_is_added_past_either_end(self) -> None:
        row = np.array([[np.nan, 2.0, np.nan, 4.0, np.nan, np.nan]])
        filled, _measured = fill_along_ua(
            [0.0, 10.0, 20.0, 30.0, 40.0, 50.0], row)
        assert math.isnan(filled[0, 0])
        assert filled[0, 1:4].tolist() == pytest.approx([2.0, 3.0, 4.0])
        assert math.isnan(filled[0, 4]) and math.isnan(filled[0, 5])

    def test_a_row_of_one_point_stays_a_point(self) -> None:
        filled, measured = fill_along_ua(
            [0.0, 10.0, 20.0], np.array([[np.nan, 7.0, np.nan]]))
        assert np.isnan(filled[0]).tolist() == [True, False, True]
        assert measured[0].tolist() == [False, True, False]

    def test_the_measured_cells_and_the_grid_given_are_untouched(
        self,
    ) -> None:
        given = np.array([[1.0, np.nan, 9.0], [np.nan, 4.0, 6.0]])
        before = given.copy()
        filled, _measured = fill_along_ua([0.0, 10.0, 30.0], given)
        assert np.array_equal(given, before, equal_nan=True)
        assert filled[0, 0] == 1.0 and filled[0, 2] == 9.0
        assert filled[1, 1] == 4.0 and filled[1, 2] == 6.0

    def test_each_row_is_filled_from_its_own_cells(self) -> None:
        filled, _measured = fill_along_ua(
            [0.0, 10.0, 20.0],
            np.array([[0.0, np.nan, 10.0], [100.0, np.nan, 300.0]]))
        assert filled[:, 1].tolist() == pytest.approx([5.0, 200.0])


class TestTheGridOfAMapHasNoHolesInACurve:

    def test_the_columns_are_every_voltage_measured(self) -> None:
        assert build_ia_grid(_scan())["ua_vals"] == EVERY_UA

    @pytest.mark.parametrize("build", [build_ia_grid, build_ia_grid_averaged])
    def test_a_curve_reads_the_line_at_the_voltage_of_another(
        self, build,
    ) -> None:
        grid = build(_scan())
        for ug1, below, above, ua in (
                (CURVE_LACKING_A_STEP, 50.0, 150.0, 100.0),
                (CURVE_LACKING_A_STEP, 50.0, 150.0, 130.0),
                (CURVE_LACKING_A_STEP, 150.0, 200.0, 170.0),
                (CURVE_WITH_A_POINT_OF_ITS_OWN, 100.0, 150.0, 130.0)):
            assert _cell(grid, "ia_grid", ug1, ua) == pytest.approx(
                _on_the_line(ug1, below, above, ua)), (ug1, ua)
            assert not _cell(grid, "measured", ug1, ua)

    @pytest.mark.parametrize("build", [build_ia_grid, build_ia_grid_averaged])
    def test_a_measured_cell_holds_what_was_measured(self, build) -> None:
        grid = build(_scan())
        for ug1, uas in UA_OF_THE_CURVES.items():
            for ua in uas:
                assert _cell(grid, "ia_grid", ug1, ua) == pytest.approx(
                    _ia_ma(ua, ug1))
                assert _cell(grid, "measured", ug1, ua)

    @pytest.mark.parametrize(
        "build, key", [(build_ia_grid, "ia_grid"),
                       (build_ia_grid_averaged, "ia_grid"),
                       (build_pa_grid, "pa_grid")])
    def test_a_curve_is_not_carried_past_its_end(self, build, key) -> None:
        grid = build(_scan())
        for ua in (150.0, 170.0, 200.0):
            assert math.isnan(_cell(grid, key, CURVE_ENDING_SHORT, ua)), ua

    def test_the_power_between_is_that_of_the_current_between(self) -> None:
        """Not the line between two powers: the voltage of the column
        times the current the line gives there."""
        grid = build_pa_grid(_scan())
        ia = _on_the_line(CURVE_LACKING_A_STEP, 50.0, 150.0, 130.0)
        assert _cell(grid, "pa_grid", CURVE_LACKING_A_STEP, 130.0) == (
            pytest.approx(130.0 * ia / MW_PER_W))
        between_powers = (
            50.0 * _ia_ma(50.0, CURVE_LACKING_A_STEP)
            + 0.8 * (150.0 * _ia_ma(150.0, CURVE_LACKING_A_STEP)
                     - 50.0 * _ia_ma(50.0, CURVE_LACKING_A_STEP))) / MW_PER_W
        assert between_powers != pytest.approx(130.0 * ia / MW_PER_W)
        assert not _cell(grid, "measured", CURVE_LACKING_A_STEP, 130.0)

    def test_a_measured_power_is_that_of_the_readings(self) -> None:
        grid = build_pa_grid(_scan())
        assert _cell(grid, "pa_grid", CURVE_ENDING_SHORT, 130.0) == (
            pytest.approx(130.0 * _ia_ma(130.0, CURVE_ENDING_SHORT)
                          / MW_PER_W))

    def test_a_reading_off_the_level_keeps_its_own_voltage(self) -> None:
        """A point read at 131 V stands in the column of 130 V; its
        power is that of 131 V — the cell was measured, not computed."""
        read_ua = 131.0
        points = _scan() + [_point(read_ua, CURVE_WITH_A_POINT_OF_ITS_OWN)]
        grid = build_pa_grid(points)
        assert 131.0 not in grid["ua_vals"]
        assert _cell(grid, "pa_grid", CURVE_WITH_A_POINT_OF_ITS_OWN,
                     130.0) == pytest.approx(
            read_ua * _ia_ma(read_ua, CURVE_WITH_A_POINT_OF_ITS_OWN)
            / MW_PER_W)
        assert _cell(grid, "measured", CURVE_WITH_A_POINT_OF_ITS_OWN, 130.0)


class TestThePlateResistanceIsThatOfTheMeasuredLine:
    """Between two measured points a curve is one line, however many
    columns of other curves cross it: its slope is one, and it is the
    current step between the measured points that has to be resolved."""

    FLOOR_MA = SLOPE_MIN_CURRENT_COUNTS * IA_HW_SCALE
    UA = [100.0, 110.0, 150.0]

    def _grids(self, step_ma: float) -> Tuple[np.ndarray, np.ndarray]:
        """A curve measured at 100 and 150 V, ``step_ma`` apart, with a
        column of another curve at 110 V; that other curve below it."""
        raw = np.array([[10.0, np.nan, 10.0 + step_ma],
                        [20.0, 21.0, 25.0]])
        return fill_along_ua(self.UA, raw)

    def test_both_cells_of_the_line_carry_its_slope(self) -> None:
        step = 1.6 * self.FLOOR_MA
        filled, measured = self._grids(step)
        _gm, rp = compute_gm_rp_grids(self.UA, [-4.0, -2.0], filled, measured)
        assert rp[0].tolist() == pytest.approx([50.0 / step, 50.0 / step])

    def test_the_step_judged_is_that_of_the_measured_points(self) -> None:
        """The step between two columns of the line is a fifth and four
        fifths of it: judged alone the first would carry no value."""
        step = 1.6 * self.FLOOR_MA
        filled, measured = self._grids(step)
        assert filled[0, 1] - filled[0, 0] < self.FLOOR_MA < step
        _gm, by_columns = compute_gm_rp_grids(self.UA, [-4.0, -2.0], filled)
        assert math.isnan(by_columns[0, 0])
        _gm, rp = compute_gm_rp_grids(self.UA, [-4.0, -2.0], filled, measured)
        assert not math.isnan(rp[0, 0])

    def test_a_line_within_the_floor_carries_no_value(self) -> None:
        filled, measured = self._grids(self.FLOOR_MA)
        _gm, rp = compute_gm_rp_grids(self.UA, [-4.0, -2.0], filled, measured)
        assert np.isnan(rp[0]).all()

    def test_one_count_above_the_floor_carries_one(self) -> None:
        step = self.FLOOR_MA + IA_HW_SCALE
        filled, measured = self._grids(step)
        _gm, rp = compute_gm_rp_grids(self.UA, [-4.0, -2.0], filled, measured)
        assert rp[0].tolist() == pytest.approx([50.0 / step, 50.0 / step])

    def test_a_curve_measured_at_every_column_is_as_before(self) -> None:
        filled, measured = self._grids(2.0)
        _gm, with_mask = compute_gm_rp_grids(
            self.UA, [-4.0, -2.0], filled, measured)
        _gm, without = compute_gm_rp_grids(self.UA, [-4.0, -2.0], filled)
        assert with_mask[1].tolist() == pytest.approx(without[1].tolist())
        assert with_mask[1].tolist() == pytest.approx([10.0, 10.0])

    def test_the_transconductance_reads_the_cell_between(self) -> None:
        filled, measured = self._grids(2.0)
        gm, _rp = compute_gm_rp_grids(self.UA, [-4.0, -2.0], filled, measured)
        assert gm[0, 1] == pytest.approx((21.0 - filled[0, 1]) / 2.0)


class TestWhereAFamilyIsSliced:

    def test_the_levels_most_curves_were_measured_at(self) -> None:
        assert shared_ua_levels(_scan()) == SHARED_UA

    def test_a_voltage_of_one_curve_of_three_is_not_a_level(self) -> None:
        assert 130.0 not in shared_ua_levels(_scan())

    def test_exactly_half_of_the_curves_is_not_most(self) -> None:
        """170 V: two curves run past, one was measured there."""
        passing = [ug1 for ug1, uas in UA_OF_THE_CURVES.items()
                   if uas[0] <= 170.0 <= uas[-1]]
        assert len(passing) == 2
        assert 170.0 not in shared_ua_levels(_scan())

    def test_two_of_three_is(self) -> None:
        """100 V: the curve that lacks the step runs past it."""
        assert 100.0 in shared_ua_levels(_scan())

    def test_curves_that_ended_before_a_voltage_have_no_say_at_it(
        self,
    ) -> None:
        """150 and 200 V: the short curve ended at 130 V."""
        levels = shared_ua_levels(_scan())
        assert 150.0 in levels and 200.0 in levels

    def test_the_end_of_the_only_curve_reaching_it_is_a_level(self) -> None:
        longer = _scan() + [_point(240.0, CURVE_LACKING_A_STEP)]
        assert shared_ua_levels(longer)[-1] == 240.0

    def test_but_not_one_asked_to_be_passed_by_several_curves(self) -> None:
        """A slice along Ug1 needs two curves: 240 V has one; with three
        asked for, 150 and 200 V — which the short curve does not reach
        — go as well."""
        longer = _scan() + [_point(240.0, CURVE_LACKING_A_STEP)]
        assert shared_ua_levels(longer, at_least=2) == SHARED_UA
        assert shared_ua_levels(longer, at_least=3) == [50.0, 100.0]

    def test_readings_of_one_voltage_are_one_level(self) -> None:
        noisy = [dict(p, ua=p["ua"] + (0.4 if i % 2 else -0.4))
                 for i, p in enumerate(_scan())]
        assert len(shared_ua_levels(noisy)) == len(SHARED_UA)

    def test_curves_without_a_common_grid_are_sliced_at_the_longest(
        self,
    ) -> None:
        own = {-6.0: [40.0, 90.0, 140.0, 190.0],
               -4.0: [55.0, 105.0, 155.0],
               -2.0: [70.0, 120.0]}
        points = [_point(ua, ug1) for ug1, uas in own.items() for ua in uas]
        assert shared_ua_levels(points) == own[-6.0]

    def test_no_points_no_levels(self) -> None:
        assert shared_ua_levels([]) == []

    def test_the_curves_are_the_grid_levels_in_the_order_of_ua(self) -> None:
        curves = curves_of(_scan())
        assert sorted(curves) == sorted(UA_OF_THE_CURVES)
        for ug1, uas in UA_OF_THE_CURVES.items():
            assert [p["ua"] for p in curves[ug1]] == uas


class TestThePointOfACurveBetweenTwoMeasured:

    def _added(self, points: List[Dict], levels: List[float]) -> List[Dict]:
        return [p for p in slice_points(points, levels)
                if p.get(BETWEEN_KEY)]

    def test_each_curve_passing_a_level_without_a_point_gets_one(
        self,
    ) -> None:
        added = self._added(_scan(), SHARED_UA)
        assert [(p["ug1"], p["ua"]) for p in added] == [
            (CURVE_LACKING_A_STEP, 100.0)]

    def test_it_reads_the_line_between_its_neighbours(self) -> None:
        points = _scan(ug2=SCREEN_V)
        for point in points:
            point["ig2"] = point["ia"] / 7.0
            point["ug2"] = point["ua"] + 3.0
        (added,) = self._added(points, [100.0])
        assert added["ua"] == 100.0
        assert added["ia"] == pytest.approx(
            _on_the_line(CURVE_LACKING_A_STEP, 50.0, 150.0, 100.0))
        assert added["ig2"] == pytest.approx(added["ia"] / 7.0)
        assert added["ug2"] == pytest.approx(103.0)
        assert added["ug1"] == pytest.approx(CURVE_LACKING_A_STEP)

    def test_the_share_is_that_of_the_voltage(self) -> None:
        added = [p for p in self._added(_scan(), [130.0])
                 if p["ug1"] == CURVE_LACKING_A_STEP]
        assert len(added) == 1
        assert added[0]["ia"] == pytest.approx(
            _on_the_line(CURVE_LACKING_A_STEP, 50.0, 150.0, 130.0))
        assert added[0]["ia"] != pytest.approx(
            (_ia_ma(50.0, CURVE_LACKING_A_STEP)
             + _ia_ma(150.0, CURVE_LACKING_A_STEP)) / 2.0)

    def test_nothing_past_the_end_of_a_curve(self) -> None:
        added = self._added(_scan(), [170.0, 200.0, 30.0])
        assert CURVE_ENDING_SHORT not in {p["ug1"] for p in added}
        assert 30.0 not in {p["ua"] for p in added}

    def test_a_measured_level_gets_no_second_point(self) -> None:
        assert self._added(_scan(), [50.0, 150.0, 200.0]) == []

    def test_the_series_of_the_curve_is_kept_and_the_range_is_not(
        self,
    ) -> None:
        points = [dict(p, series_id=3, ia_range=IA_RANGE_20MA)
                  for p in _scan()]
        (added,) = self._added(points, [100.0])
        assert added["series_id"] == 3
        assert "ia_range" not in added

    def test_a_point_measured_there_is_given_as_it_is(self) -> None:
        points = _scan()
        before = [dict(p) for p in points]
        out = slice_points(points, SHARED_UA)
        assert points == before
        assert not any(p.get(BETWEEN_KEY) for p in points)
        measured = [p for p in out if not p.get(BETWEEN_KEY)]
        assert all(any(p is own for own in points) for p in measured)
        # (what stands at a voltage of one curve is on no slice)
        assert sorted((p["ug1"], p["ua"]) for p in measured) == sorted(
            (p["ug1"], p["ua"]) for p in points if p["ua"] in SHARED_UA)


def _shown_at(image: pg.ImageItem, ua: float, ug1: float) -> float:
    """What a map shows at a point of its plot."""
    shown = image.image
    rect = image.mapRectToParent(image.boundingRect())
    column = int((ua - rect.left()) / rect.width() * shown.shape[0])
    row = int((ug1 - rect.top()) / rect.height() * shown.shape[1])
    return float(shown[column, row])


@pytest.mark.usefixtures("qapp")
class TestTheMapsShowACurveBetweenItsPoints:

    def test_the_current_map_has_no_hole_at_the_voltage_of_another(
        self,
    ) -> None:
        renderer = triode_renderer()
        renderer.render_contour(_scan(), lambda _points: 0.0)
        for ug1, below, above, ua in (
                (CURVE_LACKING_A_STEP, 50.0, 150.0, 130.0),
                (CURVE_WITH_A_POINT_OF_ITS_OWN, 100.0, 150.0, 130.0)):
            assert _shown_at(renderer.maps[CURVE_IA].image, ua, ug1) == (
                pytest.approx(_on_the_line(ug1, below, above, ua)))

    def test_the_power_map_has_none_either(self) -> None:
        renderer = triode_renderer()
        renderer.render_pa_map(_scan(), lambda _points: 0.0)
        ia = _on_the_line(CURVE_LACKING_A_STEP, 50.0, 150.0, 130.0)
        assert _shown_at(
            renderer.maps[CURVE_PA].image, 130.0, CURVE_LACKING_A_STEP) == (
                pytest.approx(130.0 * ia / MW_PER_W))

    def test_past_the_end_of_a_curve_the_map_stays_empty(self) -> None:
        renderer = triode_renderer()
        renderer.render_contour(_scan(), lambda _points: 0.0)
        assert math.isnan(
            _shown_at(renderer.maps[CURVE_IA].image, 200.0, CURVE_ENDING_SHORT))

    @pytest.mark.parametrize("module", [heat_map, curve_families])
    def test_the_slopes_are_asked_for_with_the_measured_cells(
        self, module, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Without them the plate resistance is judged column by column
        and a curve crossed by the columns of others loses it."""
        asked = []

        def watched(real):
            def spy(ua_vals, ug1_vals, ia_grid, measured=None, **more):
                asked.append(measured)
                return real(ua_vals, ug1_vals, ia_grid, measured, **more)
            return spy

        for name in ("compute_gm_rp_grids", "slopes_at_the_centres"):
            monkeypatch.setattr(module, name, watched(getattr(module, name)))
        renderer = triode_renderer()
        if module is heat_map:
            renderer.render_gm_rp(_scan(), lambda _points: 0.0)
        else:
            for quantity in (CURVE_GM, CURVE_MU):
                renderer.render_curves(_scan(), y_param=quantity, x_param="Ua", series=SeriesShown(following={0}))
        expected = build_ia_grid(_scan())["measured"]
        assert len(asked) == 2
        assert all(cells is not None and np.array_equal(cells, expected)
                   for cells in asked)
        assert not expected.all(), "the scan has cells between"


@pytest.mark.usefixtures("qapp")
class TestTheMarkerOfAMapSaysWhatWasNotMeasured:

    BETWEEN = (130.0, CURVE_LACKING_A_STEP)
    MEASURED = (150.0, CURVE_LACKING_A_STEP)
    PAST_THE_END = (200.0, CURVE_ENDING_SHORT)

    def _markers(self) -> Dict[str, object]:
        renderer = triode_renderer()
        renderer.render_contour(_scan(), lambda _points: 0.0)
        renderer.render_pa_map(_scan(), lambda _points: 0.0)
        return {"contour": renderer.maps[CURVE_IA].marker,
                "pa": renderer.maps[CURVE_PA].marker, "renderer": renderer}

    @pytest.mark.parametrize("name", ["contour", "pa"])
    def test_a_cell_read_between_two_points_is_told(self, name: str) -> None:
        marker = self._markers()[name]
        assert marker.reads_between_points(*self.BETWEEN)

    @pytest.mark.parametrize("name", ["contour", "pa"])
    def test_a_measured_cell_is_not(self, name: str) -> None:
        marker = self._markers()[name]
        assert not marker.reads_between_points(*self.MEASURED)

    @pytest.mark.parametrize("name", ["contour", "pa"])
    def test_nor_is_a_cell_without_a_value(self, name: str) -> None:
        """Past the end of a curve nothing is read between anything."""
        marker = self._markers()[name]
        assert not marker.reads_between_points(*self.PAST_THE_END)

    def test_the_tooltip_says_it_in_words(self) -> None:
        from i18n_setup import t

        made = self._markers()
        marker = made["contour"]
        said = t('plot.Between_points')
        assert said and said != 'plot.Between_points'
        marker._show_at(*self.BETWEEN, 1.0)
        assert said in marker.mark.tooltip.text()
        marker._show_at(*self.MEASURED, 1.0)
        assert said not in marker.mark.tooltip.text()

    def test_a_new_grid_forgets_the_cells_of_the_old_one(self) -> None:
        marker = self._markers()["contour"]
        marker.set_grid(np.ones((3, 6)), EVERY_UA, sorted(UA_OF_THE_CURVES))
        assert not marker.reads_between_points(*self.BETWEEN)

    def test_a_marker_without_the_cells_says_nothing(self) -> None:
        marker = self._markers()["contour"]
        marker.set_measured(None)
        assert not marker.reads_between_points(*self.BETWEEN)
        marker.clear()
        assert not marker.reads_between_points(*self.BETWEEN)


def _hover(marker: object, plot: pg.PlotWidget, ua: float, ug1: float) -> bool:
    """Move the mouse over a point of a map; whether the marker shows."""
    marker.mark.hide()
    view = plot.getPlotItem().vb
    marker._on_mouse_move([view.mapViewToScene(QPointF(ua, ug1))])
    return marker.mark.visible


@pytest.mark.usefixtures("qapp")
class TestAMarkerReadsOnlyWhatItsCellHolds:
    """A marker over a cell without a value used to show the value of a
    neighbouring cell — a current, a slope, a power where nothing was
    measured."""

    PAST_THE_END = (200.0, CURVE_ENDING_SHORT)
    MEASURED = (150.0, CURVE_LACKING_A_STEP)
    BETWEEN = (130.0, CURVE_LACKING_A_STEP)

    def _drawn(self) -> PlotRenderer:
        renderer = triode_renderer()
        for plot in (renderer.contour_plot, renderer.maps[CURVE_PA].plot,
                     renderer.maps[CURVE_GM].plot, renderer.maps[CURVE_RP].plot):
            plot.resize(640, 480)
        renderer.render_contour(_scan(), lambda _points: 0.0)
        renderer.render_gm_rp(_scan(), lambda _points: 0.0)
        renderer.render_pa_map(_scan(), lambda _points: 0.0)
        for plot in (renderer.contour_plot, renderer.maps[CURVE_PA].plot,
                     renderer.maps[CURVE_GM].plot, renderer.maps[CURVE_RP].plot):
            plot.setRange(xRange=(40.0, 210.0), yRange=(-7.0, -1.0),
                          padding=0.0)
        return renderer

    def test_the_grids_of_the_markers_are_those_the_maps_show(self) -> None:
        renderer = self._drawn()
        column, row = EVERY_UA.index(200.0), sorted(
            UA_OF_THE_CURVES).index(CURVE_ENDING_SHORT)
        for marker in (renderer.maps[CURVE_IA].marker, renderer.maps[CURVE_PA].marker):
            assert math.isnan(marker._z_grid[row, column])
        derived = (renderer.maps[CURVE_GM].marker, renderer.maps[CURVE_RP].marker,
                   renderer.maps[CURVE_MU].marker)
        for marker in derived:
            assert np.isnan(marker._z_grid).any()
            assert marker._aux
            for _name, _unit, _fmt, grid, _x, _y in marker._aux:
                assert np.isnan(grid).any(), _name

    @pytest.mark.parametrize("name", ["contour", "pa_map"])
    def test_over_a_cell_without_a_value_nothing_is_shown(
        self, name: str,
    ) -> None:
        renderer = self._drawn()
        marker = {"contour": renderer.maps[CURVE_IA].marker,
                  "pa_map": renderer.maps[CURVE_PA].marker}[name]
        plot = {"contour": renderer.contour_plot,
                "pa_map": renderer.maps[CURVE_PA].plot}[name]
        assert not marker.cell_has_value(*self.PAST_THE_END)
        assert not _hover(marker, plot, *self.PAST_THE_END)

    @pytest.mark.parametrize("name", ["contour", "pa_map"])
    def test_over_a_cell_with_a_value_it_is(self, name: str) -> None:
        renderer = self._drawn()
        marker = {"contour": renderer.maps[CURVE_IA].marker,
                  "pa_map": renderer.maps[CURVE_PA].marker}[name]
        plot = {"contour": renderer.contour_plot,
                "pa_map": renderer.maps[CURVE_PA].plot}[name]
        for at in (self.MEASURED, self.BETWEEN):
            assert marker.cell_has_value(*at)
            assert _hover(marker, plot, *at), at

    def test_a_marker_without_a_grid_has_no_cell(self) -> None:
        renderer = self._drawn()
        renderer.maps[CURVE_IA].marker.clear()
        assert not renderer.maps[CURVE_IA].marker.cell_has_value(*self.MEASURED)


def _transfer(renderer: PlotRenderer, points: List[Dict],
              track_sids: set = frozenset({0})) -> Dict[float, list]:
    renderer.render_transfer(points, SeriesShown(following=set(track_sids)))
    return renderer.on_transfer.by_anode


def _line(items: list) -> pg.PlotDataItem:
    (line,) = [item for item in items if isinstance(item, pg.PlotDataItem)]
    return line


@pytest.mark.usefixtures("qapp")
class TestTransferIsSlicedWhereTheCurvesMeet:

    def test_the_slices_are_the_shared_levels(self) -> None:
        slices = _transfer(triode_renderer(), _scan())
        assert sorted(slices) == SHARED_UA

    def test_a_slice_carries_every_curve_that_reaches_it(self) -> None:
        slices = _transfer(triode_renderer(), _scan())
        reach = {ua: sorted(ug1 for ug1, uas in UA_OF_THE_CURVES.items()
                            if uas[0] <= ua <= uas[-1])
                 for ua in SHARED_UA}
        assert {len(ug1s) for ug1s in reach.values()} == {2, 3}
        for ua in SHARED_UA:
            xs, _ys = _line(slices[ua]).getData()
            assert xs.tolist() == pytest.approx(reach[ua]), ua

    def test_the_curve_lacking_the_step_gives_the_point_between(
        self,
    ) -> None:
        xs, ys = _line(_transfer(triode_renderer(), _scan())[100.0]).getData()
        at = xs.tolist().index(CURVE_LACKING_A_STEP)
        assert ys[at] == pytest.approx(
            _on_the_line(CURVE_LACKING_A_STEP, 50.0, 150.0, 100.0))

    def test_no_symbol_of_a_measured_point_stands_on_it(self) -> None:
        line = _line(_transfer(triode_renderer(), _scan())[100.0])
        xs, _ys = line.getData()
        sizes = line.opts["symbolSize"]
        assert len(sizes) == len(xs) == 3
        for ug1, size in zip(xs.tolist(), sizes):
            assert (size == 0) == (ug1 == CURVE_LACKING_A_STEP), ug1

    def test_a_slice_of_measured_points_keeps_one_size_for_all(self) -> None:
        line = _line(_transfer(triode_renderer(), _scan())[50.0])
        assert not isinstance(line.opts["symbolSize"], list)
        assert line.opts["symbolSize"] > 0

    def test_a_level_of_one_curve_is_no_slice(self) -> None:
        slices = _transfer(triode_renderer(), _scan())
        assert 130.0 not in slices and 170.0 not in slices

    def test_past_the_end_of_all_curves_but_one_there_is_no_slice(
        self,
    ) -> None:
        """240 V: the longest curve alone — a point, not a slice, and
        not a line of the list of voltages."""
        longer = _scan() + [_point(240.0, CURVE_LACKING_A_STEP)]
        renderer = triode_renderer()
        assert sorted(_transfer(renderer, longer)) == SHARED_UA
        assert renderer.ua_slice_levels(longer, {0}) == SHARED_UA

    def test_every_screen_level_is_sliced_at_the_voltages_of_all(
        self,
    ) -> None:
        """A pentode: 130 V is a level of the curves of one screen
        voltage only; the other is sliced there too, between its points."""
        low = [dict(p, ug2=150.0) for p in _scan()]
        high = [dict(_point(ua, ug1), ug2=SCREEN_V)
                for ug1 in UA_OF_THE_CURVES for ua in (50.0, 130.0, 200.0)]
        renderer = triode_renderer()
        slices = _transfer(renderer, low + high, track_sids=frozenset())
        assert sorted(slices) == [50.0, 100.0, 130.0, 150.0, 200.0]
        at_130 = [item for item in slices[130.0]
                  if isinstance(item, pg.PlotDataItem)]
        assert [len(line.getData()[0]) for line in at_130] == [3, 3]

    def test_tubes_on_different_grids_are_sliced_at_the_same_voltages(
        self,
    ) -> None:
        """A tube scanned every 50 V beside one scanned at 60 / 130 /
        210 V: each slice carries both, the one not measured there with
        the points between its own and no symbols on them."""
        coarse = [_point(ua, ug1) for ug1 in (-6.0, -4.0)
                  for ua in (50.0, 100.0, 150.0, 200.0, 250.0)]
        other = [dict(_point(ua, ug1), series_id=2) for ug1 in (-6.0, -4.0)
                 for ua in (60.0, 130.0, 210.0)]
        slices = _transfer(triode_renderer(), coarse + other,
                           track_sids=frozenset({0, 2}))
        assert sorted(slices) == [50.0, 60.0, 100.0, 130.0, 150.0, 200.0,
                                  210.0, 250.0]
        for ua in (60.0, 100.0, 130.0, 150.0, 200.0, 210.0):
            lines = [item for item in slices[ua]
                     if isinstance(item, pg.PlotDataItem)]
            assert len(lines) == 2, ua
        (of_the_coarse, _of_the_other) = [
            item for item in slices[130.0]
            if isinstance(item, pg.PlotDataItem)]
        xs, ys = of_the_coarse.getData()
        assert xs.tolist() == pytest.approx([-6.0, -4.0])
        assert ys.tolist() == pytest.approx(
            [_on_the_line(-6.0, 100.0, 150.0, 130.0),
             _on_the_line(-4.0, 100.0, 150.0, 130.0)])
        assert not np.any(of_the_coarse.opts["symbolSize"])

    def test_the_list_of_the_render_is_the_one_asked_for(self) -> None:
        renderer = triode_renderer()
        points = _scan() + [dict(_point(ua, -4.0), series_id=2)
                            for ua in (60.0, 210.0)] + [
                                dict(_point(ua, -6.0), series_id=2)
                                for ua in (60.0, 210.0)]
        slices = _transfer(renderer, points, track_sids=frozenset({0, 2}))
        assert sorted(slices) == renderer.ua_slice_levels(points, {0, 2})

    def test_the_sizes_keep_the_step_of_the_markers(self) -> None:
        sizes = curve_families._only_at_the_measured
        assert sizes(7, [False, True, False]) == [7, 0, 7]
        assert sizes([7, 0, 7], [True, False, False]) == [0, 0, 7]
        assert sizes(7, [False, False]) == 7
        assert sizes(7, ()) == 7


def _manager() -> Tuple[PlotManager, object]:
    from app.checkable_combo import CheckableComboBox

    combo = CheckableComboBox(placeholder="Ua")
    panel = SimpleNamespace(ub_spin=SimpleNamespace(value=lambda: 150.0))
    manager = PlotManager(triode_renderer(), {
        "transfer_ua_combo": combo, "amp_control_panel": panel})
    return manager, combo


@pytest.mark.usefixtures("qapp")
class TestTheListOfTransferVoltages:

    def test_it_offers_the_shared_levels(self) -> None:
        manager, combo = _manager()
        manager.series_ug2_track[0] = True
        manager.lists.refresh_anodes(_scan())
        assert combo.all_values() == SHARED_UA

    def test_it_is_what_the_plot_is_sliced_at(self) -> None:
        manager, _combo = _manager()
        manager.series_ug2_track[0] = True
        points = _scan()
        assert manager.lists.anode_levels(points) == sorted(
            _transfer(manager.renderer, points))

    def test_the_levels_of_every_series_and_screen_level_are_offered(
        self,
    ) -> None:
        manager, _combo = _manager()
        low = [dict(p, ug2=150.0) for p in _scan()]
        other = [dict(_point(ua, ug1), ug2=SCREEN_V, series_id=2)
                 for ug1 in UA_OF_THE_CURVES for ua in (60.0, 130.0, 210.0)]
        assert manager.lists.anode_levels(low + other) == [
            50.0, 60.0, 100.0, 130.0, 150.0, 200.0, 210.0]

    def test_a_screen_that_follows_the_anode_is_one_family(self) -> None:
        """Every point of such a scan reads a screen voltage of its own:
        taken for screen levels, each would be a family of one voltage,
        and every voltage of every curve a slice."""
        manager, _combo = _manager()
        manager.renderer.track_sids = set()
        manager.series_ug2_track[0] = True
        # five curves on one grid, two of them with a point at 120 V:
        # two of five is not most of the family — but taken alone, at
        # "their" screen voltage, the two would be a family of two
        grid_levels = (-10.0, -8.0, -6.0, -4.0, -2.0)
        tied = [_point(ua, ug1, ug2=ua + 5.0)
                for ug1 in grid_levels for ua in SHARED_UA]
        tied += [_point(120.0, ug1, ug2=125.0) for ug1 in grid_levels[:2]]
        assert manager.lists.anode_levels(tied) == SHARED_UA
        manager.series_ug2_track[0] = False
        assert 120.0 in manager.lists.anode_levels(tied), (
            "the data tell the two readings of the family apart")

    def test_levels_within_a_reading_of_each_other_are_one(self) -> None:
        manager, _combo = _manager()
        low = [dict(p, ug2=150.0) for p in _scan()]
        shifted = [dict(p, ug2=SCREEN_V, ua=p["ua"] + UA_CLUSTER_THR / 2.0)
                   for p in _scan()]
        assert len(manager.lists.anode_levels(low + shifted)) == len(
            SHARED_UA)


@pytest.mark.usefixtures("qapp")
class TestACurveAlongTheScreenIsTakenAtASharedVoltage:

    def _points(self) -> List[Dict]:
        """Three screen levels; at the lowest one curve lacks 100 V."""
        points = []
        for ug2 in (150.0, 200.0, 250.0):
            for ug1 in (-6.0, -4.0):
                for ua in (50.0, 100.0, 150.0):
                    if (ug2, ug1, ua) == (150.0, -6.0, 100.0):
                        continue
                    points.append(dict(
                        _point(ua, ug1), ug2=ug2,
                        ia=_ia_ma(ua, ug1) * ug2 / 200.0))
        return points

    def test_the_curve_lacking_the_voltage_reads_the_line_there(
        self,
    ) -> None:
        renderer = triode_renderer()
        renderer.render_curves(self._points(), y_param="Ia", x_param="Ug2", ub_ref=100.0)
        lines = [curve for curve in curves_on(renderer.curves_plot) if len(curve.x) == 3]
        assert len(lines) == 2
        lower = min(lines, key=lambda curve: curve.y[0])
        assert lower.x.tolist() == pytest.approx([150.0, 200.0, 250.0])
        between = (_ia_ma(50.0, -6.0) + _ia_ma(150.0, -6.0)) / 2.0 * 0.75
        assert lower.y[0] == pytest.approx(between)
        assert lower.opts["symbolSize"][0] == 0


class TestTheMatrixOfAUtdFileStandsWhereTheCurvesMeet:
    """The format has no empty cell: a row at a voltage of one curve is
    a row of zeros for every other, in the middle of what was measured."""

    def test_its_voltages_are_those_the_curves_have_in_common(self) -> None:
        levels, kept, left_out = points_of_the_matrix(_scan())
        assert levels == SHARED_UA
        assert left_out == 2
        assert sorted((p["ug1"], p["ua"]) for p in _scan()
                      if p not in kept) == [
            (CURVE_WITH_A_POINT_OF_ITS_OWN, 170.0),
            (CURVE_ENDING_SHORT, 130.0)]

    def test_the_file_has_a_row_per_common_voltage(self) -> None:
        stats: Dict[str, int] = {}
        text = format_utd(_scan(), fmt=UTD_OUTPUT, stats=stats)
        rows = [line.split()[0] for line in text.splitlines()[2:] if line]
        assert rows == ["50", "100", "150", "200"]
        assert stats[STAT_POINTS_LEFT_OUT] == 2

    def test_the_cells_without_a_reading_are_those_of_the_common_rows(
        self,
    ) -> None:
        """The curve lacking 100 V, and the short one at 150 and 200 V."""
        stats: Dict[str, int] = {}
        format_utd(_scan(), fmt=UTD_OUTPUT, stats=stats)
        assert stats["utd_matrix_cells"] == len(SHARED_UA) * len(
            UA_OF_THE_CURVES)
        assert stats["utd_matrix_holes"] == 3

    def test_the_shape_told_before_the_export_is_that_of_the_file(
        self,
    ) -> None:
        assert utd_matrix_shape(_scan()) == (
            len(SHARED_UA), len(UA_OF_THE_CURVES))

    def test_a_scan_on_one_grid_leaves_nothing_out(self) -> None:
        full = [_point(ua, ug1) for ug1 in UA_OF_THE_CURVES
                for ua in SHARED_UA]
        stats: Dict[str, int] = {}
        format_utd(full, fmt=UTD_OUTPUT, stats=stats)
        assert stats[STAT_POINTS_LEFT_OUT] == 0
        assert stats["utd_matrix_holes"] == 0

    def test_the_last_short_step_of_a_curve_is_none_of_them(self) -> None:
        """Two volts below a setting, the least step a scan makes: a row of its
        own was one of zeros for every other curve. It fills the cell of the
        setting beside it, which would be a zero without it."""
        points = [_point(ua, ug1) for ug1 in (-6.0, -4.0) for ua in SHARED_UA]
        points += [_point(ua, -2.0) for ua in (*SHARED_UA[:-1], SHARED_UA[-1] - 2.0)]
        levels, kept, left_out = points_of_the_matrix(points)
        assert levels == SHARED_UA and len(kept) == len(points) and left_out == 0

    def test_curves_that_meet_nowhere_keep_a_row_per_voltage(self) -> None:
        """Nothing in common to stand on: the matrix is as measured."""
        own = {-6.0: [40.0, 90.0], -4.0: [55.0, 105.0]}
        points = [_point(ua, ug1) for ug1, uas in own.items() for ua in uas]
        levels, kept, left_out = points_of_the_matrix(points)
        assert levels == [40.0, 55.0, 90.0, 105.0]
        assert len(kept) == len(points) and left_out == 0

    def test_the_export_counts_the_points_left_out(self, tmp_path) -> None:
        written = export_manager.UtdWritten()
        export_manager.write_utd(tmp_path / "a.utd", _scan(), UTD_OUTPUT,
                                 written)
        export_manager.write_utd(tmp_path / "b.utd", _scan(), UTD_OUTPUT,
                                 written)
        assert written.left_out == 4
        assert written.holes == 6

    def test_and_says_so(self) -> None:
        from i18n_setup import t

        said = export_manager.UtdWritten(left_out=4).holes_text()
        assert said.strip() == "⚠ " + t("utd.Export_left_out", count="4")
        assert "4" in said
        assert export_manager.UtdWritten().holes_text() == ""

    def test_both_lines_when_there_are_both(self) -> None:
        from i18n_setup import t

        said = export_manager.UtdWritten(
            holes=3, cells=12, left_out=2).holes_text()
        assert t("utd.Export_holes", count="3", total="12") in said
        assert t("utd.Export_left_out", count="2") in said


class TestTheNamesOfTheModule:

    def test_the_mark_is_a_key_no_reading_uses(self) -> None:
        assert BETWEEN_KEY not in _point(100.0, -4.0)
        assert BETWEEN_KEY not in grids._ALONG_THE_CURVE
