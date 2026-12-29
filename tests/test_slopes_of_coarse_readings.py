"""The plate resistance of a file whose upper current range reads in
tenths of a milliamp.

A plate resistance is an anode-voltage step over a current step, and a
cell carries one only where the current step is more than a few COUNTS
of the reading. Files written before the firmware gave hundredths on its
upper range hold the currents above 20 mA in tenths: counted in
hundredths, a step of one to five of their real counts passed, and the
Rp and mu maps of such a file showed bands of 20 / 25 / 33 / 50 /
100 kOhm. The file is told by its readings, and its count is the tenth.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pytest


from app.plotting import (
    curve_families,
    heat_map,
)
from app.plotting.line_plot import SeriesShown
from lm19.constants import (
    IA_COARSE_FROM_MA,
    IA_COARSE_SCALE,
    IA_HW_SCALE,
    SLOPE_MIN_CURRENT_COUNTS,
)
from lm19.curve_data import CURVE_GM, CURVE_MU, CURVE_RP
from lm19.plotting.grids import (
    build_ia_grid,
    coarse_readings_from,
    compute_gm_rp_grids,
)
from tests._plots import triode_renderer

# ── module local constants ──
UA_STEP_V = 10.0
UA_V = [200.0 + UA_STEP_V * k for k in range(8)]
UG1_V = [-9.0, -7.0, -5.0]
# a pentode above its knee: the current creeps up with the anode voltage
# by this many milliamps per step — two to four tenths
CREEP_MA = {-9.0: 0.2, -7.0: 0.3, -5.0: 0.4}
LEVEL_MA = {-9.0: 24.0, -7.0: 36.0, -5.0: 48.0}


def _scan(digits: int, level: Dict[float, float] = LEVEL_MA) -> List[Dict]:
    """A scan whose currents are read to ``digits`` decimal places."""
    return [{"ua": ua, "ug1": ug1,
             "ia": round(level[ug1] + CREEP_MA[ug1] * step + 0.0137 * step,
                         digits)}
            for ug1 in UG1_V for step, ua in enumerate(UA_V)]


def _rp(points: List[Dict], coarse: bool) -> np.ndarray:
    grid = build_ia_grid(points)
    _gm, rp = compute_gm_rp_grids(
        grid["ua_vals"], grid["ug1_vals"], grid["ia_grid"], grid["measured"],
        coarse_from_ma=grid["coarse_from_ma"] if coarse else None)
    return rp


class TestAFileOfTenthsIsToldByItsReadings:

    def test_readings_of_the_upper_range_all_on_whole_tenths(self) -> None:
        assert coarse_readings_from(_scan(1)) == IA_COARSE_FROM_MA

    def test_a_file_of_hundredths_is_not_one(self) -> None:
        assert coarse_readings_from(_scan(2)) is None

    @pytest.mark.parametrize("off_a_tenth, told", [(1, IA_COARSE_FROM_MA), (11, IA_COARSE_FROM_MA), (12, None)])
    def test_most_of_the_readings_say_which(self, off_a_tenth: int, told: Optional[float]) -> None:
        """A point taken again is the mean of its readings, and lies between two
        tenths: one of eight hundred passed a file of tenths for a fine one, and
        its map filled with their noise."""
        points = _scan(1)
        assert len(points) == 24
        for point in points[:off_a_tenth]:
            point["ia"] += IA_HW_SCALE
        assert coarse_readings_from(points) == told

    def test_the_lower_range_is_not_asked(self) -> None:
        """Hundredths below twenty milliamps, tenths above: the file of
        an old firmware."""
        low = {-9.0: 4.0, -7.0: 9.0, -5.0: 36.0}
        points = [dict(point, ia=round(point["ia"], 1))
                  if point["ia"] > IA_COARSE_FROM_MA else point
                  for point in _scan(2, low)]
        assert any(round(p["ia"], 1) != p["ia"] for p in points)
        assert coarse_readings_from(points) == IA_COARSE_FROM_MA

    def test_a_few_readings_on_tenths_tell_nothing(self) -> None:
        """Four readings on whole tenths happen by chance; a scan has
        dozens."""
        few = [{"ua": 200.0 + k, "ug1": -5.0, "ia": 30.0 + 0.1 * k}
               for k in range(4)]
        assert coarse_readings_from(few) is None
        assert coarse_readings_from(few + [dict(few[0], ia=31.0)]) == (
            IA_COARSE_FROM_MA)

    def test_a_scan_that_never_reaches_the_upper_range_is_fine(self) -> None:
        low = {-9.0: 2.0, -7.0: 4.0, -5.0: 8.0}
        assert coarse_readings_from(_scan(1, low)) is None
        assert coarse_readings_from([]) is None

    def test_the_grid_of_a_scan_carries_it(self) -> None:
        assert build_ia_grid(_scan(1))["coarse_from_ma"] == IA_COARSE_FROM_MA
        assert build_ia_grid(_scan(2))["coarse_from_ma"] is None


class TestTheStepThatResolvesASlope:

    def test_a_few_tenths_are_a_few_counts_of_a_coarse_file(self) -> None:
        """Steps of two to four tenths: under the count of hundredths
        they passed as twenty to forty counts."""
        points = _scan(1)
        counted_fine = _rp(points, coarse=False)
        assert not np.isnan(counted_fine).any()
        assert set(np.round(counted_fine.ravel(), 0)) <= {20.0, 25.0, 33.0,
                                                          50.0, 100.0}
        assert np.isnan(_rp(points, coarse=True)).all()

    def test_the_same_tube_read_in_hundredths_keeps_its_slopes(self) -> None:
        points = _scan(2)
        assert build_ia_grid(points)["coarse_from_ma"] is None
        rp = _rp(points, coarse=True)
        assert not np.isnan(rp).any()
        for row, ug1 in enumerate(UG1_V):
            assert rp[row] == pytest.approx(
                UA_STEP_V / (CREEP_MA[ug1] + 0.0137), rel=0.08)

    def test_a_step_of_more_counts_than_the_limit_is_a_slope(self) -> None:
        """Just over the limit in tenths, and just at it."""
        over = (SLOPE_MIN_CURRENT_COUNTS + 1) * IA_COARSE_SCALE
        at = SLOPE_MIN_CURRENT_COUNTS * IA_COARSE_SCALE
        ia = np.array([[30.0, 30.0 + over], [40.0, 40.0 + at]])
        _gm, rp = compute_gm_rp_grids(
            [200.0, 210.0], [-7.0, -5.0], ia,
            coarse_from_ma=IA_COARSE_FROM_MA)
        assert rp[0, 0] == pytest.approx(UA_STEP_V / over)
        assert math.isnan(rp[1, 0])

    def test_below_the_coarse_range_the_count_is_the_hundredth(self) -> None:
        """The lower range of the same file reads in hundredths: a step
        of a tenth is ten counts there."""
        ia = np.array([[10.0, 10.1], [12.0, 12.1]])
        _gm, rp = compute_gm_rp_grids(
            [200.0, 210.0], [-7.0, -5.0], ia,
            coarse_from_ma=IA_COARSE_FROM_MA)
        assert rp[:, 0] == pytest.approx(UA_STEP_V / 0.1)

    def test_a_step_across_the_ranges_is_counted_by_its_coarser_end(
        self,
    ) -> None:
        ia = np.array([[19.8, 20.2], [19.2, 19.6]])
        _gm, rp = compute_gm_rp_grids(
            [200.0, 210.0], [-7.0, -5.0], ia,
            coarse_from_ma=IA_COARSE_FROM_MA)
        assert math.isnan(rp[0, 0])            # four tenths: four counts
        assert rp[1, 0] == pytest.approx(UA_STEP_V / 0.4)

    def test_a_falling_current_has_no_resistance_to_show(self) -> None:
        """However many counts it falls by: its magnitude read as that of a
        tube."""
        ia = np.array([[30.4, 30.0], [31.0, 30.0], [30.0, 31.0]])
        _gm, rp = compute_gm_rp_grids(
            [200.0, 210.0], [-7.0, -5.0, -3.0], ia,
            coarse_from_ma=IA_COARSE_FROM_MA)
        assert np.isnan(rp[:2, 0]).all()
        assert rp[2, 0] == pytest.approx(UA_STEP_V / 1.0)


@pytest.mark.usefixtures("qapp")
class TestTheMapsAndTheCurvesAskWithIt:
    """The call sites: both hand the slopes what the readings say."""

    @pytest.mark.parametrize("module", [heat_map, curve_families])
    @pytest.mark.parametrize("digits, told", [(1, IA_COARSE_FROM_MA),
                                              (2, None)])
    def test_the_slopes_are_asked_for_with_the_count_of_the_file(
        self, module, digits: int, told, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        asked = []

        def watched(name: str):
            real = getattr(module, name)

            def spy(*args, **named):
                asked.append((name, named.get("coarse_from_ma", "not handed")))
                return real(*args, **named)
            return spy

        names = ("compute_gm_rp_grids", "slopes_at_the_centres")
        for name in names:
            monkeypatch.setattr(module, name, watched(name))
        renderer = triode_renderer()
        points = _scan(digits)
        if module is heat_map:
            renderer.render_gm_rp(points, lambda _points: 0.0)
        else:
            for quantity in (CURVE_GM, CURVE_MU):
                renderer.render_curves(points, y_param=quantity, x_param="Ua", series=SeriesShown(following={0}))
        assert asked == [(name, told) for name in names]

    def test_the_rp_map_of_a_coarse_file_shows_no_bands(self) -> None:
        renderer = triode_renderer()
        renderer.render_gm_rp(_scan(1), lambda _points: 0.0)
        shown = renderer.maps[CURVE_RP].image.image
        assert shown is None or np.isnan(np.asarray(shown, dtype=float)).all()
        renderer = triode_renderer()
        renderer.render_gm_rp(_scan(2), lambda _points: 0.0)
        fine = np.asarray(renderer.maps[CURVE_RP].image.image, dtype=float)
        assert np.isfinite(fine).any()
