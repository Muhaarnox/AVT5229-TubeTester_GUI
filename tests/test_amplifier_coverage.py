"""Stages with a winding in the anode at the edges of their data: where the
rest point is when the bias, the supply or the scan leave no room for it,
how the line of the signal crosses the curves of a scan and of a model, and
what a pair of unlike tubes or a signal too small to read gives.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest

from lm19.amplifier import (
    PushPullLoadLine,
    ResistiveLoadLine,
    TransformerLoadLine,
    _find_model_dc_q_point,
    compute_distortion,
    find_intersections,
    find_intersections_model,
    pp_distortion,
    sweep_ra,
)
from lm19.amplifier.distortion import data_rest_point
from lm19.tube_sim import load_model, quick_pentode, quick_triode
from tests._fixtures import LawTriode, make_triode_points, screen_current, stage_of

# ── module local constants ──
BIAS_V = -7.0
WINDING = 0.2
XFMR = TransformerLoadLine(ub=250, ra_dc=WINDING, ra_ac=10.0)
PAIR = PushPullLoadLine(ub=250, ra_aa=8.0, ra_dc=WINDING)


# ═══════════════════════════════════════════════════════════════════
#  The rest point where the data give out
# ═══════════════════════════════════════════════════════════════════

class TestTheRestPointAtTheEdgesOfTheScan:

    POINTS = make_triode_points()

    def _rest(self, ub: float = 250.0, winding: float = WINDING,
              bias: float = BIAS_V) -> tuple:
        return data_rest_point(self.POINTS, TransformerLoadLine(ub=ub, ra_ac=5.0, ra_dc=winding), bias)

    def test_a_winding_of_no_resistance_leaves_the_supply_on_the_anode(self) -> None:
        ua, ia = self._rest(winding=0.0)
        assert ua == pytest.approx(250.0)
        assert ia == pytest.approx(LawTriode().ia(250.0, BIAS_V), rel=1e-3)

    @pytest.mark.parametrize("bias, level", [(-100.0, -10.0), (5.0, -1.0)],
                             ids=["far below the levels", "above them"])
    def test_a_bias_outside_the_levels_is_that_of_the_nearest(self, bias: float,
                                                              level: float) -> None:
        assert self._rest(bias=bias) == pytest.approx(self._rest(bias=level))

    @pytest.mark.parametrize("ub", [-10.0, 9999.0])
    def test_a_supply_the_scan_never_saw(self, ub: float) -> None:
        """With next to no winding the anode is at the supply, whatever the
        curve says there: no current below zero, the last of it above."""
        ua, ia = self._rest(ub=ub, winding=0.001)
        assert ua == pytest.approx(ub, rel=0.01)
        assert ia >= 0.0

    def test_beyond_the_scan_it_is_on_the_line_of_the_winding(self) -> None:
        """The line meets the curve beyond its last reading: the curve is
        continued (a falling end held flat) and the signal passes through
        the rest point, not through the supply at no current."""
        points = [{"ug1": -8.0, "ua": 100.0, "ia": 20.0},
                  {"ug1": -8.0, "ua": 200.0, "ia": 10.0}]
        line = TransformerLoadLine(ub=250, ra_dc=0.05, ra_ac=5.0)
        ua, ia = data_rest_point(points, line, -8.0)
        assert ia == pytest.approx(10.0) == pytest.approx((250.0 - ua) / 0.05)
        # the line of the signal through (249.5 V, 10 mA) meets the segment
        # at 299 V, past its scan: nothing to cross
        assert find_intersections(points, line, ug1_bias=-8.0) == []

    def test_a_level_of_one_reading_gives_none_and_no_crossings(self) -> None:
        """Rather than those of a plain resistor, which would cross the
        curve of -6 V."""
        points = [{"ug1": -8.0, "ua": 200.0, "ia": 10.0},
                  {"ug1": -6.0, "ua": 100.0, "ia": 20.0},
                  {"ug1": -6.0, "ua": 200.0, "ia": 25.0}]
        line = TransformerLoadLine(ub=250, ra_dc=0.05, ra_ac=5.0)
        assert data_rest_point(points, line, -8.0) is None
        assert find_intersections(points, line, ug1_bias=-8.0) == []
        assert find_intersections(points, ResistiveLoadLine(250, 5.0)) != []

    def test_a_screen_nobody_measured_takes_all_the_points(self) -> None:
        points = quick_pentode("EL84")[1]
        line = TransformerLoadLine(ub=250.0, ra_dc=0.1, ra_ac=5.0)
        assert data_rest_point(points, line, -7.0, ug2_filter=999.0) == data_rest_point(points, line, -7.0)


# ═══════════════════════════════════════════════════════════════════
#  The line of the signal over a scan and over a model
# ═══════════════════════════════════════════════════════════════════

class TestTheLineOfTheSignal:

    def test_over_curves_drawn_by_hand(self) -> None:
        """Three levels of a constant current, 30, 48 and 60 mA: the line
        48 - (Ua - 250)/5 meets them at 340, 250 and 190 V."""
        points = [{"ug1": ug1, "ua": float(ua), "ia": ia}
                  for ug1, ia in ((-9.0, 30.0), (-7.0, 48.0), (-5.0, 60.0))
                  for ua in range(0, 350, 10)]
        line = TransformerLoadLine(ub=250, ra_dc=0.001, ra_ac=5.0)
        crossings = find_intersections(points, line, ug1_bias=-7.0)
        assert {p["ug1"]: p["ia"] for p in crossings} == pytest.approx(
            {-9.0: 30.0, -7.0: 48.0, -5.0: 60.0})
        assert {p["ug1"]: p["ua"] for p in crossings} == pytest.approx(
            {-9.0: 340.0, -7.0: 250.0, -5.0: 190.0}, abs=0.1)

    @staticmethod
    def _along(line, over: str) -> List[Dict]:
        if over == "the scan":
            return find_intersections(make_triode_points(n_ua=79), line, ug1_bias=BIAS_V)
        return find_intersections_model(
            LawTriode(), line, list(np.arange(-10.0, 0.0, 0.5)), ug1_bias=BIAS_V)

    @pytest.mark.parametrize("over", ["the scan", "the model"])
    def test_it_passes_the_rest_point_at_the_slope_of_the_load(self, over: str) -> None:
        """The same of the curves and of the model."""
        rest = stage_of(LawTriode(), 250.0, 10.0, BIAS_V, 1.0, ra_dc=WINDING)
        crossings = self._along(XFMR, over)
        assert len(crossings) >= 10
        for p in crossings:
            assert p["ia"] == pytest.approx(
                rest["ia_0"] - (p["ua"] - rest["ua_0"]) / 10.0, abs=0.05)
            assert p["ia"] == pytest.approx(LawTriode().ia(p["ua"], p["ug1"]), abs=0.05)

    @pytest.mark.parametrize("over, beyond", [("the scan", 0), ("the model", 2)])
    def test_a_tube_of_a_pair_sees_more_load_while_its_partner_works(
            self, over: str, beyond: int) -> None:
        """Half of the load from anode to anode until the partner is cut
        off, at twice the current of the rest; a quarter of it beyond --
        where the scan, ended at the limit of the tube, does not come."""
        rest = stage_of(LawTriode(), 250.0, 2.0, BIAS_V, 1.0, ra_dc=WINDING)
        ua_0, ia_0 = rest["ua_0"], rest["ia_0"]
        crossings = self._along(PAIR, over)
        together = [p for p in crossings if p["ia"] <= 2.0 * ia_0]
        alone = [p for p in crossings if p["ia"] > 2.0 * ia_0]
        assert len(together) >= 5 and len(alone) >= beyond
        for p in together:
            assert p["ia"] == pytest.approx(ia_0 - (p["ua"] - ua_0) / 4.0, abs=0.05)
        for p in alone:
            assert p["ia"] == pytest.approx(
                2.0 * ia_0 - (p["ua"] - (ua_0 - 4.0 * ia_0)) / 2.0, abs=0.05)

    def test_without_a_bias_it_has_no_rest_point_to_pass(self) -> None:
        """The anode then stands lower at every level: the line of a
        resistor from the supply."""
        levels = list(np.arange(-10.0, 0.0, 1.0))
        plain = find_intersections_model(LawTriode(), XFMR, levels)
        assert plain == find_intersections_model(LawTriode(), XFMR, levels, ug1_bias=None)
        passing = find_intersections_model(LawTriode(), XFMR, levels, ug1_bias=BIAS_V)
        assert [p["ug1"] for p in plain] == [p["ug1"] for p in passing] == levels
        assert all(b["ua"] > a["ua"] + 30.0 for a, b in zip(plain, passing))

    def test_a_resistor_does_not_ask_for_a_bias(self) -> None:
        line = ResistiveLoadLine(ub=250, ra=10.0)
        points, levels = make_triode_points(), list(np.arange(-10.0, 0.0, 1.0))
        assert find_intersections(points, line) == find_intersections(
            points, line, ug1_bias=-8.0)
        assert find_intersections_model(LawTriode(), line, levels) == (
            find_intersections_model(LawTriode(), line, levels, ug1_bias=-8.0))

    @pytest.mark.parametrize("tube, winding, bias, ug2", [
        ("12AU7", 0.5, -8.0, 0.0), ("EL84", 0.1, -7.0, 250.0)])
    def test_the_rest_point_of_a_model(self, tube: str, winding: float, bias: float,
                                       ug2: float) -> None:
        model = load_model(tube)
        ua, ia = _find_model_dc_q_point(model, ub=250, ra_dc=winding, ug1_bias=bias,
                                        ug2=ug2)
        rest = stage_of(model, 250.0, winding, bias, 0.1, ug2)
        assert (ua, ia) == (pytest.approx(rest["ua_0"], abs=0.01),
                            pytest.approx(rest["ia_0"], abs=0.01))


# ═══════════════════════════════════════════════════════════════════
#  Sweeps of a stage with a winding
# ═══════════════════════════════════════════════════════════════════

class TestSweepsOfAStageWithAWinding:

    @pytest.mark.parametrize("transformer", [False, True])
    def test_over_the_load_a_resistor_unless_told(self, transformer: bool) -> None:
        points = make_triode_points(n_ua=79)
        asked = dict(ub=250.0, ra_min=5.0, ra_max=20.0, steps=4, ug1_bias=BIAS_V,
                     half_swing=2.0)
        rows = sweep_ra(points, **asked, **(
            dict(transformer=True, ra_dc=WINDING) if transformer else {}))
        assert len(rows) == 4
        for row in rows:
            by_hand = stage_of(LawTriode(), 250.0, row["ra"], BIAS_V, 2.0,
                               ra_dc=WINDING if transformer else None)
            assert row["pout_mw"] == pytest.approx(by_hand["pout_mw"], rel=0.02)

    def test_a_swing_the_scan_does_not_hold_is_read_at_the_one_it_does(self) -> None:
        """A 12AU7 measured to 300 V: behind a transformer its anode goes
        past that at a load of 6 kOhm and more, the levels the line no
        longer meets are gone and the power with them."""
        points = quick_triode("12AU7")[1]
        asked = dict(ub=250, ra_min=2.0, ra_max=20.0, steps=10, ug1_bias=-10.0)
        resistor = sweep_ra(points, **asked)
        transformer = sweep_ra(points, transformer=True, ra_dc=0.05, **asked)
        gains = {row["ra"]: behind["pout_mw"] / row["pout_mw"]
                 for row, behind in zip(resistor, transformer)}
        assert all((gain > 1.0) is (ra < 6.0) for ra, gain in gains.items())
        assert len(gains) == 10


# ═══════════════════════════════════════════════════════════════════
#  Signals and pairs there is nothing to say of
# ═══════════════════════════════════════════════════════════════════

class TestAPairOfUnlikeTubes:

    def test_the_stronger_the_second_the_more_even_harmonics(self) -> None:
        """None when the tubes are one. The third stays near that of the
        curvature both share for tubes a fifth apart, and falls where the second
        is three times the first (a solution on two models says the same)."""
        points = quick_triode("12AU7")[1]
        figures = {scale: pp_distortion(
            points, PushPullLoadLine(ub=250, ra_aa=8.0), ug1_bias=-10.0,
            points_b=[dict(p, ia=p["ia"] * scale) for p in points]) for scale in (1.0, 1.2, 3.0)}
        assert figures[1.0]["hd2"] == pytest.approx(0.0, abs=1e-9)
        assert 0.0 < figures[1.2]["hd2"] < figures[3.0]["hd2"]
        alike = figures[1.0]["hd3"]
        assert figures[1.2]["hd3"] == pytest.approx(alike, rel=0.05)
        assert 0.5 * alike < figures[3.0]["hd3"] < 0.7 * alike


class TestNoFigures:

    @staticmethod
    def _crossings(step_ma: float) -> List[Dict]:
        return [{"ug1": ug1, "ua": 200.0, "ia": 10.0 + step_ma * k}
                for k, ug1 in enumerate((-10.0, -8.0, -6.0, -4.0, -2.0))]

    @pytest.mark.parametrize("step_ma, read", [(0.0, False), (0.001, False), (0.05, True)],
                             ids=["none", "microamps", "its twin"])
    def test_a_grid_that_hardly_moves_the_current(self, step_ma: float, read: bool) -> None:
        dist = compute_distortion(self._crossings(step_ma), ug1_bias=-6.0, half_swing=3.0)
        assert (dist is not None) is read

    def test_a_pair_whose_grids_do_not_steer(self) -> None:
        points = [{"ug1": float(ug1), "ua": float(ua), "ia": 10.0}
                  for ug1 in np.linspace(-12, -4, 9) for ua in range(50, 350, 10)]
        assert pp_distortion(points, PAIR, ug1_bias=-8.0, half_swing=3.0) is None

    def test_a_pair_of_one_level(self) -> None:
        points = [{"ug1": -8.0, "ua": 200.0, "ia": 10.0}, {"ug1": -8.0, "ua": 250.0, "ia": 12.0}]
        assert pp_distortion(points, PAIR, ug1_bias=-8.0) is None

    def test_a_screen_current_read_far_from_the_rest_point(self) -> None:
        """Readings at 50 and 100 V say nothing of one at 250: not that the
        screen takes nothing there."""
        points = [{"ug1": -7.0, "ua": 100.0, "ia": 30.0, "ig2": 5.0},
                  {"ug1": -7.0, "ua": 50.0, "ia": 40.0, "ig2": 6.0}]
        assert screen_current(points, ug1_q=-7.0, ua_q=250.0) is None
