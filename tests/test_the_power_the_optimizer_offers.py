"""What the optimizer says a tube dissipates, and to what output a pair stays
in class A, is so in the stage it offers.

The limit of the anode dissipation is called a hard one, and points above it
are "not offered". Two stages passed it. A transformer stage without a tube
model was weighed at the rest point of a resistor: offered as 8.9 W, it would
have stood at 23 W by the same curves, for a tube of 12 W. And of a pair of two
different tubes only the first one was weighed.

The class A power of a pair took the rest current of one tube into the formula
for the current of both: four times too little.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

import lm19.optimizer as optimizer_module
import lm19.optimizer_refine as optimizer_refine
from app.optimizer_top_n_dialog import OptimizerTopNDialog
from i18n_setup import t
from lm19.amplifier import (
    NO_COUPLING, PushPullLoadLine, compute_distortion_chebyshev_pp, compute_distortion_dft_pp, pp_distortion,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT, OPT_TARGET_MAX_POUT, STAGE_CLASS_A, STAGE_CLASS_AB, STAGE_CLASS_B,
)
from lm19.amplifier.distortion import (
    KEY_I_MIN_TUBE_B, KEY_IQ_TUBE_B, RestOnCurves, rest_on_curves,
)
from lm19.amplifier.stage_params import (
    StageCoupling, build_stage_load_line, wrap_model_for_stage,
)
from lm19.label_formats import AT_LEAST_MARK, ESTIMATE_MARK
from lm19.optimizer import (
    OPT_WARN_REST_BEYOND_SCAN, OptimizerConstraints, OptimizerResult, OptPoint, class_a_power_w,
    optimize_measurements, optimize_pp, refine_optimum,
)
from lm19.optimizer_point import (
    PairOfTubes, StageSetting, TubeOnCurves, _build_opt_point, _rest_is_an_estimate,
)
from lm19.tube_sim import quick_pentode, quick_triode
from tests._fixtures import figures
from tests.test_pp_joint_trajectory import BIAS, RAA, UB, _LinearTube

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
SUPPLY_V = 250.0
#: ... from which the anode of a transformer stage has a hundred volts to swing
#: up before the curves end
SUPPLY_BELOW_THE_END_V = 200.0
SCREEN_V = 250.0
WINDING_KOHM = 0.05
LIMIT_W = 12.0
#: a limit no point of the scan comes near: every grid point is then kept
NO_LIMIT_W = 1000.0


def _reading(points: List[Dict], level: float, ua: float) -> float:
    """The current of a measured grid level at an anode voltage, read off the
    raw points and nothing else."""
    curve = sorted((p["ua"], p["ia"]) for p in points if abs(p["ug1"] - level) < 0.01)
    assert len(curve) >= 2 and curve[0][0] <= ua <= curve[-1][0], (level, ua)
    return float(np.interp(ua, [c[0] for c in curve], [c[1] for c in curve]))


def _levels(points: List[Dict]) -> List[float]:
    return sorted({p["ug1"] for p in points})


def _transformer(points: List[Dict], bias: Tuple[float, float], *, steps: int = 4,
                 limit_w: float = NO_LIMIT_W, **more) -> OptimizerConstraints:
    return OptimizerConstraints(
        circuit=CIRCUIT_SE_XFMR, ra_dc=WINDING_KOHM, pa_max_w=limit_w, ug1_range=bias,
        ug1_steps=steps, ra_range=(3.0, 9.0), ra_steps=4, hd_method=HD_METHOD_5POINT, **more)


@pytest.fixture(scope="module")
def pentode() -> List[Dict]:
    return quick_pentode("EL84")[1]


class TestATransformerStageWithoutAModel:

    def test_the_tube_rests_next_to_the_supply(self, pentode: List[Dict]) -> None:
        """Every point, with a swing of its own or without one: what the
        bias curve draws there, the supply less the drop of the winding."""
        levels = [level for level in _levels(pentode) if -12.0 <= level <= -6.0]
        assert len(levels) == 5
        wanted = _transformer(pentode, (levels[0], levels[-1]), steps=len(levels), swing_steps=3)
        found = optimize_measurements(pentode, SUPPLY_V, wanted, ug2_filter=SCREEN_V)
        assert {round(p.ug1, 6) for p in found.grid_points} == set(levels)
        assert any(p.half_swing > 0 for p in found.grid_points)
        for point in found.grid_points:
            current = _reading(pentode, point.ug1, point.ua_0)
            assert point.ia_0 == pytest.approx(current, rel=1e-3)
            assert point.ua_0 == pytest.approx(SUPPLY_V - WINDING_KOHM * current, abs=0.1)
            assert point.pa_mw == pytest.approx(point.ua_0 * current, rel=1e-3)

    def test_nothing_above_the_limit_is_offered(self, pentode: List[Dict]) -> None:
        """A resistor would leave half of these points under it."""
        hot, supply = (-8.0, -4.0), SUPPLY_BELOW_THE_END_V
        every = optimize_measurements(
            pentode, supply, _transformer(pentode, hot), ug2_filter=SCREEN_V)
        powers = [p.pa_mw / 1000.0 for p in every.grid_points]
        assert min(powers) < LIMIT_W < max(powers)
        held = optimize_measurements(
            pentode, supply, _transformer(pentode, hot, limit_w=LIMIT_W), ug2_filter=SCREEN_V)
        offered = [p for p in held.grid_points if p.valid]
        assert offered and all(p.pa_mw / 1000.0 <= LIMIT_W for p in offered)
        # ... and what the resistor of the same load would have let through
        resistor = OptimizerConstraints(
            circuit=CIRCUIT_SE, pa_max_w=LIMIT_W, ug1_range=hot, ug1_steps=4, ra_range=(3.0, 9.0),
            ra_steps=4, hd_method=HD_METHOD_5POINT)
        passed = {round(p.ug1, 3) for p in optimize_measurements(
            pentode, supply, resistor, ug2_filter=SCREEN_V).grid_points if p.valid}
        assert passed - {round(p.ug1, 3) for p in offered}

    def test_nor_by_the_refinement(self, pentode: List[Dict]) -> None:
        wanted = _transformer(pentode, (-9.0, -5.0), limit_w=LIMIT_W, target=OPT_TARGET_MAX_POUT)
        best = optimize_measurements(pentode, SUPPLY_V, wanted, ug2_filter=SCREEN_V).best
        refined = refine_optimum(best, pentode, None, wanted, ug2_filter=SCREEN_V)
        assert refined is not None and refined.valid
        assert refined.ua_0 > 0.95 * SUPPLY_V
        below, above = (max(u for u in _levels(pentode) if u <= refined.ug1),
                        min(u for u in _levels(pentode) if u >= refined.ug1))
        low, high = (_reading(pentode, level, refined.ua_0) for level in (below, above))
        assert low - 0.1 <= refined.ia_0 <= high + 0.1
        assert refined.pa_mw / 1000.0 <= LIMIT_W

    def _the_best(self, points: List[Dict]) -> Tuple[OptPoint, OptimizerConstraints]:
        wanted = _transformer(points, (-9.0, -5.0), limit_w=LIMIT_W, target=OPT_TARGET_MAX_POUT)
        best = optimize_measurements(points, SUPPLY_V, wanted, ug2_filter=SCREEN_V).best
        assert best is not None
        return best, wanted

    def test_the_refinement_searches_by_the_same_rest_points(
            self, pentode: List[Dict], monkeypatch: pytest.MonkeyPatch) -> None:
        """Judged by the resistor on its way, the search would stand at a
        point its own answer then refuses."""
        best, wanted = self._the_best(pentode)
        tried: List[Optional[OptPoint]] = []
        point_of = TubeOnCurves.point

        def _spy(tube: TubeOnCurves, setting: StageSetting) -> Optional[OptPoint]:
            tried.append(point_of(tube, setting))
            return tried[-1]

        monkeypatch.setattr(TubeOnCurves, "point", _spy)
        refine_optimum(best, pentode, None, wanted, ug2_filter=SCREEN_V)
        read = [point for point in tried if point is not None]
        assert len(read) > 2
        for point in read:
            # (read between two crossings of the measured levels)
            assert point.ua_0 == pytest.approx(SUPPLY_V - WINDING_KOHM * point.ia_0, abs=1.0)

    def test_each_supply_has_its_own(self, pentode: List[Dict]) -> None:
        wanted = _transformer(pentode, (-10.0, -8.0), ub_range=(140.0, 220.0), ub_steps=3)
        found = optimize_measurements(pentode, SUPPLY_V, wanted, ug2_filter=SCREEN_V)
        assert {round(p.ub) for p in found.grid_points} == {140, 180, 220}
        assert all(0.9 * p.ub < p.ua_0 < p.ub for p in found.grid_points)

    def test_each_screen_level_its_own(self) -> None:
        """The curves of a lower screen draw less."""
        _, high = quick_pentode("EL84")
        low = [dict(p, ug2=200.0, ia=0.7 * p["ia"]) for p in high]
        wanted = _transformer(high, (-8.0, -7.0), steps=2)
        found = optimize_measurements(
            high + low, SUPPLY_BELOW_THE_END_V, wanted, ug2_values=[200.0, SCREEN_V])
        by_screen = {screen: {p.ia_0 for p in found.grid_points
                              if p.ug2 == screen and p.ug1 == -8.0} for screen in (200.0, SCREEN_V)}
        (weak,), (strong,) = by_screen[200.0], by_screen[SCREEN_V]
        assert weak == pytest.approx(0.7 * strong, rel=0.01)

    def test_a_bias_whose_rest_is_not_known_is_not_offered(self) -> None:
        """One reading of a curve tells nothing of the current at the supply."""
        _, points = quick_triode("12AU7")
        levels = _levels(points)
        lone = levels[2]
        first = min(p["ua"] for p in points if p["ug1"] == lone)
        cut = [p for p in points if p["ug1"] != lone or p["ua"] == first]
        wanted = _transformer(points, (lone, levels[3]), steps=2)
        whole = {p.ug1 for p in optimize_measurements(points, 200.0, wanted).grid_points}
        left = {p.ug1 for p in optimize_measurements(cut, 200.0, wanted).grid_points}
        assert whole == {lone, levels[3]} and left == {levels[3]}

    def test_the_other_circuits_rest_where_their_line_says(self, pentode: List[Dict]) -> None:
        for circuit, more in ((CIRCUIT_SE, {}), (CIRCUIT_CF, {"cf_rk": 5.0, "cf_rl": 10.0})):
            wanted = OptimizerConstraints(
                circuit=circuit, pa_max_w=NO_LIMIT_W, ug1_range=(-9.0, -7.0), ug1_steps=2,
                ra_range=(3.0, 9.0), ra_steps=2, hd_method=HD_METHOD_5POINT, **more)
            found = optimize_measurements(pentode, SUPPLY_V, wanted, ug2_filter=SCREEN_V)
            assert found.grid_points and all(p.ua_0 < 0.9 * SUPPLY_V for p in found.grid_points)

    def test_with_a_model_the_figures_have_the_rest_point_themselves(self) -> None:
        model, points = quick_pentode("EL84")
        found = optimize_measurements(points, SUPPLY_V, _transformer(points, (-9.0, -7.0)),
                                      ug2_filter=SCREEN_V, model=model)
        for point in found.grid_points:
            assert point.ua_0 == pytest.approx(
                SUPPLY_V - WINDING_KOHM * model.ia(point.ua_0, point.ug1, SCREEN_V), abs=0.5)
        # ... and not the curves beside it, of a tube that draws more
        stronger = [dict(p, ia=1.5 * p["ia"]) for p in points]
        found = optimize_measurements(stronger, SUPPLY_V, _transformer(points, (-9.0, -7.0)),
                                      ug2_filter=SCREEN_V, model=model)
        assert found.grid_points
        for point in found.grid_points:
            assert point.ia_0 == pytest.approx(
                model.ia(point.ua_0, point.ug1, SCREEN_V), rel=0.02)


class TestARestPointBeyondTheScan:
    """A scan cuts a hot curve short at the dissipation limit, and the colder
    ones go on. The current at rest is read on along the next curve then: along
    the slope it ended with it was too little - a stage of 17 W was told to be
    one of 11.7, as a fact."""

    CUT_AT_W = 1.0
    HOT, COLD = -8.0, -10.0          # the first ends before the supply, the other past it

    @pytest.fixture(scope="class")
    def triode(self) -> Tuple[object, List[Dict]]:
        return quick_triode("12AU7")

    @pytest.fixture(scope="class")
    def cut(self, triode: Tuple[object, List[Dict]]) -> List[Dict]:
        short = [p for p in triode[1] if p["ua"] * p["ia"] <= 1000.0 * self.CUT_AT_W]
        assert self._ends(short, self.HOT) < SUPPLY_BELOW_THE_END_V < self._ends(short, self.COLD)
        return short

    @staticmethod
    def _ends(points: List[Dict], level: float) -> float:
        return max(p["ua"] for p in points if p["ug1"] == level)

    def _wanted(self, bias: Optional[Tuple[float, float]] = None) -> OptimizerConstraints:
        low, high = bias or (self.COLD, self.HOT)
        return OptimizerConstraints(
            circuit=CIRCUIT_SE_XFMR, ra_dc=WINDING_KOHM, pa_max_w=NO_LIMIT_W,
            ug1_range=(low, high), ug1_steps=2, ra_range=(20.0, 60.0), ra_steps=3,
            hd_method=HD_METHOD_5POINT, target=OPT_TARGET_MAX_POUT)

    def _run(self, points: List[Dict]) -> OptimizerResult:
        return optimize_measurements(points, SUPPLY_BELOW_THE_END_V, self._wanted())

    def test_it_is_said_of_the_run_and_of_each_point(self, triode, cut: List[Dict]) -> None:
        found = self._run(cut)
        assert OPT_WARN_REST_BEYOND_SCAN in found.warnings
        assert {p.ug1 for p in found.grid_points} == {self.HOT, self.COLD}
        for point in found.grid_points:
            beyond = point.ua_0 - self._ends(cut, point.ug1)
            assert (beyond > 0.0) is (point.ug1 == self.HOT)
            assert point.rest_beyond_scan_v == pytest.approx(max(beyond, 0.0), abs=0.1)
            assert point.ia_0 == pytest.approx(triode[0].ia(point.ua_0, point.ug1, 0.0), rel=0.05)

    def test_a_scan_that_reaches_the_supply_has_nothing_to_say(self, triode) -> None:
        found = self._run(triode[1])
        assert found.grid_points and not any(p.rest_beyond_scan_v for p in found.grid_points)
        assert OPT_WARN_REST_BEYOND_SCAN not in found.warnings

    def test_nor_one_whose_last_reading_stands_a_volt_beside_it(self, triode) -> None:
        """A scan set to end at the supply: the tester reads a volt less."""
        supply = SUPPLY_BELOW_THE_END_V
        last = [dict(p, ua=p["ua"] - 1.0) if p["ua"] == supply else p
                for p in triode[1] if p["ua"] <= supply or p["ug1"] != self.HOT]
        assert self._ends(last, self.HOT) == supply - 1.0
        outside = rest_on_curves(last, build_stage_load_line(
            CIRCUIT_SE_XFMR, supply, 20.0, ra_dc=WINDING_KOHM), self.HOT).outside_v
        assert 0.0 < outside <= 1.0
        found = self._run(last)
        assert self.HOT in {p.ug1 for p in found.grid_points}
        assert not any(p.rest_beyond_scan_v for p in found.grid_points)
        assert OPT_WARN_REST_BEYOND_SCAN not in found.warnings

    @pytest.mark.parametrize("volts, told", ((0.0, 0.0), (2.0, 0.0), (2.1, 2.1), (63.4, 63.4)))
    def test_two_volts_are_the_last_reading(self, volts: float, told: float) -> None:
        line = build_stage_load_line(CIRCUIT_SE_XFMR, SUPPLY_V, 5.0, ra_dc=WINDING_KOHM)
        read = figures(ua_0=248.0, ia_0=40.0, pout_mw=400.0, thd=3.0, hd2=2.9, hd3=0.5,
                       half_swing=2.0, amp_class=STAGE_CLASS_A)
        point = _build_opt_point(
            read, StageSetting(SUPPLY_V, 0.0, -8.0, 5.0, NO_COUPLING), line,
            _transformer([], (-8.0, -8.0)), HD_METHOD_5POINT, max_swing=2.0,
            rest=RestOnCurves(248.0, 40.0, volts))
        assert point is not None and point.rest_beyond_scan_v == told

    def test_one_such_point_among_those_offered_is_enough(self, triode) -> None:
        inside = self._run(triode[1]).grid_points[0]
        outside = replace(inside, rest_beyond_scan_v=40.0)
        assert _rest_is_an_estimate([None, inside]) == []
        assert _rest_is_an_estimate([]) == []
        assert _rest_is_an_estimate([None, inside, outside]) == [OPT_WARN_REST_BEYOND_SCAN]

    def test_the_best_point_is_among_them(self, triode, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[List[Optional[OptPoint]]] = []
        monkeypatch.setattr(optimizer_module, "_rest_is_an_estimate",
                            lambda offered: asked.append(list(offered)) or [])
        found = self._run(triode[1])
        assert asked == [[found.best, *found.pareto_front]]

    def test_the_refined_point_carries_it_too(self, cut: List[Dict]) -> None:
        start = next(p for p in self._run(cut).grid_points if p.ug1 == self.HOT)
        around = self._wanted((self.HOT - 0.2, self.HOT + 0.2))
        refined = refine_optimum(start, cut, None, around)
        assert refined is not None and refined.rest_beyond_scan_v > 0.0

    def test_the_run_says_it_of_a_point_the_refinement_moved_there(
            self, triode, monkeypatch: pytest.MonkeyPatch) -> None:
        """The refinement moves the supply too: the grid was all inside."""
        inside = self._run(triode[1]).grid_points[0]
        outside = replace(inside, rest_beyond_scan_v=12.0, pout_mw=inside.pout_mw * 2.0)
        for found, said in ((outside, [OPT_WARN_REST_BEYOND_SCAN]), (inside, [])):
            monkeypatch.setattr(optimizer_refine, "refine_optimum",
                                lambda point, _found=found, **_: _found)
            heard: List[str] = []
            front = optimizer_module.refine_pareto_front(
                [inside], triode[1], None, self._wanted(), warnings_out=heard)
            assert found in front and heard == said

    def test_the_table_marks_the_estimate(self, triode) -> None:
        inside = self._run(triode[1]).grid_points[0]
        outside = replace(inside, rest_beyond_scan_v=63.4)
        dialog = OptimizerTopNDialog([inside, outside], circuit=CIRCUIT_SE_XFMR)
        headers = [dialog.table.horizontalHeaderItem(column).text()
                   for column in range(dialog.table.columnCount())]
        column = headers.index(t("amp.opt_col_pa_rest"))
        told, estimated = (dialog.table.item(row, column) for row in (0, 1))
        assert estimated.text() == f"{ESTIMATE_MARK} {told.text()}"
        assert not told.text().startswith(ESTIMATE_MARK)
        of_the_estimate = t("amp.opt_pa_estimate_tip", volts="63")
        assert of_the_estimate in estimated.toolTip().split("\n")
        assert of_the_estimate not in told.toolTip()
        dialog.close()


def _pair(first: List[Dict], second: Optional[List[Dict]], *, limit_w: float = NO_LIMIT_W,
          method: str = HD_METHOD_5POINT) -> List[OptPoint]:
    wanted = OptimizerConstraints(
        circuit=CIRCUIT_PP, pp_raa=8.0, pp_ra_dc=0.0, pa_max_w=limit_w, ug1_range=(-12.0, -7.5),
        ug1_steps=4, ra_range=(6.0, 10.0), ra_steps=3, hd_method=method)
    return optimize_pp(first, ub=SUPPLY_V, constraints=wanted, ug2_filter=SCREEN_V,
                       points_b=second).grid_points


@pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
class TestAPairThatRestsBeyondTheScan:
    """Each tube of a pair stands at the supply voltage as well. Curves that
    ended 50 V before it told 3.6 W of 4.1, and nothing was said."""

    ENDS_AT_V = 250.0
    PAIR_UB_V = 300.0

    def _run(self, first: List[Dict], second: Optional[List[Dict]], method: str,
             ub: float = PAIR_UB_V) -> OptimizerResult:
        return optimize_pp(first, ub=ub, constraints=OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=20.0, pp_ra_dc=0.0, pa_max_w=NO_LIMIT_W,
            ug1_range=(-12.0, -10.0), ug1_steps=2, ra_range=(20.0, 40.0), ra_steps=2,
            hd_method=method, target=OPT_TARGET_MAX_POUT), points_b=second)

    @pytest.fixture(scope="class")
    def triode(self) -> Tuple[object, List[Dict], List[Dict]]:
        model, whole = quick_triode("12AU7")
        assert max(p["ua"] for p in whole) == self.PAIR_UB_V
        return model, whole, [p for p in whole if p["ua"] <= self.ENDS_AT_V]

    def test_it_is_said_of_the_run_and_of_each_point(self, triode, method: str) -> None:
        model, whole, short = triode
        found = self._run(short, None, method)
        assert OPT_WARN_REST_BEYOND_SCAN in found.warnings
        assert found.grid_points
        for point in found.grid_points:
            assert point.rest_beyond_scan_v == pytest.approx(self.PAIR_UB_V - self.ENDS_AT_V)
            assert point.pa_mw == pytest.approx(
                self.PAIR_UB_V * model.ia(self.PAIR_UB_V, point.ug1, 0.0), rel=0.1)
        # (at its last reading, and well inside it)
        for ub in (self.PAIR_UB_V, self.ENDS_AT_V - 10.0):
            found = self._run(whole, None, method, ub)
            assert OPT_WARN_REST_BEYOND_SCAN not in found.warnings
            assert found.grid_points and not any(p.rest_beyond_scan_v for p in found.grid_points)

    @pytest.mark.parametrize("past, told", ((2.0, 0.0), (2.5, 2.5)))
    def test_two_volts_are_its_last_reading(
            self, triode, method: str, past: float, told: float) -> None:
        found = self._run(triode[1], None, method, self.PAIR_UB_V + past)
        assert found.grid_points and {
            round(p.rest_beyond_scan_v, 6) for p in found.grid_points} == {told}

    def test_the_shorter_of_two_different_tubes_counts(self, triode, method: str) -> None:
        _, whole, short = triode
        for first, second in ((whole, short), (short, whole)):
            found = self._run(first, second, method)
            assert found.grid_points and all(
                p.rest_beyond_scan_v == pytest.approx(self.PAIR_UB_V - self.ENDS_AT_V)
                for p in found.grid_points)
            assert OPT_WARN_REST_BEYOND_SCAN in found.warnings

    def test_the_best_point_is_among_those_asked(
            self, triode, method: str, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[List[Optional[OptPoint]]] = []
        monkeypatch.setattr(optimizer_module, "_rest_is_an_estimate",
                            lambda offered: asked.append(list(offered)) or [])
        found = self._run(triode[1], None, method)
        assert asked == [[found.best, *found.pareto_front]]


def test_a_pair_figured_by_its_model_reads_no_curves() -> None:
    model, whole = quick_triode("12AU7")
    short = [p for p in whole if p["ua"] <= 250.0]
    found = optimize_pp(short, ub=300.0, constraints=OptimizerConstraints(
        circuit=CIRCUIT_PP, pp_raa=20.0, pp_ra_dc=0.0, pa_max_w=NO_LIMIT_W,
        ug1_range=(-11.0, -11.0), ug1_steps=1, ra_range=(20.0, 40.0), ra_steps=2,
        hd_method=HD_METHOD_DFT), model=model)
    assert found.grid_points and not any(p.rest_beyond_scan_v for p in found.grid_points)
    assert OPT_WARN_REST_BEYOND_SCAN not in found.warnings


@pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
class TestAPairOfTwoDifferentTubes:
    """One draws two fifths more than the other. The bias voltages of the run
    are grid levels of the scan."""

    MORE = 1.4

    def test_the_hotter_one_is_weighed(self, pentode: List[Dict], method: str) -> None:
        other = [dict(p, ia=self.MORE * p["ia"]) for p in pentode]
        for first, second in ((pentode, other), (other, pentode)):
            found = _pair(first, second, method=method)
            assert found
            for point in found:
                current = self.MORE * _reading(pentode, round(point.ug1, 6), SUPPLY_V)
                assert point.pa_mw == pytest.approx(SUPPLY_V * current, rel=0.01)

    def test_the_limit_holds_for_both(self, pentode: List[Dict], method: str) -> None:
        other = [dict(p, ia=self.MORE * p["ia"]) for p in pentode]
        alone = {round(p.ug1, 3) for p in _pair(pentode, None, limit_w=LIMIT_W, method=method)
                 if p.valid}
        paired = {round(p.ug1, 3) for p in _pair(pentode, other, limit_w=LIMIT_W, method=method)
                  if p.valid}
        assert paired and paired < alone

    def test_the_weaker_one_is_the_first_to_cut_off(
            self, pentode: List[Dict], method: str) -> None:
        other = [dict(p, ia=self.MORE * p["ia"]) for p in pentode]
        for first, second in ((pentode, other), (other, pentode)):
            for point in _pair(first, second, method=method):
                current = _reading(pentode, round(point.ug1, 6), SUPPLY_V)
                assert point.p_classA_w == pytest.approx(
                    current ** 2 * point.ra / 2000.0, rel=0.02)


@pytest.mark.parametrize("method", [pp_distortion, compute_distortion_chebyshev_pp])
class TestTheClassOfAPairOfTwo:
    """The same tube twice, the second cut off one grid step later: at one
    bias the first is nearer to its cut-off. The class of the pair was read
    off whichever tube was named first."""

    # bias and swing with which every end stands on a measured level
    ENDS = ((-12.0, 3.0), (-9.0, 4.5), (-7.5, 6.0), (-7.5, 3.0))
    PAST_THE_CUT_OFF = (-12.0, 6.0)
    # ... and one the other tube still conducts at
    PAST_THAT_OF_ONE = (-12.0, 5.0)

    @staticmethod
    def _two(points: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        step = _levels(points)[1] - _levels(points)[0]
        return points, [dict(p, ug1=p["ug1"] - step) for p in points]

    def _figures(self, method, first, second, bias: float, swing: float) -> Dict:
        line = PushPullLoadLine(SUPPLY_V, 8.0, ra_dc=0.0)
        found = method(first, load_line=line, ug1_bias=bias, half_swing=swing, points_b=second,
                       ug2_filter=SCREEN_V)
        assert found and found["half_swing"] == pytest.approx(swing)
        return found

    def test_each_tube_is_lowest_at_its_own_end(self, pentode: List[Dict], method) -> None:
        one, other = self._two(pentode)
        for bias, swing in self.ENDS:
            this_way = self._figures(method, one, other, bias, swing)
            that_way = self._figures(method, other, one, bias, swing)
            assert this_way["i_min_per_tube"] == pytest.approx(that_way[KEY_I_MIN_TUBE_B], rel=1e-3)
            assert this_way[KEY_I_MIN_TUBE_B] == pytest.approx(that_way["i_min_per_tube"], rel=1e-3)
            assert this_way["i_min_per_tube"] < this_way[KEY_I_MIN_TUBE_B]
            assert this_way[KEY_I_MIN_TUBE_B] < this_way[KEY_IQ_TUBE_B]

    def test_a_pair_of_one_tube_has_one_figure(self, pentode: List[Dict], method) -> None:
        assert self._figures(method, pentode, None, -9.0, 4.5)[KEY_I_MIN_TUBE_B] is None

    def test_the_one_nearer_to_its_cut_off_names_the_class(
            self, pentode: List[Dict], method) -> None:
        one, other = self._two(pentode)
        wanted = OptimizerConstraints(circuit=CIRCUIT_PP, pp_ra_dc=0.0, pa_max_w=NO_LIMIT_W)
        name = (HD_METHOD_5POINT if method is pp_distortion else HD_METHOD_CHEBYSHEV)
        classes = []
        for bias, swing in (self.PAST_THE_CUT_OFF, self.PAST_THAT_OF_ONE, *self.ENDS):
            both = {PairOfTubes(
                first, second, wanted, name, ug2_filter=SCREEN_V, ug2_supply=SCREEN_V, model=None,
            ).point(StageSetting(SUPPLY_V, SCREEN_V, bias, 8.0, NO_COUPLING, swing)).amp_class
                for first, second in ((one, other), (other, one))}
            assert len(both) == 1, (bias, swing, both)
            classes += both
        assert set(classes) == {STAGE_CLASS_A, STAGE_CLASS_AB}


class TestToWhatOutputAPairStaysInClassA:

    @pytest.mark.parametrize("winding", [0.0, 0.1, 0.25])
    def test_it_is_where_a_straight_tube_cuts_off(self, winding: float) -> None:
        """The pair itself solved sample by sample: the drive is raised until
        the off-going tube has no current left, and the output at that drive
        is compared with the formula. A cathode winding needs more drive and
        adds its turns to the load."""
        coupling = StageCoupling(cathode_winding=winding)
        line = build_stage_load_line(CIRCUIT_PP, UB, RAA, ra_dc=0.0, coupling=coupling)
        assert isinstance(line, PushPullLoadLine)
        tube = wrap_model_for_stage(_LinearTube(), coupling, ub=UB, ug2_supply=0.0)

        def at(drive: float) -> Dict:
            return compute_distortion_dft_pp(tube, line, BIAS, drive)

        conducting, cut = 1.0, 60.0
        assert at(conducting)["i_min_per_tube"] > 0.0 == at(cut)["i_min_per_tube"]
        while cut - conducting > 1e-3:
            middle = 0.5 * (conducting + cut)
            if at(middle)["i_min_per_tube"] > 0.0:
                conducting = middle
            else:
                cut = middle
        rest = _LinearTube.ia(UB, BIAS)
        output = at(conducting)["pout_fund_mw"] / 1000.0
        assert class_a_power_w(rest, line.ra_aa) == pytest.approx(output, rel=0.01)

    @pytest.mark.parametrize("winding", [0.0, 0.25])
    def test_the_run_takes_the_load_the_tubes_see(self, winding: float) -> None:
        """The figure of the list, of a stage with a winding in its cathodes:
        its turns are in series with those of the anode."""
        model, points = quick_pentode("EL84")
        wanted = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0, pp_ra_dc=0.0, pa_max_w=NO_LIMIT_W,
            ug1_range=(-12.0, -9.0), ug1_steps=2, ra_range=(6.0, 10.0), ra_steps=2,
            hd_method=HD_METHOD_DFT, cathode_winding=winding)
        found = optimize_pp(points, ub=SUPPLY_V, constraints=wanted, ug2_filter=SCREEN_V,
                            model=model).grid_points
        assert found and {p.cathode_winding for p in found} == {winding}
        for point in found:
            current = model.ia(SUPPLY_V, point.ug1, SCREEN_V)
            assert point.p_classA_w == pytest.approx(
                current ** 2 * point.ra * (1.0 + winding) ** 2 / 2000.0, rel=0.02)

    def test_the_example_of_the_books(self) -> None:
        """A pair of 6L6 as triodes on 5 kOhm, 109 mA for the two of them (one
        could not bear it), is said to leave class A at 7.5 W."""
        assert class_a_power_w(109.0 / 2.0, 5.0) == pytest.approx(7.5, abs=0.2)

    def test_it_is_the_least_of_a_tube_whose_curves_bend(self) -> None:
        """By its curves such a pair is in class A at outputs beyond the
        figure, and never out of it below: the table says "at least". The
        outputs are those of the pair solved sample by sample."""
        model, points = quick_pentode("EL84")
        outputs = {STAGE_CLASS_A: [], STAGE_CLASS_AB: [], STAGE_CLASS_B: []}
        for point in _pair(points, None):
            solved = compute_distortion_dft_pp(
                model, PushPullLoadLine(SUPPLY_V, point.ra, ra_dc=0.0), point.ug1,
                point.half_swing or point.max_swing, ug2=SCREEN_V)
            outputs[point.amp_class].append(
                solved["pout_fund_mw"] / 1000.0 / point.p_classA_w)
        assert max(outputs[STAGE_CLASS_A]) > 1.0
        assert min(outputs[STAGE_CLASS_AB] + outputs[STAGE_CLASS_B]) > 1.0

    def test_the_table_says_at_least(self) -> None:
        point = _pair(quick_pentode("EL84")[1], None)[0]
        dialog = OptimizerTopNDialog([point], circuit=CIRCUIT_PP)
        headers = [dialog.table.horizontalHeaderItem(column).text()
                   for column in range(dialog.table.columnCount())]
        shown = dialog.table.item(0, headers.index(t("amp.opt_col_pa"))).text()
        assert shown == f"{AT_LEAST_MARK} {point.p_classA_w:.2f} W"
        dialog.close()
