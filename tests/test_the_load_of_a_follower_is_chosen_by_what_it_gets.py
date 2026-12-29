"""A tool that chooses the load of a cathode follower goes by the power that load
receives.

The output power of the stage is spent in Rk and Rl side by side, and the whole of
it grows with an Rl that takes next to none: for the most power the optimizer
offered 50 kOhm behind an Rk of 2, and an EL84 of "3.2 W" gave the load 0.12.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import pytest

from app.main_window import MainWindow
from app.stage_text import point_figures
from i18n_setup import t
from lm19.amplifier import find_intersections, sweep_follower_load
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_SE, HD_METHOD_5POINT, OPT_TARGET_MAX_POUT, OPT_TARGET_MIN_THD,
)
from lm19.amplifier.distortion import single_ended_figures
from lm19.amplifier.loadlines import CathodeFollowerLoadLine
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.optimizer import OptimizerConstraints, OptimizerResult, OptPoint, optimize_measurements, optimize_model
from lm19.tube_sim import load_model
from tests.test_the_load_sweep_is_of_the_circuit_on_the_panel import _scan

# (an optimizer goes over some hundreds of stages)
pytestmark = pytest.mark.timeout(60)

UB, RK = 250.0, 10.0
LOADS = (1.0, 100.0)


@pytest.fixture(scope="module")
def points() -> List[Dict]:
    return _scan()


def _asked(target: str = OPT_TARGET_MAX_POUT, **more: float) -> OptimizerConstraints:
    return OptimizerConstraints(
        target=target, circuit=CIRCUIT_CF, cf_rk=RK, pa_max_w=10.0, ug1_range=(-14.0, -2.0), ra_range=LOADS,
        ug1_steps=7, ra_steps=9, hd_method=HD_METHOD_5POINT, **more)


def _whole_and_in_the_load(points: List[Dict], point: OptPoint) -> List[float]:
    """mW, of this stage computed by itself: in Rk and Rl, and in Rl alone."""
    line = CathodeFollowerLoadLine(UB, RK, point.ra)
    whole = single_ended_figures(
        HD_METHOD_5POINT, find_intersections(points, line, ug1_bias=point.ug1), line, point.ug1,
        point.half_swing, ub=UB, points=points)["pout_mw"]
    return [whole, whole * RK / (RK + point.ra)]


class TestTheOptimizer:

    @pytest.fixture(scope="class")
    def run(self, points: List[Dict]) -> OptimizerResult:
        return optimize_measurements(points, ub=UB, constraints=_asked())

    def test_gives_a_point_the_power_of_its_load(self, points: List[Dict], run: OptimizerResult) -> None:
        offered = [point for point in run.grid_points if point.valid]
        assert len({point.ra for point in offered}) >= 5
        for point in offered[::7]:
            assert point.pout_mw == pytest.approx(_whole_and_in_the_load(points, point)[1], rel=0.01)

    def test_offers_the_load_that_gets_the_most(self, points: List[Dict], run: OptimizerResult) -> None:
        by_hand = {id(point): _whole_and_in_the_load(points, point) for point in run.grid_points if point.valid}
        most_whole, most_in_the_load = (max(by_hand.values(), key=lambda both: both[at]) for at in (0, 1))
        # (a scene where the two are two stages, and the one is not the other's next)
        assert most_whole[1] < 0.8 * most_in_the_load[1]
        assert run.best.pout_mw == pytest.approx(most_in_the_load[1], rel=0.01)

    def test_holds_the_least_power_asked_for_to_it(self, points: List[Dict], run: OptimizerResult) -> None:
        least_w = 0.5 * run.best.pout_mw / 1000.0
        asked = _asked(OPT_TARGET_MIN_THD, pout_min_w=least_w)
        best = optimize_measurements(points, ub=UB, constraints=asked).best
        whole, in_the_load = _whole_and_in_the_load(points, best)
        assert in_the_load >= 1000.0 * least_w and whole > in_the_load

    def test_on_a_model_too(self, points: List[Dict]) -> None:
        run = optimize_model(load_model("ECC82"), replace(_asked(), ub_range=(UB, UB)), points=points)
        assert run.best is not None and run.best.on_model
        assert run.best.pout_mw == pytest.approx(_whole_and_in_the_load(points, run.best)[1], rel=0.05)

    def test_a_signal_of_a_light_load_is_no_missing_one(self, points: List[Dict], run: OptimizerResult) -> None:
        """Little of it goes into 100 kOhm: the stage is there all the same."""
        assert any(point.valid and point.ra == pytest.approx(LOADS[1]) for point in run.grid_points)


def test_the_sweep_of_the_plots_draws_that_power(points: List[Dict]) -> None:
    rows = sweep_follower_load(points, UB, RK, 5.0, 100.0, ug1_bias=-6.0, half_swing=30.0, steps=12)
    assert len(rows) >= 8
    for row in rows:
        line = CathodeFollowerLoadLine(UB, RK, row["ra"])
        whole = single_ended_figures(HD_METHOD_5POINT, find_intersections(points, line, ug1_bias=-6.0), line,
                                     -6.0, 30.0, ub=UB, points=points)["pout_mw"]
        assert row["pout_mw"] == pytest.approx(whole * RK / (RK + row["ra"]), rel=1e-6)


def test_without_an_external_load_the_resistor_is_the_load() -> None:
    assert CathodeFollowerLoadLine(UB, RK, 0.0).load_share == 1.0


def test_a_point_says_whose_power_it_is(points: List[Dict]) -> None:
    point = optimize_measurements(points, ub=UB, constraints=_asked()).best
    said = point_figures(point, CIRCUIT_CF, t)
    assert "Rl" in said and f"{point.pout_mw / 1000.0:.3f}" in said
    assert "Rl" not in point_figures(point, CIRCUIT_SE, t)


class TestTheAppliedPoint:

    def test_is_held_against_the_power_in_the_load(self, window: MainWindow, points: List[Dict]) -> None:
        """The panel gives both: the figures of the stage, and what Rl gets."""
        window.plot_mgr.points = points
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.render_all()
        panel = window.amp_control_panel
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_CF))
        panel.ub_spin.setValue(UB)
        panel.cf_rk_spin.setValue(RK)
        panel.hd_method_combo.setCurrentIndex(panel.hd_method_combo.findData(HD_METHOD_5POINT))
        best = optimize_measurements(points, ub=UB, constraints=replace(
            _asked(), fields=panel.stage_fields())).best
        window.amplifier.optimizer.apply(best)
        whole = window.amplifier.result.per_source[SOURCE_MEASUREMENTS].dist["pout_mw"]
        assert whole > 1.05 * best.pout_mw
        assert window.amplifier.optimizer.check_of(best) == ""
        assert window.amplifier.optimizer.check_of(replace(best, pout_mw=whole)) != ""
