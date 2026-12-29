"""A stage behind a transformer swings around the point of its MEAN current.

The winding lets no direct voltage stand across it. A curved characteristic
rectifies, the mean current leaves that of the rest point, and the load line
goes with it. Read on the line of the rest point, a pentode at a load too high
for it gave twice the power its supply delivers: an EL84 on 50 kOhm - 20.8 W of
the 11 drawn, where 1.4 come out.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier import (
    CathodeFollowerLoadLine,
    TransformerLoadLine,
    compute_distortion_dft,
    find_intersections,
    find_stage_intersections,
    sweep_amplitude,
    sweep_ra,
)
from lm19.amplifier.constants import (
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    OPT_TARGET_MAX_POUT,
)
from lm19.amplifier.distortion import (
    MeasuredStage,
    compute_imd_on_curves,
    compute_imd_model,
    line_under_signal,
    single_ended_figures,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.optimizer import OptimizerConstraints, optimize_model
from lm19.tube_model_base import model_ia_array
from lm19.tube_sim import ScanGrid, load_model
from tests._fixtures import LawTriode, stage_of

pytestmark = [pytest.mark.smoke_analysis]

METHODS = (HD_METHOD_DFT, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV)
PENTODE = load_model("EL84")
UB, BIAS, SCREEN_V, WINDING = 250.0, -7.3, 250.0, 0.2
# From the load of the datasheet to one five times too high for the tube.
LOADS = (5.2, 10.0, 26.0)


def _from_rest(model: Any, ub: float, ra: float, ra_dc: float, bias: float, swing: float,
               ug2: float) -> Tuple[float, np.ndarray]:
    """The stage in time, from the moment the signal comes: the current of
    the winding is moved by the voltage left across it, a period at a time,
    until none is left on average. ``(its current, the anode over a period)``."""
    grid = bias + swing * np.cos(2.0 * np.pi * (np.arange(256) + 0.5) / 256)
    winding = float(model.ia(ub, bias, ug2))
    for _ in range(400):
        behind_it = ub - ra_dc * winding
        low, high = np.zeros_like(grid), np.full_like(grid, behind_it + ra * winding + 1.0)
        for _halving in range(50):
            anode = (low + high) / 2.0
            draws_more = model_ia_array(model, anode, grid, ug2) > winding + (behind_it - anode) / ra
            low, high = np.where(draws_more, low, anode), np.where(draws_more, anode, high)
        across = float((behind_it - anode).mean())
        if abs(across) < 1e-3:
            break
        winding += 0.7 * across / ra
    return winding, anode


def _scan(top: float = 3.2 * UB) -> List[Dict]:
    """The tube measured to where the signal takes its anode."""
    return PENTODE.generate_scan(ScanGrid(ua=(0.0, top, 5.0), ug1=(-20.0, 0.0, 0.5), ug2=(SCREEN_V, SCREEN_V, 1.0)))


@pytest.fixture(scope="module")
def scan() -> List[Dict]:
    return _scan()


class TestTheStageInTime:

    @pytest.mark.parametrize("ra", LOADS)
    def test_settles_where_the_figures_are_read(self, ra: float) -> None:
        mean_ma, anode = _from_rest(PENTODE, UB, ra, WINDING, BIAS, -BIAS, SCREEN_V)
        dist = compute_distortion_dft(PENTODE, TransformerLoadLine(UB, WINDING, ra), BIAS, -BIAS, ug2=SCREEN_V)
        assert dist["ia_mean"] == pytest.approx(mean_ma, rel=2e-3)
        assert dist["ua_mean"] == pytest.approx(UB - WINDING * mean_ma, rel=1e-3)
        fundamental = abs(np.fft.rfft(anode)[1]) * 2.0 / len(anode)
        assert dist["pout_fund_mw"] == pytest.approx(fundamental ** 2 / ra / 2.0, rel=5e-3)
        # and the tube rests where it rests
        assert dist["ia_0"] == pytest.approx(PENTODE.ia(dist["ua_0"], BIAS, SCREEN_V), rel=1e-4)
        assert dist["ua_0"] == pytest.approx(UB - WINDING * dist["ia_0"], rel=1e-3)

    def test_the_load_too_high_for_a_pentode(self) -> None:
        """The mean falls to a third of the current it rests at."""
        dist = compute_distortion_dft(PENTODE, TransformerLoadLine(214.0, 0.0, 50.0), -6.1, 6.1, ug2=249.0, ub=214.0)
        assert dist["ia_mean"] < 0.4 * dist["ia_0"]
        assert dist["pout_fund_mw"] == pytest.approx(1360.0, rel=0.02)
        assert dist["pout_mw"] < 0.6 * dist["pdc_mw"]


@pytest.mark.parametrize("name, ub, bias, ug2, ra", [
    ("EL84", 250.0, -7.3, 250.0, 5.2), ("EL34", 250.0, -13.5, 265.0, 2.0), ("KT88", 400.0, -40.0, 300.0, 3.5),
    ("300B", 400.0, -80.0, 0.0, 3.0), ("2A3", 250.0, -45.0, 0.0, 2.5), ("ECC83", 250.0, -2.0, 0.0, 100.0)])
@pytest.mark.parametrize("load_share", [0.5, 1.0, 5.0, 15.0])
def test_no_more_comes_out_than_goes_in(name: str, ub: float, bias: float, ug2: float, ra: float,
                                        load_share: float) -> None:
    """What the supply gives under the signal is what the anode, the load and
    the winding take of it."""
    line = TransformerLoadLine(ub, 0.02 * ra, load_share * ra)
    dist = compute_distortion_dft(load_model(name), line, bias, -bias, ug2=ug2, ub=ub)
    in_the_load = dist["pout_fund_mw"] * (1.0 + (dist["thd"] / 100.0) ** 2)
    in_the_winding = line.ra_dc * dist["ia_mean"] ** 2
    assert dist["pa_avg_mw"] + in_the_load + in_the_winding == pytest.approx(dist["pdc_mw"], rel=0.02)


class TestATriode:

    TUBE = LawTriode()
    LINE = TransformerLoadLine(250.0, 0.2, 10.0)

    def _shift(self, swing: float) -> Tuple[float, Dict]:
        dist = compute_distortion_dft(self.TUBE, self.LINE, -7.0, swing)
        return dist["ia_mean"] - dist["ia_0"], dist

    def test_its_mean_rises_as_the_handbook_has_it(self) -> None:
        """By the second harmonic of the current, and once more for the line
        that rises with it: 1 + the load over the internal resistance."""
        shift, dist = self._shift(4.0)
        ua, ia = dist["ua_0"], dist["ia_0"]
        internal = 2.0 / (self.TUBE.ia(ua + 1.0, -7.0) - self.TUBE.ia(ua - 1.0, -7.0))
        assert ia > 0 and dist["hd2"] > 1.0
        assert shift == pytest.approx(dist["hd2"] / 100.0 * dist["b1"] * (1.0 + self.LINE.ra_ac / internal), rel=0.05)

    def test_a_small_signal_leaves_it_at_rest(self) -> None:
        shift, dist = self._shift(0.1)
        assert abs(shift) < 1e-3 * dist["ia_0"]


class TestAFollower:

    def test_with_a_load_behind_a_capacitor(self) -> None:
        """The capacitor passes no direct current either."""
        tube = load_model("ECC82")
        line = CathodeFollowerLoadLine(250.0, rk=2.0, rl=2.0)
        scan = tube.generate_scan(ScanGrid(ua=(0.0, 300.0, 5.0), ug1=(-30.0, 0.0, 0.5), ug2=(0.0, 0.0, 1.0)))
        stage = MeasuredStage(scan, line, -8.0)
        under = stage.line_under(12.0)
        assert under.mean_ma > stage.rest["ia"]
        crossings = stage.crossings_under(12.0)
        at = -8.0 + 12.0 * np.cos(2.0 * np.pi * (np.arange(256) + 0.5) / 256)
        ua, ia = (np.interp(at, [p["ug1"] for p in crossings], [p[key] for p in crossings]) for key in ("ua", "ia"))
        assert ia.mean() == pytest.approx(under.mean_ma, rel=1e-3)
        assert ua.mean() == pytest.approx(250.0 - 2.0 * ia.mean(), rel=1e-3)

    def test_without_one_every_mean_leaves_its_line_where_it_is(self) -> None:
        line = CathodeFollowerLoadLine(250.0, rk=10.0, rl=0.0)
        assert line_under_signal(load_model("ECC82"), line, -8.0, np.linspace(-16.0, 0.0, 64)) is line


class TestEveryWayToTheFigures:
    """By each method, on the model and on the curves it was measured to."""

    @pytest.mark.parametrize("ra", LOADS)
    @pytest.mark.parametrize("method", METHODS)
    def test_the_model(self, method: str, ra: float) -> None:
        line = TransformerLoadLine(UB, WINDING, ra)
        levels = [float(u) for u in np.arange(-15.0, 0.1, 1.0)]
        crossings = find_stage_intersections(PENTODE, line, levels, ug2=SCREEN_V, ua_range=(0.1, 2.0 * UB), ug1_bias=BIAS)
        dist = single_ended_figures(method, crossings, line, BIAS, -BIAS, ub=UB, model=PENTODE, ug2=SCREEN_V,
                                    ua_max=2.0 * UB)
        self._is_the_stage(dist, ra, thd_pp=3.0 if method == HD_METHOD_5POINT else 0.3)

    @pytest.mark.parametrize("ra", LOADS)
    @pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
    def test_the_curves(self, scan: List[Dict], method: str, ra: float) -> None:
        line = TransformerLoadLine(UB, WINDING, ra)
        dist = single_ended_figures(method, find_intersections(scan, line, ug1_bias=BIAS), line, BIAS, -BIAS, ub=UB,
                                    points=scan)
        self._is_the_stage(dist, ra, thd_pp=3.0 if method == HD_METHOD_5POINT else 1.0)

    @staticmethod
    def _is_the_stage(dist: Dict, ra: float, thd_pp: float) -> None:
        by_hand = stage_of(PENTODE, UB, ra, BIAS, -BIAS, SCREEN_V, ra_dc=WINDING)
        assert {key: dist[key] for key in ("ia_0", "ua_0", "ia_mean")} == pytest.approx(
            {"ia_0": by_hand["ia_0"], "ua_0": by_hand["ua_0"], "ia_mean": by_hand["ia_avg"]}, rel=0.01)
        assert dist["pout_mw"] == pytest.approx(by_hand["pout_mw"], rel=0.02)
        assert dist["pdc_mw"] == pytest.approx(by_hand["pdc_avg_mw"], rel=0.01)
        assert dist["pa_signal_mw"] == pytest.approx(by_hand["pa_avg_mw"], rel=0.05)
        assert dist["thd"] == pytest.approx(by_hand["thd"], abs=thd_pp)

    def test_curves_of_such_a_stage_have_to_come_with_it(self, scan: List[Dict]) -> None:
        line = TransformerLoadLine(UB, WINDING, 5.2)
        crossings = find_intersections(scan, line, ug1_bias=BIAS)
        with pytest.raises(ValueError, match="moves the line"):
            single_ended_figures(HD_METHOD_5POINT, crossings, line, BIAS, 5.0)

    def test_two_tones_have_a_mean_of_their_own(self, scan: List[Dict]) -> None:
        line = TransformerLoadLine(UB, WINDING, 10.0)
        read = compute_imd_on_curves(scan, line, BIAS, 6.0)
        solved = compute_imd_model(PENTODE, line, BIAS, 6.0, ug2=SCREEN_V)
        assert read["imd2"] == pytest.approx(solved["imd2"], abs=1.0)
        assert read["imd3"] == pytest.approx(solved["imd3"], abs=1.0)


@pytest.mark.parametrize("top, ra, swing", [(400.0, 10.0, None), (350.0, 5.2, 6.0), (500.0, 26.0, None)])
def test_a_scan_that_ends_early_moves_the_line_by_the_swing_it_holds(top: float, ra: float,
                                                                     swing: Optional[float]) -> None:
    """The line that a wide signal has moved leaves the curves of a short scan
    behind, and the stage is read at the swing they hold there. It is of the
    mean current of THAT swing: left where the wide one had put it, the stage
    was read on a line none of its signals gives."""
    stage = MeasuredStage(_scan(top), TransformerLoadLine(UB, WINDING, ra), BIAS)
    line = stage.line_under(swing)
    met = sorted(stage.crossings(line), key=lambda p: p["ug1"])
    held = min(BIAS - met[0]["ug1"], met[-1]["ug1"] - BIAS)
    assert 0.1 < held < (swing or -BIAS) - 1.0          # (the scene: it does not hold the one asked for)
    cycle = BIAS + held * np.cos(2.0 * np.pi * (np.arange(256) + 0.5) / 256)
    mean = float(np.interp(cycle, [p["ug1"] for p in met], [p["ia"] for p in met]).mean())
    assert line.mean_ma == pytest.approx(mean, rel=0.01)


class TestWhatStandsBesideTheFigures:

    @staticmethod
    def _panel(scan: List[Dict], ra: float, source: str, method: str) -> Any:
        engine = AmplifierEngine()
        engine.set_data(scan, series_labels={}, srk=None, is_triode=False, series_models={1: PENTODE},
                        series_model_parents={1: 0})
        return engine, engine.analyze(AmpParams(
            circuit=CIRCUIT_SE_XFMR, ub=UB, ra=ra, ra_dc=WINDING, ug1_bias=BIAS, half_swing=-BIAS, ug2_filter=SCREEN_V,
            hd_method=method, sources=[source], pa_max=12.0, amp_steps=5, ra_steps=5))

    @pytest.mark.parametrize("source, method", [
        (MODEL_TYPE_KOREN, HD_METHOD_DFT), (SOURCE_MEASUREMENTS, HD_METHOD_5POINT),
        (SOURCE_MEASUREMENTS, HD_METHOD_CHEBYSHEV)])
    def test_the_panel(self, scan: List[Dict], source: str, method: str) -> None:
        by_hand = stage_of(PENTODE, UB, 26.0, BIAS, -BIAS, SCREEN_V, ra_dc=WINDING)
        _engine, result = self._panel(scan, 26.0, source, method)
        found = result.per_source[source]
        assert found.dist["pout_mw"] == pytest.approx(by_hand["pout_mw"], rel=0.02)
        # the load plot at the load of the panel, the amplitude plot at its end
        at_the_load = min(found.sweep_ra, key=lambda row: abs(row["ra"] - 26.0))
        assert at_the_load["pout_mw"] == pytest.approx(found.dist["pout_mw"], rel=1e-6)
        assert found.sweep_amp[-1]["half_swing"] == pytest.approx(-BIAS)
        assert found.sweep_amp[-1]["pout_mw"] == pytest.approx(found.dist["pout_mw"], rel=1e-3)

    @pytest.mark.parametrize("source, method", [
        (MODEL_TYPE_KOREN, HD_METHOD_DFT), (SOURCE_MEASUREMENTS, HD_METHOD_5POINT)])
    def test_the_line_of_the_plot_is_that_of_the_figures(self, scan: List[Dict], source: str, method: str) -> None:
        _engine, result = self._panel(scan, 10.0, source, method)
        view, dist = result.working_line, result.per_source[source].dist
        (ua_1, ia_1), (ua_2, ia_2) = view.polyline
        assert (ua_2 - ua_1) / (ia_1 - ia_2) == pytest.approx(10.0)
        # through the point of the mean current, a third below the one at rest
        on_the_line = ia_1 - dist["ua_mean"] / 10.0
        assert on_the_line == pytest.approx(dist["ia_mean"], rel=0.005)
        assert (view.q_ua, view.q_ia) == pytest.approx((dist["ua_0"], dist["ia_0"]), rel=0.005)
        assert ia_1 - view.q_ua / 10.0 < 0.75 * view.q_ia
        for marker in view.intersections:
            assert marker["ia"] == pytest.approx(ia_1 - marker["ua"] / 10.0, abs=0.05)
        geometry = view.swing_geometry
        assert (geometry["ua_0"], geometry["ia_0"]) == (view.q_ua, view.q_ia)
        assert geometry["pt_pos"]["ia"] == pytest.approx(dist["i_max"], rel=0.01)

    def test_the_sweeps_on_the_curves(self, scan: List[Dict]) -> None:
        line = TransformerLoadLine(UB, WINDING, 26.0)
        widest = sweep_amplitude(scan, line, BIAS, steps=6)[-1]
        by_hand = stage_of(PENTODE, UB, 26.0, BIAS, widest["half_swing"], SCREEN_V, ra_dc=WINDING)
        assert widest["pout_mw"] == pytest.approx(by_hand["pout_mw"], rel=0.02)
        rows = sweep_ra(scan, UB, 5.2, 26.0, ug1_bias=BIAS, half_swing=7.0, steps=2, transformer=True, ra_dc=WINDING)
        for row in rows:
            by_hand = stage_of(PENTODE, UB, row["ra"], BIAS, 7.0, SCREEN_V, ra_dc=WINDING)
            assert row["pout_mw"] == pytest.approx(by_hand["pout_mw"], rel=0.02)

    def test_the_optimizer_offers_no_stage_that_gives_more_than_it_takes(self) -> None:
        asked = OptimizerConstraints(
            target=OPT_TARGET_MAX_POUT, pa_max_w=12.0, circuit=CIRCUIT_SE_XFMR, ra_dc=WINDING, ug1_range=(-10.0, -4.0),
            ra_range=(3.0, 60.0), ub_range=(UB, UB), hd_method=HD_METHOD_CHEBYSHEV, ug1_steps=5, ra_steps=8)
        best = optimize_model(PENTODE, asked, ug1_values=[float(u) for u in range(-15, 1)], ug2=SCREEN_V).best
        assert best.ra < 12.0
        by_hand = stage_of(PENTODE, best.ub, best.ra, best.ug1, best.half_swing, SCREEN_V, ra_dc=WINDING)
        assert best.pout_mw == pytest.approx(by_hand["pout_mw"], rel=0.02)
        assert best.thd == pytest.approx(by_hand["thd"], abs=0.3)


@pytest.mark.parametrize("ub", [499.0, 501.0, 600.0])
def test_a_tube_rests_below_its_supply_wherever_that_stands(ub: float) -> None:
    """Above 500 V the rest point was looked for up to 500: a KT88 "rested"
    at half the current, and 505 V gave half the distortion of 501."""
    tube, line = load_model("KT88"), TransformerLoadLine(ub, 0.1, 5.0)
    dist = compute_distortion_dft(tube, line, -50.0, 40.0, ug2=300.0, ub=ub)
    assert dist["ua_0"] == pytest.approx(ub - 0.1 * dist["ia_0"], rel=1e-4)
    by_hand = stage_of(tube, ub, 5.0, -50.0, 40.0, 300.0, ra_dc=0.1)
    assert (dist["thd"], dist["pout_mw"]) == pytest.approx((by_hand["thd"], by_hand["pout_mw"]), rel=0.01)
