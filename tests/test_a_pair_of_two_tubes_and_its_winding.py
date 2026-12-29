"""Two different tubes in a push-pull pair draw two different mean currents. Their
difference goes through the winding and leaves no voltage on it: a transformer
holds none. Taken for a part of the signal it stood on the load, and the hotter
of two 300B was told 21 W where it takes 26.

The figures are held against a solution of the same pair in time, with laws of
tubes the program knows nothing of.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from lm19 import amp_engine
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier import PushPullLoadLine, sweep_pp_amplitude
from lm19.amplifier.constants import CIRCUIT_PP, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT
from lm19.amplifier.distortion import (
    KEY_IA_MEAN_TUBE_B, KEY_PA_AVG_TUBE_B, compute_distortion_chebyshev_pp_model, compute_distortion_dft_pp,
    stage_composite,
)
from lm19.constants import MODEL_TYPE_KOREN

UB, RAA, RDC, SAMPLES = 300.0, 8.0, 0.1, 512
LEVELS, ANODE = np.arange(-60.0, 0.5, 2.0), np.arange(0.0, 641.0, 20.0)


@dataclass(frozen=True)
class Triode:
    """A triode by the law of three halves: ``mu``, and mA per volt of the
    effective grid to the power 1.5."""
    mu: float
    per_volt: float
    model_type: str = MODEL_TYPE_KOREN

    def ia(self, ua: Any, ug1: Any, ug2: float = 0.0) -> Any:
        given = self.per_volt * np.maximum(np.asarray(ug1) + np.maximum(ua, 0.0) / self.mu, 0.0) ** 1.5
        return given if np.ndim(given) else float(given)

    ia_array = ia

    def ig2(self, ua: Any, ug1: Any, ug2: float = 0.0) -> Any:
        return np.zeros(np.broadcast(ua, ug1).shape) if np.ndim(ua) or np.ndim(ug1) else 0.0

    ig2_array = ig2

    def scan(self, series: int, down_to: float = -np.inf) -> List[Dict]:
        return [{"ua": float(ua), "ug1": float(ug1), "ug2": 0.0, "ia": self.ia(ua, ug1), "ig2": 0.0,
                 "series_id": series} for ug1 in LEVELS if ug1 >= down_to for ua in ANODE]


ONE = Triode(8.0, 0.9)
OF_LESS_MU, WEAKER = Triode(7.4, 0.9), Triode(8.0, 0.72)
# the other tube, the bias, V, and the half-swing, V: in class A, well into AB, and
# a quarter of the swing that pair could take
SCENES = [(OF_LESS_MU, -24.0, 8.0), (WEAKER, -24.0, 8.0), (OF_LESS_MU, -30.0, 28.0), (OF_LESS_MU, -30.0, 8.0)]


def _root(rising: Any, low: Any, high: Any) -> Any:
    low, high = np.array(low, float), np.array(high, float)
    for _ in range(60):
        middle = (low + high) / 2.0
        above = rising(middle) > 0.0
        low, high = np.where(above, low, middle), np.where(above, middle, high)
    return (low + high) / 2.0


def _in_time(a: Triode, b: Triode, bias: float, swing: float) -> Dict[str, float]:
    """The pair followed over a cycle: the direct part of the difference of
    its currents is the one that leaves the winding without a direct voltage."""
    load = RAA / 4.0
    rest_a, rest_b = (float(_root(lambda ua: tube.ia(ua, bias) - (UB - ua) / RDC, 0.0, UB)) for tube in (a, b))
    wave = swing * np.cos(2.0 * np.pi * np.arange(SAMPLES) / SAMPLES)

    def across(direct: float) -> np.ndarray:
        return _root(lambda v: v / load + direct - a.ia(rest_a - v, bias + wave) + b.ia(rest_b + v, bias - wave),
                     np.full(SAMPLES, -rest_b), np.full(SAMPLES, rest_a))

    direct = _root(lambda at: -float(across(float(at)).mean()), -60.0, 60.0)
    v = across(float(direct))
    ia_a, ia_b = a.ia(rest_a - v, bias + wave), b.ia(rest_b + v, bias - wave)
    lines = np.abs(np.fft.rfft(v))
    return {"thd": 100.0 * float(np.sqrt((lines[2:10] ** 2).sum()) / lines[1]), "hd2": 100.0 * float(lines[2] / lines[1]),
            "pout": float((v.max() - v.min()) ** 2 / load / 8.0), "mean_a": float(ia_a.mean()), "mean_b": float(ia_b.mean()),
            "pa_a": float((ia_a * (rest_a - v)).mean()), "pa_b": float((ia_b * (rest_b + v)).mean())}


def _analysed(b: Triode, bias: float, swing: Optional[float], method: str = HD_METHOD_CHEBYSHEV,
              down_to: float = -np.inf) -> Dict:
    engine = AmplifierEngine()
    engine.set_data(ONE.scan(1, down_to) + b.scan(2, down_to), is_triode=True)
    result = engine.analyze(AmpParams(
        circuit=CIRCUIT_PP, ub=UB, ug1_bias=bias, half_swing=swing, pp_raa=RAA, pp_ra_dc=RDC, hd_method=method,
        series_id=1, pp_matched=False, pp_tube_b_sid=2))
    assert result.pp_dist is not None, result.pp_dist_error
    return result.pp_dist


class TestAgainstThePairInTime:

    @pytest.mark.parametrize("b, bias, swing", SCENES)
    @pytest.mark.parametrize("method", [HD_METHOD_CHEBYSHEV, HD_METHOD_5POINT])
    def test_the_figures_on_the_measured_curves(self, b: Triode, bias: float, swing: float, method: str) -> None:
        shown, true = _analysed(b, bias, swing, method), _in_time(ONE, b, bias, swing)
        for key, figure in (("pa_avg_mw", "pa_a"), (KEY_PA_AVG_TUBE_B, "pa_b"), ("ia_mean", "mean_a"),
                            (KEY_IA_MEAN_TUBE_B, "mean_b"), ("pout_mw", "pout")):
            assert shown[key] == pytest.approx(true[figure], rel=0.02), key
        assert shown["hd2"] == pytest.approx(true["hd2"], abs=0.15)

    def test_where_one_of_them_was_not_measured_down_to_its_cut_off(self) -> None:
        """There the other carries the signal, along levels of its own; the
        difference of the two is then taken the other way round."""
        b, bias, swing = SCENES[2]
        short = _analysed(b, bias, swing, down_to=bias - 10.0)
        true = _in_time(ONE, b, bias, swing)
        assert (short["pa_avg_mw"], short[KEY_PA_AVG_TUBE_B], short["pout_mw"]) == pytest.approx(
            (true["pa_a"], true["pa_b"], true["pout"]), rel=0.01)
        assert short["hd2"] == pytest.approx(true["hd2"], abs=0.1)

    @pytest.mark.parametrize("b, bias, swing", SCENES)
    @pytest.mark.parametrize("solve", [compute_distortion_dft_pp, compute_distortion_chebyshev_pp_model])
    def test_and_those_on_two_models(self, b: Triode, bias: float, swing: float, solve: Any) -> None:
        given = solve(ONE, PushPullLoadLine(UB, ra_aa=RAA, ra_dc=RDC), ug1_bias=bias, half_swing=swing, model_b=b)
        true = _in_time(ONE, b, bias, swing)
        assert (given["thd"], given["hd2"]) == pytest.approx((true["thd"], true["hd2"]), abs=0.1)
        assert given["pout_mw"] == pytest.approx(true["pout"], rel=0.01)
        assert given["pa_avg_mw"] == pytest.approx(true["pa_a"], rel=0.01)

    def test_the_hotter_tube_is_not_told_cooler(self) -> None:
        """The two swapped, each has its figures still; and the scene is one
        where a voltage on the winding would have shown."""
        b, bias, swing = SCENES[0]
        shown = _analysed(b, bias, swing)
        assert shown[KEY_PA_AVG_TUBE_B] > 1.2 * shown["pa_avg_mw"]
        engine = AmplifierEngine()
        engine.set_data(ONE.scan(1) + b.scan(2), is_triode=True)
        turned = engine.analyze(AmpParams(
            circuit=CIRCUIT_PP, ub=UB, ug1_bias=bias, half_swing=swing, pp_raa=RAA, pp_ra_dc=RDC,
            hd_method=HD_METHOD_CHEBYSHEV, series_id=2, pp_matched=False, pp_tube_b_sid=1)).pp_dist
        assert (turned["pa_avg_mw"], turned[KEY_PA_AVG_TUBE_B]) == pytest.approx(
            (shown[KEY_PA_AVG_TUBE_B], shown["pa_avg_mw"]), rel=1e-3)


class TestTheSwingItIsReadAt:
    """The mean currents are those of a swing: so is where the pair stands."""

    def test_a_sweep_solves_the_pair_at_each_of_its_swings(self) -> None:
        b, bias, _swing = SCENES[0]
        line = PushPullLoadLine(UB, ra_aa=RAA, ra_dc=RDC)
        rows = sweep_pp_amplitude(ONE.scan(1), line, bias, points_b=b.scan(2), steps=6)
        assert len(rows) >= 3
        for row in rows:
            at_that = _analysed(b, bias, row["half_swing"], HD_METHOD_5POINT)
            assert (row["thd"], row["pout_mw"], row[KEY_PA_AVG_TUBE_B]) == pytest.approx(
                (at_that["thd"], at_that["pout_mw"], at_that[KEY_PA_AVG_TUBE_B]), rel=1e-3)

    def test_the_line_on_the_plot_is_of_the_figures(self) -> None:
        b, bias, swing = SCENES[2]
        engine = AmplifierEngine()
        engine.set_data(ONE.scan(1) + b.scan(2), is_triode=True)
        params = AmpParams(circuit=CIRCUIT_PP, ub=UB, ug1_bias=bias, half_swing=swing, pp_raa=RAA, pp_ra_dc=RDC,
                           hd_method=HD_METHOD_CHEBYSHEV, series_id=1, pp_matched=False, pp_tube_b_sid=2)
        drawn = engine.analyze(params).working_line.pp_composite
        line = PushPullLoadLine(UB, ra_aa=RAA, ra_dc=RDC)
        of_the_swing, of_the_widest = (
            stage_composite(ONE.scan(1), b.scan(2), line, ug1_bias=bias, half_swing=at) for at in (swing, None))
        currents = [[point["ia_composite"] for point in curve] for curve in (drawn, of_the_swing, of_the_widest)]
        assert currents[0] == pytest.approx(currents[1], abs=1e-6)
        assert currents[1] != pytest.approx(currents[2], abs=0.05)

    def test_two_tubes_alike_stand_where_one_does(self) -> None:
        """The same tube measured twice is a matched pair."""
        line = PushPullLoadLine(UB, ra_aa=RAA, ra_dc=RDC)
        one, twice = (stage_composite(ONE.scan(1), of_b, line, ug1_bias=-24.0, half_swing=8.0)
                      for of_b in (None, ONE.scan(2)))
        assert [point["ia_composite"] for point in twice] == pytest.approx(
            [point["ia_composite"] for point in one], abs=1e-3)

    def test_the_method_without_a_model_is_the_one_named(self) -> None:
        """(DFT solves one model of a matched pair: two tubes are read off
        their curves, and by the same rule.)"""
        b, bias, swing = SCENES[0]
        assert _analysed(b, bias, swing, HD_METHOD_DFT)[KEY_PA_AVG_TUBE_B] == pytest.approx(
            _in_time(ONE, b, bias, swing)["pa_b"], rel=0.02)


class TestTheSurfacesOfItsCurves:
    """"Auto Q" weighs fifty biases of one pair: the curves were put together
    anew at each, two seconds of every three it took."""

    @staticmethod
    def _asked(**more: Any) -> AmpParams:
        return AmpParams(**{**dict(
            circuit=CIRCUIT_PP, ub=UB, ug1_bias=-24.0, half_swing=8.0, pp_raa=RAA, pp_ra_dc=RDC,
            hd_method=HD_METHOD_CHEBYSHEV, series_id=1, pp_matched=False, pp_tube_b_sid=2), **more})

    def test_are_put_together_once_for_the_data(self, monkeypatch: pytest.MonkeyPatch) -> None:
        built: List[Any] = []
        real = amp_engine.build_pair_surfaces
        monkeypatch.setattr(amp_engine, "build_pair_surfaces", lambda *of: built.append(of) or real(*of))
        engine = AmplifierEngine()
        engine.set_data(ONE.scan(1) + OF_LESS_MU.scan(2), is_triode=True)
        for bias in (-24.0, -26.0, -28.0):
            assert engine.analyze(self._asked(ug1_bias=bias)).pp_dist is not None
        assert len(built) == 1

    def test_are_of_the_two_tubes_asked_for_and_of_the_data_now(self) -> None:
        """Each choice against an engine that has nothing kept from another."""
        def with_data(engine: AmplifierEngine, *others: Triode) -> AmplifierEngine:
            points = [point for sid, tube in enumerate((ONE, *others), 1) for point in tube.scan(sid)]
            engine.set_data(points, is_triode=True)
            return engine

        def figures(engine: AmplifierEngine, choice: Dict[str, Any]) -> List[float]:
            dist = engine.analyze(self._asked(**choice)).pp_dist
            return [dist["pa_avg_mw"], dist.get(KEY_PA_AVG_TUBE_B) or 0.0]

        choices = [dict(), dict(pp_tube_b_sid=3), dict(series_id=3), dict(pp_matched=True)]
        engine = with_data(AmplifierEngine(), OF_LESS_MU, WEAKER)
        shown = [figures(engine, choice) for choice in choices]
        for choice, told in zip(choices, shown):
            alone = with_data(AmplifierEngine(), OF_LESS_MU, WEAKER)
            assert told == pytest.approx(figures(alone, choice), rel=1e-9), choice
        assert len({tuple(round(one, 1) for one in told) for told in shown}) == len(choices)
        now = figures(with_data(engine, WEAKER), {})
        assert now == pytest.approx(figures(with_data(AmplifierEngine(), WEAKER), {}), rel=1e-9)
        assert now != pytest.approx(shown[0], rel=0.05)
