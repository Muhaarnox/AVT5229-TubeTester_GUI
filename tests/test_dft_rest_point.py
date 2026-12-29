"""The rest point of a stage, as the spectrum of its model reports it.

A curved characteristic rectifies: under signal the mean current of a
tube leaves its rest current. The method that samples a whole cycle
used to report that MEAN point as the rest point of the stage, while
the other two reported the rest point itself — one stage showed two
"Q-points", and the dissipation at rest, the cathode resistor that
gives the bias and the limit the optimizer checks were worked out from
the wrong one. The rest point is now solved with the cycle; the mean
point stands beside it under its own name, and it is what the supply
delivers to.

A follower with an external load spends its output power in Rk and Rl
side by side; the lines of its results name the part Rl receives.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest

import lm19.amplifier.dft as dft_module
import lm19.optimizer_point as optimizer_point
from app.amplifier_report import (
    MEAN_SHIFT_SHOWN_SHARE,
    follower_lines,
    format_source_results,
)
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams, SourceResult
from lm19.amplifier import (
    NO_COUPLING,
    build_stage_load_line,
    compute_distortion_dft,
    find_intersections_model,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from lm19.amplifier.rest_point import _find_model_dc_q_point
from lm19.constants import MODEL_TYPE_KOREN
from lm19.label_formats import MINUS_SIGN
from lm19.optimizer import OptimizerConstraints
from lm19.tube_sim import quick_pentode, quick_triode
from tests._fixtures import calls_of

pytestmark = [pytest.mark.smoke_analysis]


UB = 300.0
LOAD_KOHM = 4.0
LINE = build_stage_load_line(CIRCUIT_SE, UB, LOAD_KOHM)
BIAS, SWING = -4.0, 3.0
CURVE = 0.4             # mA/V²: what makes the stage rectify


def _current(grid):
    """Current of the stub tube, mA: a parabola of the grid voltage."""
    return 60.0 + 8.0 * grid + CURVE * grid ** 2


class _Parabola:
    """A tube whose current does not depend on its anode voltage."""

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return float(_current(ug1))

    def ia_array(self, ua, ug1, ug2: float = 0.0) -> np.ndarray:
        ua, ug1 = np.broadcast_arrays(
            np.asarray(ua, dtype=float), np.asarray(ug1, dtype=float))
        return _current(ug1) + 0.0 * ua


REST_MA = _current(BIAS)
# the mean of a parabola over a cycle of a cosine
RECTIFIED_MA = CURVE * SWING ** 2 / 2.0


@pytest.fixture(scope="module")
def spectrum() -> Dict:
    return compute_distortion_dft(
        _Parabola(), LINE, ug1_bias=BIAS, half_swing=SWING, ub=UB)


class TestTheSpectrumReportsTheRestPoint:

    def test_the_rest_point_is_the_stage_without_signal(self, spectrum):
        assert spectrum["ia_0"] == pytest.approx(REST_MA, rel=1e-6)
        assert spectrum["ua_0"] == pytest.approx(
            UB - LOAD_KOHM * REST_MA, rel=1e-6)
        assert spectrum["ug1_0"] == BIAS

    def test_the_mean_point_stands_beside_it(self, spectrum):
        assert RECTIFIED_MA > 0.05 * REST_MA        # worth telling apart
        assert spectrum["ia_mean"] == pytest.approx(
            REST_MA + RECTIFIED_MA, rel=1e-6)
        assert spectrum["ua_mean"] == pytest.approx(
            UB - LOAD_KOHM * (REST_MA + RECTIFIED_MA), rel=1e-6)

    def test_the_supply_delivers_to_the_mean_current(self, spectrum):
        assert spectrum["pdc_mw"] == pytest.approx(
            UB * (REST_MA + RECTIFIED_MA), rel=1e-6)
        assert spectrum["eta_pct"] == pytest.approx(
            100.0 * spectrum["pout_mw"] / spectrum["pdc_mw"])

    def test_the_cycle_is_what_it_was(self, spectrum):
        """The sample at the bias is not one of the cycle: a parabola
        has a second harmonic and nothing above it."""
        slope = 8.0 + 2.0 * CURVE * BIAS
        assert spectrum["hd2"] == pytest.approx(
            100.0 * (CURVE * SWING ** 2 / 2.0) / (slope * SWING), rel=1e-6)
        assert spectrum["hd3"] == pytest.approx(0.0, abs=1e-6)
        assert spectrum["n_samples"] == 1024
        assert spectrum["n_not_converged"] == 0

    def test_the_class_is_named_by_the_rest_current(self, monkeypatch):
        calls = calls_of(monkeypatch, dft_module, "cut_off_share")
        dist = compute_distortion_dft(
            _Parabola(), LINE, ug1_bias=BIAS, half_swing=SWING, ub=UB)
        assert [(call["i_min"], call["i_rest"]) for call in calls] == [
            (dist["i_min"], dist["ia_0"])]

    def test_a_transformer_stage_rests_on_its_dc_line(self) -> None:
        """Where the tube crosses the resistance of the winding — the
        signal line passes through that point."""
        model = quick_pentode("EL84")[0]
        line = build_stage_load_line(CIRCUIT_SE_XFMR, 250.0, 5.2, ra_dc=0.3)
        dist = compute_distortion_dft(
            model, line, ug1_bias=-7.3, half_swing=5.0, ug2=250.0, ub=250.0)
        rest = _find_model_dc_q_point(model, 250.0, 0.3, -7.3, 250.0)
        assert dist["ua_0"] == pytest.approx(rest[0], abs=0.02)
        assert dist["ia_0"] == pytest.approx(rest[1], rel=1e-4)
        assert abs(dist["ia_mean"] - dist["ia_0"]) > 0.002 * dist["ia_0"]


# ── one stage, one rest point ──

PENTODE = quick_pentode("EL84")[0]
TRIODE = quick_triode("12AU7")[0]
SCREEN_V = 250.0


def _scan(model, levels: List[float], screen: float) -> List[Dict]:
    points: List[Dict] = []
    for level in levels:
        for ua in range(0, 451, 10):
            point = {"ua": float(ua), "ug1": level, "series_id": 0,
                     "ia": model.ia(float(ua), level, screen)}
            if screen:
                point["ug2"] = screen
                point["ig2"] = model.ig2(float(ua), level, screen)
            points.append(point)
    return points


@pytest.fixture(scope="module")
def engine() -> AmplifierEngine:
    made = AmplifierEngine()
    made.set_data(
        _scan(PENTODE, [round(-14.0 + k, 1) for k in range(13)], SCREEN_V),
        is_triode=False, series_models={1: PENTODE},
        series_model_parents={1: 0})
    return made


def _dist(engine: AmplifierEngine, method: str, **stage: object) -> Dict:
    result = engine.analyze(AmpParams(
        hd_method=method, series_id=0, sources=[MODEL_TYPE_KOREN],
        ug2_filter=SCREEN_V, pa_max=100.0, amp_steps=2, ra_steps=2, **stage))
    dist = result.per_source[MODEL_TYPE_KOREN].dist
    assert dist is not None, method
    return dist


class TestTheMethodsNameOneRestPoint:

    @pytest.mark.parametrize("stage", [
        dict(circuit=CIRCUIT_SE, ub=300.0, ra=5.0, ug1_bias=-7.3,
             half_swing=5.0),
        dict(circuit=CIRCUIT_SE_XFMR, ub=250.0, ra=5.2, ra_dc=0.07,
             ug1_bias=-7.3, half_swing=5.0),
    ], ids=[CIRCUIT_SE, CIRCUIT_SE_XFMR])
    def test_three_methods(self, engine, stage: Dict) -> None:
        got = {method: _dist(engine, method, **stage) for method in (
            HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT)}
        rest = got[HD_METHOD_5POINT]
        for method in (HD_METHOD_CHEBYSHEV, HD_METHOD_DFT):
            assert got[method]["ia_0"] == pytest.approx(
                rest["ia_0"], rel=2e-3), method
            assert got[method]["ua_0"] == pytest.approx(
                rest["ua_0"], abs=0.5), method
            assert got[method]["amp_class"] == rest["amp_class"]
        # ... and under this signal the mean current is another one
        spectrum = got[HD_METHOD_DFT]
        assert abs(spectrum["ia_mean"] - spectrum["ia_0"]) > (
            0.01 * spectrum["ia_0"])


class TestTheOptimizerChecksTheRestPoint:

    def test_a_point_of_the_spectrum_carries_the_rest_point(self) -> None:
        """The dissipation an operating point is held to is that of the
        tube at rest."""
        line = build_stage_load_line(CIRCUIT_SE, 300.0, 5.0)
        levels = [round(-14.0 + k, 1) for k in range(13)]
        point = optimizer_point.TubeOnModel(
            PENTODE, lambda _ug2: levels, OptimizerConstraints(circuit=CIRCUIT_SE, pa_max_w=1000.0),
            HD_METHOD_DFT).point(optimizer_point.StageSetting(
                300.0, SCREEN_V, -7.3, 5.0, NO_COUPLING, half_swing=5.0))
        rest = find_intersections_model(
            PENTODE, line, [-7.3], ug2=SCREEN_V)[0]
        assert point.ia_0 == pytest.approx(rest["ia"], rel=1e-4)
        assert point.ua_0 == pytest.approx(rest["ua"], abs=0.05)
        assert point.pa_mw == pytest.approx(rest["ua"] * rest["ia"], rel=1e-3)
        mean = compute_distortion_dft(
            PENTODE, line, ug1_bias=-7.3, half_swing=5.0, ug2=SCREEN_V)
        assert abs(mean["ia_mean"] - point.ia_0) > 0.01 * point.ia_0


# ── what the panel shows ──

def _result(shift_share: float) -> SourceResult:
    rest = 40.0
    return SourceResult(dist={
        "thd": 3.0, "hd2": 2.9, "hd3": 0.5, "pout_mw": 1500.0,
        "ug1_0": -7.3, "ua_0": 250.0, "ia_0": rest, "amp_class": "A",
        "ua_mean": 244.0, "ia_mean": rest * (1.0 + shift_share),
        "half_swing": 5.0, "method": HD_METHOD_DFT})


class TestThePanelShowsTheMeanBesideTheRest:

    def test_the_line(self) -> None:
        html = format_source_results(_result(0.05), 12.0)
        line = t("amp.mean_point_line", ia="42.0", shift="+5.0", ua="244")
        assert line in html
        assert "%{" not in line and "mean_point_line" not in line
        # after the rest point, not instead of it
        rest = t("amp.q_point_line", ua="250", ia="40.0", ug1=f"{MINUS_SIGN}7.3",
                 cls="A")
        assert html.index(rest) < html.index(line)

    def test_a_falling_mean_is_shown_with_its_sign(self) -> None:
        html = format_source_results(_result(-0.05), 12.0)
        assert t("amp.mean_point_line", ia="38.0", shift="-5.0",
                 ua="244") in html

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_a_mean_that_reads_as_the_rest_is_not_repeated(
            self, sign: float) -> None:
        marker = t("amp.mean_point_line", ia="X", shift="X", ua="X").split(
            "X")[0]
        assert marker
        below = format_source_results(
            _result(sign * MEAN_SHIFT_SHOWN_SHARE * 0.9), 12.0)
        above = format_source_results(
            _result(sign * MEAN_SHIFT_SHOWN_SHARE * 1.1), 12.0)
        assert marker not in below and marker in above

    def test_a_method_without_a_mean_has_no_such_line(self) -> None:
        source = _result(0.05)
        del source.dist["ia_mean"], source.dist["ua_mean"]
        marker = t("amp.mean_point_line", ia="X", shift="X", ua="X").split(
            "X")[0]
        assert marker not in format_source_results(source, 12.0)


# ── the power a follower delivers to its load ──

FOLLOWER = {"load_dc_kohm": 10.0, "load_ac_kohm": 7.5,
            "cathode_rest_v": 90.0, "ugk_rest_v": -5.0,
            "grid_ground_rest_v": 85.0, "load_share": 0.25}


class TestThePowerInTheLoadOfAFollower:

    def test_with_the_fundamental(self) -> None:
        lines = follower_lines(
            FOLLOWER, {"pout_mw": 8.0, "pout_fund_mw": 6.0})
        assert lines[-1] == t("amp.follower_power_p1_line", pout="2.00",
                              p1="1.50", share="25")
        assert "%{" not in lines[-1]

    def test_without_it(self) -> None:
        lines = follower_lines(FOLLOWER, {"pout_mw": 8.0})
        assert lines[-1] == t("amp.follower_power_line", pout="2.00",
                              share="25")
        assert "%{" not in lines[-1]

    @pytest.mark.parametrize("follower, dist", [
        ({k: v for k, v in FOLLOWER.items() if k != "load_share"},
         {"pout_mw": 8.0}),                      # no external load
        (FOLLOWER, None),                        # no figures
        (FOLLOWER, {"pout_mw": 8.0, "insufficient_signal": True}),
    ])
    def test_no_line_without_a_load_or_a_power(self, follower, dist) -> None:
        lines = follower_lines(follower, dist)
        assert len(lines) == 2          # the load and the rest point
        assert lines == follower_lines(follower)

    @pytest.mark.parametrize("rl, share", [(30.0, 0.25), (0.0, None)])
    def test_the_engine_names_the_share_of_the_load(self, rl, share) -> None:
        """Rk and Rl carry the same voltage: the load receives
        Rk / (Rk + Rl) of the power."""
        made = AmplifierEngine()
        levels = [float(g) for g in range(-20, 1)]
        made.set_data(_scan(TRIODE, levels, 0.0), is_triode=True,
                      series_models={1: TRIODE}, series_model_parents={1: 0})
        result = made.analyze(AmpParams(
            circuit=CIRCUIT_CF, ub=250.0, cf_rk=10.0, cf_rl=rl,
            ug1_bias=-6.0, half_swing=10.0, hd_method=HD_METHOD_DFT,
            series_id=0, sources=[MODEL_TYPE_KOREN], pa_max=100.0,
            amp_steps=2, ra_steps=2))
        follower = result.per_source[MODEL_TYPE_KOREN].follower
        assert follower.get("load_share") == (
            None if share is None else pytest.approx(share))
