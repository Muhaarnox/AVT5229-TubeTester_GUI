"""The engine of the amplifier tab -- pure computation, no Qt.

The triode is a law written out in ``tests/_fixtures.py``: what its stages
give is computed there from the law itself, and the engine is held to it.
The pentode is the reference EL84 in the stages of its sheet.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pytest

import lm19.amp_engine as engine_module
from lm19.amp_engine import (
    ENGINE_ERR_PP_NO_TUBE_B,
    VIEW_ERR_NEEDS_UG2,
    VIEW_ERR_NO_DATA,
    WARN_DFT_NO_MODEL,
    WARN_HD_FALLBACK_5POINT,
    AmplifierEngine,
    AmpParams,
    SourceResult,
    bias_resistor_ohm,
)
from lm19.amplifier import (
    CathodeFollowerLoadLine, PushPullLoadLine, ResistiveLoadLine, TransformerLoadLine,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    DIST_ERR_BIAS_AT_EDGE,
    DIST_ERR_BIAS_OUTSIDE,
    DIST_ERR_MANUAL_SWING_SMALL,
    DIST_ERR_NO_SIGNAL,
    DIST_ERR_PP_NO_LEVEL_BETWEEN,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
    SRK_CHECK_DIVERGENCE,
    SRK_CHECK_OK,
)
from lm19.analysis import MeasuredSrk, Zone
from lm19.constants import (
    DEFAULT_UG2_V,
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
)
from lm19.tube_sim import ScanGrid, load_model, quick_pentode, quick_triode
from tests._fixtures import LawTriode, make_triode_points, stage_of

# ── module local constants ──
SERIES = 1
# The triode in a resistive stage: its levels leave 3 V below the bias.
TRIODE = dict(ub=250.0, ra=5.0, ug1_bias=-7.0, series_id=SERIES)
TRIODE_SWING_V = 3.0
TOP_LEVEL = max(p["ug1"] for p in make_triode_points())
# An EL84 in the stages of its sheet: single-ended at 250 V with 5.2 kOhm,
# a pair with 8 kOhm from anode to anode.
EL84 = dict(ub=250.0, ra=5.2, ug1_bias=-7.3, circuit=CIRCUIT_SE_XFMR,
            series_id=SERIES, ug2_filter=250.0)
EL84_PAIR = dict(EL84, ug1_bias=-9.0, circuit=CIRCUIT_PP, pp_raa=8.0)
# Optimum taps of the ultra-linear connection lie about here.
UL_TAP = 0.43


# The zone of an S/R/K measured where the stages of the EL84 rest.
EL84_ZONE = Zone(ua_min=240.0, ua_max=260.0, ug1_min=-7.5, ug1_max=-7.1, ug2=250.0)


def _engine(points: List[Dict], model: Any = None,
            srk: Optional[Dict] = None) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(points, series_models={SERIES: model} if model else None,
                    srk={SERIES: [MeasuredSrk(**srk, zone=EL84_ZONE)]} if srk else None)
    return engine


def _triode_engine(model: Any = None, **scan: int) -> AmplifierEngine:
    return _engine(make_triode_points(series_id=SERIES, **scan), model)


def _of_series(points: List[Dict]) -> List[Dict]:
    return [dict(p, series_id=SERIES) for p in points]


@pytest.fixture(scope="module")
def el84() -> AmplifierEngine:
    """The scan of an EL84 with the model it was fitted by."""
    model, points = quick_pentode("EL84")
    return _engine(_of_series(points), model)


def _by_hand(ra: float = TRIODE["ra"], swing: float = TRIODE_SWING_V) -> Dict[str, float]:
    """The stage of the triode, worked out beside the engine."""
    return stage_of(LawTriode(), TRIODE["ub"], ra, TRIODE["ug1_bias"], swing)


def _figures(engine: AmplifierEngine, source: str = SOURCE_MEASUREMENTS,
             **params: Any) -> SourceResult:
    result = engine.analyze(AmpParams(sources=[source], **params))
    assert result.error is None
    return result.per_source[source]


# ═══════════════════════════════════════════════════════════════════
#  Data of the engine
# ═══════════════════════════════════════════════════════════════════

class TestTheDataOfTheEngine:

    def test_an_engine_without_points(self) -> None:
        engine = AmplifierEngine()
        assert not engine.has_data
        assert engine.available_models() == {}
        assert engine.analyze(AmpParams()).error == VIEW_ERR_NO_DATA

    def test_points_and_the_model_fitted_to_them(self) -> None:
        engine = _triode_engine(LawTriode())
        assert engine.has_data
        assert set(engine.available_models()) == {MODEL_TYPE_KOREN}

    def test_new_data_replace_the_old_with_their_models(self) -> None:
        engine = _triode_engine(LawTriode())
        engine.set_data(make_triode_points(series_id=SERIES, n_ug1=10))
        assert engine.available_models() == {}
        assert _figures(engine, **TRIODE).dist["ia_0"] == pytest.approx(
            _figures(_triode_engine(n_ug1=10), **TRIODE).dist["ia_0"])

    def test_a_model_that_does_not_name_its_type(self) -> None:
        """It is offered all the same, under the number of its series."""
        nameless = type("Nameless", (), {
            name: value for name, value in vars(LawTriode).items()
            if name != "model_type" and not name.startswith("__")})()
        assert set(_triode_engine(nameless).available_models()) == {f"model_{SERIES}"}


# ═══════════════════════════════════════════════════════════════════
#  The triode against its law
# ═══════════════════════════════════════════════════════════════════

# the curves are straight between readings 10 V apart, a model is exact
_READINGS = dict(hd2=0.03, pout_mw=0.01, ia_0=0.002, gain=0.005, zout=0.005)
_MODEL = dict(hd2=0.001, pout_mw=0.001, ia_0=0.001, gain=0.001, zout=0.001)


def _far_from_the_law(sr: SourceResult, within: Dict[str, float],
                      law: Dict[str, float]) -> Dict[str, Any]:
    """The figures that do not agree with the law, each with both values."""
    read = {**sr.dist, "gain": sr.stage["gain"], "zout": sr.stage["zout"]}
    return {name: (read[name], law[name]) for name, rel in within.items()
            if read[name] != pytest.approx(law[name], rel=rel)}


class TestAStageOfTheTriode:

    LAW = _by_hand()

    @pytest.mark.parametrize("asked, used", [
        (HD_METHOD_AUTO, HD_METHOD_CHEBYSHEV),
        (HD_METHOD_5POINT, HD_METHOD_5POINT),
        (HD_METHOD_CHEBYSHEV, HD_METHOD_CHEBYSHEV)])
    def test_on_the_curves(self, asked: str, used: str) -> None:
        sr = _figures(_triode_engine(), hd_method=asked, **TRIODE)
        assert sr.method_used == used
        assert (sr.dist_error, sr.warnings, sr.model_fallback) == (None, [], False)
        assert sr.dist["half_swing"] == pytest.approx(TRIODE_SWING_V)
        assert _far_from_the_law(sr, _READINGS, self.LAW) == {}

    @pytest.mark.parametrize("asked, used", [
        (HD_METHOD_AUTO, HD_METHOD_DFT),
        (HD_METHOD_DFT, HD_METHOD_DFT),
        (HD_METHOD_5POINT, HD_METHOD_5POINT),
        (HD_METHOD_CHEBYSHEV, HD_METHOD_CHEBYSHEV)])
    def test_on_the_model(self, asked: str, used: str) -> None:
        sr = _figures(_triode_engine(LawTriode()), MODEL_TYPE_KOREN,
                      hd_method=asked, **TRIODE)
        assert sr.method_used == used
        assert (sr.dist_error, sr.warnings, sr.model_fallback) == (None, [], False)
        assert _far_from_the_law(sr, _MODEL, self.LAW) == {}

    @pytest.mark.parametrize("ra, swing, within", [
        (0.5, 2.5, 0.01), (50.0, 3.0, 0.03), (200.0, 3.0, 0.15)])
    def test_a_load_far_from_the_tube(self, ra: float, swing: float,
                                      within: float) -> None:
        """Half a kilohm: a line almost upright, at whose top the scan ended
        at the limit of the tube. Two hundred: the rest point half a volt
        from the cutoff, where the slopes of the neighbouring levels say
        less of it."""
        sr = _figures(_triode_engine(n_ua=79), **dict(TRIODE, ra=ra))
        assert sr.dist["half_swing"] == pytest.approx(swing)
        law = _by_hand(ra, swing)
        assert _far_from_the_law(sr, dict(pout_mw=0.02, ia_0=0.005, gain=within,
                                          zout=within), law) == {}

    def test_every_figure_of_a_stage_is_there(self) -> None:
        result = _triode_engine().analyze(AmpParams(**TRIODE))
        assert (result.error, result.circuit) == (None, CIRCUIT_SE)
        assert isinstance(result.load_line, ResistiveLoadLine)
        assert set(result.per_source) == {SOURCE_MEASUREMENTS}
        figures = result.per_source[SOURCE_MEASUREMENTS]
        assert [name for name in ("dist", "headroom", "stage", "imd", "sweep_amp",
                                  "sweep_ra") if not getattr(figures, name)] == []
        assert figures.nfb is None

    def test_the_swing_asked_for_is_the_one_read(self) -> None:
        sr = _figures(_triode_engine(), half_swing=2.0, **TRIODE)
        assert sr.dist["half_swing"] == pytest.approx(2.0)
        law = _by_hand(swing=2.0)
        assert sr.dist["pout_mw"] == pytest.approx(law["pout_mw"], rel=0.01)

    def test_the_swing_is_held_by_the_levels_of_the_scan(self) -> None:
        """-10 V lies 3 V below the bias, -1 V 6 V above it."""
        headroom = _figures(_triode_engine(), **TRIODE).headroom
        assert (headroom["swing_neg"], headroom["swing_pos"], headroom["max_swing"]) == (
            pytest.approx(3.0), pytest.approx(6.0), pytest.approx(3.0))


class TestTheSweepsOfAStage:
    """Every row of a sweep is a stage of its own."""

    def test_over_the_swing(self) -> None:
        rows = _figures(_triode_engine(LawTriode()), MODEL_TYPE_KOREN, **TRIODE).sweep_amp
        assert len(rows) == AmpParams().amp_steps
        assert rows[-1]["half_swing"] == pytest.approx(TRIODE_SWING_V)
        for row in rows:
            law = _by_hand(swing=row["half_swing"])
            assert (row["hd2"], row["hd3"], row["thd"], row["pout_mw"]) == (
                pytest.approx(law["hd2"], rel=1e-3), pytest.approx(law["hd3"], abs=1e-3),
                pytest.approx(law["thd"], rel=1e-3), pytest.approx(law["pout_mw"], rel=1e-3))
            # the fourth and the fifth of so small a swing are hundredths
            assert 0.0 <= row["hd5"] < row["hd4"] < row["hd3"]

    def test_over_the_load(self) -> None:
        rows = _figures(_triode_engine(LawTriode()), MODEL_TYPE_KOREN, **TRIODE).sweep_ra
        params = AmpParams(**TRIODE)
        # the steps of the sweep and the load of the stage itself
        assert len(rows) == params.ra_steps + 1
        assert params.ra in [row["ra"] for row in rows]
        assert (rows[0]["ra"], rows[-1]["ra"]) == (
            pytest.approx(params.ra * params.ra_min_factor),
            pytest.approx(params.ra * params.ra_max_factor))
        for row in rows:
            law = _by_hand(row["ra"])
            assert {name: row[name] for name in ("thd", "gain", "zout")} == pytest.approx(
                {name: law[name] for name in ("thd", "gain", "zout")}, rel=1e-2)
            assert row["pa_mw"] == pytest.approx(law["ua_0"] * law["ia_0"], rel=1e-3)
            assert row["hd4"] > row["hd5"] >= 0.0

    def test_a_cathode_follower_has_no_sweep_over_the_anode_load(self) -> None:
        sr = _figures(_triode_engine(), circuit=CIRCUIT_CF, cf_rk=10.0, cf_rl=10.0, **TRIODE)
        assert sr.sweep_amp and sr.sweep_ra == []


class TestHowManyHarmonics:
    """Chebyshev reads as many harmonics as the levels in the swing give:
    nine at most, and with too few levels it gives way to five ordinates
    and says so."""

    @pytest.mark.parametrize("levels, method, harmonics", [
        (21, HD_METHOD_CHEBYSHEV, 9), (19, HD_METHOD_CHEBYSHEV, 8),
        (12, HD_METHOD_CHEBYSHEV, 6), (8, HD_METHOD_CHEBYSHEV, 4),
        (5, HD_METHOD_CHEBYSHEV, 3), (4, HD_METHOD_5POINT, None)])
    def test_of_the_levels_of_the_scan(self, levels: int, method: str,
                                       harmonics: Optional[int]) -> None:
        sr = _figures(_triode_engine(n_ug1=levels), hd_method=HD_METHOD_CHEBYSHEV, **TRIODE)
        assert (sr.method_used, sr.dist.get("max_harmonic")) == (method, harmonics)
        said = {w["code"] for w in sr.warnings}
        assert (WARN_HD_FALLBACK_5POINT in said) is (harmonics is None)
        assert sr.dist["hd2"] == pytest.approx(TestAStageOfTheTriode.LAW["hd2"], rel=0.03)

    def test_a_model_gives_all_of_them(self) -> None:
        sr = _figures(_triode_engine(LawTriode(), n_ug1=5), MODEL_TYPE_KOREN,
                      hd_method=HD_METHOD_CHEBYSHEV, **TRIODE)
        assert {f"hd{n}" for n in range(2, 10)} <= set(sr.dist)
        assert sr.dist["max_harmonic"] == 9


class TestNoFiguresAndWhy:

    def test_the_spectrum_of_a_model_that_is_not_there(self) -> None:
        """hd_method='dft' on the curves alone: five ordinates, and it is
        said."""
        sr = _figures(_triode_engine(), hd_method=HD_METHOD_DFT, **TRIODE)
        assert sr.method_used == HD_METHOD_5POINT
        assert {"code": WARN_DFT_NO_MODEL} in sr.warnings

    @pytest.mark.parametrize("params, why", [
        (dict(ug1_bias=TOP_LEVEL), DIST_ERR_BIAS_AT_EDGE),
        (dict(ug1_bias=TOP_LEVEL + 0.5), DIST_ERR_BIAS_OUTSIDE),
        (dict(half_swing=0.05), DIST_ERR_MANUAL_SWING_SMALL)],
        ids=["a bias on the top level", "a bias past it", "a swing too small"])
    def test_the_reason_is_named(self, params: Dict, why: str) -> None:
        """With no harmonics the loop has none to reduce either."""
        sr = _figures(_triode_engine(), nfb_db=6.0, **{**TRIODE, **params})
        assert (sr.dist, sr.dist_error, sr.nfb_loop) == (None, why, None)

    @staticmethod
    def _hardly_steered(per_volt: float) -> List[Dict[str, Any]]:
        """Curves one on another but for that much current per volt of grid."""
        return [{"ua": float(ua), "ug1": float(ug1), "ia": ua / 25.0 + per_volt * ug1,
                 "series_id": SERIES}
                for ug1 in range(-14, 0) for ua in range(50, 301, 25)]

    @pytest.mark.parametrize("hd_method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
    def test_curves_one_on_another_show_the_flat_window(self, hd_method: str) -> None:
        """A grid that does not steer: the line crosses every level at one
        current. The crossings look sound, the signal is less than one count
        of the current they were read with."""
        sr = _figures(_engine(self._hardly_steered(0.001)), hd_method=hd_method, **TRIODE)
        assert (sr.dist, sr.dist_error) == (None, DIST_ERR_NO_SIGNAL)
        shown = sr.dist_error_params
        assert abs(shown["imax"] - shown["imin"]) < 0.01
        assert 0.0 < float(shown["b1"]) <= 0.01

    @pytest.mark.parametrize("hd_method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
    @pytest.mark.parametrize("per_volt, error", [(0.0005, DIST_ERR_NO_SIGNAL), (0.5, None)],
                             ids=["less than a count", "a signal"])
    def test_a_pair_of_them_has_no_signal_either(
            self, hd_method: str, per_volt: float, error: Optional[str]) -> None:
        result = _engine(self._hardly_steered(per_volt)).analyze(AmpParams(
            circuit=CIRCUIT_PP, pp_raa=8.0, hd_method=hd_method, half_swing=4.0, **TRIODE))
        assert (result.pp_dist is None, result.pp_dist_error) == (error is not None, error)


# ═══════════════════════════════════════════════════════════════════
#  Circuits
# ═══════════════════════════════════════════════════════════════════

class TestTheCircuits:

    def test_a_transformer_rests_near_the_supply(self) -> None:
        """Its winding drops half a volt; the tube sees the load of the
        signal all the same."""
        result = _triode_engine().analyze(AmpParams(
            circuit=CIRCUIT_SE_XFMR, ra_dc=0.05, **TRIODE))
        assert isinstance(result.load_line, TransformerLoadLine)
        sr = result.per_source[SOURCE_MEASUREMENTS]
        tube = LawTriode()
        rest = sr.dist["ua_0"]
        assert rest == pytest.approx(250.0 - 0.05 * tube.ia(rest, -7.0), abs=0.1)
        r = tube.r(rest, -7.0)
        assert sr.stage["gain"] == pytest.approx(
            tube.s(rest, -7.0) * r * 5.0 / (r + 5.0), rel=0.01)

    def test_a_cathode_follower(self) -> None:
        """Its gain is S*Z/(1 + S*Z*(1 + 1/mu)) on the load of the signal,
        10 kOhm beside 10: below one."""
        result = _triode_engine().analyze(AmpParams(
            circuit=CIRCUIT_CF, cf_rk=10.0, cf_rl=10.0, **TRIODE))
        assert isinstance(result.load_line, CathodeFollowerLoadLine)
        sr = result.per_source[SOURCE_MEASUREMENTS]
        tube, rest = LawTriode(), sr.dist["ua_0"]
        loaded = tube.s(rest, -7.0) * 5.0
        assert sr.stage["gain"] == pytest.approx(
            loaded / (1.0 + loaded * (1.0 + 1.0 / 20.0)), rel=0.01)

    def test_a_pair_of_one_tube_twice(self) -> None:
        """The even harmonics of the two cancel; the pair gives more than
        the tube alone on the same supply."""
        result = _triode_engine().analyze(AmpParams(
            circuit=CIRCUIT_PP, pp_raa=8.0, **TRIODE))
        assert isinstance(result.load_line, PushPullLoadLine)
        assert (result.error, result.circuit) == (None, CIRCUIT_PP)
        alone = _figures(_triode_engine(), **TRIODE).dist
        assert result.pp_dist["hd2"] < 1e-6
        assert 0.0 < result.pp_dist["hd3"] < alone["hd2"]
        assert result.pp_dist["pout_mw"] > 2.0 * alone["pout_mw"]
        assert result.pp_dist["iq_per_tube"] == pytest.approx(
            LawTriode().ia(250.0 - 0.1 * 12.0, -7.0), rel=0.01)

    @pytest.mark.parametrize("second, error", [(99, ENGINE_ERR_PP_NO_TUBE_B), (6, None)],
                             ids=["no points of the second", "its twin"])
    def test_a_pair_of_two_takes_the_points_of_both(self, second: int,
                                                    error: Optional[str]) -> None:
        """Without points of the second tube neither the analysis nor the
        live line takes the scan beside it for that tube."""
        engine = _engine(make_triode_points(series_id=5) + make_triode_points(series_id=6))
        params = AmpParams(circuit=CIRCUIT_PP, pp_raa=8.0, pp_matched=False,
                           pp_tube_b_sid=second, **dict(TRIODE, series_id=5))
        result = engine.analyze(params)
        assert result.error == error
        assert (result.pp_dist is None) is (error is not None)
        assert engine.compute_working_line(params).error == error


class TestTheSourcesOfAnAnalysis:

    @pytest.mark.parametrize("sources", [
        [SOURCE_MEASUREMENTS], [MODEL_TYPE_KOREN],
        [SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN]], ids="+".join)
    def test_a_column_for_each_that_is_asked(self, sources: List[str]) -> None:
        result = _triode_engine(LawTriode()).analyze(AmpParams(sources=sources, **TRIODE))
        assert list(result.per_source) == sources
        assert isinstance(result.load_line, ResistiveLoadLine)
        for sr in result.per_source.values():
            assert _far_from_the_law(sr, _MODEL, TestAStageOfTheTriode.LAW) == {}

    def test_a_model_that_is_gone_is_said_to_be_the_curves(self, caplog) -> None:
        """Refitted by another type, removed: the column of the model is
        read off the curves, and neither the result nor the log is silent
        about it."""
        with caplog.at_level(logging.WARNING, logger=engine_module.__name__):
            sr = _figures(_triode_engine(), MODEL_TYPE_KOREN, **TRIODE)
        assert sr.model_fallback is True
        assert "falling back to raw measurements" in caplog.text
        assert _far_from_the_law(sr, _READINGS, TestAStageOfTheTriode.LAW) == {}


# ═══════════════════════════════════════════════════════════════════
#  Feedback
# ═══════════════════════════════════════════════════════════════════

def test_the_loop_divides_the_gain_of_the_stage() -> None:
    """Six decibels are a half, of the output impedance too: the resistor in
    the anode is a part of the stage, no load is known."""
    sr = _figures(_triode_engine(LawTriode()), MODEL_TYPE_KOREN, nfb_db=6.0206, **TRIODE)
    assert (sr.nfb["gain_closed"], sr.nfb["zout_closed"]) == pytest.approx(
        (sr.stage["gain"] / 2.0, sr.stage["zout"] / 2.0), rel=1e-4)
    assert (sr.stage["df"], sr.nfb["df_closed"]) == (None, None)


def test_a_loop_around_a_pentode_behind_a_transformer(el84: AmplifierEngine) -> None:
    """The load hides the gain of the tube from the loop, and hides nothing of
    its resistance: at the six decibels that halve the gain the loudspeaker,
    not damped at all without them, sees its own resistance."""
    sr = _figures(el84, MODEL_TYPE_KOREN, nfb_db=6.0206, **EL84)
    assert sr.nfb["gain_closed"] == pytest.approx(sr.stage["gain"] / 2.0, rel=1e-4)
    assert sr.stage["df"] < 0.15 and 0.9 < sr.nfb["df_closed"] < 1.2


# ═══════════════════════════════════════════════════════════════════
#  A pentode on its model
# ═══════════════════════════════════════════════════════════════════

class TestTheStageOfAPentode:

    def test_the_stage_of_the_sheet(self, el84: AmplifierEngine) -> None:
        """Philips gives 48 mA at rest and 5.7 W at 10 % for 250 V and
        5.2 kOhm."""
        sr = _figures(el84, MODEL_TYPE_KOREN, half_swing=6.0, **EL84)
        assert sr.method_used == HD_METHOD_DFT
        assert sr.dist["ia_0"] == pytest.approx(48.0, rel=0.1)
        assert 4000.0 < sr.dist["pout_mw"] < 6500.0
        assert 5.0 < sr.dist["thd"] < 15.0

    def test_the_figures_of_the_model_hold_together(self, el84: AmplifierEngine) -> None:
        """gain = S * (R beside the load); the load sees the tube alone."""
        stage = _figures(el84, MODEL_TYPE_KOREN, **EL84).stage
        assert stage["method"] == "model"
        assert stage["gain"] == pytest.approx(
            stage["gm"] * stage["ra"] * 5.2 / (stage["ra"] + 5.2))
        assert (stage["zout"], stage["load"]) == pytest.approx((stage["ra"], 5.2))
        assert 9.0 < stage["gm"] < 13.0

    def test_a_model_needs_neither_srk_nor_many_points(self) -> None:
        """Three levels of three readings: the stage is that of the model."""
        model = load_model("EL84")
        few = model.generate_scan(ScanGrid(ua=(100, 300, 100), ug1=(-12, -4, 4),
                                           ug2=(250, 250, 1), uh=6.3, ih=0.76))
        stage = _figures(_engine(_of_series(few), model), MODEL_TYPE_KOREN, **EL84).stage
        assert stage["method"] == "model"
        assert stage["gm"] == pytest.approx(
            _figures(_engine(_of_series(quick_pentode("EL84")[1]), model),
                     MODEL_TYPE_KOREN, **EL84).stage["gm"], rel=2e-3)

    @pytest.mark.parametrize("srk, check", [
        (dict(s=10.8, r=98.0, k=1058.0), SRK_CHECK_OK),
        (dict(s=2.0, r=7.0, k=14.0), SRK_CHECK_DIVERGENCE)],
        ids=["of this tube", "of some triode"])
    def test_a_measured_srk_is_checked_not_used(self, srk: Dict, check: str) -> None:
        model, points = quick_pentode("EL84")
        stage = _figures(_engine(_of_series(points), model, srk=srk),
                         MODEL_TYPE_KOREN, **EL84).stage
        assert (stage["method"], stage["srk_check"]) == ("model", check)
        assert 9.0 < stage["gm"] < 13.0

    @pytest.mark.parametrize("asked", [250.0, 240.0], ids=["of the scan", "of none"])
    def test_a_screen_level_the_scan_does_not_hold(self, asked: float,
                                                   el84: AmplifierEngine) -> None:
        """Asked at a screen the tube was not measured at, the curves give
        what they hold, and that is said."""
        sr = _figures(el84, **dict(EL84, ug2_filter=asked))
        assert sr.dist is not None
        assert bool(sr.warnings) is (asked == 240.0)


class TestTheTapOfAPentode:
    """The screen on a tap of the winding: between the pentode and the
    triode."""

    @pytest.mark.parametrize("srk", [None, dict(s=11.0, r=38.0, k=418.0)],
                             ids=["no S/R/K", "the S/R/K of the sheet"])
    def test_a_single_ended_stage(self, srk: Optional[Dict]) -> None:
        """The anode resistance falls from that of the pentode to a few
        kilohms, the distortion and the power with it."""
        model, points = quick_pentode("EL84")
        engine = _engine(_of_series(points), model, srk=srk)
        plain, tapped = (_figures(engine, MODEL_TYPE_KOREN, ul_tap=tap, half_swing=6.0, **EL84)
                         for tap in (None, UL_TAP))
        assert (plain.stage["method"], tapped.stage["method"]) == ("model", "model")
        assert plain.stage["ra"] > 40.0 and 2.0 < tapped.stage["ra"] < 8.0
        assert tapped.stage["zout"] < plain.stage["zout"] / 2.0
        assert tapped.dist["thd"] < plain.dist["thd"] / 2.0
        assert tapped.dist["pout_mw"] < plain.dist["pout_mw"]

    def test_the_loop_is_closed_around_the_tapped_stage(self, el84: AmplifierEngine) -> None:
        sr = _figures(el84, MODEL_TYPE_KOREN, ul_tap=UL_TAP, nfb_db=10.0, **EL84)
        assert sr.nfb["gain_closed"] == pytest.approx(sr.stage["gain"] / 10.0 ** 0.5)
        assert sr.stage["gain"] < _figures(el84, MODEL_TYPE_KOREN, **EL84).stage["gain"] / 1.5

    def test_a_pair(self, el84: AmplifierEngine) -> None:
        plain, tapped = (el84.analyze(AmpParams(ul_tap=tap, half_swing=6.0, **EL84_PAIR))
                         for tap in (None, UL_TAP))
        for result in (plain, tapped):
            assert result.error is None
            assert result.pp_dist["method"] == HD_METHOD_DFT_PP
            assert 0.0 < result.pp_dist["thd"] < 15.0
        assert tapped.pp_dist["thd"] < plain.pp_dist["thd"] / 2.0
        reached = [r.per_source[SOURCE_MEASUREMENTS].headroom["ia_max"]
                   for r in (plain, tapped)]
        assert reached[1] < 0.9 * reached[0]

    def test_a_triode_has_no_screen_to_tap(self) -> None:
        engine = _triode_engine(LawTriode())
        params = dict(TRIODE, circuit=CIRCUIT_SE_XFMR)
        assert _figures(engine, MODEL_TYPE_KOREN, ul_tap=UL_TAP, **params).stage == (
            _figures(engine, MODEL_TYPE_KOREN, **params).stage)


class TestTheAnodeUnderSignal:
    """The dissipation of a cycle, from the model, at the swing the
    harmonics were read at."""

    def test_it_is_what_the_supply_gives_less_what_goes_out(
            self, el84: AmplifierEngine) -> None:
        sr = _figures(el84, MODEL_TYPE_KOREN, half_swing=6.0, **EL84)
        pa, dist = sr.pa_avg, sr.dist
        assert pa["pdc_avg_mw"] - pa["pa_avg_mw"] == pytest.approx(
            dist["pout_fund_mw"], rel=0.05)
        assert pa["pa_avg_mw"] < pa["pa_peak_mw"]
        assert pa["pa_avg_mw"] < dist["ua_0"] * dist["ia_0"]

    @pytest.mark.parametrize("stage, source, method, asked", [
        (EL84, MODEL_TYPE_KOREN, HD_METHOD_AUTO, None),
        (EL84, SOURCE_MEASUREMENTS, HD_METHOD_5POINT, 30.0)],
        ids=["on auto", "wider than the curves"])
    def test_it_is_at_the_swing_that_was_read(
            self, stage: Dict, source: str, method: str, asked: Optional[float],
            el84: AmplifierEngine) -> None:
        """A swing not asked for, and one the curves hold narrower."""
        def run(swing: Optional[float]):
            result = el84.analyze(AmpParams(sources=[source], half_swing=swing,
                                            hd_method=method, **stage))
            sr = result.per_source[source]
            return sr.pa_avg, sr.dist["half_swing"]

        pa, read_at = run(asked)
        assert read_at > 0 and (asked is None or read_at < asked)
        assert pa is not None and pa == pytest.approx(run(read_at)[0])


class TestAPairOnItsCurves:

    def test_the_stage_of_a_tube_of_it(self, el84: AmplifierEngine) -> None:
        """At rest both conduct: each works into a half of 8 kOhm, and into a
        quarter only while the other is closed."""
        stage = _figures(el84, **EL84_PAIR).stage
        assert stage["method"] == "model"
        assert (stage["zout"], stage["load"]) == pytest.approx((stage["ra"], 4.0))

    @pytest.mark.parametrize("levels, bias_level, error", [
        (3, 1, DIST_ERR_PP_NO_LEVEL_BETWEEN), (4, 1, None)], ids=["three points", "five"])
    def test_too_few_grid_levels_are_said(self, levels: int, bias_level: int,
                                          error: Optional[str]) -> None:
        """The composite of a pair stands on the grid levels of either tube:
        three points of it (three levels, the bias in the middle) leave none
        between the bias and the ends of the swing, and the analysis says so
        instead of a figure; five (four
        levels, the bias on the second: two above it, and each again as the
        other tube comes to it) are enough."""
        grid = [-13.0 + 2.0 * level for level in range(levels)]
        points = load_model("EL84").generate_scan(ScanGrid(
            ua=(0, 300, 10), ug1=(grid[0], grid[-1], 2.0), ug2=(250, 250, 1),
            uh=6.3, ih=0.76))
        result = _engine(_of_series(points)).analyze(AmpParams(
            hd_method=HD_METHOD_5POINT, **dict(EL84_PAIR, ug1_bias=grid[bias_level])))
        assert result.pp_dist_error == error
        assert (result.pp_dist is None) is (error is not None)


# ═══════════════════════════════════════════════════════════════════
#  A pentode model asks for a screen voltage
# ═══════════════════════════════════════════════════════════════════

class TestAModelOfAPentodeNeedsItsScreen:
    """Points with no screen voltage -- a triode's file, a dead reading --
    would put the model at 0 V on the screen: cut off, and every figure
    silently zero. The analysis asks for the voltage instead."""

    STAGE = dict(circuit=CIRCUIT_SE, ub=300.0, ra=4.0, ug1_bias=-8.0,
                 sources=[MODEL_TYPE_KOREN], series_id=SERIES)

    @staticmethod
    def _without_a_screen(which: Any) -> AmplifierEngine:
        model, points = quick_pentode("EL84")
        return _engine([dict(p, ug2=0.0) if which(i) else p
                        for i, p in enumerate(_of_series(points))], model)

    @pytest.mark.parametrize("params, suggested", [
        (dict(), DEFAULT_UG2_V),
        (dict(lamp_ug2_default=425.0), 425.0),
        (dict(lamp_ug2_default=2.0), DEFAULT_UG2_V),
        (dict(lamp_ug2_default=425.0, ug2_filter=0.0), 425.0)],
        ids=["nothing to go by", "the card of the tube", "a card that cannot be true",
             "zero chosen by hand"])
    def test_it_is_asked_for(self, params: Dict, suggested: float) -> None:
        result = self._without_a_screen(lambda i: True).analyze(
            AmpParams(**self.STAGE, **params))
        assert (result.error, result.suggested_ug2) == (VIEW_ERR_NEEDS_UG2, suggested)

    @pytest.mark.parametrize("which, params", [
        (lambda i: False, dict()),
        (lambda i: i % 2 == 0, dict()),
        (lambda i: True, dict(ug2_filter=250.0))],
        ids=["every reading has it", "half of them do", "it was said"])
    def test_where_there_is_one_the_stage_is_computed_at_it(self, which: Any,
                                                            params: Dict) -> None:
        result = self._without_a_screen(which).analyze(AmpParams(**self.STAGE, **params))
        assert result.error is None
        whole = self._without_a_screen(lambda i: False).analyze(AmpParams(**self.STAGE))
        assert result.per_source[MODEL_TYPE_KOREN].dist["ia_0"] == pytest.approx(
            whole.per_source[MODEL_TYPE_KOREN].dist["ia_0"])

    def test_a_triode_has_none_to_ask_for(self) -> None:
        model, points = quick_triode("12AU7")
        sr = _figures(_engine(_of_series([dict(p, ug2=0.0) for p in points]), model),
                      MODEL_TYPE_KOREN, **dict(TRIODE, ra=10.0))
        assert sr.dist is not None


@pytest.mark.parametrize("ug1, ia, ig2, ohm", [
    (-7.3, 48.0, 5.5, 136.4), (-2.0, 1.2, None, 1666.7), (-2.0, 0.08, 0.04, 16666.7),
    (-8.0, 0.012, None, None), (-8.0, 0.0, 0.0, None)],
    ids=["a pentode, its screen with it", "a triode", "a starved one", "cut off", "nothing at all"])
def test_the_resistor_that_sets_a_bias(
        ug1: float, ia: float, ig2: Optional[float], ohm: Optional[float]) -> None:
    found = bias_resistor_ohm(ug1, ia, ig2)
    assert found == (None if ohm is None else pytest.approx(ohm, rel=1e-3))
