"""Ultralinear screen tap, over a model fitted to a measured pentode.

The tap is what an ultralinear output stage is: the screen is fed from
a winding tap, so it follows the anode instead of sitting at a fixed
voltage, and the stage trades power for linearity between the pentode
(tap 0) and the triode-strapped (tap 1) extremes. Three things have to
hold for the feature to mean anything:

* the wrapper really moves the screen -- Ug2_eff = Ug2(1-tap) + Ua*tap,
  checked against the unwrapped model at the same effective screen;
* the trade is in the right direction and monotone along the tap;
* the two model-based methods agree, since they are two extractions
  from the same joint solve.

The data is a real scan of a simulated EL84 at three screen levels --
enough for a fit, and cut by the power limit the way a real scan is.
"""
from __future__ import annotations

from typing import Dict

import pytest


from tests._fixtures import tapped
from tests._sim_rig import open_link, run_and_stamp, scan_settings
from lm19.amp_engine import (
    WARN_UL_TAP_IGNORED_BY_METHOD,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from lm19.constants import TOPOLOGY_PENTODE
from lm19.scan.settings import ScanRange
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase
from lm19.tube_sim import fit_koren

pytest.importorskip("PySide6")

TUBE = "EL84"
UA = ScanRange(start=50.0, stop=300.0, step=25.0)
UG1 = ScanRange(start=-14.0, stop=-4.0, step=2.0)
# Three screen levels: a pentode fit needs the screen to vary.
UG2 = ScanRange(start=200.0, stop=300.0, step=50.0)
TUBE_PA_MAX_W = 12.0
_SETTLE_S = 0.15

UB = 300.0
UG2_NOM = 300.0
BIAS = -10.0
SWING = 8.0
PP_RAA_K = 8.0

# Pentode, two historical taps, triode-strapped.
TAPS = (0.0, 0.20, 0.43, 1.0)
MODEL_TAPS = (0.20, 0.43, 1.0)
WILLIAMSON_TAP = 0.43

# The two model extractions come off the same joint solve, so they are
# expected to agree far more closely than the cross-method band.
_METHOD_REL = 0.02
# A matched pair cancels the even harmonics by construction.
_HD2_ABS = 0.05
_THD_CEILING_PCT = 70.0
# The wrapper is arithmetic, not a fit: it must reproduce the model
# at the effective screen to the last bit the float can carry.
_EXACT_REL = 1e-9
# An odd-symmetric composite leaves the third harmonic carrying
# almost all of the total.
_HD3_SHARE_REL = 0.1


@pytest.fixture(scope="module")
def engine() -> AmplifierEngine:
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        link = open_link(own, TUBE, "L1")
        points = run_and_stamp(link, scan_settings(
            ua=UA, ug1=UG1, ug2=UG2, is_triode=False,
            settle_s=_SETTLE_S, pa_max_w=TUBE_PA_MAX_W,
        ))
    assert points, "the scan collected nothing"
    fit = fit_koren(points, TOPOLOGY_PENTODE)
    assert fit.model is not None
    built = AmplifierEngine()
    built.set_data(points, series_labels={}, srk=None, is_triode=False,
                   series_models={0: fit.model})
    built._fitted = fit.model          # handy for the wrapper pins
    return built


def _params(tap: float, method: str = HD_METHOD_DFT) -> AmpParams:
    return AmpParams(ub=UB, ug1_bias=BIAS, half_swing=SWING,
                     circuit=CIRCUIT_PP, pp_raa=PP_RAA_K,
                     ug2_filter=UG2_NOM, hd_method=method,
                     series_id=0, ul_tap=tap)


def _pp(engine: AmplifierEngine, tap: float,
        method: str = HD_METHOD_DFT) -> Dict:
    result = engine.analyze(_params(tap, method))
    assert result.pp_dist is not None, (tap, method, result.pp_dist_error)
    return result.pp_dist


class TestTheWrapperMovesTheScreen:
    def test_the_screen_follows_the_anode(self, engine):
        """Ug2_eff = Ug2(1-tap) + Ua*tap, checked on the model itself."""
        model = engine._fitted
        tap = WILLIAMSON_TAP
        wrapper = tapped(model, ug2_nom=UG2_NOM, tap=tap)
        for ua in (100.0, 200.0, 300.0, 400.0):
            effective = UG2_NOM * (1.0 - tap) + ua * tap
            assert wrapper.ia(ua, BIAS, UG2_NOM) == pytest.approx(
                model.ia(ua, BIAS, effective), rel=_EXACT_REL), ua

    def test_a_zero_tap_is_the_plain_model(self, engine):
        """Negative space: no tap, no substitution."""
        model = engine._fitted
        wrapper = tapped(model, ug2_nom=UG2_NOM, tap=0.0)
        for ua in (100.0, 300.0):
            assert wrapper.ia(ua, BIAS, UG2_NOM) == pytest.approx(
                model.ia(ua, BIAS, UG2_NOM), rel=_EXACT_REL)

    def test_a_full_tap_ties_the_screen_to_the_anode(self, engine):
        model = engine._fitted
        wrapper = tapped(model, ug2_nom=UG2_NOM, tap=1.0)
        for ua in (120.0, 260.0):
            assert wrapper.ia(ua, BIAS, UG2_NOM) == pytest.approx(
                model.ia(ua, BIAS, ua), rel=_EXACT_REL)


class TestTheTradeGoesTheRightWay:
    @pytest.fixture(scope="class")
    def by_tap(self, engine) -> Dict[float, Dict]:
        return {tap: _pp(engine, tap) for tap in TAPS}

    def test_more_tap_means_less_distortion(self, by_tap):
        thd = [by_tap[tap]["thd"] for tap in TAPS]
        assert thd == sorted(thd, reverse=True), dict(zip(TAPS, thd))

    def test_more_tap_means_less_power(self, by_tap):
        """The other half of the trade, on one consistent method."""
        pout = [by_tap[tap]["pout_mw"] for tap in TAPS]
        assert pout == sorted(pout, reverse=True), dict(zip(TAPS, pout))

    def test_the_numbers_stay_physical(self, by_tap):
        for tap, dist in by_tap.items():
            assert 0.0 < dist["thd"] < _THD_CEILING_PCT, (tap, dist["thd"])
            assert dist["pout_mw"] > 0.0, tap
            assert dist["iq_per_tube"] > 0.0, tap

    def test_a_matched_pair_cancels_the_even_harmonics(self, by_tap):
        for tap, dist in by_tap.items():
            assert abs(dist["hd2"]) < _HD2_ABS, (tap, dist["hd2"])

    def test_the_distortion_that_remains_is_the_third(self, by_tap):
        """Odd-symmetric composite: HD3 carries what is left."""
        for tap, dist in by_tap.items():
            assert dist["hd3"] == pytest.approx(
                dist["thd"], rel=_HD3_SHARE_REL), tap


class TestTheTwoModelMethodsAgree:
    @pytest.mark.parametrize("tap", MODEL_TAPS)
    def test_chebyshev_matches_dft(self, engine, tap):
        """Two extractions from one joint solve, not two theories."""
        cheb = _pp(engine, tap, HD_METHOD_CHEBYSHEV)
        dft = _pp(engine, tap, HD_METHOD_DFT)
        assert cheb["thd"] == pytest.approx(dft["thd"], rel=_METHOD_REL), (
            tap, cheb["thd"], dft["thd"])
        assert cheb["pout_mw"] == pytest.approx(
            dft["pout_mw"], rel=_METHOD_REL), tap


class TestTheMethodThatCannotSeeTheTapSaysSo:
    def test_five_point_reports_that_it_ignores_the_tap(self, engine):
        result = engine.analyze(_params(WILLIAMSON_TAP, HD_METHOD_5POINT))
        source = next(iter(result.per_source.values()))
        codes = [w.get("code") for w in source.warnings]
        assert WARN_UL_TAP_IGNORED_BY_METHOD in codes, codes

    def test_five_point_really_does_ignore_it(self, engine):
        """Discriminates a warning that is merely decorative.

        The measured composite carries no tap, so the numbers must be
        the same with and without one -- which is exactly why the
        warning has to be there.
        """
        without = engine.analyze(_params(0.0, HD_METHOD_5POINT)).pp_dist
        with_tap = engine.analyze(
            _params(WILLIAMSON_TAP, HD_METHOD_5POINT)).pp_dist
        assert without is not None and with_tap is not None
        assert with_tap["thd"] == pytest.approx(without["thd"],
                                                rel=_EXACT_REL)
        assert with_tap["pout_mw"] == pytest.approx(
            without["pout_mw"], rel=_EXACT_REL)

    def test_no_such_warning_when_the_method_can_see_it(self, engine):
        result = engine.analyze(_params(WILLIAMSON_TAP, HD_METHOD_DFT))
        source = next(iter(result.per_source.values()))
        codes = [w.get("code") for w in source.warnings]
        assert WARN_UL_TAP_IGNORED_BY_METHOD not in codes, codes
