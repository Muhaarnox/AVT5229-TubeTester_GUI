"""A Dempwolf model fitted on a scan with no positive grid in it keeps a
tube's current past zero grid volts.

The tester never takes the grid positive and never reads grid current,
so the grid-current parameters (Gg, xi, Cg) are set by nothing in the
data: up to 0 V a grid takes microamps. Left free, they became a knob that
shaped the anode current near the top level — and, past zero grid volts, a
grid current that swallowed the whole anode current (an EL84: 132 mA at
0 V, none at +2 V; an ECC83 of its data sheet: 4.1 mA and none). Every
solver whose grid passes zero lost its root: no figures with feedback, no
intermodulation of a cathode follower, its DFT handed to another method.
And the exported sub-circuit, which takes no grid current off the anode,
was not the tube the fit had shown. Both kinds hold them at the defaults.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
from scipy.optimize import brentq

from lm19.amp_engine import WARN_HD_FALLBACK_5POINT, AmplifierEngine, AmpParams
from lm19.amplifier import ResistiveLoadLine, compute_imd_model
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_SE,
    HD_METHOD_DFT,
    NFB_METHOD_MODEL,
)
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.dempwolf import (
    _GRID_CURRENT_DEFAULTS,
    _GRID_REGION_UG1_V,
    _has_grid_region,
    DempwolfModel,
    DempwolfParams,
    fit_dempwolf,
)
from lm19.tube_model_base import MODEL_WARN_DEMPWOLF_GRID_DEFAULTS
from lm19.tube_sim import quick_pentode
from tests._real_data import real_points

pytestmark = [pytest.mark.smoke_analysis]

FIXTURES = Path(__file__).resolve().parent / "spice_test_data" / "converted"

# ── module local constants ──
# Two screen levels of a real EL84 scan whose top grid level is -1.04 V:
# enough for the free refinement to drive Gg to its bound (probed), few
# enough for a fit well inside the time a test has.
EL84_FILE = "pentode_EL84_ER_L1_real.json"
EL84_SCREENS_V = (149.0, 249.0)
# A real 6P1P (a beam tetrode: the fit takes its secondary-emission
# branch and the joint refine after it), scanned no higher than -6 V.
BEAM_FILE = "pentode_6P1P_real.json"
BEAM_SCREENS_V = (200.0, 300.0)
SCREEN_MATCH_V = 2.5
# The beam branch of the fit is taken above this secondary-emission
# coefficient.
BEAM_SIGMA_MIN = 0.01
SCREEN_V = 249.0
ANODES_V = (100.0, 200.0, 300.0)
POSITIVE_GRIDS_V = (0.0, 1.0, 2.0, 4.0)
BIAS = -7.0
# The phantom of the free refinement, as it came out on the EL84 file.
PHANTOM_GRID = dict(Gg=0.1, xi=2.43, Cg=34.0)


def _points(name: str, screens: tuple) -> List[Dict]:
    data = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return [dict(p, series_id=0) for p in data["points"]
            if any(abs(p.get("ug2", 0.0) - s) <= SCREEN_MATCH_V
                   for s in screens)]


def _grid(model: DempwolfModel) -> tuple:
    p = model.dempwolf
    return (p.Gg, p.xi, p.Cg)


@pytest.fixture(scope="module")
def el84_points() -> List[Dict]:
    points = _points(EL84_FILE, EL84_SCREENS_V)
    assert max(p["ug1"] for p in points) <= _GRID_REGION_UG1_V
    return points


@pytest.fixture(scope="module")
def el84_fit(el84_points: List[Dict]):
    return fit_dempwolf(el84_points, TOPOLOGY_PENTODE)


class TestAPentodeScannedBelowTheGridRegion:

    def test_its_grid_current_is_the_default(self, el84_fit) -> None:
        assert _grid(el84_fit.model) == pytest.approx(_GRID_CURRENT_DEFAULTS)
        assert MODEL_WARN_DEMPWOLF_GRID_DEFAULTS in [
            w.get("code") for w in el84_fit.warnings]

    @pytest.mark.parametrize("ua", ANODES_V)
    def test_its_anode_current_rises_with_the_grid_past_zero(
            self, el84_fit, ua: float) -> None:
        currents = [el84_fit.model.ia(ua, g, SCREEN_V)
                    for g in POSITIVE_GRIDS_V]
        assert all(b > a for a, b in zip(currents, currents[1:])), currents

    def test_a_beam_tetrode_holds_them_through_its_joint_refine(
            self) -> None:
        points = _points(BEAM_FILE, BEAM_SCREENS_V)
        assert max(p["ug1"] for p in points) <= _GRID_REGION_UG1_V
        fit = fit_dempwolf(points, TOPOLOGY_PENTODE)
        assert fit.model.dempwolf.sigma > BEAM_SIGMA_MIN
        assert _grid(fit.model) == pytest.approx(_GRID_CURRENT_DEFAULTS)

    def test_levels_up_to_zero_set_them_no_more(self) -> None:
        _model, points = quick_pentode("EL84")
        assert _GRID_REGION_UG1_V < max(p["ug1"] for p in points) <= 0.0
        fit = fit_dempwolf(points, TOPOLOGY_PENTODE)
        assert _grid(fit.model) == pytest.approx(_GRID_CURRENT_DEFAULTS)
        assert MODEL_WARN_DEMPWOLF_GRID_DEFAULTS in [
            w.get("code") for w in fit.warnings]

    def test_a_scan_with_a_positive_grid_fits_them(self) -> None:
        """A transmitting pentode taken to +5 V: they are the fit's own."""
        points = real_points("pentode_GU50_P_nexttube.json")
        assert max(p["ug1"] for p in points) > 1.0
        fit = fit_dempwolf(points, TOPOLOGY_PENTODE)
        assert _grid(fit.model) != pytest.approx(_GRID_CURRENT_DEFAULTS)
        assert MODEL_WARN_DEMPWOLF_GRID_DEFAULTS not in [
            w.get("code") for w in fit.warnings]


@pytest.mark.parametrize("levels, sets_them", [
    ((-8.0, -0.5, -0.2, 0.0, 0.04), False),     # (a reading of "0 V" wanders)
    ((-8.0, -4.0, -2.0, 2.0), False),           # one reading sets no three numbers
    ((-8.0, -0.5, 0.0, 2.0), True), ((-8.0, 1.0, 2.0, 5.0), True)])
def test_what_a_grid_region_is(levels: tuple, sets_them: bool) -> None:
    assert _has_grid_region(np.array(levels)) is sets_them


class TestATriodeScannedToZero:
    """Triodes whose scans end at 0 V, where the three were free."""

    # the anode they are asked at, V
    TUBES = {"triode_ecc83_datasheet.json": 150.0, "triode_841_VT51_curvetracedata.json": 250.0,
             "triode_D3A_curvetracedata.json": 120.0, "triode_6N3P_nexttube.json": 150.0}

    @pytest.fixture(params=sorted(TUBES))
    def fitted(self, request: pytest.FixtureRequest):
        points = real_points(request.param)
        top = max(p["ug1"] for p in points)
        assert _GRID_REGION_UG1_V < top < 0.1
        return points, fit_dempwolf(points, TOPOLOGY_TRIODE), self.TUBES[request.param]

    def test_holds_them(self, fitted) -> None:
        _points_of_it, fit, _ua = fitted
        assert _grid(fit.model) == pytest.approx(_GRID_CURRENT_DEFAULTS)
        assert MODEL_WARN_DEMPWOLF_GRID_DEFAULTS in [w.get("code") for w in fit.warnings]

    def test_draws_more_with_the_grid_past_zero(self, fitted) -> None:
        _points_of_it, fit, ua = fitted
        currents = [fit.model.ia(ua, grid, 0.0) for grid in (0.0, 1.0, 2.0, 3.0)]
        assert currents[0] > 0.5
        assert all(b > 1.05 * a for a, b in zip(currents, currents[1:])), currents

    def test_is_the_tube_its_sub_circuit_is(self, fitted) -> None:
        """The exported file has no grid current to take off the anode's:
        without it the model lies as close to the points."""
        points, fit, _ua = fitted
        exported = DempwolfModel(
            "file", TOPOLOGY_TRIODE, dataclasses.replace(fit.model.dempwolf, Gg=0.0))
        read = [p for p in points if p["ia"] > 0.05]
        off = math.sqrt(sum((exported.ia(p["ua"], p["ug1"], 0.0) - p["ia"]) ** 2
                            for p in read) / len(read))
        assert off == pytest.approx(fit.rms_error, rel=0.05, abs=0.005)


class TestTheStagesOnSuchAModel:
    """What the finding saw missing is there."""

    @staticmethod
    def _source(points: List[Dict], model: DempwolfModel, **stage):
        engine = AmplifierEngine()
        engine.set_data(points, is_triode=False, series_models={1: model},
                        series_model_parents={1: 0})
        params = dict(ub=300.0, ug1_bias=BIAS, ug2_filter=SCREEN_V,
                      hd_method=HD_METHOD_DFT, series_id=0,
                      sources=[MODEL_TYPE_DEMPWOLF], pa_max=100.0,
                      amp_steps=2, ra_steps=2)
        params.update(stage)
        return engine.analyze(AmpParams(**params)).per_source[
            MODEL_TYPE_DEMPWOLF]

    def test_a_follower_is_computed_by_dft_with_its_intermodulation(
            self, el84_points: List[Dict], el84_fit) -> None:
        source = self._source(el84_points, el84_fit.model,
                              circuit=CIRCUIT_CF, cf_rk=1.0, cf_rl=10.0,
                              half_swing=2.0)
        assert source.method_used == HD_METHOD_DFT
        assert WARN_HD_FALLBACK_5POINT not in [w["code"]
                                               for w in source.warnings]
        assert source.imd is not None and source.imd_error is None

    @pytest.mark.parametrize("feedback_db", [20.0, 30.0])
    def test_a_deep_loop_is_solved(self, el84_points: List[Dict], el84_fit,
                                   feedback_db: float) -> None:
        source = self._source(el84_points, el84_fit.model,
                              circuit=CIRCUIT_SE, ra=5.0, half_swing=2.0,
                              nfb_db=feedback_db)
        assert source.nfb_loop_error is None
        assert source.nfb_loop["method"] == NFB_METHOD_MODEL
        assert source.nfb_loop["thd"] < source.dist["thd"]


class TestAFollowerFarFromTheMiddleOfItsLine:
    """The tube of a follower sees little of its drive. Looked for from the
    middle of the line, its samples stood with the grid tens of volts over the
    cathode, where the grid takes from the anode and the line is crossed once
    more: 21 W of an ECC82 under a "do not trust this" - or, at another swing,
    a wrong mean current without a word."""

    # as the fit of a tired ECC82 gave it
    TUBE = DempwolfParams(mu=20.844, G=0.0021326, gamma=1.0136, C=50.0, Gg=0.0006, xi=1.3, Cg=10.0,
                          Kvb_t=10.0, Kw=0.0085382)
    UB_V, RK_KOHM, RL_KOHM = 300.0, 10.0, 20.0

    @pytest.fixture(scope="class")
    def model(self) -> DempwolfModel:
        return DempwolfModel("ECC82", TOPOLOGY_TRIODE, self.TUBE)

    def _followed(self, model: DempwolfModel, swing: float) -> Tuple[float, float, float]:
        """The rest power, the mean current and the power of the signal (mW, mA,
        mW) by the voltages of the tube itself: at each drive the cathode goes up
        until the tube draws what the resistors carry, the grid still below it."""
        load = 1.0 / (1.0 / self.RK_KOHM + 1.0 / self.RL_KOHM)
        rest_v = brentq(lambda ua: model.ia(ua, BIAS) - (self.UB_V - ua) / self.RK_KOHM, 1.0, self.UB_V)
        rest_ma = model.ia(rest_v, BIAS)
        up = np.array([brentq(
            lambda volts: model.ia(rest_v - volts, BIAS + drive - volts) - rest_ma - volts / load,
            BIAS + drive, BIAS + drive + 60.0) for drive in swing * np.cos(np.arange(64) * np.pi / 32.0)])
        return rest_v * rest_ma, rest_ma + float(up.mean()) / load, float(np.var(up)) / load

    @pytest.mark.parametrize("swing", [2.0, 10.0, 18.0, 20.0, 40.0])
    def test_is_solved_at_every_sample(self, model: DempwolfModel, swing: float) -> None:
        engine = AmplifierEngine()
        engine.set_data([{"ua": float(ua), "ug1": float(ug1), "ia": model.ia(ua, ug1), "series_id": 0}
                         for ug1 in range(-16, 1, 2) for ua in range(20, 301, 20)],
                        is_triode=True, series_models={1: model}, series_model_parents={1: 0})
        source = engine.analyze(AmpParams(
            ub=self.UB_V, circuit=CIRCUIT_CF, cf_rk=self.RK_KOHM, cf_rl=self.RL_KOHM, ug1_bias=BIAS,
            half_swing=swing, series_id=0, sources=[MODEL_TYPE_DEMPWOLF], pa_max=2.75,
        )).per_source[MODEL_TYPE_DEMPWOLF]
        rest_mw, mean_ma, power_mw = self._followed(model, swing)
        assert (source.method_used, source.dist["n_not_converged"], source.warnings) == (HD_METHOD_DFT, 0, [])
        assert source.dist["ia_mean"] == pytest.approx(mean_ma, rel=0.01)
        assert source.dist["pout_mw"] == pytest.approx(power_mw, rel=0.02)
        assert source.dist["thd"] < 1.0 and source.imd is not None
        assert source.pa_avg["pa_avg_mw"] == pytest.approx(rest_mw - power_mw, rel=0.01)


class TestAModelWhoseCurrentDies:
    """A model with the phantom (one not refitted) is still told."""

    def test_its_two_tones_are_said_to_carry_nothing(
            self, el84_fit, caplog: pytest.LogCaptureFixture) -> None:
        phantom = DempwolfModel(
            name="phantom", topology=el84_fit.model.topology,
            dempwolf=dataclasses.replace(el84_fit.model.dempwolf,
                                         **PHANTOM_GRID))
        assert phantom.ia(200.0, 2.0, SCREEN_V) == 0.0
        line = ResistiveLoadLine(ub=300.0, ra=5.0)
        with caplog.at_level(logging.WARNING):
            # a grid between +2.5 and +3.5 V, where the phantom leaves
            # the anode no current at all
            imd = compute_imd_model(phantom, line, 3.0, 0.5, ug2=SCREEN_V)
        assert imd is None
        assert "did not come through" in caplog.text
