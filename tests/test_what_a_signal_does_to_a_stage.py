"""What a stage gives under its signal, and what the panel says of it.

A pair was driven no farther than the lowest curve of the scan, though it is
the partner that carries the signal there: 0.23 W for the 12.9 of an EL84
measured down to -11 V. Its power plot ended where the product of the anode
voltage and the current first passed the limit of the card, which holds for
their mean. A grid taken over the cathode, a screen whose current nobody has
read, a swing too small to read - each went by without a word, or with the
figures of another stage beside.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from lm19.amp_engine import (
    WARN_GRID_DRIVEN_POSITIVE, WARN_MODEL_BELOW_THE_CURVES, WARN_PP_TAIL_EXTRAPOLATED, WARN_SCREEN_POWER_UNKNOWN,
    AmplifierEngine, AmpParams, SourceResult,
)
from lm19.amplifier import grid_cathode_voltage
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR, DIST_ERR_MANUAL_SWING_SMALL, HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV, HD_METHOD_DFT, OPT_TARGET_MAX_POUT,
)
from lm19.constants import MODEL_TYPE_KOREN, MW_PER_W, SOURCE_MEASUREMENTS
from lm19.ltspice_verify import has_settled
from lm19.optimizer import (
    OPT_WARN_SCREEN_POWER_UNKNOWN, OptimizerConstraints, OptimizerResult, optimize_measurements, optimize_model,
    optimize_pp,
)
from lm19.tube_sim import load_model

pytestmark = [pytest.mark.smoke_analysis]

EL84 = load_model("EL84")
SCREEN_V, PA_MAX_W, PG2_MAX_W = 250.0, 12.0, 2.0
ON_CURVES = (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV)
EVERY_METHOD = (*ON_CURVES, HD_METHOD_DFT)


def _scan(lowest: float = -14.0, share: float = 1.0, series_id: int = 1, step: float = 1.0,
          off: float = 0.0, with_ig2: bool = True) -> List[Dict]:
    """The curves of a tube with that *share* of the current of an EL84. The
    tester reads each grid *off* volts below what it was told."""
    points = []
    for ug1 in np.arange(lowest, 0.01, step) - off:
        for ua in range(0, 301, 10):
            ia = share * float(EL84.ia(float(ua), float(ug1), SCREEN_V))
            if ua * ia > 1.2 * PA_MAX_W * MW_PER_W:
                break
            point = {"ua": float(ua), "ug1": round(float(ug1), 2), "ug2": SCREEN_V, "ia": round(ia, 3),
                     "series_id": series_id}
            if with_ig2:
                point["ig2"] = round(share * float(EL84.ig2(float(ua), float(ug1), SCREEN_V)), 3)
            points.append(point)
    return points


def _engine(points: Optional[List[Dict]] = None) -> AmplifierEngine:
    """The scan, and a model of it beside: which of the two is read, the ticks
    say."""
    engine = AmplifierEngine()
    engine.set_data(points or _scan(), series_models={9: EL84}, series_model_parents={9: 1})
    return engine


def _stage(circuit: str, source: str = SOURCE_MEASUREMENTS, **kw: Any) -> AmpParams:
    params: Dict[str, Any] = dict(
        circuit=circuit, ub=250.0, ra=5.0, ug1_bias=-7.3, pa_max=PA_MAX_W, pg2_max=PG2_MAX_W, series_id=1,
        ug2_filter=SCREEN_V, sources=[source])
    if circuit == CIRCUIT_PP:
        params.update(ub=290.0, pp_raa=8.0, ug1_bias=-10.0)
    return AmpParams(**{**params, **kw})


def _source(engine: AmplifierEngine, params: AmpParams) -> SourceResult:
    return next(iter(engine.analyze(params).per_source.values()))


def _codes(source: SourceResult) -> List[str]:
    return [warning["code"] for warning in source.warnings]


class TestAPairIsDrivenAsFarAsItWorks:

    @pytest.mark.parametrize("method", ON_CURVES)
    def test_past_the_lowest_curve_of_the_scan(self, method: str) -> None:
        """The lower half of the way of one tube is the upper one of the other."""
        stage = _stage(CIRCUIT_PP, ug1_bias=-11.0, hd_method=method)
        short, whole = (_engine(_scan(lowest)).analyze(stage).pp_dist for lowest in (-11.0, -16.0))
        assert whole["half_swing"] == pytest.approx(11.0, abs=0.1)
        assert short["half_swing"] == pytest.approx(whole["half_swing"], abs=0.1)
        assert short["pout_mw"] == pytest.approx(whole["pout_mw"], rel=0.02)
        assert short["pout_mw"] > 10.0 * MW_PER_W

    @pytest.mark.parametrize("method", ON_CURVES)
    def test_in_either_order_of_its_tubes(self, method: str) -> None:
        """One of them measured down to -14 V, the other to -9."""
        two = _stage(CIRCUIT_PP, pp_matched=False, pp_tube_b_sid=2, hd_method=method)
        one_way, other_way = (
            _engine(_scan(*first, 1) + _scan(*second, 2)).analyze(two).pp_dist
            for first, second in (((-14.0, 1.0), (-9.0, 0.8)), ((-9.0, 0.8), (-14.0, 1.0))))
        assert one_way["half_swing"] == pytest.approx(other_way["half_swing"], abs=0.02)
        assert one_way["pout_mw"] == pytest.approx(other_way["pout_mw"], rel=0.005)
        assert one_way["thd"] == pytest.approx(other_way["thd"], rel=0.02)

    def test_what_was_not_measured_is_told_where_it_matters(self) -> None:
        """At -7 V the tube still carries a third of its peak; at -14 none."""
        stage = _stage(CIRCUIT_PP, ug1_bias=-7.0)
        assert WARN_PP_TAIL_EXTRAPOLATED in _codes(_source(_engine(_scan(-7.0)), stage))
        assert WARN_PP_TAIL_EXTRAPOLATED not in _codes(_source(_engine(_scan(-14.0)), stage))

    @pytest.mark.parametrize("source", [SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN])
    def test_its_power_plot_goes_as_far(self, source: str) -> None:
        """The limit of the anode is one of the mean over a cycle: a pair well
        inside it passes it for a moment of every cycle."""
        engine = _engine()
        stage = _stage(CIRCUIT_PP, source)
        figures = engine.analyze(stage).pp_dist
        limit_w = 1.1 * figures["pa_avg_mw"] / MW_PER_W
        held = engine.analyze(replace(stage, pa_max=limit_w))
        plotted = max(row["pout_mw"] for row in _source(engine, replace(stage, pa_max=limit_w)).sweep_amp)
        assert plotted == pytest.approx(held.pp_dist["pout_mw"], rel=0.05)


class TestASwingTooSmallToRead:

    @pytest.mark.parametrize("method", EVERY_METHOD)
    @pytest.mark.parametrize("tap", [None, 0.4])
    def test_no_method_reads_a_pair_at_it(self, method: str, tap: Optional[float]) -> None:
        result = _engine().analyze(_stage(CIRCUIT_PP, MODEL_TYPE_KOREN, half_swing=0.05, hd_method=method, ul_tap=tap))
        assert result.pp_dist is None and result.pp_dist_error == DIST_ERR_MANUAL_SWING_SMALL

    @pytest.mark.parametrize("source", [SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN])
    def test_nor_is_the_load_plot_drawn_at_another(self, source: str) -> None:
        engine = _engine()
        small = _source(engine, _stage(CIRCUIT_SE, source, half_swing=0.05))
        assert small.dist is None and small.dist_error == DIST_ERR_MANUAL_SWING_SMALL
        assert small.sweep_ra == []
        assert _source(engine, _stage(CIRCUIT_SE, source, half_swing=1.0)).sweep_ra


class TestTheGridOverTheCathode:

    @pytest.mark.parametrize("circuit, bias, swing, over", [
        (CIRCUIT_SE, -7.3, 12.0, 4.7), (CIRCUIT_SE, -7.3, 7.0, None),
        (CIRCUIT_SE_XFMR, -7.3, 9.0, 1.7), (CIRCUIT_PP, -10.0, 13.0, 3.0), (CIRCUIT_PP, -10.0, 9.9, None)])
    def test_is_told_with_its_volts(self, circuit: str, bias: float, swing: float, over: Optional[float]) -> None:
        source = _source(_engine(), _stage(circuit, MODEL_TYPE_KOREN, ug1_bias=bias, half_swing=swing))
        told = [w for w in source.warnings if w["code"] == WARN_GRID_DRIVEN_POSITIVE]
        assert [float(w["volts"]) for w in told] == ([] if over is None else [pytest.approx(over, abs=0.06)])


class TestTheGridUnderTheLowestCurve:
    """A pair on a model rested at the end of its scan, and was "0.03 % THD at
    2 W": all of the way from one tube to the other was a guess of the model."""

    @pytest.mark.parametrize("circuit, method, bias, swing, lowest, told", [
        (CIRCUIT_PP, HD_METHOD_DFT, -11.0, 4.0, -11.0, True),
        (CIRCUIT_PP, HD_METHOD_CHEBYSHEV, -11.0, 4.0, -11.0, True),
        (CIRCUIT_PP, HD_METHOD_DFT, -11.0, 4.0, -15.0, False),
        # (at -18 V the tube carries next to nothing: how it closes is measured)
        (CIRCUIT_PP, HD_METHOD_DFT, -11.0, 10.0, -18.0, False),
        (CIRCUIT_SE_XFMR, HD_METHOD_DFT, -7.3, 7.0, -9.0, True),
        (CIRCUIT_SE_XFMR, HD_METHOD_DFT, -7.3, 7.0, -15.0, False),
        # (one tube is read between its measured levels, on a model too)
        (CIRCUIT_SE_XFMR, HD_METHOD_CHEBYSHEV, -7.3, 7.0, -9.0, False),
        (CIRCUIT_SE, HD_METHOD_DFT, -7.3, 1.5, -9.0, False)])
    def test_is_told_where_the_tube_is_far_from_closed(
            self, circuit: str, method: str, bias: float, swing: float, lowest: float, told: bool) -> None:
        # (with a tap Chebyshev solves the pair on its model)
        source = _source(_engine(_scan(lowest)), _stage(
            circuit, MODEL_TYPE_KOREN, ug1_bias=bias, half_swing=swing, hd_method=method,
            **({"ul_tap": 0.2} if circuit == CIRCUIT_PP else {})))
        said = [w for w in source.warnings if w["code"] == WARN_MODEL_BELOW_THE_CURVES]
        assert bool(said) is told and WARN_PP_TAIL_EXTRAPOLATED not in _codes(source)
        for warning in said:
            assert float(warning["measured"]) == lowest
            assert float(warning["deepest"]) == pytest.approx(bias - swing, abs=0.1)
            assert 15 < float(warning["edge_pct"]) < 100


@pytest.mark.parametrize("circuit, more", [
    (CIRCUIT_SE_XFMR, dict(cathode_winding=0.2)), (CIRCUIT_PP, dict(cathode_winding=0.2)),
    (CIRCUIT_CF, dict(cf_rk=5.0, cf_rl=0.0))])
def test_the_swing_drawn_says_where_the_grid_of_the_tube_stands(circuit: str, more: Dict[str, float]) -> None:
    """... beside the drive, which has the voltage of the cathode in it."""
    view = _engine().analyze(_stage(circuit, MODEL_TYPE_KOREN, half_swing=9.0, **more)).working_line
    bias = _stage(circuit).ug1_bias
    for end, sign in (("pt_neg", -1.0), ("pt_pos", 1.0)):
        point = view.swing_geometry[end]
        assert point["ug1"] == pytest.approx(bias + sign * 9.0)
        assert 0.1 < sign * (grid_cathode_voltage(point) - bias) < 6.0


class TestAScreenWhoseCurrentNobodyKnows:

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_PP])
    def test_the_panel_says_that_its_limit_is_held_by_nobody(self, circuit: str) -> None:
        # (low enough for the anode to stay among the curves above the supply)
        stage = _stage(circuit, ub=180.0, half_swing=2.0)
        unread, read = _engine(_scan(with_ig2=False)), _engine()
        assert WARN_SCREEN_POWER_UNKNOWN in _codes(_source(unread, stage))
        assert WARN_SCREEN_POWER_UNKNOWN not in _codes(_source(read, stage))
        # a model tells it, and a card without the limit has nothing to hold
        assert WARN_SCREEN_POWER_UNKNOWN not in _codes(_source(unread, replace(stage, sources=[MODEL_TYPE_KOREN])))
        assert WARN_SCREEN_POWER_UNKNOWN not in _codes(_source(unread, replace(stage, pg2_max=0.0)))

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP])
    @pytest.mark.parametrize("with_ig2, limit_w, told", [(False, PG2_MAX_W, True), (True, PG2_MAX_W, False),
                                                         (False, 0.0, False)])
    def test_and_so_does_the_optimizer(self, circuit: str, with_ig2: bool, limit_w: float, told: bool) -> None:
        result = _optimized(circuit, _scan(with_ig2=with_ig2), limit_w)
        assert (OPT_WARN_SCREEN_POWER_UNKNOWN in result.warnings) is told


def _asked(circuit: str, **kw: Any) -> OptimizerConstraints:
    return OptimizerConstraints(**{**dict(
        circuit=circuit, target=OPT_TARGET_MAX_POUT, pa_max_w=PA_MAX_W, pg2_max_w=PG2_MAX_W, ug1_range=(-12.0, -2.0),
        ra_range=(3.0, 12.0), ug1_steps=9, ra_steps=5), **kw})


def _optimized(circuit: str, points: List[Dict], pg2_max_w: float) -> OptimizerResult:
    run = optimize_pp if circuit == CIRCUIT_PP else optimize_measurements
    return run(points, SCREEN_V, _asked(circuit, pg2_max_w=pg2_max_w), ug2_filter=SCREEN_V)


@pytest.mark.parametrize("method", [HD_METHOD_CHEBYSHEV, HD_METHOD_DFT])
@pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF])
def test_the_panel_shows_what_the_optimizer_has_offered(circuit: str, method: str) -> None:
    """One stage has one distortion, whoever asks."""
    asked = _asked(circuit, hd_method=method, ub_range=(200.0, 300.0), ub_steps=3)
    found = optimize_model(EL84, asked, ug2=SCREEN_V, points=_scan()).best
    panel = _source(_engine(), _stage(
        circuit, MODEL_TYPE_KOREN, ub=found.ub, ra=found.ra, cf_rk=asked.cf_rk, cf_rl=found.ra, ug1_bias=found.ug1,
        half_swing=found.half_swing, hd_method=method))
    # (of a follower the point gives what its load receives)
    share = (panel.follower or {}).get("load_share", 1.0)
    assert panel.dist["pout_mw"] * share == pytest.approx(found.pout_mw, rel=0.002)
    assert panel.dist["thd"] == pytest.approx(found.thd, rel=0.005)


@pytest.mark.parametrize("method", ON_CURVES)
@pytest.mark.parametrize("off", [0.0, 0.03, 0.06])
def test_a_swing_that_ends_on_a_curve_is_read_to_it(method: str, off: float) -> None:
    """The curve told -8 V reads -8.06: a swing of 2 V around -6 ends there."""
    engine = _engine(_scan(step=2.0, off=off))
    figures = _source(engine, _stage(CIRCUIT_SE, ug1_bias=-6.0, half_swing=2.0, hd_method=method)).dist
    assert figures is not None and figures["half_swing"] == pytest.approx(2.0)
    exact = _source(_engine(_scan(step=0.5)), _stage(CIRCUIT_SE, ug1_bias=-6.0, half_swing=2.0, hd_method=method)).dist
    assert figures["pout_mw"] == pytest.approx(exact["pout_mw"], rel=0.05)


class TestARunOfLTspiceHasSettled:

    @staticmethod
    def _run(left_v: float, circuit: str) -> bool:
        """A period of the voltage across the load, a sine with *left_v* of
        direct voltage under it."""
        from lm19.ltspice_verify import _MEAN_FREE_NODE
        t = np.linspace(0.0, 1e-3, 401)
        raw = {"variables": ["time", _MEAN_FREE_NODE.get(circuit, "v(a)")],
               "data": np.column_stack([t, left_v + 50.0 * np.sin(2.0 * np.pi * 1e3 * t)])}
        return has_settled(raw, circuit, fund_v=50.0)

    def test_when_no_direct_voltage_is_left_across_the_load(self) -> None:
        assert self._run(0.0, CIRCUIT_SE_XFMR)
        assert not self._run(5.0, CIRCUIT_SE_XFMR) and not self._run(-5.0, CIRCUIT_SE_XFMR)

    def test_a_stage_whose_line_stays_has_nothing_to_come_to(self) -> None:
        assert self._run(5.0, CIRCUIT_SE)
