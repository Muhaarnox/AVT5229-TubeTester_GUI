"""What the optimizer offers keeps the tube inside its card, and the panel says
so of the screen as it does of the anode.

Only the anode dissipation was held. A pentode whose screen took 2.7 W of the
2.0 it may was offered beside the others and shown without a word - of a tube
the screen has the least to spare - and the supply of an EL84 of 300 V was
swept up to 350. The swing was held to the reach of the point a refinement
STARTED from: as it moved the bias to zero, the grid went half a cycle into
its own current, with the figures of a model that knows none.
"""
from __future__ import annotations

from dataclasses import fields, replace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import lm19.amp_summaries as amp_summaries
import lm19.optimizer as optimizer_module
import lm19.optimizer_point as optimizer_point
import lm19.optimizer_refine as optimizer_refine
from app.amp_control_panel import AmpControlPanel
from app.amplifier_report import pair_screen_line, screen_dissipation_text
from app.main_window import MainWindow
from app.ui_theme import COLOR_LEVEL_BAD_TEXT, COLOR_LEVEL_GOOD_TEXT
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier import NO_COUPLING, TubeScreen
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_DFT,
    OPT_TARGET_BALANCED,
    OPT_TARGET_MAX_POUT,
)
from lm19.amplifier.stage_points import KEY_GRID_CATHODE
from lm19.config import load_lamps
from lm19.constants import (
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.optimizer import (
    OPT_ERR_ANODE_OVER_CARD,
    OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS,
    OPT_ERR_NO_POINTS_WITHIN_THD_CAP,
    OPT_ERR_SCREEN_OVER_CARD,
    OptimizerConstraints,
    OptimizerResult,
    OptPoint,
    optimize_measurements,
    optimize_model,
    optimize_pp,
    refine_optimum,
    refine_pareto_front,
)
from lm19.plotting.grids import tracking_offset
from lm19.tube_model_base import ScreenOnAnodeModel
from lm19.tube_sim import fit_koren, quick_pentode, quick_triode
from tests._fixtures import calls_of, screen_current

pytestmark = pytest.mark.usefixtures("qapp")

SUPPLY_V = SCREEN_V = 250.0
#: between what the screen takes in the cooler and in the hotter points
PG2_W = 1.5


@pytest.fixture(scope="module")
def pentode() -> Tuple[Any, List[Dict]]:
    return quick_pentode("EL84")


def _asked(circuit: str = CIRCUIT_SE, **more: Any) -> OptimizerConstraints:
    base: Dict[str, Any] = dict(
        circuit=circuit, hd_method=HD_METHOD_5POINT, pa_max_w=1000.0,
        ug1_range=(-12.0, -2.0), ug1_steps=6, ra_range=(3.0, 9.0), ra_steps=3,
        swing_steps=3, target=OPT_TARGET_MAX_POUT)
    return OptimizerConstraints(**{**base, **more})


# ── every way a run computes its points ────────────────────────────────

def _on_curves(pentode: Tuple, asked: OptimizerConstraints) -> OptimizerResult:
    return optimize_measurements(pentode[1], SUPPLY_V, asked, ug2_filter=SCREEN_V)


def _of_a_follower(pentode: Tuple, asked: OptimizerConstraints) -> OptimizerResult:
    """(its line is found anew at every bias: the other half of that grid)"""
    return _on_curves(pentode, replace(asked, circuit=CIRCUIT_CF))


def _on_a_model(pentode: Tuple, asked: OptimizerConstraints) -> OptimizerResult:
    levels = sorted({p["ug1"] for p in pentode[1]})
    return optimize_model(pentode[0], asked, ug1_values=levels, ug2=SCREEN_V,
                          points=pentode[1])


def _on_a_model_alone(pentode: Tuple, asked: OptimizerConstraints) -> OptimizerResult:
    levels = sorted({p["ug1"] for p in pentode[1]})
    return optimize_model(pentode[0], asked, ug1_values=levels, ug2=SCREEN_V)


def _of_a_pair(pentode: Tuple, asked: OptimizerConstraints) -> OptimizerResult:
    return optimize_pp(pentode[1], SUPPLY_V, replace(asked, circuit=CIRCUIT_PP),
                       ug2_filter=SCREEN_V, model=pentode[0])


RUNS = {"on measured curves": _on_curves, "of a follower": _of_a_follower,
        "on a model": _on_a_model,
        "on a model alone": _on_a_model_alone, "of a pair": _of_a_pair}


# ── a screen that went with the anode ──────────────────────────────────

def _scan_with_the_screen_on_the_anode(model: Any, offset: float = 0.0) -> List[Dict]:
    """A triode-connected scan of the tube, to 300 V and 13 W: the screen
    at nothing where the offset would take it under zero, as a scan sets
    it."""
    scan = []
    for ug1 in range(-16, 1):
        for ua in range(25, 301, 25):
            ug2 = max(0.0, ua + offset)
            at = dict(ua=float(ua), ug1=float(ug1), ug2=ug2,
                      ia=model.ia(ua, ug1, ug2), ig2=model.ig2(ua, ug1, ug2))
            if ua * (at["ia"] + at["ig2"]) > 13000.0:
                break
            scan.append(at)
    return scan


class TestTheScreenOfATube:
    """One answer for the panel, for "Auto Q" and for the optimizer."""

    # (fifty volts under the anode the tube is near cut-off at the points
    # above, and read there between two levels of the grid a volt apart)
    @pytest.mark.parametrize("offset, ug1, ua", [
        *((offset, ug1, ua) for offset in (0.0, -20.0)
          for ug1, ua in ((-9.0, 250.0), (-7.4, 210.0), (-5.0, 160.0))),
        (-50.0, -4.0, 250.0), (-50.0, -2.0, 200.0)])
    def test_tied_to_the_anode_goes_where_the_anode_goes(
            self, pentode: Tuple, offset: float, ug1: float, ua: float) -> None:
        model = pentode[0]
        screen = TubeScreen(_scan_with_the_screen_on_the_anode(model, offset))
        ug2 = ua + offset
        assert screen.volts(ua, None) == pytest.approx(ug2)
        assert screen.takes(ug1, ua, None) == pytest.approx(
            ug2 * model.ig2(ua, ug1, ug2), rel=0.03)

    def test_on_its_own_supply_stands_at_the_level_asked_for(self, pentode: Tuple) -> None:
        model, points = pentode
        screen = TubeScreen(points)
        assert screen.takes(-7.0, 200.0, SCREEN_V) == pytest.approx(
            SCREEN_V * model.ig2(200.0, -7.0, SCREEN_V), rel=0.02)
        assert screen.takes(-7.0, 200.0, None) == 0.0, "of no level chosen nothing is told"

    def test_a_triode_has_none(self) -> None:
        screen = TubeScreen(quick_triode("12AU7")[1])
        assert screen.volts(250.0, None) == 0.0 == screen.takes(-8.5, 250.0, None)

    def test_past_the_end_of_the_scan_is_told_no_lower_than_at_it(
            self, pentode: Tuple) -> None:
        """Nobody read it there, and the limit let the point through."""
        model, points = pentode
        short = [p for p in points if p["ua"] <= 250.0]
        taken = TubeScreen(short).takes(-7.0, 310.0, SCREEN_V)
        at_the_end = TubeScreen(short).takes(-7.0, 250.0, SCREEN_V)
        assert taken >= at_the_end > 500.0
        assert taken == pytest.approx(SCREEN_V * model.ig2(310.0, -7.0, SCREEN_V), rel=0.1)
        # one that goes with the anode draws more the higher it goes: told by
        # the slope its curve ends with, a little low as the anode's current is
        tied = [p for p in _scan_with_the_screen_on_the_anode(model) if p["ua"] <= 250.0]
        screen, truth = TubeScreen(tied), 290.0 * model.ig2(290.0, -11.0, 290.0)
        assert 0.85 * truth < screen.takes(-11.0, 290.0, None) < 1.02 * truth
        assert screen.takes(-11.0, 290.0, None) > 1.2 * screen.takes(-11.0, 250.0, None)

    def test_before_the_scan_begins_nothing_is_told(self, pentode: Tuple) -> None:
        """There the whole cathode current goes over to the screen: the last
        reading of the curve is no answer."""
        late = [p for p in pentode[1] if p["ua"] >= 60.0]
        assert TubeScreen(late).takes(-7.0, 20.0, SCREEN_V) is None
        assert TubeScreen(late).takes(-7.0, 60.0, SCREEN_V) > 0.0

    def test_where_the_curves_say_nothing_the_model_does(self, pentode: Tuple) -> None:
        model = pentode[0]
        assert TubeScreen(None).takes(-7.0, 200.0, SCREEN_V) is None
        assert TubeScreen(None).takes(-7.0, 200.0, SCREEN_V, model) == pytest.approx(
            SCREEN_V * model.ig2(200.0, -7.0, SCREEN_V))


    def test_over_a_cycle_the_model_tells_where_nobody_has_measured(self, pentode: Tuple) -> None:
        """At the knee, and over the highest grid voltage. The screen of a 6P1P in
        a pair was told 1.1 W of the 2.2 it took, under a limit of 2.0."""
        model, points = pentode
        scan = [p for p in points if p["ua"] >= 60.0 and p["ug1"] <= -4.0]
        way = {"ua": [250.0, 100.0, 40.0, 100.0], KEY_GRID_CATHODE: [-9.0, -5.0, -5.0, -1.0]}
        read = [model.ig2(ua, grid, SCREEN_V) for ua, grid in ((250.0, -9.0), (100.0, -5.0))]
        screen = TubeScreen(scan)
        assert screen.takes_over({**way, "ig2": [99.0, 99.0, 40.0, 30.0]}, SCREEN_V) == pytest.approx(
            SCREEN_V * sum([*read, 40.0, 30.0]) / 4.0, rel=0.03)
        # nor less than the last reading, whatever the model says or without one
        held = screen.takes_over(way, SCREEN_V)
        assert held == screen.takes_over({**way, "ig2": [0.0] * 4}, SCREEN_V) > SCREEN_V * sum(read) / 4.0


class TestAScreenTiedToItsAnode:
    """Run at the median of the readings of its screen, a triode-connected
    EL84 was told "Ug2 130 V, Pg2 0.70 W" at 258 V of the anode: it takes
    twice that, and the limit let it through."""

    # ... on the anode, and fifty volts under it: there the screen stands at
    # nothing up to 50 V of the anode, and the scan was read as one of a
    # pentode ("no valid points", "Ug2 90 V, Pg2 0.00 W" of a pair)
    @pytest.fixture(scope="class", params=[0.0, -50.0], ids=["on the anode", "under it"])
    def offset(self, request: pytest.FixtureRequest) -> float:
        return float(request.param)

    @pytest.fixture(scope="class")
    def tied(self, pentode: Tuple, offset: float) -> List[Dict]:
        return _scan_with_the_screen_on_the_anode(pentode[0], offset)

    @staticmethod
    def _runs(pentode: Tuple, tied: List[Dict], asked: OptimizerConstraints) -> Dict[str, OptimizerResult]:
        levels = sorted({p["ug1"] for p in tied})
        single = replace(asked, circuit=CIRCUIT_SE_XFMR, ra_dc=0.05)
        pair = replace(asked, circuit=CIRCUIT_PP, ra_range=(4.0, 12.0))
        as_measured = ScreenOnAnodeModel(pentode[0], tracking_offset(tied))
        as_a_triode = fit_koren(tied, TOPOLOGY_TRIODE_CONNECTED).model
        runs = {"a pair on curves": optimize_pp(tied, SUPPLY_V, pair),
                "a tube on curves": optimize_measurements(tied, SUPPLY_V, single)}
        for name, model in (("its own model", as_measured), ("Koren", as_a_triode)):
            runs[f"a tube on {name}"] = optimize_model(
                model, single, ug1_values=levels, points=tied,
                ug2=optimizer_module.fixed_screen_voltage(None, tied, model))
        return runs

    def test_is_told_where_it_stands(self, pentode: Tuple, tied: List[Dict],
                                     offset: float) -> None:
        model = pentode[0]
        asked = _asked(ub_range=(200.0, 275.0), ub_steps=2, ug1_range=(-12.0, -8.0),
                       ug1_steps=3, swing_steps=1)
        for name, run in self._runs(pentode, tied, asked).items():
            offered = [p for p in run.grid_points if p.valid]
            assert len(offered) > 3, name
            for point in offered:
                screen = max(0.0, point.ua_0 + offset)
                truth = screen * model.ig2(point.ua_0, point.ug1, screen)
                assert point.pg2_mw == pytest.approx(truth, rel=0.05), name
                assert point.ug2 == 0.0, "its screen has no voltage of its own to name"

    def test_is_held_to_the_limit(self, pentode: Tuple, tied: List[Dict]) -> None:
        asked = _asked(ub_range=(200.0, 275.0), ub_steps=2, ug1_range=(-12.0, -8.0),
                       ug1_steps=3, swing_steps=1)
        free = {name: max(p.pg2_mw for p in run.grid_points if p.valid)
                for name, run in self._runs(pentode, tied, asked).items()}
        # (a limit each of them goes over when it is not held)
        limit_mw = 0.7 * min(free.values())
        held = self._runs(pentode, tied, replace(asked, pg2_max_w=limit_mw / 1000.0))
        for name, run in held.items():
            most = max(p.pg2_mw for p in run.grid_points if p.valid)
            assert 0.0 < most <= limit_mw < free[name], name

    def test_a_model_with_a_screen_of_its_own_is_run_at_the_median(
            self, pentode: Tuple, tied: List[Dict]) -> None:
        """A catalogue pentode beside the scan: another stage, and it is told
        at the voltage it is computed with."""
        model = pentode[0]
        at = optimizer_module.fixed_screen_voltage(None, tied, model)
        assert at == pytest.approx(sorted(p["ug2"] for p in tied)[len(tied) // 2], abs=15.0)
        assert optimizer_point._resolve_display_ug2(None, tied, model) == at
        assert optimizer_point._resolve_display_ug2(None, tied) == 0.0

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP])
    def test_the_panel_tells_it_too(self, pentode: Tuple, tied: List[Dict],
                                    circuit: str, offset: float) -> None:
        model = pentode[0]
        # (fifty volts under the anode a bias of -9 V is near cut-off, read
        # between points of the scan 25 V apart)
        bias = -9.0 if offset == 0.0 else -5.0
        engine = AmplifierEngine()
        engine.set_data([{**p, "series_id": 0} for p in tied], series_models=None, srk=None)
        result = engine.analyze(AmpParams(
            ub=250.0, ra=2.0, ug1_bias=bias, circuit=circuit, pp_raa=8.0, pp_ra_dc=0.1,
            hd_method=HD_METHOD_5POINT, ug2_filter=None, pa_max=12.0, pg2_max=2.0))
        source = next(iter(result.per_source.values()))
        rest = (250.0 - 0.1 * result.pp_dist["iq_per_tube"] if circuit == CIRCUIT_PP
                else source.dist["ua_0"])
        screen = max(0.0, rest + offset)
        assert source.pg2_mw == pytest.approx(screen * model.ig2(rest, bias, screen), rel=0.05)

    def test_and_that_of_a_follower_on_a_model(
            self, pentode: Tuple, tied: List[Dict], offset: float) -> None:
        """At rest it was told to take nothing, and under the signal 1.1 W."""
        model, bias = pentode[0], -8.0 if offset == 0.0 else -4.0
        engine = AmplifierEngine()
        engine.set_data([{**p, "series_id": 0} for p in tied],
                        series_models={1: ScreenOnAnodeModel(model, tracking_offset(tied))},
                        series_model_parents={1: 0}, is_triode=False)
        for sources in ([SOURCE_MEASUREMENTS], [model.model_type]):
            result = engine.analyze(AmpParams(
                ub=250.0, cf_rk=1.0, cf_rl=5.0, ug1_bias=bias, circuit=CIRCUIT_CF, sources=sources,
                ug2_filter=None, pa_max=12.0, pg2_max=2.0))
            source = result.per_source[sources[0]]
            rest = source.dist["ua_0"]
            screen = max(0.0, rest + offset)
            drawn = model.ig2(rest, bias, screen)
            assert source.pg2_mw == pytest.approx(screen * drawn, rel=0.06), sources
            assert source.ig2_rest_ma == pytest.approx(drawn, rel=0.06), sources


class TestWhyNoPointIsInsideTheCard:
    """"All candidates exceed Pa max. Relax Pa max" was the answer, and no
    Pa max helped."""

    def test_the_anode_stands_too_high(self, pentode: Tuple) -> None:
        for limit_w in (12.0, 60.0):
            asked = _asked(pa_max_w=limit_w, ua_max_v=300.0, ub_range=(330.0, 331.0), ub_steps=1)
            for run in (_of_a_pair, lambda p, a: _on_a_model(p, replace(
                    a, circuit=CIRCUIT_SE_XFMR, ra_dc=0.05))):
                assert run(pentode, asked).error == OPT_ERR_ANODE_OVER_CARD

    def test_the_screen_takes_too_much(self, pentode: Tuple) -> None:
        for run in RUNS.values():
            assert run(pentode, _asked(pg2_max_w=0.05)).error == OPT_ERR_SCREEN_OVER_CARD

    def test_the_limits_of_the_panel_come_first(self, pentode: Tuple) -> None:
        """What they refuse as well the card has no say in."""
        asked = _asked(pa_max_w=0.05, pg2_max_w=0.05, ua_max_v=10.0)
        assert _on_curves(pentode, asked).error == OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS
        capped = _asked(thd_max_pct=1e-6, pg2_max_w=PG2_W)
        assert _on_curves(pentode, capped).error == OPT_ERR_NO_POINTS_WITHIN_THD_CAP

    @pytest.mark.parametrize("supplies, more", [
        ((200.0, 340.0), OPT_ERR_SCREEN_OVER_CARD), ((290.0, 340.0), OPT_ERR_ANODE_OVER_CARD)])
    def test_the_one_that_refuses_the_more_is_named(
            self, pentode: Tuple, supplies: Tuple[float, float], more: str) -> None:
        """Three supplies: above 300 V the anode is over its limit, below it
        the screen over its own."""
        asked = _asked(CIRCUIT_SE_XFMR, ra_dc=0.05, ub_range=supplies, ub_steps=3,
                       ua_max_v=300.0, pg2_max_w=0.05)
        found = _on_a_model(pentode, asked)
        reasons = [p.over_card for p in found.grid_points if p.over_card]
        assert set(reasons) == {OPT_ERR_ANODE_OVER_CARD, OPT_ERR_SCREEN_OVER_CARD}
        assert reasons.count(more) > 1.5 * (len(reasons) - reasons.count(more))
        assert found.error == more

    def test_a_point_that_is_offered_carries_no_reason(self, pentode: Tuple) -> None:
        found = _on_curves(pentode, _asked(pg2_max_w=PG2_W)).grid_points
        assert {p.over_card for p in found if p.valid} == {""}
        assert {p.over_card for p in found if not p.valid} >= {OPT_ERR_SCREEN_OVER_CARD}

    @pytest.mark.parametrize("error, limit", [
        (OPT_ERR_ANODE_OVER_CARD, "ua_max_limit"), (OPT_ERR_SCREEN_OVER_CARD, "pig2_max")])
    def test_the_window_names_the_limit(self, window: MainWindow, error: str, limit: str) -> None:
        window.lamp_combo.setCurrentText("6P1P")
        lamp = next(card for card in window.lamps if card.tube_type == "6P1P")
        window.amplifier.optimizer.worker = None
        window.amplifier.optimizer.asked_now = window.amp_control_panel.optimizer_constraints()
        window.amplifier.optimizer._on_error(error)
        said = window.amp_control_panel.optimizer.opt_status_label.text()
        assert f"{getattr(lamp, limit):g} " in said
        assert "%{" not in said and "amp." not in said

    def test_the_window_names_the_limits_of_both_tubes_of_a_pair(self, window: MainWindow) -> None:
        window.amplifier.optimizer.worker, window.amplifier.optimizer.asked_now = None, _asked(
            CIRCUIT_PP, pg2_max_w=8.0, pg2_max_b_w=2.0)
        window.amplifier.optimizer._on_error(OPT_ERR_SCREEN_OVER_CARD)
        assert "8 / 2 " in window.amp_control_panel.optimizer.opt_status_label.text()


class TestWhatACardSaysOfOnePoint:

    @staticmethod
    def _point(**at: float) -> OptPoint:
        return OptPoint(**{**dict(
            ub=SUPPLY_V, ug2=0.0, ug1=-7.0, ra=5.0, thd=2.0, hd2=1.8, hd3=0.5,
            pout_mw=1000.0, pa_mw=9000.0, ia_0=40.0, ua_0=240.0, amp_class="A",
            max_swing=6.0), **at})

    @pytest.mark.parametrize("rest_v, offered", [
        (200.0, True), (250.0, True), (250.4, True), (250.6, False), (300.0, False)])
    def test_an_anode_that_rests_at_its_limit_is_not_over_it(
            self, rest_v: float, offered: bool) -> None:
        """A stage with a transformer fed from 250 V rests there, the drop of
        its winding up or down."""
        card = optimizer_point._Card(_asked(ua_max_v=250.0), None, None)
        assert card.judged(self._point(ua_0=rest_v)).valid is offered

    def test_every_level_of_the_screen_is_read_off_its_own_curves(self, pentode: Tuple) -> None:
        model, _points = pentode
        low, high = 150.0, 250.0
        points = [{"ua": ua, "ug1": ug1, "ug2": ug2, "ia": model.ia(ua, ug1, ug2),
                   "ig2": model.ig2(ua, ug1, ug2)}
                  for ug2 in (low, high) for ug1 in (-9.0, -7.0, -5.0)
                  for ua in (200.0, 240.0, 280.0)]
        card = optimizer_point._Card(_asked(), points, None)
        taken = {ug2: card.judged(self._point(ug2=ug2)).pg2_mw / ug2 for ug2 in (low, high)}
        for ug2, current in taken.items():
            assert current == pytest.approx(model.ig2(240.0, -7.0, ug2), rel=0.02)
        assert taken[high] > 1.5 * taken[low] > 0.0


@pytest.mark.parametrize("run", RUNS)
class TestTheScreenOfAPoint:

    def test_is_read_as_the_panel_reads_it(self, pentode: Tuple, run: str) -> None:
        """At the rest point, off the curves of its level - or off the model
        where there are none."""
        model, points = pentode
        found = RUNS[run](pentode, _asked()).grid_points
        assert len(found) > 10
        for point in found:
            current = (model.ig2(point.ua_0, point.ug1, point.ug2)
                       if RUNS[run] is _on_a_model_alone else
                       screen_current(points, point.ug1, point.ua_0, point.ug2))
            assert point.pg2_mw == pytest.approx(point.ug2 * current, rel=1e-6)

    def test_is_held_to_the_limit_of_the_card(self, pentode: Tuple, run: str) -> None:
        free = RUNS[run](pentode, _asked()).grid_points
        powers = [p.pg2_mw / 1000.0 for p in free if p.valid]
        assert min(powers) < PG2_W < max(powers)        # (the limit does cut)
        held = RUNS[run](pentode, _asked(pg2_max_w=PG2_W))
        offered = [p for p in held.grid_points if p.valid or p.cap_only_fail]
        assert offered and all(p.pg2_mw / 1000.0 <= PG2_W for p in offered)
        assert all(p.pg2_mw / 1000.0 <= PG2_W for p in held.pareto_front)
        # ... and nothing that keeps it is lost with the rest
        kept, within = ({(p.ub, p.ug1, p.ra, round(p.half_swing, 3)) for p in some}
                        for some in (offered, (p for p in free if p.valid
                                               and p.pg2_mw / 1000.0 <= PG2_W)))
        assert within and within <= kept

    def test_nor_is_it_exceeded_by_the_refinement(self, pentode: Tuple, run: str) -> None:
        """A limit the refinement runs into: four fifths of what the screen
        takes where it goes with none. It comes to it and stops there."""
        model, points = pentode
        circuit = {"of a pair": CIRCUIT_PP, "of a follower": CIRCUIT_CF}.get(run, CIRCUIT_SE)
        curves = None if RUNS[run] is _on_a_model_alone else points
        tube = None if RUNS[run] in (_on_curves, _of_a_follower) else model

        def screens(**limit: float) -> Tuple[float, float]:
            """Of the best point of the grid, and of the refined one, W: at
            rest or under the signal, whichever is more."""
            asked = _asked(circuit, ug1_steps=11, **limit)
            best = RUNS[run](pentode, asked).best
            refined = refine_optimum(best, curves, tube, asked, ug2_filter=SCREEN_V,
                                     ug1_values=sorted({p["ug1"] for p in points}))
            assert refined is not None and refined.valid
            return tuple(max(p.pg2_mw, p.pg2_signal_mw) / 1000.0 for p in (best, refined))

        limit_w = 0.8 * screens()[1]
        started, ended = screens(pg2_max_w=limit_w)
        assert 0.0 < started <= limit_w and 0.9 * limit_w < ended <= limit_w

    def test_a_card_without_the_limit_holds_nothing(self, pentode: Tuple, run: str) -> None:
        assert OptimizerConstraints().pg2_max_w == 0.0
        assert any(p.valid and p.pg2_mw / 1000.0 > PG2_W
                   for p in RUNS[run](pentode, _asked()).grid_points)


class TestTheHotterScreenOfAPair:

    def test_is_the_one_that_is_held(self, pentode: Tuple) -> None:
        """Two different tubes, the second one's screen taking half as much
        again: by tube A alone the pair was inside the limit."""
        _model, points = pentode
        hotter = [{**p, "ig2": 1.5 * p["ig2"]} for p in points]
        one, two = (optimize_pp(points, SUPPLY_V, _asked(CIRCUIT_PP), ug2_filter=SCREEN_V,
                                points_b=other).grid_points for other in (points, hotter))
        by_place = {(p.ug1, p.ra, p.half_swing): p.pg2_mw for p in one}
        shared = [(p.pg2_mw, by_place[(p.ug1, p.ra, p.half_swing)]) for p in two
                  if (p.ug1, p.ra, p.half_swing) in by_place]
        assert len(shared) > 5
        assert all(b == pytest.approx(1.5 * a, rel=1e-3) for b, a in shared)

    @pytest.mark.parametrize("limit, takes", [
        ("pa_max", "pa_mw"), ("pa_max", "pa_signal_mw"), ("pg2_max", "pg2_signal_mw")])
    def test_each_tube_is_held_to_its_own_card(self, pentode: Tuple, limit: str, takes: str) -> None:
        """Two tubes of one set of curves and two cards - an EL84 beside an
        EL34 was offered the 25 W of that one: whichever of them has the lower
        limit, no point over it is offered, and none inside it is lost."""
        def run(**limits: float) -> Dict[Tuple, OptPoint]:
            found = optimize_pp(pentode[1], SUPPLY_V, _asked(CIRCUIT_PP, **limits),
                                ug2_filter=SCREEN_V, points_b=[dict(p) for p in pentode[1]])
            return {(p.ug1, p.ra, round(p.half_swing, 3)): p for p in found.grid_points}

        at_rest = "pa_mw" if limit == "pa_max" else "pg2_mw"

        def worst_w(point: OptPoint) -> float:
            """At rest or under the signal, of the electrode of this limit."""
            return max(getattr(point, at_rest), getattr(
                point, at_rest.replace("_mw", "_signal_mw"))) / 1000.0

        free = run(pa_max_w=1000.0, pa_max_b_w=1000.0)
        assert len(free) > 20
        # a limit that cuts by this very figure of some of the points
        of_the_figure = [getattr(p, takes) / 1000.0 for p in free.values()
                         if getattr(p, takes) / 1000.0 >= worst_w(p)]
        low = float(np.median(of_the_figure)) * 1.001
        high = 100.0 * low
        for tube_a, tube_b in ((low, high), (high, low), (low, 0.0)):
            limits = {f"{limit}_w": tube_a, f"{limit}_b_w": tube_b}
            held = run(**{"pa_max_w": 1000.0, "pa_max_b_w": 1000.0, **limits})
            offered = {place: p for place, p in held.items() if p.valid}
            within = {place for place, p in free.items() if p.valid and worst_w(p) <= low}
            assert 0 < len(within) < sum(p.valid for p in free.values())
            # (a swing cut down to the limit is a point of its own)
            assert within <= set(offered)
            assert not [place for place in offered if place in free and place not in within]
            # ... and one over it at rest is brought back by no smaller swing
            over = [p for p in held.values() if getattr(p, at_rest) / 1000.0 > low]
            assert over and not any(p.cap_only_fail for p in over)

    def test_the_figure_told_is_of_the_one_with_the_least_to_spare(self, pentode: Tuple) -> None:
        """2 W of an EL84 say more than 4 W of an EL34."""
        _model, points = pentode
        cooler = [{**p, "ia": 0.6 * p["ia"], "ig2": 0.6 * p["ig2"]} for p in points]

        def told(**limits: float) -> List[Tuple[float, float]]:
            asked = _asked(CIRCUIT_PP, **{"pa_max_w": 1000.0, "pg2_max_w": 1000.0, **limits})
            found = optimize_pp(points, SUPPLY_V, asked, ug2_filter=SCREEN_V, points_b=cooler)
            return [(p.pa_mw, p.pg2_mw) for p in found.grid_points]

        by_watts = told()
        near_its_own = told(pa_max_b_w=100.0, pg2_max_b_w=100.0)
        assert len(by_watts) == len(near_its_own) > 5
        for (pa_mw, pg2_mw), (pa_b_mw, pg2_b_mw) in zip(by_watts, near_its_own):
            assert pa_b_mw == pytest.approx(0.6 * pa_mw, rel=0.02)
            assert pg2_b_mw == pytest.approx(0.6 * pg2_mw, rel=0.02)

    def test_a_triode_has_none(self) -> None:
        model, points = quick_triode("12AU7")
        found = optimize_measurements(points, SUPPLY_V, _asked(pg2_max_w=0.001)).grid_points
        assert found and {p.pg2_mw for p in found} == {0.0}
        assert any(p.valid for p in found)


class TestTheAnodeVoltageOfAPoint:
    """The card limits the voltage of the anode, not of the supply."""

    def test_a_transformer_stage_above_it_is_not_offered(self, pentode: Tuple) -> None:
        """Its anode rests next to the supply."""
        asked = _asked(CIRCUIT_SE_XFMR, ub_range=(200.0, 350.0), ub_steps=4,
                       ra_dc=0.05, ua_max_v=300.0)
        for run in (_on_a_model, _of_a_pair):
            free = run(pentode, replace(asked, ua_max_v=0.0)).grid_points
            assert max(p.ua_0 for p in free if p.valid) > 330.0
            offered = [p for p in run(pentode, asked).grid_points if p.valid]
            assert offered and max(p.ua_0 for p in offered) <= 300.5

    def test_the_winding_of_a_pair_takes_its_part(self, pentode: Tuple) -> None:
        """Fed from 310 V through 400 ohms the tubes of a pair rest inside
        300 V, as that of a single stage does; its supply was what was held."""
        asked = _asked(CIRCUIT_PP, ub_range=(310.0, 311.0), ub_steps=1, pp_ra_dc=0.4,
                       ua_max_v=300.0)
        offered = [p for p in _of_a_pair(pentode, asked).grid_points if p.valid]
        assert offered
        for point in offered:
            assert point.ua_0 == pytest.approx(310.0 - 0.4 * point.ia_0, abs=0.01)
            assert point.ua_0 <= 300.5
            # ... and dissipates there: 5 % less than at its supply
            assert point.pa_mw == pytest.approx(point.ua_0 * point.ia_0, rel=1e-6)
        assert not [p for p in _of_a_pair(pentode, replace(asked, pp_ra_dc=0.0)).grid_points
                    if p.valid]

    def test_of_two_tubes_the_cooler_one_stands_the_higher(self, pentode: Tuple) -> None:
        cooler = [{**p, "ia": 0.5 * p["ia"]} for p in pentode[1]]
        asked = _asked(CIRCUIT_PP, ub_range=(310.0, 311.0), ub_steps=1, pp_ra_dc=0.4)
        for tubes in ((pentode[1], cooler), (cooler, pentode[1])):
            found = optimize_pp(tubes[0], SUPPLY_V, asked, points_b=tubes[1],
                                ug2_filter=SCREEN_V).grid_points
            assert found
            share = 1.0 if tubes[0] is cooler else 0.5
            for point in found:
                assert point.ua_0 == pytest.approx(310.0 - 0.4 * share * point.ia_0, abs=0.3)
                # the hotter one takes the more, at the lower voltage it rests at
                # (the current of the point is that of the first tube)
                hotter = 2.0 * share * point.ia_0
                assert point.pa_mw == pytest.approx((310.0 - 0.4 * hotter) * hotter, rel=0.01)

    def test_a_resistor_takes_the_rest_of_a_higher_supply(self, pentode: Tuple) -> None:
        asked = _asked(ub_range=(200.0, 400.0), ub_steps=5, ua_max_v=250.0)
        offered = [p for p in _on_curves(pentode, asked).grid_points if p.valid]
        assert max(p.ub for p in offered) == 400.0
        assert max(p.ua_0 for p in offered) <= 250.5

    def test_one_over_a_limit_is_no_candidate_for_another_swing(self, pentode: Tuple) -> None:
        """No smaller swing brings its rest point back."""
        asked = _asked(pg2_max_w=PG2_W, thd_max_pct=0.5)
        points = _on_curves(pentode, asked).grid_points
        assert any(p.cap_only_fail for p in points)
        assert all(p.pg2_mw / 1000.0 <= PG2_W for p in points if p.cap_only_fail)


# ── the swing ──────────────────────────────────────────────────────────

def _grid_of_a_follower(model: Any, point: OptPoint, rk: float, drive: float) -> float:
    """Where the grid stands against its cathode with the drive this far from
    rest: the cathode goes along with the current in ``rk`` beside the load.
    Solved here, by halving, and not by the program."""
    def current(anode: Any, grid: Any) -> float:
        low, high = 0.0, 1000.0
        for _ in range(60):
            ia = (low + high) / 2.0
            low, high = (ia, high) if model.ia(anode(ia), grid(ia)) > ia else (low, ia)
        return low

    rest = current(lambda ia: point.ub - rk * ia, lambda _ia: point.ug1)
    signal = rk * point.ra / (rk + point.ra)
    ia = current(lambda ia: point.ub - rk * rest - signal * (ia - rest),
                 lambda ia: point.ug1 + drive - signal * (ia - rest))
    return point.ug1 + drive - signal * (ia - rest)


class TestTheSwingOfARefinedPoint:

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR])
    def test_does_not_open_the_grid(self, circuit: str) -> None:
        model, points = quick_triode("12AU7")
        levels = sorted({round(p["ug1"], 1) for p in points})
        asked = OptimizerConstraints(
            circuit=circuit, hd_method=HD_METHOD_AUTO, target=OPT_TARGET_BALANCED,
            pa_max_w=2.75, ug1_range=(-14.0, 0.0), ug1_steps=5, ra_range=(5.0, 40.0),
            ra_steps=4, ub_range=(200.0, 300.0), ub_steps=3, swing_steps=3)
        front = optimize_model(model, asked, ug1_values=levels).pareto_front
        # (the ones that swing the furthest: each takes a second to refine)
        front = sorted(front, key=lambda p: p.ug1 + p.half_swing)[-3:]
        offered = refine_pareto_front(front, points, model, asked, ug1_values=levels)
        assert offered
        assert max(p.ug1 + p.half_swing for p in offered) <= 0.02
        assert min(p.ug1 - p.half_swing for p in offered) >= levels[0] - 0.02

    def test_a_follower_is_held_on_its_own_axis(self) -> None:
        """Its drive runs to tens of volts and its grid does not: the cathode
        goes along. The grid stops at the last measured level all the same,
        and the most power is there."""
        model, points = quick_triode("12AU7")
        levels = sorted({round(p["ug1"], 1) for p in points})
        asked = OptimizerConstraints(
            circuit=CIRCUIT_CF, hd_method=HD_METHOD_DFT, target=OPT_TARGET_MAX_POUT,
            pa_max_w=2.75, ug1_range=(-14.0, 0.0), ug1_steps=5, ra_range=(10.0, 40.0),
            ra_steps=3, swing_steps=2, cf_rk=10.0, cf_rl=20.0)
        best = optimize_model(model, asked, ug1_values=levels).best
        refined = refine_optimum(best, points, model, asked, ug1_values=levels)
        assert refined is not None
        assert refined.half_swing > abs(refined.ug1) > 0.5
        drive = refined.half_swing
        assert levels[-1] == 0.0
        assert _grid_of_a_follower(model, refined, 10.0, drive) == pytest.approx(0.0, abs=0.02)
        assert _grid_of_a_follower(model, refined, 10.0, -drive) >= levels[0]

    def test_the_pair_is_held_too(self, pentode: Tuple) -> None:
        """Asked for the swing of another point, near zero bias."""
        model, points = pentode
        asked = _asked(CIRCUIT_PP, hd_method=HD_METHOD_DFT)
        point = optimizer_point.PairOfTubes(
            points, None, asked, HD_METHOD_DFT, ug2_filter=SCREEN_V, ug2_supply=SCREEN_V,
            model=model, of_a_search=True).point(optimizer_point.StageSetting(
                SUPPLY_V, SCREEN_V, -3.0, 8.0, NO_COUPLING, half_swing=9.0))
        highest = max(p["ug1"] for p in points)
        assert point is not None
        assert point.half_swing == pytest.approx(highest + 3.0, abs=0.05)

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP])
    def test_is_that_of_its_own_bias(self, circuit: str) -> None:
        """A deeper one takes a wider signal than the start ever could: held
        to that of the start the search stopped where the start could go."""
        _model, points = quick_triode("12AU7")
        asked = OptimizerConstraints(
            circuit=circuit, hd_method=HD_METHOD_5POINT, target=OPT_TARGET_MAX_POUT, pa_max_w=2.75,
            ug1_range=(-14.0, -2.0), ug1_steps=5, ra_range=(10.0, 40.0), ra_steps=3, swing_steps=1)
        run = optimize_pp if circuit == CIRCUIT_PP else optimize_measurements
        start = min((p for p in run(points, ub=SUPPLY_V, constraints=asked).grid_points if p.valid),
                    key=lambda p: -p.ug1)
        refined = refine_optimum(start, points, None, asked)
        assert refined is not None and refined.valid
        assert refined.ug1 < start.ug1 - 1.0
        assert refined.half_swing > start.max_swing + 1.0
        assert refined.pout_mw > 1.1 * start.pout_mw

    def test_the_search_contains_the_point_it_starts_from(self, pentode: Tuple) -> None:
        """An unset swing goes past where the line crosses the dissipation."""
        start = OptPoint(ub=250.0, ug2=250.0, ug1=-10.0, ra=5.0, thd=3.0, hd2=3.0, hd3=0.1,
                         pout_mw=100.0, pa_mw=1000.0, ia_0=10.0, ua_0=200.0, amp_class="A",
                         max_swing=8.0, half_swing=10.0)
        x0, bounds = optimizer_refine._setup_refine_xbounds(
            start, _asked(), vary_ub=False, vary_ug2=False, has_swing=True)
        low, high = bounds[-1]
        assert low < x0[-1] == 10.0 <= high


# ── the panel ──────────────────────────────────────────────────────────

class TestTheScreenFigureOfThePanel:

    @pytest.mark.parametrize("watts, color", [
        (1.0, COLOR_LEVEL_GOOD_TEXT), (2.67, COLOR_LEVEL_BAD_TEXT)])
    def test_stands_beside_its_limit_in_the_colour_of_it(
            self, watts: float, color: str) -> None:
        text = screen_dissipation_text(1000.0 * watts, 2.0)
        assert f"{watts:.2f}" in text and t("amp.pa_max_line", max_pa="2") in text
        assert color in text

    def test_without_a_limit_it_is_the_figure_alone(self) -> None:
        text = screen_dissipation_text(2670.0, 0.0)
        assert text == t("amp.pg2_value", pg2="2.67")

    def test_a_pair_has_one_for_each_tube(self) -> None:
        line = pair_screen_line((1800.0, None, 2.0))
        assert line is not None and line.startswith(t("amp.pp_screen_line")) and "1.80" in line
        assert pair_screen_line((None, None, 2.0)) is None

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP])
    def test_the_analysis_hands_both_to_the_text(
            self, window: MainWindow, pentode: Tuple, circuit: str) -> None:
        engine = AmplifierEngine()
        engine.set_data([{**p, "series_id": 0} for p in pentode[1]], series_models=None,
                        srk=None)
        params = AmpParams(ub=250.0, ra=5.0, ug1_bias=-7.3, circuit=circuit, pp_raa=8.0,
                           hd_method=HD_METHOD_5POINT, ug2_filter=SCREEN_V, pa_max=12.0,
                           pg2_max=1.1)
        result = engine.analyze(params)
        html = window.amplifier_tab.render(result)
        source = next(iter(result.per_source.values()))
        assert 900.0 < source.pg2_mw < source.pg2_signal_mw < 4000.0
        assert screen_dissipation_text(source.pg2_mw, 1.1, source.pg2_signal_mw) in html

    def test_several_sources_stand_under_the_same_limit(
            self, window: MainWindow, pentode: Tuple) -> None:
        """The curves and a model beside them: the panel heads them with the
        figures of one, its screen too."""
        model, points = pentode
        engine = AmplifierEngine()
        engine.set_data([{**p, "series_id": 0} for p in points],
                        series_models={0: model}, srk=None)
        result = engine.analyze(AmpParams(
            ub=250.0, ra=5.0, ug1_bias=-7.3, circuit=CIRCUIT_SE, ug2_filter=SCREEN_V,
            hd_method=HD_METHOD_DFT, pa_max=12.0, pg2_max=1.1,
            sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN]))
        assert len(result.per_source) == 2
        html = window.amplifier_tab.render(result)
        shown = {screen_dissipation_text(source.pg2_mw, 1.1, source.pg2_signal_mw)
                 for source in result.per_source.values() if source.pg2_mw}
        assert shown and any(figure in html for figure in shown)

    def test_a_pair_of_two_reads_both_screens_where_its_tubes_rest(
            self, pentode: Tuple, monkeypatch: pytest.MonkeyPatch) -> None:
        """... below the supply by the drop in half of the winding."""
        hotter = [{**p, "ig2": 1.5 * p["ig2"], "series_id": 1} for p in pentode[1]]
        engine = AmplifierEngine()
        engine.set_data([{**p, "series_id": 0} for p in pentode[1]] + hotter,
                        series_models=None, srk=None)
        calls = calls_of(monkeypatch, amp_summaries, "_read_screens")
        asked = dict(ub=250.0, ra=5.0, ug1_bias=-7.3, circuit=CIRCUIT_PP, pp_raa=8.0,
                     pp_ra_dc=0.2, hd_method=HD_METHOD_5POINT, ug2_filter=SCREEN_V)
        alike, two = (next(iter(engine.analyze(AmpParams(**asked, **which)).per_source.values()))
                      for which in ({}, {"pp_matched": False, "pp_tube_b_sid": 1}))
        assert two.pg2_mw == pytest.approx(alike.pg2_mw, rel=0.02) and alike.pg2_b_mw is None
        assert two.pg2_b_mw == pytest.approx(1.5 * alike.pg2_mw, rel=0.02)
        # (some 40 mA through 0.2 kOhm)
        assert calls and all(235.0 < call["ua_q"] < 247.0 for call in calls)


class TestTheWindowHandsOverTheCard:

    def test_the_limits_go_with_the_tube_analysed(self, window: MainWindow) -> None:
        panel = window.amp_control_panel
        for tube in ("EL84", "ECC88", "6AC7", "EL34"):
            window.lamp_combo.setCurrentText(tube)
            lamp = next(card for card in window.lamps if card.tube_type == tube)
            asked = panel.optimizer_constraints()
            assert asked.pg2_max_w == (lamp.pig2_max or 0.0), tube
            assert asked.ua_max_v == lamp.ua_max_limit, tube
            assert panel.params_snapshot().pg2_max == (lamp.pig2_max or 0.0)

    def test_a_card_that_says_nothing_leaves_none_of_the_tube_before(self, qapp: Any) -> None:
        panel = AmpControlPanel()
        card = next(card for card in load_lamps() if card.tube_type == "6P1P")
        panel.take_the_card(card)
        before = panel.optimizer_constraints()
        assert (before.pg2_max_w, before.ua_max_v) == (card.pig2_max, card.ua_max_limit)
        assert panel.optimizer.opt_ub_max_spin.value() == card.ua_max_limit
        panel.take_the_card(replace(card, ua_max_limit=None, pig2_max=None))
        after = panel.optimizer_constraints()
        assert (after.pg2_max_w, after.ua_max_v) == (0.0, 0.0)
        assert panel.optimizer.opt_ub_max_spin.value() > card.ua_max_limit, "the general range again"

    def test_the_ranges_stay_inside_every_card(self, window: MainWindow) -> None:
        panel = window.amp_control_panel
        for lamp in load_lamps():
            panel.take_the_card(lamp)
            low, high = panel.optimizer.opt_ub_min_spin.value(), panel.optimizer.opt_ub_max_spin.value()
            assert low < high <= (lamp.ua_max_limit or 350.0), lamp.tube_type
            if not lamp.is_triode:
                low, high = panel.optimizer.opt_ug2_min_spin.value(), panel.optimizer.opt_ug2_max_spin.value()
                assert low < high <= lamp.ranges["ug2"].max, lamp.tube_type
                assert low <= lamp.ug2 <= high or lamp.ug2 < 50.0, lamp.tube_type

    def test_the_supply_is_swept_over_the_voltage_the_tube_works_at(self, qapp: Any) -> None:
        """A tube that works low — a series regulator, 90 V of 200 it may have,
        a cascode triode — as well."""
        panel, missed = AmpControlPanel(), []
        for lamp in load_lamps():
            panel.take_the_card(lamp)
            if not panel.optimizer.opt_ub_min_spin.value() <= lamp.ua <= panel.optimizer.opt_ub_max_spin.value():
                missed.append(lamp.tube_type)
        assert missed == []

    def test_what_the_user_set_stays_while_the_tube_does(self, window: MainWindow) -> None:
        window.lamp_combo.setCurrentText("EL84")
        panel = window.amp_control_panel
        panel.optimizer.opt_ub_max_spin.setValue(420.0)
        window.amplifier.card.hold_the_analysis()
        assert panel.optimizer.opt_ub_max_spin.value() == 420.0

    def test_a_panel_without_a_card_holds_the_screen_to_nothing(self, qapp: Any) -> None:
        asked = AmpControlPanel().optimizer_constraints()
        assert (asked.pg2_max_w, asked.ua_max_v) == (0.0, 0.0)


def test_every_limit_of_a_run_on_the_tube_is_one_of_the_card() -> None:
    """A new one of the constraints is handed over by the panel: it would hold
    nothing at its default."""
    limits = {f.name for f in fields(OptimizerConstraints)
              if f.name.endswith(("_max_w", "_max_v", "_max_b_w", "_max_b_v"))}
    assert limits == {"pa_max_w", "pg2_max_w", "ua_max_v", "pa_max_b_w", "pg2_max_b_w"}
