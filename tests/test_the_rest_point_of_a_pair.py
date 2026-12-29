""""Auto Q" of a push-pull stage picks the rest point of the PAIR.

The second harmonic of one tube is what the other one cancels. Picked by the
distortion of one tube alone, the rest point of an EL84 pair went from -10 V to
-12.9 V and its 6.8 W to 0.55; by a model, to -7.9 V and nearly twice the
distortion it had.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional

import pytest

from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import CIRCUIT_PP
from lm19.amplifier.distortion import KEY_IQ_TUBE_B, KEY_PA_AVG_TUBE_B
from lm19.constants import MODEL_TYPE_KOREN, MW_PER_W, SOURCE_MEASUREMENTS
from lm19.tube_sim import load_model

# (a press goes through a dozen biases: seconds of it, several times that
# beside the other workers of a parallel run)
pytestmark = [pytest.mark.usefixtures("qapp"), pytest.mark.timeout(60)]

EL84 = load_model("EL84")
SCREEN_V, UB_V, RAA_KOHM = 250.0, 290.0, 8.0
BIAS_V, PA_MAX_W, PG2_MAX_W = -10.0, 12.0, 2.0
WEAKER = 0.7                    # the share of its current the second tube has
SOURCES = (SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN)


def _scan(share: float = 1.0, series_id: int = 1, lowest: int = -14) -> List[Dict]:
    """The curves of a tube with that share of the current of an EL84, each
    up to a fifth over the dissipation of the card, as the tester ends them."""
    points = []
    for ug1 in range(lowest, 1):
        for ua in range(0, 301, 10):
            ia = share * float(EL84.ia(float(ua), float(ug1), SCREEN_V))
            if ua * ia > 1.2 * PA_MAX_W * MW_PER_W:
                break
            points.append({"ua": float(ua), "ug1": float(ug1), "ug2": SCREEN_V, "ia": round(ia, 3),
                           "ig2": round(share * float(EL84.ig2(float(ua), float(ug1), SCREEN_V)), 3),
                           "series_id": series_id})
    return points


def _pair(source: str = SOURCE_MEASUREMENTS, **kw: Any) -> AmpParams:
    params: Dict[str, Any] = dict(
        circuit=CIRCUIT_PP, ub=UB_V, pp_raa=RAA_KOHM, ug1_bias=BIAS_V, pa_max=PA_MAX_W, pg2_max=PG2_MAX_W,
        series_id=1, ug2_filter=SCREEN_V, sources=[source])
    return AmpParams(**{**params, **kw})


def _engine(points: Optional[List[Dict]] = None) -> AmplifierEngine:
    """The scan and a model of it beside: which of them is read, the ticks say."""
    engine = AmplifierEngine()
    engine.set_data(points or _scan(), series_models={2: EL84}, series_model_parents={2: 1})
    return engine


@pytest.mark.parametrize("source", SOURCES)
class TestTheBiasFound:

    def test_the_pair_distorts_less_and_keeps_its_power(self, source: str) -> None:
        """... at the swing it had."""
        engine, stage = _engine(), _pair(source, half_swing=10.0)
        was = engine.analyze(stage).pp_dist
        found = engine.bias_of_least_distortion(stage)
        now = engine.analyze(replace(stage, ug1_bias=found["ug1"], half_swing=found["half_swing"])).pp_dist
        assert now["half_swing"] == pytest.approx(was["half_swing"], abs=0.05)
        assert now["thd"] < 0.5 * was["thd"]
        assert now["pout_mw"] > 0.7 * was["pout_mw"]
        assert now["thd"] == pytest.approx(found["thd"], rel=1e-6)

    def test_nothing_around_it_distorts_less(self, source: str) -> None:
        engine, stage = _engine(), _pair(source, half_swing=6.0)
        found = engine.bias_of_least_distortion(stage)
        around = [engine.analyze(replace(stage, ug1_bias=found["ug1"] + off)).pp_dist["thd"]
                  for off in (-0.6, 0.6)]
        assert min(around) > found["thd"]

    def test_a_second_press_moves_nothing(self, source: str) -> None:
        engine, stage = _engine(), _pair(source, half_swing=6.0)
        found = engine.bias_of_least_distortion(stage)["ug1"]
        assert engine.bias_of_least_distortion(replace(stage, ug1_bias=found))["ug1"] == found

    def test_the_bias_of_the_panel_is_weighed_too(self, source: str) -> None:
        """Between two of those swept it may be the best there is."""
        engine, stage = _engine(), _pair(source, half_swing=6.0)
        swept = engine.bias_of_least_distortion(stage)
        there = replace(stage, ug1_bias=swept["ug1"] + 0.05)
        here = engine.analyze(there).pp_dist["thd"]
        assert engine.bias_of_least_distortion(there)["thd"] == min(here, swept["thd"])


class TestTheCard:

    def test_is_held_at_rest_and_under_the_signal(self) -> None:
        """A tube of a class AB pair is hottest while it works."""
        engine, stage = _engine(), _pair(half_swing=10.0)
        free = engine.bias_of_least_distortion(stage)
        under_signal_w = free["pa_avg_mw"] / MW_PER_W
        assert free["iq_per_tube"] * UB_V / MW_PER_W < 0.6 * under_signal_w
        held = engine.bias_of_least_distortion(replace(stage, pa_max=0.97 * under_signal_w))
        assert held is None or held["pa_avg_mw"] <= 0.97 * under_signal_w * MW_PER_W
        assert engine.bias_of_least_distortion(replace(stage, pa_max=0.1)) is None

    def test_is_held_for_the_screens(self) -> None:
        engine, stage = _engine(), _pair(half_swing=10.0, pg2_max=0.0)
        free = engine.bias_of_least_distortion(stage)
        takes = engine.analyze(replace(stage, ug1_bias=free["ug1"])).per_source[SOURCE_MEASUREMENTS]
        hottest_w = max(takes.pg2_mw, takes.pg2_signal_mw) / MW_PER_W
        assert engine.bias_of_least_distortion(replace(stage, pg2_max=1.01 * hottest_w))["ug1"] == free["ug1"]
        held = engine.bias_of_least_distortion(replace(stage, pg2_max=0.97 * hottest_w))
        assert held is None or held["ug1"] != free["ug1"]

    def test_of_two_tubes_the_hotter_one(self) -> None:
        """... whichever of them is the first. (At a swing that leaves the
        stronger one the hotter: driven to the full, it is the more efficient.)"""
        weak_first = _engine(_scan(WEAKER, 1) + _scan(1.0, 2))
        strong_first = _engine(_scan(1.0, 1) + _scan(WEAKER, 2))
        two = _pair(pp_matched=False, pp_tube_b_sid=2, half_swing=3.0)
        free = weak_first.bias_of_least_distortion(two)
        cooler_w, hotter_w = sorted(max(rest_ma * UB_V, signal_mw) / MW_PER_W for rest_ma, signal_mw in (
            (free["iq_per_tube"], free["pa_avg_mw"]), (free[KEY_IQ_TUBE_B], free[KEY_PA_AVG_TUBE_B])))
        assert hotter_w > 1.3 * cooler_w
        for engine in (weak_first, strong_first):
            held = engine.bias_of_least_distortion(replace(two, pa_max=(cooler_w + hotter_w) / 2.0))
            assert held is None or held["ug1"] != free["ug1"]

    @pytest.mark.parametrize("limit", ["pa_max", "pg2_max"])
    def test_each_of_two_by_its_own(self, limit: str) -> None:
        """An EL84 beside an EL34 was held to the 25 W of that one: the bias
        offered took the anode of the smaller tube over its 12."""
        engine = _engine(_scan(1.0, 1) + _scan(1.0, 2))
        two = _pair(pp_matched=False, pp_tube_b_sid=2, half_swing=10.0, pa_max=100.0, pg2_max=100.0)
        free = engine.bias_of_least_distortion(two)
        takes = engine.analyze(replace(two, ug1_bias=free["ug1"])).per_source[SOURCE_MEASUREMENTS]
        # (two tubes of one scan take the same)
        most_w = (free["pa_avg_mw"] if limit == "pa_max" else takes.pg2_signal_mw) / MW_PER_W
        tight, wide = 0.97 * most_w, 1.03 * most_w
        # (of a second one without a card the limit of the first)
        for tube_a, tube_b, kept in ((100.0, tight, False), (wide, 100.0, True), (tight, 0.0, False)):
            held = engine.bias_of_least_distortion(replace(two, **{limit: tube_a, f"{limit}_b": tube_b}))
            assert (held is not None and held["ug1"] == free["ug1"]) is kept, (tube_a, tube_b)


def test_two_tubes_in_either_order_are_one_pair() -> None:
    two = _pair(pp_matched=False, pp_tube_b_sid=2)
    one_way, other_way = (
        _engine(_scan(first, 1) + _scan(second, 2)).bias_of_least_distortion(two)
        for first, second in ((1.0, WEAKER), (WEAKER, 1.0)))
    assert one_way["ug1"] == other_way["ug1"]
    assert one_way["pout_mw"] == pytest.approx(other_way["pout_mw"], rel=0.002)
    assert one_way["thd"] == pytest.approx(other_way["thd"], rel=0.02)


def test_a_scan_that_ends_early_is_no_reason_to_leave_the_pair() -> None:
    """Curves down to -11 V: the best of the measured levels is the lowest."""
    found = _engine(_scan(lowest=-11)).bias_of_least_distortion(_pair(half_swing=10.0))
    assert -11.0 <= found["ug1"] < BIAS_V
