"""The class of a single-ended stage is named by every method.

The line of the rest point carries the class of the stage: the part of the
cycle its tube conducts. That is known to every method that computes the
stage, not to one of them.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np
import pytest

from lm19.amp_engine import AmplifierEngine, AmpParams, SourceResult
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CUTOFF_IA_MA,
    CUTOFF_REST_SHARE,
    CUTOFF_SHARE_OF_LITTLE,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    LIMIT_CUTOFF,
    STAGE_CLASS_A,
    STAGE_CLASS_AB,
    STAGE_CLASS_B,
)
from lm19.amplifier.distortion import cut_off_below, cut_off_share, stage_class
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
)
from lm19.dempwolf import fit_dempwolf
from lm19.label_formats import as_set
from lm19.tube_sim import PENTODE_PRESETS, load_model

pytestmark = [pytest.mark.smoke_analysis, pytest.mark.usefixtures("qapp")]

METHODS = (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT)
# a stage far from cut-off and one driven past it (EL84, Ug2 250 V)
LINEAR = dict(ug1_bias=-6.0, half_swing=3.0)
DRIVEN_TO_CUTOFF = dict(ug1_bias=-12.0, half_swing=10.5)


@pytest.fixture(scope="module")
def el84() -> Tuple[object, List[Dict]]:
    """An EL84 measured past the cut-off of this screen, about -18 V."""
    model = load_model("EL84")
    return model, model.generate_scan(replace(PENTODE_PRESETS["EL84"], ug1=(-24.0, 0.0, 1.5)))


def _analysed(el84, circuit: str, method: str, *, on_model: bool = True, **stage: float) -> SourceResult:
    model, points = el84
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                    series_models={0: model} if on_model else {})
    result = engine.analyze(AmpParams(
        circuit=circuit, ub=300.0, ra=5.0, ra_dc=0.1, ug2_filter=250.0,
        hd_method=method, series_id=0, sources=[SOURCE_MEASUREMENTS],
        pa_max=100.0, amp_steps=2, ra_steps=2, **stage))
    return result.per_source[SOURCE_MEASUREMENTS]


def _source(el84, circuit: str, method: str, **stage: float) -> SourceResult:
    source = _analysed(el84, circuit, method, **stage)
    assert source.dist is not None, source.dist_error
    assert source.method_used == method
    return source


def _dist(el84, circuit: str, method: str, **stage: float) -> Dict:
    return _source(el84, circuit, method, **stage).dist


def _shown(el84, circuit: str, limit_w: float = 100.0, **stage: float) -> Tuple[str, str]:
    """The results of a stage beside a limit of its tube and the
    bias-resistor text its rest point would give."""
    from app.amplifier_report import format_source_results
    from i18n_setup import t

    model, points = el84
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                    series_models={0: model})
    result = engine.analyze(AmpParams(
        circuit=circuit, ub=300.0, ra=5.0, ug2_filter=250.0,
        hd_method=HD_METHOD_DFT, series_id=0, sources=[SOURCE_MEASUREMENTS],
        pa_max=100.0, amp_steps=2, ra_steps=2, **stage))
    source = result.per_source[SOURCE_MEASUREMENTS]
    dist = source.dist
    # (the cathode carries the current of the screen as well)
    resistor = abs(dist["ug1_0"]) / (dist["ia_0"] + source.ig2_rest_ma) * 1000.0
    return (format_source_results(source, limit_w, 250.0),
            t("amp.rk_auto_bias", rk=f"{resistor:.0f}"))


class TestTheBiasResistorLine:
    """"The resistor that would set this bias" is a hint for a stage
    biased from a source. A follower has its cathode resistor given."""

    def test_a_stage_with_an_anode_load_gets_the_hint(self, el84) -> None:
        html, hint = _shown(el84, CIRCUIT_SE, **LINEAR)
        assert hint in html

    def test_a_tube_cut_off_does_not(self, el84) -> None:
        """No resistor sets a bias without a current through it: it said 0 Ohm."""
        from app.amplifier_report import format_source_results
        from i18n_setup import t

        source = _source(el84, CIRCUIT_SE, HD_METHOD_DFT, **LINEAR)
        label = t("amp.rk_auto_bias", rk="|").split("|")[0]
        assert label.strip() and label in format_source_results(source, 100.0, 250.0)
        source.dist.update(ug1_0=-30.0, ia_0=0.0)
        source.ig2_rest_ma = 0.0
        assert label not in format_source_results(source, 100.0, 250.0)

    def test_a_follower_does_not(self, el84) -> None:
        html, hint = _shown(el84, CIRCUIT_CF, ug1_bias=-6.0, half_swing=8.0,
                            cf_rk=1.0, cf_rl=10.0)
        assert hint not in html
        # the line of the dissipation is still there
        from i18n_setup import t
        assert t("amp.pa_max_line", max_pa="100") in html

    def test_the_limit_stands_as_the_card_states_it(self, el84) -> None:
        """An ECC82 is rated at 2.75 W: in tenths it was 2.8."""
        from i18n_setup import t
        html, _hint = _shown(el84, CIRCUIT_SE, limit_w=2.75, **LINEAR)
        assert t("amp.pa_max_line", max_pa="2.75") in html


def _conducts_for(degrees: float, rest_ma: float = 40.0) -> np.ndarray:
    """The current, at even steps of the phase, of a tube that conducts for so
    many degrees of the cycle."""
    phase = (np.arange(720) + 0.5) * math.tau / 720.0
    return np.maximum(rest_ma * (np.cos(phase) - math.cos(math.radians(degrees / 2.0))), 0.0)


class TestTheRule:

    @pytest.mark.parametrize("degrees, named", [
        (340.0, STAGE_CLASS_AB), (314.0, STAGE_CLASS_AB), (210.0, STAGE_CLASS_AB),
        (190.0, STAGE_CLASS_B), (180.0, STAGE_CLASS_B), (120.0, STAGE_CLASS_B)])
    def test_by_the_part_of_the_cycle_it_conducts(self, degrees: float, named: str) -> None:
        """Any cut-off at all was called class B."""
        current = _conducts_for(degrees)
        share = cut_off_share(current, 40.0, float(current.min()))
        # (and a moment more to either side of it, while next to nothing flows)
        cut_off_for = 1.0 - degrees / 360.0
        assert cut_off_for - 0.003 <= share <= cut_off_for + 0.03
        assert stage_class(share) == named

    def test_one_that_conducts_all_the_while_is_class_a(self) -> None:
        """... down to a fortieth of its current at the lowest."""
        current = 40.0 + 39.0 * np.cos((np.arange(720) + 0.5) * math.tau / 720.0)
        share = cut_off_share(current, 40.0, float(current.min()))
        assert share == 0.0 and stage_class(share) == STAGE_CLASS_A

    def test_a_cut_off_between_two_steps_of_the_cycle_is_one(self) -> None:
        share = cut_off_share(np.full(16, 40.0), 40.0, 0.0)
        assert 0.0 < share < 0.1 and stage_class(share) == STAGE_CLASS_AB

    def test_a_small_tube_is_cut_off_at_a_share_of_its_current(self) -> None:
        """An input tube that rests at half a milliampere conducts at 0.04, and
        one at two of them is told by what the tester tells from nothing."""
        assert cut_off_below(40.0) == pytest.approx(40.0 * CUTOFF_REST_SHARE)
        assert cut_off_below(0.5) == pytest.approx(0.5 * CUTOFF_SHARE_OF_LITTLE)
        assert cut_off_below(0.5) < 0.04 < cut_off_below(2.0) == CUTOFF_IA_MA

    @pytest.mark.parametrize("source", [MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF])
    def test_the_tail_of_a_model_is_no_current(self, el84, source: str) -> None:
        """A pair at the bias the scans of the user end at, driven ten volts to
        either side: its idle half was off for a third of the cycle by the
        curves, and by a model of them it "conducted" 0.2 mA and was class A."""
        model, points = el84
        if source == MODEL_TYPE_DEMPWOLF:
            model = fit_dempwolf(points, TOPOLOGY_PENTODE).model
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False, series_models={0: model})
        result = engine.analyze(AmpParams(
            circuit=CIRCUIT_PP, ub=300.0, pp_raa=8.0, pp_ra_dc=0.1, ug1_bias=-11.0, half_swing=10.0, ug2_filter=250.0,
            hd_method=HD_METHOD_DFT, series_id=0, sources=[SOURCE_MEASUREMENTS], pa_max=12.0, amp_steps=2, ra_steps=2))
        assert 0.0 < result.pp_dist["i_min_per_tube"] < 0.5
        assert 0.2 < result.pp_dist["cut_off_share"] < 0.45

    def test_the_stage_of_the_data_sheet_is_class_a(self, el84) -> None:
        """An EL84 on 5.2 kOhm at its full 5.7 W, 4.3 V of drive: the sheet calls
        it class A, and 1.6 mA are left at the end of its swing."""
        dist = _dist(el84, CIRCUIT_SE_XFMR, HD_METHOD_DFT, ug1_bias=-7.3, half_swing=4.3 * math.sqrt(2.0))
        assert dist["i_min"] < 0.1 * dist["ia_0"]
        assert dist["amp_class"] == STAGE_CLASS_A

    def test_a_tube_that_rests_cut_off(self) -> None:
        assert cut_off_below(0.0) == CUTOFF_IA_MA
        assert stage_class(cut_off_share(np.zeros(16), 0.0, 0.0)) == STAGE_CLASS_B


@pytest.mark.parametrize("circuit", [CIRCUIT_SE_XFMR, CIRCUIT_PP])
def test_the_cut_off_of_the_panel_is_that_of_the_model(circuit: str) -> None:
    """However wide apart the levels of the scan stand: along a straight line
    between two of them it was found a volt too far down."""
    model, found = load_model("EL84"), []
    for step in (0.5, 4.0):
        points = model.generate_scan(replace(PENTODE_PRESETS["EL84"], ug1=(-24.0, 0.0, step)))
        source = _analysed((model, points), circuit, HD_METHOD_DFT, ug1_bias=-8.0, half_swing=4.0, pp_raa=8.0)
        assert source.headroom["clip_neg"] == LIMIT_CUTOFF
        found.append(source.headroom["swing_neg"])
    assert found[1] == pytest.approx(found[0], abs=0.05)


class TestEveryMethodNamesTheClass:

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize(
        "circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF])
    def test_a_linear_stage_is_class_a(
        self, el84, circuit: str, method: str,
    ) -> None:
        stage = dict(LINEAR)
        if circuit == CIRCUIT_CF:
            # the measured levels stand ten times wider on the drive
            # axis of a follower: a swing that holds three of them
            stage.update(cf_rk=1.0, cf_rl=10.0, half_swing=40.0)
        assert _dist(el84, circuit, method, **stage)["amp_class"] == STAGE_CLASS_A

    @pytest.mark.parametrize("method", METHODS)
    def test_a_stage_driven_to_cut_off_is_not(
        self, el84, method: str,
    ) -> None:
        dist = _dist(el84, CIRCUIT_SE, method, **DRIVEN_TO_CUTOFF)
        assert dist["half_swing"] == DRIVEN_TO_CUTOFF["half_swing"]
        assert dist["i_min"] < cut_off_below(dist["ia_0"])
        # (it conducts for more than half of the cycle: it rests at 6 mA)
        assert dist["amp_class"] == STAGE_CLASS_AB

    @pytest.mark.parametrize("bias", [-12.0, -13.5])
    @pytest.mark.parametrize("method, on_model", [
        *((method, True) for method in METHODS), (HD_METHOD_5POINT, False)])
    def test_it_is_class_a_as_far_as_the_panel_says_so(
        self, el84, method: str, on_model: bool, bias: float,
    ) -> None:
        """"Up to 8.1 V - class A" stood beside "class B" at 5.5 V."""
        def at(half_swing: float) -> SourceResult:
            return _source(el84, CIRCUIT_SE, method, on_model=on_model, ug1_bias=bias, half_swing=half_swing)

        headroom = at(3.0).headroom
        assert headroom["clip_neg"] == LIMIT_CUTOFF and headroom["max_swing"] == headroom["swing_neg"]
        assert [at(headroom["max_swing"] * share).dist["amp_class"] for share in (0.95, 1.05)] == [
            STAGE_CLASS_A, STAGE_CLASS_AB]

    @pytest.mark.parametrize("stage", [LINEAR, DRIVEN_TO_CUTOFF],
                             ids=["linear", "driven to cut-off"])
    @pytest.mark.parametrize("method", METHODS)
    def test_the_line_of_the_rest_point_shows_it(
        self, el84, method: str, stage: Dict[str, float],
    ) -> None:
        """The class of this very stage: a linear one and one driven to
        cut-off do not read alike."""
        from app.amplifier_report import format_source_results
        from i18n_setup import t

        model, points = el84
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                        series_models={0: model})
        result = engine.analyze(AmpParams(
            circuit=CIRCUIT_SE, ub=300.0, ra=5.0, ug2_filter=250.0,
            hd_method=method, series_id=0, sources=[SOURCE_MEASUREMENTS],
            pa_max=100.0, amp_steps=2, ra_steps=2, **stage))
        source = result.per_source[SOURCE_MEASUREMENTS]
        dist = source.dist
        assert (dist["amp_class"] == STAGE_CLASS_A) is (stage is LINEAR)

        def line(named: str) -> str:
            return t("amp.q_point_line", ua=f"{dist['ua_0']:.0f}",
                     ia=f"{dist['ia_0']:.1f}", ug1=as_set(stage["ug1_bias"]),
                     cls=named)

        assert line(dist["amp_class"]) in format_source_results(
            source, 100.0, ug2_filter=250.0)
        assert line(STAGE_CLASS_A) != line(STAGE_CLASS_B), "the line has no place for a class"
