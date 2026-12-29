"""What a method tells of a stage has one form, ``StageFigures``, and so have its
headroom and its parameters: the panel, the reports and the optimizer read them
by their keys, and a key written down nowhere is a figure nobody shows. A field
nothing gives is as stale."""

from __future__ import annotations

from itertools import product
from typing import Dict, FrozenSet, Iterator, List, Set

import pytest

from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from lm19.amplifier.figures import (
    KEY_CYCLE,
    KEY_CYCLE_TUBE_B,
    Cycle,
    StageFigures,
)
from lm19.amplifier.stage_params import StageParameters
from lm19.amplifier.sweeps import Headroom
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.tube_sim import quick_pentode

pytestmark = [pytest.mark.smoke_analysis]

FIELDS: FrozenSet[str] = frozenset(StageFigures.__annotations__)
METHODS = (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT)
SCREEN_V = 250.0
# Swings that hold most of the levels of the scan, and one or two of them.
WIDE_SWING_V, NARROW_SWING_V = 4.0, 1.6


def _params(circuit: str, method: str, **asked: object) -> AmpParams:
    return AmpParams(**{**dict(
        circuit=circuit, hd_method=method, ub=300.0, ra=5.0, ra_dc=0.2, cf_rk=1.0,
        cf_rl=5.0, pp_raa=8.0, pp_ra_dc=0.1, ug1_bias=-8.0,
        half_swing=WIDE_SWING_V, ug2_filter=SCREEN_V), **asked})


@pytest.fixture(scope="module")
def figures() -> List[Dict]:
    """The figures of every circuit by every method: off the curves, on a model,
    at a swing of next to no levels, of a pair of two different tubes."""
    model, points = quick_pentode("EL84")
    weaker = [{**p, "ia": 0.8 * p["ia"], "series_id": 1} for p in points]
    engine = AmplifierEngine()
    engine.set_data(
        [{**p, "series_id": 0} for p in points] + weaker, is_triode=False,
        series_models={2: model}, series_model_parents={2: 0})

    def asked() -> Iterator[AmpParams]:
        for circuit, method in product(sorted(CIRCUITS), METHODS):
            yield _params(circuit, method, sources=[SOURCE_MEASUREMENTS])
            yield _params(circuit, method, sources=[MODEL_TYPE_KOREN])
            yield _params(circuit, method, half_swing=NARROW_SWING_V)
        for method in METHODS:
            yield _params(CIRCUIT_PP, method, pp_matched=False, pp_tube_b_sid=1)

    lines = [engine.compute_working_line(params) for params in asked()]
    assert {line.circuit for line in lines if line.hd} == {
        CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF, CIRCUIT_PP}
    return [line.hd for line in lines if line.hd]


def test_every_key_a_method_gives_is_a_field(figures: List[Dict]) -> None:
    given: Set[str] = {key for dist in figures for key in dist}
    assert given <= FIELDS, f"written down nowhere: {sorted(given - FIELDS)}"
    assert FIELDS <= given, f"given by no method: {sorted(FIELDS - given)}"


def test_the_cycle_of_a_tube_has_a_form_of_its_own(figures: List[Dict]) -> None:
    cycles = [dist[key] for dist in figures for key in (KEY_CYCLE, KEY_CYCLE_TUBE_B)
              if key in dist]
    assert len(cycles) > len(figures)       # (tube B of the pair of two among them)
    given: Set[str] = {key for cycle in cycles for key in cycle}
    assert given == set(Cycle.__annotations__)
    for cycle in cycles:
        assert len({len(values) for values in cycle.values()}) == 1


def test_headroom_and_parameters_have_forms_of_their_own() -> None:
    model, points = quick_pentode("EL84")
    engine = AmplifierEngine()
    engine.set_data([{**p, "series_id": 0} for p in points], is_triode=False,
                    series_models={2: model}, series_model_parents={2: 0})
    result = engine.analyze(_params(
        CIRCUIT_SE_XFMR, HD_METHOD_5POINT, amp_steps=2, ra_steps=2,
        sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN]))
    sources = list(result.per_source.values())
    assert len(sources) == 2 and all(s.headroom and s.stage for s in sources)
    assert {key for s in sources for key in s.headroom} == set(Headroom.__annotations__)
    assert {key for s in sources for key in s.stage} == set(StageParameters.__annotations__)
