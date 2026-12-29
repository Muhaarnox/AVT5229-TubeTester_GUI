"""A series whose points read no screen has no screen levels to mix.

Asked at a screen voltage — one the user gave it, the level of a model —
the points of such a series are all taken, as they are where a level
holds none of the points; and the panel, the report and the optimizer
said "Ug2 filter 230 V matched no points — all Ug2 levels are mixed,
results are suspect" of a series with no level at all. The warning, and
the line in the log, stand where points read at screen voltages are
mixed: ``ug2_filter_mixes_levels`` — one condition for the engine (a
single tube and a pair), the optimizer (both runs) and the log.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import pytest

from lm19.amp_engine import (
    WARN_UG2_FILTER_EMPTY, WARN_UG2_FILTER_OTHER_LEVEL, AmplifierEngine,
    AmpParams,
)
from lm19.amplifier import ug2_filter_mixes_levels
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE
from lm19.amplifier.tube_curves import _apply_ug2_filter
from lm19.constants import (
    MIN_VALID_UG2_V, MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS,
    UG2_ZONE_TOLERANCE,
)
from lm19.optimizer import (
    OPT_WARN_UG2_FILTER_NO_MATCH, OPT_WARN_UG2_FILTER_OTHER_LEVEL,
    OptimizerConstraints, optimize_measurements, optimize_pp,
)

# ── module local constants ──
EL84_UB = 300.0
EL84_RA = 5.0
EL84_RAA = 8.0
EL84_BIAS = -7.0
SCREEN_LEVEL = 250.0
# a screen voltage no point of EL84 was read at
NO_LEVEL = 555.0
# what the channel of a tube without a screen reads
NO_SCREEN = 0.5 * MIN_VALID_UG2_V
# the series of a scene: read at no screen voltage, at one level, at two
NONE, ONE, TWO = "no screen", "one level", "two levels"
OTHER_SCREEN = 200.0


def _points(el84: Tuple[object, List[Dict]], screens: str) -> List[Dict]:
    """EL84 read at no screen voltage (``NONE``), at its one level
    (``ONE``, 250 V) or at two (``TWO``: the second, ``OTHER_SCREEN``, read
    off the model of the tube)."""
    model, points = el84
    if screens == NONE:
        points = [{key: value for key, value in point.items()
                   if key not in ("ug2", "ig2")} for point in points]
    elif screens == TWO:
        points = points + [
            dict(point, ug2=OTHER_SCREEN,
                 ia=model.ia(point["ua"], point["ug1"], OTHER_SCREEN),
                 ig2=model.ig2(point["ua"], point["ug1"], OTHER_SCREEN))
            for point in points]
    return [dict(point, series_id=0) for point in points]


def _reading(ug2: Optional[float]) -> Dict:
    point = {"ua": 100.0, "ug1": -2.0, "ia": 10.0}
    if ug2 is not None:
        point["ug2"] = ug2
    return point


def _engine(el84: Tuple[object, List[Dict]], screens: str) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(_points(el84, screens), series_labels={}, srk=None,
                    is_triode=False, series_models={1: el84[0]},
                    series_model_parents={1: 0})
    return engine


def _codes(engine: AmplifierEngine, params: AmpParams) -> Dict[str, set]:
    """The warning codes of every source of the analysis."""
    result = engine.analyze(params)
    assert result.per_source
    return {name: {warning["code"] for warning in sr.warnings}
            for name, sr in result.per_source.items()}


def _constraints(**kw: Any) -> OptimizerConstraints:
    given: Dict[str, Any] = dict(ug1_range=(-10.0, -4.0), ra_range=(3.0, 8.0),
                                 ug1_steps=3, ra_steps=3, pa_max_w=12.0)
    given.update(kw)
    return OptimizerConstraints(**given)


class TestTheCondition:

    @pytest.mark.parametrize("readings, asked, mixes", [
        # read at a level, asked at another: the levels mix
        ((SCREEN_LEVEL,), NO_LEVEL, True),
        # no screen read at all: nothing to mix
        ((None,), NO_LEVEL, False),
        ((NO_SCREEN,), NO_LEVEL, False),
        # the level holds a point; within the tolerance it is that level
        ((SCREEN_LEVEL,), SCREEN_LEVEL, False),
        ((SCREEN_LEVEL,), SCREEN_LEVEL + UG2_ZONE_TOLERANCE, False),
        ((SCREEN_LEVEL,), SCREEN_LEVEL + UG2_ZONE_TOLERANCE + 0.1, True),
        # no level asked
        ((SCREEN_LEVEL,), None, False),
        # a reading of a screen among readings of none
        ((None, NO_SCREEN, SCREEN_LEVEL), NO_LEVEL, True)])
    def test_it_is_points_read_at_screen_voltages_left_mixed(
            self, readings: Tuple[Optional[float], ...],
            asked: Optional[float], mixes: bool) -> None:
        points = [_reading(ug2) for ug2 in readings]
        assert ug2_filter_mixes_levels(points, asked) is mixes

    def test_no_points_mix_nothing(self) -> None:
        assert ug2_filter_mixes_levels([], NO_LEVEL) is False


class TestTheLog:

    @pytest.mark.parametrize("ug2, warned", [(SCREEN_LEVEL, True),
                                             (None, False)])
    def test_it_warns_of_levels_mixed_only(
            self, caplog: pytest.LogCaptureFixture, ug2: Optional[float],
            warned: bool) -> None:
        points = [_reading(ug2)]
        with caplog.at_level(logging.DEBUG):
            kept = _apply_ug2_filter(points, NO_LEVEL, "pin")
        # all the points are taken either way
        assert [point["ua"] for point in kept] == [point["ua"]
                                                   for point in points]
        warnings = [record for record in caplog.records
                    if record.levelno >= logging.WARNING]
        assert bool(warnings) is warned


class TestTheEngine:

    @staticmethod
    def _params(circuit: str, ug2_filter: float,
                sources: List[str]) -> AmpParams:
        return AmpParams(circuit=circuit, ub=EL84_UB, ra=EL84_RA,
                         pp_raa=EL84_RAA, pp_matched=True,
                         ug1_bias=EL84_BIAS, ug2_filter=ug2_filter,
                         sources=sources, series_id=0)

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP])
    def test_a_series_without_a_screen_is_not_warned_of(
            self, el84, circuit: str) -> None:
        """Asked at the level of its model, as the voltage a user gives
        it is."""
        codes = _codes(_engine(el84, NONE), self._params(
            circuit, SCREEN_LEVEL, [SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN]))
        assert all(not found & {WARN_UG2_FILTER_EMPTY,
                                WARN_UG2_FILTER_OTHER_LEVEL}
                   for found in codes.values())

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP])
    def test_a_series_of_several_levels_is_warned_they_mix(
            self, el84, circuit: str) -> None:
        codes = _codes(_engine(el84, TWO), self._params(
            circuit, NO_LEVEL, [SOURCE_MEASUREMENTS]))
        assert WARN_UG2_FILTER_EMPTY in codes[SOURCE_MEASUREMENTS]
        assert WARN_UG2_FILTER_OTHER_LEVEL not in codes[SOURCE_MEASUREMENTS]

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP])
    def test_a_series_of_one_level_is_told_the_level_of_its_figures(
            self, el84, circuit: str) -> None:
        """Nothing mixes there: the figures are of the curves of the one
        level — "levels mixed" told of a mix there was not."""
        result = _engine(el84, ONE).analyze(self._params(
            circuit, NO_LEVEL, [SOURCE_MEASUREMENTS]))
        warnings = result.per_source[SOURCE_MEASUREMENTS].warnings
        told = [warning for warning in warnings
                if warning["code"] == WARN_UG2_FILTER_OTHER_LEVEL]
        assert told == [{"code": WARN_UG2_FILTER_OTHER_LEVEL,
                         "ug2": NO_LEVEL, "level": SCREEN_LEVEL}]
        assert WARN_UG2_FILTER_EMPTY not in {w["code"] for w in warnings}


# the warning of a run on each scene
RUN_WARNS = {NONE: None, ONE: OPT_WARN_UG2_FILTER_OTHER_LEVEL,
             TWO: OPT_WARN_UG2_FILTER_NO_MATCH}


class TestTheOptimizer:

    @staticmethod
    def _told(warnings: List[str], screens: str) -> None:
        told = {OPT_WARN_UG2_FILTER_NO_MATCH,
                OPT_WARN_UG2_FILTER_OTHER_LEVEL} & set(warnings)
        expected = RUN_WARNS[screens]
        assert told == ({expected} if expected else set())

    @pytest.mark.parametrize("screens", [NONE, ONE, TWO])
    def test_a_run_on_the_curves(self, el84, screens: str) -> None:
        result = optimize_measurements(
            _points(el84, screens), ub=EL84_UB,
            constraints=_constraints(), ug2_filter=NO_LEVEL)
        self._told(result.warnings, screens)

    @pytest.mark.parametrize("screens", [NONE, ONE, TWO])
    def test_a_run_of_a_pair(self, el84, screens: str) -> None:
        result = optimize_pp(
            _points(el84, screens), ub=EL84_UB,
            constraints=_constraints(circuit=CIRCUIT_PP, pp_raa=EL84_RAA,
                                     ra_range=(4.0, 12.0)),
            ug2_filter=NO_LEVEL)
        self._told(result.warnings, screens)
