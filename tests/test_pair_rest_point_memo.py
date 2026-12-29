"""The rest point of a pair on its measured curves is found once.

It is set by the supply, the resistance of the winding, the cathode
feedback and the bias. The load of the pair has no part in it — and the
grid of an optimizer tries many loads at each bias, finding the same
rest point every time (a sixth of the run). The pair of surfaces keeps
the rest points found on it: once for all it depends on, anew when any
of that changes, each tube of an unmatched pair its own.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pytest

import lm19.amplifier.pair_composite as pair_composite
import lm19.optimizer as optimizer
from lm19.amplifier import (
    StageCoupling,
    build_pair_surfaces,
    build_stage_load_line,
    stage_composite,
)
from lm19.amplifier.constants import CIRCUIT_PP, HD_METHOD_5POINT
from lm19.amplifier.distortion import PairSurfaces
from lm19.amplifier.pair_composite import _rest_point_of, _surface_rest_point
from lm19.optimizer import OptimizerConstraints

pytestmark = [pytest.mark.smoke_analysis]

MU, RA_KOHM = 4.0, 0.8
LEVELS = [-100.0 + 10.0 * k for k in range(11)]
UB, WINDING_KOHM, BIAS = 300.0, 0.3, -60.0


def _scan(scale: float = 1.0) -> List[Dict]:
    """A straight-line triode; ``scale`` makes another tube of it."""
    return [{"ua": float(ua), "ug1": level, "series_id": 0,
             "ia": scale * max(0.0, (ua + MU * level) / RA_KOHM)}
            for level in LEVELS for ua in range(0, 601, 20)]


TUBE, WEAKER = _scan(), _scan(0.8)


def _line(raa: float = 8.0, *, ub: float = UB, ra_dc: float = WINDING_KOHM,
          cathode_winding: float = 0.0):
    return build_stage_load_line(
        CIRCUIT_PP, ub, raa, ra_dc=ra_dc,
        coupling=StageCoupling(cathode_winding=cathode_winding))


@pytest.fixture()
def solved(monkeypatch) -> List[Tuple]:
    """Every rest point actually solved: (surface, supply, winding
    resistance, feedback, bias)."""
    calls: List[Tuple] = []
    real = _surface_rest_point

    def spy(surface, load_line, ug1_bias):
        calls.append((id(surface), load_line.ub, load_line.ra_dc,
                      load_line.feedback, ug1_bias))
        return real(surface, load_line, ug1_bias)

    monkeypatch.setattr(pair_composite, "_surface_rest_point", spy)
    return calls


def _composite(surfaces, line, bias: float = BIAS,
               points_b=None) -> List[Dict]:
    return stage_composite(TUBE, points_b, line, ug1_bias=bias,
                           surfaces=surfaces)


class TestOnceForEverythingItDependsOn:

    def test_many_loads_at_one_bias(self, solved) -> None:
        surfaces = build_pair_surfaces(TUBE)
        composites = [_composite(surfaces, _line(raa))
                      for raa in (4.0, 6.0, 8.0, 10.0)]
        assert len(solved) == 1
        # the loads themselves are four stages
        assert len({round(c[-1]["ia_composite"], 6)
                    for c in composites}) == 4

    @pytest.mark.parametrize("change", [
        dict(ub=UB + 20.0),
        dict(ra_dc=2.0 * WINDING_KOHM),
        dict(cathode_winding=0.1),
    ], ids=["supply", "winding resistance", "cathode feedback"])
    def test_another_stage_is_solved_anew(self, solved, change: Dict) -> None:
        surfaces = build_pair_surfaces(TUBE)
        _composite(surfaces, _line())
        kept = _composite(surfaces, _line(**change))
        assert len(solved) == 2
        # ... and is the stage itself, not the one found before it
        assert kept == _composite(build_pair_surfaces(TUBE), _line(**change))
        assert kept != _composite(build_pair_surfaces(TUBE), _line())

    def test_the_feedback_alone_makes_another_stage(self, solved) -> None:
        """A cathode winding scales the resistance its tube rests on, so
        a stage with one usually differs in that too. Here it does not:
        twice the turns on half the resistance — the same supply, the
        same resistance, another feedback."""
        plain = _line(ra_dc=2.0 * WINDING_KOHM)
        wound = _line(ra_dc=WINDING_KOHM, cathode_winding=1.0)
        assert (plain.ub, plain.ra_dc) == (wound.ub, wound.ra_dc)
        assert plain.feedback == 0.0 and wound.feedback == 0.5
        surfaces = build_pair_surfaces(TUBE)
        _composite(surfaces, plain)
        kept = _composite(surfaces, wound)
        assert len(solved) == 2
        assert kept == _composite(build_pair_surfaces(TUBE), wound)

    def test_another_bias_is_solved_anew(self, solved) -> None:
        surfaces = build_pair_surfaces(TUBE)
        _composite(surfaces, _line())
        kept = _composite(surfaces, _line(), bias=BIAS + 10.0)
        assert len(solved) == 2
        assert kept == _composite(
            build_pair_surfaces(TUBE), _line(), bias=BIAS + 10.0)

    def test_what_is_kept_is_what_was_solved(self) -> None:
        surfaces = build_pair_surfaces(TUBE)
        line = _line()
        first = _rest_point_of(surfaces, 0, line, BIAS)
        assert first == _surface_rest_point(surfaces[0], line, BIAS)
        assert _rest_point_of(surfaces, 0, line, BIAS) is first
        # the winding does drop something: the rest point is a solved one
        assert first[0] < UB - 5.0


class TestTheTwoTubes:

    def test_a_matched_pair_solves_one_tube(self, solved) -> None:
        surfaces = build_pair_surfaces(TUBE)
        assert surfaces[0] is surfaces[1]
        _composite(surfaces, _line())
        assert len(solved) == 1

    def test_an_unmatched_pair_solves_each_of_its_own(self, solved) -> None:
        surfaces = build_pair_surfaces(TUBE, WEAKER)
        line = _line()
        for raa in (6.0, 8.0):
            _composite(surfaces, _line(raa), points_b=WEAKER)
        assert len(solved) == 2
        assert {call[0] for call in solved} == {
            id(surfaces[0]), id(surfaces[1])}
        rest_a = _rest_point_of(surfaces, 0, line, BIAS)
        rest_b = _rest_point_of(surfaces, 1, line, BIAS)
        assert rest_a == _surface_rest_point(surfaces[0], line, BIAS)
        assert rest_b == _surface_rest_point(surfaces[1], line, BIAS)
        # the weaker tube drops less on its winding
        assert rest_b[0] > rest_a[0] + 1.0


class TestThePairThatKeepsThem:

    def test_it_is_a_pair_of_surfaces(self) -> None:
        surfaces = build_pair_surfaces(TUBE, WEAKER)
        assert isinstance(surfaces, PairSurfaces) and len(surfaces) == 2
        tube_a, tube_b = surfaces
        assert tube_a is surfaces[0] and tube_b is surfaces[1]
        assert surfaces.rest_points == {}

    def test_each_pair_keeps_its_own(self) -> None:
        one, other = build_pair_surfaces(TUBE), build_pair_surfaces(TUBE)
        _composite(one, _line())
        assert len(one.rest_points) == 1 and other.rest_points == {}

    def test_a_plain_pair_keeps_nothing_and_is_solved_each_time(
            self, solved) -> None:
        surfaces = build_pair_surfaces(TUBE)
        plain = (surfaces[0], surfaces[1])
        first = _composite(plain, _line())
        again = _composite(plain, _line())
        assert len(solved) == 2
        assert first == again == _composite(surfaces, _line())

    def test_a_plain_unmatched_pair_rests_each_tube_on_its_own(self) -> None:
        surfaces = build_pair_surfaces(TUBE, WEAKER)
        plain = (surfaces[0], surfaces[1])
        unmatched = _composite(plain, _line(), points_b=WEAKER)
        assert unmatched == _composite(surfaces, _line(), points_b=WEAKER)
        # with tube B resting where tube A does it is another stage
        twice_a = (surfaces[0], surfaces[0])
        assert unmatched != _composite(twice_a, _line(), points_b=WEAKER)
        rest_b = _rest_point_of(plain, 1, _line(), BIAS)
        assert rest_b == _surface_rest_point(surfaces[1], _line(), BIAS)
        assert rest_b != _rest_point_of(plain, 0, _line(), BIAS)


class TestTheOptimizerFindsEachOnce:

    @pytest.mark.parametrize("loads", [1, 5])
    def test_a_grid_of_loads(self, solved, loads: int) -> None:
        """Three biases, however many loads: three rest points."""
        result = optimizer.optimize_pp(
            TUBE, ub=UB, constraints=OptimizerConstraints(
                circuit=CIRCUIT_PP, pa_max_w=1000.0,
                hd_method=HD_METHOD_5POINT, pp_ra_dc=WINDING_KOHM,
                ug1_range=(-70.0, -50.0), ug1_steps=3,
                ra_range=(4.0, 10.0), ra_steps=loads, swing_steps=1))
        assert result.error is None
        assert len(result.grid_points) == 3 * loads
        assert len(solved) == 3
        assert sorted(call[4] for call in solved) == [-70.0, -60.0, -50.0]
