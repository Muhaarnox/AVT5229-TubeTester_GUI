"""A half-swing set on the panel is the swing the stage is read at.

0 (unset) is the widest swing the data hold. Any positive swing is asked
for: under ``MIN_SWING_V`` it is too small to read, and every method
refuses it by name (``DIST_ERR_MANUAL_SWING_SMALL``) -- the panel and the
engine used to turn it into the auto swing without a word -- and from
``MIN_SWING_V`` up it is read as set (a swing of exactly the threshold was
read as the auto swing).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest

from lm19 import amp_figures
from lm19.amp_engine import AmplifierEngine, AmpParams, SOURCE_MEASUREMENTS
from lm19.amplifier import (
    PushPullLoadLine,
    compute_distortion,
    compute_distortion_chebyshev,
    compute_distortion_chebyshev_pp,
    compute_imd,
    diagnose_distortion,
    diagnose_pp_distortion,
    pp_distortion,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    DIST_ERR_MANUAL_SWING_SMALL,
    DIST_ERR_UNKNOWN,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    MIN_SWING_V,
)
from tests._fixtures import calls_of, make_triode_points

# a triode on a 5 kOhm line from 250 V, read at -7 V; its crossings with
# the curves of a fine grid of levels (3/2 law), so that every method
# finds points inside a swing of the threshold
UB_V, RA_KOHM, BIAS_V = 250.0, 5.0, -7.0
_LEVEL_STEP_V = 0.02
# the widest swing the crossings hold around the bias (-12 ... -2 V)
_WIDEST_V = 5.0
JUST_UNDER = 0.5 * MIN_SWING_V
# the tube of the pair: levels this far apart, mu, and the scale of its
# current (3/2 law, mA)
_PAIR_LEVEL_STEP_V = 0.08
_PAIR_MU = 20.0
_PAIR_K_MA = 0.2


def _crossings() -> List[Dict]:
    out = []
    for ug1 in np.arange(-12.0, -2.0 + 1e-9, _LEVEL_STEP_V):
        ia = 0.5 * (ug1 + 14.0) ** 1.5           # mA
        out.append({"ug1": round(float(ug1), 3), "ia": ia,
                    "ua": UB_V - ia * RA_KOHM})
    return out


@pytest.mark.parametrize("method", [compute_distortion, compute_distortion_chebyshev,
                                    compute_imd],
                         ids=[HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, "imd"])
class TestTheMethodsOnTheCrossings:

    def test_a_swing_at_the_threshold_is_read_as_set(self, method) -> None:
        r = method(_crossings(), ug1_bias=BIAS_V, half_swing=MIN_SWING_V)
        assert r is not None
        assert r["half_swing"] == pytest.approx(MIN_SWING_V)

    def test_a_swing_under_it_is_refused(self, method) -> None:
        assert method(_crossings(), ug1_bias=BIAS_V, half_swing=JUST_UNDER) is None

    def test_no_swing_is_the_widest_the_crossings_hold(self, method) -> None:
        r = method(_crossings(), ug1_bias=BIAS_V, half_swing=0.0)
        assert r is not None
        assert r["half_swing"] == pytest.approx(_WIDEST_V)


@pytest.mark.parametrize("method", [compute_distortion, compute_distortion_chebyshev],
                         ids=[HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
@pytest.mark.parametrize("past_v, cut", [(0.05, False), (0.2, True)])
def test_hundredths_past_the_last_level_are_held_by_it(method, past_v: float, cut: bool) -> None:
    """The levels of a scan stand some hundredths of a volt off what was set:
    a swing up to the last of them was "cut to 4.97 V"."""
    r = method(_crossings(), ug1_bias=BIAS_V, half_swing=_WIDEST_V + past_v)
    assert r["manual_swing_clamped"] is cut
    assert r["half_swing"] == pytest.approx(_WIDEST_V if cut else _WIDEST_V + past_v)


@pytest.mark.parametrize("method", [compute_distortion, compute_distortion_chebyshev],
                         ids=[HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
@pytest.mark.parametrize("swing, asked", [(MIN_SWING_V, MIN_SWING_V), (0.0, None)])
def test_the_swing_asked_is_told(method, swing, asked) -> None:
    """What the panel shows as the swing held against the swing set
    needs the swing set: at the threshold it is one."""
    r = method(_crossings(), ug1_bias=BIAS_V, half_swing=swing)
    assert r["requested_half_swing"] == (None if asked is None else pytest.approx(asked))


class TestTheReasonGiven:

    def test_a_swing_under_the_threshold_is_named(self) -> None:
        assert diagnose_distortion(_crossings(), ug1_bias=BIAS_V,
                                   half_swing=JUST_UNDER) == DIST_ERR_MANUAL_SWING_SMALL

    @pytest.mark.parametrize("swing", [0.0, MIN_SWING_V])
    def test_no_reason_where_the_swing_is_read(self, swing) -> None:
        # every check of the inputs passes: what is left is the method's
        assert diagnose_distortion(_crossings(), ug1_bias=BIAS_V,
                                   half_swing=swing) == DIST_ERR_UNKNOWN

    def test_the_pair_names_it_too(self) -> None:
        points = make_triode_points()
        line = PushPullLoadLine(ub=UB_V, ra_aa=8.0)
        assert pp_distortion(points, line, BIAS_V, half_swing=JUST_UNDER) is None
        assert diagnose_pp_distortion(points, line, BIAS_V,
                                      half_swing=JUST_UNDER) == DIST_ERR_MANUAL_SWING_SMALL


def _a_tube_on_fine_levels() -> List[Dict]:
    """A triode (3/2 law) measured on levels close enough for the pair's
    Chebyshev to read a swing of the threshold."""
    points = []
    for ug1 in np.arange(-9.0, -5.0 + 1e-9, _PAIR_LEVEL_STEP_V):
        for ua in np.arange(50.0, 400.0 + 1e-9, 10.0):
            x = ug1 + ua / _PAIR_MU
            points.append({"ug1": round(float(ug1), 3), "ua": float(ua),
                           "ia": _PAIR_K_MA * x ** 1.5 if x > 0 else 0.0})
    return points


class TestThePairOnItsCurves:

    @pytest.mark.parametrize("swing, read", [(MIN_SWING_V, MIN_SWING_V),
                                             (0.0, None)])
    def test_its_chebyshev_reads_the_swing_set(self, swing, read) -> None:
        r = compute_distortion_chebyshev_pp(
            _a_tube_on_fine_levels(), PushPullLoadLine(UB_V, ra_aa=8.0),
            BIAS_V, half_swing=swing)
        assert r is not None
        assert r["requested_half_swing"] == (
            None if read is None else pytest.approx(read))
        if read is not None:
            assert r["half_swing"] == pytest.approx(read)
        else:
            # unset: the widest the levels hold, far over the threshold
            assert r["half_swing"] > 10 * MIN_SWING_V


class TestTheEngine:
    """The panel's swing reaches the methods as set."""

    @staticmethod
    def _analysed(**more):
        engine = AmplifierEngine()
        engine.set_data(make_triode_points(series_id=1))
        return engine.analyze(AmpParams(ub=UB_V, ra=RA_KOHM, ug1_bias=BIAS_V,
                                        series_id=1, **more))

    def test_a_single_ended_stage_refuses_a_swing_too_small(self) -> None:
        sr = self._analysed(half_swing=JUST_UNDER).per_source[SOURCE_MEASUREMENTS]
        assert sr.dist is None
        assert sr.dist_error == DIST_ERR_MANUAL_SWING_SMALL
        # ... and the load sweep beside it draws no other swing: it stood
        # there at 1.5 V
        assert sr.sweep_ra == []

    def test_the_methods_get_the_swing_set_at_the_threshold(self, monkeypatch) -> None:
        """At the threshold the swing goes to the methods as set (whether
        the levels of the data are close enough to read it is theirs to
        say)."""
        calls = calls_of(monkeypatch, amp_figures, "single_ended_figures")
        self._analysed(half_swing=MIN_SWING_V)
        assert {call["half_swing"] for call in calls} == {MIN_SWING_V}

    def test_a_pair_refuses_a_swing_too_small(self) -> None:
        r = self._analysed(half_swing=JUST_UNDER, circuit=CIRCUIT_PP, pp_raa=8.0)
        assert r.pp_dist is None
        assert r.pp_dist_error == DIST_ERR_MANUAL_SWING_SMALL

    @pytest.mark.parametrize("swing, asked", [(None, None), (0.0, None),
                                              (JUST_UNDER, JUST_UNDER),
                                              (MIN_SWING_V, MIN_SWING_V)])
    def test_the_swing_asked_for(self, swing, asked) -> None:
        assert AmpParams(half_swing=swing).asked_half_swing == asked
