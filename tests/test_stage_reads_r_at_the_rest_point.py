"""The internal resistance of a stage on measured curves is the slope of
the curves AT its rest point: the slope of each level around the rest
grid voltage at the rest anode voltage, carried to the rest grid voltage
— the reading the S/R/K of a scan takes, one function for both.

A straight line through the readings within 50 V of the rest point gives
the slope of the stretch they cover: on a triode it moved with the way
the scan spread its readings (a 6N6P rest point read R from a tenth low
to a third high). The median slope of the three nearest curves is that
of another grid voltage for a rest point between two levels (a pentode:
a fourth high). The tubes here are closed forms — a three-halves-power
triode, the same law for a pentode with its screen tied to its anode, a
pentode on its own screen supply with a plateau and a knee — so the
figures are checked against the derivatives of the law the readings come
from.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest

import lm19.amp_engine as amp_engine
import lm19.amp_summaries as amp_summaries
import lm19.amplifier.stage_params as stage_params
import lm19.amplifier.sweeps as sweeps
from lm19.amp_engine import AmpParams, AmplifierEngine
from lm19.amplifier import (
    compute_stage_params,
    find_intersections,
    sweep_ra,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    SLOPE_NEAR_ZERO,
)
from lm19.amplifier.distortion import anode_curves_bend
from lm19.amplifier.loadlines import TransformerLoadLine
from lm19.amplifier.stage_params import (
    KEY_GM_ONE_SIDED,
    KEY_RA_UNRESOLVED,
    _numerical_gm_ra,
    slopes_at_zone_centre,
)
from lm19.analysis import Zone
from lm19.constants import (
    MAX_RA_KOHM,
    MIN_VALID_UG2_V,
    MODEL_TYPE_REEFMAN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.plotting.grids import RUN_MODE_KEY
from lm19.reefman import load_reefman_model

# ── module local constants ──
KNEE_UB, KNEE_RA = 291.0, 10.1       # the load that takes an EL84 at -6.55 V under its knee
KNEE_SCREEN_V, KNEE_BIAS = 250.0, -6.55
# Ia = K (Ug1 + Ua/mu)^1.5, sized like a 6N6P section
TRIODE_K = 3.0            # mA/V^1.5
TRIODE_MU = 20.0
# the same law for an EL84-sized pentode with its screen on its anode
TIED_K = 4.0
TIED_MU = 19.0
# a pentode on its own screen supply: the law of the grid and the screen,
# a plateau rising by Ua/Va and bent by an arctangent knee (Koren's form)
PENTODE_K = 2.0
PENTODE_MU_G2 = 20.0
PENTODE_VA_V = 1200.0
PENTODE_KNEE_V = 30.0
PENTODE_UG2_V = 250.0
OTHER_SCREEN_V = 200.0

ANODE_STEP_V = 25.0       # an even scan grid
FINE_STEP_V = 10.0        # a 10 V grid
FINE_START_V = 20.0
SHORT_STEPS_V = (4.0, 8.0, 12.0, 16.0)   # past the point, as near a limit
REFINED_V = (12.5, 37.5, 62.5)           # midpoints below the point
LAYOUTS = ("even", "fine", "short_steps", "refined")
DERIVATIVE_STEP_V = 1e-4
# crossings of a load line a volt of drive on each side of the rest point
CROSSING_DRIVE_V = 1.0
CROSSING_ANODE_V = 10.0

# the window of the former reading
LINE_WINDOW_V = 50.0
S_REL = 0.005             # noise-free readings: gm at the point within
R_REL = 0.015             # ... and ra within; that of a pentode, whose curves are
R_OF_A_PENTODE_REL = 0.03     # of one shape only nearly, within this
# the former reading, on the same readings, misses by this much on at
# least one layout (curved tubes) ...
LINE_MISS_REL = 0.03
# ... and the slope of a level next to a rest point halfway between two
# levels is off the rest point's by this much at least
NEIGHBOUR_MISS_REL = 0.05

# the stage the engine is asked for
STAGE_RA_KOHM = 5.0
STAGE_RA_DC_KOHM = 0.05
STAGE_SWING_V = 1.0
STAGE_GAIN_REL = 0.02
# a load the pentode's crossings stay inside its readings with (its
# levels stand 2 V apart)
SWEEP_RA_KOHM = 1.0
# a slope just above and below the resolution of the current
SLOPE_SHARE_ABOVE = 1.1
SLOPE_SHARE_BELOW = 0.5
FLAT_INTERCEPT_MA = 20.0
FLAT_GRID_SLOPE = 2.0     # mA/V
NEGATIVE_SLOPE = -0.002   # mA/V


def _triode(ua: float, ug1: float) -> float:
    return TRIODE_K * max(ug1 + ua / TRIODE_MU, 0.0) ** 1.5


def _tied(ua: float, ug1: float) -> float:
    return TIED_K * max(ug1 + ua / TIED_MU, 0.0) ** 1.5


def _pentode(ua: float, ug1: float) -> float:
    drive = max(ug1 + PENTODE_UG2_V / PENTODE_MU_G2, 0.0) ** 1.5
    return (PENTODE_K * drive * (1.0 + ua / PENTODE_VA_V)
            * (2.0 / math.pi) * math.atan(ua / PENTODE_KNEE_V))


@dataclass(frozen=True)
class _Tube:
    ia: Callable[[float, float], float]
    levels: Tuple[float, ...]
    top_v: float
    point: Tuple[float, float]
    is_triode: bool = False
    track: bool = False

    def screen(self, ua: float) -> float:
        if self.is_triode:
            return 0.0
        return ua if self.track else PENTODE_UG2_V

    def truth(self, ua: Optional[float] = None,
              ug1: Optional[float] = None) -> Tuple[float, float]:
        ua = self.point[0] if ua is None else ua
        ug1 = self.point[1] if ug1 is None else ug1
        h = DERIVATIVE_STEP_V
        s = (self.ia(ua, ug1 + h) - self.ia(ua, ug1 - h)) / (2 * h)
        r = 2 * h / (self.ia(ua + h, ug1) - self.ia(ua - h, ug1))
        return s, r

    def readings(self, layout: str = "even",
                 levels: Optional[Tuple[float, ...]] = None) -> List[Dict]:
        voltages = _anode_voltages(layout, self.point[0], self.top_v)
        return [{"ua": ua, "ug1": level, "ug2": self.screen(ua),
                 "ia": self.ia(ua, level)}
                for level in (levels or self.levels) for ua in voltages]

    def between(self) -> float:
        """A grid voltage halfway between the level of the point and the
        level above it — away from cut-off, where the curves of the levels
        below stop conducting at the point."""
        step = self.levels[1] - self.levels[0]
        return self.point[1] + 0.5 * step


TUBES = {
    # a rest point where the curves bend inside the window of a straight
    # line: the former reading missed there
    TOPOLOGY_TRIODE: _Tube(_triode, tuple(float(v) for v in range(-7, 1)),
                           250.0, (100.0, -3.0), is_triode=True),
    TOPOLOGY_TRIODE_CONNECTED: _Tube(
        _tied, tuple(float(v) for v in range(-12, 0, 2)), 300.0,
        (200.0, -8.0), track=True),
    TOPOLOGY_PENTODE: _Tube(_pentode,
                            tuple(float(v) for v in range(-12, 0, 2)),
                            300.0, (250.0, -6.0)),
}
CURVED = (TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED)


def _anode_voltages(layout: str, ua_q: float, top_v: float) -> List[float]:
    even = [float(v) for v in np.arange(ANODE_STEP_V, top_v + 1e-9,
                                         ANODE_STEP_V)]
    if layout == "even":
        return even
    if layout == "fine":
        return [float(v) for v in np.arange(FINE_START_V, top_v + 1e-9,
                                             FINE_STEP_V)]
    if layout == "short_steps":
        return sorted(set(even) | {ua_q + d for d in SHORT_STEPS_V})
    if layout == "refined":
        return sorted(set(even) | {ua_q - d for d in REFINED_V})
    raise ValueError(layout)


def _crossings(ua: float, ug1: float) -> List[Dict]:
    """Crossings of a load line on both sides of a rest point at
    ``(ua, ug1)``: read between them, the rest point is that one."""
    return [{"ug1": ug1 - CROSSING_DRIVE_V, "ua": ua + CROSSING_ANODE_V,
             "ia": 1.0},
            {"ug1": ug1 + CROSSING_DRIVE_V, "ua": ua - CROSSING_ANODE_V,
             "ia": 2.0}]


def _ra_at(points: List[Dict], ua: float, ug1: float,
           recorded_mode: Optional[str] = None) -> Dict:
    got = _numerical_gm_ra(points, _crossings(ua, ug1), ug1, recorded_mode)
    assert got is not None
    return got


def _line_through_the_window(points: List[Dict], ua: float,
                             grid: float) -> float:
    """The former reading: a straight line through the readings within
    LINE_WINDOW_V of the point, the median slope of the three nearest
    curves, R its inverse."""
    levels = sorted({p["ug1"] for p in points}, key=lambda u: abs(u - grid))
    slopes = []
    for level in levels[:3]:
        near = [p for p in points if p["ug1"] == level
                and abs(p["ua"] - ua) <= LINE_WINDOW_V]
        slopes.append(np.polyfit([p["ua"] for p in near],
                                 [p["ia"] for p in near], 1)[0])
    return 1.0 / float(np.median(slopes))


class TestTheSpreadOfTheReadingsDoesNotMoveR:

    @pytest.mark.parametrize("layout", LAYOUTS)
    @pytest.mark.parametrize("kind", sorted(TUBES))
    def test_ra_is_the_slope_at_the_rest_point(self, kind: str,
                                               layout: str) -> None:
        tube = TUBES[kind]
        got = _ra_at(tube.readings(layout), *tube.point)
        s, r = tube.truth()
        assert got["ra"] == pytest.approx(r, rel=R_OF_A_PENTODE_REL if kind == TOPOLOGY_PENTODE else R_REL)
        assert got["gm"] == pytest.approx(s, rel=S_REL)
        assert got["mu"] == pytest.approx(got["gm"] * got["ra"])
        assert not got[KEY_RA_UNRESOLVED]
        assert not got[KEY_GM_ONE_SIDED]

    @pytest.mark.parametrize("kind", CURVED)
    def test_a_line_through_the_window_would_miss(self, kind: str) -> None:
        """The scenes tell the two readings apart: on the same readings
        the former one misses on at least one layout."""
        tube = TUBES[kind]
        _, r = tube.truth()
        misses = [abs(_line_through_the_window(
            tube.readings(layout), *tube.point) / r - 1.0)
            for layout in LAYOUTS]
        assert max(misses) > LINE_MISS_REL


class TestARestPointBetweenLevels:

    @pytest.mark.parametrize("layout", LAYOUTS)
    @pytest.mark.parametrize("kind", sorted(TUBES))
    def test_it_is_read_between_them(self, kind: str, layout: str) -> None:
        tube = TUBES[kind]
        ua, _ = tube.point
        between = tube.between()
        assert between not in tube.levels
        got = _ra_at(tube.readings(layout), ua, between)
        _, r = tube.truth(ug1=between)
        assert got["ra"] == pytest.approx(r, rel=R_OF_A_PENTODE_REL if kind == TOPOLOGY_PENTODE else R_REL)
        assert not got[KEY_GM_ONE_SIDED]

    @pytest.mark.parametrize("kind", sorted(TUBES))
    def test_a_neighbouring_level_reads_another_ra(self, kind: str) -> None:
        """The levels next to such a point read an ra of their own: either
        of them taken for the point's misses it."""
        tube = TUBES[kind]
        ua, level = tube.point
        between = tube.between()
        _, r = tube.truth(ug1=between)
        for neighbour in (level, 2.0 * between - level):
            assert neighbour in tube.levels
            _, r_level = tube.truth(ug1=neighbour)
            assert abs(r_level / r - 1.0) > NEIGHBOUR_MISS_REL


class TestTheShapeOfTheCurves:

    @pytest.mark.parametrize("kind, bends", [
        (TOPOLOGY_TRIODE, True), (TOPOLOGY_TRIODE_CONNECTED, True),
        (TOPOLOGY_PENTODE, False)])
    def test_the_readings_tell_it(self, kind: str, bends: bool) -> None:
        assert anode_curves_bend(TUBES[kind].readings()) is bends

    def test_several_screen_levels_are_a_screen_of_its_own(self) -> None:
        tube = TUBES[TOPOLOGY_PENTODE]
        both = tube.readings() + [dict(p, ug2=OTHER_SCREEN_V)
                                  for p in tube.readings()]
        assert anode_curves_bend(both) is False

    @pytest.mark.parametrize("mode, bends", [
        (TOPOLOGY_TRIODE, True), (TOPOLOGY_TRIODE_CONNECTED, True),
        (TOPOLOGY_PENTODE, False)])
    def test_the_record_comes_before_the_readings(self, mode: str,
                                                  bends: bool) -> None:
        """Readings of the other kind: the record decides, handed in or
        carried by the points."""
        other = TUBES[TOPOLOGY_TRIODE if not bends else TOPOLOGY_PENTODE]
        points = other.readings()
        assert anode_curves_bend(points) is not bends
        assert anode_curves_bend(points, mode) is bends
        assert anode_curves_bend(
            [dict(p, **{RUN_MODE_KEY: mode}) for p in points]) is bends

    def test_a_screen_channel_reading_an_offset_is_no_screen_by_record(
            self) -> None:
        """A triode scan whose screen channel reads a few volts at every
        point: by the readings a screen at a level of its own, by the
        record of the run a triode."""
        offset = MIN_VALID_UG2_V + 1.0
        points = [dict(p, ug2=offset)
                  for p in TUBES[TOPOLOGY_TRIODE].readings()]
        assert anode_curves_bend(points) is False
        assert anode_curves_bend(points, TOPOLOGY_TRIODE) is True

    @pytest.mark.parametrize("kind, recorded, curved", [
        (TOPOLOGY_TRIODE, None, True),
        (TOPOLOGY_TRIODE_CONNECTED, None, True),
        (TOPOLOGY_PENTODE, None, False),
        (TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED, True),
        (TOPOLOGY_TRIODE, TOPOLOGY_PENTODE, False)])
    def test_the_anode_slope_is_read_with_that_shape(
            self, kind: str, recorded: Optional[str], curved: bool,
            monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[str] = []
        for name in ("by_one_law", "by_one_shape"):
            real = getattr(stage_params, name)
            monkeypatch.setattr(stage_params, name, lambda *a, _name=name, _real=real, **k: (
                asked.append(_name), _real(*a, **k))[1])
        tube = TUBES[kind]
        _numerical_gm_ra(tube.readings(), _crossings(*tube.point),
                         tube.point[1], recorded)
        assert asked == ["by_one_law" if curved else "by_one_shape"]

    def test_a_triode_read_straight_misses(self) -> None:
        """The shape matters: the triode's curves read with straight lines
        miss its ra on at least one layout."""
        tube = TUBES[TOPOLOGY_TRIODE]
        _, r = tube.truth()
        misses = [abs(_ra_at(tube.readings(layout), *tube.point,
                             recorded_mode=TOPOLOGY_PENTODE)["ra"] / r - 1.0)
                  for layout in LAYOUTS]
        assert max(misses) > LINE_MISS_REL


def _flat_pentode(slope: float) -> List[Dict]:
    """A pentode on its own screen supply whose current rises along the
    anode by ``slope`` (mA/V) at the point of the tests, 250 V and -5 V, and
    in proportion to its current at every other level."""
    at_the_point = FLAT_INTERCEPT_MA - 5.0 * FLAT_GRID_SLOPE
    return [{"ua": float(ua), "ug1": float(g), "ug2": PENTODE_UG2_V,
             "ia": (FLAT_INTERCEPT_MA + FLAT_GRID_SLOPE * g) * (1.0 + slope * (ua - 250.0) / at_the_point)}
            for g in range(-8, 0, 2) for ua in range(100, 401, 25)]


class TestWhatTheCurrentsCannotResolve:

    def test_a_slope_above_the_resolution_is_read(self) -> None:
        slope = SLOPE_NEAR_ZERO * SLOPE_SHARE_ABOVE
        got = _ra_at(_flat_pentode(slope), 250.0, -5.0)
        assert got["ra"] == pytest.approx(1.0 / slope, rel=1e-6)
        assert not got[KEY_RA_UNRESOLVED]

    def test_a_slope_below_it_is_the_limit_and_said(self) -> None:
        got = _ra_at(_flat_pentode(SLOPE_NEAR_ZERO * SLOPE_SHARE_BELOW),
                     250.0, -5.0)
        assert got["ra"] == MAX_RA_KOHM
        assert got[KEY_RA_UNRESOLVED]

    def test_a_negative_slope_is_the_limit_and_logged(
            self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger=stage_params.__name__):
            got = _ra_at(_flat_pentode(NEGATIVE_SLOPE), 250.0, -5.0)
        assert got["ra"] == MAX_RA_KOHM
        assert got[KEY_RA_UNRESOLVED]
        assert any("negative" in r.getMessage() for r in caplog.records)


class TestLevelsOnOneSide:

    def test_a_rest_point_past_the_levels_is_read_and_flagged(self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        ua, _ = tube.point
        got = _ra_at(tube.readings(), ua, max(tube.levels) + 0.5)
        assert got[KEY_GM_ONE_SIDED]

    def test_short_curves_on_one_side_are_read_with_the_others(self) -> None:
        """The levels above a point between two levels reach its anode
        voltage with two readings each — a current between them, no slope
        along the anode of their own. Taken together the curves of a triode
        give it: it hangs on one voltage, of the grid and the anode alike."""
        tube = TUBES[TOPOLOGY_TRIODE]
        ua, level = tube.point
        between = tube.between()
        below = [p for p in tube.readings() if p["ug1"] <= level]
        above = [{"ua": u, "ug1": g, "ug2": 0.0, "ia": tube.ia(u, g)}
                 for g in tube.levels if g > level
                 for u in (ua - CROSSING_ANODE_V, ua + CROSSING_ANODE_V)]
        got = _ra_at(below + above, ua, between)
        _, r = tube.truth(ua, between)
        assert not got[KEY_GM_ONE_SIDED] and got["ra"] == pytest.approx(r, rel=0.03)
        full = _ra_at(tube.readings(), ua, between)
        assert not full[KEY_GM_ONE_SIDED]

    @staticmethod
    def _cut_short(levels: Tuple[float, ...], hot: float, short_v: float) -> List[Dict]:
        """A scan every 5 V whose curve at ``hot`` ended ``short_v`` before the
        point of the triode, by the power of its anode, and the next one a
        step before that."""
        tube = TUBES[TOPOLOGY_TRIODE]
        ua, _level = tube.point
        return [{"ua": 5.0 * n, "ug1": level, "ug2": 0.0, "ia": tube.ia(5.0 * n, level)}
                for level in levels for n in range(int(tube.top_v / 5.0) + 1)
                if level < hot or 5.0 * n <= ua - short_v - 5.0 * (level - hot)]

    def test_a_hot_curve_cut_short_goes_on_as_its_neighbour_does(self) -> None:
        """Along the slope of its own end, a straight line, S came out 6 % low."""
        tube = TUBES[TOPOLOGY_TRIODE]
        scan = self._cut_short(tube.levels, -2.0, 10.0)
        s, _r = tube.truth()
        for gm, estimate in self._of_the_stage_and_of_the_zone(scan, tube):
            assert gm == pytest.approx(s, rel=0.015) and not estimate

    def test_with_no_neighbour_to_go_by_it_is_an_estimate(self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        scan = self._cut_short(tuple(level for level in tube.levels if level <= -2.0), -2.0, 10.0)
        s, _r = tube.truth()
        for gm, estimate in self._of_the_stage_and_of_the_zone(scan, tube):
            assert gm == pytest.approx(s, rel=0.1) and estimate

    @staticmethod
    def _of_the_stage_and_of_the_zone(scan: List[Dict], tube: _Tube) -> List[Tuple[float, bool]]:
        """S at the point of the tube, and whether it is an estimate: as the
        amplifier reads it and as S/R/K by the scan does."""
        ua, level = tube.point
        stage = _ra_at(scan, ua, level)
        zone = slopes_at_zone_centre(scan, Zone(ua - 5.0, ua + 5.0, level - 0.5, level + 0.5, is_triode=True))
        return [(stage["gm"], stage[KEY_GM_ONE_SIDED]), (zone.s, zone.one_sided)]

    @pytest.mark.parametrize("mode", [TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED, TOPOLOGY_PENTODE])
    @pytest.mark.parametrize("step", [10.0, 25.0, 50.0])
    def test_a_scan_that_ends_at_the_point(self, mode: str, step: float) -> None:
        """The slope at the end of a curve is that of the stretch before it: R
        a fifth high on a grid of 25 V, half as high again on one of 50. The
        levels above the point tell a triode what its anode would have; a
        pentode on a screen of its own has the shape of its curves, and says
        that it is an estimate."""
        tube = TUBES[mode]
        ua, bias = tube.point
        grid = [ua - step * n for n in range(int(ua // step) + 1)]
        scan = [{"ua": u, "ug1": level, "ug2": tube.screen(u), "ia": tube.ia(u, level)}
                for level in tube.levels for u in sorted(grid)]
        got = _ra_at(scan, ua, bias)
        _, r = tube.truth()
        assert got["ra"] == pytest.approx(r, rel=0.05 if mode != TOPOLOGY_PENTODE else 0.30)
        assert got[KEY_GM_ONE_SIDED] is (mode == TOPOLOGY_PENTODE)

    def test_with_nothing_beyond_the_point_either_way_it_is_an_estimate(self) -> None:
        """The hottest curve of a scan, at its end."""
        tube = TUBES[TOPOLOGY_TRIODE_CONNECTED]
        ua, bias = tube.point[0], -4.0
        scan = [p for p in tube.readings() if p["ua"] <= ua and p["ug1"] <= bias]
        got = _ra_at(scan, ua, bias)
        _, r = tube.truth(ua, bias)
        assert got[KEY_GM_ONE_SIDED] and got["ra"] == pytest.approx(r, rel=0.15)

    def test_curves_too_few_for_a_slope_give_no_figures(self) -> None:
        """Two levels reach the rest point with two readings each: a current
        there, no slope along the anode — no figures, not a guess."""
        tube = TUBES[TOPOLOGY_TRIODE]
        ua, bias = tube.point
        short = [{"ua": u, "ug1": g, "ug2": 0.0, "ia": tube.ia(u, g)}
                 for g in tube.levels if abs(g - bias) <= 0.5 + 0.5 * (tube.levels[1] - tube.levels[0])
                 for u in (ua - CROSSING_ANODE_V, ua + CROSSING_ANODE_V)][:4]
        assert len(short) >= 2
        assert _numerical_gm_ra(short, _crossings(ua, bias), bias) is None


class TestTheRecordReachesTheReading:
    """The stage hands the record of the run to the reading: a triode scan
    whose screen channel reads a few volts is a triode by its record, a
    pentode on a screen of its own by its readings alone."""

    def test_the_stage_reads_the_curves_with_the_shape_of_the_record(
            self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        ua, bias = tube.point
        points = [dict(p, ug2=MIN_VALID_UG2_V + 1.0)
                  for p in tube.readings()]
        line = TransformerLoadLine(ub=ua, ra_dc=STAGE_RA_DC_KOHM,
                                   ra_ac=STAGE_RA_KOHM)
        _, r = tube.truth()
        told = compute_stage_params(_crossings(ua, bias), line,
                                    ug1_bias=bias, points=points,
                                    recorded_mode=TOPOLOGY_TRIODE)
        untold = compute_stage_params(_crossings(ua, bias), line,
                                      ug1_bias=bias, points=points)
        assert told["ra"] == pytest.approx(r, rel=R_REL)
        assert abs(untold["ra"] / r - 1.0) > LINE_MISS_REL


def _engine(points: List[Dict], scan_mode: Optional[str]) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data([dict(p, series_id=0) for p in points],
                    series_labels={}, srk=None, is_triode=False,
                    series_models=None, scan_mode=scan_mode)
    return engine


def _stage(circuit: str = CIRCUIT_SE_XFMR, **kw: float) -> AmpParams:
    tube = TUBES[TOPOLOGY_TRIODE]
    ua, bias = tube.point
    ub = ua + tube.ia(ua, bias) * STAGE_RA_DC_KOHM
    return AmpParams(circuit=circuit, ub=ub, ra=STAGE_RA_KOHM,
                     ra_dc=STAGE_RA_DC_KOHM, pp_raa=2 * STAGE_RA_KOHM,
                     pp_ra_dc=STAGE_RA_DC_KOHM, ug1_bias=bias,
                     half_swing=STAGE_SWING_V, hd_method=HD_METHOD_5POINT,
                     series_id=0, sources=[SOURCE_MEASUREMENTS],
                     pa_max=1000.0, **kw)


class TestTheStageOfTheEngine:

    def test_the_gain_is_that_of_the_rest_point(self) -> None:
        """The layout where the straight line missed most: the stage's
        gain, Zout and the depth of a loop around it follow the slopes of
        the tube at its rest point."""
        tube = TUBES[TOPOLOGY_TRIODE]
        engine = _engine(tube.readings("refined"), TOPOLOGY_TRIODE)
        sr = engine.analyze(_stage()).per_source[SOURCE_MEASUREMENTS]
        s, r = tube.truth()
        load = STAGE_RA_KOHM
        assert sr.stage["method"] == "numerical"
        assert sr.stage["ra"] == pytest.approx(r, rel=R_REL)
        assert sr.stage["gain"] == pytest.approx(
            s * r * load / (r + load), rel=STAGE_GAIN_REL)
        # behind a transformer the load sees the tube alone
        assert sr.stage["zout"] == pytest.approx(r, rel=R_REL)

    def test_the_curves_reach_it_in_the_order_they_were_read(self) -> None:
        """A pentode warms up while a curve is taken, up from the voltage of its
        screen and then down: put in the order of the voltage, its readings do not
        tell that from the slope."""
        tube = TUBES[TOPOLOGY_PENTODE]
        ua, bias = tube.point
        way = [ua + 10.0 * n for n in range(6)] + [ua - 10.0 * n for n in range(1, 21)]
        scan = [{"ua": u, "ug1": level, "ug2": PENTODE_UG2_V, "ia": tube.ia(u, level) * (1.0 + 0.003 * min(turn, 12))}
                for level in tube.levels for turn, u in enumerate(way)]
        params = replace(_stage(), ub=ua + tube.ia(ua, bias) * STAGE_RA_DC_KOHM, ug1_bias=bias, ug2_filter=PENTODE_UG2_V)
        stage = _engine(scan, TOPOLOGY_PENTODE).analyze(params).per_source[SOURCE_MEASUREMENTS].stage
        assert stage["ra"] == pytest.approx(tube.truth()[1], rel=0.08)

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE_XFMR, CIRCUIT_PP])
    @pytest.mark.parametrize("series, scan_mode, expected", [
        (0, TOPOLOGY_TRIODE_CONNECTED, TOPOLOGY_TRIODE_CONNECTED),
        (0, None, None),
        (1, TOPOLOGY_TRIODE_CONNECTED, None)])
    def test_the_stage_gets_the_record_of_the_series(
            self, circuit: str, series: int, scan_mode: Optional[str],
            expected: Optional[str],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The current scan's record is kept by the engine; a stored series
        carries its own in its points."""
        asked: List[Optional[str]] = []
        real = amp_summaries.compute_stage_params

        def spy(*args: object, **kwargs: object) -> Optional[Dict]:
            asked.append(kwargs.get("recorded_mode", "not handed"))
            return real(*args, **kwargs)

        monkeypatch.setattr(amp_summaries, "compute_stage_params", spy)
        tube = TUBES[TOPOLOGY_TRIODE]
        engine = AmplifierEngine()
        engine.set_data([dict(p, series_id=series) for p in tube.readings()],
                        series_labels={}, srk=None, is_triode=False,
                        series_models=None, scan_mode=scan_mode)
        stage = _stage(circuit)
        stage.series_id = series
        engine.analyze(stage)
        assert asked and set(asked) == {expected}

    def test_the_load_sweep_gets_the_record(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[Optional[str]] = []
        real = amp_engine.sweep_ra

        def spy(*args: object, **kwargs: object) -> List[Dict]:
            asked.append(kwargs.get("recorded_mode", "not handed"))
            return real(*args, **kwargs)

        monkeypatch.setattr(amp_engine, "sweep_ra", spy)
        engine = _engine(TUBES[TOPOLOGY_TRIODE].readings(),
                         TOPOLOGY_TRIODE_CONNECTED)
        engine.analyze(_stage())
        assert asked == [TOPOLOGY_TRIODE_CONNECTED]


class TestTheLoadSweepReadsTheStageOfThePanel:

    def _two_screens(self) -> List[Dict]:
        tube = TUBES[TOPOLOGY_PENTODE]
        other = [dict(p, ug2=OTHER_SCREEN_V,
                      ia=0.5 * p["ia"]) for p in tube.readings()]
        return tube.readings() + other

    def test_its_stage_is_read_off_the_screen_level_of_its_crossings(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        handed: List[Tuple[List[Dict], Optional[str]]] = []
        real = sweeps.compute_stage_params

        def spy(*args: object, **kwargs: object) -> Optional[Dict]:
            handed.append((kwargs["points"], kwargs.get("recorded_mode")))
            return real(*args, **kwargs)

        monkeypatch.setattr(sweeps, "compute_stage_params", spy)
        ua, bias = TUBES[TOPOLOGY_PENTODE].point
        sweep_ra(self._two_screens(), ua, ra_min=STAGE_RA_KOHM,
                 ra_max=STAGE_RA_KOHM, ug1_bias=bias,
                 ug2_filter=PENTODE_UG2_V, steps=1,
                 recorded_mode=TOPOLOGY_PENTODE)
        assert handed
        for points, mode in handed:
            assert points and {p["ug2"] for p in points} == {PENTODE_UG2_V}
            assert mode == TOPOLOGY_PENTODE

    def test_a_row_reads_the_gain_the_panel_reads(self) -> None:
        """At the load of the panel the row of the sweep is the stage of
        the panel; the curves of both screen levels mixed read another."""
        points = self._two_screens()
        ua, bias = TUBES[TOPOLOGY_PENTODE].point
        line = TransformerLoadLine(ub=ua, ra_dc=STAGE_RA_DC_KOHM,
                                   ra_ac=SWEEP_RA_KOHM)
        rows = sweep_ra(points, ua, ra_min=SWEEP_RA_KOHM,
                        ra_max=SWEEP_RA_KOHM, ug1_bias=bias,
                        ug2_filter=PENTODE_UG2_V, steps=1,
                        transformer=True, ra_dc=STAGE_RA_DC_KOHM)
        assert len(rows) == 1
        crossings = find_intersections(points, line,
                                       ug2_filter=PENTODE_UG2_V,
                                       ug1_bias=bias)
        sliced = [p for p in points if p["ug2"] == PENTODE_UG2_V]
        panel = compute_stage_params(crossings, line, ug1_bias=bias,
                                     points=sliced)
        mixed = compute_stage_params(crossings, line, ug1_bias=bias,
                                     points=points)
        assert rows[0]["gain"] == pytest.approx(panel["gain"], rel=1e-9)
        assert abs(mixed["gain"] / panel["gain"] - 1.0) > STAGE_GAIN_REL


class TestTheGainOfAStageOnAModel:
    """Taken at the anode voltage between two levels of the scan, the gain was
    that of a point beside the rest point: under the knee of a pentode, of
    another stage."""

    @staticmethod
    def _anode_at(model: object, grid: float, load: float = KNEE_RA) -> float:
        """The line of the load met by the curve of this grid voltage."""
        low, high = 0.0, KNEE_UB
        for _ in range(60):
            middle = (low + high) / 2.0
            drawn = load * float(model.ia(middle, grid, KNEE_SCREEN_V))
            low, high = (middle, high) if middle + drawn < KNEE_UB else (low, middle)
        return (low + high) / 2.0

    @pytest.fixture(scope="class")
    def stage(self) -> Dict:
        model = load_reefman_model("EL84")
        scan = [{"ua": ua, "ug1": ug1, "ug2": KNEE_SCREEN_V, "ia": float(model.ia(ua, ug1, KNEE_SCREEN_V)),
                 "ig2": float(model.ig2(ua, ug1, KNEE_SCREEN_V)), "series_id": 0}
                for ug1 in np.arange(-12.0, 0.0, 1.0) for ua in np.arange(0.0, 301.0, 15.0)]
        engine = AmplifierEngine()
        engine.set_data(scan, series_labels={0: "scan", 1: "model"}, is_triode=False, series_models={1: model},
                        series_model_parents={1: 0}, scan_mode=TOPOLOGY_PENTODE)
        found = engine.analyze(AmpParams(
            circuit=CIRCUIT_SE, ub=KNEE_UB, ra=KNEE_RA, ug1_bias=KNEE_BIAS, half_swing=1.0,
            ug2_filter=KNEE_SCREEN_V, sources=[MODEL_TYPE_REEFMAN])).per_source[MODEL_TYPE_REEFMAN]
        return {"found": found, "model": model}

    def _by_hand(self, model: object, load: float) -> float:
        return (self._anode_at(model, KNEE_BIAS - 0.02, load) - self._anode_at(model, KNEE_BIAS + 0.02, load)) / 0.04

    def test_is_that_of_its_rest_point(self, stage: Dict) -> None:
        assert stage["found"].stage["gain"] == pytest.approx(self._by_hand(stage["model"], KNEE_RA), rel=0.01)

    def test_and_so_is_that_of_each_load_of_the_sweep(self, stage: Dict) -> None:
        rows = stage["found"].sweep_ra
        nearest = min(rows, key=lambda row: abs(row["ra"] - KNEE_RA))
        assert nearest["ra"] == pytest.approx(KNEE_RA, rel=0.05)
        assert nearest["gain"] == pytest.approx(self._by_hand(stage["model"], nearest["ra"]), rel=0.01)

    def test_between_two_levels_it_is_another(self) -> None:
        """The control: the point of this scene is one the levels miss."""
        crossings = [{"ug1": g, "ua": self._anode_at(load_reefman_model("EL84"), g), "ia": 1.0} for g in (-7.0, -6.0)]
        between = float(np.interp(KNEE_BIAS, [p["ug1"] for p in crossings], [p["ua"] for p in crossings]))
        assert abs(between - self._anode_at(load_reefman_model("EL84"), KNEE_BIAS)) > 0.5
