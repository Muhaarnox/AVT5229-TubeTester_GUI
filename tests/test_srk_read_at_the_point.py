"""S/R/K computed from a scan are the slopes of its curves at the centre
of the zone, whatever way the scan spread its readings.

A regression over the readings inside the zone gives the slope of
wherever they stand: one tube read S 6.54 to 6.93 and R 1.84 to 2.02 on
an even grid, with the short steps under the dissipation limit, refined
and on a 10 V grid. The tubes here are closed forms — a three-halves-power
triode, the same law for a pentode with its screen tied to the anode, and
a pentode on its own screen supply with a plateau and a knee — so the
figures are checked against the derivatives of the very law the readings
come from.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest


import app.srk_widget as srk_widget
import lm19.amplifier.stage_params as stage_params
from app.srk_widget import SrkController
from i18n_setup import t
from lm19.amplifier import SlopesAtPoint, slopes_at_zone_centre, uncertainty_at_zone_centre
from lm19.amplifier.constants import Q_WINDOW_UA_V
from lm19.amplifier.curve_slopes import by_one_shape
from lm19.amplifier.stage_params import SCAN_LEVEL_REACH_V
from lm19.label_formats import PARTS_SEPARATOR
from lm19.analysis import (
    SRK_UNCERTAINTY_KEYS,
    Zone,
    noise_of_a_current,
    on_zone_screen,
    zone_centre,
)
from lm19.constants import (
    SRK_APPROXIMATE,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    UG2_ZONE_TOLERANCE,
)
from lm19.config import find_lamp, load_lamps
from lm19.simulator.tube import SpecimenSpec, VirtualTube
from tests._real_data import real_points

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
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
# a fixed screen no reading of the even grid stands within the zone's
# screen tolerance of
FIXED_SCREEN_V = 262.0

ANODE_STEP_V = 25.0       # an even scan grid
FINE_STEP_V = 10.0        # a 10 V grid
FINE_START_V = 20.0
SHORT_STEPS_V = (4.0, 8.0, 12.0, 16.0)   # past the point, as near a limit
REFINED_V = (12.5, 37.5, 62.5)           # midpoints below the point
LAYOUTS = ("even", "fine", "short_steps", "refined")

ZONE_HALF_UA_V = 10.0
ZONE_HALF_UG1_V = 1.0
DERIVATIVE_STEP_V = 1e-4

S_REL = 0.005             # noise-free readings: S at the point within
R_REL = 0.015             # ... and R within; that of a pentode, whose curves are
R_OF_A_PENTODE_REL = 0.03     # of one shape only nearly, within this
# how far apart R comes out of the ways a scan spreads its readings
LAYOUTS_APART_REL = 0.015
# a regression over the zone, on the same readings, misses by this much
# on at least one of the layouts
REGRESSION_MISS_REL = 0.03
INSIDE_REACH_SHARE = 0.5
BEYOND_REACH_SHARE = 1.5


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

    def zone(self, ua: Optional[float] = None,
             ug1: Optional[float] = None) -> Dict:
        ua = self.point[0] if ua is None else ua
        ug1 = self.point[1] if ug1 is None else ug1
        return {"ua_min": ua - ZONE_HALF_UA_V, "ua_max": ua + ZONE_HALF_UA_V,
                "ug1_min": ug1 - ZONE_HALF_UG1_V,
                "ug1_max": ug1 + ZONE_HALF_UG1_V,
                "ug2": 0.0 if self.is_triode or self.track else PENTODE_UG2_V,
                "ug2_track_ua": self.track, "ug2_offset": 0.0}

    def zone_object(self, **at: float) -> Zone:
        z = self.zone(**at)
        return Zone(ua_min=z["ua_min"], ua_max=z["ua_max"],
                    ug1_min=z["ug1_min"], ug1_max=z["ug1_max"], ug2=z["ug2"],
                    is_triode=self.is_triode, ug2_track_ua=self.track,
                    ug2_offset=z["ug2_offset"])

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


TUBES = {
    TOPOLOGY_TRIODE: _Tube(_triode, tuple(float(v) for v in range(-7, 1)),
                           250.0, (150.0, -3.0), is_triode=True),
    TOPOLOGY_TRIODE_CONNECTED: _Tube(
        _tied, tuple(float(v) for v in range(-12, 0, 2)), 300.0,
        (200.0, -8.0), track=True),
    TOPOLOGY_PENTODE: _Tube(_pentode,
                            tuple(float(v) for v in range(-12, 0, 2)),
                            300.0, (250.0, -6.0)),
}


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


def _from_the_line(points: List[Dict], zone: Dict,
                   is_triode: bool) -> Tuple[str, Dict]:
    """The S/R/K line and the S/R/K of the record the scan path gives."""
    controller = SrkController()
    labels: List[str] = []
    saved: List[Dict] = []
    controller.label_changed.connect(labels.append)
    controller.measurement_ready.connect(
        lambda measurement, _points: saved.append(measurement))
    controller.compute_from_scan(points, zone, {"tube_type": "any"},
                                 is_triode=is_triode)
    return labels[-1], saved[-1]["srk"]


class TestTheSpreadOfTheReadingsDoesNotMoveTheFigures:

    @pytest.mark.parametrize("layout", LAYOUTS)
    @pytest.mark.parametrize("kind", sorted(TUBES))
    def test_the_line_carries_the_slopes_at_the_centre(
            self, kind: str, layout: str) -> None:
        tube = TUBES[kind]
        _, srk = _from_the_line(tube.readings(layout), tube.zone(),
                                tube.is_triode)
        s, r = tube.truth()
        assert srk["s"] == pytest.approx(s, rel=S_REL)
        assert srk["r"] == pytest.approx(r, rel=R_OF_A_PENTODE_REL if kind == TOPOLOGY_PENTODE else R_REL)
        assert srk["k"] == pytest.approx(srk["s"] * srk["r"])

    @pytest.mark.parametrize("kind", sorted(TUBES))
    def test_they_are_the_same_figures(self, kind: str) -> None:
        read = [slopes_at_zone_centre(TUBES[kind].readings(layout), TUBES[kind].zone_object()) for layout in LAYOUTS]
        for figures in ([one.s for one in read], [one.r for one in read]):
            assert max(figures) / min(figures) - 1.0 < LAYOUTS_APART_REL

    @pytest.mark.parametrize("kind", sorted(TUBES))
    def test_a_regression_over_the_zone_would_miss(self, kind: str) -> None:
        """The scenes tell the two ways apart: on the same readings a
        regression over the zone misses on at least one layout."""
        tube = TUBES[kind]
        s, r = tube.truth()
        misses = []
        zone = tube.zone_object()
        for layout in LAYOUTS:
            inside = [p for p in tube.readings(layout)
                      if zone.ua_min <= p["ua"] <= zone.ua_max
                      and zone.ug1_min <= p["ug1"] <= zone.ug1_max]
            (_, s_zone, slope), *_ = np.linalg.lstsq(
                [[1.0, p["ug1"], p["ua"]] for p in inside],
                [p["ia"] for p in inside], rcond=None)
            misses.append(max(abs(s_zone / s - 1.0), abs(1.0 / slope / r - 1.0)))
        assert max(misses) > REGRESSION_MISS_REL


class TestAPointBetweenLevels:

    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_it_is_read_between_them(self, layout: str) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        ua, ug1 = tube.point[0], tube.point[1] + 0.5
        slopes = slopes_at_zone_centre(tube.readings(layout),
                                       tube.zone_object(ug1=ug1))
        s, r = tube.truth(ug1=ug1)
        assert slopes.s == pytest.approx(s, rel=S_REL)
        assert slopes.r == pytest.approx(r, rel=R_REL)
        assert slopes.one_sided is False

    def test_the_anode_slopes_are_carried_to_its_grid_voltage(self) -> None:
        """Not the slope of the nearest level: the anode slope changes
        from level to level by a share the half-step makes visible."""
        tube = TUBES[TOPOLOGY_TRIODE]
        ug1 = tube.point[1] + 0.5
        slopes = slopes_at_zone_centre(tube.readings(),
                                       tube.zone_object(ug1=ug1))
        _, r_nearest = tube.truth(ug1=tube.point[1])
        _, r = tube.truth(ug1=ug1)
        assert abs(r_nearest / r - 1.0) > 0.04
        assert slopes.r == pytest.approx(r, rel=0.01)


class TestWhereTheLevelsEnd:

    LEVELS = tuple(float(v) for v in range(-7, 0))

    def _at(self, ug1: float) -> SlopesAtPoint:
        """A zone of no width along the grid: its centre is ``ug1`` to
        the last bit, so the reach is pinned at its very end."""
        tube = TUBES[TOPOLOGY_TRIODE]
        ua = tube.point[0]
        zone = Zone(ua_min=ua - ZONE_HALF_UA_V, ua_max=ua + ZONE_HALF_UA_V,
                    ug1_min=ug1, ug1_max=ug1, is_triode=True)
        return slopes_at_zone_centre(tube.readings(levels=self.LEVELS), zone)

    @pytest.mark.parametrize("edge, outward", [(-7.0, -1.0), (-1.0, 1.0)])
    def test_a_centre_on_the_outermost_level_is_read_from_one_side(
            self, edge: float, outward: float) -> None:
        slopes = self._at(edge)
        assert slopes.s is not None and slopes.s > 0.0
        assert slopes.r is not None and slopes.r > 0.0
        assert slopes.one_sided is True

    @pytest.mark.parametrize("edge, outward", [(-7.0, -1.0), (-1.0, 1.0)])
    def test_within_the_reach_of_the_outermost_level_it_is_read(
            self, edge: float, outward: float) -> None:
        for share in (INSIDE_REACH_SHARE, 1.0):
            slopes = self._at(edge + outward * share * SCAN_LEVEL_REACH_V)
            assert slopes.s is not None
            assert slopes.r is not None
            assert slopes.one_sided is True

    @pytest.mark.parametrize("edge, outward", [(-7.0, -1.0), (-1.0, 1.0)])
    def test_beyond_it_nothing_is_read(self, edge: float,
                                       outward: float) -> None:
        slopes = self._at(edge + outward * BEYOND_REACH_SHARE
                          * SCAN_LEVEL_REACH_V)
        assert (slopes.s, slopes.r) == (None, None)

    def test_a_centre_past_the_end_of_every_curve_is_not_read(self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        slopes = slopes_at_zone_centre(
            tube.readings(),
            tube.zone_object(ua=tube.top_v + Q_WINDOW_UA_V + ANODE_STEP_V))
        assert (slopes.s, slopes.r) == (None, None)


class TestTheScreenOfTheZone:

    def test_a_pentode_is_read_at_the_screen_voltage_of_the_zone(self) -> None:
        tube = TUBES[TOPOLOGY_PENTODE]
        own = tube.readings()
        other = [dict(p, ug2=OTHER_SCREEN_V, ia=0.5 * p["ia"]) for p in own]
        alone = slopes_at_zone_centre(own, tube.zone_object())
        mixed = slopes_at_zone_centre(other + own, tube.zone_object())
        assert (mixed.s, mixed.r) == (alone.s, alone.r)

    def test_a_tied_screen_is_read_on_its_anode(self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE_CONNECTED]
        own = tube.readings()
        fixed = [dict(p, ug2=FIXED_SCREEN_V, ia=0.5 * p["ia"]) for p in own]
        assert all(abs(p["ug2"] - p["ua"]) > UG2_ZONE_TOLERANCE
                   for p in fixed)
        alone = slopes_at_zone_centre(own, tube.zone_object())
        mixed = slopes_at_zone_centre(fixed + own, tube.zone_object())
        assert (mixed.s, mixed.r) == (alone.s, alone.r)

    def test_which_points_stand_on_the_screen_of_the_zone(self) -> None:
        pentode = TUBES[TOPOLOGY_PENTODE].zone_object()
        tied = TUBES[TOPOLOGY_TRIODE_CONNECTED].zone_object()
        triode = TUBES[TOPOLOGY_TRIODE].zone_object()
        at_screen = {"ua": 120.0, "ug1": -4.0, "ug2": PENTODE_UG2_V}
        on_anode = {"ua": 120.0, "ug1": -4.0, "ug2": 120.0}
        assert on_zone_screen(at_screen, pentode)
        assert not on_zone_screen(on_anode, pentode)
        assert on_zone_screen(on_anode, tied)
        assert not on_zone_screen(at_screen, tied)
        assert on_zone_screen(at_screen, triode)
        assert on_zone_screen(on_anode, triode)

    def test_the_centre_of_the_zone(self) -> None:
        zone = Zone(ua_min=90.0, ua_max=130.0, ug1_min=-7.0, ug1_max=-4.0)
        assert zone_centre(zone) == (110.0, -5.5)


class TestAScanOfARealTube:

    def test_an_el84_reads_as_its_sheet(self) -> None:
        """At 250/250 V and -7.1 V, between the levels it was scanned at:
        11 mA/V and 38 kOhm on the sheet."""
        slopes = slopes_at_zone_centre(
            real_points("pentode_EL84_ER_L1_real.json"),
            Zone(ua_min=240.0, ua_max=260.0, ug1_min=-7.3, ug1_max=-6.9,
                 ug2=250.0))
        assert 10.0 < slopes.s < 13.0
        assert 25.0 < slopes.r < 45.0


def _scan_of(tube: _Tube, noise: np.random.Generator, times: float = 1.0) -> List[Dict]:
    """A scan as the program takes it and the tester reads it: a curve of a pentode
    from the voltage of its screen up, then from there down; every voltage to a
    step, the current with its noise - so many ``times`` of it."""
    volts = _anode_voltages("fine", tube.point[0], tube.top_v)
    if not (tube.is_triode or tube.track):
        volts = [ua for ua in volts if ua >= PENTODE_UG2_V] + [ua for ua in reversed(volts) if ua < PENTODE_UG2_V]
    points = []
    for level in tube.levels:
        off = 0.02 * noise.standard_normal()
        for ua in volts:
            ia = tube.ia(ua, level + off)
            points.append({"ua": ua + 0.5 * noise.standard_normal(), "ug1": level, "ug2": tube.screen(ua),
                           "ia": ia + times * noise_of_a_current(ia) * noise.standard_normal()})
    return points


class TestTheCurvesTakenTogether:
    """No reading decides by itself, and none comes in or falls out with a step."""

    POINT = {kind: TUBES[kind].zone_object() for kind in TUBES}

    @staticmethod
    def _of(points: List[Dict], zone: Zone) -> Tuple[float, float]:
        read = slopes_at_zone_centre(points, zone)
        return read.s, read.r

    @pytest.mark.parametrize("kind", sorted(TUBES))
    def test_a_reading_far_off_the_curves_is_none_of_them(self, kind: str) -> None:
        """An arc in the tube, 5 mA of it, two steps from the point."""
        tube = TUBES[kind]
        clean = tube.readings("fine")
        struck = [dict(p, ia=p["ia"] + 5.0) if (p["ua"], p["ug1"]) == (tube.point[0] - 2 * FINE_STEP_V, tube.point[1])
                  else p for p in clean]
        assert struck != clean
        s, r = self._of(clean, self.POINT[kind])
        assert self._of(struck, self.POINT[kind]) == (pytest.approx(s, rel=0.01), pytest.approx(r, rel=0.02))

    @pytest.mark.parametrize("kind", sorted(TUBES))
    def test_the_figures_go_smoothly_with_the_point(self, kind: str) -> None:
        """The point goes 24 V up the anode by a volt, over the readings of a
        scan with the volts it reads dropped: R of a window that took a reading
        in or let it go went back and forth by several per cent."""
        tube = TUBES[kind]
        scan = [dict(p, ia=round(tube.ia(p["ua"] + 0.7 * (n % 3 == 0), p["ug1"]), 2))
                for n, p in enumerate(tube.readings("fine"))]
        r = np.array([self._of(scan, tube.zone_object(ua=tube.point[0] - 24.0 + step))[1] for step in range(25)])
        true = np.array([tube.truth(ua=tube.point[0] - 24.0 + step)[1] for step in range(25)])
        off = r / true
        assert np.abs(np.diff(off)).max() < 0.004

    @pytest.mark.parametrize("kind", [TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED])
    def test_mu_may_change_along_the_curves(self, kind: str) -> None:
        """1/mu of a real tube is no one number: held to one, R was that of the
        middle of the readings and moved with how far they were taken."""
        tube, bends = TUBES[kind], 0.15 / 100.0

        def ia(ua: float, ug1: float) -> float:
            at = ua - tube.point[0]
            return tube.ia(tube.point[0] + at * (1.0 + bends * at / 2.0), ug1)

        points = [dict(p, ia=ia(p["ua"], p["ug1"])) for p in tube.readings("fine")]
        s, r = tube.truth()
        assert self._of(points, self.POINT[kind]) == (pytest.approx(s, rel=0.01), pytest.approx(r, rel=0.02))

    def test_a_tube_warms_up_while_a_curve_is_taken(self) -> None:
        """A scan enters a curve of a pentode at the voltage of its screen, goes
        up from there and then down. An EL84 gained 0.3 % from each reading to the
        next, and the halves missed each other by 1.6 % on the very point of its
        card: R came out at 53 kOhm for 30."""
        tube, zone = TUBES[TOPOLOGY_PENTODE], self.POINT[TOPOLOGY_PENTODE]
        ua, _ug1 = tube.point
        way = [ua + 10.0 * n for n in range(6)] + [ua - 10.0 * n for n in range(1, 21)]
        points = [{"ua": u, "ug1": level, "ug2": PENTODE_UG2_V,
                   "ia": tube.ia(u, level) * (1.0 + 0.003 * min(turn, 12))}
                  for level in tube.levels for turn, u in enumerate(way)]
        r = tube.truth()[1]
        read = self._of(points, zone)
        assert read[1] == pytest.approx(r, rel=0.06)
        # A run with the refinement on sorts its points: the way it went is known
        # all the same, from the voltage of the screen up and then down.
        for key in (lambda p: (p["ug1"], p["ua"]), lambda p: (p["ug1"], -p["ua"])):
            assert self._of(sorted(points, key=key), zone) == pytest.approx(read)

    def test_it_goes_on_warming_on_the_way_down(self) -> None:
        """Below the voltage of the screen all the readings are of that way, the
        next one farther down and the more of it."""
        tube, zone = TUBES[TOPOLOGY_PENTODE], self.POINT[TOPOLOGY_PENTODE]
        ua, _ug1 = tube.point
        way = [ua + 10.0 * n for n in range(6)] + [ua - 10.0 * n for n in range(1, 21)]
        points = [{"ua": u, "ug1": level, "ug2": PENTODE_UG2_V, "ia": tube.ia(u, level) * (1.0 + 0.003 * turn)}
                  for level in tube.levels for turn, u in enumerate(way)]
        lower = replace(zone, ua_min=zone.ua_min - 60.0, ua_max=zone.ua_max - 60.0)
        still = [{**p, "ia": tube.ia(p["ua"], p["ug1"])} for p in points]
        assert self._of(points, lower)[1] == pytest.approx(self._of(still, lower)[1], rel=0.08)

    def test_what_the_refinement_adds_tells_nothing_of_the_warming(self) -> None:
        """It is read when the anode has been down at its lowest: the tube has
        cooled there, and draws the less for it."""
        tube, zone = TUBES[TOPOLOGY_PENTODE], self.POINT[TOPOLOGY_PENTODE]
        ua, _ug1 = tube.point
        way = [ua + 10.0 * n for n in range(6)] + [ua - 10.0 * n for n in range(1, 21)]
        points = [{"ua": u, "ug1": level, "ug2": PENTODE_UG2_V,
                   "ia": tube.ia(u, level) * (1.0 + 0.003 * min(turn, 12))}
                  for level in tube.levels for turn, u in enumerate(way)]
        added = [{"ua": ua + at, "ug1": level, "ug2": PENTODE_UG2_V, "ia": tube.ia(ua + at, level) * 1.012}
                 for level in tube.levels for at in (-35.0, -25.0, -15.0, -5.0, 5.0)]
        r = tube.truth()[1]
        in_time = [p for level in tube.levels for part in (points, added) for p in part if p["ug1"] == level]
        kept = sorted(points + added, key=lambda p: (p["ug1"], p["ua"]))
        assert self._of(kept, zone) == pytest.approx(self._of(in_time, zone))
        assert self._of(kept, zone)[1] == pytest.approx(r, rel=0.1)

    def test_a_pentode_that_read_no_voltage_of_its_screen(self) -> None:
        """The run says what it was: where such a curve was entered is unknown,
        and its readings are taken in the order they came."""
        tube = TUBES[TOPOLOGY_PENTODE]
        curves = {level: [{"ua": 150.0 + 10.0 * n, "ug1": level, "ia": tube.ia(150.0 + 10.0 * n, level)}
                          for n in range(16)] for level in tube.levels}
        ua, ug1 = tube.point
        found = by_one_shape(curves, {level: tube.ia(ua, level) for level in curves}, ua, ug1)
        assert 1.0 / found.along == pytest.approx(tube.truth()[1], rel=0.05)

    def test_the_slope_goes_from_level_to_level(self) -> None:
        """The knee of a hotter curve lies farther up the anode, and it is steeper
        there for its current. Beside the last level of a scan the levels stand on
        one side of the point: the shape of all of them was that of the colder."""
        def ia(ua: float, ug1: float) -> float:
            return 4.0 * (12.5 + ug1) * (1.0 + 7e-4 * (1.0 + 0.12 * (ug1 + 6.0)) * (ua - 250.0))

        tube = _Tube(ia, tuple(-11.0 + 0.5 * n for n in range(11)), 300.0, (250.0, -6.2))
        assert self._of(tube.readings("fine"), tube.zone_object())[1] == pytest.approx(tube.truth()[1], rel=0.03)

    def test_a_scan_that_ends_at_the_point_has_little_to_go_by(self) -> None:
        """Twelve scans of a pentode up to the voltage of its screen, three curves
        each: were the bend of the curves told by their readings alone, R would be a
        third farther off."""
        tube = replace(TUBES[TOPOLOGY_PENTODE], levels=(-8.0, -6.0, -4.0), top_v=PENTODE_UG2_V)
        r = [slopes_at_zone_centre(_scan_of(tube, np.random.default_rng(seed)), tube.zone_object()).r for seed in range(12)]
        off = tube.truth()[1] / np.array(r) - 1.0
        assert np.sqrt(np.mean(off ** 2)) < 0.06

    def test_a_fine_step_of_the_grid_is_as_good(self) -> None:
        """A tube bends over the volts its current stands for, not over the step of
        its scan: of three curves 0.25 V apart S came out a tenth off."""
        tube = replace(TUBES[TOPOLOGY_TRIODE], levels=tuple(-7.0 + 0.25 * n for n in range(29)))
        scan, zone = _scan_of(tube, np.random.default_rng(5)), self.POINT[TOPOLOGY_TRIODE]
        assert self._of(scan, zone)[0] == pytest.approx(tube.truth()[0], rel=0.02)
        assert uncertainty_at_zone_centre(scan, zone, slopes_at_zone_centre(scan, zone))["s_rel"] < 0.02

    def test_a_scan_of_one_curve_has_an_r(self) -> None:
        """... and no S: there is nothing across it."""
        tube = TUBES[TOPOLOGY_TRIODE]
        s, r = self._of(tube.readings("fine", levels=(tube.point[1],)), self.POINT[TOPOLOGY_TRIODE])
        assert s is None and r == pytest.approx(tube.truth()[1], rel=0.03)

    def test_three_readings_of_it_have_none(self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        points = [{"ua": ua, "ug1": tube.point[1], "ug2": 0.0, "ia": tube.ia(ua, tube.point[1])}
                  for ua in (140.0, 150.0, 160.0)]
        assert self._of(points, self.POINT[TOPOLOGY_TRIODE]) == (None, None)


class TestHowSureTheyAre:
    """The curves are read again with the noise of the tester in them."""

    @staticmethod
    def _told(points: List[Dict], zone: Zone) -> Dict[str, float]:
        return uncertainty_at_zone_centre(points, zone, slopes_at_zone_centre(points, zone))

    @pytest.mark.parametrize("kind", sorted(TUBES))
    def test_they_go_apart_by_about_as_much_from_scan_to_scan(self, kind: str) -> None:
        """Thirty scans of one tube: the figures spread by what is told of any
        of them."""
        tube, zone, noise = TUBES[kind], TUBES[kind].zone_object(), np.random.default_rng(5)
        scans = [_scan_of(tube, noise) for _ in range(30)]
        read = [slopes_at_zone_centre(scan, zone) for scan in scans]
        figures = np.array([(one.s, 1.0 / one.r, 1.0 / (one.s * one.r)) for one in read])
        spread = np.std(figures, axis=0) / np.mean(figures, axis=0)
        told = self._told(scans[-1], zone)
        assert set(told) == set(SRK_UNCERTAINTY_KEYS.values())
        for share, key in zip(spread, SRK_UNCERTAINTY_KEYS.values()):
            assert 0.6 * share < told[key] < 2.0 * share, key

    def test_a_scan_noisier_than_the_tester_is_less_sure(self) -> None:
        """The scans of an older firmware wander by 0.2 mA from reading to
        reading."""
        tube = TUBES[TOPOLOGY_PENTODE]
        calm, restless = (self._told(_scan_of(tube, np.random.default_rng(5), times), tube.zone_object())
                          for times in (1.0, 5.0))
        assert restless["r_rel"] > 3.0 * calm["r_rel"] and restless["s_rel"] > 1.5 * calm["s_rel"]

    def test_r_of_a_flat_curve_is_not_known(self) -> None:
        """An EF86: its anode moves 1.8 mA by 0.02 over a hundred volts."""
        points, _ia = _scanned("EF86", [-3.5, -3.0, -2.5, -2.0, -1.5, -1.0], 140.0)
        lamp = find_lamp(load_lamps(), "EF86")
        told = self._told(points, Zone(lamp.ua - 10.0, lamp.ua + 10.0, lamp.ug1 - 0.2, lamp.ug1 + 0.2, ug2=140.0))
        assert told["r_rel"] > 0.3 > 0.1 > told["s_rel"]

    def test_the_same_scan_is_told_of_alike(self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        assert self._told(tube.readings(), tube.zone_object()) == self._told(tube.readings(), tube.zone_object())

    def test_nothing_is_told_of_a_figure_that_was_not_read(self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        one_curve = tube.readings("fine", levels=(tube.point[1],))
        assert set(self._told(one_curve, tube.zone_object())) == {"r_rel"}
        assert self._told(tube.readings(), tube.zone_object(ug1=-40.0)) == {}


class TestTheSignOfTheSlopes:

    def test_a_current_falling_with_the_grid_voltage_gives_no_s(self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        inverted = [dict(p, ug1=-p["ug1"] - 8.0) for p in tube.readings()]
        slopes = slopes_at_zone_centre(inverted,
                                       tube.zone_object(ug1=-5.0))
        assert slopes.s is None

    def test_a_current_falling_with_the_anode_voltage_gives_no_r(
            self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        top = tube.top_v
        mirrored = [dict(p, ua=top + ANODE_STEP_V - p["ua"])
                    for p in tube.readings()]
        slopes = slopes_at_zone_centre(mirrored, tube.zone_object())
        assert slopes.r is None


class TestTheLineOfAScan:

    def test_the_line_reads_the_scan_through_the_slopes(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The scan path hands its points and the zone of the run — the
        connection included — to ``slopes_at_zone_centre``."""
        calls: List[Tuple[List[Dict], Zone]] = []

        def spy(points: List[Dict], zone: Zone) -> SlopesAtPoint:
            calls.append((points, zone))
            return slopes_at_zone_centre(points, zone)

        monkeypatch.setattr(srk_widget, "slopes_at_zone_centre", spy)
        tube = TUBES[TOPOLOGY_TRIODE_CONNECTED]
        points = tube.readings()
        _, srk = _from_the_line(points, tube.zone(), tube.is_triode)
        assert len(calls) == 1
        handed, zone = calls[0]
        assert handed is points
        assert (zone.is_triode, zone.ug2_track_ua) == (False, True)
        assert zone_centre(zone) == tube.point
        expected = slopes_at_zone_centre(points, zone)
        assert (srk["s"], srk["r"]) == (expected.s, expected.r)

    @pytest.mark.parametrize("kind, way", [
        (TOPOLOGY_TRIODE, "by_one_law"), (TOPOLOGY_TRIODE_CONNECTED, "by_one_law"),
        (TOPOLOGY_PENTODE, "by_one_shape")])
    def test_the_law_is_for_a_tube_without_a_screen_of_its_own(
            self, kind: str, way: str,
            monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[str] = []
        for name in ("by_one_law", "by_one_shape"):
            real = getattr(stage_params, name)
            monkeypatch.setattr(stage_params, name, lambda *a, _name=name, _real=real, **k: (
                asked.append(_name), _real(*a, **k))[1])
        tube = TUBES[kind]
        slopes_at_zone_centre(tube.readings(), tube.zone_object())
        assert asked == [way]

    @pytest.mark.parametrize("kind", sorted(TUBES))
    def test_the_line_and_the_record_say_how_sure_they_are(self, kind: str) -> None:
        tube = TUBES[kind]
        points, zone = tube.readings(), tube.zone_object()
        label, srk = _from_the_line(points, tube.zone(), tube.is_triode)
        told = uncertainty_at_zone_centre(points, zone, slopes_at_zone_centre(points, zone))
        assert srk["uncertainty"] == told
        assert label.split(PARTS_SEPARATOR)[-1] == t("srk.label_uncertainty", **{
            figure: f"{100.0 * told[key]:.0f}" for figure, key in SRK_UNCERTAINTY_KEYS.items()})

    def test_a_centre_on_the_outermost_level_is_marked(self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        levels = tuple(float(v) for v in range(-7, 0))
        label, srk = _from_the_line(tube.readings(levels=levels),
                                    tube.zone(ug1=-1.0), True)
        assert srk["s"] is not None
        count = label.split("\n")[1].split(PARTS_SEPARATOR)[0]
        assert count != t("srk.pt_suffix", count=0) + " ~"
        assert count.endswith(" ~") and srk[SRK_APPROXIMATE] is True

    def test_a_centre_between_levels_inside_readings_is_not_marked(
            self) -> None:
        tube = TUBES[TOPOLOGY_TRIODE]
        label, srk = _from_the_line(tube.readings(),
                                    tube.zone(ug1=tube.point[1] + 0.5), True)
        assert srk["s"] is not None
        assert "~" not in label and SRK_APPROXIMATE not in srk
        assert t("srk.Centre_outside_scan") not in label

    def test_a_zone_that_holds_no_reading_is(self) -> None:
        """Between two levels, narrower than their step: its slopes are read off
        the curves on both sides, and of none of its own."""
        tube = TUBES[TOPOLOGY_TRIODE]
        zone = tube.zone(ug1=tube.point[1] + 0.5)
        zone.update(ug1_min=tube.point[1] + 0.4, ug1_max=tube.point[1] + 0.6)
        label, srk = _from_the_line(tube.readings(), zone, True)
        assert srk["s"] is not None and srk[SRK_APPROXIMATE] is True
        assert label.split("\n")[1].split(PARTS_SEPARATOR)[0] == t("srk.pt_suffix", count=0) + " ~"

    def test_nor_is_one_the_curves_do_not_reach(self) -> None:
        """There are no figures to be approximate."""
        tube = TUBES[TOPOLOGY_TRIODE]
        label, srk = _from_the_line(tube.readings(), tube.zone(ug1=tube.point[1] - 40.0), True)
        assert t("srk.Centre_outside_scan") in label and srk == {"s": None, "r": None, "k": None}


# ── tubes of the catalogue, scanned the way the window scans them ──────


@pytest.mark.parametrize("tube_type", ["ECC83", "ECC82", "6N3P", "6N6P"])
class TestACoarseScanThatEndsAtThePoint:
    """R of an ECC83 came out 18 % high of a scan by 25 V that ended at the
    250 V of its card, and 54 % of one by 50 V; the next step of the anode
    made it right. S read a tenth high with one curve above the point."""

    @staticmethod
    def _current(tube_type: str) -> Tuple[Callable[[float, float], float], float, float]:
        lamp = find_lamp(load_lamps(), tube_type)
        tube = VirtualTube(tube_type, SpecimenSpec("of the catalogue"), load_lamps())

        def ia(ua: float, ug1: float) -> float:
            return tube.currents(ua=ua, ug1=ug1, ug2=0.0, uh=lamp.uh, anode=lamp.measuring_anode)[0]

        return ia, lamp.ua, lamp.ug1

    @pytest.mark.parametrize("step", [25.0, 50.0])
    def test_reads_as_the_tube(self, tube_type: str, step: float) -> None:
        ia, ua, ug1 = self._current(tube_type)
        levels = [ug1 + 1.0 * n for n in range(-5, 2) if ug1 + 1.0 * n <= 0.0]
        points = [{"ua": u, "ug1": level, "ug2": 0.0, "ia": round(ia(u, level), 2)}
                  for level in levels for u in np.arange(ua % step or step, ua + 1.0, step)]
        # (between the last two levels, as the zone of the window used to stand)
        for grid in (ug1, ug1 + 0.2):
            got = slopes_at_zone_centre(points, Zone(ua - 10.0, ua + 10.0, grid - 0.2, grid + 0.2, is_triode=True))
            h = 0.02
            s = (ia(ua, grid + h) - ia(ua, grid - h)) / (2 * h)
            r = 1.0 / ((ia(ua + 1.0, grid) - ia(ua - 1.0, grid)) / 2.0)
            assert got.s == pytest.approx(s, rel=0.09)
            assert got.r == pytest.approx(r, rel=0.10)


def _scanned(tube_type: str, levels: List[float], ug2: float) -> Tuple[List[Dict], Callable[[float, float], float]]:
    """A scan by 25 V that ends at the anode voltage of the card."""
    lamp = find_lamp(load_lamps(), tube_type)
    tube = VirtualTube(tube_type, SpecimenSpec("of the catalogue"), load_lamps())

    def ia(ua: float, ug1: float) -> float:
        return tube.currents(ua=ua, ug1=ug1, ug2=ug2, uh=lamp.uh, anode=lamp.measuring_anode)[0]

    return [{"ua": u, "ug1": level, "ug2": ug2, "ia": round(ia(u, level), 2)}
            for level in levels for u in np.arange(25.0, lamp.ua + 1.0, 25.0)], ia


@pytest.mark.parametrize("tube_type", ["EL84", "EL34", "EF86"])
def test_a_pentode_is_read_by_the_shape_of_its_curves(tube_type: str) -> None:
    """By the law of a triode, which knows no screen, R of an EF86 came out a
    third low."""
    lamp = find_lamp(load_lamps(), tube_type)
    step = max(abs(lamp.ug1) / 7.0, 0.3)
    levels = [lamp.ug1 + step * n for n in range(-4, 3) if lamp.ug1 + step * n <= 0.0]
    points, ia = _scanned(tube_type, levels, lamp.ug2)
    got = slopes_at_zone_centre(points, Zone(lamp.ua - 10.0, lamp.ua + 10.0, lamp.ug1 - 0.2, lamp.ug1 + 0.2,
                                             ug2=lamp.ug2))
    r = 2.0 / (ia(lamp.ua + 1.0, lamp.ug1) - ia(lamp.ua - 1.0, lamp.ug1))
    assert got.r == pytest.approx(r, rel=0.25)


def test_a_slope_carried_to_the_point_from_one_side_says_so() -> None:
    """The grid levels stand on both sides of the point, the readings of the
    anode on one, and the nearest level above is too near to make up for it."""
    points, _ia = _scanned("ECC82", [-14.0, -12.0, -10.0, -8.4], 0.0)
    lamp = find_lamp(load_lamps(), "ECC82")
    zone = Zone(lamp.ua - 10.0, lamp.ua + 10.0, lamp.ug1 - 0.2, lamp.ug1 + 0.2, is_triode=True)
    assert slopes_at_zone_centre(points, zone).one_sided is True
    farther, _ia = _scanned("ECC82", [-14.0, -12.0, -10.0, -8.0, -6.0], 0.0)
    assert slopes_at_zone_centre(farther, zone).one_sided is False
