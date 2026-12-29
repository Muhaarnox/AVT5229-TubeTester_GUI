"""A curve is entered by walking its grid open, and descended by walking
its anode down — not by a jump on an estimate.

On the simulated tester: specimens of a pentode that differ in
transconductance, scanned with grid steps from fine to coarse. Every
reading the scan takes — on its way into a curve and on its way down it,
kept or not — and the true state of the tube between them stay under the
anode and the screen power limits, where the same scans with the grid
opened in one command and the way down taken in whole steps put the tube
far over both. Screen and anode are told apart throughout: the screen is
the electrode with the least to spare.

The cases here are the ones that tell the walk from the jump; the whole
matrix of specimens, steps and modes is a run of its own, too long for
the suite.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Set, Tuple

import pytest

from lm19.calibration import CalibrationData
from lm19.scan import approach, runner, sweepers
from lm19.scan.events import (
    CURVE_STATUS_ABORTED,
    CURVE_STATUS_PG2_FIRST,
)
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from lm19.simulator.tube import SpecimenSpec
from tests._sim_rig import quick_link, warm_up

pytestmark = [pytest.mark.timeout(180)]

_MW_PER_W = 1000.0
_SUMMARY_EVENT = "scan_summary"
OVER_PCT = 20.0
UH_V = 6.3

_FAST = dict(
    ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
    ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
    ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0, ia_samples=1)

# transconductance of the specimen against the type's
WEAK, NOMINAL, HOT = 0.7, 1.0, 1.4


@dataclass(frozen=True)
class Scanned:
    """A tube and what it is scanned over: the powers of its card (W), its
    heater current, its screen level (0: a triode)."""
    name: str
    pa_w: float
    pg2_w: float
    ih: float
    level: float
    grid: Tuple[float, float] = (-14.0, -2.0)
    anode_to: float = 300.0


PENTODE = Scanned("EL84", 12.0, 2.0, 0.76, 250.0)
# ... and two whose current climbs from the cut-off faster than a straight line
# through two readings of it says, however it is allowed for
STEEP_TRIODE = Scanned("6N30P", 4.0, 0.0, 0.825, 0.0, grid=(-24.0, -2.0), anode_to=250.0)
STEEP_SCREEN = Scanned("6AC7", 3.0, 0.38, 0.45, 150.0, grid=(-6.0, -1.0))

# (specimen, grid step, anode step) of the scans: the hot specimen over
# coarse grid steps is where a jump lands furthest over the limits; the
# fine grid is the scan most users run; coarse anode steps are where the
# way down a curve used to overshoot.
HOT_COARSE = (HOT, 4.0, 25.0)
NOMINAL_FINE = (NOMINAL, 1.0, 25.0)
WEAK_COARSE_ANODE = (WEAK, 2.0, 50.0)
HOT_COARSE_ANODE = (HOT, 2.0, 50.0)
SCANS = (HOT_COARSE, NOMINAL_FINE, WEAK_COARSE_ANODE, HOT_COARSE_ANODE)
# the ones also run without the walk
COMPARED = (HOT_COARSE, NOMINAL_FINE)
# ... and the ones that start at 0 V, where the anode gives its whole current
# over to the screen: most scans of a pentode do
FROM_ZERO = ((WEAK, 2.0, 50.0), (NOMINAL, 2.0, 25.0), (HOT, 2.0, 25.0),
             (NOMINAL, 4.0, 10.0))

# A reading may sit this far over a limit and still count as at it: the
# instrument reports whole volts and hundredths of a milliamp.
AT_THE_LIMIT = 1.005
# The true state of the tube between two readings may stand this far
# over the readings themselves, for the same reason.
READING_SLACK = 1.03


def _pa(point: Dict) -> float:
    return point["ua"] * point["ia"] / _MW_PER_W


def _pg2(point: Dict) -> float:
    return point.get("ug2", 0.0) * point.get("ig2", 0.0) / _MW_PER_W


def _share(value: float, limit: float) -> float:
    """Of a limit; a tube without a screen has none for it."""
    return value / limit if limit else 0.0


@dataclass
class Run:
    pa_limit: float
    pg2_limit: float
    # every reading, in the order taken; the ones taken while a curve was
    # being entered are also in ``entering``
    readings: List[Dict] = field(default_factory=list)
    entering: List[Dict] = field(default_factory=list)
    points: List[Dict] = field(default_factory=list)
    curves: List[Dict] = field(default_factory=list)
    # true (Pa, Pg2) of the tube after every step of simulated time
    true: List[Tuple[float, float]] = field(default_factory=list)

    def statuses(self) -> Dict[float, str]:
        return {round(c["ug1"], 1): c["status"] for c in self.curves}

    def kept(self) -> Set[Tuple[float, int]]:
        """(Ug1, Ua) of the points the scan kept."""
        return {(round(p["ug1"], 1), int(round(p["ua"])))
                for p in self.points}

    def worst(self, readings: List[Dict]) -> Tuple[float, float]:
        """The highest anode and screen power among readings, each as a
        share of its limit."""
        if not readings:
            return 0.0, 0.0
        return (_share(max(_pa(p) for p in readings), self.pa_limit),
                _share(max(_pg2(p) for p in readings), self.pg2_limit))

    def worst_true(self) -> Tuple[float, float]:
        return (_share(max(pa for pa, _ in self.true), self.pa_limit),
                _share(max(pg2 for _, pg2 in self.true), self.pg2_limit))


@lru_cache(maxsize=None)
def scan(case: Tuple[float, float, float], walked: bool = True,
         from_zero: bool = False, bounded: bool = True,
         by_the_law: bool = True, of: Scanned = PENTODE) -> Run:
    """One scan of a tube on the simulated tester, the true state of the tube
    noted after every step of its time. With ``walked`` off the grid of a
    curve is opened in one command and the way down a curve is taken in whole
    steps, as they used to be; with ``bounded`` off the way down believes the
    rise its readings have shown; with ``by_the_law`` off a walk goes by the
    straight line through them alone."""
    gm, grid_step, anode_step = case
    pa_w, pg2_w, level = of.pa_w, of.pg2_w, of.level
    session = SimulatorSession()
    session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
    session.set_noise(False)
    session.insert(of.name, SpecimenSpec("specimen", gm_scale=gm))
    link = quick_link(session)
    warm_up(session, UH_V)
    run = Run(pa_limit=pa_w * (1.0 + OVER_PCT / 100.0),
              pg2_limit=pg2_w * (1.0 + OVER_PCT / 100.0))

    device = session.device
    assert device is not None
    advance = device.advance

    def advance_and_note(seconds: float) -> None:
        advance(seconds)
        run.true.append(device.dissipation_w())

    device.advance = advance_and_note      # type: ignore[method-assign]

    real_read = runner._read_measurement_point
    real_open = sweepers._enter_from_above
    real_walked = sweepers._has_limits
    real_walked_down = sweepers._has_screen_limits
    real_bound = sweepers.screen_at_most
    real_law = approach._by_the_law
    entering = [False]

    def read(*args: Any, **more: Any) -> Any:
        point = real_read(*args, **more)
        if point is not None:
            run.readings.append(dict(point))
            if entering[0]:
                run.entering.append(dict(point))
        return point

    def enter(*args: Any, **more: Any) -> Any:
        entering[0] = True
        try:
            return real_open(*args, **more)
        finally:
            entering[0] = False

    def note(event: Any) -> None:
        if isinstance(event, dict) and event.get("event") == _SUMMARY_EVENT:
            run.curves = list(event["curves"])

    runner._read_measurement_point = read
    sweepers._enter_from_above = enter
    if not walked:
        sweepers._has_limits = lambda ctx: False
        sweepers._has_screen_limits = lambda ctx: False
    if not bounded:
        # (as if the screen took nothing more however far it goes)
        sweepers.screen_at_most = lambda before: (
            lambda point, ua: approach.figures(point))
    if not by_the_law:
        approach._by_the_law = lambda stand: None
    try:
        settings = ScanSettings(
            ua=ScanRange(0.0 if from_zero else anode_step, of.anode_to, anode_step),
            ug1=ScanRange(*of.grid, grid_step),
            ug2=ScanRange(level, level, 1.0), uh=UH_V, ih=of.ih,
            is_triode=not level, calibration=CalibrationData(),
            pa_max_w=pa_w, pa_over_pct=OVER_PCT,
            pig2_max_w=pg2_w, pig2_over_pct=OVER_PCT, **_FAST)
        run.points = runner.run_scan(link, settings, progress=note)
    finally:
        runner._read_measurement_point = real_read
        sweepers._enter_from_above = real_open
        sweepers._has_limits = real_walked
        sweepers._has_screen_limits = real_walked_down
        sweepers.screen_at_most = real_bound
        approach._by_the_law = real_law
    return run


def first_readings(run: Run) -> List[Dict]:
    """The first reading taken at each grid bias: where the tube was put
    when that curve began."""
    seen: Set[float] = set()
    first: List[Dict] = []
    for point in run.readings:
        grid = round(point["ug1"], 1)
        if grid not in seen:
            seen.add(grid)
            first.append(point)
    return first


@pytest.mark.parametrize("case", SCANS)
class TestNoReadingOfAScanIsOverALimit:
    """On the way into a curve and on the way down it — every reading
    the scan takes, kept or not."""

    def test_the_screen(self, case: Tuple[float, float, float]) -> None:
        run = scan(case)
        assert run.entering, "the curves were entered without a reading"
        _, screen = run.worst(run.readings)
        assert screen <= AT_THE_LIMIT, screen
        # the limit did cut the scan: it is not simply below it
        assert screen >= 0.85

    def test_the_anode(self, case: Tuple[float, float, float]) -> None:
        run = scan(case)
        anode, _ = run.worst(run.readings)
        assert anode <= AT_THE_LIMIT, anode
        assert anode >= 0.85


@pytest.mark.parametrize("case", SCANS)
class TestBetweenReadings:

    def test_the_tube_is_nowhere_harder_pressed_than_a_reading_says(
            self, case: Tuple[float, float, float]) -> None:
        """A sub-step of a walk is read before the next is taken, and a
        walk that gives up returns to a point it has read: what the scan
        did not read, it did not do."""
        run = scan(case)
        anode, screen = run.worst(run.readings)
        true_anode, true_screen = run.worst_true()
        assert len(run.true) > 10 * len(run.readings)
        assert true_anode <= READING_SLACK * anode
        assert true_screen <= READING_SLACK * screen


@pytest.mark.parametrize("case", FROM_ZERO)
class TestAScanFromZeroVolts:
    """Above the knee the screen current is flat, and the rise measured there
    promises nothing of the last volts of the anode."""

    def test_the_screen_is_nowhere_over_its_limit(
            self, case: Tuple[float, float, float]) -> None:
        run = scan(case, from_zero=True)
        _, screen = run.worst(run.readings)
        _, true_screen = run.worst_true()
        assert screen <= AT_THE_LIMIT, screen
        assert true_screen <= READING_SLACK, true_screen
        # the limit did cut the scan: it is not simply below it
        assert screen >= 0.80, screen

    def test_a_curve_whose_whole_current_the_screen_can_bear_goes_to_zero(
            self, case: Tuple[float, float, float]) -> None:
        """... and one it cannot ends close to its limit, not far above the
        knee: what the bound costs is sub-steps, not points."""
        run = scan(case, from_zero=True)
        curves: Dict[float, List[Dict]] = {}
        for point in run.points:
            curves.setdefault(round(point["ug1"], 1), []).append(point)
        to_zero, cut = 0, 0
        for points in curves.values():
            lowest = min(points, key=lambda p: p["ua"])
            whole = max(p["ia"] + p["ig2"] for p in points)
            if whole * lowest["ug2"] / _MW_PER_W < 0.85 * run.pg2_limit:
                assert lowest["ua"] <= 1.0, lowest
                to_zero += 1
            elif lowest["ua"] > 1.0:
                cut += 1
        assert to_zero >= 1 and cut >= 1


class TestNearTheCutOff:
    """Two readings close to the cut-off say little by the straight line
    through them, even taken twice: over the next sub-step, of twice the
    length, the current grows by more. The hot specimens of two steep tubes."""

    STEEP = (HOT, 2.0, 50.0)
    FROM_ZERO = (HOT, 1.0, 25.0)

    def test_the_anode_of_a_steep_triode_stays_at_its_limit(self) -> None:
        anode, _ = scan(self.STEEP, of=STEEP_TRIODE).worst_true()
        assert 0.85 < anode < 1.06, anode

    def test_the_screen_that_begins_later_than_its_anode_stays_at_its(self) -> None:
        run = scan(self.FROM_ZERO, from_zero=True, of=STEEP_SCREEN)
        _, screen = run.worst_true()
        assert 0.85 < screen <= READING_SLACK, screen

    def test_by_the_straight_line_alone_both_went_far_over(self) -> None:
        anode, _ = scan(self.STEEP, by_the_law=False, of=STEEP_TRIODE).worst_true()
        _, screen = scan(self.FROM_ZERO, from_zero=True, by_the_law=False,
                         of=STEEP_SCREEN).worst_true()
        assert anode > 1.3, anode
        assert screen > 2.0, screen

    @pytest.mark.parametrize("tube, case, from_zero", [
        (STEEP_TRIODE, STEEP, False), (STEEP_SCREEN, FROM_ZERO, True),
        (PENTODE, HOT_COARSE, False), (PENTODE, NOMINAL_FINE, False)],
        ids=["a steep triode", "a steep screen", "a hot pentode", "a nominal one"])
    def test_it_costs_no_points_and_hardly_a_reading(
            self, tube: Scanned, case: Tuple[float, float, float], from_zero: bool) -> None:
        by_law = scan(case, from_zero=from_zero, of=tube)
        straight = scan(case, from_zero=from_zero, by_the_law=False, of=tube)
        assert len(by_law.kept()) >= 0.97 * len(straight.kept())
        assert len(by_law.readings) <= 1.1 * len(straight.readings)


class TestTheSameScansWithoutTheBound:
    """The control: the way down believes the rise its readings have shown."""

    def test_the_last_step_put_the_screen_far_over_its_limit(self) -> None:
        run = scan((NOMINAL, 2.0, 25.0), from_zero=True, bounded=False)
        _, true_screen = run.worst_true()
        assert true_screen > 1.2, true_screen


class TestTheSameScansWithoutTheWalk:
    """The control: the grid of each curve opened in one command on the
    strength of the forecast alone, the way down taken in whole steps."""

    def test_a_coarse_grid_step_put_a_hot_specimen_far_over_its_screen(
            self) -> None:
        run = scan(HOT_COARSE, walked=False)
        _, screen = run.worst(first_readings(run))
        assert screen > 1.3, screen

    def test_a_coarse_grid_step_put_a_hot_specimen_over_its_anode(
            self) -> None:
        run = scan(HOT_COARSE, walked=False)
        anode, _ = run.worst(first_readings(run))
        assert anode > 1.15, anode

    def test_walked_the_same_scan_enters_every_curve_under_both(
            self) -> None:
        run = scan(HOT_COARSE)
        anode, screen = run.worst(first_readings(run))
        assert anode <= AT_THE_LIMIT and screen <= AT_THE_LIMIT

    def test_a_fine_scan_of_a_nominal_tube_went_over_its_screen_too(
            self) -> None:
        """Not only the hot specimen and the coarse step: on the way
        down a curve the screen was put well over its limit by the scan
        most users run."""
        run = scan(NOMINAL_FINE, walked=False)
        _, screen = run.worst(run.readings)
        assert screen > 1.3, screen


@pytest.mark.parametrize("case", COMPARED)
class TestWhatTheWalkCosts:

    def test_the_points_given_up_are_at_a_limit(
            self, case: Tuple[float, float, float]) -> None:
        """A point the scan without the walk kept under both limits and
        the walked one did not take lies close under a limit: a walk
        rests short of a limit, and what lies between is its price."""
        walked, jumped = scan(case), scan(case, walked=False)
        under = {(round(p["ug1"], 1), int(round(p["ua"]))): p
                 for p in jumped.points
                 if _pa(p) <= jumped.pa_limit
                 and _pg2(p) <= jumped.pg2_limit}
        lost = sorted(set(under) - walked.kept())
        far = [(key, round(_pa(under[key]) / jumped.pa_limit, 3),
                round(_pg2(under[key]) / jumped.pg2_limit, 3))
               for key in lost
               if _pa(under[key]) < 0.9 * jumped.pa_limit
               and _pg2(under[key]) < 0.9 * jumped.pg2_limit]
        assert not far, far
        assert len(walked.points) >= 0.85 * len(under)

    def test_the_curves_keep_their_outcomes(
            self, case: Tuple[float, float, float]) -> None:
        """A curve the walk ends or does not start is told as the
        measured check told it — with one difference: a curve whose
        first point the measured check found over a limit is now not
        started at all, and the ones after it are not tried."""
        walked, jumped = scan(case).statuses(), scan(
            case, walked=False).statuses()
        assert set(walked) == set(jumped)
        differing = {grid for grid in walked if walked[grid] != jumped[grid]}
        for grid in differing:
            assert walked[grid] in (CURVE_STATUS_PG2_FIRST,
                                    CURVE_STATUS_ABORTED), (
                grid, walked[grid], jumped[grid])

    def test_the_readings_spent_on_the_way_in_are_bounded(
            self, case: Tuple[float, float, float]) -> None:
        """The first curve walks its grid up from rest; a curve the ones
        before it put far below the limits is entered in one stride; a
        curve near a limit takes a handful of sub-steps, and more where
        its anode has to be walked down on the way."""
        run = scan(case)
        tried = [c for c in run.curves
                 if c["status"] != CURVE_STATUS_ABORTED]
        per_curve = 16 if case[1] > 1.0 else 6
        assert len(run.entering) <= per_curve * len(tried), (
            len(run.entering), len(tried))
