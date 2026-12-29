"""A scan does not take a step forecast to cross a limit.

On the simulated tester, in each of the three sweep modes, the tube stays
under its anode and screen power limits for the whole scan — where, with
the forecast taken out, every curve a limit cuts ends on a point well over
it. What is compared is every READING the scan takes, not the points it
keeps: a point measured and then thrown away was dissipated all the same.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Set, Tuple

import pytest

from lm19.calibration import CalibrationData
from lm19.scan import runner, sweepers
from lm19.scan.events import (
    CURVE_STATUS_ABORTED,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_PA_PARTIAL,
    CURVE_STATUS_PG2_FIRST,
)
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from lm19.simulator.tube import SPECIMEN_NOMINAL
from tests._sim_rig import GRID_OFF_V, quick_link, warm_up

pytestmark = [pytest.mark.timeout(120)]

UA_STEP = 25.0
UA_READBACK_V = 1.5     # how far a reading may sit from its setpoint
# A reading of a current goes by this much with nothing changed, and an
# estimate made from such readings by as much.
READING_NOISE = 0.02
# A point of the grid this close to a limit may be refused: the way there
# allows for what it cannot know.
NEAR_A_LIMIT_SHARE = 0.9
OVER_PCT = 20.0
_MW_PER_W = 1000.0
_SUMMARY_EVENT = "scan_summary"

_FAST = dict(
    ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
    ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
    ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0, ia_samples=1)

TRIODE = "a true triode"
PENTODE = "a pentode, its screen on its own supply"
TIED = "a pentode, its screen tied to the anode"

# tube, catalogue anode and screen power (W), the settings of the mode
SCANS: Dict[str, Tuple[str, float, float, Dict[str, Any]]] = {
    TRIODE: ("6N6P", 4.8, 0.0, dict(
        ug1=ScanRange(-16.0, 0.0, 2.0), ug2=ScanRange(0.0, 0.0, 1.0),
        uh=6.3, ih=0.75, is_triode=True)),
    PENTODE: ("EL84", 12.0, 2.0, dict(
        ug1=ScanRange(-12.0, -2.0, 1.0), ug2=ScanRange(250.0, 250.0, 1.0),
        uh=6.3, ih=0.76, is_triode=False)),
    TIED: ("EL84", 12.0, 2.0, dict(
        ug1=ScanRange(-14.0, -2.0, 2.0), ug2=ScanRange(0.0, 0.0, 1.0),
        uh=6.3, ih=0.76, is_triode=False, ug2_track_ua=True,
        ug2_offset=0.0)),
}
# The modes whose curves are climbed from below and so end off the grid.
CLIMBED = (TRIODE, TIED)


def _limit(catalogue_w: float) -> float:
    return catalogue_w * (1.0 + OVER_PCT / 100.0)


def _pa(point: Dict) -> float:
    return point["ua"] * point["ia"] / _MW_PER_W


def _pg2(point: Dict) -> float:
    return point.get("ug2", 0.0) * point.get("ig2", 0.0) / _MW_PER_W


def _grid_ua(point: Dict) -> int:
    """The anode voltage of the grid a reading is nearest to."""
    return int(round(point["ua"] / UA_STEP) * UA_STEP)


def _on_the_grid(point: Dict) -> bool:
    """A point of the grid, read back within the tolerance of the anode
    supply; a shorter step lands further from the grid than that."""
    return abs(point["ua"] - _grid_ua(point)) <= UA_READBACK_V


@dataclass
class Run:
    pa_limit: float
    pg2_limit: float
    readings: List[Dict] = field(default_factory=list)
    points: List[Dict] = field(default_factory=list)
    curves: List[Dict] = field(default_factory=list)
    # how many points the summary tells of
    total: int = 0

    def of_grid(self, ug1: float) -> List[Dict]:
        return sorted((p for p in self.points if abs(p["ug1"] - ug1) < GRID_OFF_V),
                      key=lambda p: p["ua"])

    def statuses(self) -> Dict[float, str]:
        return {round(c["ug1"], 1): c["status"] for c in self.curves}

    def safe_grid_points(self) -> Set[Tuple[float, int]]:
        """(Ug1, Ua) of the kept points of the grid that are under both
        limits."""
        return {(round(p["ug1"], 1), _grid_ua(p)) for p in self.points
                if _on_the_grid(p) and _pa(p) <= self.pa_limit
                and (self.pg2_limit <= 0 or _pg2(p) <= self.pg2_limit)}


@lru_cache(maxsize=None)
def scan(name: str, forecast: bool = True, refine: bool = False) -> Run:
    """One scan on the simulated tester, every reading recorded; with
    ``forecast`` off the sweeps are told that nothing is forecast, the
    grid of a curve is opened in one command instead of being walked,
    and the way down a curve is taken in whole steps — nothing holds the
    scan back but the measured checks."""
    tube, pa_w, pg2_w, mode = SCANS[name]
    session = SimulatorSession()
    session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
    session.insert(tube, SPECIMEN_NOMINAL)
    link = quick_link(session)
    warm_up(session)
    run = Run(pa_limit=_limit(pa_w), pg2_limit=_limit(pg2_w))
    real_read = runner._read_measurement_point
    real_forecast = sweepers._forecast_step
    real_entry = sweepers._entry_below_the_limit
    real_walked = sweepers._has_limits
    real_walked_down = sweepers._has_screen_limits

    def read(*args: Any, **more: Any) -> Any:
        point = real_read(*args, **more)
        if point is not None:
            run.readings.append(dict(point))
        return point

    def note(event: Any) -> None:
        if isinstance(event, dict) and event.get("event") == _SUMMARY_EVENT:
            run.curves, run.total = list(event["curves"]), event["total_points"]

    runner._read_measurement_point = read
    if not forecast:
        sweepers._forecast_step = lambda *args, **more: (None, None)
        sweepers._entry_below_the_limit = (
            lambda ctx, curves, ug1, entry_idx: entry_idx)
        sweepers._has_limits = lambda ctx: False
        sweepers._has_screen_limits = lambda ctx: False
    try:
        settings = ScanSettings(
            ua=ScanRange(UA_STEP, 300.0, UA_STEP),
            calibration=CalibrationData(), pa_max_w=pa_w,
            pa_over_pct=OVER_PCT, pig2_max_w=pg2_w, pig2_over_pct=OVER_PCT,
            refine_enabled=refine, **_FAST, **mode)
        run.points = runner.run_scan(link, settings, progress=note)
    finally:
        runner._read_measurement_point = real_read
        sweepers._forecast_step = real_forecast
        sweepers._entry_below_the_limit = real_entry
        sweepers._has_limits = real_walked
        sweepers._has_screen_limits = real_walked_down
    return run


@pytest.mark.parametrize("name", sorted(SCANS))
class TestTheTubeStaysUnderItsLimits:

    def test_no_reading_is_over_the_anode_power_limit(self, name: str) -> None:
        run = scan(name)
        worst = max(_pa(point) for point in run.readings)
        assert worst <= run.pa_limit
        # ...and the limit did cut the scan: it is not simply below it
        assert worst >= 0.85 * run.pa_limit

    def test_without_the_forecast_the_same_scan_goes_over(
            self, name: str) -> None:
        """The control: these scans do cross the limit when nothing
        holds them back, so staying under it is the forecast's doing. A curve
        climbed in whole steps goes well over it; one that comes down from
        the top of the range is over by what its first point happens to be."""
        run = scan(name, forecast=False)
        over = max(_pa(point) for point in run.readings) / run.pa_limit
        assert over > (1.15 if name in CLIMBED else 1.0)

    def test_the_only_safe_grid_points_given_up_are_at_the_limit(
            self, name: str) -> None:
        """What the forecast costs: an estimate has room to err, so a
        point of the grid within that room under a limit may be refused
        — the curve then ends on a shorter step just below it. Nothing
        further from both limits is given up."""
        with_it, without = scan(name), scan(name, forecast=False)
        lost = without.safe_grid_points() - with_it.safe_grid_points()
        on_grid = {(round(p["ug1"], 1), _grid_ua(p)): p
                   for p in without.points if _on_the_grid(p)}

        def far_from_both(point: Dict) -> bool:
            return (_pa(point) < 0.9 * without.pa_limit
                    and (without.pg2_limit <= 0
                         or _pg2(point) < 0.9 * without.pg2_limit))

        far = sorted((key, _pa(on_grid[key]), _pg2(on_grid[key]))
                     for key in lost if far_from_both(on_grid[key]))
        assert not far, far
        assert len(with_it.safe_grid_points()) > 20

    def test_the_curves_keep_their_outcomes(self, name: str) -> None:
        """A curve the forecast ends is told as the measured check told
        it: stopped at the limit, a regular outcome. (Or a step earlier,
        where the step it refused stands close under the limit.)"""
        held, free = scan(name), scan(name, forecast=False)
        for ug1, status in held.statuses().items():
            if status == free.statuses()[ug1]:
                continue
            taken = {_grid_ua(p) for p in held.of_grid(ug1)}
            refused = [p for p in free.of_grid(ug1) if _grid_ua(p) not in taken]
            assert refused, (ug1, status)
            assert all(max(_pa(p) / free.pa_limit, _pg2(p) / free.pg2_limit)
                       > NEAR_A_LIMIT_SHARE for p in refused), (ug1, status)


@pytest.mark.parametrize("name", CLIMBED)
class TestACurveClimbedToTheLimit:

    @staticmethod
    def _cut(run: Run) -> List[float]:
        cut = [ug1 for ug1, status in run.statuses().items()
               if status == CURVE_STATUS_PA_PARTIAL]
        assert len(cut) >= 3, run.statuses()
        return cut

    def test_it_ends_close_under_the_limit(self, name: str) -> None:
        run = scan(name)
        for ug1 in self._cut(run):
            top = max(_pa(point) for point in run.of_grid(ug1))
            assert 0.85 * run.pa_limit <= top <= run.pa_limit, (ug1, top)

    def test_it_is_brought_up_to_the_limit_by_shorter_steps(
            self, name: str) -> None:
        run = scan(name)
        for ug1 in self._cut(run):
            curve = run.of_grid(ug1)
            short = [p for p in curve if not _on_the_grid(p)]
            assert short, (ug1, [p["ua"] for p in curve])
            # they are the top of the curve, each a step shorter than
            # the grid's
            lowest = min(p["ua"] for p in short)
            below = max(p["ua"] for p in curve if p["ua"] < lowest)
            assert 0 < lowest - below < UA_STEP
            assert curve[-1]["ua"] - lowest < 2 * UA_STEP

    def test_no_more_shorter_steps_than_allowed_between_two_grid_points(
            self, name: str) -> None:
        run = scan(name)
        for ug1 in self._cut(run):
            between: Dict[int, int] = {}
            for point in run.of_grid(ug1):
                if not _on_the_grid(point):
                    interval = int(point["ua"] // UA_STEP)
                    between[interval] = between.get(interval, 0) + 1
            assert between and max(between.values()) <= (
                sweepers._MAX_SHORT_STEPS), (ug1, between)

    def test_the_refinement_is_not_given_them(
            self, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """They are points of the curve; what the refinement halves is the
        intervals of the grid."""
        handed: List[Dict] = []
        real = sweepers._refine_curve_inline

        def refine(points: List[Dict], *rest: Any, **more: Any) -> Any:
            handed.extend(points)
            return real(points, *rest, **more)

        monkeypatch.setattr(sweepers, "_refine_curve_inline", refine)
        self._cut(scan.__wrapped__(name, refine=True))
        assert handed and [p["ua"] for p in handed if not _on_the_grid(p)] == []


@pytest.mark.parametrize("name", sorted(SCANS))
class TestRefinementStaysInsideTheCurve:
    """With the adaptive refinement on, the points it adds lie between
    the points a curve has measured: a curve ended short of a limit is
    not taken past its end to be refined there."""

    def test_no_reading_is_over_the_anode_power_limit(self, name: str) -> None:
        run = scan(name, refine=True)
        worst = max(_pa(point) for point in run.readings)
        assert worst <= (1.0 + READING_NOISE) * run.pa_limit

    def test_no_reading_is_over_the_screen_power_limit(
            self, name: str) -> None:
        run = scan(name, refine=True)
        worst = max(_pg2(point) for point in run.readings)
        assert run.pg2_limit <= 0 or worst <= 1.01 * run.pg2_limit

    def test_the_curves_are_refined_all_the_same(self, name: str) -> None:
        refined, plain = scan(name, refine=True), scan(name)
        assert len(refined.points) > len(plain.points) + 5

    def test_the_summary_counts_them_in_their_curve(self, name: str) -> None:
        """... as the plot and the file hold them: a curve of 24 points was
        told as one of 9, those the refinement works between."""
        run = scan(name, refine=True)
        assert sum(curve["points"] for curve in run.curves) == len(run.points) == run.total

    def test_no_point_is_added_past_the_end_of_its_curve(
            self, name: str) -> None:
        """The anode goes up a curve to its end and turns back; whatever is
        read after that is read below it."""
        run = scan(name, refine=True)
        turned = 0
        for ug1 in run.statuses():
            read = [p["ua"] for p in run.readings if abs(p["ug1"] - ug1) < GRID_OFF_V]
            back = next((i for i, (one, then) in enumerate(zip(read, read[1:]), 1)
                         if then < one - UA_READBACK_V), None)
            if back is None:
                continue
            turned += 1
            assert max(read[back:]) <= max(read[:back]) + UA_READBACK_V, ug1
        assert turned >= 5


class TestACurveTheLimitDoesNotCut:

    def test_it_stays_on_the_grid_to_the_end_of_the_range(self) -> None:
        run = scan(TIED)
        whole = [ug1 for ug1, status in run.statuses().items()
                 if status == CURVE_STATUS_COMPLETED]
        assert len(whole) >= 2, run.statuses()
        for ug1 in whole:
            curve = run.of_grid(ug1)
            assert all(_on_the_grid(p) for p in curve), ug1
            assert _grid_ua(curve[-1]) == 300
            assert len(curve) == round(300.0 / UA_STEP)


class TestThePentodeScreen:

    def test_the_screen_power_stays_at_its_limit(self) -> None:
        run = scan(PENTODE)
        worst = max(_pg2(point) for point in run.readings)
        # the forecast can miss by a hair, and the measured check then
        # ends the curve: one percent over, not the tenth it was
        assert worst <= 1.01 * run.pg2_limit
        assert max(_pg2(p) for p in scan(PENTODE, forecast=False).readings
                   ) > 1.08 * run.pg2_limit

    def test_a_curve_whose_screen_would_be_over_at_its_entry_is_not_started(
            self) -> None:
        with_it, without = scan(PENTODE), scan(PENTODE, forecast=False)
        refused = [ug1 for ug1, status in with_it.statuses().items()
                   if status == CURVE_STATUS_PG2_FIRST]
        assert len(refused) == 1
        ug1 = refused[0]

        def read_at(run: Run) -> List[Dict]:
            return [p for p in run.readings if abs(p["ug1"] - ug1) < GRID_OFF_V]

        # without the forecast the tube was put there to find out
        assert read_at(without)
        assert max(_pg2(p) for p in read_at(without)) > without.pg2_limit
        assert read_at(with_it) == []
        # and the curves after it, with the grid opened further, are not
        # tried either
        later = [status for grid, status in with_it.statuses().items()
                 if grid > ug1]
        assert later and set(later) == {CURVE_STATUS_ABORTED}

    def test_the_curves_entered_from_above_enter_under_the_limit(self) -> None:
        """Each curve after the first that the limit cuts used to enter at
        the last safe anode voltage of the curve before it — with the grid
        opened one step further, over the limit."""
        with_it, without = scan(PENTODE), scan(PENTODE, forecast=False)
        over = [p for p in without.readings if _pa(p) > without.pa_limit]
        assert len(over) >= 2
        assert [p for p in with_it.readings if _pa(p) > with_it.pa_limit] == []
