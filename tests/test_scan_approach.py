"""A supply walked to a target in sub-steps: the walk itself, the upper
estimate that decides when a walk may be skipped, and the places in the
three sweeps that use them.

The tubes here are power laws above a cut-off — the shape that makes a
straight-line estimate read low — with the anode and the screen limits
each made the binding one in turn.
"""
from __future__ import annotations

import math
from dataclasses import fields, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from lm19.calibration import CalibrationData, rest_bias
from lm19.scan import approach, sweepers
from lm19.scan.approach import (
    ANODE_WALK,
    BLIND_STEP_PART_CLOSE,
    CLOSE_TO_A_LIMIT_SHARE,
    GRID_WALK,
    WalkEnd,
    WalkPlan,
    aims,
    ceilings,
    figures,
    screen_at_most,
    stride,
    walk,
)
from lm19.scan.events import (
    CURVE_STATUS_ABORTED,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_IA_BREAK,
    CURVE_STATUS_IA_FIRST,
    CURVE_STATUS_IG2_BREAK,
    CURVE_STATUS_IG2_FIRST,
    CURVE_STATUS_IG2_PREDICT,
    CURVE_STATUS_PA_FIRST,
    CURVE_STATUS_PA_PARTIAL,
    CURVE_STATUS_PG2_BREAK,
    CURVE_STATUS_PG2_FIRST,
    CURVE_STATUS_TRIPPED,
    CURVE_STATUS_USER_STOP,
    SCAN_EVENT_CURVE_DONE,
    SCAN_EVENT_PA_SWEEP_ABORT,
)
from lm19.scan.exceptions import _BreakSweep, _SkipPoint
from lm19.scan.forecast import (
    ANODE_AIM_SHARE,
    SCREEN_AIM_SHARE,
    CROSSES_IA,
    CROSSES_IG2,
    CROSSES_PA,
    CROSSES_PG2,
    Limits,
    grown_over_grid,
    over_grid,
)
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.scan.sweepers import (
    _SweepCtx,
    _sweep_triode,
    _sweep_ug2_independent,
    _sweep_ug2_track,
)
from lm19.scan.transition import Outputs

_MW_PER_W = 1000.0
UA = "ua"
UG1 = "ug1"
UG2 = "ug2"
READ = "read"
REST = rest_bias(None)

# limits of the pentode the laws below stand for
PA_W = 14.4
PG2_W = 2.4
ANODE_BOUND = Limits(pa_w=PA_W, pg2_w=PG2_W)


def pentode(ug1: float, ua: float, ug2: float, *, perveance: float = 2.0,
            cutoff: float = -14.0, screen_share: float = 0.12,
            ) -> Tuple[float, float]:
    """(Ia, Ig2) in mA of a tube that follows a 3/2-power law above its
    cut-off. The screen takes a fixed share of the cathode current above
    the knee and more of it as the anode falls below the screen."""
    drive = max(0.0, ug1 - cutoff + (ug2 - 250.0) / 20.0)
    cathode = perveance * drive ** 1.5
    share = screen_share
    if ug2 > 0 and ua < ug2:
        share = min(0.9, screen_share * (1.0 + 4.0 * (1.0 - ua / ug2) ** 2))
    if ug2 <= 0:
        share = 0.0
    return cathode * (1.0 - share), cathode * share


class Bench:
    """One supply and the tube behind it: notes every command and every
    reading, in order."""

    def __init__(self, law: Callable[[float], Dict], start: float) -> None:
        self.law = law
        self.at = start
        self.commands: List[float] = []
        self.readings: List[Dict] = []
        self.fail_read_at: Optional[int] = None

    def settle(self, value: float) -> float:
        self.commands.append(value)
        self.at = value
        return value

    def read(self) -> Optional[Dict]:
        if self.fail_read_at is not None and (
                len(self.readings) + 1 == self.fail_read_at):
            self.fail_read_at = None
            return None
        point = dict(self.law(self.at))
        self.readings.append(point)
        return point

    def sub_steps(self, start: float) -> List[float]:
        places = [start] + self.commands
        return [round(abs(b - a), 6) for a, b in zip(places, places[1:])]


def grid_law(ua: float = 250.0, ug2: float = 250.0,
             **tube: float) -> Callable[[float], Dict]:
    def law(ug1: float) -> Dict:
        ia, ig2 = pentode(ug1, ua, ug2, **tube)
        return {"ua": ua, "ug1": ug1, "ug2": ug2, "ia": ia, "ig2": ig2}
    return law


def anode_law(ug1: float, ug2: float = 250.0,
              **tube: float) -> Callable[[float], Dict]:
    def law(ua: float) -> Dict:
        ia, ig2 = pentode(ug1, ua, ug2, **tube)
        return {"ua": ua, "ug1": ug1, "ug2": ug2, "ia": ia, "ig2": ig2}
    return law


def grid_for_pa(share: float, **tube: float) -> float:
    """The grid bias at which the anode power is ``share`` of its limit,
    at 250 V on anode and screen."""
    low, high = -24.0, 0.0
    for _ in range(60):
        middle = (low + high) / 2.0
        ia, _ = pentode(middle, 250.0, 250.0, **tube)
        if 250.0 * ia / _MW_PER_W < share * PA_W:
            low = middle
        else:
            high = middle
    return round(low, 3)


def walked(bench: Bench, target: float, limits: Limits = ANODE_BOUND,
           plan: WalkPlan = GRID_WALK, **more: Any) -> WalkEnd:
    return walk(start=bench.at, target=target, settle=bench.settle,
                read=bench.read, limits=limits, plan=plan, **more)


def worst(bench: Bench, limits: Limits) -> Tuple[float, float]:
    """The highest anode and screen power read, as shares of the limits."""
    return (max(figures(p)[CROSSES_PA] for p in bench.readings)
            / limits.pa_w,
            max(figures(p)[CROSSES_PG2] for p in bench.readings)
            / limits.pg2_w if limits.pg2_w > 0 else 0.0)


# ── the walk ───────────────────────────────────────────────────────────

class TestTheSubSteps:

    def test_a_tube_cut_off_is_walked_in_growing_sub_steps_up_to_the_cap(
            self) -> None:
        bench = Bench(grid_law(cutoff=-10.0), REST)
        end = walked(bench, -16.0)
        assert end.reached and end.at == -16.0
        # each twice the one before up to the cap of two volts; the last
        # two and a quarter volts in two equal halves, not as a full
        # sub-step and a short remainder
        assert bench.sub_steps(REST) == [0.25, 0.5, 1.0, 2.0, 2.0, 1.125,
                                         1.125]
        assert end.steps == 7

    def test_a_stretch_of_up_to_two_sub_steps_is_halved(self) -> None:
        """Between one and two sub-steps left: two equal ones — never a
        sub-step longer than the cap, and no short remainder."""
        bench = Bench(grid_law(cutoff=-6.0), REST)
        walked(bench, REST + 1.0)       # 0.25, then 0.75 left with 0.5 cap
        assert bench.sub_steps(REST) == [0.25, 0.375, 0.375]
        exact = Bench(grid_law(cutoff=-6.0), REST)
        walked(exact, REST + 0.75)      # 0.25, then exactly one cap left
        assert exact.sub_steps(REST) == [0.25, 0.5]
        longer = Bench(grid_law(cutoff=-6.0), REST)
        walked(longer, REST + 1.5)      # 0.25, then 1.25 left: over two caps
        assert longer.sub_steps(REST) == [0.25, 0.5, 0.75]

    def test_every_sub_step_is_read_before_the_next(self) -> None:
        bench = Bench(grid_law(), REST)
        walked(bench, -8.0)
        # one reading where it stood, then one after every command
        assert len(bench.readings) == len(bench.commands) + 1
        assert [p["ug1"] for p in bench.readings[1:]] == bench.commands

    def test_a_reading_of_the_start_is_not_taken_again(self) -> None:
        bench = Bench(grid_law(), -12.0)
        known = bench.law(-12.0)
        walked(bench, -11.0, before=known)
        assert len(bench.readings) == len(bench.commands)

    def test_two_halves_are_not_taken_where_the_readings_allow_less(
            self) -> None:
        """A stretch of one to two sub-steps is halved only when the
        readings allow a whole sub-step: near a limit the room they leave
        is what counts."""
        start = grid_for_pa(0.80)
        bench = Bench(grid_law(), start)
        here = bench.law(start)
        # a walk that came here with a sub-step of one volt and a steep
        # rise: the anode power climbs four watts a volt
        came = WalkEnd(reached=True, at=start, last=here, taken=1.0,
                       rise={CROSSES_PA: 4.0, CROSSES_PG2: 0.0,
                             CROSSES_IG2: 0.0, CROSSES_IA: 0.0})
        walked(bench, start + 3.0, before=here, after=came)
        # two caps of 2 V would make it 1.5 V; the aim leaves
        # (0.95 - 0.80) x 14.4 W / (2 x 4 W/V) = 0.27 V
        assert bench.sub_steps(start)[0] == pytest.approx(0.27, abs=0.01)

    def test_in_the_dark_the_anode_goes_ten_volts_at_a_time(self) -> None:
        """A tube that draws nothing gives no rise to bound a sub-step
        with: the one that finds its current must be short whatever the
        ones before it grew to."""
        cut_off = anode_law(-13.0, ug2=0.0)       # no screen: no current
        bench = Bench(cut_off, 50.0)
        walked(bench, 150.0, Limits(pa_w=PA_W), ANODE_WALK)
        assert all(approach.is_dark(p) for p in bench.readings)
        assert max(bench.sub_steps(50.0)) == ANODE_WALK.dark_step
        assert bench.sub_steps(50.0)[:2] == [5.0, 10.0]

    def test_out_of_the_dark_the_sub_steps_grow_again(self) -> None:
        lit = anode_law(grid_for_pa(0.3))
        bench = Bench(lit, 50.0)
        walked(bench, 250.0, Limits(pa_w=10 * PA_W), ANODE_WALK)
        assert not any(approach.is_dark(p) for p in bench.readings)
        assert max(bench.sub_steps(50.0)) > ANODE_WALK.dark_step

    def test_the_grid_has_no_shorter_sub_step_for_the_dark(self) -> None:
        assert GRID_WALK.dark_step is None
        assert ANODE_WALK.dark_step < ANODE_WALK.max_step

    def test_dark_is_both_currents_next_to_nothing(self) -> None:
        dark = approach.DARK_CURRENT_MA
        assert approach.is_dark({"ia": dark / 2, "ig2": dark / 2})
        assert not approach.is_dark({"ia": dark * 2, "ig2": 0.0})
        assert not approach.is_dark({"ia": 0.0, "ig2": dark * 2})
        assert approach.is_dark({"ia": 0.0})

    def test_near_a_limit_the_sub_steps_shrink(self) -> None:
        bench = Bench(grid_law(), REST)
        walked(bench, grid_for_pa(1.2))
        steps = bench.sub_steps(REST)
        assert max(steps) == GRID_WALK.max_step
        assert steps[-1] < 0.5 and min(steps) < 0.3

    def test_a_walk_carried_on_does_not_start_small_again(self) -> None:
        bench = Bench(grid_law(cutoff=-6.0), REST)
        first = walked(bench, -20.0)
        taken = len(bench.commands)
        walked(bench, -16.0, before=first.last, after=first)
        carried = bench.sub_steps(REST)[taken:]
        # it goes on from the last sub-step of the walk before it and
        # takes its four volts in two
        assert bench.sub_steps(REST)[taken - 1] == 1.125
        assert carried == [2.0, 2.0]
        assert carried[0] > GRID_WALK.first_step

    def test_without_it_the_next_walk_starts_from_its_first_sub_step(
            self) -> None:
        bench = Bench(grid_law(cutoff=-6.0), REST)
        first = walked(bench, -20.0)
        taken = len(bench.commands)
        walked(bench, -16.0, before=first.last)
        assert bench.sub_steps(REST)[taken] == GRID_WALK.first_step

    def test_a_short_last_bit_to_a_target_does_not_end_the_way_on(
            self) -> None:
        """A target reached by half a volt of the anode: twice that is less
        than any sub-step worth taking, and the next walk ended where it
        began, the tube far from its limit."""
        bench = Bench(anode_law(grid_for_pa(0.3)), 100.0)
        there = walked(bench, 105.5, plan=ANODE_WALK)
        assert bench.sub_steps(100.0) == [2.75, 2.75]
        short = replace(there, taken=0.5)
        end = walked(bench, 125.0, plan=ANODE_WALK, before=there.last,
                     after=short)
        assert end.reached
        assert bench.sub_steps(100.0)[2] == ANODE_WALK.min_step

    def test_a_stride_is_one_sub_step(self) -> None:
        bench = Bench(grid_law(), -12.0)
        end = walked(bench, -9.0, plan=stride(3.0, GRID_WALK),
                     before=bench.law(-12.0))
        assert end.reached and bench.commands == [-9.0]
        assert end.last is not None and end.last["ug1"] == -9.0


# a target the tube can have, one between the aim and the limit, and
# ones it cannot — by the share of the anode limit they stand for
UNDER_THE_AIM, PAST_THE_AIM, OVER_THE_LIMIT = 0.6, 0.975, 1.3


class TestWhereAWalkEnds:

    def test_a_target_under_the_aims_is_reached(self) -> None:
        bench = Bench(grid_law(), REST)
        target = grid_for_pa(UNDER_THE_AIM)
        end = walked(bench, target)
        assert end.reached and end.at == target and end.stopped_by is None
        assert end.last is not None and end.last["ug1"] == target
        assert worst(bench, ANODE_BOUND)[0] <= UNDER_THE_AIM + 0.01

    def test_a_target_between_the_aim_and_the_limit_is_reached(self) -> None:
        bench = Bench(grid_law(), REST)
        target = grid_for_pa(PAST_THE_AIM)
        end = walked(bench, target)
        assert end.reached and end.at == target
        anode, _ = worst(bench, ANODE_BOUND)
        assert ANODE_AIM_SHARE < anode <= 1.0

    def test_a_target_over_the_limit_is_not_reached_and_nothing_is_over(
            self) -> None:
        bench = Bench(grid_law(), REST)
        end = walked(bench, grid_for_pa(OVER_THE_LIMIT))
        assert not end.reached and end.stopped_by == CROSSES_PA
        assert not end.measured_over and not end.interrupted
        assert worst(bench, ANODE_BOUND)[0] <= 1.0

    def test_it_then_rests_under_the_aim_and_close_to_it(self) -> None:
        bench = Bench(grid_law(), REST)
        end = walked(bench, grid_for_pa(OVER_THE_LIMIT))
        assert end.last is not None
        rest = figures(end.last)[CROSSES_PA] / PA_W
        assert 0.85 <= rest <= ANODE_AIM_SHARE
        # the supply stands where that reading was taken
        assert bench.at == end.at == end.last["ug1"]

    def test_past_the_aim_and_still_short_it_comes_back_under_it(
            self) -> None:
        """The walk goes on past the aim towards a target that may lie
        under the limit; finding it does not, it returns."""
        bench = Bench(grid_law(), REST)
        end = walked(bench, grid_for_pa(1.02))
        assert not end.reached
        beyond = [p for p in bench.readings
                  if figures(p)[CROSSES_PA] > ANODE_AIM_SHARE * PA_W]
        assert beyond, "the walk never went past its aim"
        assert all(figures(p)[CROSSES_PA] <= PA_W for p in beyond)
        assert figures(end.last)[CROSSES_PA] <= ANODE_AIM_SHARE * PA_W
        assert bench.commands[-1] == end.at < beyond[-1]["ug1"]

    @pytest.mark.parametrize("limits, binding", [
        (Limits(pa_w=PA_W, pg2_w=0.6), CROSSES_PG2),
        (Limits(pa_w=PA_W, ig2_ma=2.4), CROSSES_IG2),
    ])
    def test_the_screen_stops_a_walk_as_the_anode_does(
            self, limits: Limits, binding: str) -> None:
        """The same tube with a screen limit low enough to bind first:
        the walk names it, rests under ITS aim, and reads nothing over
        it."""
        bench = Bench(grid_law(), REST)
        end = walked(bench, grid_for_pa(0.9), limits)
        assert not end.reached and end.stopped_by == binding
        ceiling = limits.pg2_w if binding == CROSSES_PG2 else limits.ig2_ma
        read = [figures(p)[binding] for p in bench.readings]
        assert max(read) <= ceiling
        rest = figures(end.last)[binding] / ceiling
        assert 0.75 <= rest <= SCREEN_AIM_SHARE

    def test_the_screen_keeps_the_wider_margin(self) -> None:
        assert SCREEN_AIM_SHARE < ANODE_AIM_SHARE < 1.0

    def test_each_power_is_figured_with_its_own_voltage(self) -> None:
        """Anode and screen stand at different voltages on purpose: the
        screen power is the screen's volts times the screen's current."""
        point = {"ua": 100.0, "ug2": 250.0, "ia": 30.0, "ig2": 4.0}
        assert figures(point) == {CROSSES_PA: 3.0, CROSSES_PG2: 1.0,
                                  CROSSES_IG2: 4.0, CROSSES_IA: 30.0}
        assert approach.over(point, Limits(pg2_w=0.9)) == CROSSES_PG2
        assert approach.over(point, Limits(pg2_w=1.1)) is None

    def test_every_limit_that_can_be_set_has_its_figure_and_ceiling(
            self) -> None:
        """A limit a walk does not figure is a limit it does not hold:
        the fields of ``Limits`` are the source, not a list kept here."""
        every = Limits(**{f.name: 10.0 for f in fields(Limits)})
        point = {"ua": 100.0, "ug2": 250.0, "ia": 30.0, "ig2": 4.0}
        assert len(ceilings(every)) == len(fields(Limits))
        assert set(ceilings(every)) == set(figures(point))
        for field_ in fields(Limits):
            alone = Limits(**{field_.name: 10.0})
            assert len(ceilings(alone)) == 1, field_.name

    def test_the_anode_current_of_the_instrument_is_a_limit_too(
            self) -> None:
        """30 mA at 100 V is 3 W — far under an anode power of 12 W, and
        over an anode current of 25 mA all the same."""
        point = {"ua": 100.0, "ug2": 250.0, "ia": 30.0, "ig2": 4.0}
        assert approach.over(point, Limits(pa_w=12.0, ia_ma=25.0)) == (
            CROSSES_IA)
        assert approach.over(point, Limits(pa_w=12.0, ia_ma=30.0)) is None
        # the anode's share of a limit, not the screen's
        assert aims(Limits(ia_ma=200.0)) == {
            CROSSES_IA: pytest.approx(200.0 * ANODE_AIM_SHARE)}

    def test_what_a_reading_is_over_is_told_as_a_share_of_each_limit(
            self) -> None:
        point = {"ua": 100.0, "ug2": 250.0, "ia": 30.0, "ig2": 4.0}
        limits = Limits(pa_w=2.0, pg2_w=0.8, ig2_ma=5.0, ia_ma=24.0)
        assert approach.excess(point, limits) == {
            CROSSES_PA: pytest.approx(1.5),
            CROSSES_PG2: pytest.approx(1.25),
            CROSSES_IA: pytest.approx(1.25)}
        assert approach.excess(point, Limits(pa_w=3.0, ia_ma=30.0)) == {}
        assert approach.excess(point, Limits()) == {}

    def test_a_limit_that_is_not_set_stops_nothing(self) -> None:
        bench = Bench(grid_law(), REST)
        end = walked(bench, -2.0, Limits())
        assert end.reached
        assert worst(bench, ANODE_BOUND)[0] > 1.2

    def test_walking_down_the_anode_the_screen_is_what_stops_it(
            self) -> None:
        """Down a curve the anode power falls and the screen takes more:
        the walk goes the other way and still stops short."""
        limits = Limits(pg2_w=PG2_W)
        bench = Bench(anode_law(grid_for_pa(0.5)), 250.0)
        end = walked(bench, 25.0, limits, ANODE_WALK)
        assert not end.reached and end.stopped_by == CROSSES_PG2
        assert 25.0 < end.at < 250.0
        # every sub-step goes down; only the last command may come back
        # up, to the point the walk rests at
        going = bench.commands[:-1]
        assert going == sorted(going, reverse=True) and len(going) >= 3
        assert bench.commands[-1] == end.at
        # figured here, with the screen's own voltage: the anode stands
        # far below it for most of the way
        screen = [p["ug2"] * p["ig2"] / _MW_PER_W for p in bench.readings]
        assert max(screen) <= PG2_W
        assert max(screen) > 0.8 * PG2_W
        rest = end.last["ug2"] * end.last["ig2"] / _MW_PER_W
        assert rest <= SCREEN_AIM_SHARE * PG2_W


class TestTheFirstSubStepCloseToALimit:
    """It is taken before any rise is known. A tube that stands close to a
    limit already takes a part of it: five volts of the anode carried a steep
    triode from 93 % of its limit to 106 %."""

    # one limit at a time, and what a reading has to show to stand at it
    LIMITS = {CROSSES_PA: Limits(pa_w=10.0), CROSSES_PG2: Limits(pg2_w=2.0),
              CROSSES_IG2: Limits(ig2_ma=8.0), CROSSES_IA: Limits(ia_ma=40.0)}

    @staticmethod
    def _standing(share: float) -> Callable[[float], Dict]:
        """A tube at ``share`` of each of them that rises with nothing."""
        def law(at: float) -> Dict:
            return {"ua": 250.0, "ug1": -7.0, "ug2": 250.0,
                    "ia": 40.0 * share, "ig2": 8.0 * share}
        return law

    @pytest.mark.parametrize("plan", (GRID_WALK, ANODE_WALK), ids=("grid", "anode"))
    @pytest.mark.parametrize("limit", sorted(LIMITS))
    def test_is_a_quarter_of_it(self, limit: str, plan: WalkPlan) -> None:
        far, close = (Bench(self._standing(CLOSE_TO_A_LIMIT_SHARE + by), 0.0)
                      for by in (-0.01, 0.01))
        for bench, first in ((far, plan.first_step),
                             (close, plan.first_step * BLIND_STEP_PART_CLOSE)):
            end = walked(bench, 4 * plan.first_step, self.LIMITS[limit], plan)
            assert end.reached
            assert bench.sub_steps(0.0)[0] == pytest.approx(first)

    @pytest.mark.parametrize("plan", (GRID_WALK, ANODE_WALK), ids=("grid", "anode"))
    def test_but_not_where_the_rise_is_known(self, plan: WalkPlan) -> None:
        """The curves before tell how fast the tube rises there: that bounds
        the step, and a quarter of it would be a reading for nothing."""
        bench = Bench(self._standing(CLOSE_TO_A_LIMIT_SHARE + 0.1), 0.0)
        known = WalkEnd(reached=True, at=0.0,
                        rise=dict.fromkeys(figures(bench.law(0.0)), 0.0))
        assert walked(bench, 4 * plan.first_step, self.LIMITS[CROSSES_PA], plan,
                      after=known).reached
        assert bench.sub_steps(0.0)[0] == pytest.approx(plan.first_step)

    def test_is_no_shorter_than_the_supply_can_be_set_to(self) -> None:
        bench = Bench(self._standing(0.9), 0.0)
        plan = WalkPlan(first_step=2.0, min_step=1.0, max_step=10.0,
                        resolution=1.0)
        walked(bench, 10.0, self.LIMITS[CROSSES_PA], plan)
        assert bench.sub_steps(0.0)[:2] == [1.0, 2.0]

    def test_the_ones_after_it_are_bounded_by_the_readings_again(self) -> None:
        """A part shorter than the shortest sub-step worth taking does not
        end the walk; one the readings leave no room for does."""
        assert ANODE_WALK.first_step * BLIND_STEP_PART_CLOSE < ANODE_WALK.min_step
        steep = Bench(lambda ua: {
            "ua": ua, "ug1": -2.0, "ug2": 0.0, "ig2": 0.0,
            "ia": 40.0 + (ua - 250.0) * 0.5}, 250.0)
        end = walked(steep, 300.0, Limits(pa_w=10.8), ANODE_WALK)
        assert not end.reached and end.stopped_by == CROSSES_PA
        assert steep.sub_steps(250.0)[0] == pytest.approx(1.25)
        assert worst(steep, Limits(pa_w=10.8))[0] <= 1.0


class TestWhatAScreenCanTakeOnTheWayDown:
    """What the anode loses goes to the screen. It can lose no more than its
    current times the share of its voltage it goes down by - and about what
    the curve read before this one lost, and its screen gained, on the same
    way: that is taken twice, and the grain of a reading over it."""

    GRAIN_MA = 0.2

    @staticmethod
    def _tube(cathode_ma: float, knee: float, share: float = 0.1,
              ) -> Callable[[float], Dict]:
        """A pentode whose anode current saturates above a knee and starts
        at nothing; the cathode gives the same whatever the anode does."""
        def law(ua: float) -> Dict:
            ia = cathode_ma * (1.0 - share) * (1.0 - math.exp(-ua / knee))
            return {"ua": ua, "ug1": -7.0, "ug2": 200.0, "ia": ia,
                    "ig2": cathode_ma - ia}
        return law

    @staticmethod
    def _read(law: Callable[[float], Dict], *anodes: float) -> List[Dict]:
        return [law(ua) for ua in anodes]

    @pytest.mark.parametrize("knee", (3.0, 15.0, 60.0))
    def test_without_a_curve_before_it_the_bound_holds_whatever_the_tube(
            self, knee: float) -> None:
        law, tightest = self._tube(50.0, knee), 0.0
        most = screen_at_most(())
        for high in (300.0, 150.0, 60.0, 25.0, 8.0, 2.0):
            for share in (0.05, 0.3, 0.7, 1.0):
                low = high * (1.0 - share)
                told, there = most(law(high), low), figures(law(low))
                assert set(told) == {CROSSES_IG2, CROSSES_PG2}
                for name, value in told.items():
                    assert there[name] <= value + 1e-9, (high, low, name)
                tightest = max(tightest, there[CROSSES_IG2] / told[CROSSES_IG2])
        assert tightest > 0.99      # ... and no wider than it has to be

    def test_the_power_is_figured_with_the_voltage_of_the_screen(self) -> None:
        told = screen_at_most(())(self._tube(50.0, 15.0)(100.0), 40.0)
        assert told[CROSSES_PG2] == pytest.approx(told[CROSSES_IG2] * 0.2)

    def test_the_curve_before_tells_where_the_knee_is(self) -> None:
        """Above it next to nothing goes over: without that curve a tenth of
        the voltage is a tenth of the current."""
        before = self._read(self._tube(40.0, 15.0), 0.0, 25.0, 50.0, 100.0, 150.0, 200.0)
        here = self._tube(50.0, 16.0)(150.0)
        alone = screen_at_most(())(here, 100.0)[CROSSES_IG2] - here["ig2"]
        with_it = screen_at_most(before)(here, 100.0)[CROSSES_IG2] - here["ig2"]
        assert alone == pytest.approx(here["ia"] / 3.0)
        assert with_it < 0.1 * alone

    def test_what_went_over_there_is_counted_by_both_electrodes(self) -> None:
        """Of a tube whose anode current falls by itself too the screen gains
        less than the anode loses: both are counted, and to the scale of the
        current read now."""
        before = [{"ua": ua, "ug1": -8.0, "ug2": 200.0, "ia": ia, "ig2": ig2}
                  for ua, ia, ig2 in ((50.0, 16.0, 3.0), (100.0, 20.0, 2.0))]
        here = {"ua": 100.0, "ug1": -7.0, "ug2": 200.0, "ia": 30.0, "ig2": 3.0}
        for low, went in ((50.0, (4.0 + 1.0) / 20.0), (75.0, (2.0 + 0.5) / 20.0)):
            told = screen_at_most(before)(here, low)[CROSSES_IG2]
            assert told == pytest.approx(3.0 + 30.0 * went + self.GRAIN_MA)

    def test_it_is_never_more_than_the_anode_can_lose(self) -> None:
        """A curve before it that gave a third of its current over on the way
        promises that much for this one too: more than the share of its
        voltage the anode goes down by it cannot lose."""
        before = [{"ua": ua, "ug1": -8.0, "ug2": 200.0, "ia": ia, "ig2": ig2}
                  for ua, ia, ig2 in ((50.0, 5.0, 17.0), (100.0, 20.0, 2.0))]
        here = {"ua": 100.0, "ug1": -7.0, "ug2": 200.0, "ia": 30.0, "ig2": 3.0}
        assert screen_at_most(before)(here, 90.0)[CROSSES_IG2] == (
            pytest.approx(3.0 + 30.0 * 0.1))

    def test_a_curve_that_rises_on_the_way_down_is_no_promise(self) -> None:
        """Readings of a flat curve go up and down by their noise: less than
        nothing went over is not a margin to spend."""
        before = [{"ua": ua, "ug1": -8.0, "ug2": 200.0, "ia": ia, "ig2": ig2}
                  for ua, ia, ig2 in ((50.0, 20.4, 1.8), (100.0, 20.0, 2.0))]
        here = {"ua": 100.0, "ug1": -7.0, "ug2": 200.0, "ia": 30.0, "ig2": 3.0}
        assert screen_at_most(before)(here, 50.0)[CROSSES_IG2] == (
            pytest.approx(3.0 + self.GRAIN_MA))

    @pytest.mark.parametrize("wider", (1.0, 1.15, 1.3))
    def test_it_holds_for_a_knee_a_little_higher_than_before(
            self, wider: float) -> None:
        """The grid is more open, the current larger and the knee higher."""
        before = self._read(self._tube(40.0, 12.0), *(5.0 * n for n in range(61)))
        law = self._tube(50.0, 12.0 * wider)
        for high in (200.0, 60.0, 40.0, 30.0, 20.0, 10.0):
            for low in (high - 2.0, high * 0.75, high * 0.5, 0.0):
                told = screen_at_most(before)(law(high), low)
                assert law(low)["ig2"] <= told[CROSSES_IG2] + 0.15, (high, low)

    @pytest.mark.parametrize("high, low", [(150.0, 20.0), (230.0, 100.0)])
    def test_where_it_was_not_read_it_says_nothing(
            self, high: float, low: float) -> None:
        """Below its last point, or above its first: there it ended at a
        limit, and the knee may be right behind."""
        before = self._read(self._tube(40.0, 15.0), 50.0, 100.0, 150.0, 200.0)
        here = self._tube(50.0, 15.0)(high)
        assert screen_at_most(before)(here, low) == screen_at_most(())(here, low)

    def test_between_its_points_it_is_read_by_a_straight_line(self) -> None:
        """... which lies under an anode curve and over a screen one: from a
        point down, sparse points promise no less than dense ones."""
        law = self._tube(40.0, 15.0)
        sparse = self._read(law, 0.0, 50.0, 100.0, 150.0)
        dense = self._read(law, *(float(n) for n in range(151)))
        for high, low in ((150.0, 70.0), (100.0, 20.0), (50.0, 30.0), (50.0, 10.0)):
            here = law(high)
            assert (screen_at_most(sparse)(here, low)[CROSSES_IG2]
                    >= screen_at_most(dense)(here, low)[CROSSES_IG2] - 1e-9)

    def test_a_curve_that_drew_nothing_says_nothing(self) -> None:
        before = self._read(self._tube(0.05, 15.0), 0.0, 100.0, 200.0)
        here = self._tube(50.0, 15.0)(150.0)
        assert screen_at_most(before)(here, 50.0) == screen_at_most(())(here, 50.0)

    def test_without_a_voltage_or_a_current_there_is_nothing_to_take(
            self) -> None:
        for ua, ia in ((0.0, 5.0), (100.0, 0.0), (100.0, -0.02)):
            here = {"ua": ua, "ug2": 200.0, "ia": ia, "ig2": 1.0}
            assert screen_at_most(())(here, 0.0)[CROSSES_IG2] == 1.0

    @pytest.mark.parametrize("seen", (True, False), ids=("after a curve", "the first"))
    @pytest.mark.parametrize("knee", (1.5, 4.0))
    def test_a_walk_down_to_zero_stays_under_the_limit(
            self, knee: float, seen: bool) -> None:
        """The readings before the knee show a screen that rises by nothing:
        a walk that believes them takes the last step whole."""
        limits = Limits(pg2_w=2.4)
        law = self._tube(20.0, knee)
        assert figures(law(0.0))[CROSSES_PG2] > 1.5 * limits.pg2_w
        before = (self._read(self._tube(8.0, knee), 0.0, 25.0, 50.0)
                  if seen else ())
        believing, bounded = Bench(law, 50.0), Bench(law, 50.0)
        walked(believing, 0.0, limits, ANODE_WALK)
        end = walked(bounded, 0.0, limits, ANODE_WALK,
                     at_most=screen_at_most(before))
        assert max(figures(p)[CROSSES_PG2] for p in believing.readings) > 1.5 * 2.4
        assert max(figures(p)[CROSSES_PG2] for p in bounded.readings) <= 2.4
        assert not end.reached and end.stopped_by == CROSSES_PG2
        assert end.at < 25.0

    def test_a_walk_it_ends_at_once_names_the_screen(self) -> None:
        """With nothing measured on the way yet it is the bound alone that
        stands in it: left without a name, the end was put to the anode."""
        def law(ua: float) -> Dict:
            return {"ua": ua, "ug1": -7.0, "ug2": 250.0, "ia": 40.0, "ig2": 8.4}
        bench = Bench(law, 50.0)
        end = walked(bench, 0.0, Limits(pa_w=14.4, pg2_w=2.4), ANODE_WALK,
                     at_most=screen_at_most(()))
        assert (end.reached, end.steps, end.stopped_by) == (False, 0, CROSSES_PG2)
        assert bench.commands == []

    def test_a_steeper_rise_that_was_measured_still_counts(self) -> None:
        """Whichever is more: a tube with a dip in its anode current is not
        the one the bound is of."""
        def law(ua: float) -> Dict:         # the screen rises by itself
            return {"ua": ua, "ug1": -7.0, "ug2": 200.0, "ia": 1.0,
                    "ig2": 4.0 + (250.0 - ua) * 0.05}
        plain, bounded = Bench(law, 250.0), Bench(law, 250.0)
        walked(plain, 50.0, Limits(pg2_w=2.4), ANODE_WALK)
        walked(bounded, 50.0, Limits(pg2_w=2.4), ANODE_WALK,
               at_most=screen_at_most(()))
        assert bounded.commands == plain.commands


# tubes of different steepness and cut-off: a walk has to hold for each
TUBES = [dict(perveance=p, cutoff=c)
         for p in (3.0, 6.0, 12.0) for c in (-20.0, -14.0, -10.0)]


class TestNoReadingOfAWalkIsOverALimit:

    @pytest.mark.parametrize("tube", TUBES)
    @pytest.mark.parametrize("start", [REST, -12.0])
    def test_whatever_the_tube_and_where_it_starts(
            self, tube: Dict[str, float], start: float) -> None:
        bench = Bench(grid_law(**tube), min(start, tube["cutoff"]))
        walked(bench, 0.0)
        anode, screen = worst(bench, ANODE_BOUND)
        assert anode <= 1.0 and screen <= 1.0, (anode, screen)

    @pytest.mark.parametrize("tube", TUBES)
    def test_and_the_walk_comes_close_to_the_limit_it_stops_at(
            self, tube: Dict[str, float]) -> None:
        bench = Bench(grid_law(**tube), REST)
        end = walked(bench, 0.0)
        assert not end.reached
        assert figures(end.last)[CROSSES_PA] >= 0.8 * PA_W

    def test_one_long_jump_on_a_line_through_the_same_tube_is_far_over(
            self) -> None:
        """The control, and the reason for the walk: the line through two
        curves four volts apart, continued four volts on, promises a
        current under the limit; the tube draws far more."""
        law = grid_law(perveance=3.0)
        low, high, target = -13.0, -9.0, -5.0
        curves = [(grid, [law(grid)]) for grid in (low, high)]
        promised = over_grid(curves, "ia", 250.0, target)
        true = law(target)["ia"]
        assert promised is not None
        assert 250.0 * promised / _MW_PER_W < PA_W
        assert 250.0 * true / _MW_PER_W > 1.1 * PA_W


class TestAWalkOnNoisyReadings:
    """The instrument reads the screen current to a tenth of a milliamp
    or so. Over a sub-step of a few volts that noise is as large as the
    rise itself, and a rise that reads low would lengthen the next
    sub-step right where the limit is."""

    NOISE_MA = 0.1
    LIMITS = Limits(pg2_w=PG2_W)

    def _walk_down(self, seed: int) -> Tuple[Bench, WalkEnd, List[float]]:
        """A walk down the anode on readings with noise; third, the true
        screen power at every place the anode was taken to."""
        import random
        noise = random.Random(seed)
        true = anode_law(grid_for_pa(0.5))

        def noisy(ua: float) -> Dict:
            point = true(ua)
            point["ig2"] = max(0.0, point["ig2"] + noise.uniform(
                -self.NOISE_MA, self.NOISE_MA))
            return point

        bench = Bench(noisy, 250.0)
        end = walked(bench, 25.0, self.LIMITS, ANODE_WALK)
        places = [250.0] + bench.commands
        power = [figures(true(ua))[CROSSES_PG2] for ua in places]
        return bench, end, power

    @pytest.mark.parametrize("seed", range(12))
    def test_the_tube_is_not_taken_over_its_limit_by_a_low_reading(
            self, seed: int) -> None:
        _, end, power = self._walk_down(seed)
        assert not end.reached
        # the noise is one percent of the limit; half of it may show
        assert max(power) <= 1.005 * PG2_W, max(power)

    @pytest.mark.parametrize("seed", range(12))
    def test_and_the_walk_still_comes_close_to_the_limit(
            self, seed: int) -> None:
        _, _, power = self._walk_down(seed)
        assert max(power) >= 0.8 * PG2_W

    def test_a_rise_that_reads_low_does_not_replace_a_steeper_one(
            self) -> None:
        """Three readings: a steep rise, then a flat one that is noise.
        The next sub-step is cut by the steep one."""
        def law(ua: float) -> Dict:
            # 4 mA at the start, 6 mA five volts down, next to flat after
            ig2 = 4.0 if ua >= 250.0 else 6.0 + (245.0 - ua) * 0.001
            return {"ua": ua, "ug1": -8.0, "ug2": 250.0, "ia": 10.0,
                    "ig2": ig2}

        bench = Bench(law, 250.0)
        walked(bench, 150.0, self.LIMITS, ANODE_WALK)
        # 4 mA at 250 V, 6 mA at 245 V: 0.4 mA/V, 0.1 W/V. The limit is
        # 2.4 W, its aim 2.16 W; at 245 V the screen stands at 1.5 W, so
        # no sub-step from there may be longer than 0.66 / (2 x 0.1) V —
        # whatever the flat readings after it say.
        steps = bench.sub_steps(250.0)
        assert steps[0] == 5.0
        assert all(step <= 3.31 for step in steps[1:3]), steps


class TestAReadingOverALimit:

    @staticmethod
    def _stepped() -> Callable[[float], Dict]:
        """A tube whose current jumps where no slope could foretell it."""
        smooth = grid_law()

        def law(ug1: float) -> Dict:
            point = smooth(ug1)
            if ug1 > -9.9:
                point["ia"] *= 6.0
            return point
        return law

    def test_sends_the_supply_back_to_the_last_point_under_it(self) -> None:
        bench = Bench(self._stepped(), REST)
        end = walked(bench, -6.0)
        assert not end.reached and end.measured_over
        assert end.stopped_by == CROSSES_PA
        assert end.over_reading is not None
        assert figures(end.over_reading)[CROSSES_PA] > PA_W
        # the last command returns to the place of the reading before it
        assert bench.commands[-1] == end.at == end.last["ug1"]
        assert bench.commands[-2] == end.over_reading["ug1"] > end.at
        assert figures(end.last)[CROSSES_PA] <= PA_W

    def test_a_tube_over_its_limit_where_it_stands_is_not_moved(
            self) -> None:
        bench = Bench(grid_law(), grid_for_pa(1.3))
        end = walked(bench, -1.0)
        assert not end.reached and end.measured_over
        assert end.stopped_by == CROSSES_PA and bench.commands == []
        assert end.over_reading is end.last

    def test_a_stride_over_a_limit_is_taken_back_too(self) -> None:
        start = -12.0
        bench = Bench(grid_law(), start)
        end = walked(bench, grid_for_pa(1.3),
                     plan=stride(grid_for_pa(1.3) - start, GRID_WALK),
                     before=bench.law(start))
        assert not end.reached and end.measured_over
        assert bench.commands == [grid_for_pa(1.3), start]


class TestAWalkInterrupted:

    def test_a_run_that_is_stopped_takes_no_sub_step(self) -> None:
        bench = Bench(grid_law(), REST)
        end = walked(bench, -8.0, stopped=lambda: True)
        assert end.interrupted and not end.reached
        assert bench.commands == [] and end.stopped_by is None

    def test_a_reading_that_cannot_be_taken_ends_it(self) -> None:
        bench = Bench(grid_law(), REST)
        bench.fail_read_at = 3
        end = walked(bench, -8.0)
        assert end.interrupted and not end.reached
        assert len(bench.commands) == 2 and end.at == bench.commands[-1]

    def test_no_reading_at_the_start_ends_it_before_it_moves(self) -> None:
        bench = Bench(grid_law(), REST)
        bench.fail_read_at = 1
        end = walked(bench, -8.0)
        assert end.interrupted and bench.commands == []


# ── the upper estimate over the grid ───────────────────────────────────

class TestWhatTheScreenComesToAtTheKnee:
    """An anode far below its screen takes no more than it does, however far
    the grid opens: the rest of the cathode goes to the screen. By its own last
    two readings the screen was let on to a third over what it was told."""

    THEN = {"ug2": 250.0, "ia": 10.0, "ig2": 6.0}
    NOW = {"ug2": 250.0, "ia": 14.0, "ig2": 9.0}
    STEP_V = 1.0

    def _ahead(self, ua: float) -> float:
        """The current of the screen a grid step further on."""
        ahead = approach._by_the_law(approach._Stand(
            at=0.0, reading={"ua": ua, **self.NOW}, rise=None, taken=self.STEP_V,
            came_from={"ua": ua, **self.THEN}))
        assert ahead is not None
        return ahead(self.STEP_V)[CROSSES_IG2]

    def test_is_what_the_cathode_gives_beyond_the_anode(self) -> None:
        # the root of the current of the cathode goes on as it went: 16 mA,
        # 23, and the rest of it past the 14 that the anode keeps to
        cathode = (2.0 * 23.0 ** 0.5 - 16.0 ** 0.5) ** 2
        assert self._ahead(40.0) >= cathode - self.NOW["ia"]
        assert self._ahead(40.0) > 1.3 * self._ahead(200.0)


class TestTheEstimateByRatio:

    @staticmethod
    def _curves(grids: Tuple[float, ...], **tube: float,
                ) -> List[Tuple[float, List[Dict]]]:
        law = grid_law(**tube)
        return [(grid, [law(grid)]) for grid in grids]

    @pytest.mark.parametrize("tube", TUBES)
    @pytest.mark.parametrize("spacing", [1.0, 2.0, 4.0])
    def test_is_not_below_a_power_law(self, tube: Dict[str, float],
                                      spacing: float) -> None:
        first = tube["cutoff"] + 1.5
        grids = (first, first + spacing)
        target = first + 2 * spacing
        estimate = grown_over_grid(self._curves(grids, **tube), "ia",
                                   250.0, target)
        true = grid_law(**tube)(target)["ia"]
        assert estimate is not None and estimate >= true * 0.999

    def test_where_the_line_through_the_same_curves_is(self) -> None:
        curves = self._curves((-13.0, -9.0))
        true = grid_law()(-5.0)["ia"]
        assert over_grid(curves, "ia", 250.0, -5.0) < 0.85 * true
        assert grown_over_grid(curves, "ia", 250.0, -5.0) > true

    def test_it_covers_an_unequal_step_too(self) -> None:
        curves = self._curves((-12.0, -10.0))
        true = grid_law()(-6.0)["ia"]
        assert grown_over_grid(curves, "ia", 250.0, -6.0) >= true

    def test_near_cut_off_it_says_nothing(self) -> None:
        """A lower curve that draws next to nothing gives a ratio of
        noise — and that is where nothing may be assumed."""
        curves = self._curves((-14.5, -12.0))
        assert curves[0][1][0]["ia"] < 0.1
        assert grown_over_grid(curves, "ia", 250.0, -9.5) is None

    def test_one_curve_says_nothing(self) -> None:
        assert grown_over_grid(self._curves((-10.0,)), "ia", 250.0,
                               -8.0) is None

    def test_a_current_that_does_not_rise_is_taken_as_it_stands(
            self) -> None:
        curves = [(-10.0, [{"ua": 250.0, "ia": 8.0}]),
                  (-8.0, [{"ua": 250.0, "ia": 6.0}])]
        assert grown_over_grid(curves, "ia", 250.0, -6.0) == 6.0

    def test_it_reads_the_last_two_curves_that_reach_the_anode_voltage(
            self) -> None:
        law = grid_law()
        curves = [(-12.0, [law(-12.0)]), (-10.0, [law(-10.0)]),
                  (-8.0, [dict(law(-8.0), ua=100.0)])]
        estimate = grown_over_grid(curves, "ia", 250.0, -8.0)
        ratio = law(-10.0)["ia"] / law(-12.0)["ia"]
        assert estimate == pytest.approx(law(-10.0)["ia"] * ratio)

    def test_of_three_curves_it_reads_the_two_nearest_the_new_one(
            self) -> None:
        """The ratio of the last step, not of an earlier one: nearer to
        cut-off the ratio is larger, and an estimate made with it would
        be far too high to be of any use."""
        law = grid_law()
        curves = [(grid, [law(grid)]) for grid in (-13.0, -12.0, -11.0)]
        estimate = grown_over_grid(curves, "ia", 250.0, -10.0)
        last = law(-11.0)["ia"] / law(-12.0)["ia"]
        first = law(-12.0)["ia"] / law(-13.0)["ia"]
        assert first > 1.5 * last
        assert estimate == pytest.approx(law(-11.0)["ia"] * last)


# ── the sweeps ─────────────────────────────────────────────────────────

class Rig:
    """The three supplies and a tube: a sweep context that notes every
    command and every reading in order, with limits set."""

    def __init__(self, tube: Dict[str, float], *, stand: Tuple[float, ...],
                 pa_w: float = PA_W, pg2_w: float = 0.0, ig2_ma: float = 0.0,
                 ia_ma: float = 0.0,
                 triode: bool = False, trip_at_read: Optional[int] = None,
                 unread: Optional[Callable[[Dict[str, float]], bool]] = None,
                 screen_jump_below: Optional[float] = None,
                 unsettled: Optional[Callable[[str, float], bool]] = None,
                 ) -> None:
        self.tube = tube
        self.triode = triode
        self.now = {UA: stand[0], UG1: stand[1], UG2: stand[2]}
        self.ops: List[Tuple[str, float]] = []
        self.readings: List[Dict] = []
        self.limits = Limits(pa_w=pa_w, pg2_w=pg2_w, ig2_ma=ig2_ma,
                             ia_ma=ia_ma)
        self.trip_at_read = trip_at_read
        # where the supplies stand when one reading cannot be taken
        self.unread = unread
        # below this anode voltage the screen takes six times its share:
        # a rise no slope measured above it could foretell
        self.screen_jump_below = screen_jump_below
        # the one command of a supply that does not settle: the point it
        # was heading for is skipped
        self.unsettled = unsettled
        self.events: List[Dict] = []

    def settle(self, name: str) -> Callable[[float], float]:
        def go(value: float) -> float:
            if self.unsettled is not None and self.unsettled(name, value):
                self.unsettled = None
                raise _SkipPoint()
            self.ops.append((name, round(float(value), 4)))
            self.now[name] = float(value)
            return float(value)
        return go

    def read_point(self) -> Optional[Dict]:
        self.ops.append((READ, self.now[UA]))
        if self.trip_at_read is not None and (
                len(self.readings) + 1 == self.trip_at_read):
            self.trip_at_read = None
            self.now[UA] = self.now[UG2] = 0.0
            raise _BreakSweep(CURVE_STATUS_TRIPPED)
        if self.unread is not None and self.unread(self.now):
            self.unread = None
            return None
        screen = 0.0 if self.triode else self.now[UG2]
        ia, ig2 = pentode(self.now[UG1], self.now[UA],
                          250.0 if self.triode else screen, **self.tube)
        if (self.screen_jump_below is not None
                and self.now[UA] < self.screen_jump_below):
            ig2 *= 6.0
        if self.triode:
            # no screen: the whole cathode current is the anode's, and
            # it rises with the anode voltage
            ia = (ia + ig2) * (self.now[UA] / 250.0) ** 1.5
            ig2 = 0.0
        point = {"ua": self.now[UA], "ug1": self.now[UG1], "ug2": screen,
                 "ia": ia, "ig2": ig2, "uh": 6.3, "ih": 0.76}
        self.readings.append(point)
        return dict(point)

    def ctx(self, settings: ScanSettings, ua_values: List[float],
            ug1_values: List[float]) -> _SweepCtx:
        return _SweepCtx(
            settle_ua=self.settle(UA), settle_ug1=self.settle(UG1),
            settle_ug2=self.settle(UG2), read_point=self.read_point,
            stopped=lambda: False, progress=self.events.append, stop=None,
            settings=settings, pa_limit=self.limits.pa_w,
            pg2_limit=self.limits.pg2_w, ig2_limit=self.limits.ig2_ma,
            ua_values=list(ua_values), ug1_values=list(ug1_values),
            outputs_now=lambda: Outputs(ua=self.now[UA], ug1=self.now[UG1],
                                        ug2=self.now[UG2]),
            ia_limit=self.limits.ia_ma)

    def worst(self) -> Tuple[float, float, float]:
        """The highest Pa (W), Pg2 (W) and Ig2 (mA) among the readings."""
        return (max(figures(p)[CROSSES_PA] for p in self.readings),
                max(figures(p)[CROSSES_PG2] for p in self.readings),
                max(figures(p)[CROSSES_IG2] for p in self.readings))

    def worst_ia(self) -> float:
        """The highest anode current (mA) among the readings."""
        return max(figures(p)[CROSSES_IA] for p in self.readings)

    def grid_commands(self, ug1_from: float, ug1_to: float) -> List[float]:
        """The grid commands sent while the grid went from one curve's
        bias up to the next one's."""
        grids = [value for name, value in self.ops if name == UG1]
        start = max(i for i, value in enumerate(grids) if value == ug1_from)
        end = min(i for i, value in enumerate(grids)
                  if value == ug1_to and i > start)
        return grids[start + 1:end + 1]


def _settings(**mode: Any) -> ScanSettings:
    base: Dict[str, Any] = dict(
        ua=ScanRange(50, 250, 50), ug1=ScanRange(-12, -6, 2),
        ug2=ScanRange(0, 0, 0), uh=6.3, ih=0.0, is_triode=False,
        ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
        ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
        ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
        ia_samples=1, calibration=CalibrationData(), refine_enabled=False)
    base.update(mode)
    return ScanSettings(**base)


AT_REST = (0.0, REST, 0.0)
# a grid a manual session left open, the anode and the screen at zero
LEFT_OPEN = (0.0, -2.0, 0.0)
ANODES = [50.0, 100.0, 150.0, 200.0, 250.0]
# a scan that starts high: the first point of a curve is already hot
HIGH_ANODES = [200.0, 250.0]


def _statuses(ctx: _SweepCtx) -> Dict[float, str]:
    return {c["ug1"]: c["status"] for c in ctx.curves_summary}


class TestATriodeCurveIsEnteredByAWalk:

    TUBE = dict(perveance=2.0, cutoff=-14.0)

    def _sweep(self, grids: List[float], pa_w: float = PA_W,
               anodes: Optional[List[float]] = None,
               stand: Tuple[float, ...] = AT_REST, **more: Any,
               ) -> Tuple[Rig, _SweepCtx]:
        tester = Rig(self.TUBE, stand=stand, pa_w=pa_w, triode=True,
                        **more)
        ctx = tester.ctx(_settings(is_triode=True), anodes or ANODES, grids)
        _sweep_triode(ctx)
        return tester, ctx

    def test_the_first_curve_walks_its_grid_up_from_rest(self) -> None:
        tester, _ = self._sweep([-12.0, -10.0])
        opened = tester.ops.index((UG1, REST + 0.25))
        # the anode is brought up with the grid at rest — which does not shut
        # every tube: it is read after every 25 V — and only then is the grid
        # opened, a quarter of a volt to begin with
        assert tester.ops[:opened] == [
            (UA, 0.0), (UG1, REST), (READ, 0.0),
            (UA, 25.0), (READ, 25.0), (UA, 50.0), (READ, 50.0)]
        assert tester.ops[opened + 1] == (READ, 50.0)
        assert tester.ops[opened + 2] == (UG1, REST + 0.75)

    def test_a_grid_left_open_goes_to_rest_before_the_anode_is_placed(
            self) -> None:
        tester, _ = self._sweep([-12.0, -10.0], stand=LEFT_OPEN)
        assert tester.ops[:4] == [(UG1, REST), (UA, 0.0), (READ, 0.0),
                                  (UA, 25.0)]

    def test_a_tube_the_rest_bias_does_not_shut_is_not_taken_over_its_limit(
            self) -> None:
        """A triode of low amplification: two hundred volts of anode are a
        power over its limit under the grid at rest already. They were put on
        it in one command, and only then was it read."""
        self.TUBE = dict(perveance=2.0, cutoff=-30.0)
        tester, ctx = self._sweep([-12.0, -10.0], anodes=HIGH_ANODES, pa_w=3.0)
        assert _statuses(ctx) == {-12.0: CURVE_STATUS_PA_FIRST,
                                  -10.0: CURVE_STATUS_ABORTED}
        assert 0.8 * 3.0 < tester.worst()[0] <= 3.0
        assert {value for name, value in tester.ops if name == UG1} == {REST}

    def test_an_anode_that_comes_down_is_set_in_one_command(self) -> None:
        """From the top of the curve before, with the grid closed for it."""
        tester, _ = self._sweep([-12.0], stand=(250.0, -2.0, 0.0))
        assert tester.ops[:4] == [(UG1, REST), (UA, 50.0), (READ, 50.0),
                                  (UG1, REST + 0.25)]

    def test_a_curve_far_below_the_limit_is_entered_in_one_stride(
            self) -> None:
        tester, ctx = self._sweep([-12.0, -11.0, -10.0, -9.0], pa_w=60.0)
        assert set(_statuses(ctx).values()) == {CURVE_STATUS_COMPLETED}
        # the third curve has two before it that put it far below
        assert tester.grid_commands(-11.0, -10.0) == [-10.0]

    def test_the_second_curve_has_one_before_it_and_is_walked(self) -> None:
        tester, _ = self._sweep([-12.0, -11.0, -10.0, -9.0], pa_w=60.0)
        assert tester.grid_commands(-12.0, -11.0) == [-11.75, -11.375, -11.0]

    def test_a_walk_starts_from_what_the_curve_before_read_there(
            self) -> None:
        """The anode comes back to the first anode voltage with the grid
        still at the bias of the curve before — a point that curve has
        read. The grid is opened from that reading, with no other taken
        in between."""
        tester, _ = self._sweep([-12.0, -11.0, -10.0, -9.0], pa_w=60.0)
        first_sub_step = tester.ops.index((UG1, -11.75))
        assert tester.ops[first_sub_step - 1] == (UA, 50.0)
        assert tester.ops[first_sub_step + 1] == (READ, 50.0)

    def test_a_curve_near_the_limit_is_walked_however_many_came_before(
            self) -> None:
        """A scan that starts at a high anode voltage: the curves before
        no longer put the next one far below the limit, and its grid is
        walked there."""
        tester, ctx = self._sweep([-12.0, -10.0, -9.0, -8.0],
                                  pa_w=self.NEAR_W, anodes=HIGH_ANODES)
        walked_in = tester.grid_commands(-9.0, -8.0)
        assert len(walked_in) >= 3 and walked_in[-1] == -8.0
        # nothing read at the first anode voltage, on the way in or
        # after, is over the limit
        entered = [figures(p)[CROSSES_PA] for p in tester.readings
                   if p["ua"] == HIGH_ANODES[0]]
        assert 0.8 * self.NEAR_W < max(entered) <= self.NEAR_W
        assert _statuses(ctx)[-8.0] != CURVE_STATUS_PA_FIRST

    def test_a_curve_the_limit_stands_before_is_not_started(self) -> None:
        tester, ctx = self._sweep(self.GRIDS_TO_THE_LIMIT, pa_w=self.NEAR_W,
                                  anodes=HIGH_ANODES)
        statuses = _statuses(ctx)
        assert statuses[-6.0] == CURVE_STATUS_PA_FIRST
        assert statuses[-8.0] != CURVE_STATUS_PA_FIRST
        # nothing was read over the limit, and nothing at that bias
        assert tester.worst()[0] <= self.NEAR_W
        assert tester.worst()[0] > 0.8 * self.NEAR_W
        assert all(abs(p["ug1"] + 6.0) > 0.05 for p in tester.readings)
        # the curves after it are not tried
        assert statuses[-4.0] == CURVE_STATUS_ABORTED

    def test_a_curve_not_started_is_told_as_done_and_ends_the_sweep(
            self) -> None:
        tester, ctx = self._sweep(self.GRIDS_TO_THE_LIMIT, pa_w=self.NEAR_W,
                                  anodes=HIGH_ANODES)
        done = [e["ug1"] for e in tester.events
                if e.get("event") == SCAN_EVENT_CURVE_DONE]
        assert done == [-12.0, -10.0, -8.0, -6.0]
        aborts = [e for e in tester.events
                  if e.get("event") == SCAN_EVENT_PA_SWEEP_ABORT]
        assert len(aborts) == 1 and aborts[0]["ug1"] == -6.0
        assert [c["points"] for c in ctx.curves_summary
                if c["ug1"] == -6.0] == [0]

    def test_a_trip_on_the_way_in_is_of_that_curve_alone(self) -> None:
        """... and is called a trip: "over its power at the first point" was
        said of it, and the curves after it were given up."""
        _tester, whole = self._sweep([-12.0, -10.0])
        _tester, ctx = self._sweep([-12.0, -10.0], trip_at_read=2)
        assert _statuses(ctx) == {-12.0: CURVE_STATUS_TRIPPED,
                                  -10.0: _statuses(whole)[-10.0]}

    def test_with_no_limit_set_nothing_is_walked(self) -> None:
        tester, ctx = self._sweep([-12.0, -10.0], pa_w=0.0)
        grids = [value for name, value in tester.ops if name == UG1]
        assert grids == [-12.0, -10.0]

    def test_after_a_curve_that_was_not_read_the_next_starts_from_rest(
            self) -> None:
        """A reading that could not be taken leaves the grid part of the
        way to a curve. Nothing was read with it there, so the next curve
        does not walk on from it: its grid goes to rest first."""
        tester, ctx = self._sweep(
            [-12.0, -11.0, -10.0], pa_w=60.0,
            unread=lambda now: -12.0 < now[UG1] < -11.0)
        assert _statuses(ctx)[-11.0] == CURVE_STATUS_USER_STOP
        assert _statuses(ctx)[-10.0] == CURVE_STATUS_COMPLETED
        grids = [value for name, value in tester.ops if name == UG1]
        stuck = grids.index(-11.75)
        assert grids[stuck + 1] == REST
        # and from there it is walked, not jumped
        assert grids[stuck + 2] == REST + 0.25

    # At 200 V on the anode this tube dissipates 0.8, 2.3, 4.2 and 6.5 W
    # at -12, -10, -8 and -6 V: with the limit below, -8 V is near it
    # and -6 V is over it.
    NEAR_W = 5.0
    GRIDS_TO_THE_LIMIT = [-12.0, -10.0, -8.0, -6.0, -4.0]


class TestAStepUpACurveThatCannotBeEstimated:
    """A step up a curve is taken on a forecast — when there is one. A
    curve of one point with no curve before it reaching that far, or a
    curve still at cut-off, gives none: such a step is walked."""

    TUBE = dict(perveance=2.0, cutoff=-14.0)

    def _triode(self, grids: List[float], pa_w: float,
                anodes: Optional[List[float]] = None,
                ) -> Tuple[Rig, _SweepCtx]:
        tester = Rig(self.TUBE, stand=AT_REST, pa_w=pa_w, triode=True)
        ctx = tester.ctx(_settings(is_triode=True), anodes or ANODES, grids)
        tester.kept = _sweep_triode(ctx)
        return tester, ctx

    @staticmethod
    def _anodes_of(tester: Rig, ug1: float) -> List[float]:
        """The anode commands sent while the grid stood at a curve's
        bias, after its first point."""
        out: List[float] = []
        at_bias = False
        for name, value in tester.ops:
            if name == UG1:
                at_bias = value == ug1
            elif name == UA and at_bias:
                out.append(value)
        return out

    def test_the_first_curve_has_none_before_it_and_is_walked_up(
            self) -> None:
        tester, ctx = self._triode([-10.0], pa_w=60.0)
        assert _statuses(ctx)[-10.0] == CURVE_STATUS_COMPLETED
        anodes = self._anodes_of(tester, -10.0)
        # 50 V is its first point; towards 100 V it starts with a
        # sub-step of five volts, not with the whole step
        assert anodes[:2] == [50.0, 50.0 + approach.ANODE_WALK.first_step]
        # ...and from the reading the curve took at 50 V, not another one
        first_sub_step = tester.ops.index((UA, 55.0))
        assert tester.ops[first_sub_step - 2:first_sub_step] == [
            (UA, 50.0), (READ, 50.0)]
        # every point of the grid is on the curve, the sub-steps are not
        assert [p["ua"] for p in tester.kept] == ANODES
        assert ctx.curves_summary[0]["points"] == len(ANODES)

    def test_a_walk_that_carries_on_costs_one_command_a_step(self) -> None:
        """Once its sub-steps have grown to the length of a step of the
        grid, each further step is one command and one reading."""
        tester, _ = self._triode([-10.0], pa_w=60.0)
        anodes = self._anodes_of(tester, -10.0)
        assert anodes[-2:] == [200.0, 250.0]
        # four steps of 50 V: three sub-steps into the first, then two
        # equal halves once, then whole steps
        assert len(anodes) <= 1 + 3 + 2 + 2

    def test_a_curve_at_cut_off_is_walked_step_after_step(self) -> None:
        """A curve that draws next to nothing gives no estimate at any
        of its points: every step of it is walked, ten volts at a time —
        and each walk carries on from the one before instead of starting
        again with five volts."""
        tester, ctx = self._triode([-13.9], pa_w=60.0)
        assert _statuses(ctx)[-13.9] == CURVE_STATUS_COMPLETED
        assert all(approach.is_dark(p) for p in tester.kept)
        up = [ua for ua in self._anodes_of(tester, -13.9) if ua > 50.0]
        lengths = [round(b - a, 3) for a, b in zip([50.0] + up, up)]
        # into the first step: 5, 10, 10, 10 and two halves of the rest
        assert lengths[:6] == [5.0, 10.0, 10.0, 10.0, 7.5, 7.5]
        # every later step of 50 V: five sub-steps of ten, none of five
        assert lengths[6:] == [10.0] * 15
        assert [p["ua"] for p in tester.kept] == ANODES

    def test_the_next_curve_has_one_before_it_and_is_taken_by_steps(
            self) -> None:
        tester, ctx = self._triode([-10.0, -9.0], pa_w=60.0)
        assert _statuses(ctx)[-9.0] == CURVE_STATUS_COMPLETED
        # entered at 50 V, then one command per point of the grid
        anodes = self._anodes_of(tester, -9.0)
        assert [ua for ua in anodes if ua > 50.0] == ANODES[1:]

    def test_a_walk_up_ends_the_curve_where_it_comes_to_rest(self) -> None:
        """The first curve of a scan that starts high: its second point
        would be over the limit. The curve ends short of it, on a point
        off the grid that is kept, and nothing is read over the limit."""
        limit = 5.0
        tester, ctx = self._triode([-8.0], pa_w=limit, anodes=HIGH_ANODES)
        assert _statuses(ctx)[-8.0] == CURVE_STATUS_PA_PARTIAL
        read = [figures(p)[CROSSES_PA] for p in tester.readings]
        assert max(read) <= limit
        assert max(read) > 0.85 * limit
        assert [p["ua"] for p in tester.kept][0] == 200.0
        assert len(tester.kept) == 2
        assert 200.0 < tester.kept[1]["ua"] < 250.0
        # the point kept is the reading where the anode now stands — the
        # place the walk came back to, not the furthest it went
        assert tester.kept[1]["ua"] == tester.now[UA]
        assert tester.kept[1] in tester.readings
        assert max(p["ua"] for p in tester.readings) >= tester.now[UA]
        assert ctx.curves_summary[0]["points"] == 2

    def test_a_walk_up_that_cannot_move_adds_no_point(self) -> None:
        """The first point of the curve already stands between the aim
        of a walk and the limit: there is no sub-step to take from it.
        The curve ends on that point — once."""
        at_200 = Rig(self.TUBE, stand=AT_REST, triode=True)
        at_200.now.update({UA: 200.0, UG1: -8.0})
        first = figures(at_200.read_point())[CROSSES_PA]
        tester, ctx = self._triode([-8.0], pa_w=first / 0.97,
                                   anodes=HIGH_ANODES)
        assert _statuses(ctx)[-8.0] == CURVE_STATUS_PA_PARTIAL
        assert [p["ua"] for p in tester.kept] == [200.0]
        assert ctx.curves_summary[0]["points"] == 1
        assert all(value <= 200.0 for name, value in tester.ops
                   if name == UA)

    def _tied(self, **limits: float) -> Tuple[Rig, _SweepCtx]:
        tester = Rig(self.TUBE, stand=AT_REST, **limits)
        ctx = tester.ctx(_settings(ug2_track_ua=True, ug2_offset=0.0),
                         ANODES, [-10.0])
        tester.kept = _sweep_ug2_track(ctx)
        return tester, ctx

    def test_a_tied_screen_follows_every_sub_step_of_the_way_up(
            self) -> None:
        tester, ctx = self._tied(pa_w=60.0, pg2_w=6.0)
        assert _statuses(ctx)[-10.0] == CURVE_STATUS_COMPLETED
        first_sub_step = tester.ops.index((UA, 55.0))
        assert tester.ops[first_sub_step + 1] == (UG2, 55.0)
        assert tester.ops[first_sub_step + 2][0] == READ
        assert [p["ua"] for p in tester.kept] == ANODES

    @pytest.mark.parametrize("offset", [0.0, 100.0])
    def test_on_the_way_back_the_screen_goes_down_first(self, offset: float) -> None:
        """A walk that read over a limit takes them back: the anode went
        first, and the screen stood above it."""
        tester = Rig(dict(perveance=2.0, cutoff=-14.0), stand=(200.0, REST, 200.0 + offset))
        ctx = tester.ctx(_settings(ug2=ScanRange(0, 0, 0)), ANODES, [-12.0])
        settle = sweepers._anode_and_its_screen(ctx, lambda ua: ua + offset)
        settle(150.0)
        assert tester.ops == [(UG2, 150.0 + offset), (UA, 150.0)]
        settle(175.0)
        assert tester.ops[2:] == [(UA, 175.0), (UG2, 175.0 + offset)]

    def test_a_tied_walk_carries_on_too(self) -> None:
        """This tube is cut off until its screen passes 170 V: up to
        there the anode goes ten volts at a time, and once it conducts
        the walk carries on in longer sub-steps instead of starting from
        five volts at every point of the grid."""
        tester, _ = self._tied(pa_w=60.0, pg2_w=6.0)
        up = [value for name, value in tester.ops
              if name == UA and value > 50.0]
        lengths = [b - a for a, b in zip([50.0] + up, up)]
        dark = [length for ua, length in zip(up, lengths) if ua <= 170.0]
        assert max(dark) <= approach.ANODE_WALK.dark_step
        assert up[-1] == 250.0
        # the two points of the grid above 170 V in sub-steps longer than
        # the first one of a fresh walk
        lit = [length for ua, length in zip(up, lengths) if ua > 200.0]
        assert lit and min(lit) > approach.ANODE_WALK.first_step

    def test_a_tied_walk_up_is_ended_by_the_screen_as_by_the_anode(
            self) -> None:
        """Where the screen follows the anode its power climbs with it:
        the screen limit ends the way up, and the curve is told so."""
        # the least a screen is allowed among the tubes known (an EF86)
        limit = 0.2
        tester, ctx = self._tied(pa_w=60.0, pg2_w=limit)
        assert _statuses(ctx)[-10.0] == CURVE_STATUS_PG2_BREAK
        assert tester.worst()[1] <= limit
        assert tester.worst()[1] > 0.8 * limit
        assert len(tester.kept) >= 2

    def _own_screen(self, grid: float, level: float, **limits: float,
                    ) -> Tuple[Rig, _SweepCtx]:
        tester = Rig(self.TUBE, stand=AT_REST, **limits)
        ctx = tester.ctx(_settings(ug2=ScanRange(level, level, 0)), ANODES,
                         [grid])
        tester.kept = _sweep_ug2_independent(ctx)
        return tester, ctx

    def test_the_way_up_a_curve_with_its_own_screen_is_walked_too(
            self) -> None:
        """The first curve of a screen level climbs from the level
        upwards with no curve before it."""
        tester, _ = self._own_screen(-6.0, 150.0, pa_w=60.0, pg2_w=6.0)
        up = [value for name, value in tester.ops
              if name == UA and value > 150.0]
        assert up[0] == 150.0 + approach.ANODE_WALK.first_step
        assert up[-1] == 250.0 and len(up) <= 3 + 2
        assert {150.0, 200.0, 250.0} <= {p["ua"] for p in tester.kept}

    def test_the_way_up_a_screen_level_carries_on_through_the_dark(
            self) -> None:
        """The same on a curve with its own screen supply that is still
        cut off: two steps of 50 V above the level, the second walked on
        from the first."""
        tester, ctx = self._own_screen(-13.9, 150.0, pa_w=60.0, pg2_w=6.0)
        up = [value for name, value in tester.ops
              if name == UA and value > 150.0]
        lengths = [round(b - a, 3) for a, b in zip([150.0] + up, up)]
        assert lengths == [5.0, 10.0, 10.0, 10.0, 7.5, 7.5] + [10.0] * 5

    def test_on_the_way_up_a_screen_of_its_own_stands_in_no_ones_way(
            self) -> None:
        """Above the screen voltage the screen takes less with every
        volt: a screen that stands close under its limit where the curve
        is entered does not end the way up."""
        probe = Rig(self.TUBE, stand=AT_REST)
        probe.now.update({UA: 150.0, UG1: -6.0, UG2: 150.0})
        at_entry = figures(probe.read_point())[CROSSES_PG2]
        tester, ctx = self._own_screen(-6.0, 150.0, pa_w=60.0,
                                       pg2_w=at_entry / 0.94)
        assert {150.0, 200.0, 250.0} <= {p["ua"] for p in tester.kept}
        assert tester.worst()[1] <= at_entry / 0.94


class TestATiedCurveIsEnteredByAWalk:

    TUBE = dict(perveance=2.0, cutoff=-14.0)
    # With screen and anode at 200 V the screen of this tube takes 0.09,
    # 0.31 and 0.62 W (0.4, 1.6 and 3.1 mA) at -10, -8 and -6 V.
    GRIDS = [-12.0, -10.0, -8.0, -6.0, -4.0]

    def _sweep(self, grids: List[float],
               anodes: Optional[List[float]] = None,
               stand: Tuple[float, ...] = AT_REST, **limits: float,
               ) -> Tuple[Rig, _SweepCtx]:
        tester = Rig(self.TUBE, stand=stand, **limits)
        ctx = tester.ctx(_settings(ug2_track_ua=True, ug2_offset=0.0),
                         anodes or ANODES, grids)
        _sweep_ug2_track(ctx)
        return tester, ctx

    def test_the_first_curve_places_anode_and_screen_then_walks_the_grid(
            self) -> None:
        tester, _ = self._sweep([-12.0, -10.0])
        opened = tester.ops.index((UG1, REST + 0.25))
        # both go up together under the grid at rest, the anode ahead
        assert tester.ops[:opened] == [
            (UA, 0.0), (UG2, 0.0), (UG1, REST), (READ, 0.0),
            *(step for ua in (25.0, 50.0)
              for step in ((UA, ua), (UG2, ua), (READ, ua)))]

    def test_a_grid_left_open_goes_to_rest_before_anode_and_screen(
            self) -> None:
        tester, _ = self._sweep([-12.0, -10.0], stand=LEFT_OPEN)
        assert tester.ops[:5] == [
            (UG1, REST), (UA, 0.0), (UG2, 0.0), (READ, 0.0), (UA, 25.0)]

    def test_a_screen_left_low_under_a_high_anode_goes_up_with_it(self) -> None:
        """A manual session left 250 V on the anode and none on the screen:
        the screen of the first point is not put on in one command."""
        tester, _ = self._sweep([-12.0], anodes=HIGH_ANODES, pa_w=60.0,
                                stand=(250.0, REST, 0.0))
        first = tester.ops.index((READ, 200.0))
        screens = [value for name, value in tester.ops[:first] if name == UG2]
        assert screens[0] == 0.0 and screens[-1] == 200.0
        assert max(b - a for a, b in zip(screens, screens[1:])) <= 25.0

    def test_both_come_down_in_one_command(self) -> None:
        tester, _ = self._sweep([-12.0], stand=(250.0, -2.0, 250.0))
        assert tester.ops[:5] == [(UG1, REST), (UG2, 50.0), (UA, 50.0),
                                  (READ, 50.0), (UG1, REST + 0.25)]

    def test_a_tube_the_rest_bias_does_not_shut_is_not_taken_over_its_limit(
            self) -> None:
        # (cut off at -32 V with 200 V on both)
        self.TUBE = dict(perveance=2.0, cutoff=-40.0)
        tester, ctx = self._sweep([-12.0, -10.0], anodes=HIGH_ANODES, pa_w=60.0,
                                  pg2_w=0.4)
        assert _statuses(ctx) == {-12.0: CURVE_STATUS_PG2_FIRST,
                                  -10.0: CURVE_STATUS_ABORTED}
        assert 0.7 * 0.4 < tester.worst()[1] <= 0.4
        assert {value for name, value in tester.ops if name == UG1} == {REST}

    def test_the_screen_limit_can_be_what_stands_before_a_curve(
            self) -> None:
        tester, ctx = self._sweep(self.GRIDS, anodes=HIGH_ANODES,
                                  pa_w=60.0, pg2_w=0.5)
        statuses = _statuses(ctx)
        assert statuses[-6.0] == CURVE_STATUS_PG2_FIRST
        assert statuses[-4.0] == CURVE_STATUS_ABORTED
        assert 0.25 < tester.worst()[1] <= 0.5

    def test_and_so_can_the_screen_current(self) -> None:
        tester, ctx = self._sweep(self.GRIDS, anodes=HIGH_ANODES,
                                  pa_w=60.0, ig2_ma=2.5)
        statuses = _statuses(ctx)
        assert statuses[-6.0] == CURVE_STATUS_IG2_FIRST
        assert statuses[-4.0] == CURVE_STATUS_ABORTED
        assert 1.2 < tester.worst()[2] <= 2.5


class TestACurveWithItsOwnScreenSupply:

    TUBE = dict(perveance=2.0, cutoff=-14.0)
    LEVEL = 250.0

    def _sweep(self, grids: List[float],
               stand: Tuple[float, ...] = AT_REST, **more: Any,
               ) -> Tuple[Rig, _SweepCtx]:
        tester = Rig(self.TUBE, stand=stand, **more)
        ctx = tester.ctx(
            _settings(ug2=ScanRange(self.LEVEL, self.LEVEL, 0)),
            ANODES, grids)
        _sweep_ug2_independent(ctx)
        return tester, ctx

    def test_a_level_starts_with_the_grid_at_rest(self) -> None:
        tester, _ = self._sweep([-12.0, -10.0], pg2_w=PG2_W)
        opened = tester.ops.index((UG1, REST + 0.25))
        # the screen comes up under the grid at rest, which does not shut
        # every tube, with a reading after every 25 V; the grid is opened
        # from the last of them
        assert tester.ops[:opened] == [
            (UA, self.LEVEL), (UG2, 0.0), (UG1, REST), (READ, self.LEVEL),
            *(step for ug2 in range(25, 251, 25)
              for step in ((UG2, float(ug2)), (READ, self.LEVEL)))]

    def test_a_grid_left_open_is_closed_to_rest_before_the_level_is_set(
            self) -> None:
        tester, _ = self._sweep([-12.0, -10.0], pg2_w=PG2_W,
                                stand=LEFT_OPEN)
        assert tester.ops[:5] == [
            (UG1, REST), (UA, self.LEVEL), (UG2, 0.0), (READ, self.LEVEL),
            (UG2, 25.0)]

    def test_no_reading_is_over_either_limit(self) -> None:
        tester, _ = self._sweep([-12.0, -10.0, -8.0, -6.0, -4.0],
                                pg2_w=PG2_W)
        anode, screen, _ = tester.worst()
        assert anode <= PA_W and screen <= PG2_W
        assert anode > 0.85 * PA_W and screen > 0.7 * PG2_W

    def test_the_anode_is_walked_down_where_its_power_stands_in_the_way(
            self) -> None:
        """A curve the anode power keeps out at the entry anode voltage
        is entered lower: the anode goes down between two stretches of
        the grid's walk, in sub-steps."""
        # at -3 V this tube dissipates 16 W at 250 V on the anode and
        # 12.6 W at 200 V; the screen limit is set out of the way
        tester, ctx = self._sweep([-12.0, -8.0, -3.0], pg2_w=6.0)
        assert _statuses(ctx)[-3.0] not in (CURVE_STATUS_PA_FIRST,
                                            CURVE_STATUS_ABORTED)
        grids = [i for i, (name, value) in enumerate(tester.ops)
                 if name == UG1 and -8.0 < value <= -3.0]
        between = tester.ops[grids[0]:grids[-1]]
        anode_moves = [value for name, value in between if name == UA]
        assert anode_moves, "the entry was not lowered"
        assert anode_moves == sorted(anode_moves, reverse=True)
        assert anode_moves[-1] == 200.0
        # the anode went down in sub-steps, each read
        assert anode_moves[0] == self.LEVEL - ANODE_WALK.first_step
        assert tester.worst()[0] <= PA_W
        # the grid was at its bias only with the anode lowered
        at_bias = [p["ua"] for p in tester.readings if p["ug1"] == -3.0]
        assert at_bias and max(at_bias) < self.LEVEL

    @pytest.mark.parametrize("pg2_w, came_to", [(2.1, LEVEL), (PG2_W, 200.0)],
                             ids=["it is not taken there", "it is, in vain"])
    def test_where_the_screen_forbids_the_lower_entry_it_is_not_started(
            self, pg2_w: float, came_to: float) -> None:
        """The same curve with the screen limit in force. The anode power
        stops the grid on its way, and one grid point down the screen could
        take more than its limit: the anode stays where it is. With a little
        more room for the screen it is taken there, and then the screen
        stands in the way of the grid. The curve is not started."""
        tester, ctx = self._sweep([-12.0, -8.0, -3.0], pg2_w=pg2_w)
        assert _statuses(ctx)[-3.0] == CURVE_STATUS_PG2_FIRST
        opened = next(i for i, (name, value) in enumerate(tester.ops)
                      if name == UG1 and value > -8.0)
        assert min(ua for name, ua in tester.ops[opened:] if name == READ) == came_to
        anode, screen, _ = tester.worst()
        assert ANODE_AIM_SHARE * PA_W < anode <= PA_W and screen <= pg2_w

    def test_where_the_screen_stands_in_the_way_the_curve_is_not_started(
            self) -> None:
        tester, ctx = self._sweep([-12.0, -10.0, -8.0, -6.0, -4.0],
                                  pg2_w=0.5)
        statuses = _statuses(ctx)
        assert CURVE_STATUS_PG2_FIRST in statuses.values()
        assert tester.worst()[1] <= 0.5

    def test_the_way_down_is_walked_and_ends_short_of_the_screen_limit(
            self) -> None:
        tester, ctx = self._sweep([-12.0, -10.0], pg2_w=0.6)
        assert tester.worst()[1] <= 0.6
        assert set(_statuses(ctx).values()) & {CURVE_STATUS_PG2_BREAK}
        # readings were taken between the points of the grid on the way
        # down, and none of them is among the points of the curve
        off_grid = [p for p in tester.readings
                    if p["ug1"] in (-12.0, -10.0)
                    and p["ua"] not in ANODES]
        assert off_grid

    def test_every_way_down_is_bounded_by_the_curve_before_it(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The one right before: its knee is the nearest to that of the curve
        under way. The first one of a level has none."""
        told: List[Tuple[float, ...]] = []
        real = sweepers.screen_at_most
        monkeypatch.setattr(sweepers, "screen_at_most", lambda before: (
            told.append(tuple(sorted({p["ug1"] for p in before}))), real(before))[1])
        self._sweep([-12.0, -10.0, -8.0], pg2_w=PG2_W)
        assert told == [(), (-12.0,), (-10.0,)]

    @pytest.mark.parametrize("grids, pg2_w", [
        ([-12.0, -10.0], PG2_W), ([-12.0, -8.0, -3.0], 6.0)],
        ids=["down a curve", "down to where a curve is entered"])
    def test_no_walk_of_the_anode_down_goes_without_it(
            self, monkeypatch: pytest.MonkeyPatch, grids: List[float],
            pg2_w: float) -> None:
        down: List[Any] = []
        real = sweepers.walk

        def seen(**how: Any) -> WalkEnd:
            if how["target"] < how["start"]:        # (the grid is walked up)
                down.append(how.get("at_most"))
            return real(**how)

        monkeypatch.setattr(sweepers, "walk", seen)
        self._sweep(grids, pg2_w=pg2_w)
        assert down and None not in down

    @pytest.mark.parametrize("bound_ma, rise, told_ma", [
        (7.5, None, 7.5), (7.5, 0.01, 7.5), (2.0, 0.2, 5.0)],
        ids=["nothing measured yet", "the bound is more", "the rise is more"])
    def test_its_end_is_told_by_the_current_there_may_be(
            self, bound_ma: float, rise: Optional[float], told_ma: float) -> None:
        """The last reading is 1 mA, far below any limit: told by it the end
        of the curve had no reason."""
        gone = WalkEnd(reached=False, at=100.0, stopped_by=CROSSES_IG2,
                       last={"ua": 100.0, "ia": 20.0, "ig2": 1.0},
                       rise=None if rise is None else {CROSSES_IG2: rise})
        reason, told = sweepers._down_walk_ended(
            gone, 80.0, lambda _point, _ua: {CROSSES_IG2: bound_ma})
        assert reason == sweepers._BREAK_IG2_PREDICT
        assert (told["ua"], told["ig2"]) == (80.0, pytest.approx(told_ma))

    def test_a_screen_current_limit_ends_the_way_down_as_predicted(
            self) -> None:
        tester, ctx = self._sweep([-12.0, -10.0], ig2_ma=2.0)
        assert tester.worst()[2] <= 2.0
        assert CURVE_STATUS_IG2_PREDICT in _statuses(ctx).values()

    def test_with_no_screen_limit_the_way_down_is_taken_in_whole_steps(
            self) -> None:
        tester, ctx = self._sweep([-12.0], pa_w=60.0)
        down = [value for name, value in tester.ops
                if name == UA and value < self.LEVEL]
        # (50 V of the grid are two of the longest steps the settings allow)
        assert down == [225.0, 200.0, 175.0, 150.0, 125.0, 100.0, 75.0, 50.0]

    def test_no_step_down_is_commanded_before_it_is_asked_about(
            self) -> None:
        """After the way up the anode lands back on the entry point,
        which this curve has read; the first command below it is the
        first small sub-step of a walk, not a whole step of the grid."""
        tester, _ = self._sweep([-12.0], pg2_w=PG2_W)
        ops = tester.ops
        top = max(i for i, op in enumerate(ops) if op == (UA, 250.0))
        # the entry point is not read a second time before the way down
        assert ops[top + 1] == (UA, self.LEVEL - ANODE_WALK.first_step)
        assert ops[top + 2][0] == READ

    def test_far_from_the_limit_the_way_down_costs_a_reading_a_step(
            self) -> None:
        """The walk down is carried on from step to step: once its
        sub-steps have grown to the length of a step, each step is one
        command and one reading."""
        tester, ctx = self._sweep([-12.0], pg2_w=6.0)
        assert _statuses(ctx)[-12.0] == CURVE_STATUS_COMPLETED
        ops = tester.ops
        top = max(i for i, op in enumerate(ops) if op == (UA, 250.0))
        down = [value for name, value in ops[top + 1:] if name == UA]
        # eight steps of 25 V from 250 V to 50 V
        assert down[-1] == 50.0 and len(down) <= 8 + 5
        lengths = [a - b for a, b in zip(down, down[1:])]
        assert lengths[-4:] == [25.0, 25.0, 25.0, 25.0]

    @pytest.mark.parametrize("limits, status, binding", [
        (dict(pg2_w=1.0), CURVE_STATUS_PG2_BREAK, CROSSES_PG2),
        (dict(ig2_ma=4.0), CURVE_STATUS_IG2_BREAK, CROSSES_IG2),
    ])
    def test_a_reading_over_the_screen_limit_takes_the_anode_back_up(
            self, limits: Dict[str, float], status: str,
            binding: str) -> None:
        """A screen current that jumps where no slope could foretell it:
        the sub-step that finds it is the last one down, the anode goes
        back to the point before it, and the curve is told as broken by
        a MEASURED excess — not as one that rested short of the limit."""
        tester, ctx = self._sweep([-12.0], pa_w=60.0,
                                  screen_jump_below=170.0, **limits)
        assert _statuses(ctx)[-12.0] == status
        ceiling = limits.get("pg2_w", limits.get("ig2_ma"))
        over = [p for p in tester.readings if figures(p)[binding] > ceiling]
        assert len(over) == 1 and over[0]["ua"] < 170.0
        anodes = [value for name, value in tester.ops if name == UA]
        assert anodes[-2] == over[0]["ua"]
        assert anodes[-1] > 170.0
        # no point under the jump is among the points of the curve
        assert ctx.curves_summary[0]["points"] >= 2


class TestAScreenIsBroughtUpUnderTheRestBias:
    """That bias does not shut every tube. With the screen at 300 V an ECL82
    took twice the power of its anode there, for four seconds, before
    anything had been read."""

    # cut off at -30 V with 250 V on the screen, at -32.5 V with 300
    OPEN = dict(perveance=2.0, cutoff=-30.0)
    SHUT = dict(perveance=2.0, cutoff=-14.0)

    @staticmethod
    def _sweep(tube: Dict[str, float], levels: ScanRange, grids: List[float],
               stand: Tuple[float, ...] = AT_REST, **more: Any,
               ) -> Tuple[Rig, _SweepCtx]:
        tester = Rig(tube, stand=stand, **more)
        ctx = tester.ctx(_settings(ug2=levels), [*ANODES, 300.0], grids)
        tester.kept = _sweep_ug2_independent(ctx)
        return tester, ctx

    @staticmethod
    def _curves(ctx: _SweepCtx) -> List[Tuple[float, float, str]]:
        return [(c["ug2"], c["ug1"], c["status"]) for c in ctx.curves_summary]

    def test_no_step_of_it_goes_unread(self) -> None:
        tester, _ = self._sweep(self.SHUT, ScanRange(200.0, 300.0, 50.0),
                                [-12.0, -10.0], pg2_w=PG2_W)
        raised = [(at, value) for at, (name, value) in enumerate(tester.ops)
                  if name == UG2]
        assert [value for _, value in raised][:9] == [
            0.0, *(25.0 * step for step in range(1, 9))]
        # ... the next level from where the one before left it
        assert [value for _, value in raised][9:] == [200.0, 225.0, 250.0,
                                                      250.0, 275.0, 300.0]
        for at, value in raised:
            assert tester.ops[at + 1][0] in (READ, UG1), value
            grid = [v for name, v in tester.ops[:at] if name == UG1]
            assert value == 0.0 or grid[-1] == REST

    def test_the_anode_is_lowered_where_its_power_stands_in_the_way(self) -> None:
        """At 250 V on the anode this one is over its power before the screen
        is at 250 V; at 150 V it is not, and the level is measured there."""
        tester, ctx = self._sweep(self.OPEN, ScanRange(250.0, 250.0, 0.0),
                                  [-24.0, -22.0], pa_w=6.0, pg2_w=4.0)
        assert tester.worst()[0] <= 6.0
        before = tester.ops.index((UG2, 250.0))
        anode = [value for name, value in tester.ops[:before] if name == UA]
        assert anode[0] == 250.0 and anode[-1] < 250.0
        assert _statuses(ctx)[-24.0] != CURVE_STATUS_PA_FIRST
        assert any(p["ug1"] == REST for p in tester.kept)
        # the anode goes no higher for the first curve than it was lowered to
        opened = [value for name, value in tester.ops[before:] if name == UA]
        assert opened[0] == anode[-1]

    def test_a_level_out_of_reach_is_not_started_nor_the_ones_above(self) -> None:
        tester, ctx = self._sweep(self.OPEN, ScanRange(150.0, 300.0, 50.0),
                                  [-24.0, -20.0], pg2_w=0.5, pa_w=60.0)
        told = self._curves(ctx)
        missed = [level for level, grid, status in told
                  if grid == -24.0 and status == CURVE_STATUS_PG2_FIRST]
        assert len(missed) == 1 and missed[0] in (200.0, 250.0)
        assert all(status == CURVE_STATUS_ABORTED for level, grid, status in told
                   if level > missed[0] or (level == missed[0] and grid > -24.0))
        assert len(told) == 8
        # ... and the screen stays where its walk came to rest, under its limit
        screens = [value for name, value in tester.ops if name == UG2]
        assert screens[-1] < missed[0] and 0.7 * 0.5 < tester.worst()[1] <= 0.5

    def test_a_screen_left_above_the_level_comes_down_to_it(self) -> None:
        tester, _ = self._sweep(self.SHUT, ScanRange(100.0, 100.0, 0.0), [-12.0],
                                stand=(250.0, -2.0, 250.0), pg2_w=PG2_W)
        assert tester.ops[:4] == [(UG1, REST), (UG2, 100.0), (UA, 100.0),
                                  (READ, 100.0)]
        assert (UG2, 100.0) not in tester.ops[4:]

    def test_after_a_trip_in_the_level_it_is_brought_up_the_same_way(self) -> None:
        """The protection took it off in the first curve: the second brings it
        back step by step, and is measured on the level, not at 0 V."""
        whole, _ = self._sweep(self.SHUT, ScanRange(250.0, 250.0, 0.0),
                               [-12.0, -10.0], pg2_w=PG2_W)
        first = next(i for i, p in enumerate(whole.readings, 1) if p["ug1"] == -12.0)
        tester, ctx = self._sweep(self.SHUT, ScanRange(250.0, 250.0, 0.0),
                                  [-12.0, -10.0], pg2_w=PG2_W, trip_at_read=first + 3)
        assert self._curves(ctx)[0][2] == CURVE_STATUS_TRIPPED
        again = [value for name, value in tester.ops if name == UG2]
        steps = [0.0, *(25.0 * step for step in range(1, 11))]
        assert again == steps * 2
        kept = [p for p in tester.kept if p["ug1"] == -10.0]
        assert kept and all(p["ug2"] == 250.0 for p in kept)

    def test_one_that_is_broken_off_on_the_way_up_is_set_by_the_first_curve(
            self) -> None:
        tester, ctx = self._sweep(self.SHUT, ScanRange(250.0, 250.0, 0.0),
                                  [-12.0, -10.0], pg2_w=PG2_W, trip_at_read=4)
        assert CURVE_STATUS_TRIPPED not in _statuses(ctx).values()
        assert {p["ug2"] for p in tester.kept} == {250.0}

    def test_a_reading_missed_on_the_way_is_tried_again_by_the_next_curve(
            self) -> None:
        """No limit stood in its way: the level above is measured too."""
        tester, ctx = self._sweep(
            self.SHUT, ScanRange(200.0, 250.0, 50.0), [-12.0, -10.0], pg2_w=PG2_W,
            unread=lambda now: now[UG2] == 100.0)
        told = self._curves(ctx)
        assert [(level, grid) for level, grid, _ in told] == [
            (200.0, -12.0), (200.0, -10.0), (250.0, -12.0), (250.0, -10.0)]
        assert told[0][2] == CURVE_STATUS_USER_STOP
        assert {(p["ug2"], p["ug1"]) for p in tester.kept} == {
            (200.0, -10.0), (250.0, -12.0), (250.0, -10.0)}


class TestAnEntryTheCurveBeforeDoesNotReach:
    """It was cut short above it. The anode comes down there with the grid at
    its rest bias, and where that does not shut the tube the screen takes what
    the anode gives up: an ECL82 went to 124 % of its screen in one command."""

    @staticmethod
    def _enter(cutoff: float, pg2_w: float, ua_from: float = 250.0,
               ) -> Tuple[Rig, WalkEnd]:
        tester = Rig(dict(perveance=2.0, cutoff=cutoff, screen_share=0.2),
                     stand=(ua_from, -22.0, 250.0), pa_w=60.0, pg2_w=pg2_w)
        ctx = tester.ctx(_settings(ug2=ScanRange(250.0, 250.0, 0)), ANODES, [-22.0, -20.0])
        before = [dict(ua=ua, ug1=-22.0, ug2=250.0, ia=10.0, ig2=3.0) for ua in (200.0, 250.0)]
        return tester, sweepers._open_the_grid(
            ctx, ug1=-20.0, ua=100.0, ug2=250.0, curves=[(-22.0, before)])

    def test_is_come_down_to_under_the_limit_of_the_screen(self) -> None:
        tester, end = self._enter(cutoff=-32.0, pg2_w=2.4)
        assert not end.reached and end.stopped_by == CROSSES_PG2
        assert 0.7 * 2.4 < tester.worst()[1] <= 2.4
        assert tester.ops[0] == (UG1, REST)
        # ... and the grid is not opened there
        assert {value for name, value in tester.ops if name == UG1} == {REST}

    def test_that_way_is_bounded_by_the_curve_before_it(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A flat curve above the knee says nothing of the knee: what the
        screen can take there is told by the curve that was there."""
        real, down = sweepers.walk, []

        def seen(**how: Any) -> WalkEnd:
            bound = how.pop("at_most", None)
            if how["target"] < how["start"]:        # (the grid is walked up)
                down.append(bound)
            return real(**how)

        monkeypatch.setattr(sweepers, "walk", seen)
        monkeypatch.setattr(sweepers, "screen_at_most",
                            lambda before: [(p["ug1"], p["ua"]) for p in before])
        self._enter(cutoff=-14.0, pg2_w=2.4)
        assert down == [[(-22.0, 200.0), (-22.0, 250.0)]]

    def test_a_tube_that_is_shut_is_there_in_a_few_steps(self) -> None:
        tester, end = self._enter(cutoff=-14.0, pg2_w=2.4)
        assert end.reached and end.at == -20.0
        down = [value for name, value in tester.ops if name == UA]
        assert down[-1] == 100.0 and len(down) <= 7

    def test_one_below_it_goes_up_as_ever(self) -> None:
        tester, end = self._enter(cutoff=-14.0, pg2_w=2.4, ua_from=50.0)
        assert end.reached
        up = [value for name, value in tester.ops if name == UA]
        assert up == sorted(up) and up[-1] == 100.0

    def test_without_a_limit_of_the_screen_it_is_set(self) -> None:
        tester, end = self._enter(cutoff=-14.0, pg2_w=0.0)
        assert end.reached and tester.ops[:2] == [(UG1, REST), (UA, 100.0)]


class TestTheFirstStepOfACurveKnowsTheRise:
    """Two curves before it read the tube at the anode voltage it is entered
    at: how fast it rises there is known, and the first sub-step of the grid is
    not a blind one."""

    @staticmethod
    def _steps(grids: List[float], pg2_w: float) -> Rig:
        # a steep screen: 6 mA/V of it, 1.5 W at 250 V
        tester = Rig(dict(perveance=4.0, cutoff=-6.0, screen_share=0.3),
                     stand=AT_REST, pg2_w=pg2_w, pa_w=60.0)
        ctx = tester.ctx(_settings(ug2=ScanRange(250.0, 250.0, 0)), HIGH_ANODES, grids)
        tester.kept = _sweep_ug2_independent(ctx)
        return tester

    def test_it_is_no_longer_than_that_rise_allows(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: List[Any] = []
        real = sweepers.walk

        def walk_seen(**how: Any) -> WalkEnd:
            seen.append(how)
            return real(**how)

        monkeypatch.setattr(sweepers, "walk", walk_seen)
        tester = self._steps([-5.0, -4.5, -4.0, -3.5], pg2_w=6.0)
        into = [how for how in seen if how["target"] in (-4.5, -4.0, -3.5)]
        assert [how["after"] is None for how in into] == [True, False, False]
        rise = into[-1]["after"].rise
        read = {grid: next(p for p in tester.kept
                           if p["ug1"] == grid and p["ua"] == 250.0)
                for grid in (-4.5, -4.0)}
        for name in rise:
            assert rise[name] == pytest.approx(
                (figures(read[-4.0])[name] - figures(read[-4.5])[name]) / 0.5)
        # nothing is known of how far the next step may go but that
        assert into[-1]["after"].taken is None

    def test_a_screen_close_to_its_limit_is_not_taken_over_it(self) -> None:
        """It stood at 77 % and a quarter of a volt more was 10 % over."""
        limit_w = 1.1
        tester = self._steps([-5.0, -4.5, -4.0, -3.5], pg2_w=limit_w)
        entry = [figures(p)[CROSSES_PG2] for p in tester.readings
                 if p["ug1"] == -4.0 and p["ua"] == 250.0]
        assert 0.7 * limit_w < max(entry)
        assert max(figures(p)[CROSSES_PG2] for p in tester.readings) <= limit_w


class TestTheAnodeCurrentTheInstrumentMeasuresUpTo:
    """A run keeps the tube under a share of the anode current the
    instrument measures up to: past the top of that range the instrument
    trips and the run is over. The anode power is set out of the way in
    every sweep here, so that what ends a curve is the current alone."""

    TUBE = dict(perveance=2.0, cutoff=-14.0)
    # As a triode this tube draws 4.0, 11.4, 21.0, 32.4 and 45.3 mA at
    # -6 V on the grid and 50 … 250 V on the anode; at -8 V it draws
    # 21.0 mA at 200 V and 29.4 mA at 250 V; at -10 V, 16 mA at most.
    IA_MA = 25.0
    FAR_W = 60.0

    def _triode(self, grids: List[float],
                anodes: Optional[List[float]] = None, **more: Any,
                ) -> Tuple[Rig, _SweepCtx]:
        limits = dict(pa_w=self.FAR_W, ia_ma=self.IA_MA)
        limits.update(more)
        tester = Rig(self.TUBE, stand=AT_REST, triode=True, **limits)
        ctx = tester.ctx(_settings(is_triode=True), anodes or ANODES, grids)
        tester.kept = _sweep_triode(ctx)
        return tester, ctx

    def test_a_curve_ends_under_it_and_is_told_by_its_own_status(
            self) -> None:
        tester, ctx = self._triode([-12.0, -10.0, -8.0, -6.0])
        statuses = _statuses(ctx)
        assert statuses[-12.0] == CURVE_STATUS_COMPLETED
        assert statuses[-10.0] == CURVE_STATUS_COMPLETED
        assert statuses[-8.0] == CURVE_STATUS_IA_BREAK
        assert statuses[-6.0] == CURVE_STATUS_IA_BREAK
        assert 0.85 * self.IA_MA < tester.worst_ia() <= self.IA_MA
        # the anode power had nothing to say here
        assert tester.worst()[0] < 0.25 * self.FAR_W
        assert all(p["ia"] <= self.IA_MA for p in tester.kept)

    def test_a_curve_it_stands_before_is_not_started(self) -> None:
        tester, ctx = self._triode([-12.0, -10.0, -8.0, -6.0, -4.0],
                                   anodes=HIGH_ANODES)
        statuses = _statuses(ctx)
        assert statuses[-8.0] == CURVE_STATUS_IA_BREAK
        assert statuses[-6.0] == CURVE_STATUS_IA_FIRST
        assert statuses[-4.0] == CURVE_STATUS_ABORTED
        assert 0.8 * self.IA_MA < tester.worst_ia() <= self.IA_MA
        assert all(abs(p["ug1"] + 6.0) > 0.05 for p in tester.readings)
        assert [c["points"] for c in ctx.curves_summary
                if c["ug1"] == -6.0] == [0]

    def test_with_this_limit_alone_the_grid_is_walked_all_the_same(
            self) -> None:
        tester, _ = self._triode([-12.0, -10.0], pa_w=0.0)
        opened = tester.ops.index((UG1, REST + 0.25))
        assert tester.ops[opened - 1] == tester.ops[opened + 1] == (READ, 50.0)

    def test_a_step_that_cannot_be_estimated_is_walked_under_it(
            self) -> None:
        """One curve, one point at 200 V, no curve before it: the step
        to 250 V — where the tube would draw 29.4 mA — is walked, and the
        walk holds the current as it holds the power."""
        tester, ctx = self._triode([-8.0], anodes=HIGH_ANODES)
        assert _statuses(ctx)[-8.0] == CURVE_STATUS_IA_BREAK
        assert 0.9 * self.IA_MA < tester.worst_ia() <= self.IA_MA
        # the curve ends on the point the walk came to rest at: under the
        # share of the limit a walk aims for, and close to it
        last = tester.kept[-1]
        assert 200.0 < last["ua"] < 250.0
        aim = ANODE_AIM_SHARE * self.IA_MA
        assert 0.9 * aim < last["ia"] <= aim

    def test_a_reading_over_it_behind_the_forecast_ends_the_curve(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An estimate can miss. With the forecast letting every step
        through, the reading that is over ends the curve where it is."""
        monkeypatch.setattr(sweepers, "_forecast_step",
                            lambda *a, **k: (None, None))
        tester, ctx = self._triode([-12.0, -10.0, -8.0, -6.0])
        statuses = _statuses(ctx)
        assert statuses[-10.0] == CURVE_STATUS_COMPLETED
        assert statuses[-8.0] == CURVE_STATUS_IA_BREAK
        assert statuses[-6.0] == CURVE_STATUS_IA_BREAK
        # -6 V is over at 200 V (32.4 mA) and is not taken to 250 V
        top = max(p["ua"] for p in tester.readings if p["ug1"] == -6.0)
        assert top == 200.0
        assert tester.worst_ia() == pytest.approx(32.4, abs=0.1)

    def test_a_curve_over_it_at_its_first_point_ends_the_sweep(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without a limit to walk towards the grid is opened in one
        command; the first point of a curve that reads over is told as a
        curve that could not be started."""
        monkeypatch.setattr(sweepers, "_has_limits", lambda ctx: False)
        tester, ctx = self._triode([-8.0, -6.0, -4.0], anodes=HIGH_ANODES)
        statuses = _statuses(ctx)
        assert statuses[-6.0] == CURVE_STATUS_IA_FIRST
        assert statuses[-4.0] == CURVE_STATUS_ABORTED

    # ── a screen that follows the anode ──

    def _tied(self, grids: List[float], **more: Any,
              ) -> Tuple[Rig, _SweepCtx]:
        limits = dict(pa_w=self.FAR_W, pg2_w=6.0, ia_ma=30.0)
        limits.update(more)
        tester = Rig(self.TUBE, stand=AT_REST, **limits)
        ctx = tester.ctx(_settings(ug2_track_ua=True, ug2_offset=0.0),
                         ANODES, grids)
        tester.kept = _sweep_ug2_track(ctx)
        return tester, ctx

    def test_a_tied_curve_ends_under_it_too(self) -> None:
        """With its screen on the anode this tube draws 22.7 mA at -6 V
        and 200 V, and 39.8 mA at 250 V."""
        tester, ctx = self._tied([-10.0, -6.0])
        statuses = _statuses(ctx)
        assert statuses[-10.0] == CURVE_STATUS_COMPLETED
        assert statuses[-6.0] == CURVE_STATUS_IA_BREAK
        assert 0.75 * 30.0 < tester.worst_ia() <= 30.0
        # neither power had anything to say
        assert tester.worst()[0] < 0.25 * self.FAR_W
        assert tester.worst()[1] < 0.5 * 6.0

    def test_behind_the_forecast_a_tied_reading_over_it_ends_the_curve(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sweepers, "_forecast_step",
                            lambda *a, **k: (None, None))
        tester, ctx = self._tied([-10.0, -6.0])
        assert _statuses(ctx)[-6.0] == CURVE_STATUS_IA_BREAK
        assert tester.worst_ia() == pytest.approx(39.8, abs=0.1)
        # the point over the limit is the last one of the curve
        assert tester.kept[-1]["ia"] == pytest.approx(tester.worst_ia())

    @pytest.mark.parametrize("limit, status, binding, read", [
        (dict(pg2_w=0.5), CURVE_STATUS_PG2_BREAK, CROSSES_PG2, 0.62),
        (dict(ig2_ma=2.5), CURVE_STATUS_IG2_BREAK, CROSSES_IG2, 3.10)])
    def test_and_one_over_a_limit_of_the_screen_does_too(
            self, monkeypatch: pytest.MonkeyPatch, limit: Dict[str, float],
            status: str, binding: str, read: float) -> None:
        """A tied screen takes more with every volt of its anode. The
        reading at 200 V that finds it over the limit is the last thing done
        on the curve — 250 V are not put on — and is no point of it."""
        monkeypatch.setattr(sweepers, "_forecast_step",
                            lambda *a, **k: (None, None))
        tester, ctx = self._tied([-10.0, -6.0], ia_ma=0.0, **limit)
        assert _statuses(ctx) == {-10.0: CURVE_STATUS_COMPLETED, -6.0: status}
        assert tester.ops[-1] == (READ, 200.0)
        assert figures(tester.readings[-1])[binding] == pytest.approx(read, abs=0.01)
        assert [p["ua"] for p in tester.kept if p["ug1"] == -6.0] == [50.0, 100.0, 150.0]

    # ── a screen with a supply of its own ──

    def _own_screen(self, grids: List[float], *, level: float = 250.0,
                    anodes: Optional[List[float]] = None,
                    tube: Optional[Dict[str, float]] = None, **more: Any,
                    ) -> Tuple[Rig, _SweepCtx]:
        limits = dict(pa_w=self.FAR_W, ia_ma=30.0)
        limits.update(more)
        tester = Rig(tube or self.TUBE, stand=AT_REST, **limits)
        ctx = tester.ctx(_settings(ug2=ScanRange(level, level, 0)),
                         anodes or ANODES, grids)
        tester.kept = _sweep_ug2_independent(ctx)
        return tester, ctx

    def test_with_its_own_screen_a_curve_is_not_entered_lower_for_it(
            self) -> None:
        """At 250 V on both this tube draws 25.9 mA at -8 V and 39.8 mA
        at -6 V. A lower anode voltage is the way round the anode power,
        not round the current: the curve is not started, and the anode
        is not walked down to look for an entry."""
        tester, ctx = self._own_screen([-12.0, -10.0, -8.0, -6.0])
        statuses = _statuses(ctx)
        assert statuses[-8.0] == CURVE_STATUS_COMPLETED
        assert statuses[-6.0] == CURVE_STATUS_IA_FIRST
        assert 0.8 * 30.0 < tester.worst_ia() <= 30.0
        assert all(abs(p["ug1"] + 6.0) > 0.05 for p in tester.readings)
        back_up = max(i for i, op in enumerate(tester.ops)
                      if op == (UA, 250.0))
        assert all(name != UA for name, _ in tester.ops[back_up + 1:])

    # Half of the cathode current goes to the screen of this one, and
    # more below the screen voltage: at a level of 190 V and -6 V it
    # draws 9.2 mA at 150 V and 11.2 mA from the level upwards.
    KNEED = dict(perveance=2.0, cutoff=-14.0, screen_share=0.5)
    KNEED_ANODES = [50.0, 100.0, 150.0, 250.0]

    def test_with_its_own_screen_the_way_up_is_ended_by_it(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sweepers, "_forecast_step",
                            lambda *a, **k: (None, None))
        tester, ctx = self._own_screen(
            [-8.0, -6.0], level=190.0, anodes=self.KNEED_ANODES,
            tube=self.KNEED, ia_ma=10.8)
        statuses = _statuses(ctx)
        assert statuses[-8.0] == CURVE_STATUS_COMPLETED
        assert statuses[-6.0] == CURVE_STATUS_IA_BREAK
        assert tester.worst_ia() == pytest.approx(11.18, abs=0.05)

    def test_and_by_the_forecast_before_a_reading_is_over(self) -> None:
        tester, ctx = self._own_screen(
            [-8.0, -6.0], level=190.0, anodes=self.KNEED_ANODES,
            tube=self.KNEED, ia_ma=10.8)
        assert _statuses(ctx)[-6.0] == CURVE_STATUS_IA_BREAK
        # 250 V, where the curve before promised 11.2 mA, is not taken
        assert all(p["ua"] < 250.0 for p in tester.readings
                   if p["ug1"] == -6.0)

    def test_and_by_a_walk_where_no_curve_came_before(self) -> None:
        """The first curve of a level has nothing to be estimated from:
        its way up is walked, and the walk rests under the current."""
        tester, ctx = self._own_screen(
            [-6.0], level=190.0, anodes=self.KNEED_ANODES,
            tube=self.KNEED, ia_ma=10.8)
        assert _statuses(ctx)[-6.0] == CURVE_STATUS_IA_BREAK
        assert 0.9 * 10.8 < tester.worst_ia() <= 10.8
        assert all(p["ua"] < 250.0 for p in tester.readings)


# The first anode voltage a climb leaves from, by the sweep: the foot of
# the grid, or — with a screen supply of its own at 150 V — the screen
# level. A shorter step stops this far above it, off the grid.
_TRIODE_SWEEP = "triode"
_TIED_SWEEP = "tied"
_OWN_SCREEN_SWEEP = "own_screen"
_CLIMB_FROM = {_TRIODE_SWEEP: 50.0, _TIED_SWEEP: 50.0,
               _OWN_SCREEN_SWEEP: 150.0}
_SHORT_OF_THE_NODE_V = 23.0
# what a curve ended on its way up is told as, by the limit that ended it
_TOLD_AS = {CROSSES_PA: CURVE_STATUS_PA_PARTIAL,
            CROSSES_IA: CURVE_STATUS_IA_BREAK}


@pytest.mark.parametrize("limit", sorted(_TOLD_AS))
@pytest.mark.parametrize("sweep", sorted(_CLIMB_FROM))
class TestACurveEndedOnItsWayUpIsToldByTheLimitThatEndedIt:
    """Every way a climb can end, in each of the three sweeps: the status
    of the curve names the limit that stood in its way — the anode power
    or the range of the instrument — and not always the first of them.
    The limits themselves are set far out of the way; what ends the
    climb is what the forecast is made to say."""

    TUBE = dict(perveance=2.0, cutoff=-14.0)
    GRID = -10.0

    def _climb(self, monkeypatch: pytest.MonkeyPatch, sweep: str,
               limit: str, shorter: bool, **rig: Any) -> str:
        short = _CLIMB_FROM[sweep] + _SHORT_OF_THE_NODE_V if shorter else None

        def forecast(ctx: _SweepCtx, measured: List[Dict], ua: float,
                     *more: Any, **named: Any) -> Tuple[Optional[str],
                                                        Optional[float]]:
            # the first point of a curve is not asked about; every step
            # after it is refused
            return (limit, short) if measured else (None, None)

        monkeypatch.setattr(sweepers, "_forecast_step", forecast)
        limits = dict(pa_w=60.0, ia_ma=200.0)
        if sweep == _TRIODE_SWEEP:
            tester = Rig(self.TUBE, stand=AT_REST, triode=True, **limits,
                         **rig)
            ctx = tester.ctx(_settings(is_triode=True), ANODES, [self.GRID])
            _sweep_triode(ctx)
        elif sweep == _TIED_SWEEP:
            tester = Rig(self.TUBE, stand=AT_REST, pg2_w=6.0, **limits,
                         **rig)
            ctx = tester.ctx(_settings(ug2_track_ua=True, ug2_offset=0.0),
                             ANODES, [self.GRID])
            _sweep_ug2_track(ctx)
        else:
            tester = Rig(self.TUBE, stand=AT_REST, **limits, **rig)
            ctx = tester.ctx(_settings(ug2=ScanRange(150.0, 150.0, 0)),
                             ANODES, [self.GRID])
            _sweep_ug2_independent(ctx)
        return _statuses(ctx)[self.GRID]

    def test_refused_with_no_shorter_step_left(
            self, monkeypatch: pytest.MonkeyPatch, sweep: str,
            limit: str) -> None:
        assert self._climb(monkeypatch, sweep, limit,
                           shorter=False) == _TOLD_AS[limit]

    def test_a_shorter_step_that_could_not_be_read(
            self, monkeypatch: pytest.MonkeyPatch, sweep: str,
            limit: str) -> None:
        short = _CLIMB_FROM[sweep] + _SHORT_OF_THE_NODE_V
        status = self._climb(monkeypatch, sweep, limit, shorter=True,
                             unread=lambda now: now[UA] == short)
        assert status == _TOLD_AS[limit]

    def test_a_shorter_step_the_anode_did_not_settle_at(
            self, monkeypatch: pytest.MonkeyPatch, sweep: str,
            limit: str) -> None:
        short = _CLIMB_FROM[sweep] + _SHORT_OF_THE_NODE_V
        status = self._climb(
            monkeypatch, sweep, limit, shorter=True,
            unsettled=lambda name, value: name == UA and value == short)
        assert status == _TOLD_AS[limit]


@pytest.mark.parametrize("limit", sorted(_TOLD_AS))
class TestAShorterStepUpOverAScreenLimit:
    """With a screen supply of its own a point over a screen limit is
    left out on the way up, and a shorter step that reads so ends the
    climb — told by the limit the step was shortened for."""

    def test_ends_the_climb_by_the_limit_it_was_shortened_for(
            self, monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
        short = _CLIMB_FROM[_OWN_SCREEN_SWEEP] + _SHORT_OF_THE_NODE_V
        monkeypatch.setattr(
            sweepers, "_forecast_step",
            lambda ctx, measured, ua, *more, **named:
            (limit, short) if measured else (None, None))
        monkeypatch.setattr(sweepers, "_exceeds_ig2",
                            lambda point, at_most: point["ua"] == short)
        tester = Rig(dict(perveance=2.0, cutoff=-14.0), stand=AT_REST,
                     pa_w=60.0, ia_ma=200.0)
        ctx = tester.ctx(_settings(ug2=ScanRange(150.0, 150.0, 0)), ANODES,
                         [-10.0])
        kept = _sweep_ug2_independent(ctx)
        assert _statuses(ctx)[-10.0] == _TOLD_AS[limit]
        assert all(point["ua"] != short for point in kept)


class TestWhenACurveMayBeEnteredInOneStride:

    def _far_below(self, curves: List[Tuple[float, List[Dict]]],
                   ug1: float, **limits: float) -> bool:
        tester = Rig({}, stand=AT_REST, **limits)
        ctx = tester.ctx(_settings(), ANODES, [ug1])
        return sweepers._entry_is_far_below(ctx, curves, 250.0, ug1, 250.0)

    @staticmethod
    def _curves(grids: Tuple[float, ...]) -> List[Tuple[float, List[Dict]]]:
        law = grid_law()
        return [(grid, [law(grid)]) for grid in grids]

    def test_two_curves_that_put_it_far_below_every_limit(self) -> None:
        assert self._far_below(self._curves((-12.5, -12.0)), -11.5,
                               pa_w=PA_W, pg2_w=PG2_W)

    def test_not_when_the_upper_estimate_is_over_half_a_limit(self) -> None:
        curves = self._curves((-12.0, -10.0))
        assert not self._far_below(curves, -8.0, pa_w=PA_W)
        # the line through the same curves would have let it through
        ia = over_grid(curves, "ia", 250.0, -8.0)
        assert 250.0 * ia / _MW_PER_W < 0.5 * PA_W

    def test_not_with_one_curve(self) -> None:
        assert not self._far_below(self._curves((-12.0,)), -11.0, pa_w=PA_W)

    def test_not_near_cut_off(self) -> None:
        assert not self._far_below(self._curves((-14.5, -13.9)), -13.3,
                                   pa_w=PA_W)

    def test_the_screen_counts_as_the_anode_does(self) -> None:
        curves = self._curves((-12.5, -12.0))
        assert self._far_below(curves, -11.5, pa_w=PA_W, pg2_w=PG2_W)
        assert not self._far_below(curves, -11.5, pa_w=PA_W, pg2_w=0.2)
        assert not self._far_below(curves, -11.5, pa_w=PA_W, ig2_ma=0.8)

    def test_a_screen_too_near_cut_off_to_estimate_forbids_the_stride(
            self) -> None:
        """The anode current of the two curves is enough for a ratio and
        puts the entry far below its limit; the screen current of the
        lower one is not, so nothing can be said of the screen — and a
        screen that is watched is not jumped at blind."""
        curves = self._curves((-13.57, -13.0))
        assert curves[0][1][0]["ia"] > 0.3
        assert curves[0][1][0]["ig2"] < 0.1
        assert self._far_below(curves, -12.5, pa_w=PA_W)
        assert not self._far_below(curves, -12.5, pa_w=PA_W, pg2_w=PG2_W)
        assert not self._far_below(curves, -12.5, pa_w=PA_W, ig2_ma=5.0)

    def test_the_share_is_far_from_the_limit_itself(self) -> None:
        assert sweepers._ENTRY_GATE_SHARE <= 0.5
