"""One supply walked to a target in sub-steps, with a reading after each.

A jump to a point that nothing has measured yet is a jump on an estimate,
and an estimate made across volts of grid reads a convex characteristic
low: the tube arrives over its limit before anything can stop it. The
walk replaces the jump. Its first sub-step is small enough to be harmless
whatever the tube; every next one is no longer than the readings of the
walk itself allow, so that the supply stops short of a limit instead of
finding it.

How long a sub-step may be:

* the rise ahead is taken as ``SLOPE_ALLOWANCE`` times the steepest rise
  measured on the way — along a convex characteristic the one over the
  last sub-step, and not a later one that noise made read low — and the
  sub-step is cut so that this keeps each watched quantity under its
  ceiling;
* where it is known what a quantity can come to at the worst, the sub-step
  ends short of where that is over its ceiling (``at_most``): a curve that is
  flat so far promises nothing of the knee it comes to;
* it is at most ``STEP_GROWTH`` times the one before it — the allowance
  covers the convexity of a characteristic only for sub-steps that do not
  outgrow each other faster — and at most the plan's ``max_step``, since
  a tube that draws nothing yet says nothing about where it starts to;
* the first one, before any rise is known, is ``first_step`` — a quarter of
  it for a tube that stands close to a limit already.

The ceilings are first the *aims* — a share of every limit. A walk that
cannot have its target rests at the last point read under them. But a
target that lies between an aim and the limit itself is still a point
under the limit: when the aims leave no sub-step worth taking, the walk
goes on with the limits themselves as ceilings, by the same rule. If the
target is still out of reach it returns to where it stood under the aims.

A walk that ends before its target is *pinched*, and the caller is told
which limit stands in the way. A reading found over a limit — the
allowance can still miss — sends the supply back as well.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Sequence, Tuple

from lm19.protocol import UA_RESOLUTION_V, UG1_RESOLUTION_V, UG2_RESOLUTION_V
from lm19.scan.forecast import (
    APPROACH_MIN_STEP_V,
    CROSSES_IA,
    CROSSES_IG2,
    CROSSES_PA,
    CROSSES_PG2,
    RATIO_FLOOR_MA,
    Limits,
    crossing,
)
from lm19.constants import MW_PER_W

log = logging.getLogger(__name__)

# ── module local constants ──


# The rise ahead is taken as this many times the rise just measured.
SLOPE_ALLOWANCE = 2.0

# A sub-step is at most this many times the one before it.
STEP_GROWTH = 2.0

# By what power of a voltage the current of a tube is taken to grow on the way
# ahead, from its last two readings, and how many times more than by that
# (``_by_the_law``): the three halves of the theory are too few near the cut-off
# of a real tube.
_LAW = 2.0
LAW_ALLOWANCE = 1.3
# On the sub-step that found a current it flowed on the last of it only, and
# nobody knows on how much: this part of it is reckoned with
# (``_has_a_current_begun``).
JUST_BEGUN_PART = 0.25
# Below this share of its screen voltage an anode is at the knee or under it.
KNEE_SHARE = 0.4

# The first sub-step is taken blind where nobody knows the rise. A tube that
# stands above this share of a limit takes a part of it: five volts of the
# anode carried a steep triode (10 mA/V, 1.9 kOhm) from 93 % of its limit to
# 106 %, a quarter of a volt of the grid the screen of a 6AC7 from 76 % to 110.
CLOSE_TO_A_LIMIT_SHARE = 0.60
BLIND_STEP_PART_CLOSE = 0.25

# Two positions of a supply closer than this are the same position.
_SAME_POSITION_V = 1e-6
# ... and two anode voltages read this close are of the same setpoint.
_SAME_NODE_V = UA_RESOLUTION_V
# A sub-step is fitted under a ceiling to a four-thousandth of its length.
_HALVINGS = 12
# How far two readings of a screen current may lie apart with nothing changed.
_SCREEN_GRAIN_MA = 0.2

# What some of the quantities can come to at the worst, for a reading and a
# position of the supply ahead of it.
Bound = Callable[[Dict, float], Dict[str, float]]


@dataclass(frozen=True)
class WalkPlan:
    """How one supply is walked: sub-steps in volts of that supply."""
    # the sub-step taken while no rise has been measured yet
    first_step: float
    # with less than this left to take before the target, the walk is at
    # its end
    min_step: float
    # no sub-step is longer, whatever the readings allow
    max_step: float
    # more sub-steps than this towards one target is a walk that does not
    # converge
    max_steps: int = 40
    # no sub-step is longer while the tube draws next to nothing: a tube
    # that is cut off says nothing of how steeply it opens, and no rise
    # measured in the dark bounds the step that finds its current
    # (None: ``max_step`` serves)
    dark_step: Optional[float] = None
    # what the supply can be set to: no part of a sub-step is shorter
    resolution: float = 0.0


# A tube whose anode and screen currents are both under this draws next
# to nothing: the floor the forecast takes a ratio of currents from.
DARK_CURRENT_MA = RATIO_FLOOR_MA

# The control grid: the first sub-step is a quarter of a volt, the
# longest two — two volts past cut-off is still a small current.
GRID_WALK = WalkPlan(first_step=0.25, min_step=0.1, max_step=2.0,
                     resolution=UG1_RESOLUTION_V)

# The anode: a sub-step shorter than the smallest step a sweep takes
# along a curve is not worth taking; ten volts at most while the tube is
# cut off — for a triode of low amplification that is already volts of
# grid.
ANODE_WALK = WalkPlan(first_step=5.0, min_step=APPROACH_MIN_STEP_V,
                      max_step=50.0, dark_step=10.0,
                      resolution=UA_RESOLUTION_V)

# A voltage brought up with the grid at its rest bias, which does not shut
# every tube: the screen, or the anode of a triode. 25 V of a screen count for
# four volts of the grid or less, of the anode of a power triode for ten: what
# they find of a tube cut off until then is a part of its power. No sub-step is
# longer: the one before it may have ended just past cut-off, and the rise over
# it says nothing of the next.
REST_WALK = WalkPlan(first_step=25.0, min_step=5.0, max_step=25.0,
                     resolution=UG2_RESOLUTION_V)


def stride(length: float, plan: WalkPlan) -> WalkPlan:
    """A plan that covers ``length`` in one sub-step: for a target that
    is known to be far below every limit. The reading at its end is
    still checked, and a reading over a limit still sends the supply
    back."""
    reach = max(abs(length), plan.min_step)
    return WalkPlan(first_step=reach, min_step=plan.min_step,
                    max_step=reach, max_steps=plan.max_steps,
                    dark_step=None)


def is_dark(point: Dict) -> bool:
    """Whether a reading shows a tube that draws next to nothing."""
    return (point["ia"] < DARK_CURRENT_MA
            and (point.get("ig2", 0.0) or 0.0) < DARK_CURRENT_MA)


@dataclass(frozen=True)
class WalkEnd:
    """Where a walk ended and why."""
    # the target was reached, under every limit
    reached: bool
    # where the supply stands now
    at: float
    # the limit that stands in the way of the target (None: reached, or
    # interrupted)
    stopped_by: Optional[str] = None
    # a reading was found over a limit and the supply was taken back
    measured_over: bool = False
    # that reading
    over_reading: Optional[Dict] = None
    # the run was stopped, or a reading could not be taken
    interrupted: bool = False
    # the reading of the tube where the supply stands now
    last: Optional[Dict] = None
    # sub-steps taken
    steps: int = 0
    # what the last sub-step measured, for a walk that carries on from
    # this one in the same direction: the rise of every quantity per volt
    # travelled, and the length of that sub-step
    rise: Optional[Dict[str, float]] = None
    taken: Optional[float] = None
    # ... and the reading it began with
    came_from: Optional[Dict] = None


def figures(point: Dict) -> Dict[str, float]:
    """What a reading means for each limit: anode power and screen power
    in W, screen current and anode current in mA."""
    ig2 = point.get("ig2", 0.0) or 0.0
    return {
        CROSSES_PA: point["ua"] * point["ia"] / MW_PER_W,
        CROSSES_PG2: (point.get("ug2", 0.0) or 0.0) * ig2 / MW_PER_W,
        CROSSES_IG2: ig2,
        CROSSES_IA: point["ia"],
    }


def ceilings(limits: Limits) -> Dict[str, float]:
    """Every limit that is set."""
    of_all = {CROSSES_PA: limits.pa_w, CROSSES_PG2: limits.pg2_w,
              CROSSES_IG2: limits.ig2_ma, CROSSES_IA: limits.ia_ma}
    return {name: limit for name, limit in of_all.items() if limit > 0}


def aims(limits: Limits) -> Dict[str, float]:
    """What a walk keeps each quantity under, and rests under when its
    target cannot be had."""
    return ceilings(limits.aimed_at())


def over(point: Dict, limits: Limits) -> Optional[str]:
    """The limit a reading is over, or None."""
    return crossing(point["ia"], point.get("ig2"), point["ua"],
                    point.get("ug2", 0.0) or 0.0, limits)


def excess(point: Dict, limits: Limits) -> Dict[str, float]:
    """Every limit a reading is over, with the reading as a share of that
    limit (above one). Empty for a reading under all of them."""
    now = figures(point)
    return {name: now[name] / ceiling
            for name, ceiling in ceilings(limits).items()
            if now[name] > ceiling}


def _between(curve: Sequence[Dict], ua: float, name: str) -> float:
    """A current of a curve at an anode voltage, by a straight line between
    its two points around it. ``curve``: points by rising anode voltage."""
    under, above = curve[0], curve[0]
    for point in curve:
        under, above = above, point
        if point["ua"] >= ua:
            break
    span = above["ua"] - under["ua"]
    part = min(max((ua - under["ua"]) / span, 0.0), 1.0) if span > 0 else 1.0
    low = under.get(name, 0.0) or 0.0
    return low + part * ((above.get(name, 0.0) or 0.0) - low)


def _went_over(curve: Sequence[Dict], ua_from: float,
               ua_to: float) -> Optional[float]:
    """The share of its anode current that a curve gave over to its screen on
    the way down from one anode voltage to another, taken twice: once as what
    its anode lost, once as what its screen gained. None where the curve was
    not read, or drew next to nothing."""
    if not curve or (ua_to < curve[0]["ua"] - _SAME_NODE_V
                     or ua_from > curve[-1]["ua"] + _SAME_NODE_V):
        return None
    top = _between(curve, ua_from, "ia")
    if top < DARK_CURRENT_MA:
        return None
    lost = max(top - _between(curve, ua_to, "ia"), 0.0)
    gained = max(_between(curve, ua_to, "ig2")
                 - _between(curve, ua_from, "ig2"), 0.0)
    return (lost + gained) / top


def screen_at_most(before: Sequence[Dict]) -> Bound:
    """The most a screen can take once the anode has gone down, for a tube
    read at a higher anode voltage.

    With the grid and the screen where they are the cathode gives no more at
    a lower anode voltage, so the screen gains what the anode loses. The
    anode loses

    * at most Ia * (U - u) / U on the way from U to u, whatever the tube: its
      curve is concave and starts at nothing;
    * about the share that the curve read before this one lost there
      (``before``: its points by rising anode voltage; the grid was less open
      and the knee a little lower). That share is taken twice, and the grain
      of a reading over it: of 56 thousand steps down the curves of real
      pentodes one went over this, by 3 % of its limit.

    The rise measured on the way says nothing of it: above the knee the
    screen current is flat, and below it the whole cathode current goes over
    within a few volts."""
    def there(point: Dict, ua: float) -> Dict[str, float]:
        ia, high = max(point["ia"], 0.0), point["ua"]
        over = ia * min(max((high - ua) / high, 0.0), 1.0) if high > 0 else 0.0
        share = _went_over(before, high, ua)
        if share is not None:
            over = min(over, ia * share + _SCREEN_GRAIN_MA)
        ig2 = (point.get("ig2", 0.0) or 0.0) + over
        return {CROSSES_IG2: ig2,
                CROSSES_PG2: (point.get("ug2", 0.0) or 0.0) * ig2 / MW_PER_W}
    return there


def _room(now: Dict[str, float], rise: Optional[Dict[str, float]],
          under: Dict[str, float]) -> Tuple[float, Optional[str]]:
    """The longest sub-step the readings allow, and the quantity that
    allows the least. Without a measured rise only a quantity already at
    its ceiling stands in the way."""
    room: float = math.inf
    tightest: Optional[str] = None
    for name, ceiling in under.items():
        left = ceiling - now[name]
        if left <= 0:
            allowed = 0.0
        elif rise is None or rise[name] <= 0:
            continue
        else:
            allowed = left / (SLOPE_ALLOWANCE * rise[name])
        if allowed < room:
            room, tightest = allowed, name
    return room, tightest


def _cut_to(bound: Callable[[float], Dict[str, float]], sub: float,
            under: Dict[str, float]) -> Tuple[float, Optional[str]]:
    """The longest part of a sub-step after which nothing can stand over its
    ceiling, and what stands in the way of the rest of it. ``bound`` tells
    the most there can be after a sub-step of a length, the more the longer
    it is."""
    def crossed(length: float) -> Optional[str]:
        return next((name for name, value in bound(length).items()
                     if value > under.get(name, math.inf)), None)

    in_the_way = crossed(sub)
    if in_the_way is None:
        return sub, None
    low, high = 0.0, sub
    for _ in range(_HALVINGS):
        middle = (low + high) / 2.0
        if crossed(middle) is None:
            low = middle
        else:
            high = middle
    return low, in_the_way


def _by_the_law(stand: "_Stand") -> Optional[Callable[[float], Dict[str, float]]]:
    """What the quantities come to after a sub-step of a length further on, by
    the last two readings of the tube: the current of a cathode goes with a
    power of the voltages, so its root goes straight along any of them. A
    straight line through the two readings, taken twice, is no bound near the
    cut-off: over twice the length the current grows there by more than that,
    and the power of the anode by its voltage as well - the anode of a 6N30P
    was led to one and a half times its power, the screen of a 6AC7 to nearly
    three.

    An anode far below its screen takes no more than it does: whatever the
    cathode gives further on goes to the screen.

    None for a tube that is cut off here: it says nothing of what is ahead."""
    then, now, length = stand.came_from, stand.reading, stand.taken
    if then is None or not length or is_dark(now):
        return None

    def straight(name: str, ahead: float) -> float:
        first, last = then.get(name, 0.0) or 0.0, now.get(name, 0.0) or 0.0
        return last + (last - first) / length * ahead

    def by_the_power(of: Callable[[Dict], float], ahead: float) -> float:
        first, last = (max(of(point), 0.0) ** (1.0 / _LAW) for point in (then, now))
        flowed = length * (JUST_BEGUN_PART if of(then) < DARK_CURRENT_MA else 1.0)
        grown = last + max(last - first, 0.0) / flowed * ahead
        return last ** _LAW + (grown ** _LAW - last ** _LAW) * LAW_ALLOWANCE

    def of_the_anode(point: Dict) -> float:
        return point["ia"]

    def of_the_screen(point: Dict) -> float:
        return point.get("ig2", 0.0) or 0.0

    def of_the_cathode(point: Dict) -> float:
        return of_the_anode(point) + of_the_screen(point)

    def ahead_by(volts: float) -> Dict[str, float]:
        ua, ug2 = straight("ua", volts), straight("ug2", volts)
        ig2 = by_the_power(of_the_screen, volts)
        if ua < KNEE_SHARE * ug2:
            ig2 = max(ig2, by_the_power(of_the_cathode, volts) - of_the_anode(now))
        return figures({"ua": ua, "ug2": ug2, "ia": by_the_power(of_the_anode, volts), "ig2": ig2})

    return ahead_by


def _has_a_current_begun(stand: "_Stand") -> bool:
    """Whether the last sub-step found a current that did not flow before it.
    How fast that one climbs is a guess: the screen of a tube may begin later
    than its anode - that of a 6AC7 read 0.04 and 0.52 mA while its anode drew
    0.9 and 7, and came to 8.6 over the next sub-step."""
    then, now = stand.came_from, stand.reading
    return then is not None and any(
        (then.get(name) or 0.0) < DARK_CURRENT_MA <= (now.get(name) or 0.0) for name in ("ia", "ig2"))


def _is_close(point: Dict, limits: Limits) -> bool:
    """Whether a tube stands above ``CLOSE_TO_A_LIMIT_SHARE`` of a limit."""
    now = figures(point)
    return any(now[name] > CLOSE_TO_A_LIMIT_SHARE * ceiling for name, ceiling in ceilings(limits).items())


@dataclass(frozen=True)
class _Stand:
    """A point of a walk it can return to."""
    at: float
    reading: Dict
    rise: Optional[Dict[str, float]]
    taken: Optional[float]
    came_from: Optional[Dict] = None

    def gone_on(self, ahead: float, reading: Dict) -> "_Stand":
        """The point a sub-step further on, at ``ahead``."""
        then, now = figures(self.reading), figures(reading)
        covered = abs(ahead - self.at)
        rise = {name: (now[name] - then[name]) / covered for name in now}
        if self.rise is not None:
            # A rise measured over a short sub-step is as much noise as
            # slope, and one that reads low lengthens the next sub-step.
            # The steepest rise seen on the way stands: along a convex
            # characteristic that is the last one anyway.
            rise = {name: max(rise[name], self.rise[name]) for name in rise}
        return _Stand(at=ahead, reading=reading, taken=covered, rise=rise,
                      came_from=self.reading)

    def end(self, steps: int, reached: bool = False, *,
            stopped_by: Optional[str] = None,
            over_reading: Optional[Dict] = None,
            interrupted: bool = False) -> WalkEnd:
        """A walk that ends here."""
        return WalkEnd(reached=reached, at=self.at, last=self.reading,
                       rise=self.rise, taken=self.taken,
                       came_from=self.came_from, steps=steps,
                       stopped_by=stopped_by,
                       measured_over=over_reading is not None,
                       over_reading=over_reading, interrupted=interrupted)


@dataclass(frozen=True)
class _SubStep:
    """The next sub-step of a walk."""
    length: float
    # with less than this the walk is at its end
    shortest: float
    # the quantity that allows no more of it, where one does
    tightest: Optional[str]


def _next_step(here: _Stand, left: float, under: Dict[str, float],
               limits: Limits, plan: WalkPlan,
               at_most: Optional[Callable[[float], Dict[str, float]]],
               ) -> _SubStep:
    """How long a sub-step may be with ``left`` to go to the target: the rules
    at the head of this module. ``under`` - the ceilings the quantities are
    kept to; ``at_most`` - what they can come to at the worst after a
    sub-step of a length, where that is known."""
    nothing_known = here.taken is None and here.rise is None
    # (the last bit to a target may be shorter than any sub-step worth
    # taking: the way on from it is not to end for that)
    cap = (plan.first_step if here.taken is None
           else max(min(here.taken * STEP_GROWTH, plan.max_step),
                    plan.min_step))
    shortest = plan.min_step
    # what may be taken with nothing to go by
    blind = plan.first_step
    if _is_close(here.reading, limits):
        blind = max(blind * BLIND_STEP_PART_CLOSE, plan.resolution)
    begun = _has_a_current_begun(here)
    if nothing_known:
        cap = blind
    if begun or nothing_known:
        shortest = min(shortest, blind)
    if plan.dark_step is not None and is_dark(here.reading):
        cap = min(cap, plan.dark_step)
    room, tightest = _room(figures(here.reading), here.rise, under)
    sub = min(left, cap, room)
    if sub == cap and cap < left <= 2.0 * cap:
        # Two equal sub-steps instead of a full one and a short
        # remainder: the next sub-step may be twice the last one, and
        # a remainder would make a walk that carries on from this one
        # start small again.
        sub = left / 2.0
    by_the_law = _by_the_law(here)
    if by_the_law is not None:
        cut, in_the_way = _cut_to(by_the_law, sub, under)
        if begun and cut < blind:
            # (a guess shortens a sub-step, it does not end a walk: an
            # ECC85 at the point of its card was refused its S, R and mu)
            cut = min(sub, blind)
        sub, tightest = cut, in_the_way or tightest
    if at_most is not None:
        sub, in_the_way = _cut_to(at_most, sub, under)
        tightest = in_the_way or tightest
    return _SubStep(sub, shortest, tightest)


def walk(
    *,
    start: float,
    target: float,
    settle: Callable[[float], float],
    read: Callable[[], Optional[Dict]],
    limits: Limits,
    plan: WalkPlan,
    before: Optional[Dict] = None,
    after: Optional[WalkEnd] = None,
    stopped: Optional[Callable[[], bool]] = None,
    at_most: Optional[Bound] = None,
) -> WalkEnd:
    """Walk one supply from ``start`` to ``target``.

    ``before`` is a reading of the tube as it stands at ``start``, when
    the caller has one; otherwise one is taken before the first sub-step.
    ``after`` is the walk this one carries on from, in the same
    direction: its last sub-step and the rise it measured still hold, so
    this walk does not start again from a first small sub-step. One that only
    knows the rise there (``taken`` is None) starts with the first sub-step,
    but not blind.
    ``settle`` commands the supply, ``read`` takes a reading of all of
    the tube. ``at_most`` tells what the quantities it names can come to
    further on at the worst, where that is known.
    """
    first = before if before is not None else read()
    if first is None:
        return WalkEnd(reached=False, at=start, interrupted=True)
    crossed = over(first, limits)
    if crossed is not None:
        # The tube stands over a limit before a single sub-step: nothing
        # further in this direction is tried.
        return WalkEnd(reached=False, at=start, stopped_by=crossed,
                       measured_over=True, over_reading=first, last=first)

    here = _Stand(at=start, reading=first, rise=None, taken=None)
    if after is not None:
        here = replace(here, rise=after.rise, taken=after.taken,
                       came_from=after.came_from)
    # where the walk stood when the aims left it no sub-step: it is past
    # them from then on, and comes back here if the target stays out of
    # reach
    rest: Optional[_Stand] = None
    under = aims(limits)
    direction = 1.0 if target >= start else -1.0
    steps = 0

    def at_the_worst(length: float) -> Dict[str, float]:
        assert at_most is not None
        return at_most(here.reading, here.at + direction * length)

    while abs(target - here.at) > _SAME_POSITION_V:
        if stopped is not None and stopped():
            return here.end(steps, interrupted=True)
        left = abs(target - here.at)
        step = _next_step(here, left, under, limits, plan,
                          None if at_most is None else at_the_worst)
        safe = rest if rest is not None else here
        if (step.length < left and step.length < step.shortest) or steps >= plan.max_steps:
            if (rest is None and here.rise is not None
                    and steps < plan.max_steps):
                rest = here
                under = ceilings(limits)
                continue
            if abs(safe.at - here.at) > _SAME_POSITION_V:
                settle(safe.at)
            return safe.end(steps, stopped_by=step.tightest or CROSSES_PA)
        ahead = target if step.length >= left else here.at + direction * step.length
        settle(ahead)
        point = read()
        steps += 1
        if point is None:
            return WalkEnd(reached=False, at=ahead, interrupted=True,
                           steps=steps)
        crossed = over(point, limits)
        if crossed is not None:
            log.warning(
                "a sub-step from %.2f to %.2f put the tube over its %s "
                "limit — going back to %.2f", here.at, ahead, crossed,
                safe.at)
            settle(safe.at)
            return safe.end(steps, stopped_by=crossed, over_reading=point)
        here = here.gone_on(ahead, point)
    return here.end(steps, reached=True)
