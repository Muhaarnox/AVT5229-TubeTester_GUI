"""Three sweep modes: triode / Ug2-track / independent-Ug2.

All three share ``_SweepCtx`` (settle/read/limit callables + state) and take
the grid through its biases the same way (``_sweep_the_curves``): a curve is
entered, measured and told of. How it is entered and which way it goes is the
part of each: up from the foot of the anode grid (``_FromTheFoot``), or both
ways from the voltage of a screen with a supply of its own
(``_AtAScreenLevel``). How every curve ended is in ``ctx.curves_summary``, one
of ``events.SCAN_CURVE_STATUSES``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import (
    Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable,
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
    CURVE_STATUS_USER_STOP,
    CURVE_STOPS_AT_LIMIT,
    CurveOutcome,
    ScanProgress,
    SCAN_EVENT_CURVE_DONE,
    SCAN_EVENT_PA_SWEEP_ABORT,
)
from lm19.calibration import rest_bias
from lm19.scan.approach import (
    ANODE_WALK,
    Bound,
    GRID_WALK,
    REST_WALK,
    WalkEnd,
    figures,
    screen_at_most,
    stride,
    walk,
)
from lm19.scan.exceptions import _BreakSweep, _SkipPoint
from lm19.scan.forecast import (
    CROSSES_IA,
    CROSSES_IG2,
    CROSSES_PA,
    CROSSES_PG2,
    Limits,
    crossing,
    grown_over_grid,
    over_grid,
    predicted,
    shorter_step,
    value_at,
)
from lm19.scan.protection import _exceeds_ig2, _exceeds_pa, _exceeds_pg2
from lm19.scan.refine import (
    _build_down_sweep_ua,
    _closest_grid_idx,
    _refine_curve_inline,
)
from lm19.scan.settings import (
    _MAX_CONSECUTIVE_PA_BREAKS,
    ScanSettings,
    _frange,
)
from lm19.scan.transition import Outputs, move_outputs, screen_behind
from lm19.constants import MW_PER_W

log = logging.getLogger(__name__)


# ── module local constants ──
# What ends a way down besides the limits (``CROSSES_*``): the screen current
# there may be at the next anode voltage, by a forecast and not by a reading.
# (That it is spelled like the status of such a curve is a coincidence, not a
# contract: a status says what became of the curve.)
_BREAK_IG2_PREDICT = "ig2_predict"

# An anode voltage that was told counts as a point of the grid within this
# distance of it. (Not one that was read: told 250 V, the tester reads 249.)
_GRID_MATCH_V = 0.01

# How many shorter steps a curve may take between two points of the grid
# on its way to a limit. After each the forecast is asked again from the
# closer point, and is nearer the truth; the count bounds the time a curve
# spends just under its limit.
_MAX_SHORT_STEPS = 3

# The grid stands at the bias of a curve within this.
_GRID_STANDS_V = 0.2

# The grid of a new curve is opened in one stride, not walked, only when
# the curves before it put its entry under this share of every limit. The
# forecast can read low by a large factor, so the share is far from one.
_ENTRY_GATE_SHARE = 0.5

# What the forecast says of a step it cannot estimate: neither "crosses
# nothing" nor the name of a limit. Such a step is walked.
_NO_ESTIMATE = "no_estimate"

# The status of a curve that could not be started, by the limit in its way.
_NOT_STARTED = {
    CROSSES_PA: CURVE_STATUS_PA_FIRST,
    CROSSES_PG2: CURVE_STATUS_PG2_FIRST,
    CROSSES_IG2: CURVE_STATUS_IG2_FIRST,
    CROSSES_IA: CURVE_STATUS_IA_FIRST,
}

# The status of a curve that has points and was ended on its way up by a
# limit on the anode side: the power of the tube's anode, or the anode
# current the instrument measures up to.
_ENDED_ON_THE_WAY_UP = {
    CROSSES_PA: CURVE_STATUS_PA_PARTIAL,
    CROSSES_IA: CURVE_STATUS_IA_BREAK,
}
# ... and by any limit, those of the screen among them: going up behind the
# anode, or on the way down over a supply of its own.
_ENDED_SHORT = {
    **_ENDED_ON_THE_WAY_UP,
    CROSSES_PG2: CURVE_STATUS_PG2_BREAK,
    CROSSES_IG2: CURVE_STATUS_IG2_BREAK,
}
_ENDED_BY_THE_SCREEN = frozenset({
    CURVE_STATUS_PG2_BREAK, CURVE_STATUS_PG2_FIRST, CURVE_STATUS_IG2_BREAK,
    CURVE_STATUS_IG2_FIRST, CURVE_STATUS_IG2_PREDICT})

# A measured curve: its grid voltage and its points.
_Measured = Tuple[float, List[Dict]]


@dataclass
class _SweepCtx:
    """Shared context passed to the per-mode sweep functions."""
    settle_ua: Callable[[float], float]
    settle_ug1: Callable[[float], float]
    settle_ug2: Callable[[float], float]
    read_point: Callable[[], Optional[Dict]]
    stopped: Callable[[], bool]
    progress: Optional[Callable[[ScanProgress], None]]
    stop: Optional[Callable[[], bool]]
    settings: ScanSettings
    pa_limit: float
    pg2_limit: float
    ig2_limit: float
    ua_values: List[float]
    ug1_values: List[float]
    # Where the three supplies stand right now. The order of a move
    # between two points depends on where it starts from.
    outputs_now: Callable[[], Outputs]
    # How every curve ended, in the order they were taken.
    curves_summary: List[CurveOutcome] = field(default_factory=list)
    # The anode current the run keeps the tube under (0: not held).
    ia_limit: float = 0.0
    # What the curves are called that a stop leaves short: a run is stopped
    # by the user, or by a tube that has lost its heater.
    stop_status: Callable[[], str] = lambda: CURVE_STATUS_USER_STOP

    def tell(self, said: ScanProgress) -> None:
        """A point or an event, to whoever follows the run."""
        if self.progress:
            self.progress(said)

    def record(self, ug1: float, ug2: float, status: str,
               points: int = 0) -> None:
        """How a curve ended, for the summary of the run."""
        self.curves_summary.append(
            CurveOutcome(ug1=ug1, ug2=ug2, points=points, status=status))


_IA_KEY = "ia"
_IG2_KEY = "ig2"
# The screen current there may be at an anode voltage nobody has gone to: a
# "point" that carries it was forecast, not read.
_IG2_AHEAD_KEY = "ig2_est"


def _limits(ctx: _SweepCtx) -> Limits:
    return Limits(pa_w=ctx.pa_limit, pg2_w=ctx.pg2_limit,
                  ig2_ma=ctx.ig2_limit, ia_ma=ctx.ia_limit)


def _anode_limits(ctx: _SweepCtx) -> Limits:
    """The limits on the anode side alone: what a curve without a screen
    to watch is held to on its way up."""
    return Limits(pa_w=ctx.pa_limit, ia_ma=ctx.ia_limit)


def _over_anode(ctx: _SweepCtx, point: Dict) -> Optional[str]:
    """The anode-side limit a reading is over, or None."""
    if _exceeds_pa(point, ctx.pa_limit):
        return CROSSES_PA
    if ctx.ia_limit > 0 and point[_IA_KEY] > ctx.ia_limit:
        return CROSSES_IA
    return None


def _over_screen(ctx: _SweepCtx, point: Dict, ug2: float) -> Optional[str]:
    """The screen-side limit a reading is over, or None. ``ug2`` is what the
    screen was told: one that is off has no power to be over."""
    if _exceeds_ig2(point, ctx.ig2_limit):
        return CROSSES_IG2
    if _exceeds_pg2(point, ctx.pg2_limit, ug2):
        return CROSSES_PG2
    return None


def _go_to(ctx: _SweepCtx, *, ua: float, ug1: Optional[float] = None,
           ug2: Optional[float] = None) -> None:
    """Move the supplies to the start of a curve, from wherever they stand.

    Every start of a curve goes through here: the supplies may stand at
    the end of the previous curve, at rest, or where a manual session
    left them, and the same three commands in a fixed order are safe from
    one of those and not from another.
    """
    move_outputs(ctx.outputs_now(), ua=ua, ug1=ug1, ug2=ug2,
                 settle_ua=ctx.settle_ua, settle_ug1=ctx.settle_ug1,
                 settle_ug2=ctx.settle_ug2)


def _has_limits(ctx: _SweepCtx) -> bool:
    return _limits(ctx).any_set()


def _has_screen_limits(ctx: _SweepCtx) -> bool:
    return ctx.pg2_limit > 0 or ctx.ig2_limit > 0


def _read_before(curve: _Measured, ua: float,
                 ug2: float) -> Optional[Dict]:
    """What a measured curve says of the tube at ``ua``, as a reading;
    None where the curve does not reach that anode voltage."""
    ia = value_at(curve[1], _IA_KEY, ua)
    if ia is None:
        return None
    ig2 = value_at(curve[1], _IG2_KEY, ua)
    return {"ua": ua, "ug1": curve[0], "ug2": ug2, _IA_KEY: ia,
            _IG2_KEY: ig2 if ig2 is not None else 0.0}


def _entry_is_far_below(ctx: _SweepCtx,
                        curves: List[_Measured],
                        ua: float, ug1: float, ug2: float) -> bool:
    """The curves before put the entry of a curve at ``ug1`` far below
    every limit. Two estimates over the grid are asked and the larger
    counts; where the upper one cannot be made — the curves before are
    too close to cut-off — nothing is assumed."""
    estimates: List[Optional[float]] = []
    for key in (_IA_KEY, _IG2_KEY):
        grown = grown_over_grid(curves, key, ua, ug1)
        if grown is None:
            estimates.append(None)
            continue
        line = over_grid(curves, key, ua, ug1)
        estimates.append(grown if line is None else max(grown, line))
    ia, ig2 = estimates
    if ia is None:
        return False
    screen_watched = ug2 > 0 and (ctx.pg2_limit > 0 or ctx.ig2_limit > 0)
    if screen_watched and ig2 is None:
        return False
    return crossing(ia, ig2, ua, ug2, _limits(ctx).times(_ENTRY_GATE_SHARE)) is None


def _bring_the_anode(ctx: _SweepCtx, *, ua: float, ug1: float, ug2: float,
                     screen_at: Optional[Callable[[float], float]],
                     curve_before: Sequence[Dict]) -> WalkEnd:
    """Bring the anode (and a screen that follows it) to the start of a
    curve with the grid at its rest bias *ug1*.

    That bias does not shut every tube: a triode of low amplification stands
    at three times its power on 200 V of it. So the anode is walked up, with
    a reading after every sub-step. One that comes down is simply set — but
    for a screen with a supply of its own (*ug2*), which takes what the anode
    gives up on its way: that way down is walked too, as one along a curve.
    """
    now = ctx.outputs_now()
    if (now.ua > ua and screen_at is None and ug2 > 0
            and _has_screen_limits(ctx)):
        _go_to(ctx, ua=now.ua, ug1=ug1)
        return walk(start=now.ua, target=ua, settle=ctx.settle_ua,
                    read=ctx.read_point,
                    limits=Limits(pg2_w=ctx.pg2_limit, ig2_ma=ctx.ig2_limit),
                    plan=replace(ANODE_WALK, dark_step=None),
                    stopped=ctx.stopped, at_most=screen_at_most(curve_before))
    first = min(now.ua, ua)
    screen: Optional[float] = None
    if screen_at is not None:
        if now.ug2 < screen_at(first):
            first = 0.0     # the screen has a way up of its own: they go together
        screen = min(now.ug2, screen_at(first))
    _go_to(ctx, ua=first, ug1=ug1, ug2=screen)
    limits = _limits(ctx) if screen_at is not None else _anode_limits(ctx)
    return walk(start=first, target=ua, settle=_anode_and_its_screen(ctx, screen_at),
                read=ctx.read_point, limits=limits, plan=REST_WALK,
                stopped=ctx.stopped)


def _rise_before(curves: List[_Measured], ua: float,
                 ug2: float) -> Optional[Dict[str, float]]:
    """How much each watched quantity rose per volt of the grid between the
    last two curves at an anode voltage; None where one of them does not
    reach it. The way ahead rises more steeply, and what a walk allows for
    that (``SLOPE_ALLOWANCE``) covers it: the curves are convex."""
    if len(curves) < 2:
        return None
    read = [_read_before(curve, ua, ug2) for curve in curves[-2:]]
    span = curves[-1][0] - curves[-2][0]
    if None in read or span <= 0:
        return None
    then, now = (figures(point) for point in read)
    return {name: (now[name] - then[name]) / span for name in now}


def _open_the_grid(
    ctx: _SweepCtx, *, ug1: float, ua: float, ug2: float,
    curves: List[_Measured],
    screen_at: Optional[Callable[[float], float]] = None,
    at_rest: Optional[Dict] = None,
) -> WalkEnd:
    """Place the anode (and the screen) of a curve about to start, then
    bring its grid to ``ug1``.

    Opening the grid in one command puts the tube at a point nothing has
    measured, on the strength of an estimate. Here the grid is walked
    there with a reading after every sub-step and stops short of a limit.
    The walk starts where the grid stands when the curve before it was
    read there at this anode voltage; otherwise nothing is known of that
    state, and the grid starts from its rest bias. Only a curve the ones
    before it put far below every limit is entered in one stride — and
    read, and taken back if the reading says otherwise.

    ``ug2`` is the screen voltage the readings are judged with;
    ``screen_at`` the one that follows the anode (None: the screen is left
    alone); ``at_rest`` a reading of the tube as it stands, where its
    voltages have just been brought up under the rest bias.
    """
    if not _has_limits(ctx):
        _go_to(ctx, ua=ua, ug1=ug1,
               ug2=None if screen_at is None else screen_at(ua))
        return WalkEnd(reached=True, at=ug1)
    now = ctx.outputs_now()
    before = at_rest
    plan = GRID_WALK
    known: Optional[WalkEnd] = None
    if (before is None and curves and ug1 >= now.ug1
            and abs(now.ug1 - curves[-1][0]) <= _GRID_STANDS_V):
        before = _read_before(curves[-1], ua, ug2)
        if before is not None:
            _go_to(ctx, ua=ua,
                   ug2=None if screen_at is None else screen_at(ua))
            if _entry_is_far_below(ctx, curves, ua, ug1, ug2):
                plan = stride(ug1 - now.ug1, GRID_WALK)
            rise = _rise_before(curves, ua, ug2)
            if rise is not None:
                known = WalkEnd(reached=True, at=now.ug1, rise=rise)
    start = now.ug1
    if before is None:
        start = min(rest_bias(ctx.settings.calibration), ug1)
        brought = _bring_the_anode(
            ctx, ua=ua, ug1=start, ug2=ug2, screen_at=screen_at,
            curve_before=curves[-1][1] if curves else ())
        if not brought.reached:
            return brought
        before = brought.last
    end = walk(start=start, target=ug1, settle=ctx.settle_ug1,
               read=ctx.read_point, limits=_limits(ctx), plan=plan,
               before=before, after=known, stopped=ctx.stopped)
    if end.steps > 1 or not end.reached:
        log.info("Ug1=%.1f at Ua=%.0f: grid walked from %.2f in %d "
                 "sub-steps%s", ug1, ua, start, end.steps,
                 "" if end.reached else
                 (" — stopped at %.2f" % end.at) + (
                     ", the %s limit in the way" % end.stopped_by
                     if end.stopped_by else ""))
    return end


def _raise_the_screen(ctx: _SweepCtx, *, ug2: float,
                      entry_idx: int) -> Tuple[int, WalkEnd]:
    """Bring the screen to its level, with the grid at its rest bias and the
    anode at the grid point its first curve is entered at.

    That bias does not shut every tube: at 300 V of screen an ECL82 took
    twice the power of its anode there, and nothing had been read yet. So
    the screen is walked up, with a reading after every sub-step, and the
    anode lowered where its power stands in the way. Returns the grid point
    the anode stands at.
    """
    ua = ctx.ua_values[entry_idx]
    if not _has_limits(ctx):
        _go_to(ctx, ua=ua, ug1=ctx.ug1_values[0], ug2=ug2)
        return entry_idx, WalkEnd(reached=True, at=ug2)
    first = min(ctx.outputs_now().ug2, ug2)
    _go_to(ctx, ua=ua, ug1=min(rest_bias(ctx.settings.calibration),
                               ctx.ug1_values[0]), ug2=first)

    def up(at: float, before: Optional[Dict],
           after: Optional[WalkEnd]) -> WalkEnd:
        return walk(start=at, target=ug2, settle=ctx.settle_ug2,
                    read=ctx.read_point, limits=_limits(ctx),
                    plan=REST_WALK, before=before, after=after,
                    stopped=ctx.stopped)

    idx, end = _lowering_the_anode(ctx, entry_idx, up(first, None, None),
                                   up, (), "Ug2=%.0f" % ug2)
    if not end.reached and not end.interrupted:
        log.warning("Ug2=%.0f: with the grid at its rest bias the %s limit "
                    "stands in the way of this screen voltage at Ua=%.0f — "
                    "it stays at %.0f", ug2, end.stopped_by,
                    ctx.ua_values[idx], end.at)
    return idx, end


def _enter_from_above(
    ctx: _SweepCtx, *, ug1: float, ug2: float, entry_idx: int,
    curves: List[_Measured],
    at_rest: Optional[Dict] = None,
) -> Tuple[int, WalkEnd]:
    """Enter a curve whose screen has a supply of its own: the grid is
    walked open at the entry anode voltage, the anode lowered where its
    power stands in the way. Returns the grid point entered at.
    """
    def open_on(at: float, before: Optional[Dict],
                after: Optional[WalkEnd]) -> WalkEnd:
        return walk(start=at, target=ug1, settle=ctx.settle_ug1,
                    read=ctx.read_point, limits=_limits(ctx),
                    plan=GRID_WALK, before=before, after=after,
                    stopped=ctx.stopped)

    return _lowering_the_anode(
        ctx, entry_idx,
        _open_the_grid(ctx, ug1=ug1, ua=ctx.ua_values[entry_idx], ug2=ug2,
                       curves=curves, at_rest=at_rest),
        open_on, curves[-1][1] if curves else (),
        "Ug1=%.1f Ug2=%.0f" % (ug1, ug2))


def _lowering_the_anode(
    ctx: _SweepCtx, entry_idx: int, end: WalkEnd,
    go_on: Callable[[float, Optional[Dict], Optional[WalkEnd]], WalkEnd],
    curve_before: Sequence[Dict], what: str,
) -> Tuple[int, WalkEnd]:
    """Take a walk of the grid or of the screen further than the anode power
    lets it at this anode voltage: the anode is walked one grid point down —
    there it takes less and the screen more, so the screen is watched on the
    way — and the walk goes on from where it stood. Returns the grid point
    the anode came to.
    """
    idx = entry_idx
    screen_only = Limits(pg2_w=ctx.pg2_limit, ig2_ma=ctx.ig2_limit)
    while (not end.reached and not end.interrupted
           and end.stopped_by == CROSSES_PA and idx > 0):
        lower = ctx.ua_values[idx - 1]
        down = walk(start=ctx.ua_values[idx], target=lower,
                    settle=ctx.settle_ua, read=ctx.read_point,
                    limits=screen_only, plan=ANODE_WALK, before=end.last,
                    stopped=ctx.stopped,
                    at_most=screen_at_most(curve_before))
        if not down.reached:
            return idx, down
        idx -= 1
        log.info("%s: entry lowered to Ua=%.0f — the anode power stood in "
                 "the way above it", what, lower)
        end = go_on(end.at, down.last, end)
    return idx, end


def _not_started(ctx: _SweepCtx, ug1: float, ug2: float,
                 in_the_way: Optional[str], ua: float) -> None:
    """Record a curve whose grid could not be brought to its bias."""
    status = _NOT_STARTED.get(in_the_way or CROSSES_PA,
                              CURVE_STATUS_PA_FIRST)
    ctx.record(ug1, ug2, status)
    log.warning(
        "Ug1=%.1f Ug2=%.0f: the %s limit stands in the way of this grid "
        "bias at Ua=%.0f — curve not started", ug1, ug2,
        in_the_way or CROSSES_PA, ua)
    ctx.tell({"event": SCAN_EVENT_CURVE_DONE, "ug2": ug2, "ug1": ug1})


def _broken_off_on_the_way_in(ctx: _SweepCtx, ug1: float, ug2: float,
                              status: str) -> None:
    """Record a curve the run was broken off before, on the way to its first
    point. No limit of the tube stood in its way: the curves after it are
    wanted, and whoever was asked has said so."""
    ctx.record(ug1, ug2, status)
    log.warning("Ug1=%.1f Ug2=%.0f: broken off on the way in (%s) — on to "
                "the next curve", ug1, ug2, status)
    ctx.tell({"event": SCAN_EVENT_CURVE_DONE, "ug2": ug2, "ug1": ug1})


def _log_instrument_current(ctx: _SweepCtx, status: str, ug1: float,
                            break_point: Optional[Dict],
                            n_points: int) -> None:
    """Log a curve ended by the anode current the instrument measures up
    to; nothing for a curve that ended any other way."""
    if status not in (CURVE_STATUS_IA_BREAK, CURVE_STATUS_IA_FIRST):
        return
    if break_point is not None:
        log.warning(
            "Ug1=%.1f: Ia=%.1fmA read at Ua=%.0f, over the %.1fmA the run "
            "keeps the instrument under — curve ended, %d points", ug1,
            break_point[_IA_KEY], break_point["ua"], ctx.ia_limit, n_points)
    else:
        log.warning(
            "Ug1=%.1f: curve ended short of the %.1fmA the run keeps the "
            "instrument under, %d points", ug1, ctx.ia_limit, n_points)


def _down_walk_ended(gone: WalkEnd, ua: float,
                     at_most: Bound) -> Tuple[str, Dict]:
    """Why a way down ended before the anode voltage ``ua``, and the
    point to tell it by: a reading found over a screen limit, or — the
    walk rested short of the limit — the screen current there may be."""
    if gone.measured_over and gone.over_reading is not None:
        return (CROSSES_PG2 if gone.stopped_by == CROSSES_PG2
                else CROSSES_IG2), gone.over_reading
    ig2 = at_most(gone.last, ua)[CROSSES_IG2] if gone.last else 0.0
    if gone.last and gone.rise is not None:
        ig2 = max(ig2, gone.last.get(_IG2_KEY, 0.0)
                  + gone.rise[CROSSES_IG2] * abs(gone.at - ua))
    reason = (CROSSES_PG2 if gone.stopped_by == CROSSES_PG2
              else _BREAK_IG2_PREDICT)
    return reason, {"ua": ua, _IG2_KEY: ig2, _IG2_AHEAD_KEY: ig2}


def _ends_the_sweep(ctx: _SweepCtx, consecutive: int, ug1: float,
                    level: Optional[float], words: str) -> bool:
    """Whether as many curves in a row have nothing under the limits as end
    the sweep — the curves after them, with the grid opened further, would
    fare no better. ``level``: the voltage of a screen with a supply of its
    own; ``words``: what the log says of it."""
    if consecutive < _MAX_CONSECUTIVE_PA_BREAKS:
        return False
    log.warning("%s", words.format(count=consecutive, ug1=ug1, ug2=level))
    event = {"event": SCAN_EVENT_PA_SWEEP_ABORT, "consecutive": consecutive,
             "ug1": ug1}
    ctx.tell(event if level is None else {**event, "ug2": level})
    return True


def _forecast_step(
    ctx: _SweepCtx,
    measured: List[Dict],
    ua: float,
    previous: Optional[List[Dict]] = None,
    screen_at: Optional[Callable[[float], float]] = None,
) -> Tuple[Optional[str], Optional[float]]:
    """What the forecast says of the step up to ``ua``: the limit it would
    cross (None: the step may be taken) and, when it would cross one, the
    shorter step that ends the curve below the limit (None: no step worth
    taking is left).

    ``measured`` are the points of this curve so far, ``previous`` the
    curve before it. ``screen_at`` gives the screen voltage that goes with
    an anode voltage where the screen follows the anode; without it only
    the anode power is forecast.
    """
    if not measured:
        return None, None
    limits = _limits(ctx)

    def crossed(at: float, held_to: Limits) -> Optional[str]:
        ia = predicted(measured, _IA_KEY, at, previous)
        if screen_at is None:
            return crossing(ia, None, at, 0.0, held_to)
        ig2 = predicted(measured, _IG2_KEY, at, previous)
        return crossing(ia, ig2, at, screen_at(at), held_to)

    # A quantity that is held to a limit and cannot be estimated at the
    # next point is not a quantity that "crosses nothing": the step is
    # not one to take on a forecast, and the sweep walks it instead.
    watched = []
    if limits.pa_w > 0 or limits.ia_ma > 0:
        watched.append(_IA_KEY)
    if screen_at is not None and (limits.pg2_w > 0 or limits.ig2_ma > 0):
        watched.append(_IG2_KEY)
    if any(predicted(measured, key, ua, previous) is None
           for key in watched):
        return _NO_ESTIMATE, None

    reason = crossed(ua, limits)
    if reason is None:
        return None, None
    last_ua = measured[-1]["ua"]
    aim = limits.aimed_at()
    shorter = shorter_step(lambda at: crossed(at, aim) is not None, last_ua, ua)
    log.info("Ug1=%.1f: the step to Ua=%.0f is forecast to cross the %s "
             "limit — %s", measured[-1].get("ug1", 0.0), ua, reason,
             ("the curve ends at Ua=%.0f" % last_ua) if shorter is None
             else ("ending the curve with a step to Ua=%.0f" % shorter))
    return reason, shorter


def _anode_and_its_screen(
    ctx: _SweepCtx, screen_at: Optional[Callable[[float], float]],
) -> Callable[[float], float]:
    """Command the anode, and the screen that follows it: going up the
    anode first, and the screen waits; going down - a walk that read over
    a limit takes them back - the screen first: above its anode it takes
    the current of the cathode (104 % of the screen limit of an ECL82,
    two thirds of a second)."""
    def settle(ua: float) -> float:
        down = screen_at is not None and ua < ctx.outputs_now().ua
        if down:
            ctx.settle_ug2(screen_at(ua))
        ctx.settle_ua(ua)
        if screen_at is not None and not down:
            ctx.settle_ug2(screen_at(ua))
        return ua
    return settle


@dataclass
class _Walked:
    """A step up a curve that was walked, not taken on a forecast."""
    # the reading to keep: at the grid point, or where the walk came to
    # rest short of it (None: the walk did not move, or was interrupted)
    point: Optional[Dict]
    # the limit that ended the curve short of the grid point
    ended_by: Optional[str]
    end: WalkEnd


def _walk_up(ctx: _SweepCtx, last: Dict, target: float,
             screen_at: Optional[Callable[[float], float]],
             after: Optional[WalkEnd]) -> _Walked:
    """Go up a curve to a grid point the forecast can say nothing of —
    a curve of one point with no curve before it reaching that far, a
    curve still at cut-off — in sub-steps that stop short of a limit.

    ``last`` is the last point of the curve, ``after`` the walk of the
    step before when that was walked too: far from a limit a walk that
    carries on costs one reading a step, like a step of the grid.
    """
    limits = _limits(ctx) if screen_at is not None else _anode_limits(ctx)
    end = walk(start=last["ua"], target=target,
               settle=_anode_and_its_screen(ctx, screen_at),
               read=ctx.read_point, limits=limits, plan=ANODE_WALK,
               before=last, after=after, stopped=ctx.stopped)
    moved = end.last is not None and end.last is not last
    ended_by = (None if end.reached or end.interrupted
                else end.stopped_by or CROSSES_PA)
    if ended_by is not None:
        log.info("Ug1=%.1f: the walk up to Ua=%.0f ends at Ua=%.0f — the "
                 "%s limit stands before it", last.get("ug1", 0.0), target,
                 end.at, ended_by)
    return _Walked(point=end.last if moved and not end.interrupted else None,
                   ended_by=ended_by, end=end)


class _Climb:
    """The way up a curve: one point of the grid after another, and, where
    the forecast refuses a grid point, shorter steps towards it — asked
    about again after each, from the closer point."""

    def __init__(self, grid: List[float], start_idx: int = 0) -> None:
        self._grid = grid
        self._idx = start_idx
        self._shorts_here = 0   # shorter steps since the last grid point

    def more(self) -> bool:
        return self._idx < len(self._grid)

    def target(self) -> float:
        """The grid point the curve is heading for."""
        return self._grid[self._idx]

    def step(self, crosses: Optional[str],
             shorter: Optional[float]) -> Optional[float]:
        """The anode voltage to go to, given what the forecast said of the
        step to the target; None when the curve ends where it is: the
        forecast refuses the target and no shorter step is left, or as
        many were taken towards it as are allowed."""
        if not crosses:
            ua = self._grid[self._idx]
            self._idx += 1
            self._shorts_here = 0
            return ua
        if shorter is None or self._shorts_here >= _MAX_SHORT_STEPS:
            return None
        self._shorts_here += 1
        return shorter


def _without(points: List[Dict], left_out: List[Dict]) -> List[Dict]:
    """The points of a curve without the ones off the grid that brought it
    up to a limit: the refinement works between the points of the grid."""
    return [point for point in points
            if not any(point is short for short in left_out)]


def _grid_idx_at_or_below(told: float, grid: List[float]) -> int:
    """The highest point of a sorted grid that is not above the voltage
    ``told``."""
    best = 0
    for index, ua in enumerate(grid):
        if ua <= told + _GRID_MATCH_V:
            best = index
    return best


def _entry_below_the_limit(ctx: _SweepCtx, curves: List[_Measured],
                           ug1: float, entry_idx: int) -> int:
    """Where a curve may be entered, by what the curves measured before
    it at this screen voltage forecast for it: the highest grid point at
    or below ``entry_idx`` whose anode power is not forecast over the
    limit. Where they say nothing it stays as it was.

    A guess to start from: whether the curve can be started there is found
    out by the walk of its grid (``_enter_from_above``), and that of its
    screen, which takes more the lower the anode stands.
    """
    # Only the anode power is a reason to enter lower: the anode current
    # hardly falls with the anode voltage of a tube with a screen of its
    # own, and a curve it stands in the way of is not entered at all.
    power = Limits(pa_w=ctx.pa_limit)
    idx = entry_idx
    while idx > 0:
        ua = ctx.ua_values[idx]
        ia = over_grid(curves, _IA_KEY, ua, ug1)
        if crossing(ia, None, ua, 0.0, power) is None:
            break
        idx -= 1
    if idx != entry_idx:
        log.info("Ug1=%.1f: entry lowered from Ua=%.0f to Ua=%.0f — the "
                 "curves before forecast the anode power over the limit "
                 "above it", ug1, ctx.ua_values[entry_idx],
                 ctx.ua_values[idx])
    return idx


# ── one curve ────────────────────────────────────────────────────────────

@dataclass
class _Curve:
    """A curve under way: what has been measured of it, and what ended it."""
    ug1: float
    # the screen voltage it is told with; one that follows the anode goes
    # with the last point the anode was sent to
    ug2: float
    # the points of its way up, with the anode voltage each was told; the
    # last of them may stand over a limit, which ended the way there
    up: List[Dict] = field(default_factory=list)
    up_told: List[float] = field(default_factory=list)
    # ... and of its way down, from the top
    down: List[Dict] = field(default_factory=list)
    down_told: List[float] = field(default_factory=list)
    # those of the way up that stand off the grid: they brought the curve up
    # to a limit
    short: List[Dict] = field(default_factory=list)
    # what refinement put between all these: points of the curve as well
    refined: List[Dict] = field(default_factory=list)
    # The way up was left out, and only the way down is measured.
    skips_up: bool = False
    # What ended it before the end of its grid: a limit (``CROSSES_*``) or
    # ``_BREAK_IG2_PREDICT``. And the point to tell that by; none where the
    # forecast ended it below the limit.
    ended_by: Optional[str] = None
    ended_at: Optional[Dict] = None
    # The way up ended on a reading over the limit, not short of it.
    read_over: bool = False
    # Nothing of it stands under the limits: the curves after it, with the
    # grid opened further, would fare no better.
    fruitless: bool = False
    # what it is called where the run was broken off in it
    broken_off: Optional[str] = None

    def points(self) -> List[Dict]:
        """All of it, in the order it was measured in."""
        return self.up + self.down + self.refined

    @property
    def over_at_the_entry(self) -> bool:
        """The first point of the way up was read over a limit."""
        return self.read_over and len(self.up) <= 1

    def found_over(self, limit: str, reading: Dict) -> None:
        """A reading over a limit, which ends the way up."""
        self.ended_by, self.ended_at, self.read_over = limit, reading, True
        self.fruitless = not self.up


def _go_up(ctx: _SweepCtx, curve: _Curve,
           previous: Optional[List[Dict]], *, start_idx: int = 0,
           screen_at: Optional[Callable[[float], float]] = None) -> None:
    """The way up a curve from a point of the grid on, until the grid or a
    limit ends it.

    ``previous`` is the curve before it: the forecast goes by it as well.
    ``screen_at`` gives the screen voltage that goes with an anode voltage,
    where the screen follows the anode.
    """
    climb = _Climb(ctx.ua_values, start_idx)
    # the walk of the step before, when that step was walked
    carried: Optional[WalkEnd] = None
    while curve.ended_by is None and climb.more() and not ctx.stopped():
        crosses, shorter = _forecast_step(ctx, curve.up, climb.target(),
                                          previous, screen_at)
        if crosses == _NO_ESTIMATE:
            carried = _walk_a_step(ctx, curve, climb, carried, screen_at)
            if carried is None:
                return
            continue
        carried = None
        ua = climb.step(crosses, shorter)
        if ua is None:
            curve.ended_by = crosses
        else:
            _take_a_step(ctx, curve, ua, crosses, screen_at)


def _walk_a_step(ctx: _SweepCtx, curve: _Curve, climb: _Climb,
                 carried: Optional[WalkEnd],
                 screen_at: Optional[Callable[[float], float]],
                 ) -> Optional[WalkEnd]:
    """A step the forecast can say nothing of (``_walk_up``). Returns the
    walk, for the next one to carry on from; None - the way up is over."""
    try:
        walked = _walk_up(ctx, curve.up[-1], climb.target(), screen_at,
                          carried)
    except _SkipPoint:
        return None
    if walked.point is not None:
        if screen_at is not None:
            curve.ug2 = screen_at(walked.point["ua"])
        curve.up.append(walked.point)
        curve.up_told.append(walked.end.at)
        ctx.tell(walked.point)
        if walked.ended_by is not None:
            # (the curve ends where the walk came to rest)
            curve.short.append(walked.point)
    curve.ended_by = walked.ended_by
    if walked.end.interrupted or walked.ended_by is not None:
        return None
    climb.step(None, None)
    return walked.end


def _take_a_step(ctx: _SweepCtx, curve: _Curve, ua: float,
                 crosses: Optional[str],
                 screen_at: Optional[Callable[[float], float]]) -> None:
    """A step up the curve and the point there: a point of the grid or, with
    the forecast refusing that one for a limit (``crosses``), a shorter step
    towards it. A point of the grid that is not read is left out, a shorter
    step that is not read ends the curve. A reading over a limit on the anode
    side is kept, the last one of its curve; one over a limit of the screen
    is not."""
    if screen_at is not None:
        curve.ug2 = screen_at(ua)
    try:
        # The anode before the screen: on the way up the tube stands for a
        # moment at the new anode voltage with the old, lower screen, which
        # lowers the screen current.
        ctx.settle_ua(ua)
        if screen_at is not None:
            ctx.settle_ug2(curve.ug2)
        point = ctx.read_point()
    except _SkipPoint:
        point = None
    if point is None:
        curve.ended_by = crosses
        return
    over = _over_anode(ctx, point)
    over_the_screen = _over_screen(ctx, point, curve.ug2)
    if over is not None:
        curve.found_over(over, point)
    elif over_the_screen is not None and screen_at is not None:
        # A screen that follows the anode: its current and its dissipation
        # only grow along the curve. After the first reading over a limit
        # every later one is further over it and would be left out as well,
        # with the screen in a growing overload for the rest of the curve: its
        # thermal time constant is seconds, and the trip of the instrument
        # (OVERIG) comes with its converter full - it protects the instrument,
        # not the rating of the tube.
        curve.found_over(over_the_screen, point)
        return
    elif over_the_screen is not None:
        # With a supply of its own the screen takes less further up: the
        # point is left out, and those after it come back under the limit.
        curve.ended_by = crosses
        return
    curve.up.append(point)
    curve.up_told.append(ua)
    ctx.tell(point)
    if over is None and crosses:
        # A shorter step: the grid point it stopped short of is asked about
        # again, from this closer point.
        curve.short.append(point)


def _refine(ctx: _SweepCtx, curve: _Curve, measured: List[Dict], *,
            screen_follows: bool = False) -> None:
    """More points between those of a curve just measured, where it bends
    (``lm19/scan/refine.py``)."""
    _refine_curve_inline(
        _without(measured, curve.short), ctx.ua_values, ctx.settings,
        ctx.settle_ua, ctx.settle_ug2 if screen_follows else None,
        ctx.read_point, ctx.progress, ctx.stop, ctx.pa_limit, ctx.pg2_limit,
        ctx.ig2_limit, into=curve.refined)


# ── what is told of a curve ──────────────────────────────────────────────

@dataclass(frozen=True)
class _Words:
    """What the log says of the curves of a sweep, where the three sweeps say
    it in words of their own."""
    # what a curve is called
    curve: str
    # so many of them in a row had nothing under the limits
    gives_up: str
    over_at_first: str = "Pa exceeded at first"
    # ... after the figures of that point
    nothing_kept: str = ", no data"
    interrupted: str = "interrupted"
    # of a curve a limit of the screen has ended: among its figures, and after
    # its points
    among_the_figures: str = ""
    why: str = ""
    # the points refinement added are counted among those of the curve
    counts_refined: bool = False


_OF_A_TRIODE = _Words(
    curve="Ug1={ug1:.1f}",
    gives_up="Pa exceeded on first Ua for {count} consecutive Ug1 curves "
             "— aborting sweep at Ug1={ug1:.1f}",
    over_at_first="Pa exceeded on first",
    interrupted="interrupted (user/heater)")
_OF_A_TIED_SCREEN = _Words(
    curve="Ug1={ug1:.1f} Ug2~{ug2:.0f}",
    gives_up="Protection break on first Ua for {count} consecutive Ug1 "
             "curves — aborting sweep at Ug1={ug1:.1f}",
    nothing_kept="",
    why=" — track sweep stopped: {quantity} only grows with Ua")
_OF_A_SCREEN_LEVEL = _Words(
    curve="Ug1={ug1:.1f} Ug2={ug2:.0f}",
    gives_up="No safe Ua for {count} consecutive Ug1 curves at "
             "Ug2={ug2:.0f} — aborting at Ug1={ug1:.1f}",
    among_the_figures=", last safe Ua={last_safe:.0f}",
    counts_refined=True)
# ... of curves that could not be started, in any of them
_NONE_STARTED = ("A limit at the first point of {count} consecutive Ug1 "
                 "curves — the sweep ends at Ug1={ug1:.1f}")


def _status_of(ctx: _SweepCtx, curve: _Curve) -> str:
    """What a curve is called in the summary: by what ended it, and not by
    the count of its points — on a way down over the anode power some are
    left out of a curve that is complete."""
    if curve.broken_off is not None:
        return curve.broken_off
    if ctx.stopped():
        return ctx.stop_status()
    if curve.ended_by == _BREAK_IG2_PREDICT:
        return CURVE_STATUS_IG2_PREDICT
    if curve.fruitless:
        return _NOT_STARTED[curve.ended_by or CROSSES_PA]
    if curve.ended_by is not None:
        return _ENDED_SHORT[curve.ended_by]
    return CURVE_STATUS_COMPLETED


def _tell_of(ctx: _SweepCtx, curve: _Curve, words: _Words) -> None:
    """A curve is over: its event, its line of the summary, its line of the
    log."""
    ctx.tell({"event": SCAN_EVENT_CURVE_DONE, "ug2": curve.ug2, "ug1": curve.ug1})
    status = _status_of(ctx, curve)
    ctx.record(curve.ug1, curve.ug2, status, points=len(curve.points()))
    _log_the_curve(ctx, curve, status, words)


def _log_the_curve(ctx: _SweepCtx, curve: _Curve, status: str,
                   words: _Words) -> None:
    """How a curve ended, with the figures of what ended it where something
    was read or reckoned there."""
    who = words.curve.format(ug1=curve.ug1, ug2=curve.ug2)
    count = len(curve.points() if words.counts_refined else curve.up)
    at = curve.ended_at
    _log_instrument_current(ctx, status, curve.ug1, at, count)
    if status == CURVE_STATUS_COMPLETED:
        log.info("%s: %d points, completed%s", who, count,
                 " (skip_up)" if curve.skips_up else "")
    elif status == ctx.stop_status():
        log.info("%s: %s, %d points", who, words.interrupted, count)
    elif at is None:
        return
    elif status in (CURVE_STATUS_PA_PARTIAL, CURVE_STATUS_PA_FIRST):
        first = status == CURVE_STATUS_PA_FIRST
        log.warning("%s: %s Ua=%.0f (Pa=%.2fW, limit=%.2fW)%s", who,
                    words.over_at_first if first else "Pa break at", at["ua"],
                    figures(at)[CROSSES_PA], ctx.pa_limit,
                    words.nothing_kept if first else ", %d points" % count)
    elif status in _ENDED_BY_THE_SCREEN:
        what, read = _screen_figures(ctx, curve, at, status)
        log.warning(
            "%s: %s at Ua=%.0f (%s%s), %d points%s", who, what, at["ua"], read,
            words.among_the_figures.format(last_safe=curve.down[-1]["ua"]) if curve.down else "",
            count, words.why.format(quantity=CURVE_STOPS_AT_LIMIT[status]))


def _screen_figures(ctx: _SweepCtx, curve: _Curve, at: Dict,
                    status: str) -> Tuple[str, str]:
    """What a limit of the screen did to a curve, and the figures of it."""
    if status == CURVE_STATUS_IG2_PREDICT:
        return "Ig2 predict break", "predicted Ig2=%.2fmA, limit=%.2fmA" % (
            at[_IG2_AHEAD_KEY], ctx.ig2_limit)
    if status in (CURVE_STATUS_IG2_BREAK, CURVE_STATUS_IG2_FIRST):
        return "Ig2 break", "Ig2=%.2fmA, limit=%.2fmA" % (
            at[_IG2_KEY], ctx.ig2_limit)
    # (a step the curve ended short of was not taken: what is known of it is
    # an estimate, and read as a measurement it was 138 % of the limit on a
    # tube that had not been over it)
    what = ("Pg2 is forecast over the limit" if _IG2_AHEAD_KEY in at
            else "Pg2 break")
    return what, "Pg2=%.2fW, limit=%.2fW" % (
        curve.ug2 * at[_IG2_KEY] / MW_PER_W, ctx.pg2_limit)


# ── the curves of a sweep ────────────────────────────────────────────────

@runtime_checkable
class _Way(Protocol):
    """How a sweep takes a curve: what the three do each in their own way.
    The rest is one (``_sweep_the_curves``)."""

    words: _Words
    # the screen voltage a curve is told with that was not begun, and one
    # that was given up on the way to its first point
    idle_ug2: float
    entry_ug2: float
    # that of a screen with a supply of its own
    level: Optional[float]

    def enter(self, ug1: float) -> Tuple[float, WalkEnd]:
        """Bring the tube to the first point of the curve at ``ug1``: the
        anode voltage of it, and how the way there ended."""

    def measure(self, ug1: float) -> _Curve:
        """The curve the tube stands at the first point of."""


def _sweep_the_curves(ctx: _SweepCtx, way: _Way) -> List[Dict]:
    """The curves of a sweep one after another, the grid opened further for
    each. Returns their points."""
    points: List[Dict] = []
    in_a_row = 0            # curves with nothing under the limits
    given_up = False
    for ug1 in ctx.ug1_values:
        if given_up or ctx.stopped():
            ctx.record(ug1, way.idle_ug2, CURVE_STATUS_ABORTED if given_up
                       else ctx.stop_status())
            continue
        try:
            ua, entry = way.enter(ug1)
        except _SkipPoint:
            ctx.record(ug1, way.idle_ug2, ctx.stop_status())
            continue
        except _BreakSweep as broken:
            _broken_off_on_the_way_in(ctx, ug1, way.entry_ug2, broken.status)
            continue
        if entry.interrupted:
            ctx.record(ug1, way.idle_ug2, ctx.stop_status())
            continue
        if not entry.reached:
            # A limit stands in the way of this grid bias at every entry the
            # other limits allow.
            _not_started(ctx, ug1, way.entry_ug2, entry.stopped_by, ua)
            in_a_row += 1
            given_up = _ends_the_sweep(ctx, in_a_row, ug1, way.level,
                                       _NONE_STARTED)
            continue
        curve = way.measure(ug1)
        points += curve.points()
        _tell_of(ctx, curve, way.words)
        if curve.fruitless and curve.broken_off is None:
            in_a_row += 1
            given_up = _ends_the_sweep(ctx, in_a_row, ug1, way.level,
                                       way.words.gives_up)
        else:
            in_a_row = 0
    return points


class _FromTheFoot:
    """The curves of a triode, and of a pentode whose screen follows its
    anode (``screen_at``): each is entered at the first anode voltage of the
    grid and goes up from there."""

    level: Optional[float] = None
    idle_ug2 = 0.0

    def __init__(self, ctx: _SweepCtx, words: _Words,
                 screen_at: Optional[Callable[[float], float]] = None) -> None:
        self.words = words
        self.entry_ug2 = (0.0 if screen_at is None
                          else screen_at(ctx.ua_values[0]))
        self._ctx = ctx
        self._screen_at = screen_at
        # The curves measured so far: what the entry of the next one is
        # judged by.
        self._curves: List[_Measured] = []
        # where the screen was sent last
        self._ug2 = 0.0

    def enter(self, ug1: float) -> Tuple[float, WalkEnd]:
        foot = self._ctx.ua_values[0]
        return foot, _open_the_grid(self._ctx, ug1=ug1, ua=foot,
                                    ug2=self.entry_ug2, curves=self._curves,
                                    screen_at=self._screen_at)

    def measure(self, ug1: float) -> _Curve:
        ctx = self._ctx
        curve = _Curve(ug1, self._ug2)
        previous = next((points for _, points in reversed(self._curves)
                         if len(points) > 1), None)
        try:
            _go_up(ctx, curve, previous, screen_at=self._screen_at)
            _refine(ctx, curve, curve.up,
                    screen_follows=self._screen_at is not None)
        except _BreakSweep as broken:
            curve.broken_off = broken.status
        if curve.up:
            self._curves.append((ug1, curve.up))
        self._ug2 = curve.ug2
        return curve


class _AtAScreenLevel:
    """The curves of a pentode at one voltage of a screen with a supply of
    its own.

    A curve is entered at the grid point closest to the voltage of the screen
    and goes both ways from there. Once one had to end below that point, the
    ones after it leave their way up out — the anode power only grows as the
    grid opens — and go down from the highest anode voltage that was safe on
    the curve before.
    """

    words = _OF_A_SCREEN_LEVEL

    def __init__(self, ctx: _SweepCtx, ug2: float) -> None:
        self.level = self.idle_ug2 = self.entry_ug2 = ug2
        # The tube cannot be brought to this screen voltage under the rest
        # bias of its grid: a higher one is harder on it still.
        self.out_of_reach = False
        self._ctx = ctx
        # The anode is always commanded — never skipped on the strength of a
        # remembered voltage — so the screen is not raised over an anode that
        # a way down left low.
        self._start_idx = _closest_grid_idx(ug2, ctx.ua_values)
        # How the screen was brought up. None: it is not up, the protection
        # of the tester took it off, and the next curve brings it there first
        # instead of measuring at a screen of 0 V.
        self._raised: Optional[WalkEnd] = None
        # a reading of the tube as it stands then, the grid at rest still
        self._at_rest: Optional[Dict] = None
        # The curves of this level measured so far: what the entry of the next
        # one is forecast from.
        self._curves: List[_Measured] = []
        # the grid point of the highest anode voltage that was safe on the
        # curve before
        self._safe_entry_idx: Optional[int] = None
        # where the curve under way was entered, and whether to go down only
        self._entry_idx = self._start_idx
        self._skips_up = False

    def raise_the_screen(self) -> None:
        """Bring the screen to its level, before the first curve of it."""
        try:
            self._start_idx, self._raised = _raise_the_screen(
                self._ctx, ug2=self.level, entry_idx=self._start_idx)
            self._at_rest = self._raised.last
        except _BreakSweep:
            # broken off on the way to the level: its first curve sets it
            pass

    def enter(self, ug1: float) -> Tuple[float, WalkEnd]:
        safe = self._safe_entry_idx
        self._skips_up = safe is not None and safe < self._start_idx
        # The curves before say where the anode power lets this one in — a
        # guess to start from: the walk of the grid is what finds out, and
        # lowers the entry further where it must.
        self._entry_idx = _entry_below_the_limit(
            self._ctx, self._curves, ug1,
            safe if self._skips_up else self._start_idx)
        try:
            entry = self._open_over_the_screen(ug1)
        except _BreakSweep:
            # the anode and the screen are at zero
            self._raised = None
            raise
        self._at_rest = None        # (the grid has left its rest bias)
        return self._ctx.ua_values[self._entry_idx], entry

    def _open_over_the_screen(self, ug1: float) -> WalkEnd:
        """The grid opened over a screen that stands at its level, brought
        there again if a trip took it off."""
        if self._raised is None:
            self._entry_idx, self._raised = _raise_the_screen(
                self._ctx, ug2=self.level, entry_idx=self._entry_idx)
            self._at_rest = self._raised.last
        raised = self._raised
        if raised.reached:
            self._entry_idx, entry = _enter_from_above(
                self._ctx, ug1=ug1, ug2=self.level, entry_idx=self._entry_idx,
                curves=self._curves, at_rest=self._at_rest)
            return entry
        self.out_of_reach = not raised.interrupted
        if raised.interrupted:
            self._raised = None     # (the next curve tries again)
        return raised

    def measure(self, ug1: float) -> _Curve:
        curve = _Curve(ug1, self.level, skips_up=self._skips_up)
        try:
            self._measure_both_ways(curve)
        except _BreakSweep as broken:
            # The anode and the screen are at zero: the next curve of this
            # level brings them up first, and the interruption is told.
            self._raised = None
            curve.broken_off = broken.status
            log.warning(
                "Ug2~%.0f Ug1=%.1f: the curve was broken off (%s) — "
                "re-establishing Ug2 for the next one", self.level, ug1,
                broken.status)
        return curve

    def _measure_both_ways(self, curve: _Curve) -> None:
        ctx, entry_idx = self._ctx, self._entry_idx
        if not curve.skips_up:
            _go_up(ctx, curve, self._curves[-1][1] if self._curves else None,
                   start_idx=entry_idx)
        # With no way up the point it was entered at is still to be measured.
        self._go_down(curve, entry_idx if curve.skips_up else entry_idx - 1)
        measured = curve.down[::-1] + curve.up
        if len(measured) > 1:
            self._curves.append((curve.ug1, measured))
        _refine(ctx, curve, measured)
        # (over a limit where it was entered, it may have points below)
        curve.fruitless = not curve.down and (curve.skips_up
                                              or curve.over_at_the_entry)
        self._note_the_safe_point(curve)

    def _go_down(self, curve: _Curve, top_idx: int) -> None:
        """The way down a curve, from the grid point ``top_idx``. The anode
        lands first at the point the curve was entered at — or, if that was
        read over a limit, right below it."""
        ctx = self._ctx
        if top_idx < 0 or ctx.stopped():
            return
        landing = ctx.ua_values[top_idx if curve.over_at_the_entry
                                else self._entry_idx]
        try:
            ctx.settle_ua(landing)
        except _SkipPoint:
            return
        descent = _Descent(ctx, curve, landing,
                           self._curves[-1][1] if self._curves else ())
        for ua, is_grid in _build_down_sweep_ua(
                ctx.ua_values[top_idx::-1], landing,
                ctx.settings.down_max_step_v):
            if ctx.stopped():
                return
            point = descent.step(ua)
            if point is not None:
                over = _over_screen(ctx, point, self.level)
                if over is not None:
                    descent.ended = over, point
            if descent.ended is not None:
                curve.ended_by, curve.ended_at = descent.ended
                return
            # (the anode power falls on the way down: a point over it is left
            # out, and the way goes on)
            if (point is not None and is_grid
                    and not _exceeds_pa(point, ctx.pa_limit)):
                curve.down.append(point)
                curve.down_told.append(ua)
                ctx.tell(point)

    def _note_the_safe_point(self, curve: _Curve) -> None:
        """The highest anode voltage told at which the anode power was within
        its limit on this curve: where the next one may go down from. (By what
        was read, 249 of the 250 V it had been told, every curve began a point
        of the grid below the one before: a 6P1P gave 26 points of 66.)"""
        under = curve.up_told[:-1] if curve.read_over else curve.up_told
        safe = under[-1:] or curve.down_told[:1]
        if safe:
            # never above it: a curve can end off the grid, and the grid point
            # just above its end was refused
            self._safe_entry_idx = _grid_idx_at_or_below(safe[0], self._ctx.ua_values)


class _Descent:
    """The way down a curve at a screen with a supply of its own, step by
    step.

    Going down, the screen takes more with every volt, and steeply at its
    knee — an estimate continued from the points above reads it low there.
    With a screen limit set each step is walked: sub-steps no longer than the
    readings on the way allow, nor than the share of its anode current that
    the curve before lost there, ending short of the limit instead of on it.
    No step is commanded before it has been asked about.
    """

    def __init__(self, ctx: _SweepCtx, curve: _Curve, landing: float,
                 curve_before: Sequence[Dict]) -> None:
        # what ended it: the limit, or ``_BREAK_IG2_PREDICT``, and the point
        # to tell that by
        self.ended: Optional[Tuple[str, Dict]] = None
        self._ctx = ctx
        self._curve = curve
        self._walked = _has_screen_limits(ctx)
        self._at_most = screen_at_most(curve_before)
        self._plan = replace(ANODE_WALK, dark_step=None,
                             max_step=max(ctx.settings.down_max_step_v,
                                          ANODE_WALK.first_step))
        self._here = landing
        # what this curve read where the anode has landed
        self._known: Optional[Dict] = None
        if curve.up and abs(curve.up_told[0] - landing) <= _GRID_MATCH_V:
            self._known = curve.up[0]
        # the walk of the step before
        self._gone: Optional[WalkEnd] = None

    def step(self, ua: float) -> Optional[Dict]:
        """Down to an anode voltage: the reading there. None where nothing
        was read, or the way ended before it (``ended``)."""
        ctx = self._ctx
        try:
            if not self._walked:
                ctx.settle_ua(ua)
                return ctx.read_point()
            gone = walk(
                start=self._here, target=ua, settle=ctx.settle_ua,
                read=ctx.read_point,
                limits=Limits(pg2_w=ctx.pg2_limit, ig2_ma=ctx.ig2_limit),
                plan=self._plan, before=self._known, after=self._gone,
                stopped=ctx.stopped, at_most=self._at_most)
        except _SkipPoint:
            self._known = self._gone = None
            return None
        self._here = gone.at
        if gone.interrupted:
            self._known = self._gone = None
            return None
        self._known, self._gone = gone.last, gone
        if gone.reached:
            return gone.last
        self.ended = _down_walk_ended(gone, ua, self._at_most)
        log.info("Ug1=%.1f Ug2=%.0f: the way down ends at Ua=%.0f — the %s "
                 "limit stands before Ua=%.0f", self._curve.ug1,
                 self._curve.ug2, gone.at, gone.stopped_by, ua)
        return None


# ── the three sweeps ─────────────────────────────────────────────────────

def _sweep_triode(ctx: _SweepCtx) -> List[Dict]:
    """True triode sweep: Ug2=0, iterate Ug1×Ua."""
    return _sweep_the_curves(ctx, _FromTheFoot(ctx, _OF_A_TRIODE))


def _sweep_ug2_track(ctx: _SweepCtx) -> List[Dict]:
    """Triode-connected pentode: Ug2 tracks Ua with offset."""
    def screen_at(ua: float) -> float:
        return screen_behind(ua, ctx.settings.ug2_offset)

    return _sweep_the_curves(
        ctx, _FromTheFoot(ctx, _OF_A_TIED_SCREEN, screen_at))


def _sweep_ug2_independent(ctx: _SweepCtx) -> List[Dict]:
    """Independent Ug2 sweep: the curves of every screen level, from the
    lowest up. A level the tube cannot be brought to ends it."""
    points: List[Dict] = []
    out_of_reach = False

    def none_of(ug2: float, status: str) -> None:
        for ug1 in ctx.ug1_values:
            ctx.record(ug1, ug2, status)

    for ug2 in _frange(ctx.settings.ug2.start, ctx.settings.ug2.stop,
                       ctx.settings.ug2.step):
        if out_of_reach or ctx.stopped():
            none_of(ug2, ctx.stop_status() if ctx.stopped()
                    else CURVE_STATUS_ABORTED)
            continue
        level = _AtAScreenLevel(ctx, ug2)
        try:
            level.raise_the_screen()
        except _SkipPoint:
            none_of(ug2, ctx.stop_status())
            continue
        points += _sweep_the_curves(ctx, level)
        out_of_reach = level.out_of_reach
    return points
