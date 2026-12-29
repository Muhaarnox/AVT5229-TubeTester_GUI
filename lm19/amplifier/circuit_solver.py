"""The circuit of a stage solved for the anode voltage: of one tube against the
line of its load, and of a pair against the winding the two share.

Every sample is solved on its own, all of them at once: the time of a solve is
that of the calls of the model, not of the samples in them.

Pure numpy; no Qt.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional, Tuple, TypeVar, Union

import numpy as np

from lm19.amplifier.constants import FIXED_POINT_CONVERGENCE_MA
from lm19.tube_model_base import (
    has_load_current_hook,
    model_ia_array,
    model_load_current_array,
)

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

# A current, mA, at anode voltages and grid voltages (V) taken in pairs.
CurrentFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


# ─── Newton's method on every sample at once ─────────────────────────────

# The slope of a residual is read over this many volts; where it is flatter
# than this (mA/V) the sample is moved by a step of its own instead of
# Newton's.
_NEWTON_PROBE_STEP_V = 0.5
_NEWTON_DERIV_MIN = 1e-6
# ... the step of one tube, V
_NEWTON_KICK_STEP_V = 1.0
# The steps a solve is given: of one tube, and of a pair.
_DFT_NEWTON_MAX_ITER_SE = 30
_DFT_NEWTON_MAX_ITER_PP = 20
# A step out of the voltages the root is known to lie between - the line carries
# more at the one, the tube draws more at the other - jumps over a knee. After so
# many of them a sample goes round the same places and is given up at once.
_JUMPS_OF_A_CYCLE = 3


def _newton_on_the_samples(
    residual: Callable[[np.ndarray, np.ndarray], np.ndarray],
    step: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
                   np.ndarray],
    at: np.ndarray,
    tolerance: float,
    max_iter: int,
    given_up: Optional[np.ndarray] = None,
    probe_v: float = _NEWTON_PROBE_STEP_V,
) -> Tuple[np.ndarray, np.ndarray]:
    """Take every sample of ``at`` (volts, changed in place) to the zero of its
    residual; one that is within ``tolerance`` (mA) of it is not touched again.

    ``residual(at, which)`` — of the samples ``which`` at these voltages. A
    point and its probe are asked for together. ``step(which, at, err, to,
    steep)`` — where such samples go next: Newton's step leads ``to``, and is
    one only where the residual is ``steep``. ``given_up`` — a mask ``step``
    marks the samples in that are not to be gone on with; ``probe_v`` — the
    volts a slope is read over.

    Returns the samples left open (a mask) and the residual each was last read
    with, mA.
    """
    is_open = np.ones(at.size, dtype=bool)
    last_err = np.zeros(at.size, dtype=float)
    for _ in range(max_iter):
        which = np.nonzero(is_open if given_up is None else is_open & ~given_up)[0]
        if not which.size:
            break
        here = at[which]
        err, err_beside = np.split(residual(
            np.concatenate((here, here + probe_v)),
            np.concatenate((which, which))), 2)
        last_err[which] = np.abs(err)
        solved = np.abs(err) < tolerance
        if solved.any():
            is_open[which[solved]] = False
            left = ~solved
            if not left.any():
                continue
            which, here = which[left], here[left]
            err, err_beside = err[left], err_beside[left]
        slope = (err_beside - err) / probe_v
        steep = np.abs(slope) > _NEWTON_DERIV_MIN
        at[which] = step(
            which, here, err, here - err / np.where(steep, slope, 1.0), steep)
    return is_open, last_err


def _what_is_left(is_open: np.ndarray, last_err: np.ndarray) -> Tuple[int, float]:
    """How many samples a solve left open, and the largest residual of them."""
    count = int(is_open.sum())
    return count, float(last_err[is_open].max()) if count else 0.0


# ─── One tube ────────────────────────────────────────────────────────────

# A sample the Newton solve leaves is finished in a bracket when its
# circuit equation has one root: the residual, read at this many points
# from zero up to the top of the bracket, never falls. Of the thousand samples
# of a signal so many are looked at, evenly over their grid voltages: those
# between bend alike.
_BRACKET_GRID_POINTS = 65
_LOOKED_AT_FOR_ONE_ROOT = 33
# The top of the bracket starts where the sample started or where Newton
# left it, whichever is higher, never below the floor, and is doubled at
# most this many times until the tube draws more than the line carries.
_BRACKET_MIN_TOP_V = 1.0
_BRACKET_MAX_DOUBLINGS = 12
# The steps in a bracket: Newton's, over a slope read closer by than a knee is
# wide, and every so many of them a halving, which also takes the place of one
# that leads out. The halvings alone come to the last bit of a double: a bracket
# that never gets within the tolerance of the solve holds a jump of the model,
# not a root.
_BRACKET_PROBE_V = 0.01
_HALVED_EVERY = 4
_BRACKET_MAX_STEPS = 64 * _HALVED_EVERY


def _load_current_of(model: "TubeModelProtocol", ug2: float) -> CurrentFn:
    """The load current of a tube by its model, as the solvers ask for it."""
    def current(ua: np.ndarray, ug1: np.ndarray) -> np.ndarray:
        return model_load_current_array(model, ua, ug1, ug2)
    return current


def _circuit_residual(
    ia_fn: CurrentFn,
    ll_fn: Callable[[np.ndarray], np.ndarray],
    ua: np.ndarray,
    ug1: np.ndarray,
) -> np.ndarray:
    """What the tube draws minus what the line carries, at ``ua``."""
    return ia_fn(ua, ug1) - np.broadcast_to(
        np.asarray(ll_fn(ua), dtype=float), ua.shape)


def _newton_solve_vec(
    ia_fn: CurrentFn,
    ll_fn: Callable[[np.ndarray], np.ndarray],
    ug1_arr: np.ndarray,
    ua_init: Union[float, np.ndarray],
    max_iter: int,
) -> Tuple[np.ndarray, int, float]:
    """Solve Ia_model(ua, ug1) = Ia_ll(ua) for every sample at once.

    Every sample starts at ``ua_init`` and follows Newton's steps of its own —
    a fixed kick where the residual is flat, never below zero volts — until
    ``|err| < FIXED_POINT_CONVERGENCE_MA``: what it comes to does not depend
    on the samples beside it.

    A sample Newton leaves (it cycles at a sharp knee of a model) is
    finished in a bracket where its circuit equation has one root
    (:func:`_finish_in_a_bracket`); a sample Newton has solved is not
    touched.

    Returns ``(ua, n_not_converged, max_residual_mA)`` — what neither
    solve finished, and the largest residual Newton left on it.
    """
    ua = (np.full(ug1_arr.shape[0], float(ua_init)) if np.isscalar(ua_init)
          else np.asarray(ua_init, dtype=float).copy())
    start = ua.copy()

    def residual(at: np.ndarray, which: np.ndarray) -> np.ndarray:
        return _circuit_residual(ia_fn, ll_fn, at, ug1_arr[which])

    low, high = np.full(ua.size, -np.inf), np.full(ua.size, np.inf)
    jumps, given_up = np.zeros(ua.size, dtype=int), np.zeros(ua.size, dtype=bool)

    def step(which: np.ndarray, at: np.ndarray, err: np.ndarray,
             to: np.ndarray, steep: np.ndarray) -> np.ndarray:
        kicked = at + np.where(err > 0, _NEWTON_KICK_STEP_V, -_NEWTON_KICK_STEP_V)
        to = np.maximum(0.0, np.where(steep, to, kicked))
        low[which] = np.where(err < 0.0, np.maximum(low[which], at), low[which])
        high[which] = np.where(err > 0.0, np.minimum(high[which], at), high[which])
        jumps[which] += (to <= low[which]) | (to >= high[which])
        given_up[which] = jumps[which] >= _JUMPS_OF_A_CYCLE
        return to

    is_open, last_err = _newton_on_the_samples(
        residual, step, ua, FIXED_POINT_CONVERGENCE_MA, max_iter, given_up)
    if is_open.any():
        _finish_in_a_bracket(ia_fn, ll_fn, ug1_arr, ua, start, is_open)
    return (ua, *_what_is_left(is_open, last_err))


def _some_of(ug1: np.ndarray) -> np.ndarray:
    """The places of the samples looked at for one root, by rising grid
    voltage: the two outermost, and those between evenly."""
    order = np.argsort(ug1, kind="stable")
    if order.size <= _LOOKED_AT_FOR_ONE_ROOT:
        return order
    return order[np.linspace(0, order.size - 1, _LOOKED_AT_FOR_ONE_ROOT).astype(int)]


def _cells_of_one_root(
    ia_fn: CurrentFn, ll_fn: Callable[[np.ndarray], np.ndarray], ug1: np.ndarray, top: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Which of these samples have one root between zero and ``top``, and the
    middle of the grid cell it lies in."""
    grid = top[:, None] * np.linspace(0.0, 1.0, _BRACKET_GRID_POINTS)
    residual = _circuit_residual(
        ia_fn, ll_fn, grid.ravel(),
        np.repeat(ug1, _BRACKET_GRID_POINTS)).reshape(grid.shape)
    one_root = ((residual[:, 0] < 0.0) & (residual[:, -1] > 0.0)
                & np.all(np.diff(residual, axis=1) >= 0.0, axis=1))
    # the grid cell where the residual stops being negative
    cell = np.maximum(np.argmax(residual >= 0.0, axis=1) - 1, 0)
    rows = np.arange(ug1.size)
    return one_root, 0.5 * (grid[rows, cell] + grid[rows, cell + 1])


def _finish_in_a_bracket(
    ia_fn: CurrentFn,
    ll_fn: Callable[[np.ndarray], np.ndarray],
    ug1_arr: np.ndarray,
    ua: np.ndarray,
    start: np.ndarray,
    active: np.ndarray,
) -> None:
    """Finish in a bracket the samples the Newton solve left (``active``)
    where the circuit equation has one root: their roots go into ``ua``
    and they leave ``active``. The others stay as Newton left them.

    Newton cycles where a model bends sharply: at the knee of a pentode
    a step from the flat part of a curve lands on its steep part, and
    the step back overshoots again. A tube draws more as its anode rises
    and a load carries less, so on a real stage the residual only grows
    along the line and its one root lies between zero and a voltage
    where the tube draws more than the line. A residual that falls on
    the way (a screen collapsing behind its resistor, a loop driving the
    grid far positive) may cross zero more than once; which crossing
    the circuit takes is not the solver's to choose, and the sample
    stays unsolved.
    """
    idx = np.nonzero(active)[0]
    ug1 = ug1_arr[idx]
    top = np.maximum(np.maximum(ua[idx], start[idx]), _BRACKET_MIN_TOP_V)
    above = _circuit_residual(ia_fn, ll_fn, top, ug1) > 0.0
    for _ in range(_BRACKET_MAX_DOUBLINGS):
        if above.all():
            break
        low_top = ~above
        top[low_top] *= 2.0
        above[low_top] = _circuit_residual(
            ia_fn, ll_fn, top[low_top], ug1[low_top]) > 0.0
    some = _some_of(ug1)
    one_root, about = _cells_of_one_root(ia_fn, ll_fn, ug1[some], top[some])
    if one_root.all():
        rows = np.nonzero(above & (_circuit_residual(ia_fn, ll_fn, np.zeros(ug1.size), ug1) < 0.0))[0]
        at = np.interp(ug1[rows], ug1[some], about)
    else:
        # (not alike for all of them: each is looked at)
        one_root, about = _cells_of_one_root(ia_fn, ll_fn, ug1, top)
        rows = np.nonzero(one_root)[0]
        at = about[rows]
    if not rows.size:
        return
    ug1, low, high = ug1[rows], np.zeros(rows.size), top[rows]
    taken = iter(range(1, _BRACKET_MAX_STEPS + 1))

    def residual(at_volts: np.ndarray, which: np.ndarray) -> np.ndarray:
        return _circuit_residual(ia_fn, ll_fn, at_volts, ug1[which])

    def step(which: np.ndarray, here: np.ndarray, err: np.ndarray,
             to: np.ndarray, steep: np.ndarray) -> np.ndarray:
        low[which] = np.where(err < 0.0, here, low[which])
        high[which] = np.where(err > 0.0, here, high[which])
        by_newton = steep & (to > low[which]) & (to < high[which]) & (next(taken) % _HALVED_EVERY != 0)
        return np.where(by_newton, to, 0.5 * (low[which] + high[which]))

    unsolved, _err = _newton_on_the_samples(
        residual, step, at, FIXED_POINT_CONVERGENCE_MA, _BRACKET_MAX_STEPS, probe_v=_BRACKET_PROBE_V)
    finished = idx[rows[~unsolved]]
    ua[finished] = at[~unsolved]
    active[finished] = False


def _load_and_anode_current(
    model: "TubeModelProtocol",
    ua: np.ndarray,
    ug1: np.ndarray,
    ug2: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """``(load current, anode current)`` at solved points, both not below
    zero.

    The circuit equation, the spectrum and the output power belong to
    the load current; dissipation and the supply current to the anode
    current. For a bare model they are ONE array (returned twice), so
    nothing is evaluated twice and nothing can drift apart.
    """
    il = np.maximum(0.0, model_load_current_array(model, ua, ug1, ug2))
    return il, _anode_current_like(model, ua, ug1, ug2, il)


def _anode_current_like(
    model: "TubeModelProtocol",
    ua: np.ndarray,
    ug1: np.ndarray,
    ug2: float,
    il: np.ndarray,
) -> np.ndarray:
    """Anode-current waveform that goes with a load-current waveform
    ``il`` a solver returned at the same points: ``il`` itself for a
    bare model, a separate evaluation for a coupled one."""
    if not has_load_current_hook(model):
        return il
    return np.maximum(0.0, model_ia_array(model, ua, ug1, ug2))


# ─── A pair ──────────────────────────────────────────────────────────────

# A winding is free of a direct voltage to this many volts, looked for in so
# many steps: a twentieth of a volt beside a swing of a hundred moves the
# dissipation of a tube by some milliwatts, and no other figure of a stage.
_NO_DIRECT_VOLTAGE_V = 0.05
_NO_DIRECT_VOLTAGE_STEPS = 20

_Pair = TypeVar("_Pair")


class SolvedPair(NamedTuple):
    """The samples of a pair as :func:`_pp_joint_solve_vec` left them: the
    currents of its tubes, mA, not below zero, their anode voltages, V, how
    many samples stayed open and the largest residual of those, mA."""

    ia_a: np.ndarray
    ia_b: np.ndarray
    ua_a: np.ndarray
    ua_b: np.ndarray
    n_open: int
    residual_ma: float


def _pp_joint_solve_vec(
    ia_a_fn: CurrentFn,
    ia_b_fn: CurrentFn,
    ug1_a: np.ndarray,
    ug1_b: np.ndarray,
    ua_q_a: float,
    ua_q_b: float,
    ra_per_tube: float,
    max_iter: int,
    tolerance: float = FIXED_POINT_CONVERGENCE_MA,
    direct_ma: float = 0.0,
    start: Optional[np.ndarray] = None,
) -> SolvedPair:
    """Coupled push-pull solve for an ideal center-tapped OPT.

    One unknown per sample — the half-primary AC voltage ``v`` (both
    anodes deviate from their Q-points by ±v, enforced by transformer
    flux):

        ua_a = max(0, Ua_qa − v),   ua_b = max(0, Ua_qb + v)
        residual(v) = Ia_a(ua_a) − Ia_b(ua_b) − direct − v / Ra_per_tube   [mA]

    ``direct_ma`` — the mean difference of the two currents: a transformer
    carries it without a voltage (:func:`_over_its_own_mean` finds it). None
    flows in a pair of two tubes alike. ``start`` — a ``v`` to begin at.

    The class-AB kink comes out of the circuit equation itself: while both
    tubes conduct each one sees Ra_aa/2 (∂v/∂Ia_a = 2·Ra_per_tube — the
    partner's antiphase current doubles the flux); once the partner cuts
    off (Ia_b ≡ 0) the active tube sees Ra_aa/4. Each tube solved apart
    against a fixed −1/(Ra_aa/4) line is another stage.

    d(residual)/dv = −(gm_a + gm_b + 1/Ra) < 0 strictly → the root is
    UNIQUE and always bracketed by [−Ua_qb, +Ua_qa] (at the ends one
    anode hits 0 V and the sign of the residual is fixed). The solver is
    a safeguarded Newton: bracket maintained every iteration, Newton
    step accepted only inside the bracket, bisection otherwise — plain
    Newton oscillates on the steep pentode knee (Ia collapsing as
    ua → 0) and leaves about a third of the samples of a hot swing open.

    The anode-voltage waveforms expose the per-tube load-line behaviour
    (class-A Zaa/2 vs class-B Zaa/4).
    """
    n = ug1_a.shape[0]
    lo = np.full(n, -float(ua_q_b))
    hi = np.full(n, float(ua_q_a))
    # (0 is inside the bracket)
    v = np.zeros(n, dtype=float) if start is None else np.clip(start, lo, hi)
    # Two tubes alike are asked for in one call of their model.
    alike = ia_a_fn is ia_b_fn

    def residual(at: np.ndarray, which: np.ndarray) -> np.ndarray:
        ua_a = np.maximum(0.0, ua_q_a - at)
        ua_b = np.maximum(0.0, ua_q_b + at)
        if alike:
            both = ia_a_fn(np.concatenate((ua_a, ua_b)),
                           np.concatenate((ug1_a[which], ug1_b[which])))
            difference = both[:which.size] - both[which.size:]
        else:
            difference = ia_a_fn(ua_a, ug1_a[which]) - ia_b_fn(ua_b, ug1_b[which])
        return difference - direct_ma - at / ra_per_tube

    def step(which: np.ndarray, at: np.ndarray, err: np.ndarray,
             to: np.ndarray, steep: np.ndarray) -> np.ndarray:
        # The residual falls with v: above zero, the root lies above it.
        rises = err > 0
        lo[which] = np.where(rises, at, lo[which])
        hi[which] = np.where(rises, hi[which], at)
        inside = steep & (to > lo[which]) & (to < hi[which])
        return np.where(inside, to, (lo[which] + hi[which]) / 2.0)

    is_open, last_err = _newton_on_the_samples(
        residual, step, v, tolerance, max_iter)
    ua_a = np.maximum(0.0, ua_q_a - v)
    ua_b = np.maximum(0.0, ua_q_b + v)
    return SolvedPair(
        np.maximum(0.0, ia_a_fn(ua_a, ug1_a)),
        np.maximum(0.0, ia_b_fn(ua_b, ug1_b)),
        ua_a, ua_b, *_what_is_left(is_open, last_err))


def _over_its_own_mean(
    solve: Callable[[float], Tuple[float, _Pair]], first_ma: float, load: float,
) -> _Pair:
    """A pair of two different tubes under a signal that lasts.

    The mean currents of the two are not one: their difference goes through
    the winding and leaves no voltage on it - a transformer holds none (its
    resistance apart). Taken for a part of the signal it stood on the load:
    the anode of the hotter tube was read some volts lower than it stands,
    that of the other higher, and the pair looked better matched than it is.

    ``solve`` - the direct voltage the winding is left with, and the solution,
    for a given difference of the mean currents (mA); ``first_ma`` - where to
    look first (that of the rest currents); ``load`` - kOhm, of a tube alone.
    The voltage falls as the difference grows: a volt on the winding is no more
    than the load makes of it.
    """
    at_ma = first_ma
    volts, found = solve(at_ma)
    step = volts / load
    for _ in range(_NO_DIRECT_VOLTAGE_STEPS):
        if abs(volts) <= _NO_DIRECT_VOLTAGE_V:
            return found
        before = volts
        at_ma += step
        volts, found = solve(at_ma)
        per_ma = (volts - before) / step
        step = volts / (-per_ma if per_ma < 0.0 else load)
    log.warning("a pair of two tubes under signal: %.2f V are left on the winding "
                "(load %.3g kOhm)", volts, load)
    return found
