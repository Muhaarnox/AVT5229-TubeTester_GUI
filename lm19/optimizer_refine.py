"""The refinement of the points a grid of the optimizer found: a search between
its steps, by Nelder-Mead (no gradient needed).

:func:`refine_optimum` takes one point, :func:`refine_pareto_front` those of a
front side by side. The stages they try are computed by what computed the grid
(``lm19.optimizer_point``). :func:`thd_not_told` says of the one a run comes to how
far its scan tells the distortion of it.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import numpy as np

from lm19.amplifier.constants import CIRCUIT_PP, HD_METHOD_AUTO, HD_METHOD_CHEBYSHEV
from lm19.amplifier.curve_slopes import scan_read_once_more
from lm19.optimizer_point import (
    MIN_SWING_FRACTION,
    OPT_WARN_NM_NOT_CONVERGED,
    OPT_WARN_REFINE_FAILED,
    OptPoint,
    OptimizerConstraints,
    PairOfTubes,
    StageSetting,
    StageSource,
    TubeOnCurves,
    TubeOnModel,
    _at_a_swing_of_the_field,
    _compute_pareto_front,
    _is_a_range,
    _levels_to_ask_at,
    _point_coupling,
    _resolve_methods,
    _resolve_ul_ug2_nom,
    _rest_is_an_estimate,
    _score,
    _score_told_apart,
    _up_to_the_cathode,
    _weighs_the_thd,
)

if TYPE_CHECKING:
    from scipy.optimize import OptimizeResult

    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

# ── module local constants ──
REFINE_MAX_ITER = 200          # scipy max iterations of a start
PARETO_REFINE_MAX = 8          # max Pareto points to refine
PARETO_REFINE_WORKERS = 4      # ThreadPoolExecutor max_workers
# About how many stages the search around one of them computes: whoever tells
# how long a run still takes counts them beside those of its grid.
REFINE_STAGES_PER_POINT = 175
PENALTY_SCORE = 1e6            # infeasible-point objective value
# The refinement is there when a step of it moves the stage by no more than a
# step of the fields (V, kOhm), and its result by no more than a share
# (``REFINE_FOUND_SHARE``).
REFINE_XATOL = 0.01
# It sets out twice. Over the steps of the fields its simplex folds up against
# a limit (the least power asked for, the card) short of the best along it;
# laid out anew where it folded up, it goes on. The first only sets the second
# out, and is there at a tenth of a volt.
REFINE_FIRST_XATOL = 0.1
# The curves of the pair offered are read again so many times, always with the same
# noise: a run made twice is to say one thing. The most is that of so many of them,
# per cent; it is close to the figure itself up to so many times that.
_READ_AGAIN, _NOISE_SEED = 40, 19
_NEARLY_ALL_PCT = 95.0
_TOLD_WITHIN = 1.5


class _RefineCancelled(Exception):
    """Raised inside the NM objective to abort a cancelled refinement."""


def _setup_refine_xbounds(
    best: OptPoint,
    constraints: OptimizerConstraints,
    *,
    vary_ub: bool,
    vary_ug2: bool,
    has_swing: bool,
) -> Tuple[List[float], List[Tuple[float, float]]]:
    """Build (x0, bounds) for scipy refinement.

    Vector layout: [ub?, ug2?, ug1, ra, half_swing?]
    Initial values are clamped into bounds (scipy warns otherwise).
    """
    x0: List[float] = []
    bounds: List[Tuple[float, float]] = []
    if vary_ub:
        x0.append(best.ub)
        bounds.append(constraints.ub_range)
    if vary_ug2:
        x0.append(best.ug2)
        bounds.append(constraints.ug2_range)
    x0.extend([best.ug1, best.ra])
    bounds.extend([constraints.ug1_range, constraints.ra_range])
    if has_swing:
        # No upper end: every stage tried is held to the swing its own bias and
        # load leave. One of a deeper bias takes a wider signal than the point
        # the search starts from ever could, and held to that of the start a
        # 12AU7 was offered with a third of the power it gives.
        x0.append(best.half_swing)
        bounds.append((min(best.max_swing, best.half_swing) * MIN_SWING_FRACTION, math.inf))

    for i, (lo, hi) in enumerate(bounds):
        x0[i] = max(lo, min(hi, x0[i]))
    return x0, bounds


class _Refinement:
    """The search around ``best``: which of its settings move, the stage of an
    optimizer vector and what it is worth. Its windings stay: a run that could
    not apply those asked for refines without them."""

    def __init__(
        self, best: OptPoint, stages: StageSource, constraints: OptimizerConstraints,
        moves_the_screen: bool, cancelled: Optional[Callable[[], bool]],
    ) -> None:
        self._best, self._stages, self._constraints = best, stages, constraints
        self._windings = _point_coupling(constraints, best)
        # Ub is virtual — it varies for any run whose range of it is set.
        self._vary_ub = _is_a_range(constraints.ub_range)
        self._vary_ug2 = moves_the_screen
        self._has_swing = best.half_swing > 0 and best.max_swing > 0
        self._cancelled = cancelled

    def search(self, minimize: Callable[..., "OptimizeResult"]) -> "OptimizeResult":
        """What scipy's ``minimize`` comes to, set out twice
        (``REFINE_FIRST_XATOL``)."""
        x0, bounds = _setup_refine_xbounds(
            self._best, self._constraints, vary_ub=self._vary_ub,
            vary_ug2=self._vary_ug2, has_swing=self._has_swing)
        start = np.array(x0)
        for xatol in (REFINE_FIRST_XATOL, REFINE_XATOL):
            result = minimize(
                self._worth, start,
                method="Nelder-Mead",
                bounds=bounds,
                options={"maxiter": REFINE_MAX_ITER, "xatol": xatol,
                         "fatol": _score_told_apart(self._best, self._constraints)},
            )
            start = result.x
        return result

    def setting_of(self, x: np.ndarray) -> StageSetting:
        """The stage of an optimizer vector: the one nearest to it that the
        fields of the panel hold. The search goes over those alone — between
        them it finds stages nobody can be offered."""
        asked, fields = self._constraints, self._constraints.fields
        values = [float(v) for v in x]
        half_swing = fields.swing_at(values.pop()) if self._has_swing else None
        ub = (fields.supply_at(values.pop(0), asked.ub_range)
              if self._vary_ub else self._best.ub)
        ug2 = (fields.screen_at(values.pop(0), asked.ug2_range)
               if self._vary_ug2 else self._best.ug2)
        return StageSetting(
            ub, ug2, fields.bias_at(values[0], asked.ug1_range),
            fields.load_at(values[1], self._windings.cathode_winding, asked.ra_range),
            self._windings, half_swing)

    def _worth(self, x: np.ndarray) -> float:
        """The objective of the search. A Cancel aborts it here: without that
        it waits out up to ``REFINE_MAX_ITER`` iterations."""
        if self._cancelled is not None and self._cancelled():
            raise _RefineCancelled()
        pt = self._stages.point(self.setting_of(x))
        if pt is None or not pt.valid:
            return PENALTY_SCORE
        if pt.hd3 is None and self._best.hd3 is not None and _weighs_the_thd(self._constraints):
            return PENALTY_SCORE
        return _score(pt, self._constraints)


def _stages_to_try(
    best: OptPoint,
    points: Optional[List[Dict]],
    points_b: Optional[List[Dict]],
    model: Optional["TubeModelProtocol"],
    constraints: OptimizerConstraints,
    ug2_filter: Optional[float],
    ug1_values: Optional[List[float]],
) -> StageSource:
    """What the stages around ``best`` are computed on: what the grid that
    found it was."""
    # A model stands for both tubes of a pair alike. Two different ones are read
    # off their curves: left to choose, by the method their grid was ranked by.
    # Of one tube the point tells it: the curves and a model fitted to them give
    # one stage two figures (THD of 1.04 % and 1.60), and with a part of the
    # points computed on either the first of them is that of whichever flatters.
    of_a_model = model is not None and (
        best.on_model if constraints.circuit != CIRCUIT_PP
        else points_b is None or constraints.hd_method != HD_METHOD_AUTO)
    _grid_method, method, _first = _resolve_methods(
        constraints.hd_method, has_model=of_a_model)
    if constraints.circuit == CIRCUIT_PP:
        points, points_b = _up_to_the_cathode(points), _up_to_the_cathode(points_b)
        return PairOfTubes(
            points, points_b, constraints, method, ug2_filter=ug2_filter, model=model,
            # (that of the grid; the supply of the point — only for data that
            # hold no screen voltage)
            ug2_supply=_resolve_ul_ug2_nom(ug2_filter, points, best.ub),
            of_a_search=True)
    if of_a_model:
        levels = ug1_values or _levels_to_ask_at(constraints)
        return TubeOnModel(model, lambda _ug2: levels, constraints, method, points,
                           of_a_search=True)
    # A grid on measured curves goes over every screen level, and a
    # point carries the level it was computed at. Its curves are
    # those of that level, whatever level the caller analyses at:
    # refined on the curves of another, the point would carry
    # figures that are not its own.
    return TubeOnCurves(points, [best.ug2], constraints, method, model, of_a_search=True)


def refine_optimum(
    best: OptPoint,
    points: Optional[List[Dict]],
    model: Optional["TubeModelProtocol"],
    constraints: OptimizerConstraints,
    ug2_filter: Optional[float] = None,
    ug1_values: Optional[List[float]] = None,
    points_b: Optional[List[Dict]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    warnings_out: Optional[List[str]] = None,
) -> Optional[OptPoint]:
    """Refine the best grid point using scipy.optimize.

    ``cancelled`` is polled at every stage tried, so a user Cancel aborts
    mid-minimize instead of waiting out a full run. ``None`` — cancelled, or
    nothing was found; ``warnings_out`` says why where that is not the
    user's doing.
    """
    from scipy.optimize import minimize

    def _add_warning(code: str) -> None:
        # list.append is atomic under the GIL — safe from pool threads.
        if warnings_out is not None and code not in warnings_out:
            warnings_out.append(code)

    stages = _stages_to_try(
        best, points, points_b, model, constraints, ug2_filter, ug1_values)
    refinement = _Refinement(
        best, stages, constraints,
        # with the measured levels given the screen stays on the level of
        # the point: between two of them the panel has nothing to show
        moves_the_screen=(model is not None and best.on_model and _is_a_range(constraints.ug2_range)
                          and not constraints.ug2_levels),
        cancelled=cancelled)
    try:
        result = refinement.search(minimize)
    except _RefineCancelled:
        return None
    except (ValueError, RuntimeError, FloatingPointError,
            np.linalg.LinAlgError):
        # Narrow except — an AttributeError/TypeError regression in
        # the objective must propagate, not silently fall back to the
        # unrefined grid point.
        log.exception("scipy refinement failed")
        _add_warning(OPT_WARN_REFINE_FAILED)
        return None

    if not result.success and result.fun >= PENALTY_SCORE:
        return None
    if not result.success:
        # A Nelder-Mead that ran out of iterations but found a finite
        # score is kept: an inexact win, and it is said.
        log.warning("refine_optimum: Nelder-Mead did not converge "
                    "(%d iterations) — keeping best-found point anyway",
                    getattr(result, "nit", -1))
        _add_warning(OPT_WARN_NM_NOT_CONVERGED)

    found = refinement.setting_of(result.x)
    return _at_a_swing_of_the_field(
        stages.point(found),
        lambda _pt, swing: stages.point(found._replace(half_swing=swing)),
        constraints.fields)


# ── Pareto front refinement (parallel) ───────────────────────────

def refine_pareto_front(
    pareto: List[OptPoint],
    points: Optional[List[Dict]],
    model: Optional["TubeModelProtocol"],
    constraints: OptimizerConstraints,
    ug2_filter: Optional[float] = None,
    ug1_values: Optional[List[float]] = None,
    max_points: int = PARETO_REFINE_MAX,
    max_workers: int = PARETO_REFINE_WORKERS,
    cancelled: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    points_b: Optional[List[Dict]] = None,
    warnings_out: Optional[List[str]] = None,
) -> List[OptPoint]:
    """Refine multiple Pareto front points in parallel.

    Selects up to max_points evenly spaced along the front,
    refines each with scipy Nelder-Mead using ThreadPoolExecutor.

    **Thread-safety**: ``model`` is shared across worker threads. It MUST
    satisfy ``TubeModelProtocol``'s stateless-after-construction contract
    (see docstring there) — ``ia()`` / ``ig2()`` must not mutate ``self``
    nor depend on module-level mutable caches. A refinement is read-only over
    ``points`` / ``points_b`` / ``constraints``; what computes its stages is
    built per task. ``scipy.optimize.minimize(method='Nelder-Mead')`` is pure
    Python with state local to each call. Thread-safety verified
    empirically (35+ parallel refines, all byte-identical results).

    Args:
        pareto: Pareto front points (sorted by THD).
        points: measurement data (for measurements path).
        model: tube model (for model path). Must be stateless — see above.
        constraints: optimization constraints.
        ug2_filter: Ug2 filter for pentode data.
        ug1_values: Ug1 grid for model intersections.
        max_points: max number of Pareto points to refine.
        max_workers: thread pool size.
        cancelled: callable returning True to abort.
        on_progress: callable(current, total) for progress reporting.

    Returns:
        List of refined OptPoints (new Pareto front).
    """
    if not pareto:
        return []

    # Select evenly spaced points along the front
    if len(pareto) <= max_points:
        selected = list(pareto)
    else:
        indices = np.linspace(0, len(pareto) - 1, max_points, dtype=int)
        selected = [pareto[i] for i in indices]

    total = len(selected)
    refined: List[Optional[OptPoint]] = [None] * total

    def _refine_one(pt: OptPoint) -> Optional[OptPoint]:
        if cancelled and cancelled():
            return None
        return refine_optimum(
            pt, points=points, model=model,
            constraints=constraints, ug2_filter=ug2_filter,
            ug1_values=ug1_values, points_b=points_b,
            cancelled=cancelled, warnings_out=warnings_out,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        places = {pool.submit(_refine_one, pt): i for i, pt in enumerate(selected)}
        for done, future in enumerate(as_completed(places), start=1):
            if cancelled and cancelled():
                pool.shutdown(wait=False, cancel_futures=True)
                break
            refined[places[future]] = future.result()
            if on_progress:
                on_progress(done, total)

    # The refined points where they are any good, and the front they make
    # with those it was given.
    merged = [ref if ref is not None and ref.valid else pt
              for pt, ref in zip(selected, refined)]
    front = _compute_pareto_front(list(pareto) + merged)
    if warnings_out is not None:
        # the refinement moves the supply too, where the run sweeps it
        warnings_out.extend(_rest_is_an_estimate(front))
    return front


# ── How sure the distortion of the point offered is ──────────────

def thd_not_told(
    point: OptPoint,
    points: List[Dict],
    constraints: OptimizerConstraints,
    ug2_filter: Optional[float] = None,
    points_b: Optional[List[Dict]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Optional[float]:
    """The most the THD of a pair read off its curves may be, per cent, where they
    do not tell it closer than ``_TOLD_WITHIN``: what they give read again with the
    noise of the tester in them. ``None`` - they do, or it was computed on a model.

    A pair has little of it, and the least of thousands of stages is that whose
    errors of the readings cancel: 0.0006 % was offered of a tube that has some
    0.3. (Which one to offer this does not say. Ranked by what the readings tell
    apart, the run went for the stages with the most signal, and those have more
    of it.) Of one tube the second harmonic stands far over the errors.

    They are read by a polynomial, whatever the method of the run. Five ordinates
    know nothing of the fifth harmonic: the stage where they read none is the one it
    is left alone in, and "0.4 % at the most" was said of one with six.
    """
    if constraints.circuit != CIRCUIT_PP or point.on_model:
        return None
    noise = np.random.default_rng(_NOISE_SEED)
    stage = StageSetting.of(point, constraints, point.half_swing)
    by_a_polynomial = replace(constraints, hd_method=HD_METHOD_CHEBYSHEV)
    read: List[float] = []
    for _ in range(_READ_AGAIN):
        if cancelled is not None and cancelled():
            return None
        again = _stages_to_try(
            point, scan_read_once_more(points, noise),
            None if points_b is None else scan_read_once_more(points_b, noise),
            None, by_a_polynomial, ug2_filter, None).point(stage)
        if again is not None:
            read.append(again.thd)
    if not read:
        return None
    most = float(np.percentile(read, _NEARLY_ALL_PCT))
    return most if most > _TOLD_WITHIN * point.thd else None
