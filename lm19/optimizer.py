"""Multi-parameter amplifier optimizer: a run over a grid of stages.

Pure calculation module — no Qt dependencies.

  1. The grid — every setting of supply × screen × load × bias (and, of a pair,
     of its windings), at the widest swing it has: :func:`optimize_measurements`,
     :func:`optimize_model`, :func:`optimize_pp`. The supply is a parameter of
     the analysis: it moves the load line over curves that stay as measured.
  2. The swing — the best of its points at narrower ones
     (:func:`_search_the_swing`).
  3. The refinement of the Pareto front (THD against Pout), asked for by the
     caller: ``lm19.optimizer_refine``.

What is asked, a stage by its settings and its figures — ``lm19.optimizer_point``.
Others take the names of the three modules from here.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

from lm19.amplifier import (
    NO_COUPLING,
    StageCoupling,
    TRANSFORMER_CIRCUITS,
    ug2_filter_mixes_levels,
    windings_need_model,
)
from lm19.amplifier.constants import (
    CIRCUIT_SE_XFMR,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    OPT_TARGET_MIN_THD,
    PP_COMPOSITE_METHODS,
    TAP_SWEEP_CUSTOM,
    TAP_SWEEP_OFF,
    TAP_SWEEP_PRESETS,
    TAP_SWEEP_PRESETS_CUSTOM,
    UNTRUSTED_BEYOND_SCAN,
    UNTRUSTED_REASONS,
)
from lm19.amplifier.distortion import CurvesOfATube
from lm19.constants import DEFAULT_UB_V, TOPOLOGY_TRIODE, UG2_ZONE_TOLERANCE
from lm19.optimizer_point import (
    AtSwing,
    MIN_ISECTS_FOR_ANALYSIS,
    MIN_SWING_FRACTION,
    OPT_ERR_NO_POINTS_WITHIN_CLASS_A,
    OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS,
    OPT_ERR_NO_POINTS_WITHIN_THD_CAP,
    OPT_ERR_NO_VALID_POINTS,
    OPT_WARN_DFT_MISMATCHED_PAIR,
    OPT_WARN_MIN_THD_NO_POWER_FLOOR,
    OPT_WARN_PP_ANODE_BEYOND_SCAN,
    OPT_WARN_PP_DFT_UG2_FROM_DATA,
    OPT_WARN_SCREEN_OFF_MEASURED_LEVELS,
    OPT_WARN_SCREEN_RESISTOR_NOT_APPLIED,
    OPT_WARN_SE_XFMR_NO_MODEL,
    OPT_WARN_UG2_FILTER_NO_MATCH,
    OPT_WARN_UG2_FILTER_OTHER_LEVEL,
    OPT_WARN_UL_SWEEP_SKIPPED,
    OPT_WARN_UNTRUSTED_POINTS_DROPPED,
    OPT_WARN_WINDINGS_NOT_APPLIED,
    OptPoint,
    OptimizerConstraints,
    OptimizerResult,
    PairOfTubes,
    StageSetting,
    StageSource,
    TubeOnCurves,
    TubeOnModel,
    _at_a_swing_of_the_field,
    _compute_pareto_front,
    _levels_to_ask_at,
    _make_load_line,
    _resolve_display_ug2,
    _resolve_methods,
    _resolve_ul_ug2_nom,
    _rest_is_an_estimate,
    _score,
    _screen_filter,
    _stage_coupling,
    _up_to_the_cathode,
    most_in_class_a_mw,
    _weighs_the_thd,
    bias_sets_the_line,
)
from lm19.optimizer_point import (  # (for those who import them from here)
    OPT_ERROR_CODES as OPT_ERROR_CODES,
    OPT_ERR_ANODE_OVER_CARD as OPT_ERR_ANODE_OVER_CARD,
    OPT_ERR_SCREEN_OVER_CARD as OPT_ERR_SCREEN_OVER_CARD,
    OPT_WARNING_CODES as OPT_WARNING_CODES,  # noqa: F401
    OPT_WARN_DFT_NO_MODEL_FALLBACK as OPT_WARN_DFT_NO_MODEL_FALLBACK,
    OPT_WARN_NM_NOT_CONVERGED as OPT_WARN_NM_NOT_CONVERGED,
    OPT_WARN_REFINE_FAILED as OPT_WARN_REFINE_FAILED,
    OPT_WARN_REST_BEYOND_SCAN as OPT_WARN_REST_BEYOND_SCAN,
    OPT_WARN_SCREEN_POWER_UNKNOWN as OPT_WARN_SCREEN_POWER_UNKNOWN,
    class_a_power_w as class_a_power_w,
    fixed_screen_voltage as fixed_screen_voltage,
)
from lm19.optimizer_refine import (  # (for those who import them from here)
    refine_optimum as refine_optimum,
    refine_pareto_front as refine_pareto_front,
)
from lm19.plotting.grids import has_screen, screen_levels

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

# ── module local constants ──
TOP_N_FOR_SWING = 20           # re-evaluate top-N grid points with swing sweep
_SWING_HALVINGS = 7            # of the step between two swings of the sweep
# Swings (of the widest) the points over the THD cap, or read past the scan, are
# tried at before the best of them are chosen, and how many points at most.
_CAP_TRIED_SWINGS = (0.15, 0.3, 0.55)
_CAP_TRIED_POINTS = 400
# A screen winding has at most as many turns as the anode winding,
# connected either way round.
SCREEN_TAP_LIMIT = 1.0


# ── What a run goes over ──────────────────────────────────────────

def _even_steps(low: float, high: float, steps: int) -> List[float]:
    """``steps`` values from ``low`` to ``high``, both among them."""
    return [low + (high - low) * i / (steps - 1) for i in range(steps)]


def _make_grid(
    value_range: Optional[Tuple[float, float]],
    steps: int,
    default: float,
) -> List[float]:
    """Build parameter grid. Returns [default] if range is None."""
    if value_range is None:
        return [default]
    lo, hi = value_range
    if steps <= 1 or lo >= hi:
        return [lo]
    return _even_steps(lo, hi, steps)


def _on_the_fields(values: List[float],
                   held: Callable[[float], float]) -> List[float]:
    """``values`` where a field of the panel can stand, each once."""
    return list(dict.fromkeys(held(value) for value in values))


def _supplies(constraints: OptimizerConstraints, fixed: float) -> List[float]:
    """The supply voltages of a grid (``fixed`` without a range)."""
    return _on_the_fields(
        _make_grid(constraints.ub_range, constraints.ub_steps, default=fixed),
        lambda ub: constraints.fields.supply_at(ub, constraints.ub_range))


def _biases(constraints: OptimizerConstraints) -> List[float]:
    """The biases of a grid: inside the levels the tube was measured at."""
    span = constraints.ug1_range
    return _on_the_fields(
        _make_grid(span, constraints.ug1_steps, default=span[0]),
        lambda ug1: constraints.fields.bias_at(ug1, span))


def _loads(constraints: OptimizerConstraints,
           coupling: StageCoupling) -> List[float]:
    """The loads of a grid for a stage with these windings: beside another
    cathode winding the field of the load holds others."""
    span = constraints.ra_range
    return _on_the_fields(
        _make_grid(span, constraints.ra_steps, default=span[0]),
        lambda ra: constraints.fields.load_at(
            ra, coupling.cathode_winding, span))


def _measured_screens_in_range(
    constraints: OptimizerConstraints,
) -> List[float]:
    """The measured screen levels inside the range asked for (a level
    is taken with the tolerance the analysis reads it with)."""
    if constraints.ug2_range is None or not constraints.ug2_levels:
        return []
    low, high = constraints.ug2_range
    return [float(level) for level in constraints.ug2_levels
            if low - UG2_ZONE_TOLERANCE <= level <= high + UG2_ZONE_TOLERANCE]


def screen_off_measured_levels(constraints: OptimizerConstraints) -> bool:
    """The run was given the measured screen levels, and the range of
    the screen holds none of them."""
    return bool(constraints.ug2_range is not None and constraints.ug2_levels
                and not _measured_screens_in_range(constraints))


def _swept_screens(
    constraints: OptimizerConstraints, fixed: float,
) -> List[float]:
    """Screen voltages a run on a model sweeps.

    A model can be asked at any screen voltage, but the stage it finds
    has to be one the panel can show, and the panel reads the tube at
    the screen levels it was measured at. With those levels given the
    sweep goes over the ones inside the range asked for. With none
    there, or none given, — over an even grid of the range (``fixed``
    when there is no range).
    """
    measured = _measured_screens_in_range(constraints)
    if measured:
        return measured
    if screen_off_measured_levels(constraints):
        low, high = constraints.ug2_range
        log.warning(
            "optimizer: no measured screen level inside %.0f…%.0f V "
            "(measured: %s) — the screen is swept over a grid of its own",
            low, high, ", ".join(f"{v:g}" for v in constraints.ug2_levels))
    return _on_the_fields(
        _make_grid(constraints.ug2_range, constraints.ug2_steps, default=fixed),
        lambda ug2: constraints.fields.screen_at(ug2, constraints.ug2_range))


def _fixed_tap(constraints: OptimizerConstraints) -> float:
    return max(-SCREEN_TAP_LIMIT, min(SCREEN_TAP_LIMIT, constraints.ul_tap_manual))


def _resolve_ul_taps(constraints: OptimizerConstraints) -> List[float]:
    """Resolve the list of UL tap fractions to sweep based on UI mode.

    Returns a sorted, deduplicated list of fractions (0.0..1.0).
    For "off" mode returns just [ul_tap_manual] so the optimizer still
    sweeps Ub/Ug2/Ug1/Ra at the user-fixed tap (default = pentode 0);
    a fixed tap may be negative — a screen winding connected the other
    way round. The sweeps stay within 0..1.
    """
    if constraints.ul_tap_mode == TAP_SWEEP_OFF:
        return [_fixed_tap(constraints)]

    taps: List[float] = []
    if constraints.ul_tap_mode in (TAP_SWEEP_PRESETS, TAP_SWEEP_PRESETS_CUSTOM):
        taps += [float(tap) for tap, enabled in zip(
            constraints.ul_tap_presets, constraints.ul_tap_presets_enabled) if enabled]
    if constraints.ul_tap_mode in (TAP_SWEEP_CUSTOM, TAP_SWEEP_PRESETS_CUSTOM):
        lo, hi = (max(0.0, min(1.0, tap)) for tap in constraints.ul_tap_range)
        taps += _make_grid((lo, hi), constraints.ul_tap_steps, default=lo)
    return sorted({round(tap, 3) for tap in taps}) or [0.0]


def _resolve_cathode_windings(constraints: OptimizerConstraints) -> List[float]:
    """Cathode windings (turns relative to the anode winding) to try.

    The fixed ``cathode_winding`` unless ``cathode_winding_range`` asks
    for a sweep: then ``cathode_winding_steps`` equally spaced values
    across the range, sorted and deduplicated. Never negative.
    """
    if constraints.cathode_winding_range is None:
        return [max(0.0, constraints.cathode_winding)]
    lo, hi = (max(0.0, gamma) for gamma in constraints.cathode_winding_range)
    grid = _make_grid((lo, hi), constraints.cathode_winding_steps, default=lo)
    return sorted({constraints.fields.winding_at(round(gamma, 4)) for gamma in grid})


def _resolve_couplings(
    constraints: OptimizerConstraints,
) -> List[StageCoupling]:
    """Every (screen tap, cathode winding) pair a push-pull grid
    evaluates: the fixed values, or the swept ones."""
    return [_stage_coupling(constraints, tap, gamma)
            for gamma in _resolve_cathode_windings(constraints)
            for tap in _resolve_ul_taps(constraints)]


def _fixed_coupling(constraints: OptimizerConstraints) -> StageCoupling:
    """The windings the constraints FIX — sweeps aside: what a
    single-ended transformer stage is optimized with, and what a run
    that cannot apply windings has to own up to dropping."""
    return _stage_coupling(constraints, _fixed_tap(constraints),
                           max(0.0, constraints.cathode_winding))


def _settings(
    constraints: OptimizerConstraints, supplies: Sequence[float],
    screens: Sequence[float], couplings: Sequence[StageCoupling],
) -> List[List[StageSetting]]:
    """The grid of a run by its rows: a load, at every bias."""
    biases = _biases(constraints)
    return [[StageSetting(ub, ug2, ug1, ra, windings) for ug1 in biases]
            for windings in couplings for ub in supplies for ug2 in screens
            for ra in _loads(constraints, windings)]


# ── What of the stage a run cannot compute ────────────────────────

def _stage_parts_not_computed(
    constraints: OptimizerConstraints,
) -> List[str]:
    """Warnings a run starts with: what the stage is set up with that
    the optimizer does not compute at all."""
    if constraints.screen_resistor > 0.0:
        log.warning(
            "optimizer: a screen resistor of %.2f kOhm is set, but the "
            "optimizer does not compute with it — the optimum is that "
            "of the stage with the screen straight on its supply",
            constraints.screen_resistor)
        return [OPT_WARN_SCREEN_RESISTOR_NOT_APPLIED]
    return []


def _windings_sweep_requested(constraints: OptimizerConstraints) -> bool:
    return (constraints.ul_tap_mode != TAP_SWEEP_OFF
            or constraints.cathode_winding_range is not None)


def _windings_requested(constraints: OptimizerConstraints) -> bool:
    """A screen tap or a cathode winding is fixed in the constraints —
    whatever the circuit. A run that does not compute with them has to
    say so (``OPT_WARN_WINDINGS_NOT_APPLIED``)."""
    return (constraints.ul_tap_manual != 0.0
            or constraints.cathode_winding > 0.0)


def _is_triode_stage(
    points: Optional[List[Dict]],
    model: Optional["TubeModelProtocol"],
    tube_has_screen: Optional[bool] = None,
) -> bool:
    """The tube has no screen: a triode model or, without a model,
    what the caller knows of the run — else a scan that was not taken
    with a screen voltage."""
    if model is not None:
        return model.topology == TOPOLOGY_TRIODE
    if tube_has_screen is not None:
        return not tube_has_screen
    return not has_screen(points or [])


def _windings_of_one_tube(
    points: List[Dict], constraints: OptimizerConstraints,
    model: Optional["TubeModelProtocol"],
) -> Tuple[StageCoupling, List[str]]:
    """``(windings, warnings)`` of a single-ended run over a scan. The windings
    of an output transformer act through the tube model: a stage computed on
    one carries them. The measured curves can do so only where they stay valid
    (the screen not moving against the cathode — see ``windings_need_model``);
    otherwise the windings are dropped as a whole and the run says so."""
    coupling = _fixed_coupling(constraints)
    on_model = model is not None and constraints.circuit == CIRCUIT_SE_XFMR
    if not on_model and windings_need_model(coupling, is_triode=_is_triode_stage(
            points, model, constraints.tube_has_screen)):
        coupling = NO_COUPLING
    if not _windings_requested(constraints) or coupling.screen_tap or coupling.cathode_winding:
        return coupling, []
    log.warning("screen tap / cathode winding not applied: they need "
                "a transformer stage and a fitted tube model "
                "(circuit=%s, model=%s)", constraints.circuit,
                "yes" if model is not None else "no")
    return coupling, [OPT_WARN_WINDINGS_NOT_APPLIED]


def _data_couplings(
    constraints: OptimizerConstraints, *, is_triode: bool,
) -> Optional[List[StageCoupling]]:
    """Windings a run on the MEASURED curves of a pair evaluates;
    ``None`` when the curves cannot carry what is asked for.

    Measured curves stay valid only while the screen does not move
    against the cathode (``windings_need_model``). A triode has no
    screen: its screen tap is dropped, so a sweep of taps is no sweep —
    what remains is the cathode winding.
    """
    wanted = _resolve_couplings(constraints)
    if is_triode:
        wanted = [_stage_coupling(constraints, 0.0, c.cathode_winding)
                  for c in wanted]
    if any(windings_need_model(c, is_triode=is_triode) for c in wanted):
        return None
    return list(dict.fromkeys(wanted))


def _windings_of_a_pair(
    points: List[Dict], constraints: OptimizerConstraints, method: str,
    model: Optional["TubeModelProtocol"], matched: bool,
) -> Tuple[List[StageCoupling], List[str]]:
    """``(windings, warnings)`` a push-pull run goes over. They act through the
    model of a matched pair: the spectrum always is computed on it, Chebyshev
    for the points with windings (``PairOfTubes``). Five ordinates are read off
    the curves alone."""
    if model is not None and matched and method in (HD_METHOD_DFT, HD_METHOD_CHEBYSHEV):
        return _resolve_couplings(constraints), []
    of_data = _data_couplings(constraints, is_triode=_is_triode_stage(
        points, model, constraints.tube_has_screen)) if matched else None
    if of_data is not None:
        # No stage model, but the measured curves stay valid with these
        # windings (the screen does not move against the cathode): the
        # composite takes the larger load and the grid feedback from
        # the load line of the stage.
        if constraints.ul_tap_mode == TAP_SWEEP_OFF:
            return of_data, []
        # a sweep of screen taps cannot run on measured curves: a
        # pentode's needs the model, a triode has no screen
        log.warning("screen-tap sweep skipped: it needs a fitted "
                    "model of a matched pentode pair")
        return of_data, [OPT_WARN_UL_SWEEP_SKIPPED]

    # The measured composite cannot see the windings: they are
    # dropped as a whole (a load line scaled for a cathode winding
    # around curves that lack its feedback would be worse than no
    # windings at all), the points say so by carrying none, and the
    # run is never silent about it.
    said: List[str] = []
    has_model = "yes" if model is not None else "no"
    if _windings_sweep_requested(constraints):
        log.warning("windings sweep skipped: requires a fitted model "
                    "of a matched pair and hd_method "
                    "dft/chebyshev/auto (got method=%s, model=%s)",
                    method, has_model)
        said.append(OPT_WARN_UL_SWEEP_SKIPPED)
    if _windings_requested(constraints):
        log.warning("screen tap / cathode winding not applied: "
                    "requires a fitted model of a matched pair and "
                    "hd_method dft/chebyshev/auto (got method=%s, "
                    "model=%s)", method, has_model)
        said.append(OPT_WARN_WINDINGS_NOT_APPLIED)
    return [NO_COUPLING], said


# ── The runs ──────────────────────────────────────────────────────

def _never() -> bool:
    """Nobody cancels this run."""
    return False


def _over_the_grid(
    stages: StageSource,
    rows: List[List[StageSetting]],
    constraints: OptimizerConstraints,
    cancelled: Optional[Callable[[], bool]],
    on_progress: Optional[Callable[[int, int], None]],
) -> OptimizerResult:
    """The grid and the swing of a run, the same for one tube and for a pair.
    ``rows`` — see :func:`_settings`: after each the progress is told, in stages
    computed and stages in all, and Cancel is asked for between any two of
    them."""
    asked_to_stop = cancelled or _never
    points: List[OptPoint] = []
    computed, in_all = 0, sum(map(len, rows))
    for row in rows:
        for setting in row:
            if asked_to_stop():
                break
            point = stages.point(setting)
            if point is not None:
                points.append(point)
        if asked_to_stop():
            break
        computed += len(row)
        if on_progress:
            on_progress(computed, in_all)

    def at_swing(point: OptPoint, half_swing: float) -> Optional[OptPoint]:
        return stages.point(StageSetting.of(point, constraints, half_swing))

    points.extend(_search_the_swing(points, at_swing, constraints, cancelled))
    return _build_result(points, constraints, at_swing)


def _told(result: OptimizerResult, first: Optional[str],
          codes: Sequence[str]) -> OptimizerResult:
    """``result`` with what its run has to say of itself, each thing once."""
    if first is not None:
        result.warning = first
    for code in codes:
        if code != result.warning and code not in result.warnings:
            result.warnings.append(code)
    return result


def _screen_level_warning(points: List[Dict]) -> str:
    """The warning of a screen level that holds no point of a series read
    at screen voltages: the levels mixed where the series has several;
    where it has one, the run took the curves of that level."""
    if len(screen_levels(points)) == 1:
        return OPT_WARN_UG2_FILTER_OTHER_LEVEL
    return OPT_WARN_UG2_FILTER_NO_MATCH


def _levels_of_the_curves(points: List[Dict], ug2: float) -> List[float]:
    """The grid levels the scan measured with the screen at ``ug2``; none where
    they are too few for a stage to be told by them."""
    curves = CurvesOfATube(points or [], _screen_filter(ug2)).curves
    return ([level for level, _ua, _ia in curves]
            if len(curves) >= MIN_ISECTS_FOR_ANALYSIS else [])


def optimize_measurements(
    points: List[Dict],
    ub: float,
    constraints: OptimizerConstraints,
    ug2_filter: Optional[float] = None,
    ug2_values: Optional[List[float]] = None,
    model: Optional["TubeModelProtocol"] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> OptimizerResult:
    """Grid sweep (Ub × Ug2 × Ug1 × Ra) for measurement data.

    Ub is swept when ``constraints.ub_range`` is set, otherwise fixed at
    ``ub``; Ug2 goes over the levels of the data (discrete, not continuous).

    Args:
        points: raw measurement dicts [{ua, ug1, ia, ...}].
        ub: supply voltage (V) — fallback when ub_range is None.
        constraints: optimization constraints and ranges.
        ug2_filter: single Ug2 filter (used when ug2_values is None).
        ug2_values: list of available Ug2 values from data (pentode).
            When provided, sweeps all of them.
        model: a fitted model of the tube. It gives the spectrum
            (``HD_METHOD_DFT``) and computes the stages whose line their bias
            sets, at the grid levels the scan measured.

    Returns:
        OptimizerResult with grid points, Pareto front, and best point.
    """
    screens = ug2_values or [0.0 if ug2_filter is None else ug2_filter]
    method, _refine_method, first = _resolve_methods(
        constraints.hd_method, has_model=(model is not None))
    said = _stage_parts_not_computed(constraints)
    if constraints.circuit == CIRCUIT_SE_XFMR and model is None:
        # The line of the load passes through the rest point at Ua ≈ Ub and
        # swings the anode ABOVE the supply. The measured curves give the
        # points there as far as the scan goes, and the swings offered end
        # there — said to the user.
        if first is None:
            first = OPT_WARN_SE_XFMR_NO_MODEL
        else:
            said.append(OPT_WARN_SE_XFMR_NO_MODEL)
    windings, dropped = _windings_of_one_tube(points, constraints, model)
    said += dropped

    if model is not None and bias_sets_the_line(constraints):
        levels = {ug2: _levels_of_the_curves(points, ug2) for ug2 in screens}
        stages = TubeOnModel(model, levels.__getitem__, constraints, method, points)
    else:
        stages = TubeOnCurves(points, screens, constraints, method, model)
    result = _over_the_grid(
        stages, _settings(constraints, _supplies(constraints, ub), screens, [windings]),
        constraints, cancelled, on_progress)

    said += stages.card.warnings()
    said += _rest_is_an_estimate([result.best, *result.pareto_front])
    # A filter with zero matches -> fall back to the unfiltered
    # set (screen levels get mixed). The ug2_values path is not checked:
    # values come from the data itself.
    if ug2_values is None and ug2_filter_mixes_levels(points, ug2_filter):
        said.append(_screen_level_warning(points))
    return _told(result, first, said)


def optimize_model(
    model: "TubeModelProtocol",
    constraints: OptimizerConstraints,
    ug1_values: Optional[List[float]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    ug2: float = 0.0,
    points: Optional[List[Dict]] = None,
) -> OptimizerResult:
    """Up to 4D grid sweep (Ub × Ug2 × Ug1 × Ra) for tube models.

    When ub_range / ug2_range are None, those parameters are fixed:
    the screen at ``ug2`` — the voltage the stage is analysed with (a
    pentode evaluated at 0 V of screen is cut off, not "fixed").

    Args:
        model: TubeModelProtocol with ia(ua, ug1, ug2) method.
        constraints: optimization constraints and ranges.
        ug1_values: Ug1 values from data (for model intersection grid).
            If None, generated from ug1_range.
        points: the measured curves of the tube, where there are any — its
            screen current is read off them, as the panel reads it.

    Returns:
        OptimizerResult with grid points, Pareto front, and best point.
    """
    screens = _swept_screens(constraints, float(ug2))
    method, _refine_method, first = _resolve_methods(
        constraints.hd_method, has_model=True)
    said = _stage_parts_not_computed(constraints)
    if screen_off_measured_levels(constraints):
        said.append(OPT_WARN_SCREEN_OFF_MEASURED_LEVELS)
    if (_windings_requested(constraints)
            and constraints.circuit not in TRANSFORMER_CIRCUITS):
        log.warning("screen tap / cathode winding not applied: circuit "
                    "%s has no output transformer", constraints.circuit)
        said.append(OPT_WARN_WINDINGS_NOT_APPLIED)

    levels = _levels_to_ask_at(constraints) if ug1_values is None else ug1_values
    stages = TubeOnModel(model, lambda _ug2: levels, constraints, method, points)
    result = _over_the_grid(
        stages, _settings(constraints, _supplies(constraints, DEFAULT_UB_V), screens,
                          [_fixed_coupling(constraints)]),
        constraints, cancelled, on_progress)
    return _told(result, first, said + stages.card.warnings())


def optimize_pp(
    points_a: List[Dict],
    ub: float,
    constraints: OptimizerConstraints,
    points_b: Optional[List[Dict]] = None,
    ug2_filter: Optional[float] = None,
    model: Optional["TubeModelProtocol"] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> OptimizerResult:
    """Grid sweep (windings × Ub × Ug1 × Ra_aa) for push-pull stage.

    By 5-point, Chebyshev or DFT per ``constraints.hd_method``
    (:class:`PairOfTubes`). Ra range is interpreted as Ra_aa (anode-to-anode
    impedance). Ub is varied when ``constraints.ub_range`` is set, otherwise
    fixed at ``ub``.

    Args:
        points_a: tube A measurement data.
        ub: supply voltage (V) — fallback when ub_range is None.
        constraints: optimization constraints. circuit must be "pp".
        points_b: tube B data (None = matched pair).
        ug2_filter: Ug2 filter for pentode data.
        model: optional tube model (enables DFT method).

    Returns:
        OptimizerResult with grid points, Pareto front, and best point.
    """
    points_a, points_b = _up_to_the_cathode(points_a), _up_to_the_cathode(points_b)
    matched = points_b is None
    method, _refine_method, first = _resolve_methods(
        constraints.hd_method, has_model=(model is not None),
        pair_on_model=model is not None and matched)
    said = _stage_parts_not_computed(constraints)
    if model is not None and not matched and method in (HD_METHOD_DFT, HD_METHOD_CHEBYSHEV):
        # Model paths (DFT / UL model-Chebyshev) assume a MATCHED pair.
        log.warning("PP optimizer: mismatched pair (tube B data supplied) "
                    "— model-based %s falls back to the data composite; "
                    "UL sweep unavailable", method)
        said.append(OPT_WARN_DFT_MISMATCHED_PAIR)
    couplings, dropped = _windings_of_a_pair(points_a, constraints, method, model, matched)
    said += dropped

    on_model = method == HD_METHOD_DFT or (
        method == HD_METHOD_CHEBYSHEV and any(not c.is_identity for c in couplings))
    if (on_model and model is not None and ug2_filter is None
            and _resolve_ul_ug2_nom(None, points_a, 0.0) > 0.0):
        # Only when the data actually carries a screen voltage: triode scans
        # resolve to Ug2=0, which is exactly right — no false alarm.
        log.warning("PP DFT without a Ug2 filter — the model screen "
                    "voltage is resolved from the measured data "
                    "(median Ug2)")
        if first is None:
            first = OPT_WARN_PP_DFT_UG2_FROM_DATA
    # A filter matching no points falls back to the unfiltered set.
    if ug2_filter_mixes_levels(points_a, ug2_filter):
        said.append(_screen_level_warning(points_a))

    stages = PairOfTubes(
        points_a, points_b, constraints, method, ug2_filter=ug2_filter, model=model,
        # the wrapper of the windings ignores the screen a stage is asked at,
        # what matters is this supply of it: one for the whole run
        ug2_supply=_resolve_ul_ug2_nom(ug2_filter, points_a, ub))
    # The screen the pair is computed at is written into its points: status,
    # tooltip, Top-N and apply show it.
    screen = _resolve_display_ug2(ug2_filter, points_a, model)
    result = _over_the_grid(
        stages, _settings(constraints, _supplies(constraints, ub), [screen], couplings),
        constraints, cancelled, on_progress)

    said += stages.card.warnings()
    if _optimum_reads_beyond_scan(result.best, stages, constraints):
        said.append(OPT_WARN_PP_ANODE_BEYOND_SCAN)
    said += _rest_is_an_estimate([result.best, *result.pareto_front])
    return _told(result, first, said)


def _optimum_reads_beyond_scan(
    best: Optional[OptPoint], pair: PairOfTubes, constraints: OptimizerConstraints,
) -> bool:
    """The optimum of a pair was read off the measured curves, and at
    its swing the anodes leave the measured anode voltages far enough
    for the continuation of the curves to carry a visible share of the
    signal (``anode_beyond_scan_significant``)."""
    if best is None or best.hd_method not in PP_COMPOSITE_METHODS:
        return False
    setting = StageSetting.of(best, constraints, best.half_swing or None)
    dist = pair.on_its_curves(setting, _make_load_line(
        best.ub, best.ra, constraints, setting.windings))
    if not dist or not dist.get("anode_beyond_scan_significant"):
        return False
    log.warning(
        "PP optimizer: at the optimum the anodes swing %.0f V past the "
        "measured anode voltages — %.0f%% of the signal is read off the "
        "continuation of the curves; scan to a higher Ua or fit a model",
        dist["anode_beyond_scan_v"],
        100.0 * dist["anode_beyond_scan_fraction"])
    return True


# ── The swing of the best points ──────────────────────────────────

def _search_the_swing(
    all_points: List[OptPoint],
    at_swing: AtSwing,
    constraints: OptimizerConstraints,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[OptPoint]:
    """Phase 2: the points of a grid were evaluated at the widest swing they
    have; the best of them are taken over narrower ones, and those too wide
    for a limit — to the widest that holds it. Returns the new points."""
    asked_to_stop = cancelled or _never
    if not all_points or constraints.swing_steps <= 1 or asked_to_stop():
        return []
    tried = _tried_at_narrower(all_points, at_swing, constraints, asked_to_stop)
    candidates = _swing_sweep_candidates(all_points, constraints, tried)
    found = [pt for points in tried.values() for pt in points]
    return found + _sweep_swing_top_n(
        candidates, at_swing, constraints, cancelled=cancelled)


def _tried_at_narrower(
    all_points: List[OptPoint],
    at_swing: AtSwing,
    constraints: OptimizerConstraints,
    asked_to_stop: Callable[[], bool],
) -> Dict[int, List[OptPoint]]:
    """The points over the THD cap, and those read past the scan, at narrower
    swings, by the ``id`` of the point: what a stage gives under the cap, or
    inside the scan, cannot be told from its figures at the widest swing (one
    stage is clean until it clips, another bends all the way). The loudest
    first, and - but where the least distortion is looked for - none that at
    its widest swing gives less than the best has given so already."""
    by_power = constraints.target != OPT_TARGET_MIN_THD
    cap = constraints.thd_max_pct if by_power else 0.0
    loudest = sorted((p for p in all_points
                      if p.cap_only_fail and (p.untrusted or 0 < cap < p.thd)),
                     key=lambda p: -p.pout_mw)[:_CAP_TRIED_POINTS]
    enough_mw = max((p.pout_mw for p in all_points if p.valid), default=0.0)
    tried: Dict[int, List[OptPoint]] = {}
    for pt in loudest:
        if asked_to_stop() or (by_power and pt.pout_mw <= enough_mw):
            break
        tried[id(pt)] = [new for new in (
            at_swing(pt, share * pt.max_swing) for share in _CAP_TRIED_SWINGS)
            if new is not None]
        enough_mw = max([enough_mw] + [
            new.pout_mw for new in tried[id(pt)] if new.valid])
    return tried


def _power_at_the_cap(tried: List[OptPoint], cap: float) -> float:
    """The power, mW, a stage gives where its distortion meets the ``cap``,
    by its figures at a few swings: between the widest that holds it and the
    next one up."""
    tried = sorted(tried, key=lambda p: p.half_swing)
    holding = [k for k, p in enumerate(tried) if p.thd <= cap]
    if not holding:
        # (of one tube the distortion grows with the swing, and the power
        # with the square of it)
        return tried[0].pout_mw * (cap / tried[0].thd) ** 2
    below = tried[holding[-1]]
    if below is tried[-1]:
        return below.pout_mw
    above = tried[holding[-1] + 1]
    share = (cap - below.thd) / (above.thd - below.thd)
    swing = below.half_swing + share * (above.half_swing - below.half_swing)
    return below.pout_mw * (swing / below.half_swing) ** 2


def _swing_sweep_candidates(
    all_points: List[OptPoint],
    constraints: OptimizerConstraints,
    tried: Optional[Dict[int, List[OptPoint]]] = None,
) -> List[OptPoint]:
    """Top-N candidates for the phase-2 search of the swing.

    Includes cap_only_fail points: what they fail a smaller swing puts right
    — dropping them here would lose the true optimum under the cap (and
    skip phase 2 entirely when the cap rejects the whole grid). Such a point
    is judged by what it gives under the cap (``tried`` — its figures at
    narrower swings).
    """
    tried, cap = tried or {}, constraints.thd_max_pct

    def score(pt: OptPoint) -> float:
        if pt.untrusted:
            # (what it gives at its widest swing is no figure of it)
            return min((_score(new, constraints) for new in tried.get(id(pt), []) if new.valid),
                       default=math.inf)
        thd, power = pt.thd, most_in_class_a_mw(pt, constraints)
        if not pt.valid and 0 < cap < pt.thd:
            thd, power = cap, min(power, _power_at_the_cap(tried.get(id(pt), []) + [pt], cap))
        return _score(replace(pt, thd=thd, pout_mw=power), constraints)

    cands = [p for p in all_points if p.valid or p.cap_only_fail]
    return sorted(cands, key=score)[:TOP_N_FOR_SWING]


def _sweep_swing_top_n(
    top_points: List[OptPoint],
    at_swing: AtSwing,
    constraints: OptimizerConstraints,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[OptPoint]:
    """Re-evaluate top-N points at multiple swing levels.

    For each point, sweeps half_swing from MIN_SWING_FRACTION * max_swing
    to max_swing in swing_steps levels, and gives every one that has figures.
    A point its widest swing is too wide for (``too_wide``) is taken to the
    widest one that holds the limits as well: it lies between two steps of
    the sweep, or below the first (:func:`_widest_between`).

    Args:
        top_points: best points from grid sweep (evaluated at max swing).
        at_swing: evaluates a point at another swing.
        constraints: for swing_steps.
        cancelled: optional callable returning True to abort. Checked
            between top-N points.

    Returns:
        Extended list of OptPoints including all swing variations.
    """
    asked_to_stop = cancelled or _never
    swing_pts: List[OptPoint] = []
    for pt in top_points:
        if asked_to_stop():
            break
        if pt.max_swing <= 0:
            continue            # (it has no other swing than its own)
        holds, too_wide = 0.0, None
        for swing in _even_steps(pt.max_swing * MIN_SWING_FRACTION, pt.max_swing,
                                 max(constraints.swing_steps, 2)):
            new_pt = at_swing(pt, swing)
            if new_pt is None:
                continue
            swing_pts.append(new_pt)
            if not new_pt.too_wide:
                holds, too_wide = swing, None
            elif too_wide is None:
                too_wide = swing
        if too_wide is not None:
            held = _widest_between(pt, at_swing, holds, too_wide)
            if held is not None:
                swing_pts.append(held)
    return swing_pts


def _widest_between(
    pt: OptPoint, at_swing: AtSwing, low: float, high: float,
) -> Optional[OptPoint]:
    """``pt`` at the widest swing between ``low``, which holds the limits, and
    ``high``, which is ``too_wide``, by halving. The two are the last step of a
    sweep that holds and the next one: over the whole swing the distortion of
    a pentode rises, falls as its second harmonic cancels, and rises again.
    ``None`` — no swing with figures between them holds."""
    held: Optional[OptPoint] = None
    for _ in range(_SWING_HALVINGS):
        swing = (low + high) / 2.0
        tried = at_swing(pt, swing)
        if tried is not None and tried.too_wide:
            high = swing
        else:
            # (no figures: a signal too small to read)
            low = swing
            held = tried if tried is not None else held
    return held


# ── The result ────────────────────────────────────────────────────

def _build_result(
    all_points: List[OptPoint],
    constraints: OptimizerConstraints,
    at_swing: AtSwing,
) -> OptimizerResult:
    """Filter valid points, compute Pareto front, find best.

    Points whose figures cannot be trusted do not reach the result at
    all — neither its plot nor its lists; the result says that some
    were left out. One read past the scan was tried at narrower swings: it
    is spoken of where the stage offered is held by the end of the scan, not
    at every run. ``at_swing`` — evaluates a point at another swing.
    """
    untrusted = [p for p in all_points if p.untrusted]
    if not untrusted:
        return _told_of_its_target(
            _offered_on_the_fields(all_points, constraints, at_swing),
            constraints)
    log.warning(
        "optimizer: %d of %d points left out — their figures cannot be "
        "trusted (%s)", len(untrusted), len(all_points),
        ", ".join(f"{reason}: {sum(p.untrusted == reason for p in untrusted)}"
                  for reason in sorted(UNTRUSTED_REASONS)))
    result = _offered_on_the_fields(
        [p for p in all_points if not p.untrusted], constraints, at_swing)
    if (result.best is None or any(p.untrusted != UNTRUSTED_BEYOND_SCAN for p in untrusted)
            or _is_held_by_the_scan(result.best, at_swing)):
        result.warnings.append(OPT_WARN_UNTRUSTED_POINTS_DROPPED)
    return _told_of_its_target(result, constraints)


def _is_held_by_the_scan(best: OptPoint, at_swing: AtSwing) -> bool:
    """Whether more signal takes the stage past the anode voltages of the scan:
    a scan to higher ones may offer more."""
    widest = at_swing(best, best.max_swing)
    return widest is not None and widest.untrusted == UNTRUSTED_BEYOND_SCAN


def _offered_on_the_fields(
    points: List[OptPoint], constraints: OptimizerConstraints,
    at_swing: AtSwing,
) -> OptimizerResult:
    """The result of ``points``, each it offers at a swing the panel can be set
    to. A point left at the widest swing of its stage is taken anew a step of
    the field below it; where it is no longer one to offer there, the next one
    takes its place, and is looked at in its turn."""
    while True:
        result = _result_of(points, constraints)
        between = {id(p) for p in (*result.pareto_front, result.best)
                   if p is not None
                   and not constraints.fields.holds_the_swing(p.half_swing)}
        if not between:
            return result
        taken = [_at_a_swing_of_the_field(p, at_swing, constraints.fields)
                 if id(p) in between else p for p in points]
        points = [p for p in taken if p is not None and not p.untrusted]


def _told_of_its_target(
    result: OptimizerResult, constraints: OptimizerConstraints,
) -> OptimizerResult:
    """``result``, with a warning where its target makes the optimum a
    degenerate one: the least distortion with no power asked for is the
    smallest signal the search can find."""
    if (result.best is not None
            and constraints.target == OPT_TARGET_MIN_THD
            and constraints.pout_min_w <= 0.0):
        log.warning("optimizer: target 'min THD' without a minimum output "
                    "power — the optimum is the smallest signal")
        result.warnings.append(OPT_WARN_MIN_THD_NO_POWER_FLOOR)
    return result


def _result_of(
    all_points: List[OptPoint],
    constraints: OptimizerConstraints,
) -> OptimizerResult:
    """The result of the points that can be offered."""
    if not all_points:
        return OptimizerResult(error=OPT_ERR_NO_VALID_POINTS)

    valid = [p for p in all_points if p.valid]
    if not valid:
        # Distinguish "only the THD cap rejects everything": raising the
        # cap is then the actionable advice (failure-visibility) — any
        # cap_only_fail point becomes valid with a higher thd_max_pct.
        # What the card alone refuses no constraint lets through either.
        by_the_card = [p.over_card for p in all_points if p.over_card]
        cap = constraints.thd_max_pct
        if any(p.cap_only_fail and 0 < cap < p.thd for p in all_points):
            error = OPT_ERR_NO_POINTS_WITHIN_THD_CAP
        elif by_the_card:
            error = max(sorted(set(by_the_card)), key=by_the_card.count)
        elif any(p.class_a_only_fail for p in all_points):
            error = OPT_ERR_NO_POINTS_WITHIN_CLASS_A
        else:
            error = OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS
        return OptimizerResult(grid_points=all_points, error=error)

    if _weighs_the_thd(constraints):
        valid = [p for p in valid if p.hd3 is not None] or valid
    pareto = _compute_pareto_front(valid)
    best = min(valid, key=lambda p: _score(p, constraints))

    return OptimizerResult(
        grid_points=all_points,
        pareto_front=pareto,
        best=best,
    )
