"""Tube model protocol, registry, and shared fitting helpers.

Defines a formal contract (Protocol) for tube models, a registry for
dispatching model operations by model_type string, and helper functions
that consolidate boilerplate shared across all fitters
(``extract_arrays``, ``errors_of_both_currents``, ``compute_fit_errors``,
``build_fit_result``) and across all models (``same_shape``, ``scan_of``).

Currently registered models:
  - "koren": Koren triode/pentode (registered in tube_sim.py on import)
  - "dempwolf": Dempwolf v2 triode/pentode
  - "reefman": Reefman BTetrodeD/DE pentode

Future models register themselves on import.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import (
    Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable,
)

import numpy as np

from lm19.constants import (
    DEFAULT_UG2_V,
    GRID_LEVEL_SPREAD_V,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    QUALITY_FAIR,
    QUALITY_GOOD,
    QUALITY_POOR,
    QUALITY_UNKNOWN,
    MA_PER_A,
    PERCENT,
    UA_CLUSTER_THR,
)
from lm19.constants import (  # noqa: F401  (re-export, canonical path)
    MODEL_TYPE_DEMPWOLF as MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN as MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN as MODEL_TYPE_REEFMAN,
    MODEL_TYPES as MODEL_TYPES,
)
from lm19.label_formats import significant

log = logging.getLogger(__name__)

# What a model is asked at: a voltage, or an array of them.
Volts = Union[float, np.ndarray]


# scipy.optimize.least_squares status codes (from scipy docs).
# success=False most commonly means status=0 (max_nfev hit without
# convergence — model gets noise instead of fit).
_LS_STATUS_DESCR: Dict[int, str] = {
    -1: "improper input",
    0: "max_nfev exceeded (no convergence)",
    1: "gtol satisfied",
    2: "ftol satisfied",
    3: "xtol satisfied",
    4: "ftol+xtol both satisfied",
}


class ConvergenceTracker:
    """Aggregate scipy convergence across multi-phase fits.

    Each ``check`` call wraps :func:`check_fit_convergence` and additionally
    flips ``all_converged`` to ``False`` if any phase didn't satisfy a
    termination criterion. The fitter passes the final ``all_converged``
    flag to ``build_fit_result``, which surfaces it in the UI as a
    "partial fit" badge.
    """

    def __init__(self) -> None:
        self.all_converged: bool = True

    def check(self, result: Any, phase_name: str,
              logger: logging.Logger, **context: Any) -> Any:
        if not getattr(result, "success", True):
            self.all_converged = False
        return check_fit_convergence(result, phase_name, logger, **context)


def check_fit_convergence(
    result: Any,
    phase_name: str,
    logger: logging.Logger,
    **context: Any,
) -> Any:
    """Log a WARNING if scipy least_squares didn't converge.

    Returns ``result`` unchanged so callers can chain
    ``params = check_fit_convergence(least_squares(...), 'phase1', log).x``.

    Caller still decides whether to use the un-converged result — the RMS
    error reported in ``ModelFitResult`` is the ground truth, but a
    silent un-converged fit means ``params`` may be at the bound or near
    the initial guess. This helper makes that visible in logs without
    failing the fit (sometimes a partial fit is still useful).

    Args:
        result: scipy ``OptimizeResult`` with ``success`` / ``status`` /
            ``cost`` / ``nfev`` attrs.
        phase_name: short name for the fit phase (e.g. "dempwolf phase1").
        logger: caller's module logger.
        **context: extra key=value pairs printed for debugging
            (e.g. ``tube='EL84'``, ``n_points=42``).
    """
    if getattr(result, "success", True):
        return result
    status = getattr(result, "status", None)
    descr = _LS_STATUS_DESCR.get(status, f"status={status}")
    ctx = " ".join(f"{k}={v}" for k, v in context.items())
    logger.warning(
        "fit %s did not converge: %s (cost=%.4g nfev=%d) %s",
        phase_name, descr,
        getattr(result, "cost", float("nan")),
        getattr(result, "nfev", -1),
        ctx,
    )
    return result


@dataclass
class ScanGrid:
    """Parameter grid for simulated scan.

    Mirrors the concept of ScanSettings/ScanRange from scan.py,
    but simplified for simulation (no settle times, no hardware).

    Attributes:
        ua: (start, stop, step) for anode voltage, V.
        ug1: (start, stop, step) for grid voltage, V (negative values).
        ug2: (start, stop, step) for screen grid voltage, V. None for triodes.
        ug2_track_ua: if True, Ug2 follows Ua (triode-connected pentode).
        ug2_offset: Ug2 = Ua + offset when ug2_track_ua is True.
        uh: heater voltage, V.
        ih: heater current, A.
    """
    ua: Tuple[float, float, float]
    ug1: Tuple[float, float, float]
    ug2: Optional[Tuple[float, float, float]] = None
    ug2_track_ua: bool = False
    ug2_offset: float = 0.0
    uh: float = 6.3
    ih: float = 0.3


@runtime_checkable
class TubeModelProtocol(Protocol):
    """Formal contract for tube models.

    Any tube model (Koren, Dempwolf, etc.) must satisfy this interface.
    Used by PlotManager, Renderer, and Amplifier for model-agnostic access.

    **Thread-safety contract** — implementations MUST be **stateless after
    construction**: ``ia()`` / ``ig2()`` must read only constructor inputs
    (parameter dataclasses), never mutate ``self``, never use module-level
    caches keyed on per-call inputs, and never lazy-initialize on first
    call. ``lm19.optimizer.refine_pareto_front`` calls ``ia/ig2`` from
    multiple threads concurrently (``ThreadPoolExecutor``); a stateful
    model would race silently and corrupt optimization results.

    The three current implementations (``TubeModel`` for Koren,
    ``DempwolfModel``, ``ReefmanModel``) all satisfy this — verified via
    grep for ``self.X = …`` outside ``__init__``. If a future model adds
    ``@lru_cache`` on a bound method or ``self._memo`` for a slow
    computation, wrap the cache-bearing object per-thread (e.g. via
    ``copy.copy(model)`` in the parallel caller), or accept a Lock cost.
    """

    model_type: str
    name: str
    topology: str
    pa_max: float
    uh: float
    ih: float

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        """Compute anode current Ia (mA) at a single operating point."""
        ...

    def ig2(self, ua: float, ug1: float, ug2: float) -> float:
        """Compute screen grid current Ig2 (mA).

        ua is required because Dempwolf ig2 depends on Va (current splitting).
        Koren adapter ignores ua.
        """
        ...

    def generate_scan(self, grid: ScanGrid) -> List[Dict]:
        """Generate measurement points on the given ScanGrid."""
        ...

    def params_dict(self) -> Dict:
        """Return model parameters as a plain dict (for display/serialization)."""
        ...


class ScreenOnAnodeModel:
    """A pentode model of a tube that was measured with its screen
    following the anode, read the way the tube was measured.

    A fit of a triode-connected scan may come out as a pentode model: it
    describes the tube well along the line ``Ug2 = Ua + offset`` the
    scan walked, and nowhere else. Asked at a fixed screen voltage it
    answers for a tube that was never measured (a few milliamps where
    the scan shows forty). This wrapper pins it to that line: to its
    users it is the triode the measurement saw — the screen argument is
    not a degree of freedom — while the pentode model itself stays
    reachable as ``pentode_model`` for what needs its parameters (a
    SPICE export).

    Stateless after construction, as the model protocol requires.
    """

    topology = TOPOLOGY_TRIODE

    def __init__(self, pentode_model: "TubeModelProtocol",
                 offset: float) -> None:
        self.pentode_model = pentode_model
        self.offset = float(offset)
        self.model_type = pentode_model.model_type
        self.name = pentode_model.name
        self.pa_max = getattr(pentode_model, "pa_max", 0.0)
        self.uh = getattr(pentode_model, "uh", 0.0)
        self.ih = getattr(pentode_model, "ih", 0.0)

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return self.pentode_model.ia(ua, ug1, ua + self.offset)

    def ia_array(self, ua: Volts, ug1: Volts, ug2: Volts = 0.0) -> np.ndarray:
        ua_arr = np.asarray(ua, dtype=float)
        return model_ia_array(
            self.pentode_model, ua_arr, ug1, ua_arr + self.offset)

    def ig2(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return self.pentode_model.ig2(ua, ug1, ua + self.offset)

    def ig2_array(self, ua: Volts, ug1: Volts, ug2: Volts = 0.0) -> np.ndarray:
        ua_arr = np.asarray(ua, dtype=float)
        return model_ig2_array(
            self.pentode_model, ua_arr, ug1, ua_arr + self.offset)

    def generate_scan(self, grid: ScanGrid) -> List[Dict]:
        return self.pentode_model.generate_scan(grid)


def screen_offset(points: List[Dict]) -> float:
    """Offset of a screen that follows the anode, read off the points
    of a triode-connected scan: the median of ``Ug2 - Ua``."""
    offsets = sorted(p.get("ug2", 0.0) - p["ua"] for p in points)
    return float(offsets[len(offsets) // 2]) if offsets else 0.0


def model_as_measured(
    model: "TubeModelProtocol", topology: str, points: List[Dict],
) -> "TubeModelProtocol":
    """``model`` as the series it was fitted to lets it be read: a
    pentode model of a triode-connected series is pinned to the line of
    the scan (:class:`ScreenOnAnodeModel`); any other model is returned
    as it is."""
    if (topology == TOPOLOGY_TRIODE_CONNECTED
            and model.topology != TOPOLOGY_TRIODE):
        return ScreenOnAnodeModel(model, screen_offset(points))
    return model


def same_shape(*volts: Volts) -> Tuple[np.ndarray, ...]:
    """The voltages as arrays of floats of one shape."""
    return tuple(np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in volts)))


def _at_each(current: Callable[[float, float, float], float],
             ua: Volts, ug1: Volts, ug2: Volts) -> np.ndarray:
    """``current`` of a model asked at one point after another."""
    points = same_shape(ua, ug1, ug2)
    return np.array(
        [current(*point) for point in zip(*(volts.ravel().tolist() for volts in points))],
        dtype=float).reshape(points[0].shape)


def model_ia_array(
    model: "TubeModelProtocol", ua: Volts, ug1: Volts, ug2: Volts = 0.0,
) -> np.ndarray:
    """Vectorized Ia (mA) over broadcastable (ua, ug1, ug2) arrays.

    Uses the model's ``ia_array`` fast path when it exists (all three
    built-in models and ``CoupledStageModel`` provide one — same math as
    scalar ``ia()``, evaluated element-wise in numpy). Falls back
    to a scalar ``ia()`` loop for models/mocks without it, so the method
    is an optional protocol extension, not a breaking requirement.

    This is the hot path of the optimizer (intersection search + DFT
    Newton): a scalar ``ia()`` call costs ~15 µs of Python overhead vs
    ~0.1 µs/point through the vectorized kernels.
    """
    fast = getattr(model, "ia_array", None)
    if fast is not None:
        return np.asarray(fast(ua, ug1, ug2), dtype=float)
    return _at_each(model.ia, ua, ug1, ug2)


def model_ig2_array(
    model: "TubeModelProtocol", ua: Volts, ug1: Volts, ug2: Volts = 0.0,
) -> np.ndarray:
    """Vectorized Ig2 (mA) over broadcastable (ua, ug1, ug2) arrays.

    Twin of :func:`model_ia_array` for the screen current: the model's
    ``ig2_array`` fast path when it exists, a scalar ``ig2()`` loop
    otherwise. Every element equals the scalar ``ig2()`` call.
    """
    fast = getattr(model, "ig2_array", None)
    if fast is not None:
        return np.asarray(fast(ua, ug1, ug2), dtype=float)
    return _at_each(model.ig2, ua, ug1, ug2)


def scan_of(model: "TubeModelProtocol", grid: ScanGrid) -> List[Dict]:
    """The points a scan over ``grid`` gives of the tube ``model`` describes, in
    the format and the order of a measurement: Ug2, in it Ug1, in it Ua."""
    def levels(span: Tuple[float, float, float]) -> np.ndarray:
        start, stop, step = span
        return np.arange(start, stop + step * 0.5, step, dtype=float)

    has_screen = model.topology != TOPOLOGY_TRIODE
    follows_ua = has_screen and grid.ug2_track_ua
    if not has_screen or follows_ua:
        screens = np.zeros(1)
    else:
        screens = np.array([DEFAULT_UG2_V]) if grid.ug2 is None else levels(grid.ug2)
    ug2, ug1, ua = (axis.ravel() for axis in np.meshgrid(
        screens, levels(grid.ug1), levels(grid.ua), indexing="ij"))
    if follows_ua:
        ug2 = ua + grid.ug2_offset
    read = (ua, ug1, ug2, model_ia_array(model, ua, ug1, ug2),
            model_ig2_array(model, ua, ug1, ug2))
    return [{"ua": a, "ug1": g1, "ug2": g2, "ia": ia, "ig2": ig2,
             "uh": grid.uh, "ih": grid.ih}
            for a, g1, g2, ia, ig2 in zip(*(values.tolist() for values in read))]


def model_load_current_array(
    model: "TubeModelProtocol", ua: Volts, ug1: Volts, ug2: Volts = 0.0,
) -> np.ndarray:
    """Current that drives the stage load (mA), vectorized.

    The circuit equation of a stage balances the LOAD current against
    the load line. For a bare tube model that is the anode current. A
    model seen through transformer windings (screen tap, cathode
    winding) delivers part of its screen current to the load as well and
    says so through a ``load_current_array`` method; this helper is the
    single accessor every circuit solver uses, so a solver cannot pick
    the anode current by mistake. Anode dissipation, quiescent current
    and plotted points keep using :func:`model_ia_array`.
    """
    hook = getattr(model, "load_current_array", None)
    if hook is not None:
        return np.asarray(hook(ua, ug1, ug2), dtype=float)
    return model_ia_array(model, ua, ug1, ug2)


def model_load_current(
    model: "TubeModelProtocol",
    ua: float,
    ug1: float,
    ug2: float = 0.0,
) -> float:
    """Scalar twin of :func:`model_load_current_array` (mA)."""
    hook = getattr(model, "load_current", None)
    if hook is not None:
        return float(hook(ua, ug1, ug2))
    return model.ia(ua, ug1, ug2)


def has_load_current_hook(model: object) -> bool:
    """True when the model's load current differs from its anode current.

    Solvers use it to skip the second (anode) evaluation for bare models:
    there the two currents are the same array.
    """
    return getattr(model, "load_current_array", None) is not None


# Fit quality thresholds (RMS error as % of mean measured Ia)
# Tuned against Dempwolf benchmark: typical converged fits land at 1-3%
# for triodes / 3-7% for pentodes. >10% almost always means scipy gave
# noise or measurement is dominated by outliers.
FIT_QUALITY_GREEN_PCT = 2.0
FIT_QUALITY_YELLOW_PCT = 10.0


# What a fit is worth, by its error against the mean current.
FIT_QUALITIES = frozenset({QUALITY_GOOD, QUALITY_FAIR, QUALITY_POOR,
                           QUALITY_UNKNOWN})


def compute_fit_quality(rms_error_mA: float,
                         mean_ia_mA: float) -> Tuple[float, str]:
    """Compute fit-quality verdict from RMS error relative to mean current.

    Returns ``(rms_pct, verdict)``:
      * ``rms_pct`` — RMS as percentage of mean Ia (0..∞)
      * ``verdict`` — one of ``FIT_QUALITIES`` (unknown when
        ``mean_ia_mA <= 0``).

    Used by ``build_fit_result`` and surfaced in the model dialog as the
    main user-facing signal of whether a fit is trustworthy.
    """
    if mean_ia_mA <= 0:
        return 0.0, QUALITY_UNKNOWN
    rms_pct = abs(rms_error_mA) / mean_ia_mA * PERCENT
    if rms_pct < FIT_QUALITY_GREEN_PCT:
        verdict = QUALITY_GOOD
    elif rms_pct < FIT_QUALITY_YELLOW_PCT:
        verdict = QUALITY_FAIR
    else:
        verdict = QUALITY_POOR
    return rms_pct, verdict


# -- Model contract vocabularies -------------------------------------
# What is wrong with a fit (``ModelFitResult.warnings``) — in words by the
# keys model.warn_<code>; registry <-> locales tied by a bijection pin
# (test_conventions_guards).
#
# Of any fit, whichever fitter made it (``build_fit_result`` tells them): the
# search ended before it came to a minimum; the error is too large a share of
# the mean current; nobody has read the current of the screen, and what the
# model gives for it is no measured one; the points all stand at one grid level,
# or at one anode voltage, and the rest of the family is the model's own; the
# search came to the end of the range of a number the whole family hangs on
# (``stopped_by_a_range``).
MODEL_WARN_NOT_CONVERGED = "not_converged"
MODEL_WARN_POOR_FIT = "poor_fit"
MODEL_WARN_NO_IG2 = "no_ig2"
MODEL_WARN_ONE_GRID_LEVEL = "one_grid_level"
MODEL_WARN_ONE_ANODE_VOLTAGE = "one_anode_voltage"
MODEL_WARN_AT_A_LIMIT = "at_a_limit"
# ... and those a fitter tells of itself.
MODEL_WARN_REEFMAN_FEW_UG2 = "reefman_few_ug2"
MODEL_WARN_DEMPWOLF_PHASE2_TRIODE_FORM = "dempwolf_phase2_triode_form"
MODEL_WARN_DEMPWOLF_BELOW_KNEE = "dempwolf_below_knee"
MODEL_WARN_DEMPWOLF_GRID_DEFAULTS = "dempwolf_grid_defaults"
MODEL_WARNING_CODES = frozenset({
    MODEL_WARN_NOT_CONVERGED, MODEL_WARN_POOR_FIT, MODEL_WARN_NO_IG2,
    MODEL_WARN_ONE_GRID_LEVEL, MODEL_WARN_ONE_ANODE_VOLTAGE, MODEL_WARN_AT_A_LIMIT,
    MODEL_WARN_REEFMAN_FEW_UG2, MODEL_WARN_DEMPWOLF_PHASE2_TRIODE_FORM,
    MODEL_WARN_DEMPWOLF_BELOW_KNEE, MODEL_WARN_DEMPWOLF_GRID_DEFAULTS,
})
# Why a fitter gave no model (``ModelFitError``) — in words by the keys
# model.err_<code>.
MODEL_ERR_NO_POINTS = "no_points"
MODEL_ERR_FEW_POINTS = "few_points"
MODEL_ERR_FEW_POINTS_WITH_SCREEN = "few_points_with_screen"
MODEL_ERR_NEEDS_A_SCREEN = "needs_a_screen"
MODEL_ERR_NOT_FITTED = "not_fitted"
MODEL_ERROR_CODES = frozenset({
    MODEL_ERR_NO_POINTS, MODEL_ERR_FEW_POINTS, MODEL_ERR_FEW_POINTS_WITH_SCREEN,
    MODEL_ERR_NEEDS_A_SCREEN, MODEL_ERR_NOT_FITTED,
})


class ModelFitError(RuntimeError):
    """A fitter gave no model. ``code`` (one of ``MODEL_ERROR_CODES``) and
    ``figures`` are for whoever says it in the language of the window; the
    message is for the log."""

    def __init__(self, code: str, message: str, **figures: str) -> None:
        super().__init__(message)
        self.code = code
        self.figures = figures


@dataclass
class ModelFitResult:
    """Result of fitting a model to measured data.

    ``converged`` and ``quality`` are surfaced in the UI: a fit can be
    *valid but un-converged* (scipy hit max_nfev — ``params`` are the
    final iterate, not a true minimum) or *converged but poor quality*
    (RMS too high relative to mean Ia — suggests data issues or model
    mismatch). The user dialog colors the RMS line accordingly.
    """

    model_type: str
    topology: str
    params: Dict
    rms_error: float
    max_error: float
    n_points: int
    model: TubeModelProtocol
    # Pentode Ig2 errors (None for triodes)
    rms_ig2: Optional[float] = None
    max_ig2: Optional[float] = None
    # Quality / confidence signals — defaulted so fitters that don't
    # compute them yet (or callers that build the result by hand) still
    # get a valid object.
    converged: bool = True
    rms_pct: float = 0.0  # RMS as % of mean Ia
    quality: str = QUALITY_UNKNOWN  # one of FIT_QUALITIES
    # What is wrong with the fit: {"code": MODEL_WARN_*, **figures} dicts,
    # shown to the user by model.warn_<code> i18n keys (a log-only warning
    # never reaches them). The model carries the same (``fit_warnings_of``).
    warnings: List[Dict] = field(default_factory=list)


def fit_warnings_of(model: object) -> List[Dict]:
    """What is wrong with the fit the numbers of ``model`` came of
    (``ModelFitResult.warnings``); empty for a clean fit and for a model of the
    reference.

    The model keeps them, and not whoever fitted it: it goes on to a plot, to
    the lists of series, to a SPICE file, to LTspice, and each of them has to
    say what its figures are worth."""
    # (a pentode model pinned to the line of its scan is that model)
    return list(getattr(getattr(model, "pentode_model", model),
                        "fit_warnings", ()))


@dataclass
class ModelRegistryEntry:
    """Registry entry for a model type."""

    label: str
    loader: Callable[[str], Optional[TubeModelProtocol]]
    fitter: Callable[[List[Dict], str], ModelFitResult]
    list_tubes: Callable[[], List[str]]


MODEL_REGISTRY: Dict[str, ModelRegistryEntry] = {}


def register_model(
    model_type: str,
    label: str,
    loader: Callable[[str], Optional[TubeModelProtocol]],
    fitter: Callable[[List[Dict], str], ModelFitResult],
    list_tubes: Callable[[], List[str]],
) -> None:
    """Register a model type in the global registry."""
    MODEL_REGISTRY[model_type] = ModelRegistryEntry(
        label=label,
        loader=loader,
        fitter=fitter,
        list_tubes=list_tubes,
    )


def list_all_tubes(model_type: str) -> List[str]:
    """List all available tubes for a given model type.

    Raises KeyError if model_type is not registered.
    """
    return MODEL_REGISTRY[model_type].list_tubes()


# ---------------------------------------------------------------------------
# Shared fitter helpers
# ---------------------------------------------------------------------------

# ── module local constants ──
_DEFAULT_IG2_EPS_A = 1e-5   # treat Ig2 < 0.01 mA as "no Ig2 data"
# How much a squared error of the screen current counts beside one of the anode.
_IG2_WEIGHT = 0.3


@dataclass
class ExtractedFitData:
    """Filtered measurement arrays ready for tube-model fitting.

    All current values are in **Amperes** (after `mA / 1000.0` conversion).
    Voltages stay in Volts.

    Attributes:
        ua, ug1, ug2: filtered voltage arrays. ``ug2`` is a zeros array
            for ``topology=TOPOLOGY_TRIODE`` (caller can ignore).
        ia: filtered anode current, A.
        ig2: filtered screen current, A — or ``None`` if no Ig2 data was
            provided in the source points (all zeros / below threshold).
        n_points: number of points after filtering.
        has_ig2: whether the source data contains usable Ig2 measurements.
    """

    ua: np.ndarray
    ug1: np.ndarray
    ug2: np.ndarray
    ia: np.ndarray
    ig2: Optional[np.ndarray]
    n_points: int
    has_ig2: bool


def extract_arrays(
    points: List[Dict],
    *,
    topology: str,
    ia_thr_mA: float = 0.1,
    min_count: int = 10,
    ug2_min_v: float = 10.0,
    ig2_eps_A: float = _DEFAULT_IG2_EPS_A,
) -> ExtractedFitData:
    """Extract and filter Ua/Ug1/Ug2/Ia/Ig2 arrays for fitting.

    Filters:
      - ``ia_mA > ia_thr_mA`` (always)
      - ``ug2 > ug2_min_v`` (pentode only)

    Returned ``ia`` and ``ig2`` are in **Amperes**, not mA. Use
    ``compute_fit_errors`` to convert prediction-vs-measured residual
    back to mA for human-readable RMS/max metrics.

    Args:
        points: scan points (each dict has ``ua``, ``ug1``, ``ia`` always;
            ``ug2``, ``ig2`` optional).
        topology: ``"triode"`` (no Ug2 filter, ig2=None),
            ``"pentode"`` (filter ug2 > ug2_min_v),
            ``"triode_connected"`` (Ug2 defaults to Ua when missing).
        ia_thr_mA: minimum Ia in mA to keep a point. Koren default 0.1;
            Dempwolf uses 0.05 for tighter cutoff.
        min_count: raise RuntimeError if fewer points survive the filter.
        ug2_min_v: minimum Ug2 to keep (pentode only).
        ig2_eps_A: Ig2 below this threshold is treated as "no data";
            ``has_ig2`` = False and ``ig2`` returned as None.

    Raises:
        ModelFitError: if filtered count is less than ``min_count``,
            or if ``points`` is empty.
    """
    if not points:
        raise ModelFitError(MODEL_ERR_NO_POINTS, "No points to fit")

    ua_raw = np.array([p["ua"] for p in points], dtype=float)
    ug1_raw = np.array([p["ug1"] for p in points], dtype=float)
    ia_mA_raw = np.array([p["ia"] for p in points], dtype=float)

    if topology == TOPOLOGY_TRIODE:
        mask = ia_mA_raw > ia_thr_mA
        n_kept = int(mask.sum())
        if n_kept < min_count:
            raise ModelFitError(
                MODEL_ERR_FEW_POINTS,
                f"Not enough valid data points "
                f"(Ia > {ia_thr_mA} mA, need {min_count}, got {n_kept})",
                ia=f"{ia_thr_mA:g}", needed=str(min_count), n=str(n_kept),
            )
        ua = ua_raw[mask]
        ug1 = ug1_raw[mask]
        ia = ia_mA_raw[mask] / MA_PER_A
        return ExtractedFitData(
            ua=ua, ug1=ug1, ug2=np.zeros_like(ua), ia=ia,
            ig2=None, n_points=n_kept, has_ig2=False,
        )

    # Pentode / triode_connected: include Ug2 + Ig2
    if topology == TOPOLOGY_TRIODE_CONNECTED:
        # Ug2 may be missing — default to Ua (Dempwolf convention)
        ug2_raw = np.array(
            [p.get("ug2", p["ua"]) for p in points], dtype=float)
    else:
        ug2_raw = np.array(
            [p.get("ug2", 0.0) for p in points], dtype=float)
    ig2_mA_raw = np.array(
        [p.get("ig2", 0.0) for p in points], dtype=float)

    mask = (ia_mA_raw > ia_thr_mA) & (ug2_raw > ug2_min_v)
    n_kept = int(mask.sum())
    if n_kept < min_count:
        raise ModelFitError(
            MODEL_ERR_FEW_POINTS_WITH_SCREEN,
            f"Not enough valid pentode data points "
            f"(Ia > {ia_thr_mA} mA, Ug2 > {ug2_min_v} V, "
            f"need {min_count}, got {n_kept})",
            ia=f"{ia_thr_mA:g}", ug2=f"{ug2_min_v:g}", needed=str(min_count),
            n=str(n_kept),
        )

    ua = ua_raw[mask]
    ug1 = ug1_raw[mask]
    ug2 = ug2_raw[mask]
    ia = ia_mA_raw[mask] / MA_PER_A
    ig2_A = ig2_mA_raw[mask] / MA_PER_A

    has_ig2 = bool(np.any(ig2_A > ig2_eps_A))
    ig2_out = ig2_A if has_ig2 else None

    return ExtractedFitData(
        ua=ua, ug1=ug1, ug2=ug2, ia=ia,
        ig2=ig2_out, n_points=n_kept, has_ig2=has_ig2,
    )


def errors_of_both_currents(
    ia: np.ndarray, ia_read: np.ndarray,
    ig2: Optional[np.ndarray], ig2_read: Optional[np.ndarray],
) -> np.ndarray:
    """What a fit of the two currents makes small: the errors of the anode
    current and, where the current of the screen was read, those of it by
    their weight."""
    of_anode = ia - ia_read
    if ig2_read is None:
        return of_anode
    return np.concatenate([of_anode, (ig2 - ig2_read) * np.sqrt(_IG2_WEIGHT)])


def compute_fit_errors(
    pred_A: np.ndarray, meas_A: np.ndarray,
) -> Tuple[float, float]:
    """Return ``(rms_mA, max_mA)`` from prediction-vs-measured arrays.

    Both inputs in Amperes; output in mA (multiplied by 1000).
    """
    diff_mA = (pred_A - meas_A) * MA_PER_A
    rms = float(np.sqrt(np.mean(diff_mA ** 2)))
    max_err = float(np.max(np.abs(diff_mA)))
    return rms, max_err


# A search with bounds comes to one of them from inside: a number within this
# share of the end of its range was stopped by it.
_AT_THE_END_WITHIN = 0.01


def stopped_by_a_range(
    numbers: Sequence[float], ranges: Tuple[Sequence[float], Sequence[float]],
    names: Mapping[int, str],
) -> List[Dict]:
    """The warning of a fit whose search came to the end of the range of one of
    its ``numbers`` (``ranges`` - the lowest and the highest each may be); empty,
    where it came to none. ``names`` - those asked about, by their places.

    A fitter asks about the numbers the whole family of curves hangs on: what
    the grid counts for, how the current grows with the drive, how large it is.
    A scan of the field settles them for any tube. A score of points close to
    one another does not: the model goes through them with next to no error, and
    beside them it may be anything. (The numbers of a bend, of the knee or of the
    cut-off, are no such sign: with good tubes they come to their ends as well,
    there is no such bend.)"""
    held = [f"{name} = {significant(numbers[place])}" for place, name in names.items()
            if any(abs(numbers[place] - end[place]) <= _AT_THE_END_WITHIN * abs(end[place])
                   for end in ranges)]
    return [{"code": MODEL_WARN_AT_A_LIMIT, "numbers": ", ".join(held)}] if held else []


def build_fit_result(
    *,
    model_type: str,
    topology: str,
    model: TubeModelProtocol,
    ua: np.ndarray,
    ug1: np.ndarray,
    ia_pred_A: np.ndarray,
    ia_meas_A: np.ndarray,
    n_points: int,
    ig2_pred_A: Optional[np.ndarray] = None,
    ig2_meas_A: Optional[np.ndarray] = None,
    converged: bool = True,
    warnings: Optional[List[Dict]] = None,
) -> ModelFitResult:
    """Compute Ia (and optional Ig2) errors and pack into ``ModelFitResult``.

    ``ua``, ``ug1`` — the voltages the currents were read at. A set of curves
    that goes through one line of points says nothing of the others: however
    small its error, how good the fit is nobody knows.

    Pass ``ig2_pred_A`` and ``ig2_meas_A`` together to record Ig2 fit quality.
    Either both ``None`` or both provided.

    ``converged=False`` means at least one phase of the fit hit scipy's
    ``max_nfev`` without satisfying the convergence tolerance — the
    returned ``params`` may be far from the true optimum.

    What is wrong with any fit is told here, in one way for every fitter:
    not converged, a poor one, one line of points, a screen whose current
    nobody has read; ``warnings`` — what the fitter adds of its own. The result
    and the model both carry it (:func:`fit_warnings_of`).
    """
    rms_error, max_error = compute_fit_errors(ia_pred_A, ia_meas_A)

    rms_ig2: Optional[float] = None
    max_ig2: Optional[float] = None
    if ig2_pred_A is not None and ig2_meas_A is not None:
        rms_ig2, max_ig2 = compute_fit_errors(ig2_pred_A, ig2_meas_A)

    # ia_meas_A is in Amperes; mean_ia for quality check should be in mA
    # (matching rms_error which is also in mA per compute_fit_errors).
    mean_ia_mA = float(np.mean(np.abs(ia_meas_A))) * MA_PER_A
    rms_pct, quality = compute_fit_quality(rms_error, mean_ia_mA)
    one_line: List[Dict] = [
        {"code": code} for code, volts, spread in (
            (MODEL_WARN_ONE_GRID_LEVEL, ug1, GRID_LEVEL_SPREAD_V),
            (MODEL_WARN_ONE_ANODE_VOLTAGE, ua, UA_CLUSTER_THR))
        if np.ptp(volts) <= spread]

    noted: List[Dict] = []
    if not converged:
        noted.append({"code": MODEL_WARN_NOT_CONVERGED})
    if quality == QUALITY_POOR:
        noted.append({"code": MODEL_WARN_POOR_FIT, "pct": f"{rms_pct:.0f}"})
    elif one_line:
        quality = QUALITY_UNKNOWN
    noted.extend(one_line)
    if topology != TOPOLOGY_TRIODE and ig2_meas_A is None:
        noted.append({"code": MODEL_WARN_NO_IG2})
    noted.extend(warnings or [])
    if noted:
        log.warning("%s fit of %d points: %s", model_type, n_points,
                    ", ".join(warning["code"] for warning in noted))
    model.fit_warnings = tuple(noted)

    return ModelFitResult(
        model_type=model_type,
        topology=topology,
        params=model.params_dict(),
        rms_error=rms_error,
        max_error=max_error,
        n_points=n_points,
        model=model,
        rms_ig2=rms_ig2,
        max_ig2=max_ig2,
        converged=converged,
        rms_pct=rms_pct,
        quality=quality,
        warnings=noted,
    )
