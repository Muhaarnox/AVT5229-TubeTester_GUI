"""Reefman (Derk/DerkE) tube models — eval, fit, registry.

Implements 6 model variants from Reefman Theory.pdf (2016) and TubeLib.inc:
  - PenthodeD / PenthodeDE        — true pentodes (Derk / DerkE splitting)
  - BTetrodeD / BTetrodeDE         — beam tetrodes (+ secondary emission)
  - PenthodeVD / PenthodeVDE       — variable-mu pentodes (+ blended cathode)

Equations verified against TubeLib.inc SPICE subcircuits.

Usage:
    from lm19.reefman import fit_reefman, load_reefman_model

No Qt dependencies.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from lm19.tube_model_base import (
    MODEL_ERR_NEEDS_A_SCREEN,
    MODEL_ERR_NOT_FITTED,
    MODEL_TYPE_REEFMAN,
    MODEL_WARN_REEFMAN_FEW_UG2,
    ModelFitError,
    ModelFitResult,
    Volts,
    build_fit_result,
    check_fit_convergence,
    extract_arrays,
    register_model,
    same_shape,
    scan_of,
    stopped_by_a_range,
)
from lm19.tube_params import (
    REEFMAN_BEAM,
    REEFMAN_BTETRODE_D,
    REEFMAN_BTETRODE_DE,
    REEFMAN_EXPONENTIAL,
    REEFMAN_VARIABLE_MU,
    ReefmanParams,
    lookup_tube,
    tubes_with_a_set_of,
)
# (which registers Koren: the lists of models in the window go by the order of
# MODEL_REGISTRY, and there it stands before Reefman)
from lm19.tube_sim import ScanGrid
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    MA_PER_A,
    EXP_ARGUMENT_MAX,
)

if TYPE_CHECKING:
    from scipy.optimize import OptimizeResult

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Vectorized eval functions (numpy)
# ---------------------------------------------------------------------------

def _koren_cathode(vg2: np.ndarray, vg1: np.ndarray,
                   mu: float, ex: float, kp: float,
                   kvb: float) -> np.ndarray:
    """Koren cathode current Ip (Reefman variant).

    E1 = (Vg2/Kp) * ln(1 + exp(Kp * (1/mu + Vg1 / sqrt(Kvb + Vg2^2))))
    Ip = E1^Ex                   [for E1 ≥ 0; clamped to 0 below]

    The canonical Koren form is ``Ip = (E1^Ex + |E1|^Ex) / 2`` (a
    half-wave rectifier: equals E1^Ex when E1 > 0, zero when E1 < 0).
    The LTspice subcircuit (lm19/spice_export/reefman.py) renders that
    literally as ``0.5 * (PWR(E1, Ex) + PWRS(E1, Ex))`` because SPICE
    has no clamp primitive. Python clamps E1 to ≥0 first, so the two
    terms collapse to the same value and the half-wave averaging is
    unnecessary. Single ``np.power`` is identical numerically and
    halves the per-evaluation work in the inner fit loop.

    Note: uses sqrt(Kvb + Vg2^2) instead of Koren's Vg2 in denominator.
    Returns Ip in arbitrary units (needs /Kg1 or splitting for actual current).
    """
    denom = np.sqrt(kvb + vg2 ** 2)
    arg = np.clip(kp * (1.0 / mu + vg1 / denom), -EXP_ARGUMENT_MAX, EXP_ARGUMENT_MAX)
    e1 = (vg2 / kp) * np.log1p(np.exp(arg))
    e1_pos = np.maximum(e1, 0.0)
    return np.power(e1_pos, ex)


def _koren_cathode_vmu(vg2: np.ndarray, vg1: np.ndarray,
                       mu: float, ex: float, kp: float, kvb: float,
                       mu_b: float, ex_b: float,
                       svar: float) -> np.ndarray:
    """Variable-mu cathode current: blend of two Koren sections.

    Ip = (1 - svar) * Ip(mu, ex) + svar * Ip(mu_b, ex_b)
    """
    ip1 = _koren_cathode(vg2, vg1, mu, ex, kp, kvb)
    ip2 = _koren_cathode(vg2, vg1, mu_b, ex_b, kp, kvb)
    return (1.0 - svar) * ip1 + svar * ip2


def _derk_ia_ig2(va: np.ndarray, vg1: np.ndarray, vg2: np.ndarray,
                 p: ReefmanParams) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Ia and Ig2 for any Reefman model variant.

    Dispatches to the correct splitting and cathode functions based on p.type.
    Returns (Ia, Ig2) in Amperes.
    """
    # Cathode current
    is_vmu = p.type in REEFMAN_VARIABLE_MU
    if is_vmu and p.mu_b is not None and p.ex_b is not None:
        ip = _koren_cathode_vmu(vg2, vg1, p.mu, p.ex, p.kp, p.kvb,
                                p.mu_b, p.ex_b, p.svar)
    else:
        ip = _koren_cathode(vg2, vg1, p.mu, p.ex, p.kp, p.kvb)

    va_safe = np.maximum(va, 0.001)

    # Derived alpha
    alpha = 1.0 - (p.kg1 / p.kg2) * (1.0 + p.als)

    # Precomputed SPICE terms
    ookg1_m_ookg2 = 1.0 / p.kg1 - 1.0 / p.kg2
    aokg1 = p.A / p.kg1
    alkg1_p_alskg2 = alpha / p.kg1 + p.als / p.kg2

    # Splitting function
    is_de = p.type in REEFMAN_EXPONENTIAL
    if is_de:
        # DerkE: exp(-(β·Va)^1.5)
        f_va = np.exp(-np.power(p.be * va_safe, 1.5))
    else:
        # Derk: 1 / (1 + β·Va)
        f_va = 1.0 / (1.0 + p.be * va_safe)

    # Anode current splitting factor
    ia_split = ookg1_m_ookg2 + aokg1 * va_safe - alkg1_p_alskg2 * f_va

    # Screen current
    ig2 = ip / p.kg2 * (1.0 + p.als * f_va)

    # Anode current
    ia = ip * ia_split

    # Secondary emission (BTetrode types only)
    is_bt = p.type in REEFMAN_BEAM
    if is_bt and p.Sc > 0:
        # Psec = Sc/Kg2 * Va * (1 + tanh(-ap*(Va - Vg2/lam + w + nu*Vg1)))
        # Theory.pdf eq. (43)-(46): the secondary-emission current LEAVES
        # the anode and ARRIVES at the screen — Psec enters Ig2 with "+",
        # so Ia + Ig2 stays independent of Sc (constant space current).
        # NB Reefman's own TubeLib.inc G2 sources omit the term (his
        # library diverges from his paper); LM19 follows the paper
        # — only loaded Sc>0 reference models are affected,
        # fit_reefman never fits Sc. Pinned in test_reefman_paper_pins.py.
        lam_safe = max(p.lam, 0.001)
        psec_arg = -p.ap * (va_safe - vg2 / lam_safe + p.w + p.nu * vg1)
        psec = (p.Sc / p.kg2) * va_safe * (1.0 + np.tanh(psec_arg))
        ia = ia - ip * psec
        ig2 = ig2 + ip * psec

    # Ia is NOT clamped to >= 0: in the dynatron region (Va well below the
    # crossover, secondary yield > 1) the net anode current physically
    # reverses — the paper (eq. 44/46), Reefman's own TubeLib.inc G1
    # sources and our SPICE export all permit Ia < 0, as does
    # DempwolfModel in its kink (held at zero it would silently diverge
    # from all three exactly there). Note the splitting
    # algebra: alpha/kg1 + als/kg2 == 1/kg1 - 1/kg2, so for fitted models
    # (Sc = 0) ia = ip*((1/kg1 - 1/kg2)*(1 - f) + A*va/kg1) — negative
    # only for nonphysical kg1 > kg2 trials. Ig2 stays clamped (every
    # term is non-negative anyway).
    return ia, np.maximum(ig2, 0.0)


# ---------------------------------------------------------------------------
# ReefmanModel — satisfies TubeModelProtocol
# ---------------------------------------------------------------------------

# The parameters a model tells of itself (``params_dict``), by what has them.
_CORE_NAMES = ("type", "mu", "ex", "kg1", "kg2", "kp", "kvb", "als", "be", "A")
_BEAM_NAMES = ("Sc", "ap", "w", "nu", "lam")
_VARIABLE_MU_NAMES = ("mu_b", "ex_b", "svar")


@dataclass
class ReefmanModel:
    """Tube model using Reefman (Derk/DerkE) equations.

    Satisfies TubeModelProtocol. Drop-in replacement for TubeModel (Koren)
    and DempwolfModel.
    """
    name: str
    topology: str
    reefman: ReefmanParams
    uh: float = 6.3
    ih: float = 0.3
    pa_max: float = 12.5
    model_type: str = MODEL_TYPE_REEFMAN
    # what is wrong with the fit it came of (``tube_model_base.fit_warnings_of``)
    fit_warnings: Tuple[Dict, ...] = field(default=(), repr=False, compare=False)

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        """Compute Ia (mA) at a single operating point."""
        va = np.array([ua], dtype=float)
        vg1 = np.array([ug1], dtype=float)
        vg2_arr = np.array([ug2], dtype=float)
        ia_a, _ = _derk_ia_ig2(va, vg1, vg2_arr, self.reefman)
        return float(ia_a[0]) * MA_PER_A

    def ia_array(self, ua: Volts, ug1: Volts, ug2: Volts = 0.0) -> np.ndarray:
        """Vectorized Ia (mA) over broadcastable arrays — the Derk/DerkE
        kernel is already array-native; scalar ``ia()`` just wraps it in
        1-element arrays (optimizer hot path)."""
        va, vg1, vg2 = same_shape(ua, ug1, ug2)
        ia_a, _ = _derk_ia_ig2(va, vg1, vg2, self.reefman)
        return np.asarray(ia_a, dtype=float) * MA_PER_A

    def ig2(self, ua: float, ug1: float, ug2: float) -> float:
        """Compute Ig2 (mA). Returns 0 for triodes."""
        if self.topology == TOPOLOGY_TRIODE:
            return 0.0
        va = np.array([ua], dtype=float)
        vg1 = np.array([ug1], dtype=float)
        vg2_arr = np.array([ug2], dtype=float)
        _, ig2_a = _derk_ia_ig2(va, vg1, vg2_arr, self.reefman)
        return float(ig2_a[0]) * MA_PER_A

    def ig2_array(self, ua: Volts, ug1: Volts, ug2: Volts = 0.0) -> np.ndarray:
        """Vectorized Ig2 (mA) over broadcastable arrays — the same
        array-native kernel the scalar ``ig2()`` wraps in 1-element
        arrays. Zero for triodes."""
        va, vg1, vg2 = same_shape(ua, ug1, ug2)
        if self.topology == TOPOLOGY_TRIODE:
            return np.zeros(va.shape, dtype=float)
        _, ig2_a = _derk_ia_ig2(va, vg1, vg2, self.reefman)
        return np.asarray(ig2_a, dtype=float) * MA_PER_A

    def params_dict(self) -> Dict[str, object]:
        """Return Reefman parameters as a plain dict."""
        p = self.reefman
        names = _CORE_NAMES
        if p.type in REEFMAN_BEAM:
            names += _BEAM_NAMES
        if p.mu_b is not None:
            names += _VARIABLE_MU_NAMES
        return {name: getattr(p, name) for name in names}

    def generate_scan(self, grid: ScanGrid) -> List[Dict]:
        """Generate measurement points matching LM19 scan format."""
        return scan_of(self, grid)


# ---------------------------------------------------------------------------
# Loader (reference mode)
# ---------------------------------------------------------------------------

def load_reefman_model(tube_name: str) -> Optional[ReefmanModel]:
    """Load a Reefman model from tube_params.json by name or alias.

    Returns ReefmanModel or None if tube has no Reefman parameters.
    """
    ref = lookup_tube(tube_name)
    if ref is None or ref.reefman is None:
        return None
    return ReefmanModel(
        name=ref.name,
        topology=ref.topology,
        reefman=ref.reefman,
    )


def _list_reefman_tubes() -> List[str]:
    """List tubes that have Reefman parameters."""
    return tubes_with_a_set_of(MODEL_TYPE_REEFMAN)


# ---------------------------------------------------------------------------
# Fitter
# ---------------------------------------------------------------------------

# How much the errors of the screen current count beside those of the anode.
# (The errors themselves: their squares it weighs by 0.09. The other models
# weigh the squares, ``tube_model_base.errors_of_both_currents``.)
_IG2_ERROR_SHARE = 0.3
# A screen current of which no reading passes this, mA, was not read at all.
_IG2_READ_MA = 0.1
# Fewer levels of the screen than these share the current out between the
# electrodes by little.
_UG2_LEVELS_WANTED = 3

# The numbers of a fit, [mu, ex, kg1, kg2, kp, kvb, A, als, be], and the bounds
# they keep to. Phase 1 finds those of the cathode, phase 2 those the current
# is shared out by, each from the best of several starts; phase 3 all of them.
_BOUNDS_LO = [3.0, 0.8, 10.0, 10.0, 5.0, 0.0, 0.0, 0.001, 0.0001]
_BOUNDS_HI = [500.0, 2.5, 100000.0, 100000.0, 2000.0, 50000.0, 0.5, 30.0, 5.0]
# ... and those the whole family of curves hangs on (``stopped_by_a_range``).
_OF_THE_FAMILY = {0: "µ", 1: "Ex", 2: "Kg1", 3: "Kg2"}
_CATHODE_INDEX = (0, 1, 2, 4, 5)            # mu, ex, kg1, kp, kvb
_SPLIT_INDEX = (3, 6, 7, 8)                 # kg2, A, als, be
_KP_STARTS = (30.0, 80.0, 150.0, 300.0, 600.0)
_ALS_STARTS = (1.0, 3.0, 7.0, 15.0)


def screen_needed() -> ModelFitError:
    """The refusal of a tube without a screen of its own (a triode, a pentode
    with its screen on the anode): the model shares the cathode current out
    between the anode and the screen by voltages that are two."""
    return ModelFitError(
        MODEL_ERR_NEEDS_A_SCREEN,
        "Reefman models require pentode data (independent Ug2)")


def fit_reefman(points: List[Dict], topology: str) -> ModelFitResult:
    """Fit Reefman (Derk/DerkE) model to measured data.

    Tries both Derk (D) and DerkE (DE) splitting, returns the better fit.
    Uses 2-phase fitting: cathode current first, then splitting.

    Args:
        points: measurement dicts with ua, ug1, ug2, ia, ig2 keys.
        topology: "triode", "pentode", or "triode_connected".

    Returns:
        ModelFitResult with fitted ReefmanModel.

    Raises:
        ModelFitError: not enough valid data points, a tube without a screen
            of its own, a fit no start of which came to anything.
    """
    if topology in (TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED):
        raise screen_needed()

    data = extract_arrays(
        points, topology=TOPOLOGY_PENTODE, ia_thr_mA=0.1, min_count=10,
    )
    va, vg1, vg2 = data.ua, data.ug1, data.ug2
    # (the fit is made in milliamperes)
    ia_meas = data.ia * MA_PER_A
    ig2_meas = (np.zeros_like(data.ia) if data.ig2 is None else data.ig2) * MA_PER_A
    has_ig2 = bool(np.any(ig2_meas > _IG2_READ_MA))

    fit_warnings: List[Dict] = []
    ug2_levels = len(set(np.round(vg2, 0)))
    if ug2_levels < _UG2_LEVELS_WANTED:
        log.warning(
            "Reefman: only %d Ug2 levels (recommend >= 3). "
            "Current splitting may be inaccurate.", ug2_levels,
        )
        fit_warnings.append({"code": MODEL_WARN_REEFMAN_FEW_UG2, "n": ug2_levels})

    # Both ways of sharing the current out, and the nearer of the two
    fits: List[Tuple[float, ReefmanParams, bool]] = []
    for variant in (REEFMAN_BTETRODE_D, REEFMAN_BTETRODE_DE):
        try:
            params, rms_ia, converged = _fit_variant(
                va, vg1, vg2, ia_meas, ig2_meas, has_ig2, variant)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            # _fit_variant raises RuntimeError if all retry starts in
            # phase1/2 failed (no scipy convergence on this variant).
            # Other ValueError/LinAlgError come from numpy on bad data.
            # Programming errors (AttributeError, TypeError, NameError)
            # propagate so a refactor regression isn't masked into
            # "Reefman fitting failed for both D and DE variants" below.
            log.warning(
                "reefman variant=%s fit failed: %s: %s",
                variant, type(e).__name__, e,
            )
            continue
        if rms_ia < np.inf:
            fits.append((rms_ia, _params_to_reefman(params, variant), converged))
    if not fits:
        raise ModelFitError(
            MODEL_ERR_NOT_FITTED,
            "Reefman fitting failed for both D and DE variants")
    _rms, rp, converged = min(fits, key=lambda fit: fit[0])
    fit_warnings.extend(stopped_by_a_range(
        (rp.mu, rp.ex, rp.kg1, rp.kg2), (_BOUNDS_LO, _BOUNDS_HI), _OF_THE_FAMILY))

    ia_pred, ig2_pred = _derk_ia_ig2(va, vg1, vg2, rp)
    return build_fit_result(
        warnings=fit_warnings,
        model_type=MODEL_TYPE_REEFMAN,
        topology=TOPOLOGY_PENTODE,
        model=ReefmanModel(name="fit", topology=TOPOLOGY_PENTODE, reefman=rp),
        ua=va,
        ug1=vg1,
        ia_pred_A=ia_pred,
        ia_meas_A=ia_meas / MA_PER_A,
        n_points=data.n_points,
        ig2_pred_A=ig2_pred if has_ig2 else None,
        ig2_meas_A=(ig2_meas / MA_PER_A) if has_ig2 else None,
        converged=converged,
    )


def _from_the_best_start(
    phase: str, residual: Callable[[np.ndarray], np.ndarray],
    starts: Dict[str, List[float]], index: Tuple[int, ...],
) -> Optional[np.ndarray]:
    """The lowest of what the searches come to from each of the ``starts`` (by
    what the log calls them), within the bounds of the numbers ``index`` names;
    ``None`` — every one of them failed. One that fails or does not converge
    is no loss: the others go on."""
    bounds = ([_BOUNDS_LO[i] for i in index], [_BOUNDS_HI[i] for i in index])
    best: Optional["OptimizeResult"] = None
    for name, x0 in starts.items():
        try:
            res = least_squares(residual, x0, bounds=bounds, method="trf", max_nfev=5000)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
            log.warning("reefman %s start %s failed: %s: %s",
                        phase, name, type(e).__name__, e)
            continue
        if not res.success:
            log.debug("reefman %s start %s did not converge "
                      "(status=%s, cost=%.4g)", phase, name, res.status, res.cost)
        if res.cost < (np.inf if best is None else best.cost):
            best = res
    return None if best is None else best.x


def _fit_variant(
    va: np.ndarray, vg1: np.ndarray, vg2: np.ndarray,
    ia_meas: np.ndarray, ig2_meas: np.ndarray, has_ig2: bool,
    variant: str,
) -> Tuple[np.ndarray, float, bool]:
    """Fit one variant (a beam tetrode, ``REEFMAN_BEAM``) to currents in mA.

    Returns ``(params_array, rms_ia_mA, all_converged)``. ``all_converged``
    is False iff the final phase-3 combined fit hit max_nfev. Phase 1/2
    retry-loops are aggregated separately (their per-start divergence is
    expected — the loop picks the lowest-cost start), so they do NOT
    affect this flag.
    """
    def errors(numbers: np.ndarray) -> np.ndarray:
        """What phases 2 and 3 make small, mA."""
        ia, ig2 = _derk_ia_ig2(va, vg1, vg2, _params_to_reefman(numbers, variant))
        of_anode = ia * MA_PER_A - ia_meas
        if not has_ig2:
            return of_anode
        return np.concatenate(
            [of_anode, _IG2_ERROR_SHARE * (ig2 * MA_PER_A - ig2_meas)])

    # Phase 1: total current ≈ Ip * (1/Kg1) (rough: ignoring splitting details)
    i_total = ia_meas / MA_PER_A
    if has_ig2:
        i_total = i_total + ig2_meas / MA_PER_A

    def cathode_errors(x: np.ndarray) -> np.ndarray:
        mu, ex, kg1, kp, kvb = x
        return (_koren_cathode(vg2, vg1, mu, ex, kp, kvb) / kg1 - i_total) * MA_PER_A

    cathode = _from_the_best_start(
        "phase1 (cathode)", cathode_errors,
        {f"kp={kp:.0f}": [20.0, 1.3, 200.0, kp, 1000.0] for kp in _KP_STARTS},
        _CATHODE_INDEX)
    if cathode is None:
        raise RuntimeError("Phase 1 (cathode) failed")

    # Phase 2: what the current is shared out by
    numbers = np.empty(len(_BOUNDS_LO))
    numbers[list(_CATHODE_INDEX)] = cathode

    def split_errors(x: np.ndarray) -> np.ndarray:
        whole = numbers.copy()
        whole[list(_SPLIT_INDEX)] = x
        return errors(whole)

    split = _from_the_best_start(
        "phase2 (split)", split_errors,
        {f"als={als:.1f}": [2000.0, 0.001, als, 0.1] for als in _ALS_STARTS},
        _SPLIT_INDEX)
    if split is None:
        raise RuntimeError("Phase 2 (splitting) failed")
    numbers[list(_SPLIT_INDEX)] = split

    # Phase 3: combined optimization (all 9 params)
    res = least_squares(errors, numbers, bounds=(_BOUNDS_LO, _BOUNDS_HI),
                        method="trf", max_nfev=10000)
    check_fit_convergence(res, "reefman phase3 (combined)", log,
                          n_points=len(va), variant=variant)
    rms_ia = float(np.sqrt(np.mean(errors(res.x)[:len(va)] ** 2)))
    return res.x, rms_ia, bool(res.success)


def _params_to_reefman(x: Sequence[float], model_type: str) -> ReefmanParams:
    """The nine numbers of a fit (``_BOUNDS_LO``) as a parameter set."""
    mu, ex, kg1, kg2, kp, kvb, A_val, als, be = (float(value) for value in x)
    return ReefmanParams(
        type=model_type,
        mu=mu, ex=ex, kg1=kg1, kg2=kg2, kp=kp, kvb=kvb,
        als=als, be=be, A=A_val,
    )


# ---------------------------------------------------------------------------
# Register in MODEL_REGISTRY
# ---------------------------------------------------------------------------

register_model(
    model_type=MODEL_TYPE_REEFMAN,
    label="Reefman (Derk/DerkE)",
    loader=load_reefman_model,
    fitter=fit_reefman,
    list_tubes=_list_reefman_tubes,
)
