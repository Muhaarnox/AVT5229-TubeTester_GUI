"""Dempwolf Extended v2 vacuum tube model.

Unified model covering triodes, pentodes, beam tetrodes, and variable-mu
pentodes.  Based on Dempwolf & Zoelzer (DAFx-11, 2011) with pentode/beam
tetrode extensions and v2 improvements (fg2, Durchgriff, Vco).

See docs/DEMPWOLF_EXTENDED_MODEL.md for full derivation and equations.

No Qt dependencies.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from lm19.tube_params import DempwolfParams, lookup_tube, tubes_with_a_set_of
from lm19.tube_model_base import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_WARN_DEMPWOLF_BELOW_KNEE,
    MODEL_WARN_DEMPWOLF_GRID_DEFAULTS,
    MODEL_WARN_DEMPWOLF_PHASE2_TRIODE_FORM,
    ConvergenceTracker,
    ExtractedFitData,
    ModelFitResult,
    ScanGrid,
    Volts,
    build_fit_result,
    errors_of_both_currents,
    extract_arrays,
    register_model,
    same_shape,
    scan_of,
    stopped_by_a_range,
)
from lm19.constants import (
    SCREEN_ON_ANODE_TOLERANCE_V,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    MA_PER_A,
    EXP_ARGUMENT_MAX,
)

if TYPE_CHECKING:
    from scipy.optimize import OptimizeResult

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Numerical constants
# ---------------------------------------------------------------------------
_V_MIN = 0.01          # minimum voltage to prevent division by zero
_KVB_MIN = 0.1         # minimum Kvb_eff to prevent arctan(inf)
_TWO_OVER_PI = 2.0 / np.pi

# Default Kvb_t (variable-mu knee softness, V²) used when grid-current
# fitting does NOT include this parameter (``fit_kvb_t=False``) and as
# initial guess when it does. Phase 2 bounds are 10–5000 V²; 300 V²
# (~17 V knee) is the typical mid-range value across small-signal and
# power tubes. Used in Phase 1 triode residual (where Kvb_t is held
# constant — Phase 1 only seeds mu/G/gamma/C) and as the placeholder
# returned when no grid-current data is available.
_KVB_T_DEFAULT_V2 = 300.0

# ── kink (negative-resistance) detection ──
# Points are bucketed per curve by BOTH Ug1 (0.1 V) and Ug2 (1 V): grouped by
# Ug1 alone, the Ug2 levels of a multi-Ug2 scan interleave and their steps read
# as dips — every real LM19 pentode scan is then taken for a beam tetrode, and
# phase 5 fits it a fictional secondary emission (true-pentode EL84 scans get
# σ ≈ 0.13–0.23). (Trade-off: a curve whose setpoint sits on a
# bucket edge can split — fine for clean LM19 setpoints.) The kink metric is
# the cumulative DRAWDOWN (running peak minus current Ia along ascending Ua),
# not the per-step diff: a dynatron valley descends monotonically across many
# Ua steps (its depth is split between steps at fine scan resolution), while
# noise jitters point-to-point and recovers immediately. Measured populations
# across the benchmark datasets: true-pentode scan/trace artifacts reach 2.6%
# of curve max (EL84 ER_L2), real dynatron valleys are ≥16% (6P1P real scan,
# 6L6-class synthetics ~24%); 5% separates them with wide margin on both
# sides. The absolute floor keeps tiny-current curves (fractions of a mA at
# deep bias) from tripping on µA-level noise.
_KINK_UG1_GROUP_ROUND = 1        # decimals for grouping points by Ug1 level
_KINK_UG2_GROUP_ROUND = 0        # decimals for grouping points by Ug2 level
_KINK_DRAWDOWN_REL = 0.05        # drawdown as a fraction of the curve max Ia
_KINK_DRAWDOWN_MIN_A = 0.1e-3    # absolute drawdown floor (A)

# Phases 1-2 on Ia-only data keep points above ~this fraction of the median
# screen voltage: below the knee Ia = Ik·α with α < 1, which poisons a
# cathode fit whose target is Ia alone (with Ig2 data the target Ik = Ia+Ig2
# is knee-independent and no masking is needed).
_KNEE_SAFE_FACTOR = 0.9

# Decimals for counting distinct Ug1 levels in the phase-2 grid region — kept
# separate from the kink grouping so retuning one policy never silently shifts
# the other. NOTE: np.round buckets to 0.1 V, so two genuine levels <0.05 V
# apart can collapse to one (→ triode-form fallback); fine for real setpoints.
_PHASE2_UG1_GROUP_ROUND = 1

# ── phase 1 ──
# [mu, G, gamma, C]. A triode is searched for in the bounds of its kind, told
# by the mu its readings show: low-mu power triodes (6S19P, 6C33C: mu 2-8,
# high G, low C), medium-mu ones (12AU7, 6SN7: 15-25), high-mu ones (12AX7:
# 50-100).
_CATHODE_START_OF_A_PENTODE = (12.0, 3e-3, 1.35, 48.0)
_CATHODE_BOUNDS_OF_A_PENTODE = ([2.0, 1e-5, 0.8, 1.0], [500.0, 1e-1, 2.5, 500.0])
_CATHODE_BOUNDS_OF_A_TRIODE = (
    (8.0, ([1.5, 1e-5, 0.8, 0.05], [15.0, 0.5, 2.5, 10.0])),
    (30.0, ([2.0, 1e-5, 0.8, 0.1], [100.0, 0.1, 2.5, 20.0])),
    (math.inf, ([2.0, 1e-5, 0.8, 0.5], [500.0, 0.1, 2.5, 50.0])))

# ── phase 3 ──
# [Kvb, Kvb1, fg2, A, Kn]
_KNEE_BOUNDS = ([1.0, 0.0, 0.0, 0.0, 0.7], [200.0, 5.0, 0.30, 0.001, 2.0])

# Of the numbers of a tube, in the order of all the bounds here, those the whole
# family of curves hangs on (``stopped_by_a_range``).
_OF_THE_FAMILY = {0: "µ", 1: "G", 2: "γ"}

# ── triode joint-refine bounds ──
# Union of the phase-1 adaptive bounds (all mu branches) and the phase-2
# grid/Kvb_t bounds: the joint pass must be able to hold any seed the earlier
# phases can produce. Order: [mu, G, gamma, C, Gg, xi, Cg, Kvb_t, Kw].
# Kw times mu is the width of the bend as a share of the drive the anode
# gives: 0.05-0.3 on measured tubes, 1 would be a bend as wide as the drive.
_TRIODE_REFINE_LO = [1.5, 1e-5, 0.8, 0.05, 1e-6, 0.8, 1.0, 10.0, 0.0]
_TRIODE_REFINE_HI = [500.0, 0.5, 2.5, 50.0, 1e-2, 2.5, 50.0, 5000.0, 1.0]
# Log-spread Kvb_t multi-starts (V²) spanning the Region-A bound range —
# C and Kvb_t are correlated in the low-current region, and a single start
# can settle in a local minimum (observed: true 1200 → fitted 16).
_TRIODE_REFINE_KVBT_STARTS = (30.0, 300.0, 3000.0)
# Where the bend that widens starts from: Kw * mu in the middle of what
# measured tubes show.
_TRIODE_REFINE_KW_MU_START = 0.15

# ── pentode / beam-tetrode fit bounds (docs §10.6 / §14.7) ──
# One set for phase 4 AND the beam joint refine: given fg2 up to 0.5 and A up
# to 0.01, the second leaves what the first kept to — A·Va at 500 V scales the
# emission 6×, far past the perturbative Durchgriff regime documented in §14.2.
# Order: [mu, G, gamma, C, Gg, xi, Cg, Kvb, Kvb1, fg2, A, Kn]
_PENTODE_BOUNDS_LO = [2.0, 1e-5, 0.8, 1.0, 1e-6, 0.8, 1.0,
                      0.5, 0.0, 0.0, 0.0, 0.7]
_PENTODE_BOUNDS_HI = [500.0, 1e-1, 2.5, 2000.0, 1e-1, 2.5, 50.0,
                      200.0, 5.0, 0.30, 0.001, 2.0]
# Secondary emission bounds (docs §10.6 σ/Ks + §14.7 λ/ν/w), shared by
# phase 5 and the beam joint refine. Order: [sigma, Ks, lam, nu, w]
# ν upper bound is 12, not the §14.7 "typical 1–4" ceiling of 6: the real
# 6P1P scan fits ν = 7.8 (kink shift vs Ug1), and clamping ν collapses the
# whole secondary-emission fit to σ ≈ 0 (kink lost, rms 0.69 → 1.05 mA).
_SEC_EMISSION_BOUNDS_LO = [0.0, 0.1, 0.5, 0.5, -50.0]
_SEC_EMISSION_BOUNDS_HI = [10.0, 20.0, 25.0, 12.0, 50.0]
# σ floor for the beam joint refine — it only runs after phase 5 classified
# the tube as a beam tetrode (σ > 0.01), and must not drift back to σ ≈ 0.
_JOINT_SIGMA_MIN = 0.01
# Phase-5 multi-starts: λ per §14.6 (≈1 beam tetrode, ≈15 pentode-like
# screening), ν spread across the space-charge range (real 6P1P fits ν≈8).
_PHASE5_LAM_STARTS = (1.0, 15.0)
_PHASE5_NU_STARTS = (1.0, 4.0, 8.0)

# Grid-current defaults [Gg (A), ξ, Cg] — phase-2 x0 AND the fallback when
# the data has no grid region (docs §10.2); every later pass (the triode
# joint refine, pentode phase 4, the beam joint refine) freezes the grid
# params at exactly these values in that case.
_GRID_CURRENT_DEFAULTS = (6e-4, 1.3, 10.0)
# The grid region of a scan: readings above this grid voltage, at least
# this many of them — and one of them, at the least, at a positive grid.
# Up to zero volts a grid takes microamps, and the anode current, which is
# all that was measured, says nothing of them. Where the data do not set the
# grid-current parameters they turn, left free, into a knob that shapes the
# anode current near the top level (two milliamps of "grid current" at zero
# volts, which an exported sub-circuit does not have) and, past it, into a
# grid current that swallows the whole anode current: of 110 triodes whose
# scans end at zero 15 drew none at +2 V.
_GRID_REGION_UG1_V = -1.0
_GRID_REGION_MIN_POINTS = 3
_POSITIVE_GRID_V = 0.25
# Where Gg, ξ, Cg stand in the parameter vectors of every joint pass (the
# triode refinement, phase 4, the beam joint refine).
_GRID_CURRENT_INDEX = (4, 5, 6)
# Where the two of a triode alone stand in the vector of its refinement.
_TRIODE_KVBT_INDEX, _TRIODE_KW_INDEX = 7, 8


def _grid_region(ug1: np.ndarray) -> np.ndarray:
    """Readings of the grid region (see ``_GRID_REGION_UG1_V``)."""
    return ug1 > _GRID_REGION_UG1_V


def _has_grid_region(ug1: np.ndarray) -> bool:
    """Whether the data can set the grid-current parameters at all."""
    return (int(np.sum(_grid_region(ug1))) >= _GRID_REGION_MIN_POINTS
            and bool(np.any(ug1 > _POSITIVE_GRID_V)))


# ---------------------------------------------------------------------------
# The equations — §14.5. Written once: for one point, for an array of them and
# for the fits
# ---------------------------------------------------------------------------

def _at_least(value: Volts, lowest: float) -> Volts:
    """``value``, held from below. (Over a single number numpy takes ten times
    as long as Python does, and a plot asks for its points one by one.)"""
    if isinstance(value, np.ndarray):
        return np.maximum(value, lowest)
    return max(value, lowest)


def _within_exp(arg: Volts) -> Volts:
    """The argument held to what ``exp`` takes without an overflow."""
    if isinstance(arg, np.ndarray):
        return np.minimum(np.maximum(arg, -EXP_ARGUMENT_MAX), EXP_ARGUMENT_MAX)
    return min(max(arg, -EXP_ARGUMENT_MAX), EXP_ARGUMENT_MAX)


def _softplus(arg: Volts, scale: Volts) -> Volts:
    """Compute ln(1 + exp(arg)) / scale with overflow protection."""
    return np.log1p(np.exp(_within_exp(arg))) / scale


def _region_a(vgk: Volts, vpk: Volts, kvb_t: float) -> Volts:
    """What the grid of a triode is worth to its cathode: less and less as the
    anode comes down to the volts of Region A."""
    return vgk * vpk / np.sqrt(kvb_t + vpk * vpk)


def _sharpness_of_a_triode(vpk: Volts, p: DempwolfParams) -> Volts:
    """How sharp the cut-off of a triode bends at this anode voltage, 1/V:
    the inverse of the width ``1/C + Kw * Vpk``.

    With one width everywhere (``Kw`` 0, the published equation) the current
    depends on ``Vpk/mu + Vgk`` alone, so the tube has one mu over the whole
    field — and the second harmonic of a stage with a load well above the
    anode resistance is nothing but the change of mu along its line. A tube
    does not cut off so: the higher its anode stands, the longer the tail.
    Fitted without it, the triodes of the measured sets read a second
    harmonic two to five times too low, whatever the weight of the points.
    The pentode half of the model has this built in (its bend is normalized
    by the screen voltage).
    """
    return p.C / (1.0 + p.C * p.Kw * vpk)


def _cathode_current(
    v_accel: Volts, v_grid_eff: Volts,
    mu: float, G: float, gamma: float, C: Volts,
    *, normalized: bool = False,
) -> Volts:
    """Cathode emission current of one section (A): ``G · sp^gamma``.

    If normalized=True (a pentode, ``v_accel`` is its screen), the Koren-style
    form normalized by the screen voltage:
      sp = (v_accel / C) · log(1 + exp(C · (1/µ + v_grid_eff / v_accel)))
    Otherwise (a triode, ``v_accel`` is its anode), the original Dempwolf form:
      sp = log(1 + exp(C · (v_accel/µ + v_grid_eff))) / C
    A screen without a voltage leaves nothing to normalize by: the second one.
    """
    if not normalized:
        sp = _softplus(C * (v_accel / mu + v_grid_eff), C)
    else:
        sp = (v_accel / C) * np.log1p(np.exp(
            _within_exp(C * (1.0 / mu + v_grid_eff / v_accel))))
        no_voltage = v_accel <= _V_MIN
        if no_voltage.any() if isinstance(no_voltage, np.ndarray) else no_voltage:
            sp = np.where(
                no_voltage, _softplus(C * (v_accel / mu + v_grid_eff), C), sp)
    return G * _at_least(sp, 0.0) ** gamma


def _emission(v_accel: Volts, v_grid_eff: Volts, C: Volts, p: DempwolfParams,
              *, normalized: bool) -> Volts:
    """... of the whole cathode: of a variable-mu tube two sections blended."""
    ik = _cathode_current(v_accel, v_grid_eff, p.mu, p.G, p.gamma, C,
                          normalized=normalized)
    if p.mu_b is None or p.gamma_b is None or p.svar <= 0:
        return ik
    ik_b = _cathode_current(v_accel, v_grid_eff, p.mu_b, p.G, p.gamma_b, C,
                            normalized=normalized)
    return (1.0 - p.svar) * ik + p.svar * ik_b


def _grid_current(vgk: Volts, Gg: float, xi: float, Cg: float) -> Volts:
    """Grid current (A) — smooth softplus model."""
    return Gg * _at_least(_softplus(Cg * vgk, Cg), 0.0) ** xi


def _currents(
    vpk: Volts, vgk: Volts, vg2k: Optional[Volts], p: DempwolfParams,
) -> Tuple[Volts, Optional[Volts], Volts]:
    """``(Ia, Ig2, Ig)`` in amperes. ``vg2k`` None — a triode: it has no Ig2."""
    vpk = _at_least(vpk, _V_MIN)
    igk = _grid_current(vgk, p.Gg, p.xi, p.Cg)
    if vg2k is None:
        ik = _emission(vpk, _region_a(vgk, vpk, p.Kvb_t),
                       _sharpness_of_a_triode(vpk, p), p, normalized=False)
        return _at_least(ik - igk, 0.0), None, igk

    vg2k = _at_least(vg2k, _V_MIN)
    ik = _emission(vg2k, vgk, p.C, p, normalized=True)
    if p.A > 0:                 # Durchgriff (v2)
        ik = ik * (1.0 + p.A * vpk)
    i_through = _at_least(ik - igk, 0.0)

    # what passes the grid, shared out between the anode and the screen
    v_eff = _at_least(vg2k / p.mu + vgk, 0.0)
    kvb_eff = _at_least(p.Kvb + p.Kvb1 * v_eff, _KVB_MIN)
    alpha = (1.0 - p.fg2) * _TWO_OVER_PI * np.arctan((vpk / kvb_eff) ** p.Kn)
    ipk = i_through * alpha
    ig2k = i_through * (1.0 - alpha)
    if p.sigma > 0:
        # Secondary emission (beam tetrodes): it leaves the anode and lands
        # on the screen — same amount, opposite sign.
        vco = _at_least(vg2k / p.lam - p.nu * vgk - p.w, _V_MIN)
        x = _at_least(1.0 - vpk / vco, 0.0)
        i_sec = p.sigma * i_through * (vpk / vg2k) * x * np.exp(-p.Ks * x)
        i_sec = i_sec * (vg2k > _V_MIN)     # (none lands on a screen at zero)
        ipk = ipk - i_sec
        ig2k = ig2k + i_sec
    return ipk, ig2k, igk


def dempwolf_v2(
    vpk: float,
    vgk: float,
    vg2k: Optional[float] = None,
    *,
    p: DempwolfParams,
) -> Tuple[float, Optional[float], float]:
    """Compute currents using Dempwolf Extended v2 model.

    Args:
        vpk:  plate-to-cathode voltage (V).
        vgk:  grid-to-cathode voltage (V, negative for normal operation).
        vg2k: screen-to-cathode voltage (V).  None → triode mode.
        p:    model parameters (DempwolfParams).

    Returns:
        (ipk, ig2k, igk) — currents in **amperes**.
        ig2k is None for triodes.
    """
    ipk, ig2k, igk = _currents(vpk, vgk, vg2k, p)
    return float(ipk), None if ig2k is None else float(ig2k), float(igk)


def dempwolf_v2_ia_vec(
    vpk: np.ndarray,
    vgk: np.ndarray,
    vg2k: Optional[np.ndarray],
    *,
    p: DempwolfParams,
) -> np.ndarray:
    """Ia (A) at each of the points: element for element that of
    :func:`dempwolf_v2`. The hot path of the optimizer (``ia_array``)."""
    return _currents(vpk, vgk, vg2k, p)[0]


def dempwolf_v2_ig2_vec(
    vpk: np.ndarray,
    vgk: np.ndarray,
    vg2k: Optional[np.ndarray],
    *,
    p: DempwolfParams,
) -> np.ndarray:
    """... Ig2 (A). Zero for triodes (``vg2k`` None)."""
    if vg2k is None:
        return np.zeros(np.shape(vpk), dtype=float)
    return _currents(vpk, vgk, vg2k, p)[1]


# ---------------------------------------------------------------------------
# DempwolfModel — satisfies TubeModelProtocol
# ---------------------------------------------------------------------------

# The parameters a model tells of itself (``params_dict``), by what has them.
_CORE_NAMES = ("mu", "G", "gamma", "C", "Gg", "xi", "Cg")
_TRIODE_NAMES = ("Kvb_t", "Kw")
_PENTODE_NAMES = ("Kvb", "Kvb1", "Kn", "fg2", "A")
_SEC_EMISSION_NAMES = ("sigma", "Ks", "lam", "nu", "w")
_VARIABLE_MU_NAMES = ("mu_b", "gamma_b", "svar")


@dataclass
class DempwolfModel:
    """Simulated tube with Dempwolf Extended v2 parameters.

    Satisfies TubeModelProtocol.  Drop-in replacement for TubeModel (Koren).
    """
    name: str
    topology: str
    dempwolf: DempwolfParams
    uh: float = 6.3
    ih: float = 0.3
    pa_max: float = 12.5
    model_type: str = MODEL_TYPE_DEMPWOLF
    # what is wrong with the fit it came of (``tube_model_base.fit_warnings_of``)
    fit_warnings: Tuple[Dict, ...] = field(default=(), repr=False, compare=False)

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        """Compute Ia (mA) at a single operating point."""
        vg2k = None if self.topology == TOPOLOGY_TRIODE else ug2
        return dempwolf_v2(ua, ug1, vg2k, p=self.dempwolf)[0] * MA_PER_A

    def ia_array(self, ua: Volts, ug1: Volts, ug2: Volts = 0.0) -> np.ndarray:
        """Vectorized Ia (mA) over broadcastable arrays — element-wise
        mirror of scalar ``ia()`` (optimizer hot path)."""
        ua_a, ug1_a, ug2_a = same_shape(ua, ug1, ug2)
        vg2k = None if self.topology == TOPOLOGY_TRIODE else ug2_a
        return dempwolf_v2_ia_vec(ua_a, ug1_a, vg2k, p=self.dempwolf) * MA_PER_A

    def ig2(self, ua: float, ug1: float, ug2: float) -> float:
        """Compute Ig2 (mA).  Returns 0 for triodes."""
        if self.topology == TOPOLOGY_TRIODE:
            return 0.0
        return dempwolf_v2(ua, ug1, ug2, p=self.dempwolf)[1] * MA_PER_A

    def ig2_array(self, ua: Volts, ug1: Volts, ug2: Volts = 0.0) -> np.ndarray:
        """Vectorized Ig2 (mA) over broadcastable arrays — element-wise
        mirror of scalar ``ig2()``. Zero for triodes."""
        ua_a, ug1_a, ug2_a = same_shape(ua, ug1, ug2)
        vg2k = None if self.topology == TOPOLOGY_TRIODE else ug2_a
        return dempwolf_v2_ig2_vec(ua_a, ug1_a, vg2k, p=self.dempwolf) * MA_PER_A

    def params_dict(self) -> Dict[str, float]:
        """Return Dempwolf parameters as a plain dict."""
        p = self.dempwolf
        names = _CORE_NAMES
        if self.topology == TOPOLOGY_TRIODE:
            names += _TRIODE_NAMES
        else:
            names += _PENTODE_NAMES + (_SEC_EMISSION_NAMES if p.sigma > 0 else ())
        if p.mu_b is not None:
            names += _VARIABLE_MU_NAMES
        return {name: getattr(p, name) for name in names}

    def generate_scan(self, grid: ScanGrid) -> List[Dict]:
        """Generate measurement points matching LM19 scan format."""
        return scan_of(self, grid)


# ---------------------------------------------------------------------------
# Loader and registry
# ---------------------------------------------------------------------------

def load_dempwolf_model(tube_name: str) -> Optional[DempwolfModel]:
    """Load a Dempwolf model from tube_params.json by name or alias.

    Returns DempwolfModel or None if tube has no Dempwolf parameters.
    """
    ref = lookup_tube(tube_name)
    if ref is None or ref.dempwolf is None:
        return None
    return DempwolfModel(
        name=ref.name,
        topology=ref.topology,
        dempwolf=ref.dempwolf,
    )


def _list_dempwolf_tubes() -> List[str]:
    """List tubes that have Dempwolf parameters."""
    return tubes_with_a_set_of(MODEL_TYPE_DEMPWOLF)


def fit_dempwolf(points: List[Dict], topology: str) -> ModelFitResult:
    """Fit Dempwolf Extended v2 model to measured data.

    Uses phased fitting strategy (§10 + §14.6):
      Phase 1: cathode emission (µ, G, γ, C)
      Phase 2: grid current (Gg, ξ, Cg)  [if data available]
      Phase 3: pentode knee (Kvb, Kvb1, fg2, A)  [pentode only]
      Phase 4: full refinement (all params simultaneously)
      Phase 5: secondary emission (σ, Ks, λ, ν, w)  [beam tetrodes]

    Args:
        points: measurement dicts with ua, ug1, ug2, ia, ig2 keys.
                Ia/Ig2 in mA.
        topology: "triode", "pentode", or "triode_connected".

    Returns:
        ModelFitResult with fitted DempwolfModel.
    """
    if topology == TOPOLOGY_TRIODE:
        return _fit_triode(points)
    # pentode AND triode_connected use pentode path
    # (Kp-normalized softplus adapts to variable Vg2)
    return _fit_pentode(points, topology)


# ---------------------------------------------------------------------------
# What the phases of a fit share
# ---------------------------------------------------------------------------

_Bounds = Tuple[Sequence[float], Sequence[float]]


def _search(
    tracker: ConvergenceTracker, phase_name: str,
    residual: Callable[[np.ndarray], np.ndarray], x0: Sequence[float],
    bounds: _Bounds, max_nfev: int, **told: object,
) -> "OptimizeResult":
    """A least-squares search from ``x0``; one that ends before it comes to a
    minimum is told of (``told`` — with what) and counted by the tracker."""
    result = least_squares(
        residual, x0, bounds=bounds, method="trf", max_nfev=max_nfev)
    tracker.check(result, phase_name, log, **told)
    return result


def _free_indices(n_params: int, fit_grid: bool) -> List[int]:
    """Indices of a parameter vector a joint pass may move: all of them,
    or all but the grid-current ones when the data has no grid region."""
    return [i for i in range(n_params)
            if fit_grid or i not in _GRID_CURRENT_INDEX]


def _with_moved(numbers: np.ndarray, free: List[int],
                moved: np.ndarray) -> np.ndarray:
    """The parameter vector with its ``free`` numbers where a pass put them."""
    whole = numbers.copy()
    whole[free] = moved
    return whole


def _triode_params(x: Sequence[float]) -> DempwolfParams:
    """The nine numbers of the triode refinement as a parameter set."""
    mu, G, gamma, C, Gg, xi, Cg, kvb_t, kw = (float(value) for value in x)
    return DempwolfParams(mu=mu, G=G, gamma=gamma, C=C, Gg=Gg, xi=xi, Cg=Cg,
                          Kvb_t=kvb_t, Kw=kw)


def _pentode_params(x: Sequence[float]) -> DempwolfParams:
    """The twelve numbers of a pentode (``_PENTODE_BOUNDS_LO`` has their
    order), and the five of its secondary emission after them, as a parameter
    set. Without those it emits nothing."""
    numbers = [float(value) for value in x]
    mu, G, gamma, C, Gg, xi, Cg, Kvb, Kvb1, fg2, A, Kn = numbers[:12]
    sigma, Ks, lam, nu, w = numbers[12:] or [0.0] * 5
    return DempwolfParams(
        mu=mu, G=G, gamma=gamma, C=C, Gg=Gg, xi=xi, Cg=Cg,
        Kvb=Kvb, Kvb1=Kvb1, Kn=Kn, fg2=fg2, A=A,
        sigma=sigma, Ks=Ks, lam=lam, nu=nu, w=w)


def _pentode_errors(data: ExtractedFitData, p: DempwolfParams) -> np.ndarray:
    """What every pass over a pentode makes small."""
    ia, ig2, _ig = _currents(data.ua, data.ug1, data.ug2, p)
    return errors_of_both_currents(ia, data.ia, ig2, data.ig2)


# ---------------------------------------------------------------------------
# Quick mu estimation (Koren-style, no full fit)
# ---------------------------------------------------------------------------

def _estimate_mu_from_data(ua: np.ndarray, ug1: np.ndarray, ia: np.ndarray) -> float:
    """Estimate amplification factor mu from measurement data.

    Uses the ratio of Ua to Ug1 at the onset of conduction:
    mu ≈ Ua_mid / |Ug1_cutoff|, where Ug1_cutoff is where Ia first
    becomes significant at median Ua.

    Falls back to simple heuristic if data is insufficient.
    """
    ua_med = float(np.median(ua))
    # Find Ug1 cutoff: the most negative Ug1 where Ia > 5% of max
    ia_threshold = float(np.max(ia)) * 0.05
    conducting = ug1[ia > ia_threshold]
    if len(conducting) < 2:
        # Fallback: ratio of ranges
        ug1_range = float(np.max(ug1) - np.min(ug1))
        return max(2.0, ua_med / max(ug1_range, 1.0))
    ug1_cutoff = float(np.min(conducting))
    if abs(ug1_cutoff) < 0.5:
        return 50.0  # very high mu
    mu_est = ua_med / abs(ug1_cutoff)
    return float(np.clip(mu_est, 2.0, 200.0))


# ---------------------------------------------------------------------------
# Phase 1: Triode core — µ, G, γ, C
# ---------------------------------------------------------------------------

def _start_of_a_triode(ua: np.ndarray, ug1: np.ndarray, ia: np.ndarray,
                       ) -> Tuple[List[float], _Bounds]:
    """Where phase 1 of a triode starts, and the bounds it keeps to: by the mu
    its readings show."""
    mu = _estimate_mu_from_data(ua, ug1, ia)
    lo, hi = next(bounds for below_mu, bounds in _CATHODE_BOUNDS_OF_A_TRIODE
                  if mu < below_mu)
    ua_mid = float(np.median(ua))
    g_est = float(np.max(ia)) / max(ua_mid / max(mu, 1.0), 1.0) ** 1.35
    return [mu, float(np.clip(g_est, lo[1], hi[1])), 1.35,
            max(lo[3], min(3.0, hi[3]))], (lo, hi)


def _fit_phase1(data: ExtractedFitData, tracker: ConvergenceTracker, *,
                of_a_pentode: bool = False) -> np.ndarray:
    """Fit cathode emission params (µ, G, γ, C).

    For triode: IK = G · softplus(C · (Vpk/µ + Vgrid_eff))^γ
    For pentode: IK = G · softplus(C · (Vg2k/µ + Vgk))^γ

    Pentode mode fits to total cathode current Ik = Ia + Ig2 where the screen
    was read (no splitting approximation needed), following Reefman's approach.
    Uses only points with VGK < -0.5V where grid current ≈ 0.
    """
    mask = data.ug1 < -0.5
    if np.sum(mask) < 5:
        mask = np.ones(len(data.ug1), dtype=bool)
    ua, ug1 = data.ua[mask], data.ug1[mask]
    ik = (data.ia if data.ig2 is None else data.ia + data.ig2)[mask]

    if of_a_pentode:
        vg2k = np.maximum(data.ug2[mask], _V_MIN)
        x0, bounds = _CATHODE_START_OF_A_PENTODE, _CATHODE_BOUNDS_OF_A_PENTODE

        def residual(x: np.ndarray) -> np.ndarray:
            return _cathode_current(vg2k, ug1, *x, normalized=True) - ik
    else:
        vpk = np.maximum(ua, _V_MIN)
        v_grid_eff = _region_a(ug1, vpk, _KVB_T_DEFAULT_V2)
        x0, bounds = _start_of_a_triode(ua, ug1, ik)

        def residual(x: np.ndarray) -> np.ndarray:
            return _cathode_current(vpk, v_grid_eff, *x) - ik

    return _search(tracker, "dempwolf phase1 (cathode)", residual, x0, bounds,
                   5000, n_points=len(ua)).x


# ---------------------------------------------------------------------------
# Phase 2: Grid current — Gg, ξ, Cg  (+ optionally Kvb_t for triodes)
# ---------------------------------------------------------------------------

def _fit_phase2(
    data: ExtractedFitData, phase1: Sequence[float], tracker: ConvergenceTracker,
    *, of_a_pentode: bool = False, fit_kvb_t: bool = False,
    warnings_out: Optional[List[Dict]] = None,
) -> Tuple[List[float], float]:
    """Fit grid current params using points near/above VGK = 0.

    Mirrors phase 1's cathode-current form: a triode uses the Vpk-normalized
    softplus, a pentode the Vg2k-normalized softplus so the
    large pentode C does not push the argument past ``EXP_ARGUMENT_MAX`` and degenerate
    Ik to a constant. For a pentode the residual targets the total cathode-side
    current Ik − Igk = Ia + Ig2 (matching how phase 1 fits Ik = Ia + Ig2);
    without Ig2 data it falls back to Ia.

    If no grid current data, returns defaults.
    """
    if not _has_grid_region(data.ug1):
        return list(_GRID_CURRENT_DEFAULTS), _KVB_T_DEFAULT_V2

    mask = _grid_region(data.ug1)
    vpk, ug1 = np.maximum(data.ua[mask], _V_MIN), data.ug1[mask]
    target = data.ia[mask]
    # The pentode cathode form only helps when the grid params are determinable
    # (≥2 distinct Ug1 levels in the grid region). With a single level the grid
    # fit is underdetermined and the pentode seed can destabilize phase 4 — keep
    # the triode form there.
    n_grid_levels = len(np.unique(np.round(ug1, _PHASE2_UG1_GROUP_ROUND)))
    normalized = of_a_pentode and n_grid_levels >= 2
    if normalized:
        vg2k = np.maximum(data.ug2[mask], _V_MIN)
        if data.ig2 is not None:
            # Ik − Igk = Ia + Ig2 (anode + screen current)
            target = target + data.ig2[mask]
    elif of_a_pentode:
        log.warning("dempwolf pentode: only %d distinct Ug1 level(s) in the grid "
                    "region (Ug1>-1V) — phase 2 falls back to the triode-form "
                    "cathode (grid fit underdetermined)", n_grid_levels)
        if warnings_out is not None:
            warnings_out.append({"code": MODEL_WARN_DEMPWOLF_PHASE2_TRIODE_FORM,
                                 "n": n_grid_levels})

    def residual(x: np.ndarray) -> np.ndarray:
        if normalized:
            ik = _cathode_current(vg2k, ug1, *phase1, normalized=True)
        else:
            kvb_t = x[3] if fit_kvb_t else _KVB_T_DEFAULT_V2
            ik = _cathode_current(vpk, _region_a(ug1, vpk, kvb_t), *phase1)
        return np.maximum(ik - _grid_current(ug1, *x[:3]), 0.0) - target

    x0 = list(_GRID_CURRENT_DEFAULTS)
    lo, hi = ([1e-6, 0.8, 1.0], [1e-2, 2.5, 50.0])
    if fit_kvb_t:
        x0, lo, hi = [*x0, _KVB_T_DEFAULT_V2], [*lo, 10.0], [*hi, 5000.0]
    x = _search(tracker, "dempwolf phase2 (grid current)", residual, x0, (lo, hi),
                3000, n_points=int(np.sum(mask)), fit_kvb_t=fit_kvb_t).x
    return list(x[:3]), float(x[3]) if fit_kvb_t else _KVB_T_DEFAULT_V2


# ---------------------------------------------------------------------------
# Triode joint refinement — every parameter on the full dataset
# ---------------------------------------------------------------------------

def _fit_triode_refine(
    ua: np.ndarray, ug1: np.ndarray, ia: np.ndarray,
    seed: List[float], tracker: ConvergenceTracker,
    fit_grid: bool = True,
) -> DempwolfParams:
    """Jointly refine the triode parameters on ALL points.

    Phases 1–2 alone leave the triode under-fit: phase 1 freezes Kvb_t at the
    default while fitting the cathode params, and phase 2 fits Kvb_t only on
    the grid-region subset (Ug1 > −1 V) — the wrong region for a Region-A
    parameter that acts at LOW Va (v_grid_eff departs from Vgk when
    Vpk² ≲ Kvb_t). The joint pass refits the shipped model itself (grid
    current subtracted) on the full dataset and is kept only if it improves
    the Ia MSE, so it can never regress a dataset.

    The bend that widens with the anode voltage
    (:func:`_sharpness_of_a_triode`) is fitted with the rest: points of the
    published equation, whose bend has one width, give that equation back.

    ``fit_grid=False`` (no readings at a positive grid) freezes Gg/ξ/Cg at
    the seed values: with igk ≈ 0 everywhere they are unidentifiable and would
    wander to the bounds, exporting fictional grid current into SPICE models.

    Kvb_t is multi-started over a log grid: C (softplus width) and Kvb_t both
    shape the low-current region, and a single start from the phase-2 value
    can settle in a correlated local minimum.
    """
    lo, hi = np.array(_TRIODE_REFINE_LO), np.array(_TRIODE_REFINE_HI)

    def errors(numbers: np.ndarray) -> np.ndarray:
        return dempwolf_v2_ia_vec(ua, ug1, None, p=_triode_params(numbers)) - ia

    def mse(numbers: np.ndarray) -> float:
        return float(np.mean(errors(numbers) ** 2))

    free = _free_indices(len(lo), fit_grid)
    best = np.clip(np.array([*seed, 0.0], dtype=float), lo, hi)
    best_mse = seed_mse = mse(best)

    start = best.copy()
    start[_TRIODE_KW_INDEX] = _TRIODE_REFINE_KW_MU_START / start[0]
    for kvbt0 in sorted({float(start[_TRIODE_KVBT_INDEX])}
                        | set(_TRIODE_REFINE_KVBT_STARTS)):
        x0 = start.copy()
        x0[_TRIODE_KVBT_INDEX] = kvbt0
        result = _search(
            tracker, "dempwolf triode joint refine",
            lambda moved: errors(_with_moved(x0, free, moved)),
            x0[free], (lo[free], hi[free]), 20000,
            n_points=len(ua), kvbt_start=kvbt0, fit_grid=fit_grid)
        found = _with_moved(x0, free, np.asarray(result.x, dtype=float))
        found_mse = mse(found)
        if found_mse < best_mse:
            best, best_mse = found, found_mse

    if best_mse >= seed_mse:
        log.warning("dempwolf triode joint refine did not improve MSE "
                    "(%.4g A^2) — keeping the phase 1-2 seed", seed_mse)
    return _triode_params(best)


# ---------------------------------------------------------------------------
# Phase 3: Pentode knee — Kvb, Kvb1, fg2, A
# ---------------------------------------------------------------------------

def _fit_phase3(data: ExtractedFitData, phase1: Sequence[float],
                phase2: Sequence[float], tracker: ConvergenceTracker) -> np.ndarray:
    """Fit knee parameters from pentode data: ``[Kvb, Kvb1, fg2, A, Kn]``."""
    # fg2 initial estimate from high-Va data
    fg2_est = 0.05
    if data.has_ig2:
        high = data.ua > 2.0 * np.median(data.ug2)
        if np.sum(high) > 3:
            ia, ig2 = data.ia[high], data.ig2[high]
            ratio = ig2 / np.maximum(ia + ig2, 1e-9)
            fg2_est = float(np.clip(np.median(ratio), 0.01, 0.25))

    return _search(
        tracker, "dempwolf phase3 (knee)",
        lambda knee: _pentode_errors(data, _pentode_params([*phase1, *phase2, *knee])),
        [24.0, 0.3, fg2_est, 0.0002, 1.0], _KNEE_BOUNDS, 5000,
        n_points=len(data.ua), has_ig2=data.has_ig2).x


# ---------------------------------------------------------------------------
# Phase 4: Full pentode refinement
# ---------------------------------------------------------------------------

def _fit_phase4(
    data: ExtractedFitData, phase1: Sequence[float], phase2: Sequence[float],
    phase3: Sequence[float], tracker: ConvergenceTracker, fit_grid: bool = True,
) -> np.ndarray:
    """Refine all pentode parameters simultaneously — the grid-current
    ones held at ``phase2`` when ``fit_grid`` is False (no grid region:
    see ``_GRID_REGION_UG1_V``)."""
    lo, hi = np.array(_PENTODE_BOUNDS_LO), np.array(_PENTODE_BOUNDS_HI)
    start = np.clip([*phase1, *phase2, *phase3], lo, hi)
    free = _free_indices(len(start), fit_grid)
    x0, bounds = start[free], (lo[free], hi[free])

    def params(moved: np.ndarray) -> DempwolfParams:
        return _pentode_params(_with_moved(start, free, moved))

    def residual(moved: np.ndarray) -> np.ndarray:
        return _pentode_errors(data, params(moved))

    def ia_mse(moved: np.ndarray) -> float:
        ia = dempwolf_v2_ia_vec(data.ua, data.ug1, data.ug2, p=params(moved))
        return float(np.mean((ia - data.ia) ** 2))

    # Start 0: standard L2 from phases 1-3 result
    best = _search(tracker, "dempwolf phase4 start=0 (full L2)", residual, x0,
                   bounds, 20000, n_points=len(data.ua)).x
    best_mse = ia_mse(best)

    # Starts 1-5: perturbed with robust loss to escape local minima.
    # These are EXPECTED to occasionally not converge (perturbed init may
    # land in a bad spot); we report at DEBUG so they don't spam logs.
    rng = np.random.default_rng(42)
    for number in range(1, 6):
        perturbed = [np.clip(v * (1.0 + rng.uniform(-0.15, 0.15)), low, high)
                     for v, low, high in zip(x0, *bounds)]
        result = least_squares(
            residual, perturbed, bounds=bounds,
            method="trf", loss="soft_l1", f_scale=5e-3, max_nfev=20000,
        )
        if not result.success:
            log.debug("dempwolf phase4 start=%d (perturbed) did not converge "
                      "(status=%s, cost=%.4g) — discarding if worse than best",
                      number, result.status, result.cost)
        found_mse = ia_mse(result.x)
        if found_mse < best_mse:
            best, best_mse = result.x, found_mse
    return _with_moved(start, free, best)


# ---------------------------------------------------------------------------
# Phase 5: Secondary emission — σ, Ks, λ, ν, w
# ---------------------------------------------------------------------------

def _has_kink(
    ua: np.ndarray, ug1: np.ndarray, ug2: np.ndarray, ia: np.ndarray,
) -> bool:
    """Detect real negative-resistance (dynatron) kinks in the data.

    Checks per-(Ug1, Ug2) curves in the knee region (Va < Vg2 of the curve).
    Each point belongs to exactly one 0.1 V Ug1 × 1 V Ug2 bucket (np.round,
    no overlapping window), so neither a ±0.1 V neighbour Ug1 curve nor a
    different Ug2 level can interleave a spurious dip. The metric is the
    cumulative drawdown (running Ia peak minus Ia along ascending Ua); it
    counts only when deeper than max(_KINK_DRAWDOWN_REL · curve max,
    _KINK_DRAWDOWN_MIN_A) — see the constants block for the measured
    artifact-vs-dynatron populations behind the thresholds.
    """
    ug1_keys = np.round(ug1, _KINK_UG1_GROUP_ROUND)
    ug2_keys = np.round(ug2, _KINK_UG2_GROUP_ROUND)
    for vg in np.unique(ug1_keys):
        mask_g1 = ug1_keys == vg
        for vg2 in np.unique(ug2_keys[mask_g1]):
            curve_mask = mask_g1 & (ug2_keys == vg2) & (ua < vg2)
            if np.sum(curve_mask) < 4:
                continue
            sorted_idx = np.argsort(ua[curve_mask])
            ia_sorted = ia[curve_mask][sorted_idx]
            drawdown = float(np.max(np.maximum.accumulate(ia_sorted)
                                    - ia_sorted))
            floor = max(_KINK_DRAWDOWN_REL * float(np.max(ia_sorted)),
                        _KINK_DRAWDOWN_MIN_A)
            if drawdown > floor:
                return True
    return False


def _fit_phase5(data: ExtractedFitData, phase4: np.ndarray,
                tracker: ConvergenceTracker) -> np.ndarray:
    """Fit secondary emission params (beam tetrodes only):
    ``[sigma, Ks, lam, nu, w]``."""
    # Multi-start over the documented λ regimes (§14.6: λ ≈ 1 for beam
    # tetrodes, ≈ 15 for pentode-like screening) × a ν spread: the 5-param
    # landscape is multimodal and a single start from (λ=1, ν=2) can settle
    # in the σ ≈ 0 minimum even when a deep kink is present (observed on the
    # real 6P1P scan). Best start wins by residual cost.
    fits = [_search(
        tracker, "dempwolf phase5 (secondary emission)",
        lambda emission: _pentode_errors(data, _pentode_params([*phase4, *emission])),
        [1.0, 2.0, lam0, nu0, 0.0], (_SEC_EMISSION_BOUNDS_LO, _SEC_EMISSION_BOUNDS_HI),
        5000, n_points=len(data.ua), lam_start=lam0, nu_start=nu0)
        for lam0 in _PHASE5_LAM_STARTS for nu0 in _PHASE5_NU_STARTS]
    return min(fits, key=lambda fit: fit.cost).x


def _fit_beam(data: ExtractedFitData, phase4: np.ndarray, phase5: np.ndarray,
              tracker: ConvergenceTracker, fit_grid: bool) -> np.ndarray:
    """Joint refinement of a beam tetrode: all seventeen parameters together on
    the full data. The bounds are those of phases 4 and 5 (docs §10.6/§14.7)
    with a σ floor keeping the fit in the beam regime it was gated into."""
    lo = np.array(_PENTODE_BOUNDS_LO + [_JOINT_SIGMA_MIN] + _SEC_EMISSION_BOUNDS_LO[1:])
    hi = np.array(_PENTODE_BOUNDS_HI + _SEC_EMISSION_BOUNDS_HI)
    start = np.clip([*phase4, *phase5], lo, hi)
    free = _free_indices(len(start), fit_grid)
    result = _search(
        tracker, "dempwolf joint refine (with sec.emission)",
        lambda moved: _pentode_errors(
            data, _pentode_params(_with_moved(start, free, moved))),
        start[free], (lo[free], hi[free]), 10000, n_points=len(data.ua))
    return _with_moved(start, free, result.x)


# ---------------------------------------------------------------------------
# Top-level fit orchestrators
# ---------------------------------------------------------------------------

def _grid_current_left_alone(topology: str, tells: str) -> Dict:
    """Gg/ξ/Cg stay FROZEN at defaults (unidentifiable without a positive
    grid) — the SPICE export gets a default grid current, not a fitted one.
    Every real LM19 scan (no positive grid) hits this; the model dialog must
    say so."""
    log.warning("dempwolf %s: no readings at a positive grid — "
                "Gg/xi/Cg frozen at defaults; %s", topology, tells)
    return {"code": MODEL_WARN_DEMPWOLF_GRID_DEFAULTS}


def _fit_triode(points: List[Dict]) -> ModelFitResult:
    """Fit Dempwolf triode model (Phases 1 + 2)."""
    data = extract_arrays(
        points, topology=TOPOLOGY_TRIODE, ia_thr_mA=0.05, min_count=5)
    tracker = ConvergenceTracker()
    fit_warnings: List[Dict] = []

    phase1 = _fit_phase1(data, tracker)
    grid_params, kvb_t = _fit_phase2(data, phase1, tracker, fit_kvb_t=True)

    # Joint refine on the full dataset (kept only if it improves MSE — see
    # _fit_triode_refine docstring). Same grid-data criterion as phase 2:
    # without grid-region points Gg/xi/Cg are unidentifiable and stay frozen.
    has_grid_data = _has_grid_region(data.ug1)
    if not has_grid_data:
        fit_warnings.append(_grid_current_left_alone(
            TOPOLOGY_TRIODE, "exported grid current is not fitted"))
    params = _fit_triode_refine(
        data.ua, data.ug1, data.ia, [*phase1, *grid_params, kvb_t],
        tracker, fit_grid=has_grid_data)
    fit_warnings.extend(stopped_by_a_range(
        (params.mu, params.G, params.gamma), (_TRIODE_REFINE_LO, _TRIODE_REFINE_HI), _OF_THE_FAMILY))

    return build_fit_result(
        model_type=MODEL_TYPE_DEMPWOLF,
        topology=TOPOLOGY_TRIODE,
        model=DempwolfModel(name="fit", topology=TOPOLOGY_TRIODE, dempwolf=params),
        ua=data.ua,
        ug1=data.ug1,
        ia_pred_A=dempwolf_v2_ia_vec(data.ua, data.ug1, None, p=params),
        ia_meas_A=data.ia,
        n_points=data.n_points,
        converged=tracker.all_converged,
        warnings=fit_warnings,
    )


def _readings_of_the_cathode(
    data: ExtractedFitData, screen_tied: bool, fit_warnings: List[Dict],
) -> ExtractedFitData:
    """The readings phases 1-2 (cathode/grid) are fitted to. With Ig2 the
    target Ik = Ia + Ig2 is knee-independent (exact current conservation) — the
    full dataset is usable. Without Ig2 the Ia-only target equals Ik·α, and
    below-knee points (α < 1) poison the cathode fit — mask them. Phases 3-4
    ALWAYS see the full dataset: the knee is what they fit. With the screen on
    the anode there is no knee, and the target is Ia alone."""
    if screen_tied:
        return replace(data, ig2=None)
    if data.has_ig2:
        return data
    above = data.ua > np.median(data.ug2) * _KNEE_SAFE_FACTOR
    n_above, total = int(np.sum(above)), len(data.ua)
    if n_above < 10:
        # Too few above-knee points to fit — keep the full dataset rather
        # than fitting <10 points.
        log.warning("dempwolf pentode: no Ig2 data and only %d/%d points "
                    "above the knee — phases 1-2 use the full dataset "
                    "(cathode fit may be biased)", n_above, total)
        fit_warnings.append({"code": MODEL_WARN_DEMPWOLF_BELOW_KNEE,
                             "n": n_above, "total": total})
        return data
    # (how the fit goes about it, for the log: that nobody has read the
    # current of the screen is told of every model alike)
    log.warning("dempwolf pentode: no Ig2 data — masking %d/%d "
                "below-knee points (Va < ~%.1f·Vg2) for phases 1-2",
                total - n_above, total, _KNEE_SAFE_FACTOR)
    return replace(data, ua=data.ua[above], ug1=data.ug1[above],
                   ug2=data.ug2[above], ia=data.ia[above], n_points=n_above)


def _fit_pentode(points: List[Dict], topology: str) -> ModelFitResult:
    """Fit Dempwolf pentode / beam tetrode model (Phases 1–4, optionally 5)."""
    # (a triode connection says where its screen stood without a reading of
    # it; a pentode does not)
    data = extract_arrays(points, topology=topology, ia_thr_mA=0.05, min_count=10)
    tracker = ConvergenceTracker()
    fit_warnings: List[Dict] = []
    screen_tied = bool(np.median(np.abs(data.ug2 - data.ua)) < SCREEN_ON_ANODE_TOLERANCE_V)

    of_cathode = _readings_of_the_cathode(data, screen_tied, fit_warnings)
    phase1 = _fit_phase1(of_cathode, tracker, of_a_pentode=True)
    # TRUE pentodes use the Vg2-aware cathode form; with the screen on the
    # anode (Vg2≈Va) the tube is physically a triode, so it keeps the
    # triode-form phase 2 — the pentode form parameterizes the grid region
    # worse there and regresses the fit.
    phase2, _ = _fit_phase2(of_cathode, phase1, tracker, of_a_pentode=not screen_tied,
                            warnings_out=fit_warnings)

    # Phase 3: knee — always on the FULL dataset (below-knee points carry
    # the very shape Kvb/Kvb1/Kn/fg2 parameterize)
    phase3 = _fit_phase3(data, phase1, phase2, tracker)

    # Same grid-data criterion as phase 2 (and as the triode): without
    # grid-region points Gg/xi/Cg stay frozen at the defaults phase 2 gave
    # through every later pass.
    has_grid_data = _has_grid_region(of_cathode.ug1)
    if not has_grid_data:
        fit_warnings.append(_grid_current_left_alone(
            TOPOLOGY_PENTODE, "the grid current of the model is not fitted"))

    # Phase 4: full refinement — always on the FULL dataset
    numbers = _fit_phase4(data, phase1, phase2, phase3, tracker, fit_grid=has_grid_data)

    # Phase 5: secondary emission — only where the curves show real dynatron
    # dips. (They have no say in the masking of phases 1-2: masked wherever a
    # kink is seen, phases 1-4 fit the knee parameters WITHOUT the knee data,
    # and σ acts as a knee-shaping crutch on true pentodes.)
    emission = np.zeros(len(_SEC_EMISSION_BOUNDS_LO))
    if _has_kink(data.ua, data.ug1, data.ug2, data.ia):
        emission = _fit_phase5(data, numbers, tracker)
        if emission[0] > _JOINT_SIGMA_MIN:
            together = _fit_beam(data, numbers, emission, tracker, has_grid_data)
            numbers, emission = together[:len(numbers)], together[len(numbers):]
    params = _pentode_params([*numbers, *emission])
    fit_warnings.extend(stopped_by_a_range(
        numbers, (_PENTODE_BOUNDS_LO, _PENTODE_BOUNDS_HI), _OF_THE_FAMILY))

    # (a beam tetrode is a pentode in configs)
    ia_pred, ig2_pred, _ig = _currents(data.ua, data.ug1, data.ug2, params)
    return build_fit_result(
        warnings=fit_warnings,
        model_type=MODEL_TYPE_DEMPWOLF,
        topology=TOPOLOGY_PENTODE,
        model=DempwolfModel(name="fit", topology=TOPOLOGY_PENTODE, dempwolf=params),
        ua=data.ua,
        ug1=data.ug1,
        ia_pred_A=ia_pred,
        ia_meas_A=data.ia,
        n_points=data.n_points,
        ig2_pred_A=ig2_pred if data.has_ig2 else None,
        ig2_meas_A=data.ig2,
        converged=tracker.all_converged,
    )


# ---------------------------------------------------------------------------
# Register in model registry
# ---------------------------------------------------------------------------
register_model(
    model_type=MODEL_TYPE_DEMPWOLF,
    label="Dempwolf v2",
    loader=load_dempwolf_model,
    fitter=fit_dempwolf,
    list_tubes=_list_dempwolf_tubes,
)
