"""A push-pull pair computed on its tube model: both tubes solved together against
the winding they share.

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from lm19.amplifier.constants import (
    BALANCE_SWING_NEAR_ZERO,
    HD_METHOD_CHEBYSHEV_MODEL_PP,
    HD_METHOD_DFT_PP,
    MAX_HARMONIC,
    MIN_SOLVED_B1_MA,
    MIN_SWING_V,
)
from lm19.amplifier.chebyshev import _CHEBYSHEV_NODES, _chebyshev_decompose
from lm19.amplifier.circuit_solver import (
    _DFT_NEWTON_MAX_ITER_PP,
    CurrentFn,
    SolvedPair,
    _anode_current_like,
    _load_current_of,
    _newton_solve_vec,
    _over_its_own_mean,
    _pp_joint_solve_vec,
)
from lm19.amplifier.dft import SAMPLES
from lm19.amplifier.figures import (
    KEY_CUT_OFF_SHARE,
    KEY_CYCLE,
    Cycle,
    StageFigures,
    _cycle_of_a_model,
    _harmonics_of_a_cycle,
    _power_into,
    cut_off_below,
    cut_off_share,
)
from lm19.amplifier.loadlines import PushPullLoadLine
from lm19.amplifier.stage_points import _store_coupled_keys
from lm19.amplifier.swing import _CYCLE_SAMPLES
from lm19.amplifier.tube_curves import highest_measured_level
from lm19.tube_model_base import has_load_current_hook

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

# The least resistance of half the primary, kOhm: a line of none at all would
# be no line to meet a curve.
_LEAST_WINDING_KOHM = 1e-3


# ─── The pair, at rest and at the drives of a signal ─────────────────────

def _rest_on_the_winding(
    current: CurrentFn, load_line: PushPullLoadLine, ug1_bias: float,
) -> Tuple[float, int, float]:
    """The anode voltage a tube of a pair rests at — where its curve of the bias
    meets the line of half the winding — with the samples its solve left open
    and their residual, mA."""
    ub = load_line.ub
    ra_dc = max(load_line.ra_dc, _LEAST_WINDING_KOHM)
    ua, n_open, residual_ma = _newton_solve_vec(
        current, lambda volts: (ub - volts) / ra_dc,
        np.array([ug1_bias]), ub, _DFT_NEWTON_MAX_ITER_PP)
    return float(ua[0]), n_open, residual_ma


class _PairOfModels:
    """Two tubes on the winding they share, by their models (``model_b`` —
    ``None`` for two alike): where each rests, and the two solved together at
    the drives asked for. The circuit is solved with their LOAD currents.
    ``n_open`` and ``residual_ma`` tell of every solve made so far."""

    def __init__(
        self, model: "TubeModelProtocol", load_line: PushPullLoadLine,
        ug1_bias: float, ug2: float, model_b: Optional["TubeModelProtocol"] = None,
    ) -> None:
        self._model = model
        self._ug2 = ug2
        self._load = load_line.ra_per_tube
        self.alike = model_b is None or model_b is model
        # (two tubes alike are one function to the solver)
        self._current_a = _load_current_of(model, ug2)
        self._current_b = (self._current_a if self.alike
                           else _load_current_of(model_b, ug2))
        self.ug1_bias = ug1_bias
        self.ua_a, self.n_open, self.residual_ma = _rest_on_the_winding(
            self._current_a, load_line, ug1_bias)
        self.ua_b = self.ua_a
        if not self.alike:
            self.ua_b, n_open, residual_ma = _rest_on_the_winding(
                self._current_b, load_line, ug1_bias)
            self._told(n_open, residual_ma)
        self._half_primary: Optional[np.ndarray] = None

    def _told(self, n_open: int, residual_ma: float) -> None:
        self.n_open += n_open
        self.residual_ma = max(self.residual_ma, residual_ma)

    def anode_current(self, ua: np.ndarray, drive: np.ndarray,
                      load_ma: np.ndarray) -> np.ndarray:
        """The anode current of tube A that goes with its load current."""
        return _anode_current_like(self._model, ua, drive, self._ug2, load_ma)

    @property
    def iq_ma(self) -> float:
        """The rest current of the anode of tube A."""
        ua, bias = np.array([self.ua_a]), np.array([self.ug1_bias])
        load_ma = np.maximum(0.0, self._current_a(ua, bias))
        return float(self.anode_current(ua, bias, load_ma)[0])

    def driven(self, swings: np.ndarray, times: int = 1) -> SolvedPair:
        """The pair with the grid of tube A at each of ``swings`` from the bias
        and that of tube B as far the other way: the samples at even steps of
        the phase of a signal that lasts. ``times`` — how many of the cycle each
        of them stands for, in the count of those left open."""
        solved = (self._solve(swings, 0.0) if self.alike else _over_its_own_mean(
            lambda direct_ma: self._left_on_the_winding(swings, direct_ma),
            0.0, self._load))
        self._told(min(times * solved.n_open, SAMPLES), solved.residual_ma)
        return solved

    def samples(self, swings: np.ndarray) -> "_Samples":
        """The pair at each of these swings of a signal."""
        solved = self.driven(swings)
        return _Samples(
            solved.ua_a,
            self.anode_current(solved.ua_a, self.ug1_bias + swings, solved.ia_a),
            solved.ia_a - solved.ia_b)

    def _solve(self, swings: np.ndarray, direct_ma: float) -> SolvedPair:
        """... of which A takes ``direct_ma`` more in the mean than B; begun at
        the solution before, which the direct current moves by volts."""
        return _pp_joint_solve_vec(
            self._current_a, self._current_b, self.ug1_bias + swings,
            self.ug1_bias - swings, self.ua_a, self.ua_b, self._load,
            _DFT_NEWTON_MAX_ITER_PP, direct_ma=direct_ma, start=self._half_primary)

    def _left_on_the_winding(
        self, swings: np.ndarray, direct_ma: float,
    ) -> Tuple[float, SolvedPair]:
        solved = self._solve(swings, direct_ma)
        self._half_primary = self.ua_a - solved.ua_a
        return float(np.mean(self._half_primary)), solved


def pp_drive_swing_for_grid_swing(
    model: "TubeModelProtocol",
    load_line: PushPullLoadLine,
    ug1_bias: float,
    ug2: float,
    grid_swing: float,
) -> float:
    """Drive half-swing at which the grid of a pair swings ``grid_swing``
    against its cathode.

    Without a cathode winding the two are the same. With one the cathode
    follows the signal and cancels part of the drive, so the measured
    grid range read as a DRIVE range would stop the stage far short of
    what the tube was measured for.

    What the winding takes back is ``beta`` of the voltage ``v`` across half
    the primary, and so the drive that leaves ``grid_swing`` is ``grid_swing +
    beta * v`` — on tube A, and the other way round on B. Put into the circuit
    equation of the pair it leaves ``v`` as the one unknown: the drive comes of
    one joint solve, not of a search over drives with a solve for each.
    """
    beta = getattr(model, "beta", 0.0)
    ra_per_tube = load_line.ra_per_tube
    if not beta or ra_per_tube <= 0 or grid_swing <= 0.0:
        return grid_swing
    of_the_drive = _load_current_of(model, ug2)
    ua_rest, _open, _worst = _rest_on_the_winding(of_the_drive, load_line, ug1_bias)

    def of_the_grid(ua: np.ndarray, grid: np.ndarray) -> np.ndarray:
        return of_the_drive(ua, grid + beta * (ua_rest - ua))

    solved = _pp_joint_solve_vec(
        of_the_grid, of_the_grid, np.array([ug1_bias + grid_swing]),
        np.array([ug1_bias - grid_swing]), ua_rest, ua_rest, ra_per_tube,
        _DFT_NEWTON_MAX_ITER_PP)
    if solved.n_open:
        log.warning("the drive of a pair for a grid swing of %.2f V: not solved "
                    "(residual %.3g mA, bias %.2f V)", grid_swing,
                    solved.residual_ma, ug1_bias)
    return grid_swing + beta * (ua_rest - float(solved.ua_a[0]))


def pair_auto_drive_swing(
    model: "TubeModelProtocol",
    points: List[Dict],
    load_line: PushPullLoadLine,
    ug1_bias: float,
    ug2: float,
    *,
    ug2_filter: Optional[float] = None,
    highest_level: Optional[float] = None,
) -> Optional[float]:
    """Drive half-swing of a pair driven "as far as the tube was
    measured" — what an unset swing means to a method that computes the
    pair from a model.

    The methods that work on the measured curves are driven until the tube
    that conducts comes to its highest measured level (the other is cut off
    by then, whether it was measured there or not). A model has no such
    edge, so it is given the same one, taken to the drive axis. ``None`` —
    the bias stands at the highest level or above it. ``highest_level`` —
    that level, for a caller who asks many times.
    """
    if highest_level is None:
        highest_level = highest_measured_level(points, ug2_filter)
    if highest_level is None or highest_level <= ug1_bias:
        return None
    return pp_drive_swing_for_grid_swing(
        model, load_line, ug1_bias, ug2, highest_level - ug1_bias)


# ─── The path of a tube ──────────────────────────────────────────────────

# Joint-solve trajectory point count for display. Odd with
# (n-1) % 4 == 0: the drive grid then contains EXACTLY 0, +-swing/2
# and +-swing — Q/swing/half-point geometry reads off by direct
# indexing, no interpolation.
PP_TRAJECTORY_POINTS = 65


def pp_joint_trajectory(
    model: "TubeModelProtocol",
    load_line: PushPullLoadLine,
    ug1_bias: float,
    half_swing: float,
    ug2: float = 0.0,
    n_points: int = PP_TRAJECTORY_POINTS,
) -> Optional[Dict]:
    """Tube-A anode trajectory from the pair joint-solve (AB kink).

    Static twin of :func:`compute_distortion_dft_pp`: the same pair solved the
    same way, but over a MONOTONIC drive grid
    -half_swing..+half_swing — a static curve needs each drive once,
    not as a time wave. Near Q the tube sees Zaa/2, beyond partner
    cutoff Zaa/4: the kink emerges from the circuit equation, no
    heuristics.

    Returns::

        {
          "points": [{"ug1","ua","ia"}, ...],  # tube A, ug1 ascending
          "kink":   {"ug1","ua","ia"} | None,  # partner cutoff (A->AB);
        }                                      # None = pure class A

    ``None`` on a degenerate swing/load or non-finite model samples
    (failure visibility: the caller falls back to the straight display
    line WITH a label, not silently).
    """
    if half_swing < MIN_SWING_V or n_points < 5 or load_line.ra_per_tube <= 0:
        return None
    pair = _PairOfModels(model, load_line, ug1_bias, ug2)
    drive = np.linspace(-half_swing, half_swing, n_points)
    solved = pair.driven(drive)
    ug1_a, ug1_b = ug1_bias + drive, ug1_bias - drive
    # The circuit is solved with the load currents; the trajectory is
    # drawn on the tube's own curves, i.e. with the ANODE current.
    ia_a = pair.anode_current(solved.ua_a, ug1_a, solved.ia_a)
    ia_b = pair.anode_current(solved.ua_b, ug1_b, solved.ia_b)
    if not (np.all(np.isfinite(ia_a)) and np.all(np.isfinite(solved.ua_a))):
        log.warning(
            "pp_joint_trajectory: non-finite model samples "
            "(bias=%.2f, swing=%.2f) — falling back to display line",
            ug1_bias, half_swing)
        return None
    if solved.n_open:
        log.warning(
            "pp_joint_trajectory: %d/%d samples not converged "
            "(max residual %.3g mA)", solved.n_open, n_points, solved.residual_ma)

    points = [
        {"ug1": float(g), "ua": float(u), "ia": float(i)}
        for g, u, i in zip(ug1_a, solved.ua_a, ia_a)
    ]
    if has_load_current_hook(model):
        _store_coupled_keys(points, model, solved.ua_a, ug1_a, solved.ia_a)

    # A->AB kink: the first drive-up sample where the partner is cut
    # off (both conduct before it — Zaa/2, after — Zaa/4). Search only
    # the positive half: on the negative half tube A itself cuts off.
    kink = None
    gone = cut_off_below(float(np.interp(0.0, drive, ia_b)))
    off = np.nonzero((drive > 0) & (ia_b <= gone))[0]
    if off.size and off[0] > 0 and ia_b[off[0] - 1] > gone:
        kink = points[int(off[0])]

    return {"points": points, "kink": kink}


# ─── The distortion ──────────────────────────────────────────────────────

# The first quarter of the cycle of a sine and, by its samples, a half: up a
# quarter and back down it.
_QUARTER = SAMPLES // 4
_THERE_AND_BACK = np.concatenate(
    (np.arange(_QUARTER + 1), np.arange(_QUARTER - 1, 0, -1)))
# The cycle handed out is that of every so many of the samples.
_OF_THE_CYCLE = slice(None, None, SAMPLES // _CYCLE_SAMPLES)


class _Samples(NamedTuple):
    """A pair at every sample of its signal: the anode of tube A, V and mA, and
    what goes through the load, mA."""

    ua_a: np.ndarray
    ia_a: np.ndarray
    composite: np.ndarray


class _Signal(NamedTuple):
    """What goes through the load of a pair, as a method reads it: the
    fundamental, mA, the harmonics in % of it by their keys, THD, the
    peak-to-peak value and the mean, mA."""

    b1: float
    harmonics: Dict[str, float]
    thd: float
    swing_ma: float
    mean_ma: float


def compute_distortion_dft_pp(
    model: "TubeModelProtocol",
    load_line: PushPullLoadLine,
    ug1_bias: float,
    half_swing: float,
    ug2: float = 0.0,
    model_b: Optional["TubeModelProtocol"] = None,
) -> Optional[StageFigures]:
    """DFT-based harmonic distortion for push-pull composite via model.

    Generates a sinusoidal Ug1 around bias, solves BOTH tubes jointly at
    every time sample against the ideal center-tapped OPT constraint
    (see :func:`_pp_joint_solve_vec`), then builds composite
    Ia(t) = ia_a(t) − ia_b(t) and applies FFT to extract HD2..HD9.

    The joint solve models the class-AB per-tube impedance kink exactly:
    Ra_aa/2 per tube while both conduct → Ra_aa/4 once the partner cuts
    off (a fixed Ra_aa/4 line per tube is up to 15% of the power off). A tube
    with a screen on a winding sees the true varying per-tube Ua → modulated
    Ug2 → proper screen linearization.
    """
    if half_swing < MIN_SWING_V or load_line.ra_per_tube <= 0:
        return None
    pair = _PairOfModels(model, load_line, ug1_bias, ug2, model_b)
    wave = half_swing * np.sin(
        np.linspace(0.0, 2.0 * np.pi, SAMPLES, endpoint=False))
    at = _samples_of_two_alike(pair, wave) if pair.alike else pair.samples(wave)
    if not _are_numbers(at, "PP DFT", ug1_bias, half_swing):
        return None
    if pair.n_open > 0:
        # (the two at rest, and every sample)
        log.warning(
            "PP DFT Newton: %d/%d invocations did not converge in %d iters "
            "(max residual %.3g mA, ug1_bias=%.2f, half_swing=%.2f) — "
            "THD may be biased near clipping",
            pair.n_open, 2 + SAMPLES, _DFT_NEWTON_MAX_ITER_PP, pair.residual_ma,
            ug1_bias, half_swing,
        )
    b1, harmonics, thd = _harmonics_of_a_cycle(at.composite, MAX_HARMONIC)
    if b1 < MIN_SOLVED_B1_MA:
        return None
    signal = _Signal(b1, harmonics, thd,
                     float(np.max(at.composite) - np.min(at.composite)),
                     float(np.mean(at.composite)))
    cycle = _cycle_of_a_model(
        model, at.ua_a[_OF_THE_CYCLE], (ug1_bias + wave)[_OF_THE_CYCLE], ug2)
    return _figures_of(pair, load_line, half_swing, at, signal, cycle,
                       HD_METHOD_DFT_PP)


def _samples_of_two_alike(pair: "_PairOfModels", wave: np.ndarray) -> _Samples:
    """A pair of two tubes alike over a cycle of a sine: over the second half of
    it each does what the other did over the first, and a half goes up a quarter
    and back down it. A quarter tells the whole, for a quarter of the solving."""
    quarter = wave[:_QUARTER + 1]
    solved = pair.driven(quarter, times=SAMPLES // _QUARTER)

    def whole(one: np.ndarray, other: np.ndarray) -> np.ndarray:
        return np.concatenate((one[_THERE_AND_BACK], other[_THERE_AND_BACK]))

    ia_a = whole(
        pair.anode_current(solved.ua_a, pair.ug1_bias + quarter, solved.ia_a),
        pair.anode_current(solved.ua_b, pair.ug1_bias - quarter, solved.ia_b))
    return _Samples(
        whole(solved.ua_a, solved.ua_b), ia_a,
        whole(solved.ia_a, solved.ia_b) - whole(solved.ia_b, solved.ia_a))


def compute_distortion_chebyshev_pp_model(
    model: "TubeModelProtocol",
    load_line: PushPullLoadLine,
    ug1_bias: float,
    half_swing: float,
    ug2: float = 0.0,
    model_b: Optional["TubeModelProtocol"] = None,
) -> Optional[StageFigures]:
    """Chebyshev harmonics for the PP composite computed FROM THE MODEL.

    Purpose: a fast grid method for the UL tap sweep. The data-based
    :func:`compute_distortion_chebyshev_pp` cannot see an UL tap (the
    measured points were taken at fixed real Ug2); this variant solves
    the same coupled ideal-OPT equation as :func:`compute_distortion_dft_pp`
    (same ``_pp_joint_solve_vec`` — class-AB kink included) but at
    Chebyshev–Gauss nodes of the drive instead of the samples of a sine:
    some 30 times fewer of them, for about half the time (a solve costs by
    its steps, not by its samples).

    Mathematical equivalence to DFT on a memoryless composite: the drive
    is u = cos θ, the solved i_comp(u) is a static map, and
    T_n(cos θ) = cos nθ — so the Chebyshev coefficients ARE the harmonic
    amplitudes. Differences from DFT are pure polynomial truncation
    (harmonics above the highest told fold into the residual instead of
    being measured) — pinned against DFT in
    ``tests/test_ul_chebyshev_model.py`` and quantified in
    ``docs/UL_CHEBYSHEV_VALIDATION.md``.
    """
    if half_swing < MIN_SWING_V or load_line.ra_per_tube <= 0:
        return None
    pair = _PairOfModels(model, load_line, ug1_bias, ug2, model_b)
    wave = half_swing * _CHEBYSHEV_NODES
    at = pair.samples(wave)
    if not _are_numbers(at, "PP model-Chebyshev", ug1_bias, half_swing):
        return None
    if pair.n_open > 0:
        log.warning(
            "PP model-Chebyshev Newton: %d/%d solves did not converge "
            "(max residual %.3g mA, ug1_bias=%.2f, half_swing=%.2f) — "
            "THD may be biased near clipping",
            pair.n_open, 2 + wave.size, pair.residual_ma, ug1_bias, half_swing,
        )
    fit = _chebyshev_decompose(
        _CHEBYSHEV_NODES, at.composite, MAX_HARMONIC, MIN_SOLVED_B1_MA)
    if fit is None:
        return None
    signal = _Signal(abs(fit.b1), fit.harmonics, fit.thd, fit.at(1.0) - fit.at(-1.0),
                     float(fit.coeffs[0]))
    if abs(signal.swing_ma) < BALANCE_SWING_NEAR_ZERO:
        return None
    cycle = _cycle_of_a_model(model, at.ua_a, ug1_bias + wave, ug2)
    return _figures_of(pair, load_line, half_swing, at, signal, cycle,
                       HD_METHOD_CHEBYSHEV_MODEL_PP)


def _are_numbers(
    at: _Samples, method: str, ug1_bias: float, half_swing: float,
) -> bool:
    """Whether the model gave a number at every sample. One that is none passes
    every comparison further on, and would come out as THD=nan."""
    bad = int(np.count_nonzero(~np.isfinite(at.composite)))
    if bad:
        log.warning(
            "%s: %d non-finite model sample(s) (ug1_bias=%.2f, "
            "half_swing=%.2f) — model invalid in the evaluated region",
            method, bad, ug1_bias, half_swing)
    return not bad


def _figures_of(
    pair: "_PairOfModels", load_line: PushPullLoadLine, half_swing: float,
    at: _Samples, signal: _Signal, cycle: Cycle, method: str,
) -> StageFigures:
    """The figures of a pair solved on its models. Its samples stand at even
    steps of the phase: a mean over them is a mean over the time."""
    iq_ma, i_min = pair.iq_ma, float(np.min(at.ia_a))
    return {
        **signal.harmonics,
        "thd": signal.thd,
        "pout_mw": _power_into(signal.swing_ma, load_line.ra_per_tube),
        "balance_error": signal.harmonics["hd2"],
        "ug1_0": pair.ug1_bias,
        "ia_0": signal.mean_ma,
        "iq_per_tube": iq_ma,
        "i_min_per_tube": i_min,
        KEY_CUT_OFF_SHARE: cut_off_share(at.ia_a, iq_ma, i_min),
        "half_swing": half_swing,
        # The power of the fundamental alone, P1 = I1²·Ra_per_tube/2: what an
        # external reference calls the power.
        "pout_fund_mw": signal.b1 * signal.b1 * load_line.ra_per_tube / 2.0,
        "ia_mean": float(np.mean(at.ia_a)),
        "pa_avg_mw": float(np.mean(at.ua_a * at.ia_a)),
        KEY_CYCLE: cycle,
        "i_max": float(np.max(at.composite)),
        "i_min": float(np.min(at.composite)),
        "method": method,
        "max_harmonic": MAX_HARMONIC,
        "n_samples": at.composite.size,
        "n_not_converged": pair.n_open,
    }
