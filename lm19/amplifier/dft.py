"""The distortion of one tube by the spectrum of its current, solved sample by
sample on its model: HD2 to HDn.

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, NamedTuple, Optional

import numpy as np

from lm19.amplifier.constants import (
    HD_METHOD_DFT,
    MAX_HARMONIC,
    MIN_SOLVED_B1_MA,
    MIN_SWING_V,
)
from lm19.amplifier.circuit_solver import (
    _DFT_NEWTON_MAX_ITER_SE,
    _load_and_anode_current,
    _load_current_of,
    _newton_solve_vec,
)
from lm19.amplifier.figures import (
    KEY_CYCLE,
    StageFigures,
    _cycle_of_a_model,
    _harmonics_of_a_cycle,
    _power_of_the_peaks,
    _supply_and_efficiency,
    cut_off_share,
    stage_class,
)
from lm19.amplifier.loadlines import LoadLine
from lm19.amplifier.rest_point import _model_at_rest
from lm19.amplifier.signal_line import _signal_line, line_under_signal
from lm19.amplifier.swing import _CYCLE_SAMPLES, _MEAN_SAMPLES

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

# Samples of the cycle of a signal a stage is solved at.
SAMPLES = 1024


class _SolvedCycle(NamedTuple):
    """The samples of a cycle solved on a model: the anode, V, what the load
    receives (spectrum, power) and what the anode carries (dissipation, supply
    current), mA; the tube at the bias itself, solved as they are; how many
    samples the solve left open."""

    ua: np.ndarray
    il: np.ndarray
    ia: np.ndarray
    rest_ua: float
    rest_ia: float
    n_open: int


def _solved_cycle(
    model: "TubeModelProtocol", load_line: LoadLine, ug1_bias: float,
    half_swing: float, ug1_t: np.ndarray, ug2: float,
    ua_start: Optional[np.ndarray], anode_out: Optional[List[np.ndarray]],
) -> Optional[_SolvedCycle]:
    """A stage solved at every sample of its drive ``ug1_t``; ``None`` — the
    model gives no number at one of them. ``ua_start``, ``anode_out`` — as in
    :func:`compute_distortion_dft`."""
    on_line, near = _signal_line(model, load_line, ug1_bias, ug2)
    # A sample neither solve finishes is read where the solve stopped,
    # not at the circuit's solution: the WARNING below and
    # ``n_not_converged`` (figures not to be trusted) make that visible.
    # The drive comes back the way it went: a half of the cycle is solved, and
    # ``whole`` lays it out with its mirror. One sample more, at the bias
    # itself: the rest point of the stage, solved as the cycle is.
    half = ug1_t.size // 2 + 1
    whole = np.concatenate((np.arange(half), np.arange(half - 2 + ug1_t.size % 2, 0, -1), [half]))
    drive = np.append(ug1_t[:half], ug1_bias)
    ua, n_open, residual_ma = _newton_solve_vec(
        _load_current_of(model, ug2), on_line, drive,
        near(drive) if ua_start is None else np.append(ua_start[:half], ua_start[-1]), _DFT_NEWTON_MAX_ITER_SE)
    ua, (il, ia) = ua[whole], (of_the_half[whole] for of_the_half in _load_and_anode_current(model, ua, drive, ug2))
    n_open = min(2 * n_open, ug1_t.size)
    if anode_out is not None:
        anode_out.append(ua)

    # A model gives no number outside the region it was fitted in, and a
    # NaN passes every comparison further on: it would come out as THD=nan.
    if not (np.all(np.isfinite(ia)) and np.all(np.isfinite(il))
            and np.all(np.isfinite(ua))):
        bad = int(np.count_nonzero(~np.isfinite(ia))
                  + np.count_nonzero(~np.isfinite(ua)))
        log.warning(
            "DFT: %d non-finite model sample(s) (ug1_bias=%.2f, "
            "half_swing=%.2f) — model invalid in the evaluated region",
            bad, ug1_bias, half_swing)
        return None
    if n_open > 0:
        log.warning(
            "DFT Newton: %d/%d samples did not converge in %d iters "
            "(max residual %.3g mA, ug1_bias=%.2f, half_swing=%.2f) — "
            "THD may be biased near clipping",
            n_open, ug1_t.size, _DFT_NEWTON_MAX_ITER_SE,
            residual_ma, ug1_bias, half_swing,
        )
    return _SolvedCycle(ua[:-1], il[:-1], ia[:-1], float(ua[-1]), float(ia[-1]),
                        int(n_open))


def compute_distortion_dft(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    ug1_bias: float,
    half_swing: float,
    ug2: float = 0.0,
    ub: Optional[float] = None,
    n_samples: int = SAMPLES,
    max_harmonic: int = MAX_HARMONIC,
    *,
    ua_start: Optional[np.ndarray] = None,
    anode_out: Optional[List[np.ndarray]] = None,
) -> Optional[StageFigures]:
    """DFT-based harmonic distortion analysis — HD2 through HDn.

    The stage is driven by a sine, its circuit is solved at every sample of the
    cycle on the tube model, and the spectrum of the current is taken.

    ``ua_start`` — where each sample's solve starts (one anode voltage
    per sample of the cycle and one for the rest sample after them),
    instead of where a small signal would put it: a stage whose circuit equation
    has more than one root (a loop that drives the grid up with the
    anode) is solved on the branch of those points. ``anode_out`` —
    receives the solved anode voltages in that layout.
    """
    if half_swing < MIN_SWING_V:
        return None
    ug1_t = ug1_bias + half_swing * np.cos(2.0 * np.pi * np.arange(n_samples) / n_samples)
    # (the mean current, and the cycle handed out: every so many of the samples)
    of_the_mean, of_the_cycle = (
        slice(None, None, max(n_samples // some, 1))
        for some in (_MEAN_SAMPLES, _CYCLE_SAMPLES))
    load_line = line_under_signal(
        model, load_line, ug1_bias, ug1_t[of_the_mean], ug2,
        ua_start=None if ua_start is None else ua_start[:-1][of_the_mean])
    cycle = _solved_cycle(
        model, load_line, ug1_bias, half_swing, ug1_t, ug2, ua_start, anode_out)
    if cycle is None:
        return None
    ua_t, il_t, ia_t = cycle.ua, cycle.il, cycle.ia
    b1, harmonics, thd = _harmonics_of_a_cycle(il_t, max_harmonic)
    if b1 < MIN_SOLVED_B1_MA:
        return None

    # The rest point, and the mean point under signal. A curved
    # characteristic rectifies: the tube rests at the first, and its
    # supply feeds the second for as long as the signal lasts. The signal
    # line of a transformer stage runs through the second.
    rest = (_model_at_rest(model, load_line, ug1_bias, ug2)
            or {"ua": cycle.rest_ua, "ia": cycle.rest_ia})
    ia_mean = float(np.mean(ia_t))
    i_min = float(np.min(ia_t))
    ua_max, ua_min = float(np.max(ua_t)), float(np.min(ua_t))
    pout_mw = _power_of_the_peaks(
        float(np.max(il_t)) - float(np.min(il_t)), ua_max - ua_min)
    # The power of the fundamental alone, P1 = Ia1·Ua1/2 (mA·V/2 = mW) of the
    # two spectra. Equals pout_mw for a pure sine; under distortion the
    # peak-based figure includes harmonic content — external
    # references (LTspice .four, analyzers) report the fundamental.
    ua_b1 = float(np.abs(np.fft.rfft(ua_t))[1]) * 2.0 / n_samples
    pa_avg_mw = float(np.mean(ua_t * ia_t))
    pdc_mw, eta_pct = _supply_and_efficiency(ub, ia_mean, pout_mw)

    return {
        **harmonics,
        "thd": thd,
        "b1": b1,
        "pout_mw": pout_mw,
        "ug1_0": ug1_bias, "ua_0": rest["ua"], "ia_0": rest["ia"],
        "ua_mean": float(np.mean(ua_t)), "ia_mean": ia_mean,
        "amp_class": stage_class(cut_off_share(ia_t, rest["ia"], i_min)),
        "i_max": float(np.max(ia_t)), "i_min": i_min,
        "ua_max": ua_max, "ua_min": ua_min,
        "half_swing": half_swing,
        "pout_fund_mw": b1 * ua_b1 / 2.0,
        "method": HD_METHOD_DFT,
        "n_samples": n_samples,
        "max_harmonic": max_harmonic,
        "pdc_mw": pdc_mw, "eta_pct": eta_pct,
        "pa_signal_mw": None if pdc_mw is None else pa_avg_mw,
        "pa_avg_mw": pa_avg_mw,
        KEY_CYCLE: _cycle_of_a_model(
            model, ua_t[of_the_cycle], ug1_t[of_the_cycle], ug2),
        # Newton solve health — THD is biased near clipping when samples
        # fail to converge; the engine surfaces this in the UI warnings.
        "n_not_converged": cycle.n_open,
    }
