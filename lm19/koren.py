"""Koren tube model — the equations and the fits.

Equations and parameter tables from "Norman Koren — Improved Vacuum Tube
Models for SPICE Simulations", see SOURCES_INDEX.md.

Canonical Koren triode model (Norman Koren, 1996):
    E1 = (Ua / Kp) * log(1 + exp(Kp * (1/mu + Ug1 / sqrt(Kvb + Ua^2))))
    Ia = 2 * E1^Ex / Kg1

Canonical Koren pentode model (Norman Koren, 1996):
    E1 = (Ug2 / Kp) * log(1 + exp(Kp * (1/mu + Ug1 / Ug2)))
    Ia = 2 * E1^Ex / Kg1 * arctan(Ua / Kvb)
    Ig2 = (Ug1 + Ug2/mu)^Ex / Kg2

The currents here are in amperes. The model of a tube is
``tube_sim.TubeModel``, its SPICE text — ``spice_export.koren``.

No Qt dependencies.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

from lm19.constants import EXP_ARGUMENT_MAX
from lm19.tube_model_base import (
    Volts,
    check_fit_convergence,
    errors_of_both_currents,
    stopped_by_a_range,
)

if TYPE_CHECKING:
    from lm19.tube_params import KorenParams

log = logging.getLogger(__name__)


# ── module local constants ──
# Ranges of two fitted numbers real tubes stretch: Kvb (V^2) of a triode is
# 2 000..11 000 for high-mu ones (an ECC83 10 000) and next to nothing for
# others (ECC99, E182CC); Kg2 of a pentode with a steep screen current is
# 400 (6AC7) where a 6V6 has 10 000. A reference set outside the ranges
# would be cut on its way into the fit as a start, and the tube it describes
# could not be fitted.
_TRIODE_KVB_MIN, _TRIODE_KVB_MAX = 0.5, 20000.0
_PENTODE_KG2_MIN, _PENTODE_KG2_MAX = 100.0, 20000.0
# [mu, ex, kg1, kp, kvb, kg2], lowest and highest
_PENTODE_RANGES: Tuple[List[float], List[float]] = (
    [2.0, 0.8, 10.0, 10.0, 1.0, _PENTODE_KG2_MIN],
    [500.0, 3.5, 50000.0, 3000.0, 500.0, _PENTODE_KG2_MAX])

# Of them, those the whole family of curves hangs on (``stopped_by_a_range``).
_OF_THE_FAMILY = {0: "µ", 1: "Ex", 2: "Kg1"}
_OF_THE_FAMILY_OF_A_PENTODE = {**_OF_THE_FAMILY, 5: "Kg2"}

# What a voltage a current is divided by is held to, V.
_V_MIN = 0.01


# ─── THE EQUATIONS ────────────────────────────────────────────────────

def _twice_e1_to_ex(volts: Volts, drive: Volts, ex: float, kp: float) -> Volts:
    """``2 * E1^Ex`` (nothing for E1 < 0) of
    ``E1 = (volts/Kp) * log(1 + exp(Kp * drive))``."""
    arg = np.clip(kp * drive, -EXP_ARGUMENT_MAX, EXP_ARGUMENT_MAX)
    e1 = (volts / kp) * np.log1p(np.exp(arg))
    pwr = np.power(np.abs(e1), ex)
    return pwr + np.sign(e1) * pwr


def _koren_ia(ua: Volts, ug1: Volts, mu: float, ex: float,
              kg1: float, kp: float, kvb: float) -> Volts:
    """Compute Ia (amps) using canonical Koren triode model (vectorized).

    E1 = (Ua/Kp) * log(1 + exp(Kp * (1/mu + Ug1 / sqrt(Kvb + Ua^2))))
    Ia = 2 * E1^Ex / Kg1  (for E1 > 0, else 0)
    """
    ua = np.maximum(ua, _V_MIN)
    drive = 1.0 / mu + ug1 / np.sqrt(kvb + ua * ua)
    return np.maximum(_twice_e1_to_ex(ua, drive, ex, kp) / kg1, 0.0)


def _koren_ia_pentode(ua: Volts, ug1: Volts, ug2: Volts,
                      mu: float, ex: float, kg1: float, kp: float,
                      kvb: float) -> Volts:
    """Compute Ia (amps) using Koren pentode model (vectorized).

    E1 = (Ug2/Kp) * log(1 + exp(Kp * (1/mu + Ug1/Ug2)))
    Ia = 2 * E1^Ex / Kg1 * arctan(Ua/Kvb)
    """
    ua = np.maximum(ua, _V_MIN)
    ug2 = np.maximum(ug2, _V_MIN)
    drive = 1.0 / mu + ug1 / ug2
    return np.maximum(
        _twice_e1_to_ex(ug2, drive, ex, kp) / kg1 * np.arctan(ua / kvb), 0.0)


def _koren_ig2_pentode(ug1: Volts, ug2: Volts, mu: float,
                       ex: float, kg2: float) -> Volts:
    """Compute Ig2 (amps) using Koren pentode screen current model.

    Ig2 = (Ug1 + Ug2/mu)^Ex / Kg2  for (Ug1 + Ug2/mu) > 0
    """
    return np.power(np.maximum(ug1 + ug2 / mu, 0.0), ex) / kg2


# ─── THE FIT OF A TRIODE ──────────────────────────────────────────────

# A start read off the readings: the exponent it is read by, its Kp as a share
# of its mu (tubes keep them 3 .. 30 apart), its Kvb, V^2.
_START_EX = 1.4
_START_KP_OVER_MU = (6.0, 20.0)
_START_KVB = 300.0
_START_MU_MIN, _START_MU_MAX = 1.6, 200.0
# Readings below this share of the highest current are bent by the pinch-off
# and are left out of the plane the start is read by.
_START_LEAST_SHARE = 0.1


def _plane_of_a_triode(ua: np.ndarray, ug1: np.ndarray, ia: np.ndarray,
                       ) -> Optional[Tuple[float, float]]:
    """``(mu, kg1)`` a triode passes its readings with: clear of the pinch-off
    ``Ia^(1/ex)`` is a plane over Ug1 and Ua, mu the ratio of its slopes.
    ``None`` where the readings make no such plane."""
    passing = ia >= _START_LEAST_SHARE * np.max(ia)
    plane = np.column_stack(
        [ug1[passing], ua[passing], np.ones(np.count_nonzero(passing))])
    slopes = np.linalg.lstsq(plane, ia[passing] ** (1.0 / _START_EX), rcond=None)[0]
    by_grid, by_anode = float(slopes[0]), float(slopes[1])
    if by_grid <= 0 or by_anode <= 0:
        return None
    mu = min(max(by_grid / by_anode, _START_MU_MIN), _START_MU_MAX)
    return mu, 2.0 / by_grid ** _START_EX


def _triode_starts(ua: np.ndarray, ug1: np.ndarray, ia: np.ndarray,
                   ref_koren: Optional["KorenParams"] = None) -> List[List[float]]:
    """Where a fit sets out from, ``[mu, ex, kg1, kp, kvb]`` each; the nearest
    of what they come to is the fit.

    A start must pass current at the readings: with every one of them below
    its pinch-off nothing it does changes the error, and the search ends where
    it began, content. The span of the grid over the anode voltage says little
    of mu — three curves a volt apart came out as a mu of 100 for a tube of 4
    — so the starts are read off the readings, and that of the span is one
    more."""
    starts = []
    read = _plane_of_a_triode(ua, ug1, ia)
    if read is not None:
        starts = [[read[0], _START_EX, read[1], share * read[0], _START_KVB]
                  for share in _START_KP_OVER_MU]
    by_span = abs(float(np.mean(ua)) / max(float(np.ptp(ug1)), 1.0))
    by_span = max(2.0, min(_START_MU_MAX, by_span))
    starts.append([by_span, 1.3, 200.0, 20.0, _START_KVB] if by_span < 8.0
                  else [by_span, 1.4, 1060.0, 600.0, _START_KVB])
    if ref_koren is not None:
        log.info("Koren fit: the reference set is a start too: "
                 "mu=%.1f Ex=%.2f Kg1=%.1f Kp=%.1f Kvb=%.1f", ref_koren.mu,
                 ref_koren.ex, ref_koren.kg1, ref_koren.kp, ref_koren.kvb)
        starts.append([ref_koren.mu, ref_koren.ex, ref_koren.kg1,
                       ref_koren.kp, ref_koren.kvb])
    return starts


def _triode_ranges(mu_start: float) -> Tuple[List[float], List[float]]:
    """The lowest and the highest [mu, ex, kg1, kp, kvb] of a fit that
    starts at this mu: a low one keeps mu and Kp of the result low."""
    if mu_start < 8.0:
        return ([1.5, 0.8, 10.0, 5.0, _TRIODE_KVB_MIN],
                [15.0, 3.5, 50000.0, 200.0, _TRIODE_KVB_MAX])
    if mu_start < 30.0:
        return ([2.0, 0.8, 10.0, 10.0, _TRIODE_KVB_MIN],
                [100.0, 3.5, 50000.0, 1000.0, _TRIODE_KVB_MAX])
    return ([2.0, 0.8, 10.0, 20.0, _TRIODE_KVB_MIN],
            [500.0, 3.5, 50000.0, 3000.0, _TRIODE_KVB_MAX])


def _fit_koren_scipy(ua: np.ndarray, ug1: np.ndarray, ia_meas: np.ndarray,
                     ref_koren: Optional["KorenParams"] = None,
                     warnings_out: Optional[List[Dict]] = None,
                     ) -> Tuple[np.ndarray, float, bool]:
    """Fit Koren triode model using scipy least_squares (TRF): ``(params,
    sum of the squared errors, converged)``, params as of
    :func:`_triode_starts`. ``warnings_out`` - takes what is wrong with it."""
    def errors(params: np.ndarray) -> np.ndarray:
        return _koren_ia(ua, ug1, *params) - ia_meas

    nearest, held_to = None, ((), ())
    for start in _triode_starts(ua, ug1, ia_meas, ref_koren):
        ranges = _triode_ranges(start[0])
        result = least_squares(
            # (a reference set may lie outside the ranges of its mu, e.g. an
            # exotic kg1: scipy takes no such start)
            errors, np.clip(start, *ranges),
            bounds=ranges,
            method="trf",
            max_nfev=5000,
        )
        if nearest is None or result.cost < nearest.cost:
            nearest, held_to = result, ranges
    check_fit_convergence(nearest, "koren scipy triode", log,
                          n_points=len(ua))
    if warnings_out is not None:
        warnings_out.extend(stopped_by_a_range(nearest.x, held_to, _OF_THE_FAMILY))
    return np.array(nearest.x), float(nearest.cost) * 2.0, bool(nearest.success)


# ─── THE FIT OF A PENTODE ─────────────────────────────────────────────

def _make_pentode_initial_guess(ug1: np.ndarray, ug2: np.ndarray,
                                ref_koren: Optional["KorenParams"] = None,
                                ) -> List[float]:
    """Build pentode initial guess [mu, ex, kg1, kp, kvb, kg2]."""
    if ref_koren is not None:
        kg2 = ref_koren.kg2 if ref_koren.kg2 else 4500.0
        log.info(
            "Using reference Koren params as initial guess: "
            "mu=%.1f Ex=%.2f Kg1=%.1f Kp=%.1f Kvb=%.1f Kg2=%.1f",
            ref_koren.mu, ref_koren.ex, ref_koren.kg1,
            ref_koren.kp, ref_koren.kvb, kg2,
        )
        return [ref_koren.mu, ref_koren.ex, ref_koren.kg1,
                ref_koren.kp, ref_koren.kvb, kg2]
    ug1_range = float(np.max(ug1) - np.min(ug1))
    ug2_mean = float(np.mean(ug2))
    mu0 = max(3.0, min(50.0, abs(ug2_mean / max(abs(ug1_range), 1.0))))
    return [mu0, 1.35, 890.0, 60.0, 24.0, 4500.0]


def _fit_pentode_scipy(ua: np.ndarray, ug1: np.ndarray, ug2: np.ndarray,
                       ia_meas: np.ndarray,
                       ig2_meas: Optional[np.ndarray] = None,
                       ref_koren: Optional["KorenParams"] = None,
                       warnings_out: Optional[List[Dict]] = None,
                       ) -> Tuple[np.ndarray, float, bool]:
    """Fit Koren pentode model using scipy least_squares (TRF): ``(params,
    sum of the squared errors, converged)``.

    Fits 6 parameters: mu, ex, kg1, kp, kvb, kg2.
    If ig2_meas is provided, combines Ia and Ig2 residuals.
    ``warnings_out`` - takes what is wrong with it.
    """
    def errors(params: np.ndarray) -> np.ndarray:
        mu, ex, kg1, kp, kvb, kg2 = params
        ia = _koren_ia_pentode(ua, ug1, ug2, mu, ex, kg1, kp, kvb)
        ig2 = None if ig2_meas is None else _koren_ig2_pentode(ug1, ug2, mu, ex, kg2)
        return errors_of_both_currents(ia, ia_meas, ig2, ig2_meas)

    result = least_squares(
        # (a reference set may lie outside the ranges)
        errors, np.clip(_make_pentode_initial_guess(ug1, ug2, ref_koren), *_PENTODE_RANGES),
        bounds=_PENTODE_RANGES,
        method="trf",
        max_nfev=8000,
    )
    check_fit_convergence(result, "koren scipy pentode", log,
                          n_points=len(ua), has_ig2=ig2_meas is not None)
    if warnings_out is not None:
        warnings_out.extend(stopped_by_a_range(
            result.x, _PENTODE_RANGES, _OF_THE_FAMILY_OF_A_PENTODE))
    return np.array(result.x), float(result.cost) * 2.0, bool(result.success)
