"""The distortion of one tube by a Chebyshev polynomial: HD2 to HDn.

The current over the drive is decomposed into a Chebyshev series; the identity
Tn(cos θ) = cos(nθ) makes its coefficients the harmonics of a sinusoidal input
("Kenny Peng — Chebyshev Polynomials and Harmonics" and "Clark — Nord Modular
book, Ch. 12", see SOURCES_INDEX.md).

Pure logic; no Qt.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from numpy.polynomial import chebyshev as series

from lm19.amplifier.constants import (
    CHEBYSHEV_BOUNDARY,
    CHEBYSHEV_EDGE_COVER,
    CHEBYSHEV_MIN_LEVELS,
    CHEBYSHEV_OVERFIT_RATIO,
    HD_METHOD_CHEBYSHEV,
    IMD_MIN_CROSSINGS,
    KEY_FEW_LEVELS,
    MAX_HARMONIC,
    MIN_B1_MA,
    MIN_CHEBYSHEV_HARMONIC,
    MIN_SWING_V,
)
from lm19.amplifier.crossings import find_intersections_model
from lm19.amplifier.figures import (
    KEY_CYCLE,
    StageFigures,
    _over_a_cycle,
    _power_of_the_peaks,
    _supply_and_efficiency,
    _with_the_screen,
    cut_off_share,
    stage_class,
)
from lm19.amplifier.loadlines import LoadLine
from lm19.amplifier.rest_point import _model_at_rest
from lm19.amplifier.signal_line import line_under_a_tone
from lm19.amplifier.stage_points import (
    KEY_LOAD_CURRENT,
    _between_the_crossings,
    interp_intersection,
    signal_current,
)
from lm19.amplifier.swing import (
    _five_ordinate_window,
    _swing_held,
    _swing_too_small,
)
from lm19.constants import MODEL_UA_MAX_DEFAULT_V, MODEL_UA_MIN_V

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol


def _chebyshev_nodes(count: int) -> np.ndarray:
    """The nodes of a Chebyshev fit of a stage that can be read anywhere in its
    swing, in shares of the half-swing: the cosines of even steps of the phase.
    An average over them is an average over the time."""
    return np.cos(np.pi * (np.arange(count) + 0.5) / count)


# Nodes enough for nine harmonics with a margin: 33 ≥ 2·9 + 1.
_CHEBYSHEV_NODES = _chebyshev_nodes(33)


# ─── The fit ─────────────────────────────────────────────────────────────

class ChebyshevFit(NamedTuple):
    """The series of a signal over the swing: its coefficients, the fundamental
    (mA), the harmonics in % of it by their keys, and THD."""

    coeffs: np.ndarray
    b1: float
    harmonics: Dict[str, float]
    thd: float

    def at(self, share: float) -> float:
        """The signal at this share of the half-swing from the bias, mA."""
        return float(series.chebval(share, self.coeffs))


def _chebyshev_decompose(
    u_fit: np.ndarray, ia_fit: np.ndarray, max_harmonic: int, least_ma: float,
) -> Optional[ChebyshevFit]:
    """The fit of every Chebyshev method, of one tube and of a pair, and the
    harmonics of it: ``HDn = |c_n / c_1| * 100%``, ``thd`` their root sum of
    squares.

    ``None`` when the fit is degenerate, or the fundamental does not exceed
    ``least_ma``: ``MIN_B1_MA`` for currents that were measured,
    ``MIN_SOLVED_B1_MA`` for solved ones.
    """
    try:
        coeffs = series.chebfit(u_fit, ia_fit, deg=max_harmonic)
    except (np.linalg.LinAlgError, ValueError):
        return None
    b1 = float(coeffs[1])
    if abs(b1) <= least_ma:
        return None
    harmonics = {f"hd{n}": abs(coeffs[n] / b1) * 100.0
                 for n in range(2, max_harmonic + 1)}
    return ChebyshevFit(
        coeffs, b1, harmonics, math.sqrt(sum(h ** 2 for h in harmonics.values())))


def _harmonics_allowed(n_points: int, asked: int = MAX_HARMONIC) -> int:
    """The highest harmonic of those ``asked`` for that a fit through
    ``n_points`` gives without following the noise of their readings."""
    return min(asked, max(2 * n_points // CHEBYSHEV_OVERFIT_RATIO,
                          MIN_CHEBYSHEV_HARMONIC))


def _chebyshev_window(u: np.ndarray) -> np.ndarray:
    """Mask of the points a fit over the swing window ``[-1, 1]`` uses:
    those inside it and just beyond its edges — and, at an edge no point
    covers, the nearest point beyond it.

    A point enters the fit at its OWN abscissa. Moved onto the edge it
    would keep the current of another drive voltage and bend the curve
    there — into harmonics the stage does not have. Measured levels sit
    on the edges only when the swing was chosen by them; the points of
    a stage with feedback, and any swing set by hand, do not.

    An edge is covered by a point within ``CHEBYSHEV_EDGE_COVER`` of it.
    Without one the polynomial would be read at the edge past the last
    point inside — far past it when the levels are sparse on the axis of
    the drive — and there it runs wherever its degree takes it: a cubic
    through four measured levels read a sixth of the distortion 5-point
    reads on them, the loop of a stage with 26 dB of feedback nearly
    twice the distortion of its circuit. The nearest point beyond such an
    edge joins the fit, and the edge is read between points.
    """
    window = np.abs(u) <= CHEBYSHEV_BOUNDARY
    for edge in (1.0, -1.0):
        reach = edge * u
        if np.any(window & (reach >= 1.0 - CHEBYSHEV_EDGE_COVER)):
            continue
        beyond = np.flatnonzero(reach > CHEBYSHEV_BOUNDARY)
        if beyond.size:
            window[beyond[np.argmin(reach[beyond])]] = True
    return window


class SwingOfAFit(NamedTuple):
    """The swing a polynomial is fitted over: the bias kept inside the drives
    read, V, the half-swing, V, the one asked for and whether it was cut to what
    they hold, the drives as shares of it from the bias, and which of them the
    fit takes (:func:`_chebyshev_window`)."""

    bias: float
    half_swing: float
    asked: Optional[float]
    cut: bool
    shares: np.ndarray
    taken: np.ndarray


def _swing_of_a_fit(
    drives: np.ndarray, ug1_bias: Optional[float], half_swing: Optional[float],
) -> Optional[SwingOfAFit]:
    """The swing of a fit through points at ``drives`` (ascending) — one rule for
    one tube and for a pair; ``None`` — the points hold no swing around the bias
    (the middle of them where none is given), or too few of them stand in it."""
    lowest, highest = drives[0], drives[-1]
    bias = ((lowest + highest) / 2.0 if ug1_bias is None
            else max(lowest, min(highest, ug1_bias)))
    if _swing_too_small(half_swing):
        return None
    asked = float(half_swing) if half_swing is not None and half_swing > 0 else None
    held, cut = _swing_held(half_swing, min(bias - lowest, highest - bias))
    if held < MIN_SWING_V:
        return None
    shares = (drives - bias) / held
    taken = _chebyshev_window(shares)
    if int(np.count_nonzero(taken)) < MIN_CHEBYSHEV_HARMONIC + 1:
        return None
    return SwingOfAFit(bias, held, asked, cut, shares, taken)


# ─── One tube ────────────────────────────────────────────────────────────

def compute_distortion_chebyshev(
    intersections: List[Dict],
    ug1_bias: Optional[float] = None,
    half_swing: Optional[float] = None,
    ub: Optional[float] = None,
    rest: Optional[Dict] = None,
    max_harmonic: int = MAX_HARMONIC,
) -> Optional[StageFigures]:
    """Chebyshev polynomial harmonic distortion analysis — HD2 through HDn.

    Best for measured data (10-30 points): no sampling artifacts,
    fits directly on measured intersections. A swing that holds fewer of
    them than ``CHEBYSHEV_MIN_LEVELS`` is read off the curve between them
    (:func:`_between_the_crossings`), its second and third harmonic; with next
    to none the result says how few there are (``KEY_FEW_LEVELS``).

    ``rest`` — as in :func:`compute_distortion`.
    """
    if len(intersections) < MIN_CHEBYSHEV_HARMONIC + 1:
        return None
    pts = sorted(intersections, key=lambda p: p["ug1"])
    swing = _swing_of_a_fit(np.array([p["ug1"] for p in pts]), ug1_bias, half_swing)
    if swing is None:
        return None
    bias, half_swing = swing.bias, swing.half_swing

    # the fitted signal is the LOAD current (see signal_current)
    signal = np.array([signal_current(p) for p in pts])
    levels = int(np.count_nonzero(np.abs(swing.shares) <= CHEBYSHEV_BOUNDARY))
    if levels < CHEBYSHEV_MIN_LEVELS:
        max_harmonic = MIN_CHEBYSHEV_HARMONIC
        fit = _chebyshev_decompose(
            _CHEBYSHEV_NODES, _between_the_crossings(swing.shares, signal)(_CHEBYSHEV_NODES),
            max_harmonic, MIN_B1_MA)
    else:
        taken = swing.shares[swing.taken]
        max_harmonic = _harmonics_allowed(len(taken), max_harmonic)
        fit = _chebyshev_decompose(taken, signal[swing.taken], max_harmonic, MIN_B1_MA)
    if fit is None:
        return None

    center, high, low = (interp_intersection(pts, at) for at in (
        bias, bias + half_swing, bias - half_swing))
    i_max, i_min = fit.at(1.0), fit.at(-1.0)
    pout_mw = abs(_power_of_the_peaks(i_max - i_min, abs(low["ua"] - high["ua"])))
    i_rest = fit.at(0.0)
    if any(KEY_LOAD_CURRENT in p for p in pts):
        # The polynomial describes the load current. The reported currents are
        # those of the ANODE (supply power, dissipation, plot): taken from the
        # points themselves.
        i_rest, i_max, i_min = center["ia"], high["ia"], low["ia"]
    # (the line under signal does not run through the rest point)
    ua_0, ia_0 = ((center["ua"], i_rest) if rest is None
                  else (rest["ua"], rest["ia"]))
    cycle = _over_a_cycle(pts, bias, half_swing)
    pdc_mw, eta_pct = _supply_and_efficiency(ub, cycle["ia_mean"], pout_mw)

    return {
        **fit.harmonics,
        "thd": fit.thd,
        "b1": fit.b1,
        "pout_mw": pout_mw,
        "ug1_0": bias, "ua_0": ua_0, "ia_0": ia_0,
        "ua_mean": cycle["ua_mean"], "ia_mean": cycle["ia_mean"],
        "amp_class": stage_class(cut_off_share(cycle["ia"], ia_0, min(i_max, i_min))),
        "i_max": i_max, "i_min": i_min,
        "ua_max": low["ua"], "ua_min": high["ua"],
        "half_swing": half_swing,
        "method": HD_METHOD_CHEBYSHEV,
        **({KEY_FEW_LEVELS: levels} if levels < IMD_MIN_CROSSINGS else {}),
        "manual_swing_clamped": swing.cut,
        "requested_half_swing": swing.asked,
        "max_harmonic": max_harmonic,
        "pdc_mw": pdc_mw, "eta_pct": eta_pct,
        "pa_signal_mw": None if pdc_mw is None else cycle["pa_signal_mw"],
        KEY_CYCLE: cycle[KEY_CYCLE],
    }


def compute_distortion_chebyshev_model(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    intersections: List[Dict],
    ug1_bias: float,
    half_swing: Optional[float] = None,
    *,
    ug2: float = 0.0,
    ua_range: Tuple[float, float] = (MODEL_UA_MIN_V, MODEL_UA_MAX_DEFAULT_V),
    ub: Optional[float] = None,
) -> Optional[StageFigures]:
    """The Chebyshev harmonics of a stage that has a MODEL.

    ``intersections`` — the stage at the measured levels — set the window,
    as they do for measured curves; the polynomial is fitted to the stage
    itself, at the nodes of the fit. Fitted to the crossings at a dozen
    measured levels it was another polynomial than the one of a dense set:
    one stage had two figures, in the panel and in the optimizer.
    """
    if _swing_too_small(half_swing):
        return None
    pts = sorted(intersections, key=lambda p: p["ug1"])
    window = (_five_ordinate_window(pts, ug1_bias, half_swing)
              if len(pts) >= 2 else None)
    if window is None:
        return None
    _center, swing, cut = window
    drives = ug1_bias + swing * np.concatenate(([-1.0, 0.0, 1.0], _CHEBYSHEV_NODES))
    line = line_under_a_tone(model, load_line, ug1_bias, swing, ug2)
    found = find_intersections_model(
        model, line, sorted({float(u) for u in drives}), ug2=ug2,
        ua_range=ua_range, ug1_bias=ug1_bias, solve_first=True)
    dist = compute_distortion_chebyshev(
        found, ug1_bias=ug1_bias, half_swing=swing, ub=ub,
        rest=_model_at_rest(model, line, ug1_bias, ug2))
    if dist is None:
        return None
    asked = None if half_swing is None or half_swing <= 0 else float(half_swing)
    return _with_the_screen(
        {**dist, "manual_swing_clamped": cut, "requested_half_swing": asked},
        found, model, ug2)
