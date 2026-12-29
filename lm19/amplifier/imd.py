"""Two-tone intermodulation (SMPTE) of one tube on its load.

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np

from lm19.amplifier.constants import (
    CHEBYSHEV_BOUNDARY,
    IMD_A1_FRACTION,
    IMD_A2_FRACTION,
    IMD_F1_HZ,
    IMD_F2_HZ,
    IMD_METHOD_CURVES,
    IMD_METHOD_MODEL,
    IMD_MIN_CROSSINGS,
    MIN_SOLVED_B1_MA,
    MIN_SWING_V,
)
from lm19.amplifier.circuit_solver import (
    _DFT_NEWTON_MAX_ITER_SE,
    _load_current_of,
    _newton_solve_vec,
)
from lm19.amplifier.crossings import MeasuredStage
from lm19.amplifier.loadlines import LoadLine
from lm19.amplifier.signal_line import _signal_line, line_under_signal
from lm19.amplifier.stage_points import _between_the_crossings, signal_current
from lm19.amplifier.swing import _five_ordinate_window, _swing_too_small
from lm19.constants import PERCENT

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)


# The two tones over their common period: whole cycles of both, so the
# spectrum has no leakage. The stage is solved without memory — the
# figures depend on the ratio of the amplitudes, not on the frequencies.
_IMD_BASE_HZ = math.gcd(int(IMD_F1_HZ), int(IMD_F2_HZ))
_IMD_BIN_F1 = int(IMD_F1_HZ) // _IMD_BASE_HZ
_IMD_BIN_F2 = int(IMD_F2_HZ) // _IMD_BASE_HZ
# samples of the common period: over twenty to a cycle of the high tone
_IMD_SAMPLES = 8192
# ... and every so many of them give its mean current: an odd step, or they
# would fall on the same phases of the high tone
_IMD_MEAN_STEP = 9


def _two_tone_wave() -> np.ndarray:
    """One common period of the two tones as a share of the half-swing:
    the low tone and the high one 4 : 1, their sum within ±1."""
    phase = 2.0 * np.pi * np.arange(_IMD_SAMPLES) / _IMD_SAMPLES
    return (IMD_A1_FRACTION * np.cos(_IMD_BIN_F1 * phase)
            + IMD_A2_FRACTION * np.cos(_IMD_BIN_F2 * phase))


def _imd_figures(signal: np.ndarray) -> Optional[Dict[str, object]]:
    """SMPTE intermodulation of the response to :func:`_two_tone_wave`: how
    deep the low tone modulates the high one, in percent — "SMPTE RP 120-2005
    — Measurement of Intermodulation Distortion in Analog Audio Systems", see
    SOURCES_INDEX.md. A tone modulated by a share m has two side tones of m/2
    each: so both of an order are counted, those one low tone away (second
    order) and those two away (third order), over the high tone. ``None`` —
    the high tone did not come through."""
    spectrum = np.abs(np.fft.rfft(signal)) * 2.0 / len(signal)
    carrier = float(spectrum[_IMD_BIN_F2])
    if not math.isfinite(carrier) or carrier < MIN_SOLVED_B1_MA:
        return None

    def side_tones(order: int) -> float:
        away = order * _IMD_BIN_F1
        return float(spectrum[_IMD_BIN_F2 - away] + spectrum[_IMD_BIN_F2 + away])

    imd2 = side_tones(1) / carrier * PERCENT
    imd3 = side_tones(2) / carrier * PERCENT
    return {"imd2": imd2, "imd3": imd3,
            "imd_total": math.hypot(imd2, imd3)}


def compute_imd_model(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    ug1_bias: float,
    half_swing: float,
    ug2: float = 0.0,
) -> Optional[Dict]:
    """SMPTE two-tone intermodulation of a stage that has a model.

    The two tones — their sum peaking at ``half_swing`` — drive the
    stage, and its circuit is solved at every sample the way the DFT
    solves a single tone: the same line, the same solver, the load
    current as the signal. ``None`` — the swing is too small, the
    circuit did not solve at every sample, or the high tone did not
    come through: figures of a partly solved cycle are not figures.
    """
    if half_swing < MIN_SWING_V:
        return None
    drive = ug1_bias + half_swing * _two_tone_wave()
    line = line_under_signal(
        model, load_line, ug1_bias, drive[::_IMD_MEAN_STEP], ug2)
    on_line, near = _signal_line(model, line, ug1_bias, ug2)
    load_current = _load_current_of(model, ug2)
    ua, not_converged, max_residual_ma = _newton_solve_vec(
        load_current, on_line, drive, near(drive), _DFT_NEWTON_MAX_ITER_SE)
    il = np.maximum(0.0, load_current(ua, drive))
    if not_converged or not np.all(np.isfinite(il)):
        log.warning(
            "two-tone solve: %d of %d samples did not solve (max residual "
            "%.3g mA, ug1_bias=%.2f, half_swing=%.2f) — no IMD figures",
            not_converged, len(drive), max_residual_ma, ug1_bias,
            half_swing)
        return None
    figures = _imd_figures(il)
    if figures is None:
        # every sample solved, to a load current that carries no high
        # tone: a model whose current dies over the swing (a grid current
        # it was never fitted for, swallowing the anode current past
        # zero grid volts) — not a stage without distortion
        log.warning(
            "two-tone solve: the high tone did not come through (load "
            "current %.3g..%.3g mA, ug1_bias=%.2f, half_swing=%.2f) — no "
            "IMD figures", float(il.min()), float(il.max()), ug1_bias,
            half_swing)
        return None
    return {**figures, "half_swing": float(half_swing),
            "method": IMD_METHOD_MODEL}


def compute_imd(
    intersections: List[Dict],
    ug1_bias: Optional[float] = None,
    half_swing: Optional[float] = None,
) -> Optional[Dict]:
    """SMPTE two-tone intermodulation of a stage read off its crossings
    with the measured curves.

    The two tones — their sum peaking at the half-swing — are passed
    through the transfer characteristic of the stage, load current
    against drive, as the crossings give it
    (:func:`_between_the_crossings`). The window is that of the five
    ordinates (the bias itself in the middle, the swing held to the widest
    symmetric one the crossings leave), so the crossings always enclose the
    swing; an unset swing is that widest one.

    A polynomial fitted to the crossings is not the characteristic: a
    cubic through the four inside a swing ran past the last of them to
    the end of the swing (IMD2 a quarter of the truth), and one fitted
    over a dozen levels of a wide swing bent the second order by half.

    ``None`` — fewer than ``IMD_MIN_CROSSINGS`` crossings inside the
    swing (between so few the interpolation, not the tube, sets the
    second and third order), a swing set too small, or no window around
    the bias.
    """
    if len(intersections) < IMD_MIN_CROSSINGS:
        return None
    if _swing_too_small(half_swing):
        return None

    pts = sorted(intersections, key=lambda p: p["ug1"])
    window = _five_ordinate_window(pts, ug1_bias, half_swing)
    if window is None:
        return None
    center, swing, _cut = window

    # in shares of the half-swing; the signal is the LOAD current
    drive = (np.array([p["ug1"] for p in pts]) - center["ug1"]) / swing
    current = np.array([signal_current(p) for p in pts])
    inside = np.abs(drive) <= CHEBYSHEV_BOUNDARY
    if int(inside.sum()) < IMD_MIN_CROSSINGS:
        return None
    signal = _between_the_crossings(drive, current)(_two_tone_wave())
    if not np.all(np.isfinite(signal)):
        return None

    figures = _imd_figures(signal)
    if figures is None:
        return None
    return {**figures, "half_swing": float(swing),
            "method": IMD_METHOD_CURVES, "levels": int(inside.sum())}


def compute_imd_on_curves(
    points: List[Dict],
    load_line: LoadLine,
    ug1_bias: float,
    half_swing: float,
    ug2_filter: Optional[float] = None,
) -> Optional[Dict]:
    """:func:`compute_imd` of a stage on its measured curves, on the line the
    two tones leave it on."""
    stage = MeasuredStage(points, load_line, ug1_bias, ug2_filter)
    return compute_imd(
        stage.crossings_under(
            half_swing, wave=_two_tone_wave()[::_IMD_MEAN_STEP]),
        ug1_bias=ug1_bias, half_swing=half_swing)
