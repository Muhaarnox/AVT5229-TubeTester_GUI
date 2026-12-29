"""The figures of a stage: the form of what a method tells of it, the readings
every method makes alike, and whether to trust them.

A result is a dict, and is read by its keys all over the program: by the panel,
the reports, the optimizer. What the keys hold is written here once
(``StageFigures``); a key two modules agree on has a name.

Pure logic; no Qt.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, TypedDict

import numpy as np

from lm19.amplifier.constants import (
    BEYOND_SCAN_SHARE_MAX,
    CLASS_B_CUT_OFF_SHARE,
    CUTOFF_IA_MA,
    CUTOFF_REST_SHARE,
    CUTOFF_SHARE_OF_LITTLE,
    KEY_GUESSED_SHARE,
    STAGE_CLASS_A,
    STAGE_CLASS_AB,
    STAGE_CLASS_B,
    THD_NOT_A_STAGE_PCT,
    UNTRUSTED_BEYOND_SCAN,
    UNTRUSTED_NOT_A_STAGE,
    UNTRUSTED_NOT_SOLVED,
)
from lm19.amplifier.stage_points import (
    KEY_GRID_CATHODE,
    KEY_SCREEN_CATHODE,
    _grid_voltage_array,
    grid_cathode_voltage,
)
from lm19.amplifier.swing import _CYCLE_SAMPLES, _swing_wave
from lm19.constants import PERCENT, TOPOLOGY_TRIODE
from lm19.tube_model_base import model_ig2_array

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol


# ─── The form of a result ────────────────────────────────────────────────

# The figures of a pair of two different tubes on their measured curves
# carry the rest current of tube B under this key (mA): each tube rests
# at its own point, and "the current per tube" of tube A says nothing of
# B's. Absent (None) for a pair of one tube.
KEY_IQ_TUBE_B = "iq_tube_b"
# ... and the least its current comes to under the signal: B is lowest
# where A is highest, at the other end of the swing.
KEY_I_MIN_TUBE_B = "i_min_tube_b"
# The share of the cycle one tube of a pair is cut off for (of two different
# tubes the one cut off for longer): what the class of the pair is read by.
KEY_CUT_OFF_SHARE = "cut_off_share"
# A cycle of the tube the figures are of (``Cycle``). What an electrode
# dissipates under the signal is read along it. Of tube B of two different
# ones, and the mean dissipation of its anode, mW, — under keys of their own.
KEY_CYCLE = "cycle"
KEY_CYCLE_TUBE_B = "cycle_tube_b"
KEY_PA_AVG_TUBE_B = "pa_avg_tube_b_mw"
# The same of the screens, in a row of a swing sweep of a pair.
KEY_PG2_AVG = "pg2_avg_mw"
KEY_PG2_AVG_TUBE_B = "pg2_avg_tube_b_mw"
# The mean anode current of tube B over the cycle, mA (``"ia_mean"`` is that of
# the tube the figures are of): what a meter in its lead shows under the signal.
KEY_IA_MEAN_TUBE_B = "ia_mean_tube_b"
# Volts by which a pair rests outside the scan of its curves (the farther
# of two different tubes), 0 inside it: the rest current is read along the
# continuation of the curves there.
KEY_REST_OUTSIDE_SCAN_V = "rest_outside_scan_v"
# What the result of a pair says of the current read below the lowest measured
# level of a tube, on its way to cut-off: how far the swing takes a tube there,
# 0 where all of it is measured; what the tube still carries on that level, as a
# share of the fundamental; whether that share is large enough for what was not
# measured to shape the figures.
KEY_TAIL_SPAN_V = "tail_span_v"
KEY_TAIL_SHARE = "tail_share"
KEY_TAIL_SHAPES_RESULT = "tail_shapes_result"


class Cycle(TypedDict, total=False):
    """A cycle of a tube at even steps of its phase: the grid against the
    cathode and the anode, V — and, of a model with a screen, the screen, V,
    and its current, mA."""

    ugk: List[float]
    ua: List[float]
    ug2k: List[float]
    ig2: List[float]


class StageFigures(TypedDict, total=False):
    """What a method tells of a stage at one swing.

    Every method gives the harmonics, the swing, the power and the currents;
    the rest is of the stage it reads — one tube, a pair — and of what it reads
    it by. A key that is not of the method is absent, not empty.
    """

    # the harmonics, % of the fundamental, and their root sum of squares;
    # hd3 is None where it was not read (``KEY_HD3_NOT_READ``)
    hd2: float
    hd3: Optional[float]
    hd4: float
    hd5: float
    hd6: float
    hd7: float
    hd8: float
    hd9: float
    thd: float
    hd3_not_read: bool
    few_levels: int             # measured levels in the swing, where they are few
    max_harmonic: int
    method: str                 # HD_METHOD_*, where the method names itself
    # the signal: its fundamental, mA, its power by the peaks and that of the
    # fundamental alone, mW, and whether it says nothing of the stage
    b1: float
    pout_mw: float
    pout_fund_mw: float
    insufficient_signal: bool
    # the drive, V: the bias, the half-swing read, the one asked for, whether it
    # was cut to what the levels hold, and the widest they hold (a pair)
    ug1_0: float
    half_swing: float
    requested_half_swing: Optional[float]
    manual_swing_clamped: bool
    swing_reach: float
    interpolated: bool          # some ordinate stands between the levels
    # the tube at rest, in the mean under the signal, and at the ends of the
    # swing, V and mA (of a pair ia_0, i_max and i_min are of the composite)
    ua_0: float
    ia_0: float
    ua_mean: float
    ia_mean: float
    ua_max: float
    ua_min: float
    i_max: float
    i_min: float
    pt_neg: Dict[str, float]
    pt_low_half: Dict[str, float]
    pt_center: Dict[str, float]
    pt_high_half: Dict[str, float]
    pt_pos: Dict[str, float]
    # what goes on over the cycle: the class, the power of the supply and the
    # share of it that comes out, %, the dissipation of the anode, mW
    amp_class: str
    pdc_mw: Optional[float]
    eta_pct: Optional[float]
    pa_signal_mw: Optional[float]
    pa_avg_mw: float
    cycle: Cycle
    # the solve of a method on a model: its samples, and those left open
    n_samples: int
    n_not_converged: int
    # a pair: the even harmonics its halves leave, each tube at rest and at its
    # lowest, the share of the cycle one is cut off for
    balance_error: float
    iq_per_tube: float
    i_min_per_tube: float
    cut_off_share: float
    iq_tube_b: Optional[float]
    i_min_tube_b: Optional[float]
    ia_mean_tube_b: float
    pa_avg_tube_b_mw: float
    cycle_tube_b: Cycle
    # ... on measured curves: what of it was not measured
    rest_outside_scan_v: float
    tail_span_v: float
    tail_share: float
    tail_shapes_result: bool
    anode_beyond_scan_v: float
    anode_beyond_scan_fraction: float
    anode_beyond_scan_significant: bool
    anode_guessed_fraction: float


# ─── Read alike by every method ──────────────────────────────────────────

# The power of a sine by its peak-to-peak current and voltage: the product of
# the two effective values, each a peak-to-peak one over 2·√2.
_PEAK_TO_PEAK_POWER = 8.0


def _power_of_the_peaks(current_ma: float, volts: float) -> float:
    """Output power, mW, of a signal of this peak-to-peak current in the load
    and voltage on it: exact for a sine, with the harmonics in it otherwise."""
    return current_ma * volts / _PEAK_TO_PEAK_POWER


def _power_into(swing_ma: float, load_kohm: float) -> float:
    """... of a signal of this peak-to-peak current in a load."""
    return _power_of_the_peaks(swing_ma, swing_ma * load_kohm)


def _supply_and_efficiency(
    ub: Optional[float], ia_mean: float, pout_mw: float,
) -> Tuple[Optional[float], Optional[float]]:
    """What the supply delivers under signal, mW — the mean current is what it
    feeds — and the share of it that comes out, percent."""
    if ub is None or ub <= 0 or ia_mean <= 0:
        return None, None
    pdc_mw = ub * ia_mean
    return pdc_mw, pout_mw / pdc_mw * PERCENT


def cut_off_below(i_rest: float) -> float:
    """The current, mA, below which a tube that rests at ``i_rest`` is cut
    off — one threshold for the class of a stage and for how far it can be
    driven in class A."""
    if i_rest <= 0:
        return CUTOFF_IA_MA
    return max(CUTOFF_REST_SHARE * i_rest, min(CUTOFF_IA_MA, CUTOFF_SHARE_OF_LITTLE * i_rest))


def cut_off_share(ia: np.ndarray, i_rest: float, i_min: float) -> float:
    """The share of the cycle a tube is cut off for, of its currents ``ia``
    at even steps of the phase. One that is cut off at its lowest alone
    (``i_min``), between two of the steps, is cut off for a part of one."""
    limit = cut_off_below(i_rest)
    share = float(np.mean(np.asarray(ia, dtype=float) < limit))
    return share if share > 0.0 or i_min >= limit else 1.0 / len(ia)


def stage_class(share: float) -> str:
    """Class of a stage by the share of the cycle its tube is cut off for
    (:func:`cut_off_share`) — one rule for every method."""
    if share <= 0.0:
        return STAGE_CLASS_A
    return STAGE_CLASS_B if share >= CLASS_B_CUT_OFF_SHARE else STAGE_CLASS_AB


def _harmonics_of_a_cycle(
    signal: np.ndarray, max_harmonic: int,
) -> Tuple[float, Dict[str, float], float]:
    """``(fundamental, harmonics in % of it by their keys, THD)`` of one whole
    cycle of a signal at even steps of its phase, by its spectrum."""
    magnitudes = np.abs(np.fft.rfft(signal)) * 2.0 / len(signal)
    b1 = float(magnitudes[1])
    harmonics = ({f"hd{n}": float(magnitudes[n]) / b1 * 100.0
                  for n in range(2, max_harmonic + 1)} if b1 > 0.0 else {})
    return b1, harmonics, math.sqrt(sum(h ** 2 for h in harmonics.values()))


def _over_a_cycle(
    pts: List[Dict], ug1_bias: float, half_swing: float,
) -> Dict:
    """A cycle of a single tone, read between the crossings ``pts`` (sorted
    by drive): the means of the anode voltage and current and of the power
    the anode dissipates (mW), the currents themselves and ``KEY_CYCLE``."""
    drives = [p["ug1"] for p in pts]
    at = ug1_bias + half_swing * _swing_wave(_CYCLE_SAMPLES)
    ua = np.interp(at, drives, [p["ua"] for p in pts])
    ia = np.interp(at, drives, [p["ia"] for p in pts])
    ugk = np.interp(at, drives, [grid_cathode_voltage(p) for p in pts])
    return {"ua_mean": float(np.mean(ua)), "ia_mean": float(np.mean(ia)),
            "pa_signal_mw": float(np.mean(ua * ia)), "ia": ia,
            KEY_CYCLE: {KEY_GRID_CATHODE: ugk.tolist(), "ua": ua.tolist()}}


def _cycle_of_a_model(
    model: "TubeModelProtocol", ua: np.ndarray, ug1: np.ndarray, ug2: float,
) -> Cycle:
    """``KEY_CYCLE`` of a tube solved on its model at these anode voltages
    and drives. The screen of a stage is where the stage holds it: behind a
    resistor with a capacitor it does not move, and does not stand at the level
    asked for either."""
    cycle: Cycle = {
        KEY_GRID_CATHODE: _grid_voltage_array(model, ua, ug1).tolist(),
        "ua": np.asarray(ua, dtype=float).tolist()}
    if getattr(model, "topology", TOPOLOGY_TRIODE) == TOPOLOGY_TRIODE:
        return cycle
    held = getattr(model, "screen_voltage", None)
    screen = np.broadcast_to(np.asarray(
        ug2 if held is None else held(ua, ug1), dtype=float), np.shape(ua))
    ig2 = np.maximum(model_ig2_array(model, ua, ug1, ug2), 0.0)
    if np.any(ig2 > 0.0):
        cycle.update(ug2k=screen.tolist(), ig2=ig2.tolist())
    return cycle


def _with_the_screen(
    dist: Optional[StageFigures], pts: List[Dict], model: "TubeModelProtocol",
    ug2: float,
) -> Optional[StageFigures]:
    """``dist`` of a stage read between its points ``pts`` on its model, with
    what the screen does over the cycle (``KEY_CYCLE``)."""
    if dist is None:
        return None
    pts = sorted(pts, key=lambda p: p["ug1"])
    drives = np.array([p["ug1"] for p in pts])
    at_points = _cycle_of_a_model(
        model, np.array([p["ua"] for p in pts]), drives, ug2)
    at = dist["ug1_0"] + dist["half_swing"] * _swing_wave(_CYCLE_SAMPLES)
    for key in (KEY_SCREEN_CATHODE, "ig2"):
        if key in at_points:
            dist[KEY_CYCLE][key] = np.interp(
                at, drives, at_points[key]).tolist()
    return dist


# ─── Whether to trust them ───────────────────────────────────────────────

def figures_not_to_trust(dist: StageFigures) -> str:
    """Why the figures of ``dist`` are not those of a working stage —
    one of ``UNTRUSTED_REASONS``; empty when they are.

    A stage whose circuit did not solve at part of the cycle (its
    "power" is that of the anode held at zero volts), harmonics larger
    than the fundamental, a pair whose signal was read for the larger
    part where its tubes were not measured. One rule for everything
    that shows or picks figures: the optimizer does not offer such a
    point, a sweep does not draw it, the panel says so above its
    figures.
    """
    if dist.get("n_not_converged", 0) > 0:
        return UNTRUSTED_NOT_SOLVED
    if dist["thd"] > THD_NOT_A_STAGE_PCT:
        return UNTRUSTED_NOT_A_STAGE
    if dist.get(KEY_GUESSED_SHARE, 0.0) > BEYOND_SCAN_SHARE_MAX:
        return UNTRUSTED_BEYOND_SCAN
    return ""
