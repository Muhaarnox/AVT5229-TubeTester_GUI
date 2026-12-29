"""Global negative feedback around one stage: its small-signal figures with the
loop closed around them, and its distortion with the loop SOLVED.

Dividing the distortion by the feedback factor holds for a small signal only: a
tube driven hard has less gain than at rest, the loop is then shallower than its
figure in decibels, and the quotient comes out several times too good.

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

from lm19.amplifier.constants import (
    DB_MULTIPLIER,
    DIST_ERR_SPARSE_DATA,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    KEY_HD3_NOT_READ,
    KEY_HD3_NOT_READ_OPEN,
    NFB_METHOD_CURVES,
    NFB_METHOD_MODEL,
    NFB_NA_NOT_SOLVED,
    NFB_NA_NO_FIGURES,
    NFB_NA_OUT_OF_REACH,
    NFB_NA_SPARSE,
)
from lm19.amplifier.chebyshev import compute_distortion_chebyshev
from lm19.amplifier.circuit_solver import (
    _DFT_NEWTON_MAX_ITER_SE,
    _load_current_of,
    _newton_solve_vec,
)
from lm19.amplifier.crossings import MeasuredStage
from lm19.amplifier.dft import compute_distortion_dft
from lm19.amplifier.figures import StageFigures
from lm19.amplifier.five_ordinates import FiveOrdinates, compute_distortion
from lm19.amplifier.loadlines import LoadLine
from lm19.amplifier.reasons import diagnose_distortion
from lm19.amplifier.signal_line import _signal_line
from lm19.amplifier.stage_params import damping_factor
from lm19.amplifier.stage_points import signal_current
from lm19.constants import EPS_COARSE
from lm19.tube_model_base import (
    model_ia_array,
    model_ig2_array,
    model_load_current,
    model_load_current_array,
)

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

# the grid is moved this far either way to read the gain at rest
_GAIN_PROBE_V = 0.01
# the drive of the closed loop is raised until its output is that of
# the open loop to this share, in at most this many solves
_SAME_OUTPUT_REL = 1e-4
_SAME_OUTPUT_MAX_SOLVES = 30


def _feedback_factor(feedback_db: float) -> float:
    """By how much the loop divides the small-signal gain."""
    return 10.0 ** (feedback_db / DB_MULTIPLIER)


def compute_nfb_effect(stage: Dict, nfb_db: float) -> Optional[Dict]:
    """Small-signal figures of ``stage`` (``compute_stage_params``) with
    global negative feedback of ``nfb_db`` around it.

    The loop is as deep as asked with the load of the stage in place:
    the gain falls by D = 10^(nfb_db/20). The output impedance falls by
    the depth of the same loop with the load taken OFF, where the stage
    amplifies (zout + load)/load times more ("Radiotron Designer's
    Handbook, 4th ed.", Ch. 7 Sect. 1(ii)E, see SOURCES_INDEX.md) — for
    a pentode behind a transformer many times D. A stage whose load is
    not known has its gain as it stands, and both fall by D.

    ``None`` — no negative feedback to speak of.
    """
    gain, zout, load = stage["gain"], stage["zout"], stage["load"]
    if nfb_db < 0 or gain <= 0:
        return None
    depth = _feedback_factor(nfb_db)
    gain_closed = gain / depth
    unloaded = 1.0 if load is None else (zout + load) / load
    zout_closed = zout / (1.0 + (depth - 1.0) * unloaded)
    return {
        "nfb_db": nfb_db,
        "gain_closed": gain_closed,
        "gain_closed_db": DB_MULTIPLIER * math.log10(
            max(gain_closed, EPS_COARSE)),
        "zout_closed": zout_closed,
        "df_closed": damping_factor(load, zout_closed),
    }


def _fundamental(dist: StageFigures) -> float:
    """Fundamental of the signal current of a distortion result: the
    one a method reports, or the one its five ordinates stand for."""
    if "b1" in dist:
        return float(dist["b1"])
    return FiveOrdinates(*(signal_current(dist[key]) for key in (
        "pt_neg", "pt_low_half", "pt_center", "pt_high_half", "pt_pos"))).fundamental


def _closed_loop_figures(
    open_loop: StageFigures, closed: StageFigures, open_swing: float, drive: float,
    method: str,
) -> Dict:
    """What a solved loop tells: the harmonics with feedback beside THD without
    it, at the drive that gives the same output."""
    return {
        **{key: value for key, value in closed.items()
           if key.startswith("hd")},
        "thd": closed["thd"],
        "thd_open": open_loop["thd"],
        # the figure without the loop says what it is made of itself
        KEY_HD3_NOT_READ_OPEN: bool(open_loop.get(KEY_HD3_NOT_READ)),
        "drive": drive,
        "half_swing_open": open_swing,
        # by how much the loop divides the gain AT THIS swing
        "depth_db": DB_MULTIPLIER * math.log10(drive / open_swing),
        "method": method,
    }


# ─── On a tube model ─────────────────────────────────────────────────────

class _FeedbackLoop:
    """A stage with a share of its anode swing returned to its grid.

    The anode of a single stage falls when its grid rises, so adding
    ``beta`` of the anode's departure from rest to the drive is negative
    feedback: the grid gets ``drive + beta·(Ua − Ua_rest)``. One stage,
    no phase shift: what a loop does to the shape of the signal, not
    whether it is stable.
    """

    def __init__(self, stage: "TubeModelProtocol", beta: float,
                 ua_rest: float) -> None:
        self._stage = stage
        self._beta = beta
        self._ua_rest = ua_rest

    def __getattr__(self, name: str) -> object:
        # whatever else is asked of the stage (its name, its topology)
        return getattr(self._stage, name)

    def _grid(self, ua: object, ug1: object) -> object:
        return ug1 + self._beta * (ua - self._ua_rest)

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return float(self._stage.ia(ua, self._grid(ua, ug1), ug2))

    def ia_array(self, ua: np.ndarray, ug1: np.ndarray,
                 ug2: float = 0.0) -> np.ndarray:
        ua = np.asarray(ua, dtype=float)
        return model_ia_array(self._stage, ua, self._grid(ua, ug1), ug2)

    def ig2(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return float(self._stage.ig2(ua, self._grid(ua, ug1), ug2))

    def ig2_array(self, ua: np.ndarray, ug1: np.ndarray,
                  ug2: float = 0.0) -> np.ndarray:
        ua = np.asarray(ua, dtype=float)
        return model_ig2_array(self._stage, ua, self._grid(ua, ug1), ug2)

    def load_current(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return model_load_current(self._stage, ua, self._grid(ua, ug1), ug2)

    def load_current_array(self, ua: np.ndarray, ug1: np.ndarray,
                           ug2: float = 0.0) -> np.ndarray:
        ua = np.asarray(ua, dtype=float)
        return model_load_current_array(
            self._stage, ua, self._grid(ua, ug1), ug2)


def _anode_gain(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    ug1_bias: float,
    ug2: float,
) -> float:
    """Small-signal gain of the stage from its drive to its anode, in
    the coordinates the circuit is solved in — the gain the feedback
    share is counted against. 0.0 — the rest point did not solve."""
    on_line, near = _signal_line(model, load_line, ug1_bias, ug2)
    probe = np.array([ug1_bias - _GAIN_PROBE_V, ug1_bias + _GAIN_PROBE_V])
    ua, not_converged, _residual = _newton_solve_vec(
        _load_current_of(model, ug2), on_line, probe, near(probe),
        _DFT_NEWTON_MAX_ITER_SE)
    if not_converged or not np.all(np.isfinite(ua)):
        return 0.0
    return abs(float(ua[1] - ua[0])) / (2.0 * _GAIN_PROBE_V)


def compute_closed_loop_model(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    ug1_bias: float,
    half_swing: float,
    feedback_db: float,
    ug2: float = 0.0,
    ub: Optional[float] = None,
) -> Optional[Dict]:
    """Distortion of a stage with ``feedback_db`` of global negative
    feedback around it — the loop solved, not estimated.

    The feedback share is the one that divides the small-signal gain of
    the stage by the factor asked for. The loop is then solved sample by
    sample on the model (the solver of the DFT), and its drive is raised
    until its output — the fundamental of the load current — is that of
    the stage without feedback at ``half_swing``: distortion with and
    without feedback is compared at the same output.

    ``None`` — the stage or the loop did not solve.
    """
    solved: List[np.ndarray] = []
    open_loop = compute_distortion_dft(
        model, load_line, ug1_bias, half_swing, ug2=ug2, ub=ub,
        anode_out=solved)
    if open_loop is None or open_loop.get("n_not_converged"):
        return None
    gain = _anode_gain(model, load_line, ug1_bias, ug2)
    if gain <= 0.0:
        return None
    factor = _feedback_factor(feedback_db)
    loop = _FeedbackLoop(model, (factor - 1.0) / gain, open_loop["ua_0"])
    drive = half_swing * factor
    for _ in range(_SAME_OUTPUT_MAX_SOLVES):
        # Every sample is solved from where the anode last stood: first
        # the stage without the loop at the same output (the loop changes
        # the shape of that wave, not its size), then the previous drive.
        # The loop drives the grid up as the anode rises, and far up —
        # tens of volts positive, where a screen behind its resistor
        # collapses — the circuit equation has roots of no real stage;
        # the middle of the line lies among them.
        closed = compute_distortion_dft(
            loop, load_line, ug1_bias, drive, ug2=ug2, ub=ub,
            ua_start=solved[-1], anode_out=solved)
        if closed is None or closed.get("n_not_converged"):
            return None
        ratio = open_loop["b1"] / closed["b1"]
        if abs(ratio - 1.0) < _SAME_OUTPUT_REL:
            return _closed_loop_figures(
                open_loop, closed, half_swing, drive, NFB_METHOD_MODEL)
        drive *= ratio
    log.warning(
        "closed loop: the drive for the output of the open loop was not "
        "found in %d solves (ug1_bias=%.2f, half_swing=%.2f, %.1f dB)",
        _SAME_OUTPUT_MAX_SOLVES, ug1_bias, half_swing, feedback_db)
    return None


# ─── On measured curves ──────────────────────────────────────────────────

def compute_closed_loop_curves(
    intersections: List[Dict],
    ug1_bias: float,
    half_swing: float,
    feedback_db: float,
    gain: float,
    method: str = HD_METHOD_5POINT,
    ub: Optional[float] = None,
    stage: Optional[MeasuredStage] = None,
) -> Tuple[Optional[Dict], Optional[str]]:
    """``(distortion with feedback, why there is none)`` of a stage read
    off its crossings with the measured curves.

    ``stage`` — the stage they are of, where a signal moves its line: with
    the loop and without it the mean current is another, and the crossings
    are read off the line of each.

    A measured level is a voltage AT THE GRID. With a share of the anode
    swing returned to the grid, the input that puts the grid on that
    level is higher by the share of the anode's departure from rest: the
    crossings are referred to the input, and the method that read the
    stage without feedback reads it again there — at the drive that
    gives the same output. ``gain`` is the small-signal gain of the
    stage to its anode; the feedback share divides it by the factor
    asked for.

    A reading that jumps with the drive may find no drive with the same
    output at all: one crossing more inside the window raises the degree
    of the Chebyshev fit, and the output it reads steps over the one
    wanted. Such a loop is read by 5-point, with feedback and without it
    alike, and the figures name the method that could not
    (``fallback_from``). The limits of the levels themselves (they end
    before the drive, too few stand inside it) hold for 5-point too and
    are told as they are.
    """
    loop, why = _closed_loop_read_by(
        method, intersections, ug1_bias, half_swing, feedback_db, gain, ub,
        stage)
    if why != NFB_NA_NOT_SOLVED or method == HD_METHOD_5POINT:
        return loop, why
    retried, _why = _closed_loop_read_by(
        HD_METHOD_5POINT, intersections, ug1_bias, half_swing, feedback_db,
        gain, ub, stage)
    if retried is None:
        return None, why
    log.warning(
        "closed loop on the curves: %s found no drive with the same "
        "output (ug1_bias=%.2f, half_swing=%.2f, %.1f dB) — read by "
        "5-point", method, ug1_bias, half_swing, feedback_db)
    return dict(retried, fallback_from=method), None


def _closed_loop_read_by(
    method: str,
    intersections: List[Dict],
    ug1_bias: float,
    half_swing: float,
    feedback_db: float,
    gain: float,
    ub: Optional[float],
    stage: Optional[MeasuredStage] = None,
) -> Tuple[Optional[Dict], Optional[str]]:
    """The loop of :func:`compute_closed_loop_curves` read by ``method``,
    with feedback and without it."""
    reader = (compute_distortion_chebyshev if method == HD_METHOD_CHEBYSHEV
              else compute_distortion)
    at_rest = None if stage is None else stage.rest
    if stage is not None:
        intersections = stage.crossings_under(half_swing)
    open_loop = reader(intersections, ug1_bias=ug1_bias,
                       half_swing=half_swing, ub=ub, rest=at_rest)
    if open_loop is None or gain <= 0.0:
        return None, NFB_NA_NO_FIGURES
    open_swing = open_loop["half_swing"]
    wanted = _fundamental(open_loop)
    factor = _feedback_factor(feedback_db)
    beta = (factor - 1.0) / gain
    rest = open_loop["ua_0"]

    def refer(crossings: List[Dict]) -> List[Dict]:
        return [dict(p, ug1=p["ug1"] - beta * (p["ua"] - rest))
                for p in crossings]

    drive = open_swing * factor
    for _ in range(_SAME_OUTPUT_MAX_SOLVES):
        referred = (refer(intersections) if stage is None
                    else stage.crossings_under(drive, refer=refer))
        closed = reader(referred, ug1_bias=ug1_bias, half_swing=drive, ub=ub,
                        rest=at_rest)
        if closed is None:
            return None, _why_no_figures_with_feedback(
                referred, ug1_bias, drive)
        ratio = wanted / _fundamental(closed)
        held = bool(closed.get("manual_swing_clamped"))
        if held and ratio > 1.0 + _SAME_OUTPUT_REL:
            # the levels end before the drive the same output needs
            return None, NFB_NA_OUT_OF_REACH
        if not held and abs(ratio - 1.0) < _SAME_OUTPUT_REL:
            return _closed_loop_figures(
                open_loop, closed, open_swing, drive,
                NFB_METHOD_CURVES), None
        drive = closed["half_swing"] * ratio
    return None, NFB_NA_NOT_SOLVED


def _why_no_figures_with_feedback(
    referred: List[Dict], ug1_bias: float, drive: float,
) -> str:
    """Why the method of the stage read nothing off the crossings
    referred to the input at ``drive`` — one of ``NFB_NA_REASONS``.

    A drive past the levels is held to them and still read (the caller
    tells that case by the hold), and the bias keeps its place among the
    levels (referring them to the input only moves them apart), so a
    reading refused outright is one with too few levels inside the
    drive. The loop moves every level by its share of the anode swing:
    on the input axis they stand about as many times farther apart as
    the drive is larger, and — the stage compressing a little — the two
    that closed the swing without feedback fall just outside the drive
    with it. A smaller swing only leaves fewer of them inside.
    """
    why = diagnose_distortion(referred, ug1_bias=ug1_bias, half_swing=drive)
    return NFB_NA_SPARSE if why == DIST_ERR_SPARSE_DATA else NFB_NA_NOT_SOLVED
