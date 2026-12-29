"""What the panel shows of a stage beside its distortion: its headroom, its gain
and output impedance, two tones through it, a loop around it, what its screens
take - and what its windings, the resistor in the lead of its screen or a load
on its cathode do, in the terms of whoever builds it.

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lm19.amp_figures import figures_of
from lm19.amp_pair import screen_feed
from lm19.amp_result import (
    WARN_COUPLING_NEEDS_MODEL,
    WARN_COUPLING_NOT_APPLICABLE,
    WARN_DFT_NEWTON_NOT_CONVERGED,
    WARN_GM_ONE_SIDED,
    WARN_PA_AVG_NOT_CONVERGED,
    WARN_RA_UNRESOLVED,
    WARN_SCREEN_CURRENT_OFF,
    WARN_SCREEN_CURRENT_UNKNOWN,
    WARN_SCREEN_OUTSIDE_MEASURED,
    WARN_SCREEN_POWER_UNKNOWN,
    WARN_SCREEN_RESISTOR_NEEDS_MODEL,
    WARN_SCREEN_RESISTOR_NOT_APPLICABLE,
    WARN_STAGE_LATCHES,
    WARN_UG2_FILTER_EMPTY,
    WARN_UG2_FILTER_OTHER_LEVEL,
    WARN_ZOUT_NEGATIVE,
    SourceResult,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    IMD_NA_FEW_LEVELS,
    IMD_NA_FEW_LEVELS_HELD,
    IMD_NA_NO_FIGURES,
    IMD_NA_NOT_SOLVED,
    MIN_SWING_V,
    NFB_CIRCUITS,
    NFB_NA_NOT_SOLVED,
    NFB_NA_WINDINGS,
    Q_WINDOW_UA_V,
    Q_WINDOW_UG1_V,
)
from lm19.amplifier.crossings import find_intersections_model, with_the_rest_point
from lm19.amplifier.feedback import (
    compute_closed_loop_curves,
    compute_closed_loop_model,
    compute_nfb_effect,
)
from lm19.amplifier.figures import (
    KEY_CYCLE,
    KEY_CYCLE_TUBE_B,
    KEY_IQ_TUBE_B,
    KEY_PA_AVG_TUBE_B,
    StageFigures,
)
from lm19.amplifier.imd import compute_imd_model, compute_imd_on_curves
from lm19.amplifier.loadlines import CathodeFollowerLoadLine
from lm19.amplifier.stage_params import (
    KEY_GM_ONE_SIDED,
    KEY_RA_UNRESOLVED,
    SCREEN_RESISTOR_CIRCUITS,
    TRANSFORMER_CIRCUITS,
    CoupledStageModel,
    StageParameters,
    compute_stage_params,
    stage_latches,
    stage_rest_voltage,
)
from lm19.amplifier.stage_points import grid_cathode_voltage, interp_intersection
from lm19.amplifier.sweeps import (
    Headroom,
    ScreensFn,
    TubeScreen,
    compute_headroom,
    compute_pa_avg,
)
from lm19.amplifier.swing import _five_ordinate_window
from lm19.amplifier.tube_curves import ug2_filter_mixes_levels
from lm19.analysis import MeasuredSrk, grid_levels, on_zone_screen, zone_centre
from lm19.constants import MAX_RA_KOHM, MW_PER_W, UG2_ZONE_TOLERANCE
from lm19.plotting.grids import reads_a_screen, screen_levels
from lm19.protocol import IA_NOISE_200MA

if TYPE_CHECKING:
    from lm19.amp_stage import Stage

log = logging.getLogger(__name__)

# A swing at this share of the widest the crossings leave, or above, is
# that widest one (the two are the same number but for rounding).
_HELD_SWING_SHARE = 1.0 - 1e-9
# A model is told of that gives the screen a current off the measured one by
# more than this share of it - of a current the tester reads better than that.
_SCREEN_CURRENT_OFF_SHARE = 0.20
_SCREEN_CURRENT_TOLD_MA = IA_NOISE_200MA / _SCREEN_CURRENT_OFF_SHARE


# ─── The stage as it was asked for ───────────────────────────────────────

def coupling_warnings(stage: "Stage") -> List[Dict]:
    """What of the windings and the screen resistor asked for the stage is
    computed without, and a screen current its model does not know."""
    params, model = stage.params, stage.model
    out: List[Dict] = []
    if ((params.ul_tap or params.cathode_winding)
            and params.circuit not in TRANSFORMER_CIRCUITS):
        log.warning(
            "screen tap / cathode winding requested for circuit %r, "
            "which has no transformer winding — ignored", params.circuit)
        out.append({"code": WARN_COUPLING_NOT_APPLICABLE})
    elif stage.windings_dropped and stage.asked.has_windings:
        log.warning(
            "screen tap / cathode winding requested, but there is no "
            "tube model of a matched pair to apply them to — ignored")
        out.append({"code": WARN_COUPLING_NEEDS_MODEL})
    if params.screen_resistor and stage.has_its_own_screen:
        if params.circuit not in SCREEN_RESISTOR_CIRCUITS:
            log.warning(
                "screen resistor requested for a cathode follower, "
                "where it is not computed — ignored")
            out.append({"code": WARN_SCREEN_RESISTOR_NOT_APPLICABLE})
        elif stage.windings_dropped:
            log.warning(
                "screen resistor requested, but there is no tube "
                "model to compute the screen behind it — ignored")
            out.append({"code": WARN_SCREEN_RESISTOR_NEEDS_MODEL})
    if isinstance(model, CoupledStageModel) and (
            model.kappa != 0.0 or model.screen_resistor > 0.0):
        # A pentode model that describes its screen current reports
        # some with the grid at cathode potential. None there means
        # the screen share of the load current is silently zero —
        # and a screen resistor drops nothing.
        if model.base_model.ig2(params.ub, 0.0, stage.ug2) <= 0.0:
            log.warning(
                "model %r reports no screen current — the screen "
                "share of the load current is missing",
                getattr(model, "name", "?"))
            out.append({"code": WARN_SCREEN_CURRENT_UNKNOWN})
    return out


def screen_level_warnings(stage: "Stage") -> List[Dict[str, object]]:
    """What is said of a stage computed at another screen level than the one
    asked for: the series was not measured at that one, and the figures are of
    the nearest it was measured at (``AmplifierEngine.screen_of_the_stage``).
    A level handed in that holds no point (``ug2_filter_mixes_levels``) leaves
    the levels mixed where the series has several; where it has one, the
    figures are of that one, and nothing is mixed."""
    asked, level = stage.params.ug2_asked, stage.params.ug2_filter
    if asked is None:
        if not ug2_filter_mixes_levels(stage.points, level):
            return []
        levels = screen_levels(stage.points)
        if len(levels) != 1:
            return [{"code": WARN_UG2_FILTER_EMPTY, "ug2": level}]
        asked, level = level, levels[0]
    return [{"code": WARN_UG2_FILTER_OTHER_LEVEL, "ug2": asked, "level": level}]


# ─── Headroom, gain, output impedance ────────────────────────────────────

def headroom_of(stage: "Stage") -> Optional[Headroom]:
    """How far the stage is driven before it clips (:func:`compute_headroom`)."""
    return compute_headroom(
        stage.crossings, stage.bias,
        crossing=_read_on_its_model(stage),
        # (the curves of a model do not end)
        levels=([] if stage.model is not None
                else grid_levels(stage.points_at_its_screen)))


def _read_on_its_model(
    stage: "Stage",
) -> Optional[Callable[[float], Optional[Dict]]]:
    """How a stage is read between the levels its tube was measured at: at any
    drive, on its model; ``None`` without one."""
    if stage.model is None:
        return None

    def at(drive: float) -> Optional[Dict]:
        found = find_intersections_model(
            stage.model, stage.line, [drive], ug2=stage.ug2,
            ug1_bias=stage.bias, solve_first=True)
        return found[0] if found else None

    return at


def parameters_of(
    stage: "Stage",
) -> Tuple[Optional[StageParameters], Optional[MeasuredSrk]]:
    """The gain and the output impedance of the stage, with the slopes of the
    tube they come of (its model has the first word on them), and the S/R/K
    measured at its rest point, which these slopes are compared with."""
    measured = _srk_at_rest(stage)
    return compute_stage_params(
        with_the_rest_point(stage.crossings, stage.model, stage.line, stage.bias, stage.ug2),
        stage.line, ug1_bias=stage.bias,
        srk=(None if measured is None
             else {"s": measured.s, "r": measured.r, "k": measured.k}),
        points=stage.points_at_its_screen, model=stage.model,
        model_ug2=stage.ug2, coupling=stage.coupling,
        recorded_mode=stage.recorded_mode), measured


def _srk_at_rest(stage: "Stage") -> Optional[MeasuredSrk]:
    """The S/R/K measured on the tube of the stage where it rests: the
    middle of their zone — the point they stand for — is as near to the
    rest point as a reading has to be to be taken for one of it
    (``Q_WINDOW_UA_V``, ``Q_WINDOW_UG1_V``), and their screen stood where
    that of the stage does. At another point the tube has another S and
    another R: they are no check of these."""
    rest = (interp_intersection(stage.crossings, stage.bias)
            if stage.measured_srk else None)
    if rest is None or stage.params.screen_resistor:
        # (behind a resistor the screen is at no level it was measured at)
        return None
    feed = screen_feed(stage.points, stage.params.ug2_filter, stage.recorded_mode)
    at_rest = {"ua": rest["ua"],
               "ug2": feed.at(rest["ua"]) if feed is not None else None}
    for srk in stage.measured_srk:
        ua, ug1 = zone_centre(srk.zone)
        if (abs(ua - rest["ua"]) <= Q_WINDOW_UA_V
                and abs(ug1 - stage.bias) <= Q_WINDOW_UG1_V
                and (srk.zone.is_triode or at_rest["ug2"] is not None)
                and on_zone_screen(at_rest, srk.zone)):
            return srk
    return None


def parameter_warnings(
    stage: "Stage", parameters: Optional[StageParameters],
) -> List[Dict]:
    """What is to be said of ``parameters`` of the stage: slopes the measured
    curves could not give, an internal resistance a screen winding in anti-phase
    has made negative, a load the stage latches on."""
    out: List[Dict] = []
    if parameters:
        if parameters.get(KEY_GM_ONE_SIDED):
            log.warning(
                "the transconductance is read off measured curves on one "
                "side of the rest point alone (the curves of the other "
                "side end before its anode voltage): the gain is an "
                "estimate")
            out.append({"code": WARN_GM_ONE_SIDED})
        if parameters.get(KEY_RA_UNRESOLVED):
            log.warning(
                "the anode curves are too flat to give the internal "
                "resistance of the tube (above %.0f kOhm): gain and Zout "
                "are computed with that figure, the gain is a lower bound",
                MAX_RA_KOHM)
            out.append({"code": WARN_RA_UNRESOLVED, "ra": f"{MAX_RA_KOHM:.0f}"})
    return out + latch_warnings(stage, parameters)


def latch_warnings(stage: "Stage", parameters: Optional[StageParameters]) -> List[Dict]:
    """... an internal resistance a screen winding in anti-phase has made
    negative, and a load the stage latches on: of a pair as well, whose slopes
    are not shown."""
    out: List[Dict] = []
    if parameters and parameters["zout"] < 0.0:
        out.append({"code": WARN_ZOUT_NEGATIVE,
                    "zout": f"{-parameters['zout']:.1f}"})
    if stage.model is not None and stage_latches(
            stage.model, stage.crossings, stage.line, stage.bias, stage.ug2):
        out.append({"code": WARN_STAGE_LATCHES})
    return out


# ─── Two tones, a loop ───────────────────────────────────────────────────

def two_tones(
    stage: "Stage", dist: Optional[StageFigures],
) -> Tuple[Optional[Dict], Optional[str]]:
    """``(SMPTE intermodulation figures, why there are none)`` of a
    single-ended stage, at the swing its harmonics were computed at
    — a swing held by the data is the swing of both.

    With a model the two tones are solved on the stage itself; on
    measured curves they pass through the curve of its crossings
    inside the swing.
    """
    if dist is None or dist.get("insufficient_signal"):
        return None, IMD_NA_NO_FIGURES
    swing = dist["half_swing"]
    if stage.model is not None:
        imd = compute_imd_model(
            stage.model, stage.line, ug1_bias=stage.bias, half_swing=swing,
            ug2=stage.ug2)
        return imd, (None if imd else IMD_NA_NOT_SOLVED)
    imd = compute_imd_on_curves(
        stage.points, stage.line, stage.bias, swing, stage.params.ug2_filter)
    if imd:
        return imd, None
    # A swing as wide as the crossings leave around the bias (the
    # analysis chose it, held one set wider, or it was set so) has
    # no wider one to take more levels from: the advice is a model.
    window = _five_ordinate_window(
        sorted(stage.crossings, key=lambda p: p["ug1"]), stage.bias, None)
    held = window is None or swing >= window[1] * _HELD_SWING_SHARE
    return None, (IMD_NA_FEW_LEVELS_HELD if held else IMD_NA_FEW_LEVELS)


def attach_feedback(sr: SourceResult, stage: "Stage") -> None:
    """Global negative feedback around the stage of ``sr``: its
    small-signal gain and output impedance with the loop closed
    around them, and its distortion with the loop SOLVED at the output it
    gives without feedback — on the model, or on its crossings with
    the measured curves referred to the input. A stage whose loop
    cannot be solved says why and shows no distortion figure:
    dividing the distortion by the feedback factor holds for a small
    signal only."""
    params, dist = stage.params, sr.dist
    if params.nfb_db is None or params.nfb_db <= 0:
        return
    if params.circuit not in NFB_CIRCUITS:
        log.warning("feedback asked around circuit %r, where it is "
                    "not computed — ignored", params.circuit)
        return
    if (dist is None or dist.get("insufficient_signal")
            or not sr.stage or sr.stage.get("gain", 0) <= 0):
        return
    sr.nfb = compute_nfb_effect(sr.stage, params.nfb_db)
    swing = dist["half_swing"]
    if stage.model is not None:
        sr.nfb_loop = compute_closed_loop_model(
            stage.model, stage.line, stage.bias, swing, params.nfb_db,
            ug2=stage.ug2, ub=params.ub)
        sr.nfb_loop_error = None if sr.nfb_loop else NFB_NA_NOT_SOLVED
    elif not stage.coupling.is_identity:
        # crossings of a stage with windings stand on the drive
        # axis already: the gain they are referred by is another
        sr.nfb_loop_error = NFB_NA_WINDINGS
    else:
        sr.nfb_loop, sr.nfb_loop_error = compute_closed_loop_curves(
            stage.crossings, stage.bias, swing, params.nfb_db,
            sr.stage["gain"], method=sr.method_used, ub=params.ub,
            stage=stage.on_curves)
    if sr.nfb_loop is None:
        log.warning("feedback: the closed loop gave no distortion "
                    "figure (%s)", sr.nfb_loop_error)


# ─── What the electrodes take ────────────────────────────────────────────

def attach_anode(sr: SourceResult, stage: "Stage") -> None:
    """What the anode of a stage of one tube takes averaged over the signal, by
    its model: at the swing the harmonics were read at — the one asked for, the
    one the curves held, or on auto the one the method took. The efficiency
    divides the power of the signal by the power of the supply of one swing."""
    swing = (sr.dist or {}).get("half_swing")
    if stage.model is None or not swing or sr.dist.get("insufficient_signal"):
        return
    sr.pa_avg = compute_pa_avg(
        stage.model, stage.line, ug1_bias=stage.bias, half_swing=swing,
        ug2=stage.ug2, ub=stage.params.ub)
    # (the figure is checked against the limit of the card)
    left_open = (sr.pa_avg or {}).get("n_not_converged", 0)
    if left_open:
        sr.warnings.append({"code": WARN_PA_AVG_NOT_CONVERGED, "n": left_open})


def attach_screens(sr: SourceResult, stage: "Stage", dist: StageFigures) -> None:
    """What the screen of the stage takes at rest and under the signal of
    ``dist`` - of a pair, that of each of its two different tubes."""
    if stage.params.circuit != CIRCUIT_PP:
        _read_screens(sr, stage, [stage.points_at_its_screen],
                      dist["ug1_0"], dist["ua_0"], [dist[KEY_CYCLE]])
        return
    rest_ma = max(dist.get("iq_per_tube") or 0.0, dist.get(KEY_IQ_TUBE_B) or 0.0)
    tubes = _tubes_of_a_pair(stage)
    _read_screens(sr, stage, tubes, stage.bias,
                  stage.line.ub - rest_ma * stage.line.ra_dc,
                  [dist[cycle] for cycle in _CYCLES_OF_A_PAIR[:len(tubes)]])


# The cycles of the two tubes in the figures of a pair; one, of two alike.
_CYCLES_OF_A_PAIR = (KEY_CYCLE, KEY_CYCLE_TUBE_B)


def _tubes_of_a_pair(stage: "Stage") -> List[List[Dict]]:
    """The points of its tube, and of the second where it is another."""
    return [stage.points, *([stage.points_b] if stage.points_b else [])]


def screens_of_a_pair(stage: "Stage") -> Optional[ScreensFn]:
    """What tells the power of the screens of a pair over the cycle of any of its
    figures; ``None`` - it has none."""
    if stage.is_triode:
        return None
    level = stage.params.ug2_filter
    screens = [TubeScreen(points) for points in _tubes_of_a_pair(stage)]

    def over(dist: Dict) -> Tuple[Optional[float], Optional[float]]:
        found = [screen.takes_over(dist[cycle], level) for screen, cycle in zip(screens, _CYCLES_OF_A_PAIR)]
        return found[0], found[1] if len(found) > 1 else None

    return over


def _read_screens(
    sr: SourceResult, stage: "Stage", tubes: Sequence[List[Dict]], ug1_q: float,
    ua_q: float, cycles: Sequence[Dict],
) -> None:
    """What the screen of the tube of the stage takes at rest and under
    the signal (``cycles`` — of each of the ``tubes``), and that of the
    second of two different ones. A screen with a limit of whose current
    nobody knows is told of: its limit is held by nobody."""
    if stage.is_triode:
        return
    level, limit = stage.params.ug2_filter, stage.params.pg2_max
    screens = [TubeScreen(points) for points in tubes]
    rest = [screen.takes(ug1_q, ua_q, level, stage.model) for screen in screens]
    signal = [screen.takes_over(cycle, level)
              for screen, cycle in zip(screens, cycles)]
    sr.ig2_rest_ma = screens[0].current(ug1_q, ua_q, level, stage.model)
    sr.pg2_mw, sr.pg2_signal_mw = rest[0] or None, signal[0] or None
    if len(screens) > 1:
        sr.pg2_b_mw, sr.pg2_b_signal_mw = rest[1] or None, signal[1] or None
    if limit > 0.0 and None in rest:
        sr.warnings.append({"code": WARN_SCREEN_POWER_UNKNOWN,
                            "limit": f"{limit:g}"})


def screen_current_warnings(stage: "Stage", dist: StageFigures) -> List[Dict]:
    """A model that gives the screen another current than the tube took where the
    stage goes, of a stage with figures that current has a part in: one with a
    winding, or a resistor in the lead of the screen. (With 22 kOhm there an EL84
    gave 0.61 W by Koren, whose formula knows no anode voltage, and 0.78 and 0.80
    by the others; under 40 V the screen took 4.5 mA for the 1.6 of that formula.)"""
    model, coupling = stage.model, stage.coupling
    if (not isinstance(model, CoupledStageModel) or not (coupling.kappa or coupling.screen_resistor)
            or not stage.params.ug2_filter):        # (one on the anode is held at no voltage)
        return []
    means = TubeScreen(stage.points_at_its_screen).beside_a_model(
        model.base_model, dist[KEY_CYCLE], stage.params.ug2_filter)
    if means is None:
        return []
    measured, of_model = means
    if (measured < _SCREEN_CURRENT_TOLD_MA
            or abs(of_model - measured) <= _SCREEN_CURRENT_OFF_SHARE * measured):
        return []
    log.warning("the model gives the screen %.2f mA where the stage goes, the scan has %.2f", of_model, measured)
    return [{"code": WARN_SCREEN_CURRENT_OFF, "model": f"{of_model:.1f}", "measured": f"{measured:.1f}"}]


def within_its_card(stage: "Stage", dist: StageFigures) -> bool:
    """Whether no tube of the stage goes over a limit of its card, at rest
    or under the signal of ``dist``."""
    params = stage.params
    screen = SourceResult()
    attach_screens(screen, stage, dist)
    if params.circuit == CIRCUIT_PP:
        def taken(rest_ma: float, signal_mw: float) -> float:
            return max(stage.line.rest_power_mw(rest_ma), signal_mw)

        anode_mw = taken(dist["iq_per_tube"], dist["pa_avg_mw"])
        anode_b_mw = taken(dist.get(KEY_IQ_TUBE_B) or 0.0,
                           dist.get(KEY_PA_AVG_TUBE_B) or 0.0)
    else:
        anode_mw = max(dist["ua_0"] * dist["ia_0"], dist.get("pa_signal_mw") or 0.0)
        anode_b_mw = 0.0
    # (the second of two different tubes by its own card, where it is known)
    held = [(anode_mw, params.pa_max), (anode_b_mw, params.pa_max_b or params.pa_max)]
    held += [(max(rest or 0.0, signal or 0.0), limit) for rest, signal, limit in (
        (screen.pg2_mw, screen.pg2_signal_mw, params.pg2_max),
        (screen.pg2_b_mw, screen.pg2_b_signal_mw, params.pg2_max_b or params.pg2_max))
        if limit > 0.0]
    return all(mw <= limit_w * MW_PER_W for mw, limit_w in held)


# ─── What the windings do ────────────────────────────────────────────────

# The two ends of a swing and the rest between them, in the keys of a summary.
_ENDS = ("neg", "rest", "pos")


def windings_summary(
    stage: "Stage", half_swing: Optional[float],
) -> Optional[Dict]:
    """What the transformer windings do to the stage, in the terms
    whoever builds it needs: the load the tube sees, how far the
    grid, the cathode and the screen actually swing.

    ``None`` for a plain stage. The voltages are present when the
    swing is known and the stage could be solved at its ends:
    ``drive_*`` — grid against ground, ``ugk_*`` — grid against
    cathode, ``cathode_*`` — cathode against ground, ``ug2k_*`` —
    screen against cathode; ``_neg`` / ``_rest`` / ``_pos`` — at the
    negative end of the swing, at rest, at the positive end.
    """
    params, coupling, model = stage.params, stage.coupling, stage.model
    if coupling.is_identity or coupling.follower:
        # a follower has no windings: see :func:`follower_summary`
        return None
    if isinstance(model, CoupledStageModel):
        beta, kappa = model.beta, model.kappa
    elif model is None and stage.curves_carry_windings:
        # the measured curves carry the windings: the screen stands
        # still against the cathode
        beta, kappa = coupling.beta, 0.0
    else:
        return None
    if beta == 0.0 and kappa == 0.0:
        # a screen tap on a tube without a screen: a plain stage
        return None
    load_anode = params.pp_raa if params.circuit == CIRCUIT_PP else params.ra
    summary: Dict = {
        "screen_tap": coupling.screen_tap,
        "cathode_winding": coupling.cathode_winding,
        "beta": beta,
        "kappa": kappa,
        "load_anode_kohm": load_anode,
        "load_tube_kohm": load_anode * coupling.load_scale,
    }
    ends = _solved_ends(stage, half_swing)
    if ends is None:
        return summary
    summary["half_swing"] = half_swing
    screen: List[float] = []
    for tag, point in zip(_ENDS, ends):
        summary[f"drive_{tag}_v"] = point["ug1"]
        summary[f"ugk_{tag}_v"] = grid_cathode_voltage(point)
        # the cathode rides at the share beta of what the anode
        # has dropped below the supply
        summary[f"cathode_{tag}_v"] = beta * (params.ub - point["ua"])
        if model is not None:
            screen.append(float(model.screen_voltage(
                point["ua"], point["ug1"])))
            summary[f"ug2k_{tag}_v"] = screen[-1]
    if screen:
        summary["ug2k_min_v"] = min(screen)
        summary["ug2k_max_v"] = max(screen)
    return summary


def _solved_ends(
    stage: "Stage", half_swing: Optional[float],
) -> Optional[Tuple[Dict, Dict, Dict]]:
    """The ends of a swing that is known (:meth:`Stage.ends_of_swing`)."""
    if not half_swing or half_swing < MIN_SWING_V:
        return None
    return stage.ends_of_swing(half_swing)


def attach_windings(
    sr: SourceResult, stage: "Stage", half_swing: Optional[float],
) -> None:
    """Fill ``sr.windings`` and the warning that goes with it."""
    summary = windings_summary(stage, half_swing)
    if summary is None:
        return
    sr.windings = summary
    if summary["kappa"] != 0.0 and "ug2k_min_v" in summary:
        sr.warnings.extend(_screen_outside_measured(
            stage, summary["ug2k_min_v"], summary["ug2k_max_v"],
            "screen swings"))


def _screen_outside_measured(
    stage: "Stage", low: float, high: float, what: str,
) -> List[Dict]:
    """The warning about a screen that goes from ``low`` to ``high`` volts,
    beyond those the tube was measured at; ``what`` it does - for the log."""
    measured = {p["ug2"] for p in stage.points if reads_a_screen(p)}
    if not measured:
        return []
    lowest, highest = min(measured), max(measured)
    if (low >= lowest - UG2_ZONE_TOLERANCE
            and high <= highest + UG2_ZONE_TOLERANCE):
        return []
    log.warning(
        "%s %.0f..%.0f V, the tube was measured at "
        "screen voltages %.0f..%.0f V — the model extrapolates",
        what, low, high, lowest, highest)
    return [{"code": WARN_SCREEN_OUTSIDE_MEASURED,
             "measured": _volt_span(lowest, highest),
             "screen": _volt_span(low, high)}]


def _volt_span(low: float, high: float) -> str:
    """Voltages of a message: one number where both ends read the same,
    ``low…high`` otherwise."""
    lo, hi = f"{low:.0f}", f"{high:.0f}"
    return lo if lo == hi else f"{lo}…{hi}"


# ─── A cathode follower against ground ───────────────────────────────────

def follower_summary(
    stage: "Stage", half_swing: Optional[float],
) -> Optional[Dict]:
    """What a cathode follower does against GROUND — the bias and
    the working points are grid-to-cathode, the circuit around the
    stage is not.

    ``None`` for any other stage or when the rest point is not
    found. Always: the two loads, the cathode and the grid against
    ground at rest, and the screen of a tube that has one. With a known swing the stage could be solved
    at: the drive, the output (cathode) and the grid-to-cathode
    voltage at both ends.
    """
    line, ub = stage.line, stage.params.ub
    if not isinstance(line, CathodeFollowerLoadLine):
        return None
    rest = stage.rest_point
    if rest is None:
        return None
    cathode_rest = ub - rest[0]
    summary: Dict = {
        "load_dc_kohm": line.rk,
        "load_ac_kohm": line.ra_ac,
        "cathode_rest_v": cathode_rest,
        "ugk_rest_v": stage.bias,
        "grid_ground_rest_v": stage.bias + cathode_rest,
    }
    screen_v = stage.ug2 if stage.model is not None else stage.params.ug2_filter
    if stage.has_its_own_screen and screen_v:
        # (as the tube was measured: so far above the cathode, wherever that is)
        summary["screen_v"], summary["screen_ground_rest_v"] = screen_v, screen_v + cathode_rest
    if line.rl > 0.0:
        # The output power of the stage is spent in Rk and Rl side
        # by side; this is the share the external load receives.
        summary["load_share"] = line.load_share
    ends = _solved_ends(stage, half_swing)
    if ends is None:
        return summary
    summary["half_swing"] = half_swing
    for tag, point in zip(_ENDS, ends):
        summary[f"ugk_{tag}_v"] = grid_cathode_voltage(point)
        # the output is the cathode: the supply less the tube
        summary[f"out_{tag}_v"] = ub - point["ua"]
    return summary


# ─── A screen behind a resistor ──────────────────────────────────────────

def screen_feed_summary(
    stage: "Stage", half_swing: Optional[float], *, with_figures: bool = True,
) -> Optional[Dict]:
    """A screen fed through a series resistor, in the terms whoever
    builds the stage needs.

    ``None`` when the stage as analysed has no such resistor.
    Always, at rest: what feeds the screen (``supply_v``), the
    resistor and whether a capacitor stands across it, the screen
    voltage against the cathode, the screen current, the drop and
    the dissipation of the resistor and of the screen.

    With a known swing the stage could be solved along: the lowest
    and the highest screen voltage of the cycle, the screen current
    averaged over it and what the resistor dissipates under that
    signal.

    A bypassed resistor has two states under signal. The numbers of
    the analysis are those of the first: the capacitor still holds
    the drop of the rest current (a burst of signal). When the
    signal lasts, the capacitor settles on the drop of the MEAN
    screen current: :func:`_screen_settled`.
    """
    model = stage.model
    if not (isinstance(model, CoupledStageModel)
            and model.screen_resistor > 0.0):
        return None
    resistor = model.screen_resistor
    ua_rest = stage_rest_voltage(model, stage.line, stage.bias)
    ig2_rest = max(float(model.ig2(ua_rest, stage.bias)), 0.0)
    screen_rest = float(model.screen_voltage(ua_rest, stage.bias))
    summary: Dict = {
        "supply_v": model.ug2_supply,
        "resistor_kohm": resistor,
        "bypassed": model.screen_bypassed,
        "screen_rest_v": screen_rest,
        "ig2_rest_ma": ig2_rest,
        "drop_rest_v": resistor * ig2_rest,
        "resistor_rest_mw": resistor * ig2_rest ** 2,
        "pg2_rest_mw": screen_rest * ig2_rest,
    }
    walked = (stage.screen_over_a_cycle(half_swing)
              if half_swing and half_swing >= MIN_SWING_V else None)
    if walked is None:
        return summary
    screen, current = walked
    summary["half_swing"] = half_swing
    summary["screen_min_v"] = float(np.min(screen))
    summary["screen_max_v"] = float(np.max(screen))
    summary["ig2_mean_ma"] = float(np.mean(current))
    if model.screen_bypassed:
        summary.update(_screen_settled(
            stage, half_swing, screen_rest, with_figures))
    else:
        summary["resistor_signal_mw"] = resistor * float(np.mean(current ** 2))
    return summary


def _screen_settled(
    stage: "Stage", half_swing: float, screen_rest: float, with_figures: bool,
) -> Dict:
    """The state a bypassed screen resistor comes to under a signal that lasts:
    ``sag_v`` — how much lower the screen then stands, ``settled_screen_v`` —
    where, ``settled_ig2_mean_ma``, ``resistor_signal_mw`` — what the resistor
    takes there, and — ``with_figures``, by the method of the panel —
    ``settled_thd`` / ``settled_pout_mw`` with the method that gave them
    (``settled_method``) and the samples their solve left open
    (``settled_open_samples`` of ``settled_samples``). ``settled_unsolved``
    instead of all these: the state could not be found."""
    held = stage.model
    settled = stage.settled_model(half_swing)
    if settled is None:
        log.warning(
            "the state a bypassed screen resistor settles in under a "
            "sustained signal could not be found (bias %.2f V, "
            "half-swing %.2f V)", stage.bias, half_swing)
        return {"settled_unsolved": True}
    sag = settled.screen_drop - held.screen_drop
    mean = settled.screen_drop / held.screen_resistor
    out: Dict = {
        "sag_v": sag,
        "settled_screen_v": screen_rest - sag,
        "settled_ig2_mean_ma": mean,
        # the capacitor takes the alternating part of the current
        "resistor_signal_mw": held.screen_resistor * mean ** 2,
    }
    if with_figures:
        dist, _error, method = figures_of(
            stage.with_model(settled), half_swing, [])
        if dist is not None:
            out["settled_thd"] = dist["thd"]
            out["settled_pout_mw"] = dist["pout_mw"]
            # labelled the way the panel labels its own numbers
            out["settled_method"] = dist.get("method") or method
            # samples its solve left open: the numbers are biased
            out["settled_open_samples"] = int(dist.get("n_not_converged", 0))
            out["settled_samples"] = int(dist.get("n_samples", 0))
    return out


def attach_screen_feed(
    sr: SourceResult, stage: "Stage", half_swing: Optional[float], *,
    with_figures: bool = True,
) -> None:
    """Fill ``sr.screen_feed``, the screen dissipation that goes
    with it and the warnings about samples left open and about a screen outside
    the measured screen voltages."""
    summary = screen_feed_summary(stage, half_swing, with_figures=with_figures)
    if summary is None:
        return
    sr.screen_feed = summary
    # the screen is not on the supply the measured Ig2 belongs to
    sr.pg2_mw = summary["pg2_rest_mw"]
    open_samples = summary.get("settled_open_samples", 0)
    if open_samples and not any(
            w.get("code") == WARN_DFT_NEWTON_NOT_CONVERGED
            for w in sr.warnings):
        # the settled numbers come from a solve of their own: what
        # it left open is said like that of the numbers of the panel
        sr.warnings.append({
            "code": WARN_DFT_NEWTON_NOT_CONVERGED, "n": open_samples,
            "n_samples": summary.get("settled_samples", 0),
        })
    if sr.windings is not None and sr.windings.get("kappa"):
        # the windings summary has already compared the screen
        # swing with the measured screen voltages
        return
    low = summary.get("screen_min_v", summary["screen_rest_v"])
    high = summary.get("screen_max_v", summary["screen_rest_v"])
    # (a sustained signal moves a screen its capacitor holds)
    sr.warnings.extend(_screen_outside_measured(
        stage, min(low, summary.get("settled_screen_v", low)), high,
        "behind its resistor the screen stands at"))
