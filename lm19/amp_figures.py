"""The distortion of a stage by the method asked for, and what has to be said of
it: one routing for the panel, for the line of the plot and for the tools.

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
from operator import itemgetter
from typing import TYPE_CHECKING, Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from lm19.amp_result import (
    WARN_DFT_NEWTON_NOT_CONVERGED,
    WARN_DFT_NO_MODEL,
    WARN_DFT_PAIR_OF_TWO,
    WARN_FEW_LEVELS,
    WARN_FIGURES_NOT_TO_TRUST,
    WARN_GRID_DRIVEN_POSITIVE,
    WARN_HD3_NOT_READ,
    WARN_HD_FALLBACK_5POINT,
    WARN_MODEL_BELOW_THE_CURVES,
    WARN_PP_ANODE_BEYOND_SCAN,
    WARN_PP_ANODE_BEYOND_SCAN_OF_TWO,
    WARN_PP_TAIL_EXTRAPOLATED,
    WARN_REST_BEYOND_SCAN,
    WARN_REST_BEYOND_SCAN_OF_TWO,
    WARN_UL_TAP_IGNORED_BY_METHOD,
)
from lm19.amplifier.constants import (
    B_EXTRAP_WARN_EDGE_FRACTION,
    CIRCUIT_PP,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    KEY_FEW_LEVELS,
    KEY_HD3_NOT_READ,
    REST_AT_LAST_READING_V,
    SWING_HOLD_TOLERANCE_V,
)
from lm19.amplifier.distortion import single_ended_figures
from lm19.amplifier.figures import (
    KEY_CYCLE,
    KEY_REST_OUTSIDE_SCAN_V,
    KEY_TAIL_SHAPES_RESULT,
    KEY_TAIL_SHARE,
    StageFigures,
    figures_not_to_trust,
)
from lm19.amplifier.pair_on_curves import (
    LEAST_SIGNAL_MA,
    compute_distortion_chebyshev_pp,
    pp_distortion,
)
from lm19.amplifier.pair_on_model import (
    compute_distortion_chebyshev_pp_model,
    compute_distortion_dft_pp,
    pair_auto_drive_swing,
)
from lm19.amplifier.reasons import diagnose_distortion, diagnose_pp_distortion
from lm19.amplifier.stage_params import CoupledStageModel
from lm19.amplifier.stage_points import KEY_GRID_CATHODE
from lm19.amplifier.swing import stage_auto_drive_swing
from lm19.amplifier.tube_curves import screen_slice
from lm19.constants import PERCENT, SOURCE_MEASUREMENTS
from lm19.plotting.grids import curves_of

if TYPE_CHECKING:
    from lm19.amp_stage import Stage
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

# Half-swing a model method is run at when none is asked for and the
# bias leaves no room inside the measured grid levels to take one from.
DEFAULT_HALF_SWING_V = 3.0
# A grid no further over the cathode than this is at it: the reading of a
# level is off by as much.
GRID_DRIVEN_POSITIVE_V = 0.1


class Figures(NamedTuple):
    """What a stage distorts, by a method: the figures, or why there are none
    (a ``DIST_ERR_*`` code), and the method that gave them - the label every
    number shown carries."""

    dist: Optional[StageFigures]
    error: Optional[str]
    method: str


# ─── Which method ────────────────────────────────────────────────────────

def resolve_hd_method(
    method: str, source_name: str, *, pair_model: bool = False,
) -> str:
    """Resolve 'auto' to a concrete method. SINGLE routing point:
    the analysis, the line of the plot and any future
    consumer must call this — divergent rules are forbidden.

    A model source is computed from its model, the measurements from the
    curves. ``pair_model`` — the stage is a push-pull pair and there is
    a fitted model of a matched pair: a pair has one result, and the
    composite read off the curves takes the currents at a constant anode
    voltage, which overstates the power (several times for triodes), so
    the model is taken whenever there is one.
    """
    if method == HD_METHOD_AUTO:
        if source_name != SOURCE_MEASUREMENTS or pair_model:
            return HD_METHOD_DFT
        return HD_METHOD_CHEBYSHEV
    return method


def method_of(stage: "Stage") -> str:
    """The method the figures of a stage of one tube are asked for by."""
    return resolve_hd_method(stage.params.hd_method, stage.source)


def pair_method_runs_on_model(
    method: str, model: Optional["TubeModelProtocol"], matched: bool,
) -> bool:
    """A concrete method computes a push-pull pair from the tube model
    (the joint solve of both tubes) and not from the measured composite.

    ONE answer for the numbers of the panel, the amplitude sweep beside
    them and the notice about the composite: they follow each other.
    DFT is a model method; Chebyshev becomes one when the model carries
    windings the composite cannot see; a mismatched pair has no model of
    its second tube.
    """
    if model is None or not matched:
        return False
    return method == HD_METHOD_DFT or (
        method == HD_METHOD_CHEBYSHEV
        and isinstance(model, CoupledStageModel))


def fallback_to_5point(
    dist: Optional[StageFigures],
    method_used: str,
    warnings_out: List[Dict],
    retry: Callable[[], Optional[StageFigures]],
) -> Tuple[Optional[StageFigures], str]:
    """Second chance with the 5-point method, announced, never silent.

    A method can refuse a window another one handles: Chebyshev needs
    more crossings inside the swing than 5-point does, so a scan on a
    coarse grid can leave the panel with no numbers at all while the
    5-point result sits one call away. Worse, the refusal arrives as the
    catch-all ``unknown`` -- the upfront checks are 5-point-shaped and
    all pass, so nothing can name the real cause.

    So the refusal is retried once with 5-point. The substitution is
    reported as a warning AND changes ``method_used``, which is the
    label every displayed number carries: a fallback must never look
    like the method that was asked for.

    SINGLE source of the rule -- the routings of one tube and of a pair both
    call this; a private copy in either would be a divergent rule.
    """
    if dist is not None or method_used == HD_METHOD_5POINT:
        return dist, method_used
    retried = retry()
    if retried is None:
        return dist, method_used
    warnings_out.append({"code": WARN_HD_FALLBACK_5POINT,
                         "method": method_used})
    return retried, HD_METHOD_5POINT


# ─── The figures ─────────────────────────────────────────────────────────

def figures_of(stage: "Stage", swing: Optional[float], told: List[Dict]) -> Figures:
    """The figures of a stage by the method asked for, at the half-swing
    ``swing`` - unset, as far as the tube was measured. ``told`` receives what
    is to be said of them (``WARN_*``)."""
    route = (figures_of_a_pair if stage.params.circuit == CIRCUIT_PP
             else figures_of_one_tube)
    return route(stage, swing, told)


def figures_of_one_tube(
    stage: "Stage", swing: Optional[float], told: List[Dict],
) -> Figures:
    """... of a stage of one tube, a follower included."""
    params = stage.params

    def read_by(method: str) -> Optional[StageFigures]:
        return single_ended_figures(
            method, stage.crossings, stage.line, stage.bias,
            _swing_of_a_model(stage, swing) if method == HD_METHOD_DFT else swing,
            ub=params.ub, model=stage.model, ug2=stage.ug2,
            ua_max=stage.ua_range[1], points=stage.points,
            ug2_filter=params.ug2_filter)

    method = method_of(stage)
    if method == HD_METHOD_DFT and stage.model is None:
        # the substitution stands next to the numbers it affects (the
        # sweeps make the same one)
        told.append({"code": WARN_DFT_NO_MODEL})
        method = HD_METHOD_5POINT
    dist, method = fallback_to_5point(
        read_by(method), method, told, lambda: read_by(HD_METHOD_5POINT))
    if dist is None:
        return Figures(None, diagnose_distortion(
            stage.crossings, ug1_bias=stage.bias, half_swing=swing), method)
    told.extend(warnings_of(dist))
    if dist.get(KEY_HD3_NOT_READ):
        told.append({"code": WARN_HD3_NOT_READ})
    if stage.model is not None:
        told.extend(_solved_below_the_curves(stage, dist))
    return Figures(dist, None, method)


def _swing_of_a_model(stage: "Stage", swing: Optional[float]) -> float:
    """Drive half-swing a model method is run at: the one asked for or - unset -
    as far as the tube was measured, the meaning the methods on the measured
    curves give an unset swing."""
    if swing:
        return swing
    if stage.params.circuit == CIRCUIT_PP:
        auto = pair_auto_drive_swing(
            stage.model, stage.points, stage.line, stage.bias, stage.ug2,
            ug2_filter=stage.params.ug2_filter)
    else:
        auto = stage_auto_drive_swing(stage.crossings, stage.bias)
    return auto if auto is not None else DEFAULT_HALF_SWING_V


def figures_of_a_pair(
    stage: "Stage", swing: Optional[float], told: List[Dict],
) -> Figures:
    """... of a push-pull pair. What is to be said of a solve on the model
    (:func:`warnings_of`) is left to the caller."""
    dist, method = pair_by_its_method(stage, swing, told)
    if method == HD_METHOD_5POINT and not stage.curves_carry_windings:
        # 5-point runs on the measured composite — windings that
        # move the screen are silently ignored by the THD math; say
        # so (failure-visibility rule).
        told.append({"code": WARN_UL_TAP_IGNORED_BY_METHOD})
    if dist is None:
        return Figures(None, diagnose_pp_distortion(
            stage.points, stage.line_for_curves, stage.bias,
            points_b=stage.points_b, half_swing=swing,
            ug2_filter=stage.params.ug2_filter), method)
    told.extend(_solved_below_the_curves(stage, dist)
                if pair_method_runs_on_model(method, stage.model, stage.points_b is None)
                else _read_past_the_curves(stage, dist))
    return Figures(dist, None, method)


def pair_by_its_method(
    stage: "Stage", swing: Optional[float], told: List[Dict],
) -> Tuple[Optional[StageFigures], str]:
    """The figures of a pair and the method that gave them, without a look at
    why there are none and at what of them was not measured: for a search over
    many stages."""
    matched = stage.points_b is None
    method = resolve_hd_method(
        stage.params.hd_method, SOURCE_MEASUREMENTS,
        pair_model=stage.model is not None and matched)
    if method == HD_METHOD_DFT and (stage.model is None or not matched):
        # DFT needs a fitted model and a matched pair — mirror the path of one
        # tube: fall back visibly, never silently, and say which of the
        # two it lacked.
        told.append({"code": WARN_DFT_NO_MODEL if matched
                     else WARN_DFT_PAIR_OF_TWO})
        method = HD_METHOD_5POINT

    def on_the_curves(
        solver: Callable[..., Optional[StageFigures]],
    ) -> Optional[StageFigures]:
        # (with the load line the measured composite can carry)
        return solver(
            stage.points, stage.line_for_curves, stage.bias,
            points_b=stage.points_b, half_swing=swing,
            ug2_filter=stage.params.ug2_filter, surfaces=stage.surfaces())

    if pair_method_runs_on_model(method, stage.model, matched):
        # The joint solve of both tubes: DFT, or the Chebyshev
        # extraction on the same solve when the model carries
        # windings the measured composite cannot see.
        solver = (compute_distortion_dft_pp if method == HD_METHOD_DFT
                  else compute_distortion_chebyshev_pp_model)
        dist = solver(stage.model, stage.line, stage.bias,
                      half_swing=_swing_of_a_model(stage, swing), ug2=stage.ug2)
    else:
        dist = on_the_curves(compute_distortion_chebyshev_pp
                             if method == HD_METHOD_CHEBYSHEV else pp_distortion)
    return fallback_to_5point(
        dist, method, told, lambda: on_the_curves(pp_distortion))


# ─── What is said of them ────────────────────────────────────────────────

def warnings_of(dist: StageFigures) -> List[Dict]:
    """What is to be said of any figures: samples their solve left open, few
    curves in the swing they were read off, figures that are not those of a
    working stage, a grid driven over the cathode."""
    out: List[Dict] = []
    if dist.get(KEY_FEW_LEVELS):
        out.append({"code": WARN_FEW_LEVELS, "n": dist[KEY_FEW_LEVELS]})
    if dist.get("n_not_converged", 0):
        out.append({"code": WARN_DFT_NEWTON_NOT_CONVERGED,
                    "n": dist["n_not_converged"],
                    "n_samples": dist.get("n_samples", 0)})
    reason = figures_not_to_trust(dist)
    if reason:
        # The panel shows whatever was computed; what it shows must not pass
        # for a result.
        log.warning(
            "the figures of the stage are not to be trusted: %s", reason)
        out.append({"code": WARN_FIGURES_NOT_TO_TRUST, "reason": reason})
    highest = highest_grid(dist)
    if highest > GRID_DRIVEN_POSITIVE_V:
        # The grid draws a current there, and the figures of a model that knows
        # none are better than those of the stage.
        out.append({"code": WARN_GRID_DRIVEN_POSITIVE, "volts": f"{highest:.1f}"})
    return out


def highest_grid(dist: StageFigures) -> float:
    """How far up against its cathode the signal takes the grid, V."""
    return max(dist[KEY_CYCLE][KEY_GRID_CATHODE])


def _solved_below_the_curves(stage: "Stage", dist: StageFigures) -> List[Dict]:
    """What of the figures solved on a model no curve has a word in: the signal
    takes the grid under the lowest measured level, and the tube is far from
    cut-off there. By the current measured at that level where the signal passes
    it, against the amplitude, as of a pair read off its curves."""
    curves = curves_of(screen_slice(stage.points, stage.params.ug2_filter or None) or stage.points)
    measured = min(curves)
    cycle = sorted(zip(dist[KEY_CYCLE][KEY_GRID_CATHODE], dist[KEY_CYCLE]["ua"]))
    deepest = cycle[0][0]
    if measured - deepest <= SWING_HOLD_TOLERANCE_V:
        return []
    ua = np.interp(measured, *zip(*cycle))
    ia = np.interp(ua, *zip(*map(itemgetter("ua", "ia"), curves[measured])))
    share = float(ia) / max((dist["i_max"] - dist["i_min"]) / 2.0, LEAST_SIGNAL_MA)
    if share <= B_EXTRAP_WARN_EDGE_FRACTION:
        return []
    log.warning(
        "the signal takes the grid to %.1f V, the tube was measured down to %.1f V and carries %.0f%% of the "
        "signal amplitude there - the current below is that of the model; scan to a deeper Ug1",
        deepest, measured, PERCENT * share)
    return [{"code": WARN_MODEL_BELOW_THE_CURVES, "deepest": f"{deepest:.1f}", "measured": f"{measured:.1f}",
             "edge_pct": f"{PERCENT * share:.0f}"}]


def _read_past_the_curves(stage: "Stage", dist: StageFigures) -> List[Dict]:
    """What of the figures of a pair on its measured curves was not measured: a
    tube resting outside the scan, anodes swinging out of it, a tube far from
    cut-off at its lowest level."""
    out: List[Dict] = []
    matched = stage.points_b is None
    outside_v = float(dist.get(KEY_REST_OUTSIDE_SCAN_V, 0.0))
    if outside_v > REST_AT_LAST_READING_V:
        # each tube rests at the supply voltage, less the drop of its
        # half of the winding
        rest_ua = stage.params.ub - dist["iq_per_tube"] * stage.params.pp_ra_dc
        log.warning(
            "PP on measured curves: a tube rests %.0f V outside the "
            "scan of its curve — its rest current and dissipation are "
            "read along the slope the curve ends with", outside_v)
        volts = {"volts": f"{outside_v:.0f}"}
        out.append(
            {"code": WARN_REST_BEYOND_SCAN, "ua": f"{rest_ua:.0f}", **volts}
            if matched else {"code": WARN_REST_BEYOND_SCAN_OF_TWO, **volts})
    if dist.get("anode_beyond_scan_significant"):
        # The pair was solved on its measured curves and the anodes
        # left the measured anode voltages: a visible share of the
        # signal was read off the continuation of the curves. The
        # honest remedy is a scan to a higher Ua, or a fitted model.
        beyond_v = float(dist.get("anode_beyond_scan_v", 0.0))
        share = float(dist.get("anode_beyond_scan_fraction", 0.0))
        log.warning(
            "PP on measured curves: the anodes swing %.0f V past the "
            "measured anode voltages — %.0f%% of the analyzed signal "
            "amplitude is read off the continuation of the curves; "
            "scan to a higher Ua or fit a model", beyond_v, PERCENT * share)
        out.append({
            "code": (WARN_PP_ANODE_BEYOND_SCAN if matched
                     else WARN_PP_ANODE_BEYOND_SCAN_OF_TWO),
            "volts": f"{beyond_v:.0f}", "pct": f"{PERCENT * share:.0f}"})
    if dist.get(KEY_TAIL_SHAPES_RESULT):
        # At its lowest measured level the tube is far from cut-off, and
        # what it carries below that was not measured. The honest remedy
        # is a scan to a deeper Ug1.
        share = dist[KEY_TAIL_SHARE]
        log.warning(
            "PP on measured curves: a tube still carries %.0f%% of the "
            "signal amplitude at its lowest measured grid level — its "
            "current below it is extrapolated; scan to a deeper Ug1",
            PERCENT * share)
        out.append({"code": WARN_PP_TAIL_EXTRAPOLATED,
                    "edge_pct": f"{PERCENT * share:.0f}"})
    return out
