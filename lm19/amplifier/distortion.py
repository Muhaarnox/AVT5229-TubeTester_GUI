"""The distortion of one tube on its load, by the method asked for.

``single_ended_figures`` is the one place the figures of such a stage come from.
What it stands on, and what is computed beside it, has modules of its own:

  - ``five_ordinates``, ``chebyshev``, ``dft`` — the methods of one tube;
  - ``pair_composite``, ``pair_on_curves``, ``pair_on_model`` — a push-pull pair;
  - ``feedback``, ``imd`` — a loop around the stage, two tones through it;
  - ``tube_curves``, ``stage_points``, ``rest_point``, ``crossings``,
    ``signal_line``, ``swing``, ``circuit_solver`` — the curves of a tube, where
    a line meets them, the swing they hold, the circuit solved;
  - ``figures``, ``reasons`` — the form of a result, and why there is none.

Their public names are offered here as well (``__all__``), for whoever outside
the package takes them from this module. The package itself takes a name from
its home: replacing one here does not replace it there.

Pure logic; no Qt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional

from lm19.amplifier.constants import (
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from lm19.amplifier.chebyshev import (
    compute_distortion_chebyshev,
    compute_distortion_chebyshev_model,
)
from lm19.amplifier.crossings import (
    MeasuredStage,
    find_intersections,
    find_intersections_model,
    find_stage_intersections,
)
from lm19.amplifier.dft import compute_distortion_dft
from lm19.amplifier.feedback import (
    compute_closed_loop_curves,
    compute_closed_loop_model,
)
from lm19.amplifier.figures import (
    KEY_CUT_OFF_SHARE,
    KEY_CYCLE,
    KEY_CYCLE_TUBE_B,
    KEY_IA_MEAN_TUBE_B,
    KEY_IQ_TUBE_B,
    KEY_I_MIN_TUBE_B,
    KEY_PA_AVG_TUBE_B,
    KEY_REST_OUTSIDE_SCAN_V,
    KEY_TAIL_SHAPES_RESULT,
    KEY_TAIL_SHARE,
    KEY_TAIL_SPAN_V,
    StageFigures,
    cut_off_below,
    cut_off_share,
    figures_not_to_trust,
    stage_class,
)
from lm19.amplifier.five_ordinates import compute_distortion, compute_distortion_model
from lm19.amplifier.imd import compute_imd, compute_imd_model, compute_imd_on_curves
from lm19.amplifier.loadlines import LoadLine, TransformerLoadLine
from lm19.amplifier.pair_composite import (
    PairSurfaces,
    build_pair_surfaces,
    composite_characteristic,
    fold_pp_composite,
    stage_composite,
)
from lm19.amplifier.pair_on_curves import (
    compute_distortion_chebyshev_pp,
    five_point_on_composite,
    pp_distortion,
)
from lm19.amplifier.pair_on_model import (
    PP_TRAJECTORY_POINTS,
    compute_distortion_chebyshev_pp_model,
    compute_distortion_dft_pp,
    pair_auto_drive_swing,
    pp_drive_swing_for_grid_swing,
    pp_joint_trajectory,
)
from lm19.amplifier.reasons import (
    diagnose_distortion,
    diagnose_pp_distortion,
    diagnosis_figures,
    reason_on_curves,
    window_b1_probe,
)
from lm19.amplifier.rest_point import RestOnCurves, data_rest_point, rest_on_curves
from lm19.amplifier.signal_line import line_under_signal
from lm19.amplifier.stage_points import (
    COUPLED_POINT_KEYS,
    KEY_GRID_CATHODE,
    KEY_LOAD_CURRENT,
    KEY_SCREEN_CATHODE,
    grid_cathode_voltage,
    interp_intersection,
    signal_current,
)
from lm19.amplifier.swing import _swing_too_small, stage_auto_drive_swing
from lm19.amplifier.tube_curves import (
    CurvesOfATube,
    PointsOrCurves,
    anode_curves_bend,
    group_curves_by_ug1,
    highest_measured_level,
    load_per_anode,
    screen_slice,
    ug2_filter_matches_any,
    ug2_filter_mixes_levels,
)
from lm19.constants import MODEL_UA_MAX_DEFAULT_V, MODEL_UA_MIN_V

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

__all__ = [
    "COUPLED_POINT_KEYS",
    "KEY_CUT_OFF_SHARE",
    "KEY_CYCLE",
    "KEY_CYCLE_TUBE_B",
    "KEY_GRID_CATHODE",
    "KEY_IA_MEAN_TUBE_B",
    "KEY_IQ_TUBE_B",
    "KEY_I_MIN_TUBE_B",
    "KEY_LOAD_CURRENT",
    "KEY_PA_AVG_TUBE_B",
    "KEY_REST_OUTSIDE_SCAN_V",
    "KEY_SCREEN_CATHODE",
    "KEY_TAIL_SHAPES_RESULT",
    "KEY_TAIL_SHARE",
    "KEY_TAIL_SPAN_V",
    "PP_TRAJECTORY_POINTS",
    "CurvesOfATube",
    "MeasuredStage",
    "PairSurfaces",
    "PointsOrCurves",
    "RestOnCurves",
    "anode_curves_bend",
    "build_pair_surfaces",
    "composite_characteristic",
    "compute_closed_loop_curves",
    "compute_closed_loop_model",
    "compute_distortion",
    "compute_distortion_chebyshev",
    "compute_distortion_chebyshev_model",
    "compute_distortion_chebyshev_pp",
    "compute_distortion_chebyshev_pp_model",
    "compute_distortion_dft",
    "compute_distortion_dft_pp",
    "compute_distortion_model",
    "compute_imd",
    "compute_imd_model",
    "compute_imd_on_curves",
    "cut_off_below",
    "cut_off_share",
    "data_rest_point",
    "diagnose_distortion",
    "diagnose_pp_distortion",
    "diagnosis_figures",
    "figures_not_to_trust",
    "find_intersections",
    "find_intersections_model",
    "find_stage_intersections",
    "five_point_on_composite",
    "fold_pp_composite",
    "grid_cathode_voltage",
    "group_curves_by_ug1",
    "highest_measured_level",
    "interp_intersection",
    "line_under_signal",
    "load_per_anode",
    "pair_auto_drive_swing",
    "pp_distortion",
    "pp_drive_swing_for_grid_swing",
    "pp_joint_trajectory",
    "reason_on_curves",
    "rest_on_curves",
    "screen_slice",
    "signal_current",
    "single_ended_figures",
    "stage_auto_drive_swing",
    "stage_class",
    "stage_composite",
    "ug2_filter_matches_any",
    "ug2_filter_mixes_levels",
    "window_b1_probe",
]


def single_ended_figures(
    method: str,
    intersections: List[Dict],
    load_line: LoadLine,
    ug1_bias: Optional[float],
    half_swing: Optional[float] = None,
    *,
    ub: Optional[float] = None,
    model: Optional["TubeModelProtocol"] = None,
    ug2: float = 0.0,
    ua_max: Optional[float] = None,
    points: Optional[PointsOrCurves] = None,
    ug2_filter: Optional[float] = None,
) -> Optional[StageFigures]:
    """The figures of one tube on its load by ``method``, under a signal of
    ``half_swing`` that lasts. One place for the panel, for the sweeps and
    for the optimizer: one stage has one set of figures.

    ``intersections`` — the stage at the measured grid levels, on the line of
    a small signal: with a ``model`` its own (``ua_max`` — how far up the
    anode it was searched), without one those of the measured curves.
    ``points`` (and the screen level ``ug2_filter`` they are read at) — these
    curves: the line of a transformer stage or a follower moves under a
    signal, and what it crosses there is read off them again. Such a stage
    without its curves is an error, not a stage on the line of its rest
    point.

    An unset swing (``None``, 0) is the widest the levels leave around the
    bias, for every method. ``None`` — the method gives no figures there
    (:func:`diagnose_distortion` says why). A spectrum asked without a model
    is read by five ordinates; whoever shows the figures says so.
    """
    if method not in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT):
        # (a misspelt method is an error, never five ordinates in its place)
        raise ValueError(f"unknown HD method {method!r}")
    if _swing_too_small(half_swing):
        return None
    if model is not None:
        ua_range = (MODEL_UA_MIN_V,
                    MODEL_UA_MAX_DEFAULT_V if ua_max is None else ua_max)
        if method == HD_METHOD_5POINT:
            return compute_distortion_model(
                model, load_line, intersections, ug1_bias=ug1_bias,
                half_swing=half_swing, ug2=ug2, ub=ub, ua_range=ua_range)
        if ug1_bias is None:
            raise ValueError(f"method {method!r} needs the bias of the stage")
        if method == HD_METHOD_CHEBYSHEV:
            return compute_distortion_chebyshev_model(
                model, load_line, intersections, ug1_bias,
                half_swing=half_swing, ug2=ug2, ub=ub, ua_range=ua_range)
        swing = half_swing or stage_auto_drive_swing(intersections, ug1_bias)
        return None if swing is None else compute_distortion_dft(
            model, load_line, ug1_bias=ug1_bias, half_swing=swing, ug2=ug2, ub=ub)
    rest: Optional[Dict] = None
    if isinstance(load_line, TransformerLoadLine):
        if points is None or ug1_bias is None:
            raise ValueError(
                "a signal moves the line of this stage: its measured curves "
                "and its bias are needed to read it there")
        stage = MeasuredStage(points, load_line, ug1_bias, ug2_filter)
        intersections = stage.crossings_under(half_swing)
        rest = stage.rest
    read = (compute_distortion_chebyshev if method == HD_METHOD_CHEBYSHEV
            else compute_distortion)
    return read(intersections, ug1_bias=ug1_bias, half_swing=half_swing,
                ub=ub, rest=rest)
