"""The working line of a stage for the plots, off what the analysis has computed:
the line, the rest point and the swing on it, the way of a tube of a pair, the
curves of a stage whose screen follows its anode.

Pure logic; no Qt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lm19.amp_figures import Figures
from lm19.amp_pair import PairRefusal
from lm19.amp_result import (
    PP_LINE_CURVES,
    PP_LINE_MODEL,
    VIEW_NOTE_FIXED_UG2,
    WorkingLineView,
)
from lm19.amp_summaries import windings_summary
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    MIN_SWING_V,
    SWING_HOLD_TOLERANCE_V,
    UG1_MATCH_TOLERANCE_V,
)
from lm19.amplifier.figures import cut_off_below
from lm19.amplifier.loadlines import (
    LoadLine,
    PushPullLoadLine,
    TransformerLoadLine,
    working_line_polyline,
)
from lm19.amplifier.pair_composite import (
    Composite,
    composite_on_load,
    stage_composite,
)
from lm19.amplifier.pair_on_model import pp_joint_trajectory
from lm19.amplifier.stage_params import CoupledStageModel
from lm19.amplifier.stage_points import COUPLED_POINT_KEYS, interp_intersection
from lm19.constants import MODEL_UA_MAX_DEFAULT_V, MODEL_UA_MIN_V
from lm19.tube_model_base import model_ia_array

if TYPE_CHECKING:
    from lm19.amp_result import AmpParams
    from lm19.amp_stage import Stage

# Ua points per curve of the family of a stage; one model_ia_array call renders
# the whole family, so the cost is milliseconds.
MODEL_FAMILY_POINTS = 100
# Drive samples of the drawn working line of a single-ended stage with
# windings: the anode current then leaves the straight AC line.
STAGE_TRAJECTORY_POINTS = 33


def refused_view(params: "AmpParams", line: LoadLine,
                 refusal: PairRefusal) -> WorkingLineView:
    """The working line of a pair that is none: nothing is drawn, and
    its place says why."""
    return WorkingLineView(
        circuit=params.circuit, load_line=line, error=refusal.code,
        error_params=refusal.figures)


def working_line_view(stage: "Stage", figures: Figures) -> WorkingLineView:
    """The working line of ``stage``, beside the ``figures`` computed of it."""
    view = WorkingLineView(
        circuit=stage.params.circuit,
        load_line=stage.line,
        intersections=stage.crossings,
        hd=figures.dist,
        hd_error=figures.error,
        method_used=figures.method,
    )
    swing = _swing_drawn(stage.params.half_swing, figures.dist)
    of_a_pair = stage.params.circuit == CIRCUIT_PP
    pair = _add_composite(view, stage) if of_a_pair else None
    _put_on_the_line(view, stage, swing)
    _draw_the_line(view, stage)
    if of_a_pair:
        # Single source for every plot of a pair: the polyline is its path, the
        # intersections are points of that path, the geometry its ordinates.
        if not _walk_on_the_model(view, stage, swing) and pair is not None:
            _walk_on_the_curves(view, pair, stage.bias, swing)
    elif isinstance(stage.model, CoupledStageModel):
        _draw_the_anode(view, stage, swing)
    if stage.windings_dropped:
        # Windings asked for but not applied (no tube model of a
        # matched pair): intersections and Q are those of the stage
        # without them (method visibility — the UI shows a note).
        view.note = VIEW_NOTE_FIXED_UG2
    if isinstance(stage.model, CoupledStageModel) and view.intersections:
        view.model_family = _family_of(stage, view.intersections)
    view.windings = windings_summary(stage, None)
    return view


# ─── The line, the rest point, the swing ─────────────────────────────────

def _swing_drawn(asked: Optional[float], dist: Optional[Dict]) -> Optional[float]:
    """The half-swing marked on the line — independent of the HD method (and of
    whether HD computed at all): the markers must survive an HD failure. The
    swing set wins; unset, it is the one of the figures. One the data could not
    take whole is drawn as it was used: the marks stand where the numbers
    were computed."""
    dist = dist or {}
    if asked and asked >= MIN_SWING_V and not dist.get("manual_swing_clamped"):
        return asked
    return dist.get("half_swing")


def _put_on_the_line(
    view: WorkingLineView, stage: "Stage", swing: Optional[float],
) -> None:
    """The rest point and the swing on the line - and the line itself where a
    signal moves it: that which the figures were read on, and its points."""
    rest = stage.rest_point
    on_transformer = isinstance(stage.line, TransformerLoadLine) and rest is not None
    if rest is not None:
        view.q_ua, view.q_ia = rest
    if on_transformer and swing:
        view.load_line, view.intersections = stage.under_signal(swing)
    view.swing_geometry = _swing_geometry(view.intersections, stage.bias, swing)
    if (swing and stage.model is not None and stage.params.circuit != CIRCUIT_PP
            and "ua_0" in view.swing_geometry and "pt_neg" not in view.swing_geometry):
        view.swing_geometry.update(_ends_on_the_model(stage, view.load_line, swing))
    if on_transformer and "ua_0" in view.swing_geometry:
        # the tube rests on the line of the winding, not on that one
        view.swing_geometry.update(ua_0=view.q_ua, ia_0=view.q_ia)


def _swing_geometry(
    crossings: List[Dict], ug1_bias: float, half_swing: Optional[float],
) -> Dict:
    """Method-independent Q/swing geometry on the working line.

    Pure intersection interpolation: Q at the bias, swing ends at
    bias +/- swing (pt_pos is the side toward grid zero), half-
    points at bias +/- swing/2. Consumers: 2D swing markers, heatmap
    Q/triangles, the Transfer swing region, slice dim-accent.

    Past the last curve the line would be read on along the last two
    crossings, to a negative current or below the cathode: there is no rest
    point there, and a swing that goes there has no ends (but on a model,
    ``_ends_on_the_model``).
    """
    levels = [p["ug1"] for p in crossings]

    def is_on_the_curves(level: float) -> bool:
        return min(levels) - SWING_HOLD_TOLERANCE_V <= level <= max(levels) + SWING_HOLD_TOLERANCE_V

    if len(levels) < 2 or not is_on_the_curves(ug1_bias):
        return {}
    geometry: Dict = {}
    q = interp_intersection(crossings, ug1_bias)
    if q is not None:
        geometry.update(ug1_0=ug1_bias, ua_0=q["ua"], ia_0=q["ia"])
    if half_swing and half_swing > 0 and all(map(is_on_the_curves, (ug1_bias - half_swing, ug1_bias + half_swing))):
        for high_key, low_key, step in (
                ("pt_pos", "pt_neg", half_swing),
                ("pt_high_half", "pt_low_half", half_swing / 2.0)):
            high = interp_intersection(crossings, ug1_bias + step)
            low = interp_intersection(crossings, ug1_bias - step)
            if high and low:
                geometry.update({high_key: high, low_key: low})
    return geometry


def _ends_on_the_model(stage: "Stage", line: LoadLine, half_swing: float) -> Dict:
    """The swing that goes past the last curve of the scan, off the model its
    figures are of: that goes on where the scan has ended. Empty — it has no
    point of the line at one of the ends."""
    steps = {"pt_neg": -half_swing, "pt_low_half": -half_swing / 2.0,
             "pt_high_half": half_swing / 2.0, "pt_pos": half_swing}
    found = stage.model_at([stage.bias + step for step in steps.values()], line)
    return dict(zip(steps, found)) if len(found) == len(steps) else {}


def _draw_the_line(view: WorkingLineView, stage: "Stage") -> None:
    """The lines of the load. The plot has the curves of the anode: they are
    drawn at the current of the anode under theirs."""
    per_anode = stage.load_per_anode

    def drawn(of_the_load: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
        return [(ua, current / per_anode) for ua, current in of_the_load]

    line = view.load_line
    view.polyline = drawn(working_line_polyline(
        line, view.q_ua, None if view.q_ia is None else view.q_ia * per_anode))
    if isinstance(line, TransformerLoadLine) or (
            isinstance(line, PushPullLoadLine) and line.ra_dc > 0):
        view.dc_polyline = drawn(line.endpoints_dc())


# ─── The way of a tube of a pair ─────────────────────────────────────────

def _add_composite(view: WorkingLineView, stage: "Stage") -> Optional[Composite]:
    """The composite of the pair solved on its measured curves — exactly the
    curve pp_distortion/Chebyshev analyse; handed back for the way of its
    tubes. Where the numbers come from a stage model whose windings the
    curves cannot carry, it is the composite as measured: the reference next
    to them, with no way of a tube in it (``None``)."""
    params = stage.params
    view.pp_bias = stage.bias
    if not stage.curves_carry_windings:
        view.pp_composite = stage_composite(
            stage.points, stage.points_b, stage.line, ug1_bias=stage.bias,
            ug2_filter=params.ug2_filter, as_measured=True)
        return None
    pair = composite_on_load(
        stage.points, stage.points_b, stage.line, ug1_bias=stage.bias,
        ug2_filter=params.ug2_filter, half_swing=params.half_swing,
        surfaces=stage.surfaces())
    view.pp_composite = pair.points if pair is not None else []
    return pair


def _walk_on_the_model(
    view: WorkingLineView, stage: "Stage", swing: Optional[float],
) -> bool:
    """The way of a tube of a matched pair by the joint solve on its model,
    REGARDLESS of the HD method: the trajectory itself is the polyline (kink
    Zaa/2 -> Zaa/4). ``False`` — no such model, or the solve diverged."""
    if stage.model is None or stage.points_b is not None or not swing:
        return False
    path = pp_joint_trajectory(
        stage.model, stage.line, stage.bias, swing, stage.ug2)
    if not path or len(path["points"]) < 5:
        return False
    points = path["points"]
    view.pp_trajectory = points
    view.pp_kink = path.get("kink")
    view.pp_line_source = PP_LINE_MODEL
    view.polyline = [(p["ua"], p["ia"]) for p in points]
    view.intersections = _path_at_levels(points, view.intersections)
    # The drives of a trajectory hold the bias, the ends and the half-points
    # exactly (PP_TRAJECTORY_POINTS is odd and (n-1) % 4 == 0).
    last = len(points) - 1
    rest = points[last // 2]
    view.swing_geometry = {
        "ug1_0": stage.bias, "ua_0": rest["ua"], "ia_0": rest["ia"],
        "pt_neg": points[0], "pt_pos": points[last],
        "pt_low_half": points[last // 4],
        "pt_high_half": points[3 * last // 4],
    }
    return True


def _path_at_levels(path: List[Dict], crossings: List[Dict]) -> List[Dict]:
    """The points of a trajectory at the measured grid levels of ``crossings``
    it goes over, read between its samples. The load current and the actual
    electrode voltages of a stage with windings travel with them."""
    drives = np.array([p["ug1"] for p in path])
    keys = ["ua", "ia", *(key for key in COUPLED_POINT_KEYS
                          if all(key in p for p in path))]
    values = {key: np.array([p[key] for p in path]) for key in keys}
    return [
        {"ug1": float(level),
         **{key: float(np.interp(level, drives, values[key])) for key in keys}}
        for level in sorted({round(p["ug1"], 2) for p in crossings})
        if (drives[0] - SWING_HOLD_TOLERANCE_V <= level
            <= drives[-1] + SWING_HOLD_TOLERANCE_V)]


def _walk_on_the_curves(
    view: WorkingLineView, pair: Composite, ug1_bias: float,
    half_swing: Optional[float],
) -> None:
    """... the way the solve on the measured curves took: the same solve
    the numbers of the data methods come from. The markers stand on the
    measured levels, the path between them is straight. Without a swing it
    runs over all the levels; a stretch of drive too short to draw a path over
    leaves the constructed line."""
    if not pair.points:
        return
    # tube A at every level the pair was solved at, and at rest: where the
    # bias stands between two of them the path passes through the rest point,
    # not straight from one level to the next
    tube = [{"ug1": c["ug1"], "ua": c["ua_a"], "ia": c["ia_a"],
             **{key: c[key] for key in COUPLED_POINT_KEYS if key in c}}
            for c in pair.points]
    rest = pair.rest_point
    walk = tube
    if all(abs(p["ug1"] - rest["ug1"]) >= UG1_MATCH_TOLERANCE_V for p in tube):
        walk = sorted([*tube, rest], key=lambda p: p["ug1"])
    low, high = tube[0]["ug1"], tube[-1]["ug1"]
    if half_swing:
        low = max(low, ug1_bias - half_swing)
        high = min(high, ug1_bias + half_swing)
    if high - low < UG1_MATCH_TOLERANCE_V:
        return
    view.pp_trajectory = [
        interp_intersection(walk, low),
        *(p for p in walk if (low + UG1_MATCH_TOLERANCE_V < p["ug1"]
                              < high - UG1_MATCH_TOLERANCE_V)),
        interp_intersection(walk, high)]
    # the first level above the bias at which the partner is cut off
    gone = cut_off_below(float(np.interp(
        ug1_bias, [c["ug1"] for c in pair.points], [c["ia_b"] for c in pair.points])))
    view.pp_kink = next(
        (tube[k + 1]
         for k, (before, at) in enumerate(zip(pair.points, pair.points[1:]))
         if (ug1_bias < at["ug1"] <= high + UG1_MATCH_TOLERANCE_V
             and at["ia_b"] <= gone < before["ia_b"])), None)
    view.pp_line_source = PP_LINE_CURVES
    view.polyline = [(p["ua"], p["ia"]) for p in view.pp_trajectory]
    view.intersections = [
        p for p, c in zip(tube, pair.points)
        if c["on_level"] and (low - SWING_HOLD_TOLERANCE_V <= p["ug1"]
                              <= high + SWING_HOLD_TOLERANCE_V)]
    view.swing_geometry = _swing_geometry(walk, ug1_bias, half_swing)
    # the cross of the rest point stands where the solve
    # that drew the line rests the tube
    view.q_ua, view.q_ia = rest["ua"], rest["ia"]


# ─── A stage with windings ───────────────────────────────────────────────

def _draw_the_anode(
    view: WorkingLineView, stage: "Stage", swing: Optional[float],
) -> None:
    """Single-ended stage with windings: the LOAD current runs
    along the straight AC line, the anode current — what the
    plot shows — leaves it by the screen share. Draw what the
    anode does, over the drive range of the markers and of the
    swing."""
    if not (isinstance(view.load_line, TransformerLoadLine) and view.intersections):
        return
    drives = [p["ug1"] for p in view.intersections]
    if swing:
        drives += [stage.bias - swing, stage.bias + swing]
    path = stage.model_at(
        np.linspace(min(drives), max(drives), STAGE_TRAJECTORY_POINTS),
        view.load_line)
    if len(path) >= 2:
        view.polyline = [(p["ua"], p["ia"]) for p in path]


def _family_of(
    stage: "Stage", markers: List[Dict],
) -> List[Tuple[float, np.ndarray, np.ndarray]]:
    """The curves of the COUPLED model the tube follows (screen and grid follow
    the anode): of the SAME wrapped object that produced the ``markers``, at
    their levels.

    Each curve covers the measured anode voltages and runs on
    to its own marker: a transformer stage swings above the
    supply, past the last measured voltage, and a marker there
    must still sit on its curve. Stopping at the marker keeps
    the curve within the currents the line itself reaches (the
    plot's range is not stretched by a curve nobody follows).
    """
    reached: Dict[float, float] = {}
    for p in markers:
        level = round(p["ug1"], 2)
        reached[level] = max(reached.get(level, 0.0), p["ua"])
    levels = sorted(reached)
    measured_to = max((p["ua"] for p in stage.points),
                      default=MODEL_UA_MAX_DEFAULT_V)
    ends = np.asarray([max(measured_to, reached[g]) for g in levels], dtype=float)
    ua = MODEL_UA_MIN_V + ((ends[:, None] - MODEL_UA_MIN_V)
                           * np.linspace(0.0, 1.0, MODEL_FAMILY_POINTS)[None, :])
    ia = model_ia_array(
        stage.model, ua, np.asarray(levels, dtype=float)[:, None], stage.ug2)
    return [(level, ua[i], np.asarray(ia[i], dtype=float))
            for i, level in enumerate(levels)]
