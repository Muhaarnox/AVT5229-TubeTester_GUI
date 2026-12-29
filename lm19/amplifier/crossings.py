"""Where the line of a load crosses the curves of its tube: the measured ones
(``find_intersections``, ``MeasuredStage``) and those of a model
(``find_intersections_model``, ``find_stage_intersections``).

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import numpy as np

from lm19.amplifier.constants import MIN_SWING_V, SWING_HOLD_TOLERANCE_V, UG1_MATCH_TOLERANCE_V
from lm19.amplifier.circuit_solver import (
    _DFT_NEWTON_MAX_ITER_SE,
    _circuit_residual,
    _load_current_of,
    _newton_solve_vec,
)
from lm19.amplifier.loadlines import (
    LoadLine,
    PushPullLoadLine,
    TransformerLoadLine,
    line_through,
    pp_working_line_ia,
)
from lm19.amplifier.rest_point import data_rest_point
from lm19.amplifier.roots import _bisected
from lm19.amplifier.signal_line import _line_of_the_mean, _signal_point
from lm19.amplifier.stage_points import (
    KEY_GRID_CATHODE,
    KEY_LOAD_CURRENT,
    _refer_to_drive,
    _store_coupled_keys,
    signal_current,
)
from lm19.amplifier.swing import _MEAN_SAMPLES, _swing_wave, _widest_within
from lm19.amplifier.tube_curves import CurvesOfATube, PointsOrCurves, _with_the_anode
from lm19.constants import (
    MODEL_SEARCH_POINTS,
    MODEL_UA_MAX_DEFAULT_V,
    MODEL_UA_MIN_V,
)
from lm19.tube_model_base import (
    has_load_current_hook,
    model_ia_array,
    model_load_current_array,
)

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

# Takes the crossings of a stage to the axis its signal is given on.
ReferFn = Callable[[List[Dict]], List[Dict]]


# ─── Measured curves ─────────────────────────────────────────────────────

def find_intersections(
    points: PointsOrCurves,
    load_line: LoadLine,
    ug2_filter: Optional[float] = None,
    ug1_bias: Optional[float] = None,
) -> List[Dict]:
    """Find intersections of load_line with Ia(Ua) curves.

    Groups points by grid level, sorts each group by Ua,
    finds sign-change of (Ia_measured - Ia_loadline), interpolates.

    For TransformerLoadLine / PushPullLoadLine with ``ug1_bias`` provided
    the stage has a rest point, and its line runs through it
    (:class:`MeasuredStage`).

    A caller that goes over many lines puts the curves together once and
    gives those (:class:`CurvesOfATube`).
    """
    if ug1_bias is not None and isinstance(
            load_line, (TransformerLoadLine, PushPullLoadLine)):
        return MeasuredStage(points, load_line, ug1_bias, ug2_filter).crossings()
    found = CurvesOfATube.of(points, ug2_filter).met_by(load_line.ia_at_ua)
    _refer_to_drive(found, load_line)
    return found


class MeasuredStage:
    """One tube on its load at one bias, read off its measured curves:
    where it rests, and where its line crosses the curves — the line of a
    small signal, or the one a signal that lasts leaves it on.

    A stage with a transformer (single-ended or a pair, the line of one
    tube) and a cathode follower have a rest point of their own;
    any other line has none, and ``rest`` is ``None``.
    """

    def __init__(
        self, points: PointsOrCurves, load_line: LoadLine, ug1_bias: float,
        ug2_filter: Optional[float] = None,
    ) -> None:
        self.load_line = load_line
        self.ug1_bias = ug1_bias
        self.rest: Optional[Dict] = None
        self._of_transformer = isinstance(
            load_line, (TransformerLoadLine, PushPullLoadLine))
        self._tube = CurvesOfATube.of(points, ug2_filter)
        if not self._tube.curves or not self._of_transformer:
            return
        rest = data_rest_point(self._tube, load_line, ug1_bias)
        if rest is None:
            # The line of a transformer stage is that of its rest point; the
            # line of the plain-resistor formula (through the supply
            # voltage at zero current) is no line of this stage, and its
            # crossings would be figures of none.
            log.warning(
                "no rest point of the %s stage on the measured curves at "
                "Ug1 = %.2f V — no crossings",
                type(load_line).__name__, ug1_bias)
            return
        self.rest = {"ug1": ug1_bias, "ua": rest[0], "ia": rest[1]}
        if self._tube.load_per_anode != 1.0:
            self.rest[KEY_LOAD_CURRENT] = rest[1] * self._tube.load_per_anode

    def crossings(self, load_line: Optional[LoadLine] = None) -> List[Dict]:
        """Where ``load_line`` (the stage's own: that of a small signal)
        crosses the curves, on the axis of the drive."""
        line = self.load_line if load_line is None else load_line
        if not self._of_transformer:
            found = self._tube.met_by(line.ia_at_ua)
            _refer_to_drive(found, line)
            return found
        if self.rest is None:
            return []
        rest = (self.rest["ua"], signal_current(self.rest))
        if isinstance(line, TransformerLoadLine):
            found = self._tube.met_by(line_through(line.signal_point(rest), line.ra_ac))
            _refer_to_drive(found, line, rest[0])
            return found
        # The kinked path of one tube (Z2 until the cutoff of its partner, Z4
        # beyond): the straight -1/Z4 line through Q is wrong between the two.
        found = self._tube.met_by(lambda ua: pp_working_line_ia(ua, *rest, line.ra_aa))
        _refer_to_drive(found, line)
        return found

    def on_every_curve(self, line: TransformerLoadLine) -> List[Dict]:
        """Where the line meets the curves, each followed beyond its scan
        where the line does not cross it within (:class:`CurvesOnOneGrid`)
        — what the mean current is looked for by. The figures of the stage are
        read off the crossings alone."""
        ua, current = line.signal_point((self.rest["ua"], signal_current(self.rest)))
        # the straight line of the load ends where its current would be none
        found = _with_the_anode(
            [{"ug1": level, "ua": met_ua, "ia": met_ia} for level, met_ua, met_ia
             in self._tube.on_one_grid.met_by(ua + current * line.ra_ac, line.ra_ac)],
            self._tube.load_per_anode)
        _refer_to_drive(found, line, self.rest["ua"])
        return found

    def line_under(
        self, half_swing: Optional[float], *,
        wave: Optional[np.ndarray] = None, refer: Optional[ReferFn] = None,
    ) -> LoadLine:
        """The line under a signal of ``half_swing`` (the widest the curves
        hold, where none is set) that lasts: through the point of its mean
        current (:func:`line_under_signal`).

        ``wave`` — one cycle of the signal as a share of the half-swing (a
        single tone). ``refer`` — takes the crossings to the axis the signal
        is given on: the input of a stage in a loop of feedback.
        """
        if not isinstance(self.load_line, TransformerLoadLine) or self.rest is None:
            return self.load_line
        return _LastingSignal(self, half_swing, wave, refer).line()

    def crossings_under(
        self, half_swing: Optional[float], *,
        wave: Optional[np.ndarray] = None, refer: Optional[ReferFn] = None,
    ) -> List[Dict]:
        """The crossings of that line, on the axis ``refer`` takes them to."""
        found = self.crossings(self.line_under(half_swing, wave=wave, refer=refer))
        return found if refer is None else refer(found)

    def widest_swing(self) -> float:
        """The widest swing around the bias the curves hold, on the line it
        leaves the stage on; 0 — they hold none."""
        return _widest_within(
            sorted(self.crossings_under(None), key=lambda p: p["ug1"]),
            self.ug1_bias, None)


class _LastingSignal:
    """A signal on a measured stage behind a transformer, or a follower, that
    lasts (see :meth:`MeasuredStage.line_under`). Its mean current moves the
    line of the stage, and what swing the curves hold is told by the crossings
    of the line it is moved to."""

    def __init__(self, stage: MeasuredStage, half_swing: Optional[float],
                 wave: Optional[np.ndarray], refer: Optional[ReferFn]) -> None:
        self._stage = stage
        self._asked = half_swing
        self._shape = _swing_wave(_MEAN_SAMPLES) if wave is None else wave
        self._refer = refer

    def line(self) -> LoadLine:
        """The line of the widest swing up to the one asked for that the curves
        hold on it."""
        at_rest, bias = self._stage.load_line, self._stage.ug1_bias
        # A line the signal has moved may cross curves the line at rest does
        # not reach, and the other way round: the swing is that of every
        # curve first.
        every = self._on_its_axis(self._stage.on_every_curve(at_rest))
        swing = _widest_within(every, bias, self._asked)
        if swing < MIN_SWING_V:
            return at_rest
        under = self._moved_by(swing)
        if under is not None:
            return under
        # The wider the signal the farther it moves the line, and the fewer
        # curves are met there: the widest swing they hold ends on one of them.
        ends = sorted({end for end in (abs(p["ug1"] - bias) for p in every)
                       if MIN_SWING_V <= end < swing})
        held_by, low, high = at_rest, 0, len(ends)
        while low < high:
            middle = (low + high) // 2
            under = self._moved_by(ends[middle])
            if under is None:
                high = middle
            else:
                held_by, low = under, middle + 1
        return held_by

    def _on_its_axis(self, crossings: List[Dict]) -> List[Dict]:
        return sorted(crossings if self._refer is None else self._refer(crossings),
                      key=lambda p: p["ug1"])

    def _moved_by(self, swing: float) -> Optional[LoadLine]:
        """The line this swing leaves the stage on; ``None`` — the curves
        it crosses there do not hold the swing."""
        drive = self._stage.ug1_bias + swing * self._shape

        def mean_on(line: LoadLine) -> Optional[float]:
            points = self._on_its_axis(self._stage.on_every_curve(line))
            if len(points) < 2:
                return None
            return float(np.mean(np.interp(
                drive, [p["ug1"] for p in points], [signal_current(p) for p in points])))

        under = _line_of_the_mean(
            self._stage.load_line, signal_current(self._stage.rest), mean_on)
        held = _widest_within(self._on_its_axis(self._stage.crossings(under)),
                              self._stage.ug1_bias, self._asked)
        return under if held > swing - SWING_HOLD_TOLERANCE_V else None


# ─── A tube model ────────────────────────────────────────────────────────

# Transformer/PP AC-line reach: the zero-current end of the AC line lies at
# Ua_q + Iq·Ra_ac. The model intersection scan extends its upper Ua bound to
# that point × this margin so the last (deep-bias, low-current) curves of
# the family are not truncated by a fixed caller-side ceiling.
_AC_REACH_MARGIN = 1.05

# Drive voltages scanned to find where the grid of a stage with a
# cathode winding reaches given levels. The grid-to-cathode voltage is a
# smooth, monotonic function of the drive, so a coarse scan interpolates
# to a small fraction of a volt.
_DRIVE_SCAN_POINTS = 61


def with_the_rest_point(
    crossings: List[Dict], model: Optional["TubeModelProtocol"], load_line: LoadLine,
    ug1_bias: Optional[float], ug2: float = 0.0,
) -> List[Dict]:
    """The crossings of the levels of a stage with its rest point among them,
    solved on its model; without one they are what there is. Taken between two
    levels it stood beside itself: under the knee of an EL84 the gain of the
    stage was that of another point, 37 for 30."""
    if model is None or ug1_bias is None or any(
            abs(p["ug1"] - ug1_bias) < UG1_MATCH_TOLERANCE_V for p in crossings):
        return crossings
    at_rest = find_intersections_model(
        model, load_line, [ug1_bias], ug2=ug2, ug1_bias=ug1_bias, solve_first=True)
    return sorted([*crossings, *at_rest], key=lambda p: p["ug1"])


def find_intersections_model(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    ug1_values: List[float],
    ug2: float = 0.0,
    ua_range: Tuple[float, float] = (MODEL_UA_MIN_V, MODEL_UA_MAX_DEFAULT_V),
    n_search: int = MODEL_SEARCH_POINTS,
    ug1_bias: Optional[float] = None,
    solve_first: bool = False,
) -> List[Dict]:
    """Find load-line intersections using model.ia() directly.

    Uses dense evaluation + bisection for each Ug1 value.
    Much more accurate than point-based interpolation.

    ``solve_first`` — the drives of one swing, asked for at every point of a
    sweep: the solver of the spectrum finds them in a tenth of the time.
    The scan follows where it leaves one of them open.
    """
    line = _line_of_a_model(model, load_line, ug1_bias, ug2)
    ug1 = np.asarray(list(ug1_values), dtype=float)
    if line is None or ug1.size == 0:
        return []
    current_on_line, reach = line
    ua_hi = max(ua_range[1], load_line.ub, reach)
    # The line is met by the LOAD current (the anode current for a bare model).
    current = _load_current_of(model, ug2)

    if solve_first:
        ua, left_open, _worst = _newton_solve_vec(
            current, current_on_line, ug1, (ua_range[0] + ua_hi) / 2.0,
            _DFT_NEWTON_MAX_ITER_SE)
        if not left_open and np.all(np.isfinite(ua)):
            return _points_of_a_model(model, ua, ug1, ug2)

    # The whole family in ONE call of the model, one array for the line.
    at = np.linspace(ua_range[0], ua_hi, n_search)
    over = current(at[None, :], ug1[:, None]) - np.broadcast_to(
        np.asarray(current_on_line(at), dtype=float), at.shape)[None, :]
    # The first change of sign of each curve; a zero beside a zero is none.
    changes = (over[:, :-1] * over[:, 1:] <= 0) & (
        (over[:, :-1] != 0.0) | (over[:, 1:] != 0.0))
    rows = np.nonzero(changes.any(axis=1))[0]
    if not rows.size:
        return []
    first = np.argmax(changes, axis=1)[rows]
    ua = _bisected(
        lambda volts, which: _circuit_residual(
            current, current_on_line, volts, ug1[rows[which]]),
        at[first], at[first + 1], over[rows, first], over[rows, first + 1])
    return _points_of_a_model(model, ua, ug1[rows], ug2)


def _line_of_a_model(
    model: "TubeModelProtocol", load_line: LoadLine, ug1_bias: Optional[float],
    ug2: float,
) -> Optional[Tuple[Callable[[np.ndarray], np.ndarray], float]]:
    """The load current of the line a stage of ``model`` works on over the anode
    voltage, and how far up the anode it has to be followed, V (0 — no farther
    than the caller looks); ``None`` — the stage has no rest point.

    A line with a rest point runs through it, or through the point of its mean
    current, and reaches zero current at Ua_q + Iq·Ra — beyond any bound a
    caller would guess for a hot current and a big load: the search goes
    there, so that deep-bias crossings are not silently truncated.
    """
    if ug1_bias is None or not isinstance(
            load_line, (TransformerLoadLine, PushPullLoadLine)):
        return load_line.ia_at_ua, 0.0
    point = _signal_point(model, load_line, ug1_bias, ug2)
    if point is None:
        log.warning("no rest point of the %s stage by its model at "
                    "Ug1 = %.2f V — no crossings",
                    type(load_line).__name__, ug1_bias)
        return None
    if isinstance(load_line, TransformerLoadLine):
        on_line, slope = line_through(point, load_line.ra_ac), load_line.ra_ac
    else:
        # the kinked path, as on measured curves; its cutoff lies on the
        # class-A slope, farther than the straight Z4 line
        slope, ra_aa = load_line.ra_class_a, load_line.ra_aa

        def on_line(ua: np.ndarray) -> np.ndarray:
            return pp_working_line_ia(ua, *point, ra_aa)
    return on_line, (point[0] + point[1] * max(slope, 0.0)) * _AC_REACH_MARGIN


def _points_of_a_model(
    model: "TubeModelProtocol", ua_x: np.ndarray, ug1_act: np.ndarray,
    ug2: float,
) -> List[Dict]:
    """The points of a stage found at the anode voltages ``ua_x`` for the
    drives ``ug1_act``, by drive."""
    ia_x = model_ia_array(model, ua_x, ug1_act, ug2)

    intersections: List[Dict] = [
        {"ug1": float(ug1_act[k]), "ua": float(ua_x[k]), "ia": float(ia_x[k])}
        for k in range(ua_x.shape[0])
    ]
    if has_load_current_hook(model):
        # A model coupled through transformer windings: "ia" stays the
        # anode current (plotted points, dissipation), "il" is what the
        # load receives (signal, power), and "ug1" is the DRIVE voltage —
        # "ugk" carries the actual grid-to-cathode voltage.
        il_x = model_load_current_array(model, ua_x, ug1_act, ug2)
        _store_coupled_keys(intersections, model, ua_x, ug1_act, il_x)
    intersections.sort(key=lambda p: p["ug1"])
    return intersections


def find_stage_intersections(
    model: "TubeModelProtocol",
    load_line: LoadLine,
    grid_levels: List[float],
    ug2: float = 0.0,
    ua_range: Tuple[float, float] = (MODEL_UA_MIN_V, MODEL_UA_MAX_DEFAULT_V),
    ug1_bias: Optional[float] = None,
) -> List[Dict]:
    """Load-line intersections of a stage at given GRID-TO-CATHODE levels.

    ``grid_levels`` are the grid voltages a tube was measured at. For a
    bare model, and for a stage whose grid is not tied to a winding, a
    level IS the drive voltage and this is exactly
    :func:`find_intersections_model`. A cathode winding lifts the
    cathode with the signal: the grid reaches a level at a drive voltage
    that is higher by the cathode swing. Those drive voltages are found
    first, so the returned points still sit on the tube's own curves of
    the given levels and cover the range the tube was measured in —
    instead of stopping far short of it, at the highest measured grid
    voltage read as a DRIVE voltage.
    """
    def at_drives(drives: List[float]) -> List[Dict]:
        return find_intersections_model(
            model, load_line, drives, ug2=ug2, ua_range=ua_range, ug1_bias=ug1_bias)

    levels = [float(g) for g in grid_levels]
    beta = float(getattr(model, "beta", 0.0) or 0.0)
    if beta == 0.0 or not levels:
        return at_drives(levels)
    # The cathode rides at beta * (ub - ua) against ground and the anode
    # stays between zero and about twice the supply: the drive never
    # leaves the levels by more than beta * ub on either side.
    reach = beta * float(model.ub)
    coarse = at_drives(np.linspace(
        min(levels) - reach, max(levels) + reach, _DRIVE_SCAN_POINTS).tolist())
    if len(coarse) < 2:
        return coarse
    ugk, first = np.unique(
        np.array([p[KEY_GRID_CATHODE] for p in coarse]), return_index=True)
    drive = np.array([p["ug1"] for p in coarse])[first]
    reachable = [g for g in levels if ugk[0] <= g <= ugk[-1]]
    if not reachable:
        return coarse
    return at_drives(np.interp(reachable, ugk, drive).tolist())
