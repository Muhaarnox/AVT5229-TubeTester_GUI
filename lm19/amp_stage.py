"""A stage as one source computes it — what was asked, the curves of its tube, the
line of its load, its model — and what is solved on them for more than one part
of the analysis: the stage at the measured levels, at the ends of its swing, on
the way between them, its screen over a cycle.

Pure logic; no Qt.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lm19.amplifier.constants import CIRCUIT_PP, REST_AT_LAST_READING_V
from lm19.amplifier.crossings import (
    MeasuredStage,
    find_intersections,
    find_intersections_model,
    find_stage_intersections,
)
from lm19.amplifier.loadlines import (
    LoadLine,
    PushPullLoadLine,
    TransformerLoadLine,
)
from lm19.amplifier.pair_on_model import pp_joint_trajectory
from lm19.amplifier.rest_point import _find_model_dc_q_point, data_rest_point
from lm19.amplifier.signal_line import line_under_a_tone
from lm19.amplifier.stage_params import (
    NO_COUPLING,
    CoupledStageModel,
    StageCoupling,
    build_stage_load_line,
    follower_rest_voltage,
    settle_held_screen,
    windings_need_model,
    wrap_model_for_stage,
)
from lm19.amplifier.stage_points import interp_intersection
from lm19.amplifier.sweeps import model_ua_ceiling
from lm19.amplifier.tube_curves import screen_slice
from lm19.analysis import grid_levels
from lm19.constants import MODEL_UA_MIN_V, SOURCE_MEASUREMENTS

if TYPE_CHECKING:
    from lm19.amp_result import AmpParams
    from lm19.amplifier.pair_composite import PairSurfaces
    from lm19.analysis import MeasuredSrk
    from lm19.tube_model_base import TubeModelProtocol

# Drive samples the screen current of a stage is read at over the swing, and
# phase samples of the half cycle it is then averaged over.
SCREEN_PATH_POINTS = 33
SCREEN_CYCLE_SAMPLES = 64


# ─── Put together ────────────────────────────────────────────────────────

def load_line_of(params: "AmpParams", coupling: StageCoupling) -> LoadLine:
    """The line of the load of the stage of ``params`` behind these windings, in
    the coordinates of the tube."""
    of_a_pair = params.circuit == CIRCUIT_PP
    return build_stage_load_line(
        params.circuit, params.ub, params.pp_raa if of_a_pair else params.ra,
        ra_dc=params.pp_ra_dc if of_a_pair else params.ra_dc,
        cf_rk=params.cf_rk, cf_rl=params.cf_rl, coupling=coupling)


def model_behind(
    params: "AmpParams", coupling: StageCoupling,
    model: Optional["TubeModelProtocol"], ug2_supply: float,
) -> Optional["TubeModelProtocol"]:
    """``model`` as the stage of ``params`` sees it through these windings and
    its screen resistor: of the same coupling as the line of its load
    (:func:`load_line_of`).

    The laws of the windings are counted from the supply voltage;
    the drive of a cathode follower — from its rest point, so that
    its bias stays the grid-to-cathode voltage the user set.
    """
    origin = params.ub
    rest: Optional[Tuple[LoadLine, float]] = None
    if coupling.follower and model is not None:
        origin = follower_rest_voltage(
            model, load_line_of(params, coupling), params.ug1_bias, ug2_supply)
    if coupling.screen_resistor > 0.0:
        # the screen is fed through the resistor, not from the
        # stiff supply the tube was measured on; bypassed, the
        # resistor acts through the rest point of THIS stage
        ug2_supply = params.screen_supply or params.ub
        rest = (load_line_of(params, coupling), params.ug1_bias)
    return wrap_model_for_stage(
        model, coupling, ub=origin, ug2_supply=ug2_supply, rest=rest)


# ─── The stage ───────────────────────────────────────────────────────────

@dataclass(frozen=True, eq=False)
class Stage:
    """One stage as one source computes it: what the parts of its analysis hand
    each other.

    Attributes:
        params: What was asked.
        source: Whose figures these are: the measured curves, a type of model.
        points: The curves of its tube, at every level of the screen.
        line: The line of its load, in the coordinates of the tube.
        asked: The windings and the screen resistor asked for.
        coupling: Those it is computed with: a source may not carry them.
        model: Its tube model seen through them; ``None`` — the stage is read
            off the measured curves.
        ug2: What the screen of the model runs at, V; 0 without a model.
        is_triode: The tube has no screen.
        screen_is_tied: ... or it was measured with the screen on its anode.
        load_per_anode: What the load carries for a milliampere of the anode.
        recorded_mode: The mode of the run of ``points``, where it is kept
            apart from them.
        measured_srk: The S/R/K measured on the tube.
        surfaces: Gives the measured surfaces of the tubes of a pair.
        points_b: The curves of the second of two different tubes of a pair;
            ``None`` — the stage is no such pair.
    """

    params: "AmpParams"
    source: str
    points: List[Dict]
    line: LoadLine
    asked: StageCoupling
    coupling: StageCoupling
    model: Optional["TubeModelProtocol"]
    ug2: float
    is_triode: bool
    screen_is_tied: bool
    load_per_anode: float
    recorded_mode: Optional[str]
    measured_srk: Sequence["MeasuredSrk"]
    surfaces: Callable[[], Optional["PairSurfaces"]]
    points_b: Optional[List[Dict]] = None

    def with_model(self, model: "TubeModelProtocol") -> "Stage":
        """The same stage on another state of its model."""
        return replace(self, model=model)

    @property
    def has_its_own_screen(self) -> bool:
        """The tube has a screen the stage can hold where it likes."""
        return not (self.is_triode or self.screen_is_tied)

    @property
    def bias(self) -> float:
        """Its grid bias, V."""
        return self.params.ug1_bias

    @property
    def lost_its_model(self) -> bool:
        """A type of model was asked for and is not there: the stage is read off
        the measured curves, and must not be told for one on a model."""
        return self.model is None and self.source != SOURCE_MEASUREMENTS

    @property
    def windings_dropped(self) -> bool:
        """Windings or a screen resistor were asked for, and the stage is
        computed without them."""
        return self.coupling.is_identity and not self.asked.is_identity

    @property
    def curves_carry_windings(self) -> bool:
        """A method that works on the measured curves computes the stage WITH its
        windings (or the stage has none)."""
        return not windings_need_model(self.coupling, is_triode=not self.has_its_own_screen)

    @cached_property
    def line_for_curves(self) -> LoadLine:
        """The load line for a method that works on the measured curves.

        Where the curves stay valid with the windings (the screen does
        not move against the cathode) the method gets the line of the
        stage: its larger load, and the grid feedback the method applies
        to the measured levels. Where they do not, the method cannot see
        the windings and must not be given a load scaled for a cathode
        winding either: its numbers are those of the stage WITHOUT
        windings, and a warning says so. A screen tap alone leaves the
        load as it is — the same line is returned.
        """
        if self.curves_carry_windings or self.coupling.load_scale == 1.0:
            return self.line
        return load_line_of(self.params, NO_COUPLING)

    @cached_property
    def points_at_its_screen(self) -> List[Dict]:
        """Its curves at the screen level it is computed at."""
        return screen_slice(self.points, self.params.ug2_filter)

    # ── at rest and at the measured levels ──

    @cached_property
    def rest_point(self) -> Optional[Tuple[float, float]]:
        """Where the line of a stage with a transformer (of one tube, of a pair)
        or of a follower runs through at rest, on the curves of the anode:
        ``(anode voltage, anode current)``. It is that of whatever gives the
        points of the line: of the tube model whenever there is one, of the
        measured curves otherwise (the grid feedback of the line, if any,
        applied to the measured levels). ``None`` — a resistive stage, whose
        rest point comes with its figures, or none was found: read on past the
        last level its line crosses, a follower "rested" at -40 V."""
        line = self.line
        if not isinstance(line, (TransformerLoadLine, PushPullLoadLine)):
            return None
        if self.model is None:
            read = data_rest_point(
                self.points, line, self.bias, ug2_filter=self.params.ug2_filter)
            return read if read is not None and 0.0 <= read[0] <= line.ub + REST_AT_LAST_READING_V else None
        found = _find_model_dc_q_point(
            self.model, line.ub, line.ra_dc, self.bias, self.ug2)
        if found is None:
            return None
        # (the solver gives the LOAD current)
        return found[0], max(self.model.ia(found[0], self.bias, self.ug2), 0.0)

    @cached_property
    def ua_range(self) -> Tuple[float, float]:
        """The anode voltages its model is searched over."""
        return MODEL_UA_MIN_V, model_ua_ceiling(self.points, self.params.ub)

    @cached_property
    def crossings(self) -> List[Dict]:
        """The stage at the grid levels its tube was measured at, on the line of
        a small signal; with a cathode winding their drive voltages lie higher
        by the cathode swing."""
        if self.model is None:
            return find_intersections(
                self.points, self.line, ug2_filter=self.params.ug2_filter,
                ug1_bias=self.bias)
        return self._model_at_the_levels(self.line)

    def _model_at_the_levels(self, line: LoadLine) -> List[Dict]:
        return find_stage_intersections(
            self.model, line, grid_levels(self.points), ug2=self.ug2,
            ua_range=self.ua_range, ug1_bias=self.bias)

    @cached_property
    def on_curves(self) -> MeasuredStage:
        """The stage read off its measured curves under a signal."""
        return MeasuredStage(
            self.points, self.line, self.bias, self.params.ug2_filter)

    def under_signal(self, half_swing: float) -> Tuple[LoadLine, List[Dict]]:
        """The line of a stage of one tube and its points at the measured levels
        under a signal of ``half_swing``: its own two where a signal does not
        move the line."""
        line = (self.on_curves.line_under(half_swing) if self.model is None
                else self._line_of_a_tone(half_swing))
        if line is self.line:
            return line, self.crossings
        return line, (self.on_curves.crossings(line) if self.model is None
                      else self._model_at_the_levels(line))

    def _line_of_a_tone(self, half_swing: float) -> LoadLine:
        return line_under_a_tone(
            self.model, self.line, self.bias, half_swing, self.ug2)

    # ── over its swing ──

    def model_at(self, drives: Sequence[float], line: LoadLine) -> List[Dict]:
        """The stage solved on its model at these drives."""
        return find_intersections_model(
            self.model, line, [float(drive) for drive in drives], ug2=self.ug2,
            ua_range=self.ua_range, ug1_bias=self.bias)

    def ends_of_swing(self, half_swing: float) -> Optional[Tuple[Dict, Dict, Dict]]:
        """The stage at the negative end of the swing, at rest and at
        the positive end: solved exactly at those three drive voltages
        with a model, read off the intersections with the measured
        curves without one. The ends stand on the line of the signal, the
        tube at rest on that of none. ``None`` — it is not known at one."""
        low, high = self.bias - half_swing, self.bias + half_swing
        if self.model is None:
            _line, found = self.under_signal(half_swing)
            if min(len(self.crossings), len(found)) < 2:
                return None
            ends = (interp_intersection(found, low),
                    interp_intersection(self.crossings, self.bias),
                    interp_intersection(found, high))
            return None if None in ends else ends
        if isinstance(self.line, PushPullLoadLine):
            path = pp_joint_trajectory(
                self.model, self.line, self.bias, half_swing, self.ug2, n_points=5)
            if path is None:
                return None
            points = path["points"]
            return points[0], points[len(points) // 2], points[-1]
        ends = self.model_at((low, high), self._line_of_a_tone(half_swing))
        rest = self.model_at((self.bias,), self.line)
        if len(ends) != 2 or len(rest) != 1:
            return None
        return ends[0], rest[0], ends[1]

    def _path(self, half_swing: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Drive and anode voltages of one tube of the stage at evenly
        spaced drives over the whole swing, by its model; ``None`` where
        the stage could not be solved all the way."""
        if isinstance(self.line, PushPullLoadLine):
            path = pp_joint_trajectory(
                self.model, self.line, self.bias, half_swing, self.ug2,
                n_points=SCREEN_PATH_POINTS)
            points = path["points"] if path is not None else []
        else:
            points = self.model_at(
                np.linspace(self.bias - half_swing, self.bias + half_swing,
                            SCREEN_PATH_POINTS),
                self._line_of_a_tone(half_swing))
        if len(points) != SCREEN_PATH_POINTS:
            return None
        return (np.array([p["ug1"] for p in points], dtype=float),
                np.array([p["ua"] for p in points], dtype=float))

    def screen_over_a_cycle(
        self, half_swing: float,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Screen of one tube of the stage over a cycle of the drive:
        its voltage along the swing, and its current at equal steps of
        the phase — their mean is the mean over the cycle. ``None``
        where the stage could not be solved all the way."""
        path = self._path(half_swing)
        if path is None:
            return None
        drive, ua = path
        screen = np.asarray(self.model.screen_voltage(ua, drive), dtype=float)
        current = np.maximum(
            np.asarray(self.model.ig2_array(ua, drive), dtype=float), 0.0)
        # The drive is a sine: equal steps of its phase put it at these
        # voltages.
        phase = (np.arange(SCREEN_CYCLE_SAMPLES) + 0.5) * (
            np.pi / SCREEN_CYCLE_SAMPLES)
        at = self.bias + half_swing * np.cos(phase)
        return screen, np.interp(at, drive, current)

    # ── settled under a signal that lasts ──

    @property
    def settles(self) -> bool:
        """A capacitor stands across its screen resistor: under a signal that
        lasts it comes to hold another drop than that of the tube at rest."""
        return (isinstance(self.model, CoupledStageModel)
                and self.model.screen_bypassed)

    def settled_model(self, half_swing: float) -> Optional[CoupledStageModel]:
        """The model of a stage that settles (:attr:`settles`) as it is under a
        signal of ``half_swing`` that lasts: the capacitor holds the drop of the
        mean screen current of the cycle. ``None`` — no such state was found."""
        def mean_screen_current(model: CoupledStageModel) -> Optional[float]:
            walked = self.with_model(model).screen_over_a_cycle(half_swing)
            return None if walked is None else float(np.mean(walked[1]))

        return settle_held_screen(self.model, mean_screen_current)
