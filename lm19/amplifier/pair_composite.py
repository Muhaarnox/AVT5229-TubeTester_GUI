"""The composite characteristic of a push-pull pair on its measured curves.

``composite_on_load`` is the pair on its load, both tubes solved together on
their measured surfaces, with what was found on the way (``Composite``);
``stage_composite`` — its points alone; ``composite_characteristic`` — the
curves as measured, read at one anode voltage, mirrored and subtracted.

Pure logic; no Qt.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from lm19.amplifier.constants import EDGE_TOL_ABS, RA_DC_NEAR_ZERO_KOHM
from lm19.amplifier.circuit_solver import _over_its_own_mean, _pp_joint_solve_vec
from lm19.amplifier.loadlines import PushPullLoadLine
from lm19.amplifier.measured_surface import MeasuredSurface
from lm19.amplifier.roots import root_between
from lm19.amplifier.stage_points import KEY_GRID_CATHODE
from lm19.amplifier.swing import _CYCLE_SAMPLES, _swing_held, _swing_wave
from lm19.amplifier.tube_curves import (
    _apply_ug2_filter,
    _of_the_load,
    anode_curves_bend,
    group_curves_by_ug1,
    load_per_anode,
)
from lm19.constants import (
    BISECT_MAX_ITER,
    BISECT_TOLERANCE_V,
    EPS,
    GRID_LEVEL_SPREAD_V,
    UG1_ROUND,
)

log = logging.getLogger(__name__)


# ─── The pair on its load ────────────────────────────────────────────────

# The pair on measured surfaces is solved far tighter than a model is.
# Its residual is piecewise linear: a few more steps land on the root
# itself, and the composite then is what the curves give — not what a
# loose stopping rule left of them.
_JOINT_COMPOSITE_TOLERANCE_MA = 1e-9
_JOINT_COMPOSITE_MAX_ITER = 60
# A residual above this after the solve is worth a line in the log.
_JOINT_COMPOSITE_REPORT_MA = 1e-6
# An anode this close to zero volts has bottomed: the search ran into
# the end of its bracket, which it approaches and never touches.
_BOTTOMED_ANODE_V = 1e-6


class Tail(NamedTuple):
    """One tube of a pair on its way to cut-off: how far the drive goes before
    the tube comes below its lowest measured level, V, and the current it
    carries on that level at rest voltage, mA."""

    reach_v: float
    ia_ma: float


@dataclass(frozen=True)
class Composite:
    """A pair on its load: the points of its composite characteristic, by the
    drive (:func:`_joint_composite` tells what a point carries), and what was
    found with them.

    Attributes:
        rest_point: Tube A at rest, in the form of a point of its path under
            signal.
        iq_ma, iq_b_ma: The rest current of the anode of tube A, and of tube B
            of two different ones (``None`` — a pair of one tube), read AT its
            rest point: between the points of the composite a tube is on its
            path under signal.
        direct_ma: By how much the mean load current of tube A is above that
            of tube B: what the winding carries without a voltage.
        rest_outside_scan_v: Volts by which a tube rests outside the scan of
            its curves (the farther of the two), 0 inside it.
        tails: Of tube A and of tube B.
    """

    points: List[Dict]
    rest_point: Dict[str, float]
    iq_ma: float
    iq_b_ma: Optional[float]
    direct_ma: float
    rest_outside_scan_v: float
    tails: Sequence[Tail]


def composite_on_load(
    points_a: List[Dict],
    points_b: Optional[List[Dict]],
    load_line: PushPullLoadLine,
    *,
    ug1_bias: float,
    ug2_filter: Optional[float] = None,
    surfaces: Optional["PairSurfaces"] = None,
    half_swing: Optional[float] = None,
    near_ma: Optional[float] = None,
) -> Optional[Composite]:
    """The pair on ``load_line``, solved together on its measured surfaces
    (:func:`_joint_composite`): each tube read at its own anode voltage,
    the drive counted with what a cathode winding takes back. All of
    that belongs to the stage, so none of it is left for a caller to
    remember. ``None`` — a tube has fewer than two measured levels, or the
    line is no load.

    ``surfaces`` forwards a pre-built :func:`build_pair_surfaces` pair.
    ``half_swing`` — of the signal the composite is read at: two different
    tubes come to stand by it (``near_ma`` — see :func:`_joint_composite`).
    """
    if surfaces is None:
        surfaces = build_pair_surfaces(points_a, points_b, ug2_filter)
    if surfaces is None:
        return None
    return _joint_composite(surfaces, load_line, ug1_bias, half_swing, near_ma)


def stage_composite(
    points_a: List[Dict],
    points_b: Optional[List[Dict]],
    load_line: PushPullLoadLine,
    *,
    ug1_bias: float,
    ug2_filter: Optional[float] = None,
    surfaces: Optional["PairSurfaces"] = None,
    as_measured: bool = False,
    half_swing: Optional[float] = None,
) -> List[Dict]:
    """Composite characteristic of the pair on ``load_line`` — THE
    place stage code gets a composite from: the points of
    :func:`composite_on_load`.

    ``as_measured`` — the composite of the measured curves alone, read
    at the supply voltage, grid levels as the drive
    (:func:`composite_characteristic`): the reference a caller shows next
    to numbers that came from a stage model, where the curves cannot
    carry the windings.
    """
    if as_measured:
        return composite_characteristic(
            points_a, points_b, ug1_bias=ug1_bias, ug2_filter=ug2_filter,
            ua_ref=load_line.ub)
    solved = composite_on_load(
        points_a, points_b, load_line, ug1_bias=ug1_bias, ug2_filter=ug2_filter,
        surfaces=surfaces, half_swing=half_swing)
    return solved.points if solved is not None else []


def _composite_half_swing(
    ug1_min: float, ug1_max: float, ug1_bias: float,
    half_swing: Optional[float],
) -> Tuple[float, bool]:
    """The half-swing the 5-point method reads a pair at, and whether a
    swing set beyond the composite was held to it: the widest symmetric
    swing the composite holds around the bias when none is set or the
    one set is wider."""
    return _swing_held(
        half_swing, min(abs(ug1_bias - ug1_min), abs(ug1_max - ug1_bias)))


# ... the two tubes at rest

class PairSurfaces(tuple):
    """The measured surfaces of the two tubes of a pair, (tube A, tube B) — one
    surface twice for a matched pair — and the rest points found on them.

    A rest point is set by the supply, the resistance of the winding,
    the cathode feedback and the bias; the load of the pair has no part
    in it. Whatever tries many loads at one bias (the grid of an
    optimizer) finds each rest point once: ``rest_points`` keeps them
    for as long as the surfaces live.
    """

    rest_points: Dict[Tuple, Tuple[float, float]]

    def __new__(cls, surface_a: MeasuredSurface,
                surface_b: MeasuredSurface) -> "PairSurfaces":
        pair = super().__new__(cls, (surface_a, surface_b))
        pair.rest_points = {}
        return pair


def build_pair_surfaces(
    points_a: List[Dict],
    points_b: Optional[List[Dict]] = None,
    ug2_filter: Optional[float] = None,
) -> Optional[PairSurfaces]:
    """Measured surfaces of both tubes of a pair — built once per
    dataset.

    They depend only on (points, ug2_filter): not on the supply voltage,
    the load or the bias, so one pair of them serves a whole optimizer
    run. A matched pair shares ONE surface. ``None`` when a tube has
    fewer than two measured levels. A level with a single reading is
    part of the surface: real scans leave their hot curves after the
    first point, and the pair needs those levels at its peaks.
    """
    def surface_of(points: List[Dict]) -> Optional[MeasuredSurface]:
        per_anode = load_per_anode(points)
        return MeasuredSurface.from_curves(
            group_curves_by_ug1(_of_the_load(points, per_anode), ug2_filter, min_points=1),
            of_a_triode=anode_curves_bend(points), load_per_anode=per_anode)

    surface_a = surface_of(points_a or [])
    if surface_a is None:
        return None
    if points_b is None:
        return PairSurfaces(surface_a, surface_a)
    surface_b = surface_of(points_b)
    return None if surface_b is None else PairSurfaces(surface_a, surface_b)


def _rest_point_of(
    surfaces: Union[PairSurfaces, Tuple[MeasuredSurface, MeasuredSurface]], tube: int,
    load_line: PushPullLoadLine, ug1_bias: float,
) -> Tuple[float, float]:
    """Rest point of tube ``tube`` (0 — A, 1 — B) of a pair
    (:func:`_surface_rest_point`), found once for everything it depends
    on when the pair has where to keep it."""
    kept = getattr(surfaces, "rest_points", None)
    if kept is None:
        return _surface_rest_point(surfaces[tube], load_line, ug1_bias)
    key = (tube, load_line.ub, load_line.ra_dc, load_line.feedback, ug1_bias)
    if key not in kept:
        kept[key] = _surface_rest_point(surfaces[tube], load_line, ug1_bias)
    return kept[key]


def _surface_rest_point(
    surface: MeasuredSurface, load_line: PushPullLoadLine, ug1_bias: float,
) -> Tuple[float, float]:
    """Rest point of one tube of a pair on its measured surface:
    ``(anode-to-cathode voltage, grid-to-cathode voltage)``.

    Without winding resistance the tube rests at the supply voltage with
    its grid at the bias. With it the anode sits lower by the DC drop,
    and a cathode winding puts its share of that drop between grid and
    cathode — the law a stage model follows.
    """
    ub, ra_dc, beta = load_line.ub, load_line.ra_dc, load_line.feedback
    if ra_dc < RA_DC_NEAR_ZERO_KOHM:
        return ub, ug1_bias

    def excess(ua: np.ndarray) -> np.ndarray:
        return surface.current(ua, ug1_bias + beta * (ua - ub)) - (ub - ua) / ra_dc

    # one pass over the voltages the curves bend at encloses the point
    at = np.concatenate((
        [0.0], surface.ua[(surface.ua > 0.0) & (surface.ua < ub)], [ub]))
    over = excess(at)
    if over[-1] <= 0.0:
        # no current at the supply voltage: nothing drops on the winding
        return ub, ug1_bias
    first = int(np.argmax(over > 0.0))
    met = root_between(
        lambda volts: float(excess(np.array([volts]))[0]),
        float(at[first - 1]), float(over[first - 1]), float(at[first]), float(over[first]),
        tolerance=_JOINT_COMPOSITE_REPORT_MA, width=BISECT_TOLERANCE_V, max_steps=BISECT_MAX_ITER)
    ua = float(at[first]) if met is None else met
    return ua, ug1_bias + beta * (ua - ub)


# ... and solved together

def _joint_composite(
    surfaces: PairSurfaces,
    load_line: PushPullLoadLine,
    ug1_bias: float,
    half_swing: Optional[float] = None,
    near_ma: Optional[float] = None,
) -> Optional[Composite]:
    """Composite characteristic of a pair on its load — both tubes
    solved TOGETHER on their measured surfaces; ``None`` — the line is no
    load, or no level of the two stands against the other.

    One unknown per measured grid level of tube A — the voltage ``v``
    across half the primary:

        Ia_A(Ua_rest - v, level) - Ia_B(Ua_rest + v, mirror) = v / R

    (of two different tubes, less the mean of that difference over a cycle of
    ``half_swing`` — the widest the curves hold where none is set: it goes
    through the winding without a voltage, :func:`_over_its_own_mean`.
    ``near_ma`` — where to look for it first; ``Composite.direct_ma`` — the
    one found)

    and, past the lowest level of A, per level of tube B: A is on its way
    to cut-off there, B carries the signal. The composite reaches as far
    either way as the tube that conducts was measured upwards; how far the
    other was measured down does not limit the pair (it is told:
    ``Composite.tails``).

    Each tube is read where its anode is, not at the supply voltage: the
    falling anode takes current off the working tube (its own internal
    resistance, the knee of a pentode), the rising one gives some to the
    idle tube. Read at a constant anode voltage the pair comes out with
    (1 + 2R/ri) times the current in class A — several times the power
    for triodes.

    The mirror is taken about the grid level each tube RESTS at, and the
    drive of a point is its level plus what a cathode winding takes back
    (``feedback * v``). With winding resistance the grid at rest sits
    below the bias by the cathode winding's share of the DC drop.

    Points carry the drive as ``"ug1"`` (the grid-to-cathode level
    alongside when a cathode winding makes them differ), the currents
    and anode voltages of both tubes, and how the solution stands to the
    measured anode voltages (:func:`_against_the_scan`).
    """
    if load_line.ra_per_tube <= 0:
        return None
    pair = _PairAtABias(surfaces, load_line, ug1_bias)
    solved = pair.solved(half_swing, near_ma)
    return None if solved.swing.size == 0 else pair.composite_of(solved)


class _PairAtABias:
    """A pair on its load at one bias: where its tubes rest, and the two solved
    together for a given difference of their mean currents. Each solution
    begins at the one before: the direct current moves it by volts, and its
    levels stay the same."""

    def __init__(self, surfaces: PairSurfaces, load_line: PushPullLoadLine,
                 ug1_bias: float) -> None:
        self.surface_a, self.surface_b = surfaces
        self.alike = self.surface_b is self.surface_a
        self.load = load_line.ra_per_tube
        self.feedback = load_line.feedback
        self.ug1_bias = ug1_bias
        # (anode, grid) of each at rest, V, and its load current there, mA
        self.rest_a = _rest_point_of(surfaces, 0, load_line, ug1_bias)
        self.rest_b = (self.rest_a if self.alike
                       else _rest_point_of(surfaces, 1, load_line, ug1_bias))
        self.rest_a_ma, self.rest_b_ma = (
            float(surface.current(np.array([ua]), np.array([grid]))[0])
            for surface, (ua, grid) in ((self.surface_a, self.rest_a),
                                        (self.surface_b, self.rest_b)))
        self.direct_ma = 0.0
        self._before_a: Optional[np.ndarray] = None
        self._before_b: Optional[np.ndarray] = None

    def solved(self, half_swing: Optional[float],
               near_ma: Optional[float]) -> "_PairOnLevels":
        """The pair under a signal of ``half_swing`` that lasts."""
        if self.alike:
            return self._solved_with(0.0)

        def left_on_the_winding(direct_ma: float) -> Tuple[float, "_PairOnLevels"]:
            pair = self._solved_with(direct_ma)
            return self._mean_voltage(pair, half_swing), pair

        return _over_its_own_mean(
            left_on_the_winding,
            self.rest_a_ma - self.rest_b_ma if near_ma is None else near_ma,
            self.load)

    def _solved_with(self, direct_ma: float) -> "_PairOnLevels":
        """The pair whose tube A takes so much more in the mean than B."""
        self.direct_ma = direct_ma
        on_a = _solve_on_the_levels(
            self.surface_a, self.surface_b, self.rest_a, self.rest_b, self.load,
            direct_ma, start=self._before_a)
        self._before_a = on_a.half_primary
        # Where A would have to stand below its lowest level, B stands on its
        # own levels: the same solve with the tubes in each other's place. The
        # half a pair needs measured is the one a tube conducts on. (Of a tube
        # measured down to its cut-off none is left for the other to stand on.)
        lowest = float(on_a.swing[0]) if on_a.swing.size else math.inf
        if self.alike:
            on_a = _PairOnLevels.joined(on_a, on_a.seen_from_the_other(), lowest)
        elif self.rest_b[1] - self.surface_b.levels[-1] < lowest - GRID_LEVEL_SPREAD_V:
            on_b = _solve_on_the_levels(
                self.surface_b, self.surface_a, self.rest_b, self.rest_a, self.load,
                -direct_ma, above=GRID_LEVEL_SPREAD_V - lowest, start=self._before_b)
            self._before_b = on_b.half_primary
            on_a = _PairOnLevels.joined(on_a, on_b.seen_from_the_other(), lowest)
        return on_a.without_what_is_held() if on_a.swing.size else on_a

    def _drives(self, pair: "_PairOnLevels") -> np.ndarray:
        """The drive of each point of a solution: the swing of the grid of tube
        A and what the cathode winding takes back."""
        return self.ug1_bias + pair.swing + self.feedback * pair.half_primary

    def _mean_voltage(self, pair: "_PairOnLevels",
                      half_swing: Optional[float]) -> float:
        """The direct voltage a cycle of ``half_swing`` leaves on half the
        primary, V."""
        if pair.swing.size == 0:
            return 0.0
        drives = self._drives(pair)
        order = np.argsort(drives)
        used, _cut = _composite_half_swing(
            float(drives[order[0]]), float(drives[order[-1]]), self.ug1_bias,
            half_swing)
        cycle = self.ug1_bias + used * _swing_wave(_CYCLE_SAMPLES)
        return float(np.mean(np.interp(
            cycle, drives[order], pair.half_primary[order])))

    def _tail(self, surface: MeasuredSurface, rest: Tuple[float, float],
              side: float, pair: "_PairOnLevels") -> Tail:
        """How far the drive goes before this tube comes below its lowest
        measured level (``side`` — which way it is driven there): a tube
        stands on that level at a swing of its own grid, and the drive is
        larger by what the cathode winding takes back."""
        ua, grid = rest
        edge = float(surface.levels[0]) - grid
        return Tail(
            -(edge + side * self.feedback * float(np.interp(
                side * edge, pair.swing, pair.half_primary))),
            float(surface.current_on_level(np.array([ua]), np.array([0]))[0]))

    def composite_of(self, pair: "_PairOnLevels") -> Composite:
        """The points of a solution by the drive, and the pair at rest."""
        drives = self._drives(pair)
        (ua_a, grid_a), (ua_b, grid_b) = self.rest_a, self.rest_b
        iq_ma = self.rest_a_ma / self.surface_a.load_per_anode
        rest_point = {"ug1": self.ug1_bias, "ua": float(ua_a), "ia": iq_ma}
        points: List[Dict] = [
            {"ug1": float(drives[k]),
             **{key: float(values[k]) for key, values in pair.points.items()}}
            for k in range(pair.swing.size)]
        if self.feedback:
            rest_point[KEY_GRID_CATHODE] = float(grid_a)
            for point, swing in zip(points, pair.swing):
                point[KEY_GRID_CATHODE] = float(grid_a + swing)
        points.sort(key=lambda p: p["ug1"])
        return Composite(
            points=points, rest_point=rest_point, iq_ma=iq_ma,
            iq_b_ma=(None if self.alike
                     else self.rest_b_ma / self.surface_b.load_per_anode),
            direct_ma=self.direct_ma,
            rest_outside_scan_v=max(
                0.0, self.surface_a.outside_scan_at(ua_a, grid_a),
                self.surface_b.outside_scan_at(ua_b, grid_b)),
            tails=(self._tail(self.surface_a, self.rest_a, 1.0, pair),
                   self._tail(self.surface_b, self.rest_b, -1.0, pair)))


# A point of a pair with one of its tubes read past the reach of its curve:
# the slope of the end is followed no farther, and the current is held.
_KEY_HELD = "held"
# What a point of a pair carries beside its drive.
_POINT_KEYS = (
    "ia_a", "ia_b", "ia_composite", "ua_a", "ua_b", "ugk_a", "ugk_b",
    "scan_above_v", "scan_above_slope", "scan_guessed_v", "scan_guessed_ma",
    "scan_below_v", "scan_below_ma", "on_level", _KEY_HELD)


class _PairOnLevels(NamedTuple):
    """A pair solved with one of its tubes on its measured levels.

    ``swing`` — how far the grid of tube A stands from its rest, ascending;
    ``half_primary`` — the voltage across half the primary (what the anode
    of A has dropped by); ``points`` — the rest of a point of the composite
    by its keys (``"on_level"`` — whether tube A stands on a measured level).
    """

    swing: np.ndarray
    half_primary: np.ndarray
    points: Dict[str, np.ndarray]

    def seen_from_the_other(self) -> "_PairOnLevels":
        """The same solutions with A for B."""
        turned = {"ia_a": self.points["ia_b"], "ia_b": self.points["ia_a"],
                  "ua_a": self.points["ua_b"], "ua_b": self.points["ua_a"],
                  "ugk_a": self.points["ugk_b"], "ugk_b": self.points["ugk_a"],
                  "ia_composite": -self.points["ia_composite"],
                  "on_level": np.zeros(self.swing.size)}
        points = {**self.points, **turned}
        return _PairOnLevels(
            -self.swing[::-1], -self.half_primary[::-1],
            {key: values[::-1] for key, values in points.items()})

    def without_what_is_held(self) -> "_PairOnLevels":
        """... without the levels read past the reach of their curves that
        stand between two that are not: the pair is read between those. A
        curve recorded while its grid drifted is a dozen levels of a reading
        each, and among whole curves they made a hole in the characteristic.
        Past the last whole curve there is nothing else to read, and the
        figures say so (:func:`_against_the_scan`) — as long as the
        level gives no less current than the one before it, as a tube does with
        its grid higher. One that gives less was held at a reading far below
        where the anode stands: no current of the tube there. (With a cathode
        winding, whose drive follows the anode, such levels came to stand
        among the whole curves again.)"""
        whole = self.points[_KEY_HELD] == 0.0
        read = np.flatnonzero(whole)
        if not read.size:
            return self
        at, current = np.arange(self.swing.size), self.points["ia_composite"]
        up_to_here = np.maximum.accumulate(current)
        from_here_on = np.minimum.accumulate(current[::-1])[::-1]
        # (an anode that has bottomed gives the same again)
        above = (at > read[-1]) & (current > up_to_here - _JOINT_COMPOSITE_REPORT_MA)
        below = (at < read[0]) & (current < from_here_on + _JOINT_COMPOSITE_REPORT_MA)
        kept = whole | above | below
        return _PairOnLevels(
            self.swing[kept], self.half_primary[kept],
            {key: values[kept] for key, values in self.points.items()})

    @staticmethod
    def joined(first: "_PairOnLevels", below: "_PairOnLevels",
               lowest: float) -> "_PairOnLevels":
        """``first`` with the solutions of ``below`` that lie under
        ``lowest`` — farther than two readings of one grid level spread."""
        under = below.swing < lowest - GRID_LEVEL_SPREAD_V
        return _PairOnLevels(
            np.concatenate((below.swing[under], first.swing)),
            np.concatenate((below.half_primary[under], first.half_primary)),
            {key: np.concatenate((below.points[key][under], values))
             for key, values in first.points.items()})


def _solve_on_the_levels(
    surface_a: MeasuredSurface, surface_b: MeasuredSurface,
    rest_a: Tuple[float, float], rest_b: Tuple[float, float], load: float,
    direct_ma: float = 0.0, *, above: float = -math.inf,
    start: Optional[np.ndarray] = None,
) -> _PairOnLevels:
    """The pair with tube A on each of its measured levels and tube B at the
    mirror of it; ``rest_*`` — (anode, grid) of each at rest, ``direct_ma`` —
    by how much the mean load current of A is above that of B. ``above`` —
    only the levels so far from the rest of A and farther; ``start`` — the
    voltages of an earlier solution on the same levels, to begin at."""
    (ua_qa, grid_qa), (ua_qb, grid_qb) = rest_a, rest_b
    index = np.arange(surface_a.levels.size)
    swing = surface_a.levels - grid_qa          # grid-to-cathode, tube A
    mirror = grid_qb - swing                    # tube B, in antiphase
    # Tube A is taken up to its highest measured level and no further.
    # The same holds for tube B: a point where B would stand above ITS
    # highest level has no measured current for it, and reading the
    # highest curve there instead bends the negative end of the
    # characteristic.
    measured = (mirror <= surface_b.levels[-1] + EDGE_TOL_ABS) & (swing > above)
    index, swing, mirror = index[measured], swing[measured], mirror[measured]
    if index.size == 0:
        nothing = np.empty(0)
        return _PairOnLevels(nothing, nothing, dict.fromkeys(_POINT_KEYS, nothing))
    solved = _pp_joint_solve_vec(
        surface_a.current_on_level, surface_b.current,
        index, mirror, ua_qa, ua_qb, load,
        _JOINT_COMPOSITE_MAX_ITER, _JOINT_COMPOSITE_TOLERANCE_MA, direct_ma, start)
    ia_a, ia_b, ua_a, ua_b = solved[:4]
    half_primary = ua_qa - ua_a
    # What goes through the load: the difference of the two currents (of what
    # it has over its mean), but at a level whose current it cannot carry. That
    # bottoms an anode at zero volts,
    # and the supply drives no more through the load whatever the curve was
    # held at (a pair of EL84 "gave" 37 W where the supply leaves room for 7).
    # There is no balance to find there, and that is not a failed solve.
    # Anything else left unbalanced is.
    composite = half_primary / load
    unbalanced = np.abs(ia_a - ia_b - direct_ma - composite)
    unsolved = ((unbalanced > _JOINT_COMPOSITE_REPORT_MA)
                & (ua_a > _BOTTOMED_ANODE_V) & (ua_b > _BOTTOMED_ANODE_V))
    if unsolved.any():
        log.warning(
            "push-pull on measured curves: %d of %d levels not solved "
            "(worst residual %.2e mA)", int(unsolved.sum()), index.size,
            float(unbalanced[unsolved].max()))
    points = {
        # (each tube is spoken of by the current of its anode)
        "ia_a": ia_a / surface_a.load_per_anode, "ia_b": ia_b / surface_b.load_per_anode,
        "ia_composite": composite, "ua_a": ua_a, "ua_b": ua_b,
        "ugk_a": surface_a.levels[index], "ugk_b": mirror,
        **_against_the_scan(surface_a, surface_b, index, mirror, ua_a, ua_b, ia_a, ia_b),
        "on_level": np.ones(index.size)}
    return _PairOnLevels(swing, half_primary, {key: points[key] for key in _POINT_KEYS})


def _against_the_scan(
    surface_a: MeasuredSurface, surface_b: MeasuredSurface, index: np.ndarray,
    mirror: np.ndarray, ua_a: np.ndarray, ua_b: np.ndarray, ia_a: np.ndarray,
    ia_b: np.ndarray,
) -> Dict[str, np.ndarray]:
    """How the anodes of a solved pair stand to the scans of the curves they are
    read off (:class:`MeasuredSurface`): tube A on its levels ``index``, tube B
    at the grid voltages ``mirror``.

    Above the scan: ``"scan_above_v"`` — volts the higher anode lies past the
    last measured voltage of its curve, ``"scan_above_slope"`` — mA per volt the
    continuation of that curve adds; ``"scan_guessed_v"``, ``"scan_guessed_ma"``
    — volts past what the next curve tells, and what a slope alone adds there.
    Below it: ``"scan_below_v"`` — volts the lower anode lies under the first
    measured voltage of its curve, ``"scan_below_ma"`` — the current of that
    tube, all of which is then a continuation (a pentode has its knee there,
    and nothing measured says where). The volts are NEGATIVE while the anode is
    still inside the scan, the margin left: they are interpolated to the ends of
    a swing, and a clipped value would show volts where there are none.
    ``_KEY_HELD`` — 1 where a tube is read past the reach of its curve.
    """
    from_b, to_b = surface_b.scan_span_at(mirror)
    from_a, to_a = surface_a.scanned_from[index], surface_a.scanned_to[index]
    above_a, above_b = ua_a - to_a, ua_b - to_b
    below_a, below_b = from_a - ua_a, from_b - ua_b
    # what each volt above the scan adds to what the curve ended with
    adds_a = (ia_a - surface_a.current_on_level(to_a, index)) / np.maximum(above_a, EPS)
    adds_b = (ia_b - surface_b.current(to_b, mirror)) / np.maximum(above_b, EPS)
    above_v = np.maximum(above_a, above_b)
    # Where nothing of a tube's current is measurement: below the first
    # reading of its curve, and above the last one farther than anything
    # says how it goes on.
    held_a, held_b = ua_a - surface_a.told_to(index), ua_b - surface_b.told_to_at(mirror)
    lost_a, lost_b = np.maximum(below_a, held_a), np.maximum(below_b, held_b)
    # ... and what of the rest no reading of any curve tells: a slope does
    known_a, known_b = surface_a.taken_to[index], surface_b.taken_to_at(mirror)
    return {
        "scan_above_v": above_v,
        "scan_above_slope": np.where(
            above_v > 0.0, np.where(above_a >= above_b, adds_a, adds_b), 0.0),
        "scan_guessed_v": np.maximum(ua_a - known_a, ua_b - known_b),
        "scan_guessed_ma": np.maximum(
            ia_a - surface_a.current_on_level(np.minimum(ua_a, known_a), index),
            ia_b - surface_b.current(np.minimum(ua_b, known_b), mirror)),
        "scan_below_v": np.maximum(lost_a, lost_b),
        "scan_below_ma": np.where(lost_a >= lost_b, ia_a, ia_b),
        _KEY_HELD: 1.0 * (np.maximum(
            np.maximum(held_a, below_a - (to_a - from_a)),
            np.maximum(held_b, below_b - np.maximum(to_b - from_b, 0.0))) > 0.0),
    }


# ─── The curves as measured ──────────────────────────────────────────────

def composite_characteristic(
    points_a: List[Dict],
    points_b: Optional[List[Dict]] = None,
    ug1_bias: float = -10.0,
    ug2_filter: Optional[float] = None,
    ua_ref: Optional[float] = None,
) -> List[Dict]:
    """Build push-pull composite transfer characteristic AS MEASURED:
    every current read at one anode voltage (``ua_ref``).

    For Class AB: Ia_composite(Ug1) = Ia_A(Ug1) - Ia_B(2*bias - Ug1)
    The mirror is around the bias point, not around 0V.

    This is the picture of the measured curves, not the pair on a load:
    under signal the anodes leave ``ua_ref`` and the currents with them.
    Stage code takes the pair from :func:`stage_composite`.

    If points_b is None, assumes matched pair (Ia_B = Ia_A).
    In a perfectly matched pair, HD2 is completely cancelled because
    the composite function is odd-symmetric around the bias point.
    """
    ug1_a, ia_a = _build_transfer_curve(points_a, ug2_filter, ua_ref=ua_ref)
    ug1_b, ia_b = ((ug1_a, ia_a) if points_b is None else
                   _build_transfer_curve(points_b, ug2_filter, ua_ref=ua_ref))
    if len(ug1_a) < 2 or len(ug1_b) < 2:
        return []

    # Points mirrored beyond the most negative measured level of tube B decay
    # to its cut-off: held at the current of that level, B would carry it
    # across the whole opposite half of the swing.
    mirrored = _interp_transfer_cutoff(2.0 * ug1_bias - ug1_a, ug1_b, ia_b)
    result: List[Dict] = [
        {"ug1": float(ug1), "ia_a": float(own), "ia_b": float(other),
         "ia_composite": float(own - other)}
        for ug1, own, other in zip(ug1_a, ia_a, mirrored)
    ]
    result.sort(key=lambda p: p["ug1"])
    return result


def _build_transfer_curve(
    points: List[Dict],
    ug2_filter: Optional[float] = None,
    ua_ref: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the Ia(Ug1) transfer curve.

    ``ua_ref`` given (the PP supply voltage — the per-tube DC operating
    plate voltage): Ia is INTERPOLATED at Ua=ua_ref per Ug1 curve — the
    standard transfer-characteristic quick method. ``np.interp`` clamps
    outside the measured Ua span (pentode-plateau assumption).

    Without it a level is the mean over its whole Ua sweep: that of a pentode
    plateau, and badly biased for a triode (a 12AU7 rests at 0.41 of its
    current). Whoever knows a load line gives its supply voltage.
    """
    ug1_pts: Dict[float, List[Tuple[float, float]]] = {}
    for p in _apply_ug2_filter(points, ug2_filter, "_build_transfer_curve"):
        ug1 = round(p.get("ug1", 0.0), UG1_ROUND)
        ug1_pts.setdefault(ug1, []).append((p.get("ua", 0.0), p["ia"]))

    if not ug1_pts:
        return np.array([]), np.array([])

    ug1_sorted = sorted(ug1_pts.keys())
    ia_vals: List[float] = []
    for u in ug1_sorted:
        pts = ug1_pts[u]
        if ua_ref is None or len(pts) < 2:
            # (a curve of a single point has nothing to interpolate)
            ia_vals.append(float(np.mean([ia for _, ia in pts])))
            continue
        pts_sorted = sorted(pts)
        ua_c = np.array([ua for ua, _ in pts_sorted])
        ia_c = np.array([ia for _, ia in pts_sorted])
        ia_vals.append(float(np.interp(ua_ref, ua_c, ia_c)))
    return np.array(ug1_sorted), np.array(ia_vals)


def _interp_transfer_cutoff(
    targets: np.ndarray, ug1_arr: np.ndarray, ia_arr: np.ndarray,
) -> np.ndarray:
    """Interpolate Ia(Ug1) with cutoff-side extrapolation.

    Inside the measured range — plain ``np.interp``. BELOW the most
    negative measured Ug1 the tube is driven toward cutoff: extrapolate
    with the space-charge 3/2 law ``Ia = k·(Ug1 − Vc)^1.5`` (k, Vc fitted
    from the two edge points). The current of the edge held on is a phantom
    constant across the whole opposite half-swing of the PP composite, and a
    linear tail misses the convex approach to cutoff (against the truth of a
    Koren EL84: held 10.6, linear 0.47, 3/2 0.22 mA of mean error). ABOVE the
    most positive measured Ug1 the current is held: it keeps rising and grid
    current sets in, so upward extrapolation is speculative. Degenerate data
    degrades safely: Ia==0 at the edge → 0 beyond it; non-increasing edge
    segment (noise) → held at the edge.
    """
    ia = np.interp(targets, ug1_arr, ia_arr)
    if len(ug1_arr) >= 2:
        below = targets < ug1_arr[0]
        if np.any(below):
            u0 = float(ug1_arr[0])
            u1 = float(ug1_arr[1])
            i0 = float(ia_arr[0])
            i1 = float(ia_arr[1])
            if i0 <= 0.0:
                ia[below] = 0.0
            elif u1 <= u0 or i1 <= i0:
                ia[below] = i0
            else:
                r = (i0 / i1) ** (2.0 / 3.0)
                vc = (u0 - r * u1) / (1.0 - r)
                k = i0 / (u0 - vc) ** 1.5
                dv = np.maximum(targets[below] - vc, 0.0)
                ia[below] = k * dv ** 1.5
    return ia


def fold_pp_composite(
    composite: List[Dict], ug1_bias: float,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Fold the composite characteristic into the positive-Ia quadrant.

    Display helper for the Transfer tab (its Y axis starts at 0, so the
    negative half of the composite would be invisible). Returns
    ``(direct, mirrored)``:

    * ``direct`` — points with ``ia_composite >= 0`` as-is;
    * ``mirrored`` — points with ``ia_composite < 0`` reflected around
      the bias (``ug1 → 2·bias − ug1``) AND sign-flipped
      (``ia → −ia``).

    For a perfectly matched pair the composite is odd-symmetric around
    the bias, so the two branches coincide — any visible gap between
    them is the even-harmonic residue (pair imbalance). Both branches
    are sorted by ug1.
    """
    direct = [(p["ug1"], p["ia_composite"]) for p in composite
              if p["ia_composite"] >= 0.0]
    mirrored = [(2.0 * ug1_bias - p["ug1"], -p["ia_composite"])
                for p in composite if p["ia_composite"] < 0.0]
    direct.sort()
    mirrored.sort()
    return direct, mirrored
