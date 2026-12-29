"""The slopes of measured curves at a point, read off all the curves around it
together.

The slope of the one curve nearest to a point, by the readings nearest to it,
moves with where those happen to stand: the anode of a scan is read to a whole
volt, its current with a noise, and a reading that came into the window or fell
out of it was several per cent of R. Here a reading counts by how near it stands
to the point (``_nearness``), so that none comes in with a step, and the curves
are taken for what they are, those of one tube:

- the current of a tube without a screen on a supply of its own goes by one
  voltage, that of the grid and a share of that of the anode, and by about its
  power three halves (:func:`by_one_law`);
- the curves of a pentode are of about one shape along the anode, each as high as
  its grid lets it, and they drift: a scan enters a curve at the voltage of the
  screen, goes up from there and then down, and the tube warms up meanwhile
  (:func:`by_one_shape`).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from lm19.analysis import noise_of_a_current
from lm19.constants import EPS, SPACE_CHARGE_EXPONENT
from lm19.protocol import UA_RESOLUTION_V, UG1_RESOLUTION_V

# ── module local constants ──
# The readings that are taken: so far along the anode, V - and of a pentode no
# more than so much of its voltage, or the knee is among them -, or as far as the
# fourth nearest of a curve stands, with room; along the grid as far as the third
# nearest level does (the fifth for the shape, which has less to go by).
_ALONG_THE_ANODE_V, _SHARE_OF_THE_ANODE = 100.0, 0.4
_READINGS_OF_A_CURVE = 4
_LEVELS_OF_THE_LAW, _LEVELS_OF_THE_SHAPE = 3, 5
_ROOM = 1.5
# ... and for the law by the volts its current stands for (I/S), over which a tube
# bends, and not over the step of its scan: no less than this part of them along
# the grid, and no more than so many of them along the anode - near the cut-off a
# hundred volts of that are all of its curve.
_PART_OF_I_BY_S, _TIMES_I_BY_S = 0.8, 2.0
# Curves of fewer readings than these, every one, show no way along the anode; and
# those of a pentode no shape with fewer than ``_READINGS_OF_A_CURVE``.
_FEWEST_OF_A_CURVE = 3
# A reading of less than this, mA, tells nothing of either.
_LEAST_MA = 0.1
# The current to the power of two thirds is a straight line of the voltage, but for
# what a tube has of its own: it is taken for a cubic, a parabola where the
# readings are few, and nothing where they are fewer.
_FOR_A_CUBIC, _FOR_A_PARABOLA = 8, 6
# mu is guessed between these. It is one number only nearly: about so much of
# itself it changes over the volts its current stands for, of the grid or of the
# anode. (Held to one, it was that of the middle of the readings, and moved with
# how far they were taken.)
_MU_FROM, _MU_TO = 1.5, 200.0
_MU_CHANGES = 0.2
# About how much the shape of a pentode bends above its knee, a share of its
# current by the square of a volt; how its slope changes from level to level, a
# share by a volt of the anode and one of the grid; and the drift of the current
# from one reading of a curve to the next, a share of it. (The upper half of a
# curve of an EL84 begins 1.6 % below the end of the lower one, on the very point
# the slope is asked at: without the drift its R came out at 53 kOhm for 30.)
_SHAPE_BENDS, _SLOPE_BY_A_LEVEL, _DRIFTS = 3e-6, 3e-5, 2e-3
# How far a voltage stands from what was read of it: half of what the tester
# tells apart, V.
_ANODE_OFF_V, _GRID_OFF_V = UA_RESOLUTION_V / 2.0, UG1_RESOLUTION_V / 2.0
# A point is held by readings on both sides of it: on either with this part of
# their spread, at the least.
_BESIDE = 0.1
# A reading so many times farther off the curves than half of them, and than the
# tester errs, is none of them: an arc in the tube, a slip on the wire.
_ODD = 6.0
# The law and the shape are looked for twice: once more without the readings that
# were odd, and the law by what the first one says of the tube. The steps to the
# best law, the shortest of them, and when it is the best.
_PASSES = 2
_STEPS, _SHORTEST_STEP, _SETTLED = 15, 0.02, 1e-6

Curves = Mapping[float, Sequence[Mapping]]


class SlopesOfTheCurves(NamedTuple):
    """At a point, mA/V: across the grid levels (``None`` - a shape does not tell)
    and along the anode."""

    across: Optional[float]
    along: float
    # the readings stand on both sides of it: the slopes are not carried to it
    # from one
    held: bool
    # how many times its own noise the readings of the tester stand off the curves
    # they are taken for
    off_by: float


def _nearness(apart: np.ndarray, reach: float) -> np.ndarray:
    """How much readings so far from a point count: one that stands at it in
    full, one at the end of the reach not at all, those between smoothly."""
    return np.clip(1.0 - np.abs(apart / reach) ** 3, 0.0, None) ** 3


def _with_room(apart: np.ndarray, nearest: int) -> float:
    """How far the so many nearest of them stand, and room."""
    return _ROOM * float(np.sort(np.abs(apart))[min(nearest, len(apart)) - 1])


def _along_the_anode(apart: np.ndarray, of: np.ndarray, far: float = _ALONG_THE_ANODE_V) -> float:
    """How far the readings are taken: so ``far``, or more in a sparse scan, by the
    curve (``of`` - which a reading is of) that has the most of them about the
    point."""
    whole = [one for one in (apart[of == curve] for curve in np.unique(of)) if len(one) >= _READINGS_OF_A_CURVE]
    return max(far, min((_with_room(one, _READINGS_OF_A_CURVE) for one in whole),
                        default=_ROOM * float(np.abs(apart).max())))


def _held(volts: np.ndarray) -> bool:
    beside = _BESIDE * float(np.ptp(volts))
    return bool(volts.min() < -beside and beside < volts.max())


def _errors_of(ia: np.ndarray, per_volt_of_the_anode: float) -> np.ndarray:
    """What the tester errs by, mA, in every one of the currents: its noise, and
    what the voltage of the anode off its place makes of it."""
    return np.hypot([noise_of_a_current(one) for one in ia], per_volt_of_the_anode * _ANODE_OFF_V)


def _of_the_curves(residuals: np.ndarray, errors: np.ndarray, least: int) -> np.ndarray:
    """Which of the readings are of the curves, by how far off them they are."""
    off = np.abs(residuals - np.median(residuals))
    stay = off <= _ODD * np.maximum(np.median(off), errors)
    return stay if int(stay.sum()) >= least else np.ones(len(off), dtype=bool)


def _off_by(residuals: np.ndarray, errors: np.ndarray, counts: np.ndarray) -> float:
    """How many times what the tester errs by the readings are off the curves."""
    return float(np.sqrt(np.sum((residuals / errors * counts) ** 2) / np.sum(counts ** 2)))


def _solved(columns: np.ndarray, values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(columns * counts[:, None], values * counts, rcond=None)[0]


def read_once_more(curves: Curves, noise: np.random.Generator, times: float = 1.0) -> Dict[float, List[Dict]]:
    """The curves as the tester might have read them another time: with its noise
    - so many ``times`` of it - in every current, and every voltage off by so much
    as it does not see."""
    again: Dict[float, List[Dict]] = {}
    for level, curve in curves.items():
        off = times * noise.standard_normal((2, len(curve)))
        again[level + _GRID_OFF_V * noise.standard_normal()] = [
            {**p, "ua": p["ua"] + _ANODE_OFF_V * of_ua, "ia": max(0.0, p["ia"] + noise_of_a_current(p["ia"]) * of_ia)}
            for p, of_ua, of_ia in zip(curve, *off.tolist())]
    return again


def scan_read_once_more(points: Sequence[Mapping], noise: np.random.Generator) -> List[Dict]:
    """The same of all the points of a scan, gathered at the levels of its grid."""
    curves: Dict[float, List[Mapping]] = {}
    for p in points:
        curves.setdefault(p["ug1"], []).append(p)
    return [{**p, "ug1": level} for level, curve in read_once_more(curves, noise).items() for p in curve]


# ─── A tube without a screen on a supply of its own ──────────────────────

class _Law:
    """``y``, of the current, as a polynomial of one voltage, V = X + q U + e U^2 +
    g U X. X and U are the volts of the grid and of the anode from the point, as
    shares of how far the readings are taken; q is the share of the anode in V,
    1/mu, and e and g how that changes along either: by about ``off``, unless
    the readings say otherwise."""

    def __init__(self, x: np.ndarray, u: np.ndarray, y: np.ndarray, counts: np.ndarray, degree: int,
                 share: float, off: Tuple[float, float], noise: float) -> None:
        self._x, self._y, self._counts, self._degree = x, y, counts, degree
        self._holds = np.array([0.0, noise / off[0], noise / off[1]])
        self._ways = np.stack([u, u ** 2, u * x], axis=1)       # (what V changes by, with each)
        self.shares = np.array([share, 0.0, 0.0])
        self._take(self.shares)

    def _take(self, shares: np.ndarray) -> None:
        volts = self._x + self._ways @ shares
        self._powers = np.vander(volts, self._degree + 1, increasing=True)
        self.shares, self.volts = shares, volts
        self.found = _solved(self._powers, self._y, self._counts)
        self.residuals = self._y - self._powers @ self.found
        self.cost = float(np.sum((self.residuals * self._counts) ** 2) + np.sum((self._holds * shares) ** 2))

    def improve(self) -> None:
        """By the steps of Gauss and Newton, each as long as it helps."""
        for _ in range(_STEPS):
            slope = self._powers[:, :-1] @ (self.found[1:] * np.arange(1, self._degree + 1))
            columns = np.hstack([self._powers, slope[:, None] * self._ways]) * self._counts[:, None]
            held = np.hstack([np.zeros((3, self._degree + 1)), np.diag(self._holds)])
            step = np.linalg.lstsq(np.vstack([columns, held]),
                                   np.concatenate([self.residuals * self._counts, -self._holds * self.shares]),
                                   rcond=None)[0][-3:]
            before, shares, length = self.cost, self.shares, 1.0
            while length > _SHORTEST_STEP:
                self._take(shares + length * step)
                if self.cost < before and self.shares[0] > 0.0:
                    break
                length /= 2.0
            else:
                self._take(shares)
                return
            if before - self.cost < _SETTLED * before:
                return


def _reach_of_the_law(of_grid: np.ndarray, of_anode: np.ndarray, volts: float, mu: float) -> Tuple[float, float]:
    """How far from the point the readings are taken for the law, along the grid
    and along the anode, V, by the volts its current stands for there and its mu:
    with readings enough for a cubic, where the scan has them."""
    levels = np.unique(of_grid)
    for nearest in range(min(_LEVELS_OF_THE_LAW, len(levels)), len(levels) + 1):
        along_grid = max(_with_room(levels, nearest), _PART_OF_I_BY_S * volts)
        beside = of_anode[np.abs(of_grid) < along_grid]
        if len(beside) >= _FOR_A_CUBIC:
            break
    return along_grid, min(_along_the_anode(of_anode, of_grid),
                           max(_with_room(beside, _FOR_A_CUBIC), _TIMES_I_BY_S * volts * mu))


def by_one_law(curves: Curves, ua: float, grid: float) -> Optional[SlopesOfTheCurves]:
    """The slopes at a point of a triode, or of a pentode with its screen on its
    anode: a reading at a higher anode voltage tells of the same as one at a less
    negative grid, so that a scan that ends at the point in one of them goes on
    in the other. ``None`` - there are too few readings around it, or they are of
    no such tube: their current falls with a voltage that rises."""
    rows = np.array([(level - grid, float(p["ua"]) - ua, float(p["ia"]))
                     for level, curve in curves.items() for p in curve if p["ia"] >= _LEAST_MA])
    if len(rows) < _FOR_A_PARABOLA or max(map(len, curves.values())) < _FEWEST_OF_A_CURVE:
        return None
    of_grid, of_anode, ia = rows.T
    if min(np.ptp(of_grid), np.ptp(of_anode)) < EPS:
        return None
    # (a plane first: how much it draws there, and how steep it is)
    near = (_nearness(of_grid, _with_room(np.unique(of_grid), _LEVELS_OF_THE_LAW))
            * _nearness(of_anode, _along_the_anode(of_anode, of_grid)))
    plane = _solved(np.stack([np.ones(len(ia)), of_grid, of_anode], axis=1), ia, np.sqrt(near))
    stay = np.ones(len(ia), dtype=bool)
    for _ in range(_PASSES):
        if min(plane) <= 0.0:
            return None
        volts, mu = plane[0] / plane[1], min(max(plane[1] / plane[2], _MU_FROM), _MU_TO)
        wide, h = _reach_of_the_law(of_grid, of_anode, volts, mu)
        counts = np.sqrt(_nearness(of_grid, wide) * _nearness(of_anode, h)) * stay
        taken = counts > 0.0
        if int(taken.sum()) < _FOR_A_PARABOLA:
            return None
        share = h / wide / mu
        errors = _errors_of(ia[taken], plane[2])
        y = ia[taken] ** (1.0 / SPACE_CHARGE_EXPONENT)
        per_y = SPACE_CHARGE_EXPONENT * np.sqrt(y)          # (mA)
        law = _Law(of_grid[taken] / wide, of_anode[taken] / h, y, counts[taken] * per_y,
                   3 if int(taken.sum()) >= _FOR_A_CUBIC else 2, share,
                   (_MU_CHANGES * share * h / (volts * mu) / 2.0, _MU_CHANGES * share * wide / volts),
                   float(np.median(errors)))
        law.improve()
        residuals = law.residuals * per_y
        stay[taken] = _of_the_curves(residuals, errors, _FOR_A_PARABOLA)
        there = max(float(law.found[0]), 0.0)
        steep = SPACE_CHARGE_EXPONENT * there ** 0.5 * law.found[1]
        plane = np.array([there ** SPACE_CHARGE_EXPONENT, steep / wide, steep * law.shares[0] / h])
    if min(plane) <= 0.0:
        return None
    return SlopesOfTheCurves(float(plane[1]), float(plane[2]), _held(law.volts),
                             _off_by(residuals, errors, counts[taken]))


# ─── A tube with one ─────────────────────────────────────────────────────

def _as_taken(curve: Sequence[Dict]) -> List[Dict]:
    """The readings of a curve of a pentode the way a scan takes them, whatever
    order they are kept in: from the voltage of the screen up, and then from
    there down. (A run with the refinement on hands its points over sorted by the
    anode voltage. What the refinement added was read after the way down, and a
    tube that has cooled there tells nothing of its warming: such a reading goes
    with its neighbours.)"""
    if any(p.get("ug2") is None for p in curve):
        return list(curve)
    along = sorted(curve, key=lambda p: float(p["ua"]))
    entered = min(range(len(along)), key=lambda at: abs(float(along[at]["ua"]) - float(along[at]["ug2"])))
    return [*along[entered:], *reversed(along[:entered])]


def by_one_shape(curves: Curves, currents: Mapping[float, float], ua: float,
                 grid: float) -> Optional[SlopesOfTheCurves]:
    """The slope along the anode at a point of a pentode: that of one shape for
    the curves of all the levels around it, each a share of its current there
    (``currents``, by the level), in the order they were read (``_as_taken``).
    The bend of one curve, and most of its slope, is lost in the noise of its readings; that of
    all of them is not."""
    levels = np.array(sorted(level for level, current in currents.items() if current > _LEAST_MA))
    if not len(levels):
        return None
    near = _nearness(levels - grid, _with_room(levels - grid, _LEVELS_OF_THE_SHAPE) or 1.0)
    levels, near = levels[near > 0.0], near[near > 0.0]
    there = np.array([currents[level] for level in levels])
    rows = [(k, turn, float(p["ua"]) - ua, float(p["ia"]))
            for k, level in enumerate(levels) for turn, p in enumerate(_as_taken(curves[level]))]
    of, turn, apart, ia = np.array(rows).T
    of = of.astype(int)
    if max(np.bincount(of)) < _READINGS_OF_A_CURVE:
        return None
    counts = np.sqrt(near[of] * _nearness(apart, _along_the_anode(
        apart, of, min(_ALONG_THE_ANODE_V, _SHARE_OF_THE_ANODE * ua))))
    errors = _errors_of(ia, 0.0)
    held = float(errors.max()) / np.array([_SHAPE_BENDS, _SLOPE_BY_A_LEVEL, _DRIFTS])
    # (a height for every level and the slope are told by the readings alone)
    columns = np.hstack([(of[:, None] == np.arange(len(levels))).astype(float), np.stack(
        [apart, apart ** 2, apart * (levels - grid)[of], turn], axis=1)])
    holds = np.hstack([np.zeros((len(held), len(levels) + 1)), np.diag(held)])
    taken = counts > 0.0
    for _ in range(_PASSES):
        if np.ptp(apart[taken]) < EPS:
            return None
        found = _solved(np.vstack([(columns * there[of][:, None])[taken], holds]),
                        np.append(ia[taken], np.zeros(len(held))), np.append(counts[taken], np.ones(len(held))))
        residuals = ia[taken] - (columns[taken] @ found) * there[of][taken]
        off_by = _off_by(residuals, errors[taken], counts[taken])
        stay = _of_the_curves(residuals, errors[taken], _READINGS_OF_A_CURVE)
        if stay.all():
            break
        taken[np.flatnonzero(taken)[~stay]] = False
    slope = float(found[len(levels)] * np.interp(grid, levels, there))
    return SlopesOfTheCurves(None, slope, _held(apart[counts > 0.0]), off_by)
