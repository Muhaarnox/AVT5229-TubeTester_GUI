"""A tube as it was measured: the surface Ia(Ua, Ug1).

The curves of one tube — one per grid level — put on a common
anode-voltage grid, so that currents at many (anode voltage, grid level)
pairs are read in one vectorized pass. This is what a circuit equation
solved on measured data needs: under signal the anode leaves the supply
voltage, and the tube has to be read where its anode actually is.

Pure numpy; no Qt, no tube model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from lm19.amplifier.constants import BIAS_MATCH_TOLERANCE_V
from lm19.constants import SPACE_CHARGE_EXPONENT

# ── module local constants ──
# The end of a curve, that its continuation beyond the scan is fitted to: so
# many of its nodes, enough to average the reading noise of neighbours and
# few enough to follow the slope the curve ends with - and all of those within
# so many volts of the last. (A curve comes to the limit of its power by short
# steps: four nodes a volt or two apart, each read to a whole volt, have no
# slope of their own.)
END_NODES = 4
END_SPAN_V = 30.0
MIN_LEVELS = 2
# A scan interrupted and resumed leaves one curve in two pieces whose
# readings of the grid voltage differ in the last digit kept. Pieces
# this close whose anode voltages do not overlap are one curve.
FRAGMENT_LEVEL_V = 0.11
# Two curves are laid over each other by currents of at least this, mA: ten
# counts of a reading. Below it a count is a good part of the way between
# them.
LAID_OVER_FROM_MA = 0.1
# ... and how steeply the one rises against the other is read at currents of at
# least this, mA, and believed so far: the two are nearly one curve.
RISE_READ_FROM_MA = 0.5
RISE_AGAINST_THE_NEXT = (0.7, 1.3)

# One measured curve: (grid level, anode voltages ascending, currents).
Curve = Tuple[float, np.ndarray, np.ndarray]


def _last(ua: np.ndarray) -> slice:
    """The nodes of the upper end of a curve."""
    return slice(-max(END_NODES, int(np.count_nonzero(ua >= ua[-1] - END_SPAN_V))), None)


def _first(ua: np.ndarray) -> slice:
    """... and of the lower one."""
    return slice(max(END_NODES, int(np.count_nonzero(ua <= ua[0] + END_SPAN_V))))


def _end_slope(ua: np.ndarray, ia: np.ndarray) -> float:
    """Slope (mA/V) a curve has at an end of its scan, never negative: a
    falling end is reading noise or a tetrode kink, not something to
    continue. No slope from a single reading."""
    if len(ua) < 2 or ua[-1] <= ua[0]:
        return 0.0
    # (least squares written out: a sweep asks for thousands of them)
    off = ua - ua.mean()
    return max(0.0, float(off @ ia / (off @ off)))


def _join_fragments(curves: List[Curve]) -> List[Curve]:
    """Join the pieces of one curve (see ``FRAGMENT_LEVEL_V``); the
    joined curve stands at the mean of their levels. ``curves`` are
    sorted by level."""
    joined: List[Curve] = []
    for level, ua, ia in curves:
        if joined:
            last_level, last_ua, last_ia = joined[-1]
            apart = last_ua[-1] < ua[0] or ua[-1] < last_ua[0]
            # two single readings are two levels, not a curve in pieces
            a_curve = len(last_ua) > 1 or len(ua) > 1
            if level - last_level <= FRAGMENT_LEVEL_V and apart and a_curve:
                order = np.argsort(np.concatenate((last_ua, ua)))
                joined[-1] = (
                    (last_level + level) / 2.0,
                    np.concatenate((last_ua, ua))[order],
                    np.concatenate((last_ia, ia))[order])
                continue
        joined.append((level, ua, ia))
    return joined


def _readings(ua: Sequence[float], ia: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """... by anode voltage, those repeated at one of them averaged."""
    ua_u, inverse = np.unique(np.asarray(ua, dtype=float), return_inverse=True)
    return ua_u, (np.bincount(inverse, weights=np.asarray(ia, dtype=float))
                  / np.bincount(inverse))


def _volts_to_the_next(
    own: Curve, above: Curve, per_grid_volt: Optional[float],
) -> Optional[float]:
    """How far up the anode curve ``own`` stands from the one above it (its
    grid less negative): where both have the currents ``own`` ends with. One
    that ends cut off has none to tell by - ``per_grid_volt`` does, how far
    the last two stood from each other for a volt of the grid. ``None`` -
    nothing says."""
    level, ua, ia = own
    level_above, ua_above, ia_above = above
    rising = np.maximum.accumulate(ia_above)
    end = _last(ua)
    ua, ia = ua[end], ia[end]
    met = (ia >= LAID_OVER_FROM_MA) & (ia > rising[0]) & (ia < rising[-1])
    if met.any():
        volts = float(np.mean(ua[met] - np.interp(ia[met], rising, ua_above)))
    elif per_grid_volt is not None:
        volts = per_grid_volt * (level_above - level)
    else:
        return None
    return volts if volts > 0.0 else None


def _laid_over(own: Curve, above: Curve, volts: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The end of curve ``own`` over the one above it, moved up the anode by
    ``volts``: anode voltages, its currents there and those of the other,
    where both were read."""
    end = _last(own[1])
    ua, ia = own[1][end], own[2][end]
    both = (ua - volts >= above[1][0]) & (ua - volts <= above[1][-1])
    return ua[both], ia[both], np.interp(ua[both] - volts, above[1], above[2])


def _rise_against_the_next(own: Curve, above: Curve, volts: float) -> Optional[float]:
    """How steeply curve ``own`` rises where it ends, against the one above it
    ``volts`` lower down the anode. ``None`` - its current is too small to
    read that by, or the two were read together at one voltage only."""
    ua, ia, other = _laid_over(own, above, volts)
    next_one = _end_slope(ua, other)
    if own[2][-1] < RISE_READ_FROM_MA or next_one <= 0.0:
        return None
    least, most = RISE_AGAINST_THE_NEXT
    return min(max(_end_slope(ua, ia) / next_one, least), most)


def _taken_on(curves: Sequence[Curve]) -> List[Curve]:
    """The curves (by level, ascending) of a tube whose anode steers its
    current as its grid does - a triode, a pentode with its screen on the
    anode - each taken on past its last reading the way the one above it goes
    on from the same current.

    The current of such a tube goes by one voltage, that of its grid and a
    share, 1/mu, of that of its anode: its curves are one curve moved along
    the anode. What a scan did not reach on one of them it read on the next -
    the slope a curve ends with misses it by tens of milliamperes: an EL84 in
    triode connection that carries 0.2 mA at 300 V and -18 V carries 21 mA
    at 400. The share is a little less from curve to curve, and so is the
    rise: it is scaled by what the two do where the one ends. A curve that ends
    cut off goes by the pair of curves before it.

    It is taken on from where its end stands over the other as a whole, not
    from its last reading: the tester reads the anode to a whole volt, and a
    volt is a milliampere and a half of a 6N30P."""
    whole: List[Curve] = []
    per_grid_volt: Optional[float] = None
    rise = 1.0
    for own in reversed(curves):
        level, ua, ia = own
        if whole:
            above = whole[-1]
            volts = _volts_to_the_next(own, above, per_grid_volt)
            if volts is not None:
                per_grid_volt = volts / (above[0] - level)
                read = _rise_against_the_next(own, above, volts)
                rise = rise if read is None else read
                past = above[1] + volts > ua[-1]
                _at, read_there, other = _laid_over(own, above, volts)
                stands = (float(np.mean(read_there - rise * other)) if len(other)
                          else ia[-1] - rise * float(np.interp(ua[-1] - volts, above[1], above[2])))
                ua = np.concatenate((ua, above[1][past] + volts))
                ia = np.concatenate((ia, np.maximum(stands + rise * above[2][past], ia[-1])))
        whole.append((level, ua, ia))
    return whole[::-1]


@dataclass(frozen=True)
class MeasuredSurface:
    """Ia(Ua, Ug1) of one tube, read off its measured curves.

    Between the nodes of a curve the current is linear — the same
    reading the load-line intersections use; between grid levels its root
    is: the current itself bends upwards there, and a tube read along the
    chord came out stronger than its partner standing on a curve - the same
    two tubes, in the other order, distorted differently. Where nothing was
    measured:

      * above the last anode voltage of a curve of a triode - the way the
        curve above it goes on (:func:`_taken_on`), as far as that one was
        read;
      * beyond that, and beyond either end of any other curve — along the
        slope the curve has at that end (``tail_slope`` above,
        ``head_slope`` below), never below zero. A plateau
        goes on flat. The slope is
        followed no farther than the curve was scanned; past that the
        current is held at what it reached. A slope fitted to the end
        of a curve says something about its neighbourhood, and a piece
        of a few readings continued three hundred volts along its own
        noise is megawatts in a pair. How far a reading went there is
        told by :meth:`outside_scan` — below the first reading a pentode
        has its knee, which no continuation knows about;
      * a level of a pentode with a single reading is held at it:
        nothing says how its current depends on the anode voltage;
      * above the highest level — the highest curve; below the lowest —
        the space-charge law fitted to the two lowest curves at that
        anode voltage, falling to cutoff.

    Attributes:
        levels: Grid levels, ascending, V.
        ua: Common anode-voltage nodes, ascending, V: wherever one of the
            curves bends, its continuations included.
        ia: Currents, ``(len(levels), len(ua))``, mA.
        scanned_from, scanned_to: First and last measured anode voltage
            of each level, V.
        taken_to: The last one the curve above it gave, V.
        load_per_anode: How many milliamperes of these currents - those the
            load of a stage carries - go with one of the anode
            (``tube_curves.load_per_anode``).
    """

    levels: np.ndarray
    ua: np.ndarray
    ia: np.ndarray
    scanned_from: np.ndarray
    scanned_to: np.ndarray
    taken_to: np.ndarray
    load_per_anode: float = 1.0

    @classmethod
    def from_curves(
        cls, curves: Sequence[Curve], *, of_a_triode: bool = False,
        load_per_anode: float = 1.0,
    ) -> Optional["MeasuredSurface"]:
        """Build the surface; ``None`` when fewer than two levels have
        anything measured. ``of_a_triode`` — whether the curves are those of
        a tube whose anode steers its current (:func:`_taken_on`)."""
        usable: List[Curve] = []
        for level, ua_c, ia_c in curves:
            if len(ua_c):
                usable.append((float(level), *_readings(ua_c, ia_c)))
        usable.sort(key=lambda curve: curve[0])
        whole = MeasuredCurve.family(
            _join_fragments(usable), of_a_triode, fewest_readings=1)
        if len(whole) < MIN_LEVELS:
            return None
        curves_of = [curve for _level, curve in whole]
        nodes = np.unique(np.concatenate([curve.bends_at() for curve in curves_of]))
        if nodes.size < 2:
            # every reading at one anode voltage: a second node for the
            # lookup, nothing between them
            nodes = np.array([nodes[0], nodes[0] + 1.0])
        return cls(
            levels=np.array([level for level, _curve in whole]),
            ua=nodes,
            ia=np.vstack([curve.currents(nodes) for curve in curves_of]),
            scanned_from=np.array([curve.ua[0] for curve in curves_of]),
            scanned_to=np.array([curve.scanned_to for curve in curves_of]),
            taken_to=np.array([curve.ua[-1] for curve in curves_of]),
            load_per_anode=load_per_anode)

    def outside_scan(self, ua: np.ndarray, index: np.ndarray) -> np.ndarray:
        """Volts by which ``ua`` lies outside the measured anode
        voltages of curve ``index`` — above the last or below the first;
        NEGATIVE inside the scan (the margin to its nearer end)."""
        ua = np.asarray(ua, dtype=float)
        return np.maximum(ua - self.scanned_to[index],
                          self.scanned_from[index] - ua)

    def outside_scan_at(self, ua: float, level: float) -> float:
        """Volts by which a reading at ``ua`` and grid voltage ``level``
        lies outside the scan of the curve it is read off — of the two
        it is read between, the one it leaves farther; NEGATIVE inside
        the scan."""
        apart = np.abs(self.levels - level)
        nearest = int(apart.argmin())
        if apart[nearest] < BIAS_MATCH_TOLERANCE_V or level > self.levels[-1]:
            read_off = np.array([nearest])
        else:
            lower = int(self.level_index(np.asarray(level, dtype=float)))
            read_off = np.array([lower, lower + 1])
        return float(self.outside_scan(np.asarray(ua), read_off).max())

    def _nodes(self, ua: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Where ``ua`` lies on the common grid: the node at or below it
        and the share of the way to the next one (held at the ends).

        This is the hot spot of a circuit solved on the surface — every
        trial reads every sample — so it is computed once per reading
        and shared by the curves read at it.
        """
        node = np.searchsorted(self.ua, ua, side="right") - 1
        node = np.minimum(np.maximum(node, 0), self.ua.size - 2)
        left = self.ua[node]
        share = (ua - left) / (self.ua[node + 1] - left)
        return node, np.minimum(np.maximum(share, 0.0), 1.0)

    def _on_curve(
        self, index: np.ndarray, node: np.ndarray, share: np.ndarray,
    ) -> np.ndarray:
        low = self.ia[index, node]
        return low + share * (self.ia[index, node + 1] - low)

    def current_on_level(
        self, ua: np.ndarray, index: np.ndarray,
    ) -> np.ndarray:
        """Current of measured curve ``index[k]`` at ``ua[k]``, mA."""
        ua = np.asarray(ua, dtype=float)
        return self._on_curve(index, *self._nodes(ua))

    def level_index(self, level: np.ndarray) -> np.ndarray:
        """Index of the measured level at or below ``level`` (the lowest
        level for anything under it, the last-but-one above the top)."""
        lower = np.searchsorted(self.levels, level, side="right") - 1
        return np.minimum(np.maximum(lower, 0), self.levels.size - 2)

    def _share_above(self, level: np.ndarray, lower: np.ndarray) -> np.ndarray:
        """Where ``level`` lies between measured levels ``lower`` and
        ``lower + 1``: 0 on the lower one, 1 on the upper."""
        g_lo = self.levels[lower]
        share = (level - g_lo) / (self.levels[lower + 1] - g_lo)
        return np.minimum(np.maximum(share, 0.0), 1.0)

    def scan_span_at(
        self, level: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Anode voltages between which a reading at ``level`` rests on
        measurement alone: where both curves it is read between were
        scanned."""
        lower = self.level_index(np.asarray(level, dtype=float))
        return (np.maximum(self.scanned_from[lower],
                           self.scanned_from[lower + 1]),
                np.minimum(self.scanned_to[lower],
                           self.scanned_to[lower + 1]))

    def taken_to_at(self, level: np.ndarray) -> np.ndarray:
        """``taken_to`` of the curve a reading at ``level`` leaves first."""
        lower = self.level_index(np.asarray(level, dtype=float))
        return np.minimum(self.taken_to[lower], self.taken_to[lower + 1])

    def told_to(self, index: np.ndarray) -> np.ndarray:
        """The anode voltage up to which anything says what curve ``index``
        carries, V: past it the current is held at what it reached."""
        return self.taken_to[index] + (
            self.scanned_to[index] - self.scanned_from[index])

    def told_to_at(self, level: np.ndarray) -> np.ndarray:
        """... of both curves a reading at ``level`` lies between."""
        lower = self.level_index(np.asarray(level, dtype=float))
        return np.minimum(self.told_to(lower), self.told_to(lower + 1))

    def current(self, ua: np.ndarray, level: np.ndarray) -> np.ndarray:
        """Current at ``ua[k]`` and grid voltage ``level[k]``, mA."""
        ua = np.asarray(ua, dtype=float)
        level = np.asarray(level, dtype=float)
        lower = self.level_index(level)
        node, along = self._nodes(ua)
        i_lo = self._on_curve(lower, node, along)
        i_hi = self._on_curve(lower + 1, node, along)
        share = self._share_above(level, lower)
        out = ((1.0 - share) * np.sqrt(i_lo) + share * np.sqrt(i_hi)) ** 2
        below = level < self.levels[0]
        if below.any():
            # under the lowest level the two readings ARE the two lowest
            # curves: the law towards cutoff is fitted to them
            out[below] = self._towards_cutoff(
                i_lo[below], i_hi[below], level[below])
        return out

    def _towards_cutoff(
        self, i0: np.ndarray, i1: np.ndarray, level: np.ndarray,
    ) -> np.ndarray:
        """Below the lowest measured level: ``k * (level - cutoff)^1.5``
        through the currents ``i0``, ``i1`` of the two lowest curves at
        each anode voltage. No current on the lowest curve — none below
        it; curves that do not rise with the grid there (noise) — the
        lowest curve as it is."""
        g0, g1 = float(self.levels[0]), float(self.levels[1])
        rising = (i0 > 0.0) & (i1 > i0)
        ratio = np.where(
            rising,
            (i0 / np.where(rising, i1, 1.0)) ** (1.0 / SPACE_CHARGE_EXPONENT),
            0.0)
        cutoff = (g0 - ratio * g1) / (1.0 - ratio)
        scale = i0 / np.where(rising, g0 - cutoff, 1.0) ** SPACE_CHARGE_EXPONENT
        law = scale * np.maximum(level - cutoff, 0.0) ** SPACE_CHARGE_EXPONENT
        return np.where(rising, law, np.where(i0 > 0.0, i0, 0.0))


@dataclass(frozen=True)
class MeasuredCurve:
    """ONE measured curve, read the way :class:`MeasuredSurface` reads
    each of its levels: linear between readings; of a triode — on along the
    curve above it; beyond that along the slope of the end (never negative),
    no farther than the curve was scanned, held past that; never below zero.

    For a reading that concerns one level alone — where the DC line of a
    single-ended stage meets the curve of its bias — without building a
    surface of every level. A curve the scan cut short at its
    dissipation limit is continued as a pair continues it.

    Attributes:
        ua: Anode voltages, ascending, V (repeated readings averaged).
        ia: Currents, mA.
        scanned_to: The last of them that was read, V.
        head_slope, tail_slope: Continuation below the first / above the
            last, mA/V.
    """

    ua: np.ndarray
    ia: np.ndarray
    scanned_to: float
    head_slope: float
    tail_slope: float

    @classmethod
    def family(
        cls, curves: Sequence[Curve], of_a_triode: bool, fewest_readings: int = 2,
    ) -> List[Tuple[float, "MeasuredCurve"]]:
        """The curves of one tube with their grid levels, ascending; those of
        fewer readings than that left out (a single one spans no range of
        anode voltage: there is nothing to read between)."""
        read = sorted(((float(level), *_readings(ua, ia))
                       for level, ua, ia in curves
                       if len(np.unique(ua)) >= fewest_readings),
                      key=lambda curve: curve[0])
        whole = _taken_on(read) if of_a_triode else read
        return [(level, cls(
            ua=ua, ia=ia, scanned_to=float(own[1][-1]),
            head_slope=_end_slope(own[1][_first(own[1])], own[2][_first(own[1])]),
            tail_slope=_end_slope(ua[_last(ua)], ia[_last(ua)])))
            for own, (level, ua, ia) in zip(read, whole)]

    def current(self, ua: float) -> float:
        """Current at anode voltage ``ua``, mA."""
        return float(self.currents(np.array([ua], dtype=float))[0])

    def currents(self, ua: np.ndarray) -> np.ndarray:
        """... at each of these."""
        first, last = float(self.ua[0]), float(self.ua[-1])
        above = np.clip(ua - last, 0.0, self.scanned_to - first)
        below = np.clip(first - ua, 0.0, self.scanned_to - first)
        return np.maximum(np.interp(ua, self.ua, self.ia)
                          + above * self.tail_slope - below * self.head_slope, 0.0)

    def bends_at(self) -> List[float]:
        """The anode voltages it is a straight line between."""
        first, last = float(self.ua[0]), float(self.ua[-1])
        long = self.scanned_to - first
        bends = [first - long, *self.ua.tolist(), last + long]
        if self.head_slope > 0.0:       # where its lower end comes to no current
            bends.append(first - float(self.ia[0]) / self.head_slope)
        return bends

    def outside_scan(self, ua: float) -> float:
        """Volts by which ``ua`` lies outside the measured anode voltages
        — above the last or below the first; NEGATIVE inside the scan
        (the margin to its nearer end)."""
        return max(ua - self.scanned_to, float(self.ua[0]) - ua)


# An anode voltage no stage comes to: every curve is held at its last current
# there, and every load line is below zero.
_FAR_V = 1e5


class CurvesOnOneGrid:
    """Measured curves, each continued as :class:`MeasuredCurve` continues it,
    on the anode voltages where any of them bends. Between two of these all
    are straight, and a straight load line meets them all in one pass: a sweep
    over the load moves its line a dozen times at every step of it."""

    def __init__(self, kept: Sequence[Tuple[float, MeasuredCurve]]) -> None:
        self.levels = [level for level, _curve in kept]
        bends = {0.0, _FAR_V}.union(*(curve.bends_at() for _level, curve in kept))
        self._ua = np.array(sorted(ua for ua in bends if ua >= 0.0))
        self._ia = np.array([curve.currents(self._ua) for _level, curve in kept]).reshape(
            len(kept), self._ua.size)
        first = np.array([[curve.ua[0]] for _level, curve in kept]).reshape(-1, 1)
        last = np.array([[curve.scanned_to] for _level, curve in kept]).reshape(-1, 1)
        self._scanned = (self._ua[:-1] >= first) & (self._ua[1:] <= last)

    def met_by(self, end: float, ra: float) -> List[Tuple[float, float, float]]:
        """Where the line of a load of ``ra`` kOhm that ends at ``end`` volts
        meets them, ``(level, ua, ia)``: between the readings of a curve, as
        any line crosses it, and only where it does not, beyond them. A curve
        it meets at no positive voltage is left out."""
        over = self._ia - (end - self._ua) / ra
        left, right = over[:, :-1], over[:, 1:]
        crossed = (left * right <= 0.0) & ((left != 0.0) | (right != 0.0))
        measured = crossed & self._scanned
        at = np.where(measured.any(axis=1), measured.argmax(axis=1), crossed.argmax(axis=1))
        found = []
        for k in np.flatnonzero(crossed.any(axis=1)):
            node = at[k]
            share = left[k, node] / (left[k, node] - right[k, node])
            ua = self._ua[node] + share * (self._ua[node + 1] - self._ua[node])
            ia = self._ia[k, node] + share * (self._ia[k, node + 1] - self._ia[k, node])
            found.append((self.levels[k], float(ua), float(ia)))
        return found
