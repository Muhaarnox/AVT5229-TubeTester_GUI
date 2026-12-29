"""Families of curves Ia(Ua): read between two curves of one, and two of them
laid over each other.

A scan is a family of curves, each taken at a grid voltage of its own; of a
tube whose screen has a supply of its own, such a family at every screen
voltage. Two scans seldom stand on one lattice of grid voltages: one was taken
at -11, -10 ... -1 V, the other at -12.3, -11.3 ... -2.3 V. What a tube draws
at a grid voltage it was not measured at lies between two of its curves and is
read there. Past the curves that were measured nothing is read.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from lm19.analysis import snap_grid_levels
from lm19.constants import GRID_LEVEL_SPREAD_V, UG2_CLUSTER_THR
from lm19.plotting.grids import nominal_key, reads_a_screen, screen_levels
from lm19.protocol import UA_RESOLUTION_V

# ── module local constants ──
# The family of a measurement whose screen tells no curve from another: a
# triode, a screen that follows the anode.
NO_SCREEN = 0.0
# Between how many anode voltages at least there is a curve.
_POINTS_OF_A_CURVE = 2
# Two scans stand on one row of anode voltages when this share of the voltages
# of either is of both; on different rows they are compared at those of both,
# where there are so many, and so large a part of the coarser row: of the steps
# of 10 V and of 12 one voltage in five is of both, and a fifth of a curve is
# not the curve.
_ONE_ROW_SHARE = 0.65
_VOLTAGES_OF_BOTH = 4
_PART_OF_THE_COARSER_ROW = 0.4

# Why two measurements have nothing to be compared at (texts: the Compare tab).
APART_NO_CURVES = "no_curves"       # one of them holds no curve at all
APART_SCREENS = "no_common_screen"  # no screen voltage in common
APART_GRIDS = "no_common_grid"      # their grid voltages do not overlap
APART_ANODES = "no_common_anode"    # their anode voltages do not


def _root(ia: np.ndarray) -> np.ndarray:
    return np.sign(ia) * np.sqrt(np.abs(ia))


def _squared(root: np.ndarray) -> np.ndarray:
    return root * np.abs(root)


def current_between(low: np.ndarray, high: np.ndarray, share: float) -> np.ndarray:
    """The current a tube draws the share of the way from one of its curves
    to the next, at an anode voltage where they draw ``low`` and ``high``: it
    goes about as the square of the drive, and its root goes about straight. (A
    share past the second curve reads on beyond it.)"""
    return _squared((1.0 - share) * _root(low) + share * _root(high))


@dataclass(frozen=True, eq=False)
class Curve:
    """One curve: the grid voltage its points read (their mean), and its
    current over the anode voltage, rising."""

    level: float
    ua: np.ndarray
    ia: np.ndarray

    def read(self, ua: np.ndarray) -> np.ndarray:
        """Its currents at these anode voltages; NaN past its ends."""
        return np.interp(ua, self.ua, self.ia, left=np.nan, right=np.nan)

    def was_measured_at(self, ua: np.ndarray) -> np.ndarray:
        """Which of these anode voltages it has a point at: one setting is
        read a volt this way or that."""
        after = np.clip(np.searchsorted(self.ua, ua), 1, len(self.ua) - 1)
        return np.minimum(np.abs(self.ua[after - 1] - ua),
                          np.abs(self.ua[after] - ua)) <= UA_RESOLUTION_V


class CurveFamily:
    """The curves of one screen voltage, the most negative grid first."""

    def __init__(self, curves: Sequence[Curve]) -> None:
        self.curves = tuple(sorted(curves, key=lambda curve: curve.level))
        self._levels = [curve.level for curve in self.curves]

    @property
    def span(self) -> Tuple[float, float]:
        """The grid voltages of its first and its last curve."""
        return self._levels[0], self._levels[-1]

    def reaches(self, level: float) -> bool:
        lowest, highest = self.span
        return lowest <= level <= highest

    def curve_at(self, level: float) -> Optional[Curve]:
        """The curve taken at this grid voltage: the readings of one setting
        differ by hundredths of a volt."""
        nearest = min(self.curves, key=lambda curve: abs(curve.level - level))
        return (nearest if abs(nearest.level - level) <= GRID_LEVEL_SPREAD_V
                else None)

    def read(self, level: float,
             ua: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The currents of the tube at a grid voltage and these anode
        voltages, and how much each may be off for being read between two
        curves. NaN where it was not measured.

        How far what is read by the root (``current_between``) is from the
        current read along a straight line itself
        tells how much hangs on the shape between the two curves:
        little between curves of a power tube a volt apart, a good part of
        the current where one of the two is all but cut off.
        """
        own = self.curve_at(level)
        # past the end of the next curve, or of the whole family, the curve of
        # this very setting still tells
        alone = own.read(ua) if own is not None else np.full(len(ua), np.nan)
        at = bisect_left(self._levels, level)
        if at == 0 or at == len(self.curves):
            return alone, np.zeros(len(ua))
        below, above = self.curves[at - 1], self.curves[at]
        share = (level - below.level) / (above.level - below.level)
        low, high = below.read(ua), above.read(ua)
        straight = (1.0 - share) * low + share * high
        between = current_between(low, high, share)
        read_alone = np.isnan(between)
        return (np.where(read_alone, alone, between),
                np.where(read_alone, 0.0, np.abs(straight - between)))


    def was_measured_at(self, level: float, ua: np.ndarray) -> np.ndarray:
        """At which of these anode voltages what :meth:`read` tells at the
        grid voltage comes from points, and not from a line between two."""
        own = self.curve_at(level)
        if own is not None:
            return own.was_measured_at(ua)
        at = bisect_left(self._levels, level)
        return np.logical_and.reduce([curve.was_measured_at(ua)
                                      for curve in self.curves[max(at - 1, 0):at + 1]])

    def anodes_at(self, level: float) -> Tuple[float, ...]:
        """From where to where on the anode the current is known at a grid
        voltage of the family; nowhere between two curves that have no anode
        voltage in common."""
        ua = np.unique(np.concatenate([curve.ua for curve in self.curves]))
        known = ua[~np.isnan(self.read(level, ua)[0])]
        return (float(known[0]), float(known[-1])) if len(known) else ()


class CurveSet:
    """The curves of a measurement: a family for each of its screen voltages,
    one (``NO_SCREEN``) where the screen tells no curve from another."""

    def __init__(self, points: Sequence[Dict]) -> None:
        self.families: Dict[float, CurveFamily] = _families(points)

    def __bool__(self) -> bool:
        return bool(self.families)

    def family_at(self, screen: float) -> Optional[CurveFamily]:
        """The family taken at this screen voltage."""
        if not self.families:
            return None
        nearest = min(self.families, key=lambda own: abs(own - screen))
        return (self.families[nearest]
                if abs(nearest - screen) <= UG2_CLUSTER_THR else None)


def curve_set(measured: Union[Sequence[Dict], CurveSet]) -> CurveSet:
    """The curves of a measurement given by its points — or already as its
    curves, by whoever compares it with many others."""
    return measured if isinstance(measured, CurveSet) else CurveSet(measured)


def stand_on_curves(points: Iterable[Dict], enough: int = 2) -> bool:
    """Whether so many points of a measurement stand on its curves: more than
    one at a setting of the grid (and the screen), at different anode voltages.
    (Two make a curve.) A record of S, R and K alone has none, nor has a handful
    of points taken by hand, each at a setting of its own."""
    settings: List[Tuple[float, float, Set[float]]] = []
    for point in points:
        ug1, ug2 = point["ug1"], point.get("ug2", NO_SCREEN)
        anodes = next((at for grid, screen, at in settings
                       if abs(ug1 - grid) <= GRID_LEVEL_SPREAD_V and abs(ug2 - screen) <= UG2_CLUSTER_THR), None)
        if anodes is None:
            settings.append((ug1, ug2, {point["ua"]}))
            continue
        anodes.add(point["ua"])
        if sum(len(at) for _grid, _screen, at in settings if len(at) > 1) >= enough:
            return True
    return False


def _families(points: Sequence[Dict]) -> Dict[float, CurveFamily]:
    screens = screen_levels(list(points))
    of_screen: Dict[float, List[Dict]] = {}
    for point in points:
        screen = (nominal_key(point["ug2"], screens)
                  if screens and reads_a_screen(point) else NO_SCREEN)
        of_screen.setdefault(screen, []).append(point)
    families: Dict[float, CurveFamily] = {}
    for screen, taken in of_screen.items():
        of_level: Dict[float, List[Dict]] = {}
        for point in snap_grid_levels(taken):
            of_level.setdefault(point["ug1"], []).append(point)
        curves = [curve for curve in (_curve(level, of_it)
                                      for level, of_it in of_level.items())
                  if curve is not None]
        if curves:
            families[screen] = CurveFamily(curves)
    return families


def _curve(level: float, points: Sequence[Dict]) -> Optional[Curve]:
    ua = np.array([point["ua"] for point in points], dtype=float)
    ia = np.array([point["ia"] for point in points], dtype=float)
    # an anode voltage measured twice reads the mean of the two
    voltages, place = np.unique(ua, return_inverse=True)
    if len(voltages) < _POINTS_OF_A_CURVE:
        return None
    return Curve(level, voltages,
                 np.bincount(place, weights=ia) / np.bincount(place))


@dataclass(frozen=True, eq=False)
class SharedCurve:
    """Two measurements at one grid (and screen) voltage: their currents at
    the anode voltages both cover, and how much the two may be off for being
    read between curves."""

    screen: float
    level: float
    ua: np.ndarray
    ia_one: np.ndarray
    ia_other: np.ndarray
    doubt: np.ndarray


def _levels_in_common(one: CurveFamily, other: CurveFamily,
                      ) -> List[Tuple[float, Tuple[Curve, ...]]]:
    """The grid voltages two families are compared at, each with the curves
    measured there: those of either that the other reaches. A setting both
    were measured at is one of them, midway between its two readings."""
    levels: List[Tuple[float, Tuple[Curve, ...]]] = []
    met: List[Curve] = []
    for curve in one.curves:
        twin = other.curve_at(curve.level)
        if twin is not None:
            levels.append(((curve.level + twin.level) / 2.0, (curve, twin)))
            met.append(twin)
        elif other.reaches(curve.level):
            levels.append((curve.level, (curve,)))
    levels.extend((curve.level, (curve,)) for curve in other.curves
                  if one.reaches(curve.level)
                  and not any(curve is twin for twin in met))
    return sorted(levels, key=lambda item: item[0])


def shared_curves(one: CurveSet, other: CurveSet) -> List[SharedCurve]:
    """Everything two measurements can be compared at: the grid voltages of
    either inside the range of the other, at the screen voltages both were
    taken at, at the anode voltages one was measured at and both cover - or
    those alone both were measured at, where the anode was stepped otherwise
    and they are enough to tell the curve: it bends between points 25 V apart,
    and one tube scanned by 25 V and by 10 stood a milliampere off itself."""
    found: List[SharedCurve] = []
    for screen, family in one.families.items():
        twin = other.family_at(screen)
        if twin is None:
            continue
        for level, measured in _levels_in_common(family, twin):
            ua = np.unique(np.concatenate([curve.ua for curve in measured]))
            ia_one, doubt_one = family.read(level, ua)
            ia_other, doubt_other = twin.read(level, ua)
            both = ~(np.isnan(ia_one) | np.isnan(ia_other))
            if np.count_nonzero(both) < _POINTS_OF_A_CURVE:
                continue
            rows = [both & scan.was_measured_at(level, ua) for scan in (family, twin)]
            measured_by_both = rows[0] & rows[1]
            fewest = max(_VOLTAGES_OF_BOTH,
                         _PART_OF_THE_COARSER_ROW * min(map(np.count_nonzero, rows)))
            if (fewest <= np.count_nonzero(measured_by_both)
                    < _ONE_ROW_SHARE * np.count_nonzero(both)):
                both = measured_by_both
            found.append(SharedCurve(
                screen, level, ua[both], ia_one[both], ia_other[both],
                (doubt_one + doubt_other)[both]))
    return sorted(found, key=lambda place: (place.level, place.screen))


@dataclass(frozen=True)
class Apart:
    """What keeps two measurements without a place to be compared at (one of
    the reasons above), and where each of the two was measured: every screen
    voltage, or from where to where its grid, or its anode, went."""

    reason: str
    one: Tuple[float, ...] = ()
    other: Tuple[float, ...] = ()


def nothing_shared(one: CurveSet, other: CurveSet) -> Apart:
    """Which voltages keep two measurements without a place to be compared
    at; asked of two that ``shared_curves`` finds none for. Of several
    screen or grid voltages those are told where the two come closest."""
    if not one or not other:
        return Apart(APART_NO_CURVES)
    twins = [(family, other.family_at(screen))
             for screen, family in one.families.items()]
    met = [(family, twin) for family, twin in twins if twin is not None]
    if not met:
        return Apart(APART_SCREENS, tuple(sorted(one.families)),
                     tuple(sorted(other.families)))
    places = [(family, twin, level) for family, twin in met
              for level, _curves in _levels_in_common(family, twin)]
    if not places:
        return _the_closest(APART_GRIDS, [(family.span, twin.span)
                                          for family, twin in met])
    return _the_closest(APART_ANODES, [
        (family.anodes_at(level), twin.anodes_at(level))
        for family, twin, level in places])


def _the_closest(reason: str, spans: Sequence[Tuple[Tuple[float, ...],
                                                    Tuple[float, ...]]],
                 ) -> Apart:
    """Of pairs of stretches that do not overlap, the one with the least
    between them."""
    both = [pair for pair in spans if pair[0] and pair[1]]
    if not both:
        return Apart(reason)
    one, other = min(both, key=lambda pair: (
        max(pair[0][0], pair[1][0]) - min(pair[0][-1], pair[1][-1])))
    return Apart(reason, one, other)
