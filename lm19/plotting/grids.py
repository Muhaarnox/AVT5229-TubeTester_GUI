"""Pure computation for measurement grids: Ug2 filtering, Ia/Gm/Rp/mu/Pa grids.

All functions are free of Qt/pyqtgraph dependencies and fully unit-testable.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
import math
from functools import lru_cache
from typing import (
    Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple,
)

import numpy as np

from lm19.constants import (
    EPS, GRID_LEVEL_SPREAD_V, GRID_STANDS_WITHIN_V,
    IA_COARSE_FROM_MA, IA_COARSE_SCALE,
    FLAT_CURVE_MIN_COUNTS, IA_HW_SCALE, MIN_VALID_UG2_V,
    SLOPE_MIN_CURRENT_COUNTS,
    TOPOLOGY_TRIODE,
    UG1_CLUSTER_THR, UG2_CLUSTER_THR, UA_CLUSTER_THR,
    UA_ROUND, UG1_ROUND, UG2_ROUND,
    MW_PER_W,
)
from lm19.protocol import UA_RESOLUTION_V, UG2_RESOLUTION_V


# ── module local constants ──
# So many readings are remembered with the level each is nearest to.
_NEAREST_KEPT = 1 << 16
# How far apart the readings of one setting of the anode are taken to stand:
# first as the plots take them, then no farther than half the step the
# instrument can set.
UA_SPREADS_V = (UA_CLUSTER_THR, UA_RESOLUTION_V / 2)


def cluster_nominal(values: Sequence[float], threshold: float = 0.02) -> List[float]:
    """Merge nearby values so one nominal per setpoint."""
    if not values:
        return []
    vals = sorted(values)
    out = [vals[0]]
    for v in vals[1:]:
        if v - out[-1] > threshold:
            out.append(v)
    return out


def clustered_levels(values: Iterable[float], threshold: float,
                     setting_step: Optional[float] = None) -> List[float]:
    """The levels a set of readings stands at, each named once: the
    mean of the readings that gather within ``threshold`` of a nominal
    (:func:`cluster_nominal`). ``setting_step`` — the step the supply
    is set in: a level is then named by the setting nearest to that
    mean. The readings of a level set to 200 V gather around it, and
    their mean — 199.8 in one run, 200.1 in the next — names no level."""
    raw = sorted(set(values))
    levels: List[float] = []
    for nominal in cluster_nominal(raw, threshold=threshold):
        members = [v for v in raw if abs(v - nominal) <= threshold]
        level = sum(members) / len(members)
        if setting_step:
            level = round(level / setting_step) * setting_step
        levels.append(round(level, UA_ROUND))
    return levels


# The mode its run was taken in, carried by the points of a series
# shown from a stored measurement (next to the tube type and the id):
# the record of the run, where there is one.
RUN_MODE_KEY = "ug2_mode"
# The section of a tube with two systems a stored measurement was taken
# on, carried by the points of the series it is shown as (where the
# measurement names one).
RUN_SECTION_KEY = "lamp_an"


def is_screen_voltage(volts: float) -> bool:
    """A voltage a screen grid stood at: above what the channel of a
    tube without a screen reads."""
    return volts > MIN_VALID_UG2_V


def reads_a_screen(point: Dict) -> bool:
    """The point was taken with the screen grid at a voltage."""
    return is_screen_voltage(point.get("ug2", 0.0))


def tracking_offset(points: Sequence[Dict]) -> Optional[float]:
    """How far the screen stood from the anode in a measurement taken
    with the screen following it: the median of ``Ug2 − Ua`` over the
    readings with a screen voltage. A screen below the anode by more than
    the anode stands at reads nothing - the supply gives no less, and a
    scan sets it so (``screen_behind``) - and says nothing of the
    offset; where fewer than two readings have one, all of them count (one
    stray reading of a triode is no offset). ``None`` where no point
    carries a screen reading.

    What the points say, not what the record of the run says: files
    written before the offset was recorded hold it nowhere else."""
    read = [point for point in points if "ug2" in point and "ua" in point]
    lifted = [point for point in read if reads_a_screen(point)]
    if len(lifted) < 2:
        lifted = read
    offsets = sorted(point["ug2"] - point["ua"] for point in lifted)
    return offsets[len(offsets) // 2] if offsets else None


def offset_of_a_run(scan: Mapping, points: Sequence[Dict]) -> Tuple[float, bool]:
    """How far from the anode a run kept the screen that goes with it, and
    whether that is measured: what it was set to by its record (``scan``), else
    what the points read."""
    set_to = scan.get("ug2_offset")
    return (tracking_offset(points) or 0.0, True) if set_to is None else (float(set_to), False)


def recorded_mode_of(points: Sequence[Dict]) -> Optional[str]:
    """The mode the run of these points recorded; ``None`` when the
    points carry no record (a scan in progress, third-party data)."""
    for point in points:
        mode = point.get(RUN_MODE_KEY)
        if mode:
            return str(mode)
    return None


def has_screen(points: Sequence[Dict],
               recorded_mode: Optional[str] = None) -> bool:
    """Whether a series was taken with a screen grid — the ONE answer
    every reader of the series goes by.

    What the run recorded comes first: a series scanned as a triode has
    no screen whatever its points read (the channel of an absent screen
    reads its offset, and nobody has shown how large that offset is on
    every instrument). Without a record the readings decide, most of
    them and not one: a stray reading must not turn a triode into a
    pentode, nor a point taken next to zero a pentode into a triode.
    """
    if (recorded_mode or recorded_mode_of(points)) == TOPOLOGY_TRIODE:
        return False
    with_screen = sum(1 for point in points if reads_a_screen(point))
    return with_screen > len(points) - with_screen


def screen_levels(points: List[Dict],
                  threshold: float = UG2_CLUSTER_THR) -> List[float]:
    """The screen voltages a scan was taken at, each named once by its
    setting — the levels an analysis of its measured curves can be asked
    for; the panel's lists of screen levels name them the same."""
    return clustered_levels(
        (round(p["ug2"], UG2_ROUND) for p in points
         if reads_a_screen(p)), threshold, setting_step=UG2_RESOLUTION_V)


@lru_cache(maxsize=_NEAREST_KEPT)
def _nearest(val: float, nominals: Tuple[float, ...]) -> float:
    return min(nominals, key=lambda n: abs(val - n))


def nominal_key(val: float, nominals: Sequence[float]) -> float:
    """Return the nominal value nearest to *val*. (Asked of every point by
    every plot, and the readings of a scan are a few hundred: found once each.)"""
    return _nearest(val, tuple(nominals)) if nominals else val


def level_to_start_with(levels: Sequence[float],
                        catalogue_ug2: float) -> Optional[float]:
    """The screen level that stands for a scan taken at several of them,
    where one has to: the nearest to the screen voltage of the tube's
    catalogue point, the highest where the catalogue names none. ``None``
    for a scan without screen levels.

    Not the lowest one, which a list of levels starts with: there a
    power tube is all but cut off, and what is computed from that slice
    describes no stage anybody would build.
    """
    if not levels:
        return None
    wanted = catalogue_ug2 if is_screen_voltage(catalogue_ug2) else max(levels)
    return nominal_key(wanted, list(levels))


def screen_nominals(points: Iterable[Dict],
                    threshold: float = UG2_CLUSTER_THR) -> List[float]:
    """The screen voltages the points stand at, a reading for each
    (:func:`screen_nominal_of` finds that of a point)."""
    return cluster_nominal(
        sorted({round(p.get("ug2", 0.0), UG2_ROUND) for p in points}),
        threshold=threshold)


def screen_nominal_of(point: Dict, nominals: Sequence[float]) -> float:
    return nominal_key(round(point.get("ug2", 0.0), UG2_ROUND), nominals)


def filter_ug2_slice(
    points: List[Dict],
    is_triode: bool,
    select_ug2_slice: Optional[Callable[[List[Dict]], float]] = None,
    ug2_cluster_thr: float = UG2_CLUSTER_THR,
) -> List[Dict]:
    """Filter points to a single Ug2 slice.

    For triodes returns all points unchanged.
    For pentodes uses *select_ug2_slice* to pick the target Ug2.
    """
    if not points:
        return []
    if is_triode:
        return list(points)
    if select_ug2_slice is None:
        return list(points)
    nominals = screen_nominals(points, ug2_cluster_thr)
    target = nominal_key(round(select_ug2_slice(points), UG2_ROUND), nominals)
    return [p for p in points if screen_nominal_of(p, nominals) == target]


def filter_ug2_multi(
    points: List[Dict],
    is_triode: bool,
    ug2_targets: Optional[List[float]] = None,
    ug2_cluster_thr: float = UG2_CLUSTER_THR,
) -> Dict[float, List[Dict]]:
    """Split points into subsets per Ug2 value.

    Returns ``{ug2_nominal: [points...]}``.
    For triodes returns ``{0.0: all_points}``.
    If *ug2_targets* is ``None`` or empty, returns all available Ug2 groups.
    """
    if not points:
        return {}
    if is_triode:
        return {0.0: list(points)}

    nominals = screen_nominals(points, ug2_cluster_thr)
    wanted = ({nominal_key(round(t, UG2_ROUND), nominals) for t in ug2_targets}
              if ug2_targets else set(nominals))
    result: Dict[float, List[Dict]] = {}
    for p in points:
        nom = screen_nominal_of(p, nominals)
        if nom in wanted:
            result.setdefault(nom, []).append(p)
    return result


# ── The grid levels of a measurement ───────────────────────────────

# How far apart the readings of one grid level may stand where the spread
# asked for takes two levels for one: first so that a step of two tenths
# keeps its levels, then no wider than the readings of one setpoint wander.
_CLOSER_GRID_SPREADS_V = (0.1, GRID_LEVEL_SPREAD_V)
# The steps a grid is scanned by, the widest first; of them those a single
# level may be told by - with one level the readings tell no step.
_GRID_SETTING_STEPS_V = (1.0, 0.5, 0.25, 0.2)
_STEPS_OF_ONE_LEVEL = 2
# A tester holds the grid below what it was told, by much the same all over a
# scan. Levels that stand above a step by more than this, or off it by amounts
# more unlike one another than that, are no settings of the step.
_GRID_ABOVE_ITS_SETTING_V = 0.03
_GRID_OFF_ALIKE_V = 0.06
# The readings of so many levels may be off their settings by the very same.
_LEVELS_ALIKE_BY_CHANCE = 2


class GridSteps(NamedTuple):
    """The grid voltages a run is set to: from ``first`` on, a ``step`` apart."""
    first: float
    step: float

    def nearest(self, volts: float) -> float:
        """The one of them closest to a voltage."""
        steps = round((volts - self.first) / self.step)
        return round(self.first + steps * self.step, UG1_ROUND) + 0.0

    def just_above(self, volts: float) -> float:
        """... the one a reading stands at or below."""
        steps = math.ceil(round((volts - _GRID_ABOVE_ITS_SETTING_V - self.first) / self.step, UG1_ROUND))
        return round(self.first + steps * self.step, UG1_ROUND) + 0.0

    def range_of(self, readings: Iterable[float]) -> Dict[str, float]:
        """The range of a run that has read these, the way the record of a
        measurement has it (:func:`grid_steps_of`)."""
        last = max(map(self.nearest, readings), key=lambda volts: abs(volts - self.first), default=self.first)
        return {"start": self.first, "stop": last, "step": self.step}


def grid_steps_of(record: Optional[Mapping]) -> Optional[GridSteps]:
    """What a run set the grid to, by the record of its measurement (the root
    of the file). ``None`` - it does not say: readings kept by hand, a file of
    another program."""
    swept = ((record or {}).get("scan") or {}).get("ug1")
    if not isinstance(swept, Mapping):
        return None
    first, step = swept.get("start"), swept.get("step")
    if not all(isinstance(volts, (int, float)) for volts in (first, step)) or not step:
        return None
    return GridSteps(float(first), abs(float(step)))


def screens_of(record: Optional[Mapping]) -> Optional[Tuple[float, float]]:
    """The lowest and the highest voltage a run takes the screen to by itself,
    by the same record. ``None`` - it does not say, or there is no such."""
    swept = ((record or {}).get("scan") or {}).get("ug2")
    if not isinstance(swept, Mapping):
        return None
    ends = [swept.get("start"), swept.get("stop")]
    if not all(isinstance(volts, (int, float)) for volts in ends):
        return None
    return float(min(ends)), float(max(ends))


def _level_of_each(readings: Iterable[float], nominals: Sequence[float]) -> Dict[float, float]:
    return {reading: nominal_key(reading, nominals) for reading in readings}


def _shared_places(points: Sequence[Dict], nominals: List[float]) -> int:
    """How many points stand on a curve that has a reading at the same anode
    voltage already."""
    grid = _level_of_each({round(p.get("ug1", 0.0), UG1_ROUND) for p in points}, nominals)
    screen = _level_of_each({round(p.get("ug2", 0.0), UG2_ROUND) for p in points},
                            screen_nominals(points))
    curves: Dict[Tuple[float, float], List[float]] = {}
    for p in points:
        curves.setdefault((grid[round(p.get("ug1", 0.0), UG1_ROUND)],
                           screen[round(p.get("ug2", 0.0), UG2_ROUND)]), []).append(p["ua"])
    return sum(1 for curve in map(sorted, curves.values())
               for one, following in zip(curve, curve[1:]) if following - one <= UA_RESOLUTION_V)


def grid_nominals(points: Sequence[Dict], widest: float = UG1_CLUSTER_THR) -> List[float]:
    """The grid levels the points of ONE measurement stand at, a reading for
    each (:func:`nominal_key` finds the level of a point).

    Readings within ``widest`` of each other are one level - unless that puts
    two readings of one anode voltage on one curve. A curve has one current
    there: the spread took two levels for one, and is narrowed. (A small
    triode is scanned by 0.2 V, and its curves came out in pairs, each pair
    drawn as a saw.) Readings that share their voltages however close the
    levels are taken were taken twice: they narrow nothing.
    """
    raw = sorted({round(p.get("ug1", 0.0), UG1_ROUND) for p in points})
    nominals = cluster_nominal(raw, threshold=widest)
    level_of = _level_of_each(raw, nominals)
    if all(abs(reading - level) <= GRID_LEVEL_SPREAD_V for reading, level in level_of.items()):
        return nominals
    fewest = _shared_places(points, nominals)
    for spread in _CLOSER_GRID_SPREADS_V:
        if not fewest or spread >= widest:
            continue
        closer = cluster_nominal(raw, threshold=spread)
        shared = _shared_places(points, closer)
        if shared < fewest:
            nominals, fewest = closer, shared
    return nominals


def _settings_of(means: Dict[float, float], run: GridSteps) -> Optional[Dict[float, float]]:
    """The settings of the run the levels stand at, each at its own; ``None`` -
    they do not stand at them, or not so that a level could be told by its own."""
    # A tester reads a setting low, by most of a tenth of a volt: of steps no wider
    # than that the nearest one may be that of the next level.
    ways = (run.nearest, run.just_above)
    for told_by in ways if run.step > GRID_STANDS_WITHIN_V else ways[::-1]:
        names = {nominal: told_by(mean) for nominal, mean in means.items()}
        stand = all(abs(means[nominal] - name) <= GRID_STANDS_WITHIN_V
                    for nominal, name in names.items())
        if stand and len(set(names.values())) == len(names):
            return names
    return None


def grid_level_names(points: Sequence[Dict], nominals: List[float],
                     run: Optional[GridSteps] = None) -> Dict[float, float]:
    """What the grid levels of a measurement are called: the voltage each was
    SET to - by the ``run``, where its record says what it set, else as far as
    the readings tell it - or the mean of its readings.

    A tester holds the grid a few hundredths of a volt below what it was
    told, at one level a little more than at the next: -3, -4 and -5 V read
    -3.06, -4.05 and -5.03, and rounded to a tenth the first was "-3.1"
    beside "-4" and "-5". The levels stand at settings when one step of a
    scan takes in all of them, each no farther off than a tester may be.
    Levels that are all off a step by exactly the same are no readings but
    settings of their own (a file of another program) - unless the points hold
    what a tester reads beside them: the converter of this one is off by the
    same 0.06 V at -4, -8 and -12 V.
    """
    are_readings = any("ih" in p for p in points)
    counts: Dict[float, Dict[float, int]] = {nominal: {} for nominal in nominals}
    for p in points:
        reading = p.get("ug1", 0.0)
        of_level = counts[nominal_key(round(reading, UG1_ROUND), nominals)]
        of_level[reading] = of_level.get(reading, 0) + 1
    means = {nominal: sum(v * n for v, n in read.items()) / sum(read.values())
             for nominal, read in counts.items() if read}
    set_to = _settings_of(means, run) if run is not None else None
    if set_to is not None:
        return set_to
    for step in _GRID_SETTING_STEPS_V[:None if len(means) > 1 else _STEPS_OF_ONE_LEVEL]:
        names = {nominal: GridSteps(0.0, step).nearest(mean) for nominal, mean in means.items()}
        off = [means[nominal] - name for nominal, name in names.items()]
        lowest, highest = min(off, default=0.0), max(off, default=0.0)
        if (lowest < -GRID_STANDS_WITHIN_V or highest > _GRID_ABOVE_ITS_SETTING_V
                or highest - lowest > _GRID_OFF_ALIKE_V
                or len(set(names.values())) < len(names)):
            continue
        if (not are_readings and len(off) > _LEVELS_ALIKE_BY_CHANCE
                and highest - lowest < EPS < abs(lowest)):
            break
        return names
    return means


def called_by_its_setting(points: Sequence[Dict], run: Optional[GridSteps] = None) -> Callable[[float], float]:
    """A grid voltage by the name of the level it is of - what its ``run`` set
    the grid to, else as far as the readings of the measurement tell it
    (:func:`grid_level_names`); one that is of no level - the drive of a stage
    whose cathode moves - as it is."""
    nominals = grid_nominals(points)
    names = grid_level_names(points, nominals, run) if nominals else {}

    def called(volts: float) -> float:
        level = nominal_key(volts, nominals)
        return names.get(level, volts) if abs(level - volts) <= GRID_STANDS_WITHIN_V else volts
    return called


# ── The anode voltages of a measurement ────────────────────────────

def _reach(widest: float) -> float:
    """How far from its anode voltage a reading of a level may stand: closer
    than ``widest``. The usual two volts are the least step a scan makes, and
    a step off a setting is no reading of it."""
    return widest - EPS


def anode_nominals(points: Sequence[Dict], widest: float = UA_CLUSTER_THR) -> List[float]:
    """The anode voltages the points of ONE screen level stand at, a reading
    for each: the columns of a grid.

    The readings of one setting stand around the one most points share, closer
    to it than ``widest``. Gathered from the lowest reading up, the last short
    step of one curve before a limit, two volts below a setting, gave its
    voltage to the column of all the others.

    A level is named by its lowest reading, not by the most shared one: a
    tester drops the fraction of a volt, so that one setting reads 199 on most
    curves and the next 210 - and the steps between the columns came out by a
    volt more here and less there, slopes and all. (Not by one of the level
    below: levels told apart closer than by a volt stand a volt apart.)
    """
    met = Counter(round(p["ua"], UA_ROUND) for p in points)
    reach = _reach(widest)
    centres: List[float] = []
    for reading, _count in sorted(met.items(), key=lambda item: (-item[1], item[0])):
        if all(abs(reading - centre) > reach for centre in centres):
            centres.append(reading)
    dropped = min(UA_RESOLUTION_V + EPS, reach)
    return sorted(min(reading for reading in met if centre - dropped <= reading <= centre)
                  for centre in centres)


def anode_levels(points: Sequence[Dict], widest: float) -> List[float]:
    """:func:`anode_nominals`, each the mean of its readings."""
    nominals = anode_nominals(points, widest)
    gathered: Dict[float, Set[float]] = {nominal: set() for nominal in nominals}
    for p in points:
        gathered[nominal_key(p["ua"], nominals)].add(p["ua"])
    return [round(sum(read) / len(read), UA_ROUND) for read in gathered.values()]


def anode_spread_of(points: Sequence[Dict]) -> float:
    """How far apart the readings of one setting of the anode stand in the
    points of ONE screen level: as far as the plots take them, for a tester
    may read 250 V as 249 on one curve and as 250 on the next - closer where
    that takes two readings of a curve for one, as of an anode stepped by a
    volt."""
    curves = curves_of(points).values()

    def taken_for_one(spread: float) -> int:
        nominals = anode_nominals(points, spread)
        return sum(len(curve) - len({nominal_key(p["ua"], nominals) for p in curve}) for curve in curves)

    return min(UA_SPREADS_V, key=taken_for_one)


# ── A curve between its measured points ────────────────────────────

# Mark of a point that was not measured: it stands on the straight line
# between the two measured points of its curve around its anode voltage.
BETWEEN_KEY = "between_points"
# What such a point reads off that line (the readings of a point that
# change along its curve).
_ALONG_THE_CURVE = ("ug1", "ia", "ug2", "ig2", "uh", "ih")
# A point computed between two measured ones does not say which range
# its current was read on.
_NOT_OF_A_POINT_BETWEEN = ("ia_range",)


def curves_of(points: Sequence[Dict],
              ug1_cluster_thr: float = UG1_CLUSTER_THR,
              ) -> Dict[float, List[Dict]]:
    """The curves Ia(Ua) the points of ONE screen level make: the points
    of each grid level, in the order of their anode voltage."""
    level_of = _level_of_each(
        {round(p["ug1"], UG1_ROUND) for p in points}, grid_nominals(points, ug1_cluster_thr))
    curves: Dict[float, List[Dict]] = {}
    for point in points:
        curves.setdefault(level_of[round(point["ug1"], UG1_ROUND)], []).append(point)
    for curve in curves.values():
        curve.sort(key=lambda p: p["ua"])
    return curves


def _passes(curve: Sequence[Dict], level: float, threshold: float) -> bool:
    """The curve (sorted along Ua) runs past this anode voltage."""
    return curve[0]["ua"] - threshold <= level <= curve[-1]["ua"] + threshold


def _measured_at(curve: Sequence[Dict], level: float,
                 threshold: float) -> bool:
    return any(abs(p["ua"] - level) <= threshold for p in curve)


def common_ua_levels(points: Sequence[Dict],
                     ua_cluster_thr: float = UA_CLUSTER_THR,
                     ug1_cluster_thr: float = UG1_CLUSTER_THR,
                     ) -> Optional[List[float]]:
    """The anode voltages the curves of ONE screen level have in common:
    the levels where most of the curves running past were measured.
    ``None`` for curves that meet at no voltage — data without a common
    grid, every curve at voltages of its own.

    A voltage only one curve of several was measured at — the last point
    a scan gave a curve short of a limit, a point refined on that curve
    alone — is a point of that curve and not a level of the family.
    """
    return _met_by_most(list(curves_of(points, ug1_cluster_thr).values()),
                        anode_levels(points, ua_cluster_thr), _reach(ua_cluster_thr))


def _met_by_most(curves: Sequence[Sequence[Dict]], levels: Sequence[float],
                 threshold: float) -> Optional[List[float]]:
    """Those of ``levels`` most of the curves running past have a point at,
    ``threshold`` volts off at most (:func:`common_ua_levels`)."""
    common = []
    curves_meet = len(curves) < 2
    for level in levels:
        passing = [c for c in curves if _passes(c, level, threshold)]
        measured = sum(1 for c in passing
                       if _measured_at(c, level, threshold))
        if measured * 2 > len(passing):
            common.append(level)
            curves_meet = curves_meet or measured > 1
    return common if curves_meet else None


def shared_ua_levels(points: Sequence[Dict],
                     ua_cluster_thr: float = UA_CLUSTER_THR,
                     ug1_cluster_thr: float = UG1_CLUSTER_THR,
                     at_least: int = 1) -> List[float]:
    """The anode voltages the curves of ONE screen level are sliced at:
    those they have in common (:func:`common_ua_levels`) — a slice at a
    voltage of a single curve would be one point. Curves that meet at no
    voltage are sliced at the voltages of the longest of them.

    ``at_least`` is the number of curves that have to run past a voltage
    for it to be a slice: past the end of all curves but the longest a
    slice along Ug1 is a single point again.
    """
    curves = list(curves_of(points, ug1_cluster_thr).values())
    reach = _reach(ua_cluster_thr)
    levels = common_ua_levels(points, ua_cluster_thr, ug1_cluster_thr)
    if levels is None:
        levels = anode_levels(max(curves, key=len), ua_cluster_thr)
    return [level for level in levels
            if sum(1 for c in curves
                   if _passes(c, level, reach)) >= at_least]


def _between(below: Dict, above: Dict, ua: float) -> Dict:
    """The point of the straight line from ``below`` to ``above`` at the
    anode voltage ``ua``."""
    share = (ua - below["ua"]) / (above["ua"] - below["ua"])
    point = {key: value for key, value in below.items()
             if key not in _NOT_OF_A_POINT_BETWEEN}
    point["ua"] = ua
    for key in _ALONG_THE_CURVE:
        if key in below and key in above:
            point[key] = below[key] + share * (above[key] - below[key])
    point[BETWEEN_KEY] = True
    return point


def curve_point_at(curve: Sequence[Dict], ua: float,
                   threshold: float = UA_CLUSTER_THR) -> Optional[Dict]:
    """What a curve (its points in the order of Ua) reads at the anode
    voltage ``ua``: the point measured there (the nearest within
    ``threshold``), else the point of the straight line between its two
    measured neighbours (marked with ``BETWEEN_KEY``); ``None`` past the
    ends of the curve."""
    above = bisect_left(curve, ua, key=lambda p: p["ua"])
    nearest = min(curve[max(above - 1, 0):above + 1],
                  key=lambda p: abs(p["ua"] - ua), default=None)
    if nearest is not None and abs(nearest["ua"] - ua) <= threshold:
        return nearest
    if 0 < above < len(curve):
        return _between(curve[above - 1], curve[above], ua)
    return None


def slice_points(points: Sequence[Dict], levels: Sequence[float],
                 ua_cluster_thr: float = UA_CLUSTER_THR,
                 ug1_cluster_thr: float = UG1_CLUSTER_THR,
                 ) -> List[Dict]:
    """What the curves of ONE screen level read at the anode voltages
    ``levels``, one point a curve (:func:`curve_point_at`): the point
    measured there, else that of the straight line between its two
    measured neighbours (marked with ``BETWEEN_KEY``). Of two points a
    curve has beside a level - the setting and a short step past it - the
    setting is read: with both, the slice had two currents at one grid
    voltage.

    Nothing is read past the ends of a curve: where it was not measured
    it is not known.
    """
    reach = _reach(ua_cluster_thr)
    return [point for curve in curves_of(points, ug1_cluster_thr).values()
            for level in levels
            if (point := curve_point_at(curve, level, reach)) is not None]


def fill_along_ua(ua_vals: Sequence[float],
                  grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Give every row of a grid — a curve along Ua — a value at each
    column between its measured cells: the straight line between the
    two measured cells around it. Returns ``(filled, measured)``, the
    second marking the cells that were measured.

    The columns of a grid are every anode voltage any curve was
    measured at, and a curve is seldom measured at all of them: a scan
    ends a curve short of a limit at a voltage of its own, a refined
    curve carries points the others do not. Without the line a curve
    shows a hole at each voltage that is another's. Past its ends a row
    stays empty.
    """
    measured = ~np.isnan(grid)
    filled = np.array(grid, dtype=float)
    ua = np.asarray(ua_vals, dtype=float)
    for row in range(filled.shape[0]):
        columns = np.flatnonzero(measured[row])
        if len(columns) < 2:
            continue
        inside = np.arange(columns[0], columns[-1] + 1)
        filled[row, inside] = np.interp(
            ua[inside], ua[columns], filled[row, columns])
    return filled, measured


# ── Geometry of a map drawn from a grid ────────────────────────────

# Corners of a grid cell in the order its edges are walked.
_CELL_CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))
# How the four crossings of a saddle cell (edges 0..3) are joined: the
# corners above the level through the middle of the cell, or apart.
_SADDLE_JOINED = ((0, 1), (2, 3))
_SADDLE_APART = ((3, 0), (1, 2))


# Columns of the raster a map with uneven cells is drawn on, to its
# narrowest cell: an edge between two cells then stands within a
# sixteenth of that cell of where it belongs.
RASTER_PER_CELL = 8
RASTER_MAX_COLUMNS = 4096
# Cells are of one width when they agree to this share of it.
_EVEN_CELLS_RTOL = 1e-6


def cell_edges(nodes: Sequence[float], lone_step: float = 0.0) -> np.ndarray:
    """Edges of the cells a map draws around ``nodes`` (one more value
    than there are nodes): halfway between neighbours, and as far past
    each end node as the nearest edge stands before it.

    A node is the voltage a cell was measured at, so it has to stand in
    the middle of its cell. An image stretched from the first node to
    the last draws every cell off its voltage — by half a step at the
    ends of an even grid, by several steps where a scan carries extra
    points between its steps or lacks one. ``lone_step`` is the width
    of a single node, which has no neighbour to tell it by.
    """
    values = np.asarray(nodes, dtype=float)
    if len(values) == 1:
        return np.array([values[0] - lone_step / 2.0,
                         values[0] + lone_step / 2.0])
    inner = (values[:-1] + values[1:]) / 2.0
    return np.concatenate(([2.0 * values[0] - inner[0]], inner,
                           [2.0 * values[-1] - inner[-1]]))


def raster_cells(edges: np.ndarray) -> np.ndarray:
    """Which cell each column of an even raster stretched over ``edges``
    shows (the raster is what an image is).

    Cells of one width take a column each — the raster is the grid.
    Uneven cells are drawn on a finer raster, ``RASTER_PER_CELL``
    columns to the narrowest of them, so that every cell keeps its own
    place and its own width.
    """
    widths = np.diff(edges)
    cells = len(widths)
    if np.allclose(widths, widths[0], rtol=_EVEN_CELLS_RTOL, atol=0.0):
        return np.arange(cells)
    span = float(edges[-1] - edges[0])
    columns = int(min(RASTER_MAX_COLUMNS,
                      np.ceil(span / widths.min() * RASTER_PER_CELL)))
    centres = edges[0] + (np.arange(columns) + 0.5) * span / columns
    return np.clip(np.searchsorted(edges, centres, side="right") - 1,
                   0, cells - 1)


def percentile_levels(
    grid: np.ndarray, percentiles: Tuple[float, float],
) -> Optional[Tuple[float, float]]:
    """Ends of the colour scale of a map: the given percentiles of the
    values it holds (NaN cells apart). None for a map without values."""
    values = np.asarray(grid, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    low, high = np.percentile(values, percentiles)
    return float(low), float(high)


def iso_segments(grid: np.ndarray, level: float) -> np.ndarray:
    """Segments of the line ``grid == level`` (marching squares).

    The result has the shape ``(n, 2, 2)``: n segments, two ends each,
    an end given in the index coordinates of ``grid`` (node ``[i, j]``
    stands at ``(i, j)``).

    A cell with a node that carries no value gives no segment. Where
    nothing was measured the line has nowhere to run — and a comparison
    with NaN would take the edge of the data for a crossing of the
    level, with ends at NaN that a plot joins by straight strokes.
    """
    grid = np.asarray(grid, dtype=float)
    segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for i in range(grid.shape[0] - 1):
        for j in range(grid.shape[1] - 1):
            corners = [(i + di, j + dj) for di, dj in _CELL_CORNERS]
            values = [grid[corner] for corner in corners]
            if not np.all(np.isfinite(values)):
                continue
            above = [value >= level for value in values]
            if all(above) or not any(above):
                continue
            crossings: List[Tuple[float, float]] = []
            for a in range(len(corners)):
                b = (a + 1) % len(corners)
                if above[a] == above[b]:
                    continue
                along = (level - values[a]) / (values[b] - values[a])
                crossings.append((
                    corners[a][0] + along * (corners[b][0] - corners[a][0]),
                    corners[a][1] + along * (corners[b][1] - corners[a][1])))
            if len(crossings) == 2:
                segments.append((crossings[0], crossings[1]))
                continue
            middle_above = sum(values) / len(values) >= level
            pairs = _SADDLE_JOINED if middle_above == above[0] else _SADDLE_APART
            for a, b in pairs:
                segments.append((crossings[a], crossings[b]))
    return np.array(segments, dtype=float).reshape(-1, 2, 2)


def _cells(points: Sequence[Dict], ua_vals: List[float],
           ug1_vals: List[float]) -> Dict[Tuple[int, int], List[Dict]]:
    """The points of every cell of a grid by its row (``ug1_vals``) and its
    column (``ua_vals``): those nearest to the voltage of the column. A curve
    may have another point beside it, a short step off, whose current is of
    another voltage; readings as near as one another are of one place."""
    rows = {level: row for row, level in enumerate(ug1_vals)}
    columns = {level: column for column, level in enumerate(ua_vals)}
    grid = _level_of_each({round(p["ug1"], UG1_ROUND) for p in points}, ug1_vals)
    anode = _level_of_each({round(p["ua"], UA_ROUND) for p in points}, ua_vals)
    nearest: Dict[Tuple[int, int], float] = {}
    cells: Dict[Tuple[int, int], List[Dict]] = {}
    for p in points:
        level = anode[round(p["ua"], UA_ROUND)]
        cell = rows[grid[round(p["ug1"], UG1_ROUND)]], columns[level]
        off = round(abs(p["ua"] - level), UA_ROUND)
        if cell not in nearest or off < nearest[cell]:
            nearest[cell], cells[cell] = off, [p]
        elif off == nearest[cell]:
            cells[cell].append(p)
    return cells


# Fewer readings than this make no grid of slopes.
_LEAST_READINGS_OF_A_GRID = 4


class _Layout(NamedTuple):
    """Where the readings of a measurement stand in a grid: the voltages of its
    columns and of its rows, and the readings of each cell (:func:`_cells`)."""

    ua_vals: List[float]
    ug1_vals: List[float]
    cells: Dict[Tuple[int, int], List[Dict]]

    def grid_of(self, value: Callable[[List[Dict]], float]) -> np.ndarray:
        """A grid of ``value`` of the readings of each cell, NaN in an empty one."""
        grid = np.full((len(self.ug1_vals), len(self.ua_vals)), np.nan)
        for cell, readings in self.cells.items():
            grid[cell] = value(readings)
        return grid


def _laid_out(
    points: List[Dict], ug1_cluster_thr: float, ua_cluster_thr: float,
) -> Optional[_Layout]:
    """``None`` - fewer than two voltages of the anode or of the grid."""
    ua_vals = anode_nominals(points, ua_cluster_thr)
    ug1_vals = grid_nominals(points, ug1_cluster_thr)
    if len(ua_vals) < 2 or len(ug1_vals) < 2:
        return None
    return _Layout(ua_vals, ug1_vals, _cells(points, ua_vals, ug1_vals))


def _last_current(readings: List[Dict]) -> float:
    return readings[-1]["ia"]


def _mean_current(readings: List[Dict]) -> float:
    return sum(p["ia"] for p in readings) / len(readings)


def build_ia_grid(
    subset: List[Dict],
    ug1_cluster_thr: float = UG1_CLUSTER_THR,
    ua_cluster_thr: float = UA_CLUSTER_THR,
) -> Optional[Dict]:
    """Build an Ia grid from a Ug2-filtered point subset.

    Returns ``{"ua_vals", "ug1_vals", "ia_grid", "measured",
    "coarse_from_ma"}`` or
    ``None`` if insufficient data.  *ia_grid* shape is ``(n_ug1, n_ua)``;
    a curve carries a value at every column between its measured points
    (:func:`fill_along_ua`), *measured* marks the cells it was measured
    at, *coarse_from_ma* — :func:`coarse_readings_from`.
    """
    layout = (_laid_out(subset, ug1_cluster_thr, ua_cluster_thr)
              if len(subset) >= _LEAST_READINGS_OF_A_GRID else None)
    if layout is None:
        return None
    ia_grid, measured = fill_along_ua(layout.ua_vals, layout.grid_of(_last_current))
    return {"ua_vals": layout.ua_vals, "ug1_vals": layout.ug1_vals,
            "ia_grid": ia_grid, "measured": measured,
            "coarse_from_ma": coarse_readings_from(subset)}


# so many readings of the upper range tell a file of tenths, where most of them
# are on whole tenths, from a file of hundredths, which has one in ten there
_COARSE_READINGS_TO_TELL = 5
# how close to a whole tenth a reading stored as a decimal number is
_ON_A_TENTH = 1e-6


def coarse_readings_from(points: Sequence[Dict]) -> Optional[float]:
    """The anode current from which the readings of a measurement come
    in tenths of a milliamp instead of hundredths — a file written
    before the firmware gave hundredths on its upper range. ``None``:
    the readings are fine all the way up, or too few of them lie on the
    upper range to tell. (Such a file has a reading between two tenths here
    and there: a point taken again is the mean of its readings. Asked of every
    reading, one in eight hundred passed the file for a fine one, and its map
    filled with the noise of tenths.)"""
    upper = [point["ia"] for point in points
             if point.get("ia", 0.0) > IA_COARSE_FROM_MA]
    if len(upper) < _COARSE_READINGS_TO_TELL:
        return None
    on_a_tenth = sum(
        abs(ia / IA_COARSE_SCALE - round(ia / IA_COARSE_SCALE)) < _ON_A_TENTH
        for ia in upper)
    return IA_COARSE_FROM_MA if 2 * on_a_tenth > len(upper) else None


def build_ia_grid_averaged(
    subset: List[Dict],
    ug1_cluster_thr: float = UG1_CLUSTER_THR,
    ua_cluster_thr: float = UA_CLUSTER_THR,
) -> Optional[Dict]:
    """Like :func:`build_ia_grid` but averages duplicate entries.

    Used by contour rendering where multiple points may map to the same cell.
    Returns ``{"ua_vals", "ug1_vals", "ia_grid", "measured"}`` or
    ``None``; filled along Ua like :func:`build_ia_grid`.
    """
    layout = _laid_out(subset, ug1_cluster_thr, ua_cluster_thr) if subset else None
    if layout is None:
        return None
    ia_grid, measured = fill_along_ua(layout.ua_vals, layout.grid_of(_mean_current))
    return {"ua_vals": layout.ua_vals, "ug1_vals": layout.ug1_vals,
            "ia_grid": ia_grid, "measured": measured}


def _steps_along_ua(
    ua_vals: Sequence[float], ia_grid: np.ndarray,
    measured: Optional[np.ndarray], coarse_from_ma: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the slope of a curve between two columns is read off: the step of
    its current (mA, the sign kept), the step of its voltage (V) and the count
    the current is read in (mA). Shape ``(n_ug1, n_ua-1)``; NaN where the
    curve does not reach. ``measured``, ``coarse_from_ma`` — see
    :func:`compute_gm_rp_grids`."""
    n_ug1, n_ua = ia_grid.shape
    current, voltage, count = (np.full((n_ug1, n_ua - 1), np.nan) for _ in range(3))
    for i in range(n_ug1):
        own = None if measured is None else np.flatnonzero(measured[i])
        for j in range(n_ua - 1):
            if np.isnan(ia_grid[i, j]) or np.isnan(ia_grid[i, j + 1]):
                continue
            left, right = j, j + 1
            if own is not None:
                # the measured points of this curve around the two columns
                left = own[np.searchsorted(own, j, side="right") - 1]
                right = own[np.searchsorted(own, j + 1, side="left")]
            dua = ua_vals[right] - ua_vals[left]
            if abs(dua) > 0.01:
                current[i, j] = ia_grid[i, right] - ia_grid[i, left]
                voltage[i, j] = dua
                # the coarser of the two readings sets the count
                coarse = (coarse_from_ma is not None
                          and max(ia_grid[i, right], ia_grid[i, left])
                          > coarse_from_ma)
                count[i, j] = IA_COARSE_SCALE if coarse else IA_HW_SCALE
    return current, voltage, count


def _is_resolved(current: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Whether a step of the current is more than its quantisation. (Rounded:
    a step of five counts is not 0.05 in binary.)"""
    return np.round(np.abs(current) / count) > SLOPE_MIN_CURRENT_COUNTS


# Of the curves that carry a current so much has to be without a slope for it to
# be told of.
_UNREAD_TOLD_FROM = 0.1


def steps_too_small_to_read(
    ua_vals: Sequence[float], ia_grid: np.ndarray,
    measured: Optional[np.ndarray] = None, coarse_from_ma: Optional[float] = None,
) -> Tuple[float, ...]:
    """The steps of the current between two points, mA, up to which these curves
    have no slope (:func:`compute_gm_rp_grids`), where a good part of them is as
    flat as that: the plateau of a pentode. Two of them where a file reads the
    higher currents in tenths. Empty — their slopes are read, but for those by the
    cut-off: there is no current there to look for one in."""
    current, _voltage, count = _steps_along_ua(ua_vals, ia_grid, measured, coarse_from_ma)
    carries = np.minimum(ia_grid[:, :-1], ia_grid[:, 1:]) / count >= FLAT_CURVE_MIN_COUNTS
    flat = carries & ~_is_resolved(current, count)
    if flat.sum() <= _UNREAD_TOLD_FROM * carries.sum():
        return ()
    return tuple(SLOPE_MIN_CURRENT_COUNTS * step for step in np.unique(count[flat]).tolist())


def _gm_grid(ug1_vals: Sequence[float], ia_grid: np.ndarray) -> np.ndarray:
    """Gm between two grid levels, see :func:`compute_gm_rp_grids`."""
    n_ug1, n_ua = ia_grid.shape
    gm_grid = np.full((n_ug1 - 1, n_ua), np.nan)
    for j in range(n_ua):
        for i in range(n_ug1 - 1):
            ia0, ia1 = ia_grid[i, j], ia_grid[i + 1, j]
            dug1 = ug1_vals[i + 1] - ug1_vals[i]
            if not np.isnan(ia0) and not np.isnan(ia1) and abs(dug1) > 0.01:
                gm_grid[i, j] = abs((ia1 - ia0) / dug1)
    return gm_grid


def compute_gm_rp_grids(
    ua_vals: Sequence[float],
    ug1_vals: Sequence[float],
    ia_grid: np.ndarray,
    measured: Optional[np.ndarray] = None,
    coarse_from_ma: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Gm and Rp grids from an Ia grid via finite differences.

    Returns ``(gm_grid, rp_grid)`` where:

    * ``gm_grid`` shape ``(n_ug1-1, n_ua)`` — Gm = |dIa/dUg1| in mA/V
    * ``rp_grid`` shape ``(n_ug1, n_ua-1)`` — Rp = 1/(dIa/dUa) in kΩ, of a
      curve that rises there: where the current falls with the anode voltage
      (the kink of a tetrode, a drift of the reading) the tube has no
      resistance to show, and its magnitude read as an ordinary one

    An Rp cell carries a value only where the current step behind it is
    more than ``SLOPE_MIN_CURRENT_COUNTS`` counts of the reading: below
    that it is the quantisation of the reading that is divided into the
    voltage step, and towards cut-off the map fills with megohms the
    tube does not have.

    ``measured`` marks the cells of a grid filled along Ua that were
    measured (:func:`fill_along_ua`). The slope of a curve between two
    columns is then that of the line between its two MEASURED points
    around them, and it is their current step that has to be resolved:
    the step between two columns of one such line is as small as the
    columns are close, whatever was measured.

    ``coarse_from_ma`` — the current from which the readings behind the
    grid come in tenths of a milliamp (:func:`coarse_readings_from`): a
    count is ten times larger there, and so is the step that resolves a
    slope. Counted in hundredths, half the cells of such a file passed
    on a step of one to five of its real counts, and the map showed
    bands of 20 / 25 / 33 / 50 / 100 kOhm.
    """
    current, voltage, count = _steps_along_ua(
        ua_vals, ia_grid, measured, coarse_from_ma)
    rp_grid = np.full(current.shape, np.nan)
    told = _is_resolved(current, count) & (current * voltage > 0.0)
    rp_grid[told] = voltage[told] / current[told]
    return _gm_grid(ug1_vals, ia_grid), rp_grid


def slopes_at_the_centres(
    ua_vals: Sequence[float],
    ug1_vals: Sequence[float],
    ia_grid: np.ndarray,
    measured: Optional[np.ndarray] = None,
    coarse_from_ma: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gm and Rp at one point — the centre of a cell between two grid
    levels and two anode voltages, shape ``(n_ug1-1, n_ua-1)``: the two that
    mu is the product of. (The Rp of the lower level times the Gm between two
    levels is the mu of no point — too high by a tenth at a step of one volt
    of the grid and by a third at two, the more the closer to cut-off.)

    Gm is the mean of the two columns of the cell, Rp the inverse of the mean
    SLOPE of its two curves — the slope of the current itself, which is what
    runs evenly between two levels. It has a value where the current steps of
    the two curves TOGETHER are resolved (see :func:`compute_gm_rp_grids`; by
    the coarser of their counts) — and each of them apart, unless both curves
    carry a current whose step is too small to be read because they are flat
    (``FLAT_CURVE_MIN_COUNTS``): asked of each of them everywhere, that leaves
    two fifths of the map of a pentode empty, and the rest is the noisier half.
    """
    gm_grid = _gm_grid(ug1_vals, ia_grid)
    gm_mid = (gm_grid[:, :-1] + gm_grid[:, 1:]) / 2.0
    current, voltage, count = _steps_along_ua(
        ua_vals, ia_grid, measured, coarse_from_ma)
    rp_mid = np.full(gm_mid.shape, np.nan)
    least = np.minimum(ia_grid[:, :-1], ia_grid[:, 1:]) / count
    read = _is_resolved(current, count) | (least >= FLAT_CURVE_MIN_COUNTS)
    told = (~np.isnan(gm_mid) & read[:-1] & read[1:]
            & _is_resolved(current[:-1] + current[1:],
                           np.maximum(count[:-1], count[1:])))
    slope = (current[:-1] / voltage[:-1] + current[1:] / voltage[1:]) / 2.0
    # (a curve that falls has no Rp to show: compute_gm_rp_grids)
    told &= slope > 0.0
    rp_mid[told] = 1.0 / slope[told]
    gm_mid[~told] = np.nan
    return gm_mid, rp_mid


def build_pa_grid(
    subset: List[Dict],
    ug1_cluster_thr: float = UG1_CLUSTER_THR,
    ua_cluster_thr: float = UA_CLUSTER_THR,
) -> Optional[Dict]:
    """Build a Pa = Ua*Ia/1000 grid (watts).

    Returns ``{"ua_vals", "ug1_vals", "pa_grid", "measured"}`` or
    ``None``. Between the measured points of a curve the power is that
    of the current on the line between them (:func:`fill_along_ua`) at
    the voltage of the column.
    """
    layout = (_laid_out(subset, ug1_cluster_thr, ua_cluster_thr)
              if len(subset) >= _LEAST_READINGS_OF_A_GRID else None)
    if layout is None:
        return None
    pa_grid = layout.grid_of(
        lambda readings: readings[-1]["ua"] * readings[-1]["ia"] / MW_PER_W)
    ia_grid, measured = fill_along_ua(layout.ua_vals, layout.grid_of(_last_current))
    between = ~measured & ~np.isnan(ia_grid)
    pa_grid[between] = (np.asarray(layout.ua_vals, dtype=float)[np.newaxis, :]
                        * ia_grid / MW_PER_W)[between]
    return {"ua_vals": layout.ua_vals, "ug1_vals": layout.ug1_vals,
            "pa_grid": pa_grid, "measured": measured}
