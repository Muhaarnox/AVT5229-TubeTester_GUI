"""The points of the 2D plot grouped into its curves: once for a set of points,
however often it is drawn."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Dict, Iterator, List, Mapping, Optional, Tuple

from lm19.constants import GRID_STANDS_WITHIN_V
from lm19.curve_data import CurveData
from lm19.plotting.grids import (
    GridSteps,
    cluster_nominal,
    grid_level_names,
    grid_nominals,
    nominal_key,
)


def _screen_levels(points: List[Dict], threshold: float) -> List[float]:
    return cluster_nominal(sorted({round(p.get("ug2", 0.0), 2) for p in points}),
                           threshold=threshold)


@dataclass(frozen=True)
class SeriesCurves:
    """The curves of one series over the anode voltage, each from the lowest
    voltage up: by their grid level alone (``by_grid``) and by their screen
    level too (``by_grid_and_screen``; empty where the series was not parted by
    it). ``grid_names`` - what the grid levels are called."""

    grid_levels: List[float]
    grid_names: Dict[float, float]
    screens: List[float]
    by_grid: Dict[float, List[Dict]]
    by_grid_and_screen: Dict[Tuple[float, float], List[Dict]]

    @classmethod
    def of(cls, points: List[Dict], ug1_thr: float, ug2_thr: float,
           at_levels: bool = True, run: Optional[GridSteps] = None) -> "SeriesCurves":
        """``at_levels`` False - the screen of the series stood at no level;
        ``run`` - what its grid was set to, where the record says it."""
        grid_levels = grid_nominals(points, ug1_thr)
        screens = _screen_levels(points, ug2_thr)
        by_grid: Dict[float, List[Dict]] = {}
        by_both: Dict[Tuple[float, float], List[Dict]] = {}
        for p in sorted(points, key=lambda p: p["ua"]):
            ug1 = nominal_key(round(p.get("ug1", 0.0), 2), grid_levels)
            ug2 = nominal_key(round(p.get("ug2", 0.0), 2), screens)
            by_grid.setdefault(ug1, []).append(p)
            if at_levels:
                by_both.setdefault((ug1, ug2), []).append(p)
        return cls(grid_levels, grid_level_names(points, grid_levels, run), screens, by_grid, by_both)

    def curves(self, by_screen: bool) -> Iterator[Tuple[float, Optional[float], List[Dict]]]:
        """Each curve from the deepest grid up: its grid level, its screen
        level and its points. Without ``by_screen`` the series is of no screen
        level - a triode, a screen that follows the anode reads another voltage
        at every point - and neither is a curve of it: ``None``."""
        if by_screen:
            for ug1, ug2 in sorted(self.by_grid_and_screen):
                yield ug1, ug2, self.by_grid_and_screen[ug1, ug2]
        else:
            for ug1 in sorted(self.by_grid):
                yield ug1, None, self.by_grid[ug1]


@dataclass(frozen=True)
class Groups2D:
    """The curves of the ``points``: of the current ``scan`` (``None`` - there
    is none among them) and of each series ``beside`` it; ``screens_beside`` -
    the screen levels of those that stood at levels, one list for all of them;
    ``marked`` - every curve as the marker reads it."""

    points: List[Dict]
    count: int
    scan: Optional[SeriesCurves]
    beside: Dict[int, SeriesCurves]
    screens_beside: List[float]
    marked: List[CurveData]

    @classmethod
    def of(cls, points: List[Dict], following: Collection[int], marked: List[CurveData],
           ug1_thr: float, ug2_thr: float, grid_steps: Mapping[int, GridSteps]) -> "Groups2D":
        """``following`` - the series of no screen level of their own. (Whether
        the scan is one of them is asked at every drawing: before a run its mode
        is what the window is set to.) ``grid_steps`` - what the runs of the
        series set the grid to, of those whose record says it."""
        scan = [p for p in points if p.get("series_id") == 0]
        beside: Dict[int, List[Dict]] = {}
        for p in points:
            if p.get("series_id", 0) != 0:
                beside.setdefault(p["series_id"], []).append(p)
        at_levels = [p for sid, of_one in beside.items() if sid not in following for p in of_one]
        return cls(
            points, len(points),
            SeriesCurves.of(scan, ug1_thr, ug2_thr, run=grid_steps.get(0)) if scan else None,
            {sid: SeriesCurves.of(of_one, ug1_thr, ug2_thr, sid not in following, grid_steps.get(sid))
             for sid, of_one in beside.items()},
            _screen_levels(at_levels, ug2_thr), marked)

    def of_series(self, sid: int) -> Optional[SeriesCurves]:
        return self.scan if sid == 0 else self.beside.get(sid)

    def name_at(self, sid: int, volts: float) -> Optional[float]:
        """What the curve of a series at this grid voltage is called; ``None`` -
        it has none there."""
        curves = self.of_series(sid)
        if curves is None or not curves.grid_levels:
            return None
        level = nominal_key(volts, curves.grid_levels)
        return curves.grid_names.get(level) if abs(level - volts) <= GRID_STANDS_WITHIN_V else None

    def are_of(self, points: List[Dict]) -> bool:
        """They are the curves of this very list. (Of the list itself, which is
        held here: another one, made at the address of a list that is gone, was
        taken for it - and one lamp was drawn by the curves of another.)"""
        return self.points is points and self.count == len(points)
