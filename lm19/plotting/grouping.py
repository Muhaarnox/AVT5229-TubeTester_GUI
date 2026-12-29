"""Grouping and CurveData builders for snap-to-curve markers.

Extracts clustering, grouping, and CurveData construction from PlotRenderer
so the logic is testable without Qt.

Re-exports ``cluster_nominal`` and ``nominal_key`` from :mod:`.grids` for
convenience.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from statistics import median_low
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from lm19.plotting.grids import (
    cluster_nominal,
    clustered_levels,
    GridSteps,
    UA_SPREADS_V,
    grid_level_names,
    grid_nominals,
    nominal_key,
    screen_nominal_of,
    screen_nominals,
)
from lm19.curve_data import CurveData, curve_through
from lm19.constants import (
    GRID_LEVEL_SPREAD_V,
    UA_ROUND,
    UG1_CLUSTER_THR,
    UG1_ROUND,
    UG2_CLUSTER_THR,
    UG2_ROUND,
)
from lm19.protocol import UG2_RESOLUTION_V

# ── module local constants ──
# How far apart readings are still taken for one level: first as the plots
# take them, then no farther than the readings of one setpoint wander.
_UG1_SPREADS = (UG1_CLUSTER_THR, GRID_LEVEL_SPREAD_V)
_UG2_SPREADS = (UG2_CLUSTER_THR, UG2_RESOLUTION_V / 2)


def build_curves_2d(
    points: List[Dict],
    track_sids: Optional[Collection[object]] = None,
    series_labels: Optional[Mapping[object, str]] = None,
    ug1_cluster_thr: float = UG1_CLUSTER_THR,
    ug2_cluster_thr: float = UG2_CLUSTER_THR,
    grid_steps: Optional[Mapping[object, GridSteps]] = None,
) -> List[CurveData]:
    """Build CurveData list from 2D plot points, grouped by (Ug1, Ug2, series).

    *track_sids* — set of series_id values where Ug2 tracks Ua (triode /
    triode-connected).  Their screen tells no curve from another: all points
    of a grid level are one curve, and it is of no screen level.
    *grid_steps* — what the runs of the series set the grid to, of those
    whose record says it.
    """
    if not points:
        return []
    by_series: Dict[object, List[Dict]] = {}
    for p in points:
        by_series.setdefault(p.get("series_id", 0), []).append(p)
    ug2_noms = screen_nominals(points, ug2_cluster_thr)

    groups: Dict[Tuple, List[Dict]] = {}
    for sid, of_series in by_series.items():
        # (the levels of one tube: those of another stand elsewhere)
        ug1_noms = grid_nominals(of_series, ug1_cluster_thr)
        names = grid_level_names(of_series, ug1_noms, (grid_steps or {}).get(sid))
        for p in of_series:
            ug1 = names[nominal_key(round(p.get("ug1", 0.0), UG1_ROUND), ug1_noms)]
            level = (None if sid in (track_sids or ())
                     else screen_nominal_of(p, ug2_noms))
            groups.setdefault((sid, ug1, level), []).append(p)

    curves: List[CurveData] = []
    for (sid, ug1, level), of_curve in groups.items():
        curve = curve_through(of_curve, ug1)
        if curve is None:
            continue
        curve.label = _name_of_a_series(sid, series_labels or {}, of_curve)
        curve.extra = {"series_id": sid, **curve.extra}
        curve.screen_level = level
        curves.append(curve)
    return curves


def _name_of_a_series(
    sid: object, series_labels: Mapping[object, str], points: Sequence[Dict],
) -> str:
    """What the curves of a series are called: its label without the grid level
    it may name, else the tube of its points."""
    if sid is None or sid == "":
        return ""
    label = series_labels.get(sid, "")
    if label:
        return label.split(" Ug1=")[0]
    first = min(points, key=lambda p: p["ua"])
    lamp_type = first.get("lamp_type", "")
    return f"{lamp_type}/{first.get('lamp_id', '')}" if lamp_type else f"#{sid}"


@dataclass(frozen=True)
class LevelTable:
    """The readings of a scan at one screen voltage by the levels of the
    anode and of the grid they were taken at: ``cells[(ug1, ua)]``."""

    ug2: Optional[float]            # None: no screen on a supply of its own
    ua: Tuple[float, ...]
    ug1: Tuple[float, ...]
    cells: Dict[Tuple[float, float], List[Dict]]

    @property
    def shared_cells(self) -> int:
        """The cells more than one reading stands in."""
        return sum(1 for readings in self.cells.values() if len(readings) > 1)


def _names_of_levels(readings: Sequence[float], spread: float) -> Dict[float, float]:
    """The level of each reading, by the name the level goes by: the one of
    its readings in the middle of them."""
    nominals = cluster_nominal(sorted(set(readings)), threshold=spread)
    levels: Dict[float, List[float]] = {}
    for reading in readings:
        levels.setdefault(nominal_key(reading, nominals), []).append(reading)
    names: Dict[float, float] = {}
    for of_level in levels.values():
        names.update(dict.fromkeys(of_level, median_low(of_level)))
    return names


def _level_table(points: Sequence[Dict], ug2: Optional[float]) -> LevelTable:
    table = LevelTable(ug2, (), (), {})
    for ua_spread, ug1_spread in product(UA_SPREADS_V, _UG1_SPREADS):
        ua = _names_of_levels([round(p["ua"], UA_ROUND) for p in points], ua_spread)
        ug1 = _names_of_levels([round(p["ug1"], UG1_ROUND) for p in points], ug1_spread)
        cells: Dict[Tuple[float, float], List[Dict]] = {}
        for p in points:
            key = ug1[round(p["ug1"], UG1_ROUND)], ua[round(p["ua"], UA_ROUND)]
            cells.setdefault(key, []).append(p)
        table = LevelTable(ug2, tuple(sorted(set(ua.values()))),
                           tuple(sorted(set(ug1.values()))), cells)
        if not table.shared_cells:
            break
    return table


def level_tables(points: Sequence[Dict], own_screen: bool) -> List[LevelTable]:
    """The readings of one measurement by the levels it was scanned at, a
    table for each voltage of a screen on a supply of its own
    (``own_screen``), a single one for a tube without: a screen that follows
    the anode reads another voltage at every point.

    Levels, not readings: those of one setpoint differ by their noise, and an
    instrument may read the same 250 V as 249 on one curve and as 250 on the
    next. They are told apart as the curves of the plots are — and where that
    puts two readings into one cell, it took two levels for one (a grid
    stepped by 0.2 V): then closer. Readings that share a cell all the same
    are repeated ones.
    """
    if not own_screen:
        return [_level_table(points, None)] if points else []
    tables: List[LevelTable] = []
    for spread in _UG2_SPREADS:
        levels = clustered_levels(
            (round(p.get("ug2", 0.0), UG2_ROUND) for p in points), spread,
            setting_step=UG2_RESOLUTION_V)
        at_level: Dict[float, List[Dict]] = {level: [] for level in levels}
        for p in points:
            at_level[nominal_key(p.get("ug2", 0.0), levels)].append(p)
        tables = [_level_table(of_level, level)
                  for level, of_level in at_level.items() if of_level]
        if not any(table.shared_cells for table in tables):
            break
    return tables
