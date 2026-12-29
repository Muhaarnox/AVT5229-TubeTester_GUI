"""Export LM19 measurement data to uTracer .utd format.

Generates .utd files compatible with uTracer3 GUI, ExtractModel,
Load Line Tool, and utMax.  Supports output curves I(Va, Vg) and
transfer curves I(Vg, Va), with optional screen current Ig2.

Vs (screen voltage) is encoded in the filename by convention
(e.g. EL84_250.utd → Vs=250V).  Vh is not stored in .utd.

A file holds ONE matrix — a tube at one screen voltage: a scan taken at
several screen voltages is written as several files (``utd_files``).

No Qt dependency — pure business logic, fully testable.
"""


from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from lm19.analysis import snap_grid_levels
from lm19.constants import (
    EPS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE_CONNECTED,
    UG1_ROUND,
    UG2_CLUSTER_THR,
)
from lm19.measurements import is_ug2_track_mode
from lm19.plotting.grids import (
    anode_levels,
    anode_nominals,
    anode_spread_of,
    clustered_levels,
    common_ua_levels,
    has_screen,
    nominal_key,
    recorded_mode_of,
)

log = logging.getLogger(__name__)

# ── module local constants ──
# A screen current below this in every cell: the file gets no Is columns.
_IS_PRESENT_MA = 0.001
# What of a point is read off the screen.
_OF_THE_SCREEN = frozenset({"ug2", "ig2"})
# What the file of a tube without a name is called.
_NAMELESS_TUBE = "unknown"
# Key of the statistics of an export: the points not written into the
# matrix (they stand at an anode voltage of a single curve).
STAT_POINTS_LEFT_OUT = "utd_points_left_out"


@dataclass(frozen=True)
class UtdFile:
    """One .utd file of an export: the points of a tube at one screen
    voltage. ``screen_v`` is ``None`` for a tube with no screen voltage
    of its own — a triode, or a screen that follows the anode."""

    screen_v: Optional[float]
    points: List[Dict]


def points_of_the_matrix(points: List[Dict],
                         ) -> Tuple[List[float], List[Dict], int]:
    """The anode voltages the matrix of a file has, the points that
    stand at them, and how many points are left out.

    A matrix has one cell per curve at every anode voltage it holds, and
    the format has no empty cell. A voltage only one curve was measured
    at — the last point a scan gave it short of a limit, a point refined
    on it alone — would be a row of zeros for every other curve, in the
    middle of what was measured of them. The matrix therefore holds the
    voltages the curves have in common (:func:`common_ua_levels`); a
    point at a voltage of its own is not written into it and is counted.
    Curves that meet at no voltage have nothing in common to stand on:
    their matrix has a row for every voltage, as measured.

    The voltages are the settings of the scan, as in the table of a CSV: a
    tester reads the same 240 V as 239 on one curve and as 240 on the next,
    and told apart, neither was a voltage the curves had in common.
    """
    spread = anode_spread_of(points)
    levels = common_ua_levels(points, spread)
    if levels is None:
        return anode_levels(points, spread), list(points), 0
    kept = [p for p in points
            if levels and abs(p["ua"] - nominal_key(p["ua"], levels))
            <= spread]
    return levels, kept, len(points) - len(kept)


def _screen_follows_anode(points: List[Dict],
                          recorded: Optional[str]) -> bool:
    """The scan was taken with the screen tied to the anode: what the
    run recorded, else what its points show."""
    if recorded == TOPOLOGY_TRIODE_CONNECTED:
        return True
    if recorded == TOPOLOGY_PENTODE:
        return False
    # at a single anode voltage "the screen keeps its distance from the
    # anode" holds for any screen voltage
    return len(anode_nominals(points)) > 1 and is_ug2_track_mode({}, points)


def utd_files(points: List[Dict],
              recorded_mode: Optional[str] = None) -> List[UtdFile]:
    """The files the points of ONE measurement are written as: one per
    screen voltage the scan was taken at, in rising order; a single one
    for a tube without a screen voltage of its own. Written into one
    matrix, the levels of the screen overwrite each other cell by cell.

    ``recorded_mode`` is the mode the run recorded, when the caller
    keeps it beside the points; else the record the points carry, else
    their readings decide."""
    if not points:
        return []
    mode = recorded_mode or recorded_mode_of(points)
    if not has_screen(points, mode):
        # (the tester reads its screen channel all the same: the hundredths of
        # a milliamp on it are no current of this tube, and a file with a
        # column of them comes back as a pentode)
        return [UtdFile(None, [{name: value for name, value in p.items() if name not in _OF_THE_SCREEN}
                               for p in points])]
    if _screen_follows_anode(points, mode):
        return [UtdFile(None, list(points))]
    levels = clustered_levels(
        (p.get("ug2", 0.0) for p in points), UG2_CLUSTER_THR)
    groups: Dict[float, List[Dict]] = {level: [] for level in levels}
    for p in points:
        groups[nominal_key(p.get("ug2", 0.0), levels)].append(p)
    return [UtdFile(level, groups[level]) for level in levels]


def utd_filename(tube_type: str, screen_v: Optional[float]) -> str:
    """Name of a .utd file by the convention of the format:
    ``<tube>_<Vs>.utd`` with a screen voltage, ``<tube>.utd`` without. A
    tube nobody has named has a name all the same: ".utd" is a file with
    none, which a file manager does not show."""
    name = tube_type or _NAMELESS_TUBE
    if screen_v is None:
        return f"{name}.utd"
    return f"{name}_{int(round(screen_v))}.utd"


def utd_matrix_shape(points: List[Dict]) -> Tuple[int, int]:
    """(anode levels, grid levels) of the matrix the points make."""
    if not points:
        return 0, 0
    levels, kept, _left_out = points_of_the_matrix(snap_grid_levels(points))
    grid = {round(p["ug1"], UG1_ROUND) for p in kept}
    return len(levels), len(grid)


# What a .utd file has along its rows: the anode voltage (output curves) or
# the grid bias (transfer curves). The reader keeps the same words.
UTD_OUTPUT = "output"
UTD_TRANSFER = "transfer"
UTD_FORMATS = frozenset({UTD_OUTPUT, UTD_TRANSFER})


def detect_best_format(points: List[Dict]) -> str:
    """Auto-detect whether output or transfer format is better.

    Heuristic: if there are more unique Ua values than unique Ug1
    values, output curves (Va on X) are the natural choice.
    Otherwise transfer curves (Vg on X).

    Returns:
        One of ``UTD_FORMATS``.
    """
    if not points:
        return UTD_OUTPUT
    ua_set = set()
    ug1_set = set()
    for p in points:
        ua_set.add(round(p.get("ua", 0.0), 1))
        ug1_set.add(round(p.get("ug1", 0.0), UG1_ROUND))
    return UTD_OUTPUT if len(ua_set) >= len(ug1_set) else UTD_TRANSFER


def _build_matrix(
    points: List[Dict],
    fmt: str,
) -> Tuple[List[float], List[float], List[List[float]],
           Optional[List[List[float]]], int]:
    """Group points into x_values, step_values, ia_matrix, is_matrix.

    For output:  x = Va (rows), step = Vg (columns).
    For transfer: x = Vg (rows), step = Va (columns).

    Returns:
        (x_values, step_values, ia_matrix, is_matrix_or_None, holes) —
        *holes* counts grid cells with no measured point (written 0.0).

    A cell is a level of the scan, not a rounded reading: the readings
    of one setpoint differ by their noise (25.0 and 25.3 V, -7.05 and
    -7.06 V), and a row or a column per reading is a matrix of holes.
    Several readings of one cell are written as their mean. The anode
    voltages are those the curves share (:func:`points_of_the_matrix`).
    """
    is_output = fmt == UTD_OUTPUT

    anode_levels, points, _left_out = points_of_the_matrix(
        snap_grid_levels(points))
    readings: Dict[Tuple[float, float], List[Dict]] = {}
    for p in points:
        anode = nominal_key(p["ua"], anode_levels)
        grid = round(p["ug1"], UG1_ROUND)
        key = (anode, grid) if is_output else (grid, anode)
        readings.setdefault(key, []).append(p)

    x_values = sorted({key[0] for key in readings})
    step_values = sorted({key[1] for key in readings})

    lookup_ia: Dict[Tuple[float, float], float] = {}
    lookup_ig2: Dict[Tuple[float, float], float] = {}
    has_ig2 = False
    for key, cell in readings.items():
        lookup_ia[key] = sum(p.get("ia", 0.0) for p in cell) / len(cell)
        ig2 = sum(p.get("ig2", 0.0) for p in cell) / len(cell)
        lookup_ig2[key] = ig2
        if abs(ig2) > _IS_PRESENT_MA:
            has_ig2 = True

    ia_matrix: List[List[float]] = []
    is_matrix: List[List[float]] = [] if has_ig2 else None  # type: ignore[assignment]

    holes = 0
    for xv in x_values:
        ia_row: List[float] = []
        is_row: List[float] = []
        for sv in step_values:
            key = (xv, sv)
            if key not in lookup_ia:
                holes += 1
            ia_row.append(lookup_ia.get(key, 0.0))
            if has_ig2:
                is_row.append(lookup_ig2.get(key, 0.0))
        ia_matrix.append(ia_row)
        if has_ig2:
            is_matrix.append(is_row)  # type: ignore[union-attr]

    if holes:
        # A curve cut short leaves the rectangular grid ragged — the
        # missing cells are written as Ia=0.0, which external tools
        # read as real measurements. Count and surface, never silent.
        log.warning(".utd matrix has %d cell(s) without a reading out of "
                    "%d — written as Ia=0.0 (curves cut short)",
                    holes, len(x_values) * len(step_values))

    return x_values, step_values, ia_matrix, is_matrix, holes


def format_utd(
    points: List[Dict],
    *,
    fmt: Optional[str] = None,
    stats: Optional[Dict[str, int]] = None,
) -> str:
    """Format LM19 measurement points as uTracer .utd content.

    Args:
        points: list of dicts with ua, ug1, ug2, ia, ig2, uh, ih.
        fmt: one of ``UTD_FORMATS`` (Va or Vg on X).
             None = auto-detect.

    Returns:
        Complete .utd file content as string.

    Raises:
        ValueError: if points is empty or has no grid.
    """
    if not points:
        raise ValueError("No points to export")

    if fmt is None:
        fmt = detect_best_format(points)

    x_values, step_values, ia_matrix, is_matrix, holes = _build_matrix(
        points, fmt)
    if stats is not None:
        stats["utd_matrix_holes"] = holes
        stats["utd_matrix_cells"] = len(x_values) * len(step_values)
        stats[STAT_POINTS_LEFT_OUT] = points_of_the_matrix(
            snap_grid_levels(points))[2]

    if not x_values or not step_values:
        raise ValueError("Cannot build matrix: no x or step values")

    is_output = fmt == UTD_OUTPUT
    has_is = is_matrix is not None

    lines: List[str] = []

    # --- Line 1: header ---
    if has_is:
        x_label = "Va" if is_output else "Vg"
        lines.append(f"{x_label} (V) Ia (mA) Is (mA) ")
    else:
        x_label = "Va" if is_output else "Vg"
        lines.append(f"{x_label} (V) Ia (mA) ")

    # --- Line 2: stepping values ---
    step_label = "Vg" if is_output else "Va"
    if has_is:
        # Pentode: each step value appears twice (Ia + Is columns)
        parts = []
        for sv in step_values:
            tag = f" {step_label} = {_fmt_voltage(sv)} V"
            parts.append(tag)
            parts.append(tag)
        lines.append(" ".join(parts))
    else:
        parts = [f" {step_label} = {_fmt_voltage(sv)} V" for sv in step_values]
        lines.append("  ".join(parts))

    # --- Lines 3+: data rows ---
    for x_idx, xv in enumerate(x_values):
        tokens = [_fmt_voltage(xv)]
        if has_is:
            for s_idx in range(len(step_values)):
                tokens.append(_fmt_current(ia_matrix[x_idx][s_idx]))
                tokens.append(_fmt_current(is_matrix[x_idx][s_idx]))  # type: ignore[index]
        else:
            for s_idx in range(len(step_values)):
                tokens.append(_fmt_current(ia_matrix[x_idx][s_idx]))
        lines.append(" ".join(tokens))

    # Trailing newline
    lines.append("")
    return "\n".join(lines)


def _fmt_voltage(v: float) -> str:
    """Format voltage with enough precision to preserve the value.

    Uses integer format for whole numbers, 1 decimal for .X values,
    2 decimals for .XX values (e.g. Vg steps of 0.25V).
    """
    if v == int(v):
        return str(int(v))
    # Check if 1 decimal is enough
    rounded_1 = round(v, 1)
    if abs(v - rounded_1) < EPS:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _fmt_current(ma: float) -> str:
    """Format current in mA with 3 decimal places (uTracer convention)."""
    if abs(ma) < 0.0005:
        return "0.000"
    return f"{ma:.3f}"
