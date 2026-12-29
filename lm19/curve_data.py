"""Pure-data curve helpers used by CurveMarker (UI) and pure logic.

No Qt / pyqtgraph dependency — safe to import from anywhere in ``lm19/``.
The interactive ``CurveMarker`` widget that consumes these structures lives
in ``app/curve_marker.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lm19.constants import UG1_CLUSTER_THR, UG1_ROUND, UG2_CLUSTER_THR
from lm19.label_formats import curve_end_label
from lm19.measurements import is_ug2_track_mode
# (the Compare tab takes these two from here as well)
from lm19.plotting.grids import cluster_nominal as _cluster_nominal, nominal_key as _nominal_key
from lm19.plotting.grids import (
    grid_level_names,
    grid_nominals,
    reads_a_screen,
    screen_nominal_of,
    screen_nominals,
)


@dataclass
class CurveData:
    """One curve for a marker to snap to.

    Attributes:
        x:     sorted array of X values (e.g. Ua or Ug1)
        y:     corresponding Y values (e.g. Ia or Ig2)
        label: curve identifier shown in tooltip (e.g. "Ug1 -2.0 V")
        extra: additional interpolatable arrays, e.g. {"Ig2": np.array}, and
            what tells the series the curve is of
        screen_level: the screen voltage the curve was taken at, where that is
            a level of its own; None for a tube without a screen and for one
            whose screen follows the anode - no level of the plot is theirs
    """
    x: np.ndarray
    y: np.ndarray
    label: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)
    screen_level: Optional[float] = None


# The quantities of the plots. The words stand in the lists of the window and
# in the box beside a marker, name what a curve carries along, and are
# compared by the code that draws: one it does not know is an empty plot or
# a line missing from the box.
CURVE_GM = "Gm"
CURVE_RP = "Rp"
CURVE_MU = "mu"
CURVE_IA = "Ia"
CURVE_IG2 = "Ig2"
CURVE_PA = "Pa"
CURVE_PG2 = "Pig2"
CURVE_IA_PER_IG2 = "Ia/Ig2"
CURVE_UA = "Ua"
CURVE_UG1 = "Ug1"
CURVE_UG2 = "Ug2"
# What the Curves plot draws over its axis, in the order of its list
CURVE_QUANTITIES = (CURVE_GM, CURVE_RP, CURVE_MU, CURVE_IA, CURVE_IG2,
                    CURVE_PA, CURVE_PG2, CURVE_IA_PER_IG2)
# ... read off the points themselves; the others are slopes of their grid
CURVE_READ_OFF_POINTS = (CURVE_IA, CURVE_IG2, CURVE_PA, CURVE_PG2,
                         CURVE_IA_PER_IG2)
# ... and over which axis
CURVE_ARGUMENTS = (CURVE_UA, CURVE_UG1, CURVE_UG2)


# Predefined field configs for different plot types. (A grid level is written as
# at the end of its curve: to a tenth of a volt -1.25 was "-1.2" there.)
_AS_THE_CURVE_IS_CALLED = {"key": CURVE_UG1, "name": CURVE_UG1, "unit": "V", "fmt": curve_end_label}
FIELDS_2D = {
    "x_name": CURVE_UA, "x_unit": "V", "x_fmt": ".1f",
    "y_name": CURVE_IA, "y_unit": "mA", "y_fmt": ".2f",
    "show_pa": True,
    "extra": [
        _AS_THE_CURVE_IS_CALLED,
        {"key": CURVE_UG2, "name": CURVE_UG2, "unit": "V", "fmt": ".0f"},
        {"key": CURVE_IG2, "name": CURVE_IG2, "unit": "mA", "fmt": ".2f"},
    ],
}
FIELDS_TRANSFER = {
    "x_name": CURVE_UG1, "x_unit": "V", "x_fmt": ".2f",
    "y_name": CURVE_IA, "y_unit": "mA", "y_fmt": ".2f",
    "show_pa": False,
}
FIELDS_COMPARE = {
    "x_name": CURVE_UA, "x_unit": "V", "x_fmt": ".1f",
    "y_name": CURVE_IA, "y_unit": "mA", "y_fmt": ".2f",
    "show_pa": True,
    "extra": [
        _AS_THE_CURVE_IS_CALLED,
        {"key": CURVE_UG2, "name": CURVE_UG2, "unit": "V", "fmt": ".0f"},
        {"key": CURVE_IG2, "name": CURVE_IG2, "unit": "mA", "fmt": ".2f"},
    ],
}


_CURVES_Y_META = {
    CURVE_GM: {"name": "Gm", "unit": "mA/V", "fmt": ".2f"},
    CURVE_RP: {"name": "Rp", "unit": "kΩ", "fmt": ".2f"},
    CURVE_MU: {"name": "μ", "unit": "", "fmt": ".1f"},
    CURVE_IA: {"name": CURVE_IA, "unit": "mA", "fmt": ".2f"},
    CURVE_IG2: {"name": CURVE_IG2, "unit": "mA", "fmt": ".2f"},
    CURVE_PA: {"name": CURVE_PA, "unit": "W", "fmt": ".3f"},
    CURVE_PG2: {"name": "Pig2", "unit": "W", "fmt": ".3f"},
    CURVE_IA_PER_IG2: {"name": "Ia/Ig2", "unit": "", "fmt": ".1f"},
}
_CURVES_X_META = {
    CURVE_UA:  {"name": CURVE_UA,  "unit": "V", "fmt": ".1f"},
    CURVE_UG1: {"name": CURVE_UG1, "unit": "V", "fmt": ".2f"},
    CURVE_UG2: {"name": CURVE_UG2, "unit": "V", "fmt": ".0f"},
}


_ALL_EXTRA = [
    {"key": CURVE_UA,  "name": CURVE_UA,  "unit": "V",  "fmt": ".1f"},
    {"key": CURVE_UG1, "name": CURVE_UG1, "unit": "V",  "fmt": ".2f"},
    {"key": CURVE_UG2, "name": CURVE_UG2, "unit": "V",  "fmt": ".0f"},
    {"key": CURVE_IA,  "name": CURVE_IA,  "unit": "mA", "fmt": ".2f"},
    {"key": CURVE_IG2, "name": CURVE_IG2, "unit": "mA", "fmt": ".2f"},
    {"key": CURVE_PA,  "name": CURVE_PA,  "unit": "W",  "fmt": ".3f"},
]


def build_curves_fields(y_param: str, x_param: str) -> Dict:
    """Build a CurveMarker fields dict for given Curves tab parameters.

    All extra fields are always included; CurveMarker silently skips
    any extras not populated in CurveData.
    """
    ym = _CURVES_Y_META.get(y_param, _CURVES_Y_META[CURVE_IA])
    xm = _CURVES_X_META.get(x_param, _CURVES_X_META[CURVE_UA])
    return {
        "x_name": xm["name"], "x_unit": xm["unit"], "x_fmt": xm["fmt"],
        "y_name": ym["name"], "y_unit": ym["unit"], "y_fmt": ym["fmt"],
        "show_pa": False,
        "extra": list(_ALL_EXTRA),
    }


# ------------------------------------------------------------------
# Standalone curve builders (testable without Qt widgets)
# ------------------------------------------------------------------

DEFAULT_UG1_CLUSTER_THR = UG1_CLUSTER_THR
DEFAULT_UG2_CLUSTER_THR = UG2_CLUSTER_THR


def curve_through(points: List[Dict], ug1: float) -> Optional[CurveData]:
    """The curve Ia(Ua) through the points of one grid level called ``ug1``, with
    the voltages and the screen current it carries along; ``None`` - a single
    point is no curve."""
    if len(points) < 2:
        return None
    points = sorted(points, key=lambda p: p["ua"])

    def along(key: str) -> np.ndarray:
        return np.array([p.get(key, 0.0) for p in points], dtype=float)

    curve = CurveData(
        x=np.array([p["ua"] for p in points], dtype=float),
        y=np.array([p["ia"] for p in points], dtype=float),
        extra={CURVE_UG1: np.full(len(points), ug1, dtype=float)})
    if any(map(reads_a_screen, points)):
        curve.extra[CURVE_UG2] = along("ug2")
    screen_current = along("ig2")
    if np.any(screen_current != 0):
        curve.extra[CURVE_IG2] = screen_current
    return curve


def build_compare_curves(points: List[Dict],
                         ug1_cluster_thr: float = DEFAULT_UG1_CLUSTER_THR,
                         ug2_cluster_thr: float = DEFAULT_UG2_CLUSTER_THR,
                         ) -> List[CurveData]:
    """Build CurveData from compare points grouped by (entry, lamp, ug1, ug2).

    Pure function — no Qt dependency. Used by CompareTab._build_compare_curves.
    Whether the screen of an entry followed its anode is told by its points
    (``_is_track``, off the record of the run), else read off their voltages:
    mixed overlay data works correctly. ``_grid_steps`` of them — what that run
    set the grid to, where its record says it. Uses ``_entry_idx`` to
    distinguish measurements.
    """
    if not points:
        return []

    ug2_noms = screen_nominals(points, ug2_cluster_thr)

    # The entries whose screen followed the anode: it tells no curve from
    # another there.
    of_entry: Dict[int, List[Dict]] = {}
    for p in points:
        of_entry.setdefault(p.get("_entry_idx", 0), []).append(p)
    track_entries = {eidx for eidx, taken in of_entry.items()
                     if (taken[0]["_is_track"] if "_is_track" in taken[0] else is_ug2_track_mode({}, taken))}

    # The grid levels of each: those of another tube stand elsewhere.
    levels: Dict[int, List[float]] = {
        eidx: grid_nominals(taken, ug1_cluster_thr) for eidx, taken in of_entry.items()}
    names = {eidx: grid_level_names(of_entry[eidx], own, of_entry[eidx][0].get("_grid_steps"))
             for eidx, own in levels.items()}

    groups: Dict[Tuple, List[Dict]] = {}
    for p in points:
        eidx = p.get("_entry_idx", 0)
        ug1 = names[eidx][_nominal_key(round(p.get("ug1", 0.0), UG1_ROUND), levels[eidx])]
        ug2 = 0 if eidx in track_entries else screen_nominal_of(p, ug2_noms)
        key = (eidx, p.get("lamp_type", ""), p.get("lamp_id", ""), ug1, ug2)
        groups.setdefault(key, []).append(p)

    curves: List[CurveData] = []
    for (_eidx, lamp_type, lamp_id, ug1, _ug2), of_curve in groups.items():
        curve = curve_through(of_curve, ug1)
        if curve is None:
            continue
        # Label = source name only (Ug1/Ug2 go into extra)
        entry_name = min(of_curve, key=lambda p: p["ua"]).get("_entry_name", "")
        curve.label = entry_name or (f"{lamp_type}/{lamp_id}" if lamp_type else lamp_id)
        curves.append(curve)
    return curves
