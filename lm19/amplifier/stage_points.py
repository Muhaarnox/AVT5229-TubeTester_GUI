"""A point of a stage: where the line of its load meets a curve of its tube.

It is a dict of the drive (``"ug1"``, V), the anode voltage (``"ua"``, V) and the
anode current (``"ia"``, mA). A tube coupled to its stage by a winding, a series
resistor or its load has more to tell of it (``COUPLED_POINT_KEYS``).

Pure logic; no Qt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, List, Optional

import numpy as np

from lm19.amplifier.constants import UG1_MATCH_TOLERANCE_V
from lm19.amplifier.loadlines import LoadLine

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol


# An intersection point is {"ug1", "ua", "ia"}. For a model coupled
# through transformer windings two more keys appear: the tube then
# delivers a different current to the load than its anode carries, and
# the drive voltage in "ug1" is no longer the grid-to-cathode voltage.
KEY_LOAD_CURRENT = "il"
KEY_GRID_CATHODE = "ugk"
# Screen-to-cathode voltage at the point: present when the screen is
# tied to a winding and therefore leaves its supply voltage.
KEY_SCREEN_CATHODE = "ug2k"
COUPLED_POINT_KEYS = (KEY_LOAD_CURRENT, KEY_GRID_CATHODE, KEY_SCREEN_CATHODE)


def signal_current(p: Dict) -> float:
    """Current an intersection point delivers to the load (mA).

    The signal a stage produces is its load current. For a bare tube
    that is the anode current; a coupled model stores it separately.
    """
    return p.get(KEY_LOAD_CURRENT, p["ia"])


def grid_cathode_voltage(p: Dict) -> float:
    """Grid-to-cathode voltage at an intersection point (V): the drive
    voltage itself unless a cathode winding stands between them."""
    return p.get(KEY_GRID_CATHODE, p["ug1"])


def _grid_voltage_array(
    model: "TubeModelProtocol", ua: np.ndarray, ug1: np.ndarray,
) -> np.ndarray:
    """Grid-to-cathode voltage of ``model`` for drive voltages ``ug1``."""
    fn = getattr(model, "grid_voltage", None)
    if fn is None:
        return np.asarray(ug1, dtype=float)
    return np.broadcast_to(
        np.asarray(fn(ua, ug1), dtype=float), np.shape(ua))


def _screen_voltage_array(
    model: "TubeModelProtocol", ua: np.ndarray, ug1: np.ndarray,
) -> Optional[np.ndarray]:
    """Screen-to-cathode voltage of a model whose screen moves — with
    the anode (a tap) or with its own current (a series resistor);
    ``None`` when the screen stays on its supply."""
    if not (getattr(model, "kappa", 0.0)
            or getattr(model, "screen_follows_current", False)):
        return None
    return np.broadcast_to(
        np.asarray(model.screen_voltage(ua, ug1), dtype=float),
        np.shape(ua))


def _store_coupled_keys(
    points: List[Dict],
    model: "TubeModelProtocol",
    ua: np.ndarray,
    ug1: np.ndarray,
    il: np.ndarray,
) -> None:
    """Add to solved ``points`` what a coupled stage needs beyond the
    anode current: the load current and the actual electrode voltages."""
    ugk = _grid_voltage_array(model, ua, ug1)
    ug2k = _screen_voltage_array(model, ua, ug1)
    for k, p in enumerate(points):
        p[KEY_LOAD_CURRENT] = float(il[k])
        p[KEY_GRID_CATHODE] = float(ugk[k])
        if ug2k is not None:
            p[KEY_SCREEN_CATHODE] = float(ug2k[k])


def _refer_to_drive(
    points: List[Dict], load_line: LoadLine,
    rest_ua: Optional[float] = None,
) -> None:
    """Turn points found on MEASURED curves into points of the stage.

    A measured curve belongs to a grid-to-cathode voltage. In a stage
    whose cathode sits on a winding the drive that puts the grid there
    is higher by the cathode voltage: ``"ug1"`` becomes that drive, the
    measured level stays as the grid-to-cathode voltage. A line without
    cathode feedback leaves the points alone.

    The cathode voltage is counted from the supply — or, for a line
    with ``feedback_at_rest`` (a cathode follower), from the rest point
    ``rest_ua``: there the drive at rest is the grid-to-cathode bias.
    """
    beta = load_line.feedback
    if not beta:
        return
    origin = load_line.ub
    if load_line.feedback_at_rest and rest_ua is not None:
        origin = rest_ua
    for p in points:
        level = p["ug1"]
        p[KEY_GRID_CATHODE] = level
        p["ug1"] = level - beta * (p["ua"] - origin)
    points.sort(key=lambda p: p["ug1"])


# ─── Between the points ──────────────────────────────────────────────────

def _leaned_on(pts: List[Dict], target_ug1: float) -> List[Dict]:
    """The one or two points :func:`interp_intersection` reads
    ``target_ug1`` from: one that stands at it (or the only one), else
    the two that enclose it, else the two nearest edge points."""
    if not pts:
        return []
    if len(pts) == 1:
        return [pts[0]]
    for p in pts:
        if abs(p["ug1"] - target_ug1) < UG1_MATCH_TOLERANCE_V:
            return [p]
    sp = sorted(pts, key=lambda p: p["ug1"])
    below = None
    above = None
    for p in sp:
        if p["ug1"] <= target_ug1:
            below = p
        if p["ug1"] >= target_ug1 and above is None:
            above = p
    if below is not None and above is not None and below is not above:
        return [below, above]
    if below is None:
        return [sp[0], sp[1]]
    return [sp[-2], sp[-1]]


def interp_intersection(
    pts: List[Dict], target_ug1: float,
) -> Optional[Dict]:
    """Interpolate/extrapolate Ia and Ua at target_ug1 from intersection list.

    Linear interpolation when inside data range, linear extrapolation
    from two nearest edge points when outside.
    """
    leaned = _leaned_on(pts, target_ug1)
    if not leaned:
        return None
    if len(leaned) == 1:
        return dict(leaned[0])
    p0, p1 = leaned
    span = p1["ug1"] - p0["ug1"]
    if span == 0:
        return dict(p0)
    t = (target_ug1 - p0["ug1"]) / span
    out = {
        "ug1": target_ug1,
        "ua": p0["ua"] + t * (p1["ua"] - p0["ua"]),
        "ia": p0["ia"] + t * (p1["ia"] - p0["ia"]),
    }
    for key in COUPLED_POINT_KEYS:
        if key in p0 and key in p1:
            out[key] = p0[key] + t * (p1[key] - p0[key])
    return out


def _between_the_crossings(
    drive: np.ndarray, current: np.ndarray,
) -> Callable[[np.ndarray], np.ndarray]:
    """The transfer characteristic of a stage as its crossings with the
    measured curves give it: a monotone piecewise cubic through them (PCHIP),
    never above or below them between two of them. A polynomial fitted to a few
    is not it: between the crossings, and past the last of them, it runs
    wherever its degree takes it. Crossings at one drive voltage: their mean;
    a drive past the last of them reads that one."""
    from scipy.interpolate import PchipInterpolator

    nodes, at_node = np.unique(drive, return_inverse=True)
    mean = np.bincount(at_node, weights=current) / np.bincount(at_node)
    curve = PchipInterpolator(nodes, mean, extrapolate=False)
    return lambda at: curve(np.clip(at, nodes[0], nodes[-1]))
