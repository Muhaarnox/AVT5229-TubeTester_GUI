"""Amplifier sanity checks on converted SPICE reference datasets."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from lm19.amplifier import (
    ResistiveLoadLine,
    compute_distortion,
    compute_stage_params,
    find_intersections,
)
from lm19.amplifier.constants import MIN_CURVES_IN_SWING
from lm19.constants import (
    TOPOLOGY_PENTODE,
)


DATA_DIR = Path(__file__).resolve().parent / "spice_test_data" / "converted"

# The sets; and, where the slopes of the tube cannot be read at the rest point
# of the stage below, why.
DATASETS = [
    ("triode_ecc82_datasheet.json", ""),
    ("triode_12AX7AMitch_tuparam.json", "fewer than two curves reach its anode voltage"),
    ("pentode_EL34_tuparam.json", "one to three readings a curve, of two screen voltages"),
    ("pentode_6F5P_P_nexttube.json", ""),
    ("triode_EL34_curvetracedata.json", "cut off"),
    ("triode_ECC88_curvetracedata.json", ""),
    ("triode_300B_curvetracedata.json", ""),
    ("triode_6N13S_nexttube.json", ""),
    ("triode_6E5P_curvetracedata.json", ""),
    ("pentode_KT88_tuparam.json", "one to three readings a curve, of four screen voltages"),
]

FIXED_WORKING_POINTS = [
    # (dataset, ub, ra, ug2_filter_or_none)
    ("triode_ecc82_datasheet.json", 250.0, 10.0, None),
    ("triode_12AX7AMitch_tuparam.json", 350.0, 100.0, None),
    ("pentode_6F5P_P_nexttube.json", 250.0, 5.0, 200.0),
]


def _load(name: str) -> Dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _dominant_ug2(points: List[Dict]) -> Optional[float]:
    if not points or "ug2" not in points[0]:
        return None
    counts: Dict[float, int] = {}
    for p in points:
        u = round(float(p.get("ug2", 0.0)), 1)
        counts[u] = counts.get(u, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _try_find_working_setup(points: List[Dict], ug2_filter: Optional[float]):
    ua_max = max((float(p.get("ua", 0.0)) for p in points), default=300.0)
    ub_candidates = sorted({120.0, 150.0, 250.0, 300.0, 400.0, 600.0, ua_max, ua_max * 1.2, ua_max * 1.5})
    ra_candidates = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]

    for active_filter in (ug2_filter, None):
        for ub in ub_candidates:
            for ra in ra_candidates:
                ll = ResistiveLoadLine(ub=ub, ra=ra)
                isects = find_intersections(points, ll, ug2_filter=active_filter)
                if len(isects) >= 3:
                    return ll, isects
    return None, []


def _assert_physical(dist: Dict, ub: float) -> None:
    assert dist["ia_0"] >= -1e-9
    assert dist["i_min"] >= -1e-9
    assert dist["i_max"] >= -1e-9
    assert dist["ua_0"] <= ub + 1e-6


@pytest.mark.parametrize("name,ub,ra,ug2_filter", FIXED_WORKING_POINTS)
def test_fixed_reference_operating_points(name: str, ub: float, ra: float, ug2_filter: Optional[float]):
    data = _load(name)
    points = data.get("points", [])
    assert points, f"{name}: no points"

    ll = ResistiveLoadLine(ub=ub, ra=ra)
    isects = find_intersections(points, ll, ug2_filter=ug2_filter)
    assert len(isects) >= 3, f"{name}: fixed operating point has too few intersections"

    dist = compute_distortion(isects, ug1_bias=None, half_swing=None)
    assert dist is not None, f"{name}: fixed operating point returned no distortion"
    _assert_physical(dist, ll.ub)


def _the_window_holds_levels(isects, bias: float, half_swing: float) -> bool:
    """What a swing needs for a figure: as many levels within it as the
    method takes (``MIN_CURVES_IN_SWING``), one of them inside it."""
    levels = {round(p["ug1"], 3) for p in isects}
    within = [u for u in levels if bias - half_swing - 1e-6 <= u <= bias + half_swing + 1e-6]
    inside = [u for u in within if bias - half_swing + 1e-6 < u < bias + half_swing - 1e-6]
    return len(within) >= MIN_CURVES_IN_SWING and bool(inside)


@pytest.mark.parametrize("name, no_slopes", DATASETS, ids=[name for name, _why in DATASETS])
def test_spice_datasets_are_physically_plausible(name: str, no_slopes: str):
    data = _load(name)
    points = data.get("points", [])
    assert points, f"{name}: no points"

    ug2 = _dominant_ug2(points) if data.get("topology") == TOPOLOGY_PENTODE else None
    ll, isects = _try_find_working_setup(points, ug2)
    assert ll is not None, f"{name}: failed to find load-line with intersections"

    dist_auto = compute_distortion(isects, ug1_bias=None, half_swing=None)
    assert dist_auto is not None, f"{name}: the widest swing gave no figure"
    _assert_physical(dist_auto, ll.ub)

    # a swing of 3 V, held to the widest one, gives a figure exactly when
    # its window holds enough levels with one inside
    dist_manual = compute_distortion(isects, ug1_bias=dist_auto["ug1_0"], half_swing=3.0)
    assert (dist_manual is not None) == _the_window_holds_levels(
        isects, dist_auto["ug1_0"], min(3.0, dist_auto["half_swing"])), name
    if dist_manual is not None:
        _assert_physical(dist_manual, ll.ub)

    stage = compute_stage_params(isects, ll, ug1_bias=dist_auto["ug1_0"], srk=None, points=points)
    assert (stage is None) == bool(no_slopes), name
    if stage is not None:
        # the load takes a part of the mu of the tube, and stands across
        # its internal resistance
        assert 0.0 < stage["gain"] < stage["mu"]
        assert 0.0 < stage["zout"] < ll.ra
