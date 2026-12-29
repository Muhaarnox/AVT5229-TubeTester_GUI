"""A cathode follower over its external load."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from lm19.amplifier.constants import (
    CIRCUIT_CF,
    HD_METHOD_5POINT,
    KEY_HD3_NOT_READ,
    SWEEP_FEW_LEVELS,
)
from lm19.amplifier.crossings import find_intersections
from lm19.amplifier.tube_curves import CurvesOfATube
from lm19.amplifier.stage_params import build_stage_load_line
from lm19.amplifier.sweeps import (
    _compute_hd,
    _LeftOut,
    _swing_held_from,
    swept_loads,
)


def sweep_follower_load(
    points: List[Dict],
    ub: float,
    rk: float,
    rl_min: float,
    rl_max: float,
    ug1_bias: float,
    half_swing: Optional[float] = None,
    ug2_filter: Optional[float] = None,
    steps: int = 60,
    left_out: Optional[List[str]] = None,
    swing_at: Optional[float] = None,
    include: Sequence[float] = (),
) -> List[Dict]:
    """HD/Pout vs Rl of a cathode follower on its measured curves (5-point):
    the twin of ``sweep_ra`` for a stage loaded in its cathode.

    What is swept is the load behind the capacitor. The cathode resistor
    ``rk`` stays: the rest current runs through it, and with another one it is
    another rest point. ``swing_at`` — the external load of the stage swept:
    with no swing set, the swing read there is held at every load
    (``_swing_held_from``). ``include`` — loads the swept ones must hold
    (``swept_loads``). ``"ra"`` of a row is its external load, ``"pout_mw"``
    the power that load receives: together with what goes into ``rk`` beside
    it the power grows with a load that takes next to none.
    """
    curves = CurvesOfATube(points, ug2_filter)
    out = _LeftOut("load sweep of a follower", left_out)
    rows: List[Dict] = []

    def stage_at(rl: float, swing: Optional[float]) -> Optional[Dict]:
        line = build_stage_load_line(CIRCUIT_CF, ub, rl, cf_rk=rk, cf_rl=rl)
        dist = _compute_hd(
            HD_METHOD_5POINT,
            find_intersections(curves, line, ug1_bias=ug1_bias),
            None, line, ug1_bias, half_swing=swing, ub=ub, points=curves)
        return dist and {**dist, "pout_mw": dist["pout_mw"] * line.load_share}

    half_swing, has_swing = _swing_held_from(
        half_swing, swing_at, lambda rl: stage_at(rl, None))
    if not has_swing:
        return out.told(rows)
    for rl in swept_loads(rl_min, rl_max, steps, include):
        dist = stage_at(rl, half_swing)
        if out.takes(dist, unread=SWEEP_FEW_LEVELS):
            continue
        rows.append({
            "ra": rl, "hd2": dist["hd2"], "hd3": dist["hd3"],
            "thd": dist["thd"], "pout_mw": dist["pout_mw"],
            "half_swing": dist["half_swing"],
            KEY_HD3_NOT_READ: bool(dist.get(KEY_HD3_NOT_READ))})
    return out.told(rows)
