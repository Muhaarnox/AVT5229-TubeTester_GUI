"""What the windings of the output transformer do to an output stage.

Regenerates the tables of ``docs/AMPLIFIER_CALCULATIONS.md`` section
"Windings of the output transformer":

    py tools/stage_windings_table.py

An EL84 push-pull pair and an EL84 single-ended transformer stage are
computed with the screen on its own supply, on a tap of the primary,
tied to the anode, and with a cathode winding. Every arrangement is
driven until the grid of the conducting valve just reaches its cathode,
so the rows compare like with like: the largest signal without grid
current.
"""

from __future__ import annotations

import io
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lm19.amplifier import (
    StageCoupling,
    build_stage_load_line,
    compute_distortion_dft,
    compute_distortion_dft_pp,
    find_intersections_model,
    grid_cathode_voltage,
    model_gm_ra,
    pp_joint_trajectory,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE_XFMR
from lm19.constants import MODEL_UA_MAX_DEFAULT_V, MODEL_UA_MIN_V
from lm19.tube_sim import quick_pentode

# ── module local constants ──
TUBE = "EL84"
# Push-pull pair: the published class-AB operating point of the valve.
PP_UB_V = 300.0
PP_UG2_V = 300.0
PP_RAA_KOHM = 8.0
PP_BIAS_V = -11.0
# Single-ended transformer stage: the published class-A operating point.
SE_UB_V = 250.0
SE_UG2_V = 250.0
SE_RA_KOHM = 5.2
SE_BIAS_V = -7.3
RA_DC_KOHM = 0.1
BISECTION_STEPS = 50
TRAJECTORY_POINTS = 5
MW_PER_W = 1000.0

# (label, screen winding x, cathode winding gamma) — turns relative to
# the anode winding.
ARRANGEMENTS: Tuple[Tuple[str, float, float], ...] = (
    ("pentode, screen on its supply", 0.0, 0.0),
    ("screen tap 43 %", 0.43, 0.0),
    ("triode connection", 1.0, 0.0),
    ("cathode winding 10 %", 0.0, 0.1),
    ("cathode winding 10 % + tap 43 %", 0.43, 0.1),
)


@dataclass
class Row:
    label: str
    x: float
    gamma: float
    iq_ma: float
    drive_v: float
    cathode_swing_v: float
    pout_w: float
    thd_pct: float
    ri_kohm: float


def _full_drive(peak_grid_to_cathode: Callable[[float], float],
                bias: float, beta: float, ub: float) -> float:
    """Half-swing at which the grid reaches the cathode at the peak.

    At the peak the grid sits at ``bias + swing + beta * d`` against the
    cathode, and the anode-to-cathode voltage can fall by no more than
    the supply (``-ub <= d <= 0``): that brackets the root.
    """
    lo, hi = -bias, -bias + beta * ub
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if peak_grid_to_cathode(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _push_pull_row(model: object, label: str, x: float, gamma: float) -> Row:
    coupling = StageCoupling(screen_tap=x, cathode_winding=gamma)
    load_line = build_stage_load_line(
        CIRCUIT_PP, PP_UB_V, PP_RAA_KOHM, ra_dc=RA_DC_KOHM, coupling=coupling)
    stage = wrap_model_for_stage(
        model, coupling, ub=PP_UB_V, ug2_supply=PP_UG2_V)

    def points(swing: float) -> List[Dict]:
        traj = pp_joint_trajectory(stage, load_line, PP_BIAS_V, swing,
                                   PP_UG2_V, n_points=TRAJECTORY_POINTS)
        if traj is None:
            raise RuntimeError(f"no trajectory for {label!r} at {swing} V")
        return traj["points"]

    swing = _full_drive(lambda s: grid_cathode_voltage(points(s)[-1]),
                        PP_BIAS_V, coupling.beta, PP_UB_V)
    pts = points(swing)
    rest, peak = pts[len(pts) // 2], pts[-1]
    dist = compute_distortion_dft_pp(
        stage, load_line, PP_BIAS_V, swing, PP_UG2_V)
    if dist is None:
        raise RuntimeError(f"no distortion result for {label!r}")
    return Row(
        label=label, x=x, gamma=gamma, iq_ma=dist["iq_per_tube"],
        drive_v=swing,
        cathode_swing_v=coupling.beta * (rest["ua"] - peak["ua"]),
        pout_w=dist["pout_fund_mw"] / MW_PER_W, thd_pct=dist["thd"],
        ri_kohm=_valve_resistance(stage, rest["ua"], PP_BIAS_V, PP_UG2_V,
                                  gamma),
    )


def _single_ended_row(model: object, label: str, x: float,
                      gamma: float) -> Row:
    coupling = StageCoupling(screen_tap=x, cathode_winding=gamma)
    load_line = build_stage_load_line(
        CIRCUIT_SE_XFMR, SE_UB_V, SE_RA_KOHM, ra_dc=RA_DC_KOHM,
        coupling=coupling)
    stage = wrap_model_for_stage(
        model, coupling, ub=SE_UB_V, ug2_supply=SE_UG2_V)

    def point(drive: float) -> Dict:
        found = find_intersections_model(
            stage, load_line, [drive], ug2=SE_UG2_V,
            ua_range=(MODEL_UA_MIN_V, MODEL_UA_MAX_DEFAULT_V),
            ug1_bias=SE_BIAS_V)
        if not found:
            raise RuntimeError(f"no working point for {label!r} at {drive} V")
        return found[0]

    swing = _full_drive(
        lambda s: grid_cathode_voltage(point(SE_BIAS_V + s)),
        SE_BIAS_V, coupling.beta, SE_UB_V)
    rest, peak = point(SE_BIAS_V), point(SE_BIAS_V + swing)
    dist = compute_distortion_dft(
        stage, load_line, SE_BIAS_V, swing, ug2=SE_UG2_V, ub=SE_UB_V)
    if dist is None:
        raise RuntimeError(f"no distortion result for {label!r}")
    return Row(
        label=label, x=x, gamma=gamma, iq_ma=rest["ia"], drive_v=swing,
        cathode_swing_v=coupling.beta * (rest["ua"] - peak["ua"]),
        pout_w=dist["pout_fund_mw"] / MW_PER_W, thd_pct=dist["thd"],
        ri_kohm=_valve_resistance(stage, rest["ua"], SE_BIAS_V, SE_UG2_V,
                                  gamma),
    )


def _valve_resistance(stage: object, ua_rest: float, bias: float,
                      ug2: float, gamma: float) -> float:
    """Internal resistance of one valve with its windings, referred to
    the anode winding (kOhm)."""
    params: Optional[Dict] = model_gm_ra(stage, ua_rest, bias, ug2)
    if params is None:
        raise RuntimeError("no small-signal parameters at the rest point")
    return params["ra"] / (1.0 + gamma) ** 2


def _print_table(title: str, rows: List[Row]) -> None:
    print(f"\n{title}\n")
    print("| Arrangement | x | Γ | Iq, mA | Drive, ±V | Cathode, ±V "
          "| P1, W | THD, % | ri, kΩ |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r.label} | {r.x:.2f} | {r.gamma:.2f} | {r.iq_ma:.1f} "
              f"| {r.drive_v:.1f} | {r.cathode_swing_v:.1f} "
              f"| {r.pout_w:.2f} | {r.thd_pct:.2f} | {r.ri_kohm:.2f} |")


def main() -> int:
    # The console default on this platform cannot print Γ, ± and Ω.
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    model, _points = quick_pentode(TUBE)
    _print_table(
        f"{TUBE} push-pull: Ub = Ug2 = {PP_UB_V:.0f} V, Ra_aa = "
        f"{PP_RAA_KOHM:g} kΩ, bias {PP_BIAS_V:g} V, half-primary "
        f"{RA_DC_KOHM * 1000:.0f} Ω",
        [_push_pull_row(model, *a) for a in ARRANGEMENTS])
    _print_table(
        f"{TUBE} single-ended transformer: Ub = Ug2 = {SE_UB_V:.0f} V, "
        f"Ra = {SE_RA_KOHM:g} kΩ, bias {SE_BIAS_V:g} V, winding "
        f"{RA_DC_KOHM * 1000:.0f} Ω",
        [_single_ended_row(model, *a) for a in ARRANGEMENTS])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
