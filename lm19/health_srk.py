"""S, R and the slope of the screen of a Health test: the phase that steps the
outputs one by one around the operating point, and what comes of its readings.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .analysis import (
    compute_k,
    compute_mu_g1g2,
    compute_sg2_direct,
    compute_srk_direct,
    estimate_sg2_uncertainty,
    estimate_srk_uncertainty,
    noise_of_a_current,
    slope_at_the_first,
)
from .health_events import (
    HEALTH_EVENT_SRK_PROGRESS,
    HEALTH_EVENT_STEP,
    HEALTH_PHASE_SRK,
    STEP_R,
    STEP_S,
    STEP_SG2,
)
from .health_index import compared_current
from .health_targets import HealthTargets, SrkSteps, srk_steps
from .health_tester import HealthRun
from .protocol import (
    PARAM_UG2,
    UA_RESOLUTION_V,
    UG1_RESOLUTION_V,
    UG2_RESOLUTION_V,
    same_setpoint,
)

log = logging.getLogger(__name__)

# ── module local constants ──
# S swept to one side of the operating point rests on three currents with the
# weights 3, 4 and 1, and not on the difference of two over the same volts: so
# many times less sure.
_ONE_SIDE_IS_LESS_SURE = math.sqrt(26.0 / 2.0)


@dataclass(frozen=True)
class Slopes:
    """What the phase has found. None — a slope that could not be told of its
    readings, or is not measured in this connection."""

    s: Optional[float]                      # mA/V, of the anode
    r: Optional[float]                      # kOhm, of the anode
    k: Optional[float]
    # of the anode and the screen together, where the one stands on the other
    s_both: Optional[float]
    r_both: Optional[float]
    # of a screen on a supply of its own: its slope, and how many times the
    # grid tells more on the current than it does
    sg2: Optional[float]
    mu_g1g2: Optional[float]
    # how sure they are, as shares of them (``estimate_srk_uncertainty``)
    uncertainty: Dict[str, Optional[float]]
    sg2_rel: Optional[float]
    steps: SrkSteps                         # what they were measured by


class _Sweeps:
    """The outputs stepped around the operating point, a reading at every
    step. A stop ends a sweep where it is, and nothing is set after it."""

    def __init__(self, run: HealthRun, targets: HealthTargets, steps: SrkSteps) -> None:
        self._run = run
        self._targets = targets
        self._steps = steps
        self._done = 0
        self._total = len(steps.biases) + 2 + (2 if targets.has_own_screen else 0)

    def _read(self, step: str) -> Dict:
        """The tube where it has just been set: the next step of the phase."""
        point = self._run.read(self._steps.n_repeats)
        self._done += 1
        name = f"{step}{self._done}"
        self._run.keep(point, name)
        self._run.tell({"event": HEALTH_EVENT_SRK_PROGRESS, "done": self._done, "total": self._total})
        self._run.show(point, name)
        return point

    # SRK phases follow "µTracer User Manual", see SOURCES_INDEX.md
    def of_the_grid(self, at_op: Dict) -> List[Dict]:
        """Phase 1: Ug1 sweep at Ua = OP for S (gm). Its points, that of the
        operating point (*at_op*) first."""
        read = [at_op]
        for ug1 in self._steps.biases:
            if self._run.is_stopped():
                break
            self._run.set_the_grid(ug1)
            read.append(self._read(STEP_S))
        return read

    def of_the_anode(self) -> List[Dict]:
        """Phase 2: Ua ± δ at Ug1 = OP for R (Rp)."""
        run, targets, steps = self._run, self._targets, self._steps
        run.set_the_grid(targets.target_ug1)
        read: List[Dict] = []
        for ua in (steps.r_center - steps.delta_ua, steps.r_center + steps.delta_ua):
            if run.is_stopped():
                break
            run.set_ua(ua)
            # (after what the anode was told: it reads a volt less)
            ug2 = targets.screen_at(ua)
            if not run.lamp.is_triode and (targets.ug2_track_ua or not same_setpoint(PARAM_UG2, ug2, run.stands.ug2)):
                run.set_ug2(ug2)
            read.append(self._read(STEP_R))
        return read

    def of_the_screen(self) -> List[Dict]:
        """Phase 2b: Ug2 ± δ at OP Ua and Ug1 for Sg2 (screen transconductance)."""
        run, steps = self._run, self._steps
        # The R-phase leaves the anode at its LAST sweep point
        # (r_center + δ); Sg2 is defined at the operating point — restore Ua
        # first, otherwise Sg2 (and mu_g1g2 derived from it) carries a
        # systematic Ua bias.
        if not run.is_stopped():
            run.set_ua(self._targets.target_ua)
        read: List[Dict] = []
        for ug2 in (steps.sg2_center - steps.delta_ug2, steps.sg2_center + steps.delta_ug2):
            if run.is_stopped():
                break
            run.set_ug2(ug2)
            read.append(self._read(STEP_SG2))
        return read


def _restore_op(run: HealthRun, targets: HealthTargets) -> None:
    """Restore Ua and Ug2 to OP after SRK sweeps - not after a stop: the
    voltages the stop has taken off would come back."""
    run.set_ua(targets.target_ua)
    ug2 = targets.screen_at(targets.target_ua)
    if not run.lamp.is_triode and not same_setpoint(PARAM_UG2, ug2, run.stands.ug2):
        run.set_ug2(ug2)


def _slopes_of(s_points: List[Dict], r_points: List[Dict], s_from_below: bool,
               tied: bool) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """S, R and K of the anode or, *tied*, of the anode and the screen
    together.

    (Every point of S by the bias it was read at: the grid of a tester stands
    some hundredths of a volt below what it was told, and the operating point
    by its plan beside the others by their readings bent the curve.)"""
    biases = [float(p["ug1"]) for p in s_points]
    currents = [compared_current(p, tied) for p in s_points]
    s, r, k = compute_srk_direct(
        biases, currents, [float(p["ua"]) for p in r_points], [compared_current(p, tied) for p in r_points])
    if s_from_below:
        s = slope_at_the_first(biases, currents)
        k = compute_k(s, r)
    return s, r, k


def _run_srk_phase(run: HealthRun, targets: HealthTargets, point_op: Dict) -> Slopes:
    """Run S/R/Sg2 phases around the operating point, whose reading is
    *point_op*, and work out the slopes and how sure they are. The outputs
    are back at the point after it."""
    run.tell({"event": HEALTH_EVENT_STEP, "step": HEALTH_PHASE_SRK})
    steps = srk_steps(targets, run.cfg, point_op)
    for held in steps.held:
        log.warning("The step of %s is %.2f V and not the %.2f V of the plan: that one would come to %s of %.1f W, "
                    "and a test is ended at %.1f W", held.output, held.taken_v, held.asked_v, held.kind, held.power_w,
                    held.limit_w)
    sweeps = _Sweeps(run, targets, steps)
    s_points = sweeps.of_the_grid(point_op)
    r_points = sweeps.of_the_anode()
    sg2_points = sweeps.of_the_screen() if targets.has_own_screen else []

    s, r, k = _slopes_of(s_points, r_points, steps.s_from_below, tied=False)
    s_both, r_both, _k = (_slopes_of(s_points, r_points, steps.s_from_below, tied=True)
                           if targets.ug2_track_ua else (None, None, None))
    sg2 = (compute_sg2_direct([float(p["ug2"]) for p in sg2_points], [float(p.get("ia", 0.0)) for p in sg2_points])
           if targets.has_own_screen else None)
    noise_ma = noise_of_a_current(point_op["ia"])
    uncertainty = estimate_srk_uncertainty(
        s, r, steps.delta_ua,
        steps.delta_ug1 / _ONE_SIDE_IS_LESS_SURE if steps.s_from_below else steps.delta_ug1, steps.n_repeats,
        sigma_ua=UA_RESOLUTION_V, sigma_ug1=UG1_RESOLUTION_V, sigma_ia=noise_ma)
    sg2_rel = estimate_sg2_uncertainty(
        sg2, steps.delta_ug2, steps.n_repeats,
        sigma_ug2=UG2_RESOLUTION_V, sigma_ia=noise_ma,
    ) if targets.has_own_screen and steps.delta_ug2 > 0 else None

    _restore_op(run, targets)
    return Slopes(s=s, r=r, k=k, s_both=s_both, r_both=r_both, sg2=sg2, mu_g1g2=compute_mu_g1g2(s, sg2),
                  uncertainty=uncertainty, sg2_rel=sg2_rel, steps=steps)
