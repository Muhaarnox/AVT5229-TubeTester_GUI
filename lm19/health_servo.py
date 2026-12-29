"""The bias servo of a Health test: the grid walked until the tube draws the
current of its reference.

Transconductance is a function of anode current, not of grid bias, so
S measured at a fixed Ug1 on a tube whose Ia has drifted is compared
against a reference taken at a different point of the same curve. The
servo removes that confound by driving Ia to the reference current
first.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

from .calibration import CHANNEL_UG1, SET_LIMITS
from .constants import EPS, EPS_COARSE, MW_PER_W, PERCENT
from .health_events import (
    HEALTH_EVENT_BIAS_SERVO,
    HEALTH_EVENT_BIAS_SERVO_ACCEPT,
    STEP_BIAS_SERVO,
    STEP_BIAS_SERVO_OP,
    STEP_BIAS_SERVO_RESTORE,
)
from .health_tester import HealthRun
from .protocol import UG1_RESOLUTION_V, decode_ug1, encode_ug1
from .scan.exceptions import (
    PROTECTION_OF_THE_ANODE,
    PROTECTION_OF_THE_SCREEN,
    HealthProtectionError,
)

log = logging.getLogger(__name__)

# ── bias-servo status vocabulary ─────────────────────────────────────
# Every non-ok status must reach the user: an S silently measured
# at the wrong current looks exactly like a healthy S.
BIAS_SERVO_OK = "ok"
BIAS_SERVO_DISABLED = "disabled"
BIAS_SERVO_NO_REFERENCE = "no_reference"
BIAS_SERVO_UNREACHABLE = "unreachable"
BIAS_SERVO_STATUSES = frozenset({
    BIAS_SERVO_OK,
    BIAS_SERVO_DISABLED,
    BIAS_SERVO_NO_REFERENCE,
    BIAS_SERVO_UNREACHABLE,
})

# ── module local constants ──
# The grid goes by no smaller steps than this, V.
_LEAST_STEP_V = 0.05
# The walk of the servo: how many times faster than over the last volts of the
# grid a power is taken to rise over the next ones.
_SERVO_NEXT_VOLTS_RISE = 1.5
# ... and how near it has to come to the current of the reference: a share of
# it, where the milliamperes of the config are more. (Half of one was a pass
# for an ECC83 at 0.75 mA of 1.2.)
_SERVO_TOLERANCE_SHARE = 0.02
# At the end of its way - no nearer to zero, no further off the plan - it stays
# where it is, this near to that current: S is within a fiftieth of the one
# at the current itself.
_SERVO_NEAR_ENOUGH = 0.05


@dataclass(frozen=True)
class ServoOutcome:
    """Where the servo has left the tube, and what the rest of the test is
    measured at. Always one of ``BIAS_SERVO_STATUSES`` with the reading it
    ended on: the caller goes on wherever the grid stands, so a silent failure
    would move the operating point without telling anyone."""

    status: str
    ug1: float                              # V, the bias the grid was told
    point: Dict                             # the reading there
    ref_ia: Optional[float]                 # mA, the current it was to bring
    # from the bias of the plan; None - it brought the tube nowhere
    bias_shift_v: Optional[float] = None
    iterations: int = 0
    # how far from the plan it might have gone; None - it did not set out
    shift_limit_v: Optional[float] = None

    @property
    def ia(self) -> float:
        """The current of the tube there, mA."""
        return float(self.point.get("ia", 0.0))


def _servo_ug1_to_ref_ia(
    run: HealthRun, *,
    enabled: bool,
    ref_ia: Optional[float],
    target_ug1: float,
    ug1_top: float,
    point_at_target: Dict,
) -> ServoOutcome:
    """Bring Ia to the reference current by the grid, then stay there.

    *point_at_target* - the reading at the bias of the plan, *target_ug1*;
    *ug1_top* - no nearer to zero than this: S is measured around the bias it
    ends at, and a test whose servo had left no room for that was lost.
    """
    at_the_plan = ServoOutcome(BIAS_SERVO_DISABLED, float(target_ug1), point_at_target, ref_ia)
    if not enabled:
        return at_the_plan
    if ref_ia is None or ref_ia <= EPS:
        log.warning("Bias servo skipped: reference Ia is unusable (%r)", ref_ia)
        return replace(at_the_plan, status=BIAS_SERVO_NO_REFERENCE)
    servo = _Servo(run, ref_ia, target_ug1, ug1_top, at_the_plan)
    try:
        return servo.bring()
    except HealthProtectionError as trip:
        run.lock_the_grid_after(trip)
        raise


def _powers_w(point: Dict) -> Dict[str, float]:
    """What a reading puts on the anode and on the screen, by whose it is."""
    return {PROTECTION_OF_THE_ANODE: float(point["ua"]) * float(point["ia"]) / MW_PER_W,
            PROTECTION_OF_THE_SCREEN: float(point.get("ug2", 0.0)) * float(point.get("ig2", 0.0)) / MW_PER_W}


class _Servo:
    """The way of the grid from the bias of the plan to the reference current.

    Ia is monotonic in Ug1 (less negative bias -> more current), so the
    residual ``Ia(Ug1) - ref_ia`` is monotonic and a bracket is enough: small
    steps until one passes the reference, then that step halved.

    Every probe goes through the same Pa/Pg2 check as the OP ramp: the
    servo walks the bias toward higher current, which is exactly the
    direction that overheats a tube whose Ia is high for its bias.

    It reckons in biases the grid was TOLD, never in what is read of it: a
    grid stands some hundredths of a volt more negative than it was told, and
    a step taken from the reading loses as much every time - the last bracket
    never closed, and a reference within reach was called out of it.
    """

    def __init__(self, run: HealthRun, ref_ia: float, plan_ug1: float, ug1_top: float,
                 at_the_plan: ServoOutcome) -> None:
        cfg = run.cfg
        self._run = run
        self._ref_ia = ref_ia
        self._plan_ug1 = plan_ug1
        self._at_the_plan = at_the_plan
        self._slope = float(run.lamp.s or 0.0)      # mA/V, by the card
        self._tolerance = max(EPS, min(float(cfg.health_bias_servo_tol_ma),
                                       _SERVO_TOLERANCE_SHARE * float(ref_ia)))
        self._most_steps = max(1, int(cfg.health_bias_servo_max_iter))
        self._step_v = max(_LEAST_STEP_V, float(cfg.health_bias_servo_step_v))
        self._shift_limit = self._how_far_it_may_go()
        lowest, highest = SET_LIMITS[CHANNEL_UG1]
        self._lowest = max(lowest, plan_ug1 - self._shift_limit)
        self._highest = min(highest, plan_ug1 + self._shift_limit, max(plan_ug1, ug1_top))
        # The bracket is closed until its ends are no further apart than the
        # tolerance asks for, and no closer than the grid can be told apart.
        floor = float(cfg.health_bias_servo_ug1_floor_v)
        if self._slope > EPS:
            floor = min(floor, self._tolerance / self._slope)
        self._floor_v = max(floor, UG1_RESOLUTION_V)
        # the walk has the probes of the config, and the bracket as many as
        # halve its first width down to that
        self._most_probes = self._most_steps + math.ceil(math.log2(max(self._step_v / self._floor_v, 2.0)))
        # The ceilings below are for the current walked UP; walking down
        # reduces both powers by construction.
        self._walks_up = at_the_plan.ia < ref_ia
        self._probes = 0
        # the closest probe seen ANYWHERE (walk + bisection), with the bias it
        # was told: with measurement noise or thermal drift the nearest point
        # is not necessarily the last one, and discarding it turns
        # a reachable reference into a false "unreachable"
        self._best: Optional[Tuple[Dict, float]] = None

    def _how_far_it_may_go(self) -> float:
        """The excursion allowed this tube, V: the shift a worn tube needs is
        ~deficit/S, so it scales with the measured current deficit instead of
        one park-wide constant — which is too small for a 6L6 (needs ~6 V) and
        ~7x too wide for a 12AX7 (needs ~0.4 V from a -2 V bias). The margin
        covers a tube whose real S sagged below the datasheet value;
        ``health_bias_servo_max_shift_v`` remains the absolute safety ceiling
        and at least one step is always allowed."""
        cfg = self._run.cfg
        most = abs(float(cfg.health_bias_servo_max_shift_v))
        if self._slope <= EPS:
            log.warning("Bias servo: lamp S unavailable — using the global "
                        "excursion ceiling %.2f V", most)
            return most
        margin = max(1.0, float(cfg.health_bias_servo_shift_margin))
        estimated = abs(float(self._ref_ia) - self._at_the_plan.ia) / self._slope
        return min(most, max(self._step_v, margin * estimated))

    # ── one probe ────────────────────────────────────────────────────

    def _probe(self, ug1: float, step: str) -> Dict:
        """The tube at a bias: the next reading of the way, told as *step*."""
        run = self._run
        self._probes += 1
        run.set_the_grid(ug1)
        point = run.read(run.cfg.health_ia_samples)
        # The reference the servo is converging to rides in every probe
        # point (saved and live): the points table renders the per-probe
        # deviation from it, which makes the convergence visible row by
        # row without consulting the result block.
        point["ref_ia"] = float(self._ref_ia)
        run.end_over_a_power(point, step_idx=self._probes, total_steps=self._most_probes,
                             start_ug1=self._plan_ug1, target_ug1=ug1)
        # live_point first: the live panel shows the probe's readings
        # the same way every other phase reports its measurements.
        # The step tag rides along so the live steps table can name
        # rows the plan did not pre-create (probe count is unknown).
        run.show(point, step)
        run.tell({
            "event": HEALTH_EVENT_BIAS_SERVO,
            "iteration": self._probes,
            "max_iterations": self._most_probes,
            "ug1": float(point["ug1"]),
            "ia_ma": float(point["ia"]),
            "ref_ia_ma": float(self._ref_ia),
            "target_ug1": float(self._plan_ug1),
        })
        run.keep(point, step)
        return point

    def _try(self, ug1: float) -> Dict:
        """... on its way to the reference: the nearest to it is remembered."""
        point = self._probe(ug1, STEP_BIAS_SERVO)
        if self._best is None or self._residual(point) < self._residual(self._best[0]):
            self._best = point, ug1
        return point

    def _residual(self, point: Dict) -> float:
        return abs(float(point["ia"]) - self._ref_ia)

    def _next_stride(self, point: Dict, before: Optional[Dict], covered_v: float) -> Tuple[float, str]:
        """How far the grid may be opened from this probe, V - and what stops
        it there, in words: a power at its ceiling, or one that the next
        volts would take over its trip, growing half as fast again as over
        the *covered_v* since the probe *before* (a characteristic bends
        upwards); with none before, as the current does by the S of the card:
        the first quarter of a volt took the screen of a 6AC7 from 80 % of its
        trip over it. A stride of nothing ends the walk.

        The servo must stop short of the protection trip, not ride into it —
        the trip is the backstop, never part of the control loop. The screen
        has the least to spare, and a tube with a high screen current was
        walked into its trip: the test was lost, where without the servo it is
        a good one."""
        if not self._walks_up:
            return self._step_v, ""
        ceiling_pct = float(self._run.cfg.health_bias_servo_pa_ceiling_pct)
        now, stride, why = _powers_w(point), self._step_v, ""
        for kind, trip_w in self._run.trips_at_w().items():
            if trip_w <= 0.0:
                continue
            words = f"{kind} {now[kind]:.2f} W, its trip at {trip_w:.2f} W"
            if now[kind] > trip_w * ceiling_pct / PERCENT:
                return 0.0, words
            rise = ((now[kind] - _powers_w(before)[kind]) / covered_v if before is not None
                    else now[kind] * self._slope / max(float(point["ia"]), EPS))
            if rise > 0.0 and (room_v := (trip_w - now[kind]) / (_SERVO_NEXT_VOLTS_RISE * rise)) < stride:
                stride, why = room_v, words
        return (stride, why) if stride >= min(self._floor_v, self._step_v) else (0.0, why)

    # ── how it ends ──────────────────────────────────────────────────

    def _it_does_not_set_out(self) -> ServoOutcome:
        """The tube has not been moved: it stands at the plan."""
        return replace(self._at_the_plan, status=BIAS_SERVO_UNREACHABLE, shift_limit_v=self._shift_limit)

    def _back_to_the_plan(self) -> ServoOutcome:
        """Every failure path leaves the tube at the PLAN bias, and the
        restore is a real probe on a live tube — it is recorded. No shift
        was applied to the measurement, so bias_shift_v stays None."""
        point = self._probe(self._plan_ug1, STEP_BIAS_SERVO_RESTORE)
        return replace(self._it_does_not_set_out(), point=point, iterations=self._probes)

    def _accept(self, point: Dict, ug1: float) -> ServoOutcome:
        """The probe just recorded is the operating point from here on."""
        shift = ug1 - self._plan_ug1
        self._run.points[-1].update(step=STEP_BIAS_SERVO_OP, bias_shift_v=shift)
        # The accepted probe's live_point went out with a plain probe
        # tag (acceptance was not known yet) — tell the live view
        # which row became the OP.
        self._run.tell({
            "event": HEALTH_EVENT_BIAS_SERVO_ACCEPT,
            "ug1": ug1,
            "ia_ma": float(point["ia"]),
            "bias_shift_v": shift,
        })
        return ServoOutcome(BIAS_SERVO_OK, ug1, point, self._ref_ia, bias_shift_v=shift,
                            iterations=self._probes, shift_limit_v=self._shift_limit)

    # ── the way ──────────────────────────────────────────────────────

    def bring(self) -> ServoOutcome:
        at_the_plan = self._at_the_plan
        if self._residual(at_the_plan.point) <= self._tolerance:
            return replace(at_the_plan, status=BIAS_SERVO_OK, bias_shift_v=0.0, shift_limit_v=self._shift_limit)
        end_ug1 = self._highest if self._walks_up else self._lowest
        if abs(end_ug1 - self._plan_ug1) <= EPS:
            log.warning("Bias servo: no Ug1 headroom from %.2f V (limits %.2f..%.2f)",
                        self._plan_ug1, self._lowest, self._highest)
            return self._it_does_not_set_out()
        stride, why = self._next_stride(at_the_plan.point, None, 0.0)
        if stride <= 0.0:
            log.warning("Bias servo: the plan point stands at the ceiling itself (%s)", why)
            return self._it_does_not_set_out()
        return self._walk(stride, end_ug1)

    def _walk(self, stride: float, end_ug1: float) -> ServoOutcome:
        """Phase 1 — from the plan bias in small steps, no further than
        *end_ug1*. Overshoot is bounded by one step's worth of current
        (S·step)."""
        direction = 1.0 if self._walks_up else -1.0
        ref_ia, ug1, point = self._ref_ia, self._plan_ug1, self._at_the_plan.point
        for _ in range(self._most_steps):
            self._run.end_if_stopped()
            before, from_ug1 = point, ug1
            ug1 = min(self._highest, max(self._lowest, from_ug1 + direction * stride))
            point = self._try(ug1)
            ia = float(point["ia"])
            if self._residual(point) <= self._tolerance:
                return self._accept(point, ug1)
            if (ia > ref_ia) if self._walks_up else (ia < ref_ia):
                return self._halve(from_ug1, ug1)
            stride, why = self._next_stride(point, before, abs(ug1 - from_ug1))
            if stride <= 0.0:
                log.warning(
                    "Bias servo stopped below a trip of the protection (%s) at "
                    "Ug1=%.2f V, Ia=%.2f mA — ref %.2f mA unreachable, "
                    "restoring plan bias", why, float(point["ug1"]), ia, ref_ia)
                return self._back_to_the_plan()
            if abs(ug1 - end_ug1) <= EPS:
                return self._at_the_end_of_its_way(point, ug1)
        log.warning("Bias servo walk exhausted %d probes without reaching "
                    "ref %.2f mA — restoring plan bias", self._most_steps, ref_ia)
        return self._back_to_the_plan()

    def _at_the_end_of_its_way(self, point: Dict, ug1: float) -> ServoOutcome:
        ref_ia, ia = self._ref_ia, float(point["ia"])
        if self._residual(point) <= _SERVO_NEAR_ENOUGH * ref_ia:
            log.warning("Bias servo: %.2f mA of %.2f is as near as this tube comes, at "
                        "Ug1=%.2f V", ia, ref_ia, ug1)
            return self._accept(point, ug1)
        log.warning(
            "Bias servo: ref Ia=%.2f mA unreachable within %.2f V of "
            "Ug1=%.2f V (got %.2f mA at %.2f V) — restoring plan bias",
            ref_ia, self._shift_limit, self._plan_ug1, ia, float(point["ug1"]))
        return self._back_to_the_plan()

    def _halve(self, one_ug1: float, other_ug1: float) -> ServoOutcome:
        """Phase 2 — bisect INSIDE the step that has passed the reference.
        Ia is monotonic in Ug1, so the lower-Ug1 end is always below it.

        (To its end, whatever the walk has taken: with its probes shared
        out a reference 1 % away was called out of reach.)"""
        low_ug1, high_ug1 = sorted((one_ug1, other_ug1))
        last_ug1 = other_ug1
        while high_ug1 - low_ug1 > self._floor_v + EPS:
            self._run.end_if_stopped()
            last_ug1 = decode_ug1(encode_ug1(0.5 * (low_ug1 + high_ug1)))
            point = self._try(last_ug1)
            if self._residual(point) <= self._tolerance:
                return self._accept(point, last_ug1)
            if float(point["ia"]) < self._ref_ia:
                low_ug1 = last_ug1
            else:
                high_ug1 = last_ug1
        return self._accept_the_nearest(last_ug1)

    def _accept_the_nearest(self, last_ug1: float) -> ServoOutcome:
        """The bracket is at hardware resolution: the best probe IS the
        closest achievable point, so it is accepted — rejecting it
        would make the servo unable to converge on any tube where
        S×floor exceeds the Ia tolerance (EL84: 0.45 mA at 0.04 V).
        The residual is bounded by S×floor by construction."""
        assert self._best is not None       # the step that was halved is a probe
        point, best_ug1 = self._best
        if abs(last_ug1 - best_ug1) > EPS_COARSE:
            # The tube sits at the LAST probe, not the best one —
            # move it there and report what it actually measures.
            point = self._probe(best_ug1, STEP_BIAS_SERVO_OP)
        residual = self._residual(point)
        if residual > self._tolerance:
            log.warning(
                "Bias servo accepted the closest achievable point: "
                "Ia=%.2f mA vs ref %.2f mA (residual %.2f > tol %.2f; "
                "Ug1 floor %.2f V limits resolution to ~S*floor mA)",
                float(point["ia"]), self._ref_ia, residual, self._tolerance, self._floor_v)
        return self._accept(point, best_ug1)
