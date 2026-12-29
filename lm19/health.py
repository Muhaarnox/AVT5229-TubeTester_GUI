"""The Health test of a tube: from its plan to the record that is kept.

``run_health_test`` drives the phases in their order — the operating point
(``health_tester``), the bias servo (``health_servo``), the slopes
(``health_srk``), the emission (``health_emission``) —, compares what they
have found with the reference (``health_index``) and puts the record together.
What the test is set to do is worked out in ``health_targets``; what a record
of before tells, in ``health_records``.

The names the rest of the program takes of these modules are offered here.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Dict, Optional

from .analysis import slope_share
from .calibration import CalibrationData
from .config import LampConfig
from .health_config import HealthConfig
from .health_emission import SETTLED_SHARE_PER_S, EmissionOutcome, _run_emission
from .health_events import (
    STEP_BIAS_SERVO,
    STEP_BIAS_SERVO_OP,
    STEP_BIAS_SERVO_RESTORE,
    STEP_OP_END,
    HealthProgress,
)
from .health_hold import (
    HOLD_KEY,
    HOLD_PA_PCT_KEY,
    HOLD_S_KEY,
    drift_of,
    gone_while_held,
    held_for,
    stood_for,
)
from .health_index import (
    CARRIED_KEY,
    COMPARED_CURRENT_KEY,
    EMISSION_VERDICT_EXHAUSTED,
    EMISSION_VERDICT_NA,
    EMISSION_VERDICT_NORMAL,
    EMISSION_VERDICT_WEAKENED,
    HEALTH_VERDICT_GOOD,
    HEALTH_VERDICT_NA,
    HEALTH_VERDICT_ORDER,
    HEALTH_VERDICT_REPLACE,
    HEALTH_VERDICT_STRONG,
    HEALTH_VERDICT_WEAK,
    HEALTH_VERDICTS,
    INDEX_COMPONENT_EMISSION,
    INDEX_COMPONENT_IA,
    INDEX_COMPONENT_RH,
    INDEX_COMPONENT_S,
    INDEX_COMPONENT_SCREEN,
    INDEX_COMPONENTS,
    SCORE_CLAMP_MAX_PCT,
    BroughtCurrent,
    Measured,
    ReferenceValues,
    Scores,
    _at_the_bias_of_the_reference,
    _at_the_point_of_the_reference,
    _compute_scores,
    _current_of_the_reference,
    _extract_refs,
    _servo_reference,
    _verdict,
    at_the_ceiling,
    compared_current,
    index_weights,
)
from .health_knee import KNEE_CONF_LOW, plateau_steepest
from .health_records import (
    WARM_UP_UNFINISHED_KEY,
    begun_before_it_was_warm,
    brought_current,
    heater_share_of,
    index_as_counted_now,
    recorded_heater_off,
    recorded_power,
    recorded_reserve,
    reserve_is_an_estimate,
    scored_point,
)
from .health_refs import (
    REFERENCE_KIND_DATASHEET,
    REFERENCE_NO_VALUES_KEY,
    REFERENCE_SCREEN_AWAY_KEY,
    grid_off_v,
    reference_kind,
    reference_name,
)
from .health_servo import (
    BIAS_SERVO_DISABLED,
    BIAS_SERVO_NO_REFERENCE,
    BIAS_SERVO_OK,
    BIAS_SERVO_UNREACHABLE,
    ServoOutcome,
    _servo_ug1_to_ref_ia,
)
from .health_srk import Slopes, _run_srk_phase
from .health_targets import (
    CENTER_SHIFTED,
    EMISSION_MODE_SINGLE,
    EMISSION_MODE_SWEEP,
    EMISSION_MODES,
    AnodePower,
    HealthTargets,
    ReferenceGap,
    _anode_power,
    _grid_top_for_s,
    _parse_health_targets,
    _reference_gap,
    compute_shifted_r_center,
    compute_shifted_sg2_center,
    default_deltas,
    emission_mode_of,
    emission_ratio_of,
    index_can_be_carried,
    plan_anode_power,
    plan_mode,
    plan_screen_offset,
    r_step_top,
    reference_gap,
    step_of_s,
    within_reach,
)
from .health_tester import HealthRun, _begin_a_test, _setup_op
from .protocol import LM19Serial

log = logging.getLogger(__name__)

# ── module local constants ──
_NAMELESS = "HealthCheck"           # what a test is called that nobody has named


# ── What a test comes to ─────────────────────────────────────────────

@dataclass(frozen=True)
class _Asked:
    """What a test was asked for, beside its plan."""

    name: str
    reference: Optional[Dict]
    reference_mode: str
    emission_enabled: bool
    warmup_s: int


@dataclass(frozen=True)
class _Found:
    """What the phases of a test have found."""

    # the reading at the bias of the plan, and the one the tube was measured
    # at: the same, or where the servo brought it
    at_plan: Dict
    point_op: Dict
    servo: ServoOutcome
    slopes: Slopes
    emission: EmissionOutcome

    @property
    def is_led(self) -> bool:
        """The servo has brought the tube to the current of its reference."""
        return self.servo.status == BIAS_SERVO_OK

    @property
    def ia_op(self) -> float:
        return float(self.point_op.get("ia", 0.0))

    @property
    def ia_plan_ma(self) -> Optional[float]:
        """The current before the servo moved the tube, the only record of the
        deficit it made up for; None where there was no such move."""
        return float(self.at_plan.get("ia", 0.0)) if self.is_led else None


@dataclass(frozen=True)
class _Compared:
    """A tube beside its reference, and what of the one was held against what
    of the other."""

    scores: Scores
    # the current is that of the anode and the screen together (screen tied to
    # the anode), and so are S and R
    together: bool
    of_both: bool
    # the current at the bias of the reference, where it was not compared as
    # it was read
    brought: Optional[BroughtCurrent]
    # the plan against the point of the reference, and whether what was read
    # off that point could be carried to it (None: there was no need)
    gap: ReferenceGap
    carried: Optional[bool]
    # mA the S, R and K of the reference are of, where that is not the point of
    # this plan: the servo of its test had led it there
    srk_of_ia: Optional[float]


# ── The record ───────────────────────────────────────────────────────

def _warn_of_the_plan(gap: ReferenceGap, carried: Optional[bool], power: Optional[AnodePower]) -> None:
    """What has to be known of the figures: they are computed all the same,
    the user asked for this plan — but it has to be said what they are."""
    if gap.off:
        log.warning(
            "Health: the plan point %s is off the point of the reference %s (%s) — %s",
            gap.plan, gap.reference, ", ".join(gap.off),
            "Ia%, S%, R% and the index are worked out at that one by the slopes of the tube" if carried
            else "it is too far off to tell the current there: no percentages and no index" if carried is False
            else "Ia%, S% and the index compare two operating points")
    if gap.connections:
        log.warning(
            "Health: the test is taken in the %s connection, its reference "
            "was measured in the %s one — the percentages and the index "
            "compare two connections of the tube", *gap.connections)
    if power is not None and power.over_rating:
        log.warning(
            "Health: the test ran at %.0f %% of the anode rating "
            "(%.2f W of %.2f W)", power.pct, power.pa_w, power.pa_max_w)


def _srk_of(slopes: Slopes) -> Dict[str, Any]:
    return {
        "s": slopes.s,
        "r": slopes.r,
        "k": slopes.k,
        # ... of the anode and the screen together (screen on the anode)
        "s_both": slopes.s_both,
        "r_both": slopes.r_both,
        "sg2": slopes.sg2,
        "mu_g1g2": slopes.mu_g1g2,
        "uncertainty": {**slopes.uncertainty, "sg2_rel": slopes.sg2_rel},
    }


def _reference_of(asked: _Asked, gap: ReferenceGap) -> Dict[str, Any]:
    """What the test was compared with."""
    reference = asked.reference if isinstance(asked.reference, dict) else {}
    return {
        "reference_mode": asked.reference_mode,
        # what the run was compared with: the mode asked for, or the
        # data sheet it fell back to while nothing was measured yet
        "reference_kind": reference_kind(asked.reference),
        "reference_label": reference_name(asked.reference),
        # ... and when that was measured: the baseline of a lamp has the
        # name of the lamp, and another one may take its place
        "reference_timestamp": reference.get("timestamp"),
        # the operating point the reference values belong to, and
        # the voltages of the plan that stand off it
        "reference_point": gap.reference,
        "off_reference_point": list(gap.off),
        # the connection the reference was measured in, where it is
        # another one than that of this run; None otherwise
        "reference_connection": gap.connections[1] if gap.connections else None,
        # the connection the card of the tube gives no values for
        # (then nothing is compared with it); None otherwise
        "reference_no_values_for": reference.get(REFERENCE_NO_VALUES_KEY),
        # ...because the screen was set this far (V) from the anode,
        # where the card gives the connection with it on the anode
        "reference_screen_away_v": reference.get(REFERENCE_SCREEN_AWAY_KEY),
        # how long the tube of the reference was held before it was read, s;
        # None - it does not say (a data sheet, a median of several)
        "reference_hold_s": held_for(reference.get("conditions")),
    }


def _metrics_of(found: _Found, scores: Scores) -> Dict[str, Any]:
    knee = found.emission.knee
    return {
        "ia_pct": scores.ia_pct,
        "s_pct": scores.s_pct,
        "r_pct": scores.r_pct,
        "k_pct": scores.k_pct,
        "rh_score": scores.rh_score,
        "screen_score": scores.screen_score,
        "emission_ratio": scores.emission_ratio,
        "emission_score": scores.emission_score,
        "emission_ratio_ref": scores.emission_ratio_ref,
        "emission_verdict": scores.emission_verdict,
        "emission_sensitivity_ratio": scores.emission_sensitivity_ratio,
        "emission_low_sensitivity": scores.emission_low_sensitivity,
        "bias_shift_v": found.servo.bias_shift_v,
        # Plan-point deficit: with the servo on, ia_pct sits at
        # ~100 by construction, so THIS is the wear figure a fixed-bias
        # ia_pct carries — and the one the index scores. Recorded only for a
        # servo run; the value is the scoring's own, so the shown and scored
        # figures cannot differ.
        "ia_plan_pct": scores.ia_plan_pct if found.ia_plan_ma is not None else None,
        "emission_reserve_pct": knee.reserve_pct,
        "emission_knee_confidence": knee.knee_confidence,
    }


def _bias_servo_of(servo: ServoOutcome, targets: HealthTargets) -> Dict[str, Any]:
    return {
        "status": servo.status,
        "ug1": servo.ug1,
        "ia": servo.ia,
        "ref_ia": servo.ref_ia,
        "iterations": servo.iterations,
        "plan_ug1": targets.op_plan.get("ug1", targets.lamp.ug1),
        # The per-tube excursion limit actually applied — the
        # first thing to look at when the status is unreachable.
        "shift_limit_v": servo.shift_limit_v,
    }


def _emission_sweep_of(emission: EmissionOutcome) -> Dict[str, Any]:
    knee = emission.knee
    return {
        "mode": emission.mode,
        "curve": emission.curve,
        "drop_pct": emission.drop_pct,
        "uh_knee": knee.uh_knee,
        "reserve_pct": knee.reserve_pct,
        "knee_below_range": knee.below_range,
        "knee_confidence": knee.knee_confidence,
        "plateau_slope_ma_per_v": knee.plateau_slope_ma_per_v,
        "truncated": emission.truncated,
    }


def _raw_of(found: _Found, lamp: LampConfig, warmup_s: int) -> Dict[str, Any]:
    """The currents as they were read."""
    emission, settled = found.emission, found.emission.settled
    return {
        "ia_op": found.ia_op,
        "ig2_op": None if lamp.is_triode else found.point_op.get("ig2"),
        "ia_plan_ma": found.ia_plan_ma,
        "ia100": emission.ia100,
        "ia80": emission.ia80,
        "uh100": lamp.uh,
        "uh80": emission.uh80,
        "uh80_stabilization": {
            "warmup_s": warmup_s,
            "t_max_s": settled.t_max_s,
            "elapsed_s": settled.elapsed_s,
            "eta_s_last": settled.eta_s_last,
            "stable": settled.stable,
        },
    }


def _health_of(run: HealthRun, targets: HealthTargets, asked: _Asked, found: _Found,
               compared: _Compared) -> Dict[str, Any]:
    """The result of the test, and what has to be known to read it."""
    cfg, lamp, scores, gap = run.cfg, run.lamp, compared.scores, compared.gap
    # the anode power the test ran at, beside the rating of the tube
    power = _anode_power(float(found.point_op.get("ua", targets.target_ua)), found.ia_op, lamp)
    _warn_of_the_plan(gap, compared.carried, power)
    return {
        "version": 1,
        **_reference_of(asked, gap),
        # the current compared with the reference is the one of the
        # anode and the screen together (screen tied to the anode)
        "cathode_current": compared.together,
        # ... and so are S and R
        "cathode_slopes": compared.of_both,
        # the current at the plan bias as it was compared, beside the one
        # that was read; None where the two are one, and no key at all in
        # a record of before
        COMPARED_CURRENT_KEY: asdict(compared.brought) if compared.brought is not None else None,
        # taken at another point than that of the reference: whether the
        # figures compared were worked out there; None - it is the same point,
        # or that of another connection, and they are compared as they are
        CARRIED_KEY: compared.carried,
        # the current, mA, S, R and K of the reference were measured at,
        # where that is not the point of this plan: the servo of its test
        # had led it there; None otherwise
        "reference_srk_of_ia": compared.srk_of_ia,
        # the anode power at the operating point, the rating, and
        # whether the test ran over it (None: the tube has no rating)
        "pa_op_w": power.pa_w if power is not None else None,
        "pa_max_w": power.pa_max_w if power is not None else None,
        "over_pa_max": bool(power is not None and power.over_rating),
        "emission_enabled": bool(asked.emission_enabled),
        "confidence": found.emission.confidence,
        "metrics": _metrics_of(found, scores),
        "bias_servo": _bias_servo_of(found.servo, targets),
        "emission_sweep": _emission_sweep_of(found.emission),
        "index": scores.index,
        "verdict": scores.verdict,
        "stabilization_config": {
            "warmup_ratio": cfg.health_emission_stable_warmup_ratio,
            "min_s": cfg.health_emission_stable_min_s,
            "max_s": cfg.health_emission_stable_max_s,
            "slope_threshold_ma_per_s": cfg.health_emission_stable_slope_threshold_ma_per_s,
            "slope_threshold_share_per_s": SETTLED_SHARE_PER_S,
        },
        # how long the tube stood at its point before it was read, how its
        # current went meanwhile, and the power that cut it short, if one did;
        # None - it was read at once
        HOLD_KEY: run.held,
        "raw": _raw_of(found, lamp, asked.warmup_s),
    }


def _conditions_of(targets: HealthTargets, is_led: bool, stood_s: float) -> Dict[str, Any]:
    """What the test was taken under, as matching compares two of them.
    *stood_s* - how long the tube stood at its point before it was read."""
    return {
        "ua": targets.target_ua,
        # The PLAN bias, not the servo outcome: conditions describe the
        # shared measurement protocol — that is what makes two lamps'
        # runs comparable for matching. The bias the servo actually
        # settled on is per-tube data and lives in health.bias_servo.ug1.
        "ug1": targets.plan_ug1,
        "ug2": targets.target_ug2,
        # Servo runs sit at the reference current, not at the plan-bias
        # current — they must never be matched against fixed-bias runs.
        "bias_servo": is_led,
        # A tube read at once is colder than one that has stood at its point,
        # and its current another one.
        HOLD_S_KEY: stood_s,
        # uh/ih are the NOMINAL (target) heater, like ua/ug1/ug2. The heater
        # ACTUALLY applied is already in the OP measurement point
        # (measurement_points[0]["uh"]/["ih"], read back from the device);
        # a stuck-reduced heater is detectable as point_op.uh != uh, so it
        # is not duplicated here.
        "uh": targets.uh,
        "ih": targets.ih,
        "an": targets.an,
        "ug2_track_ua": targets.ug2_track_ua,
        "ug2_offset": targets.ug2_offset,
        "ug2_mode": targets.ug2_mode,
    }


def _plan_of(targets: HealthTargets, slopes: Slopes, emission_enabled: bool,
             cfg: HealthConfig) -> Dict[str, Any]:
    """The plan the test went by, whole: what it did not name with what was
    taken for it. "Repeat test" loads it."""
    steps, own_screen = slopes.steps, targets.has_own_screen
    return {
        "an": targets.an,
        "ug2_track_ua": targets.ug2_track_ua,
        "ug2_offset": targets.ug2_offset,
        "op": {
            "ua": targets.target_ua,
            # The plan, not the servo outcome — re-applying this plan
            # must reproduce the protocol, not freeze one tube's bias.
            "ug1": targets.plan_ug1,
            "ug2": targets.target_ug2,
            "uh": targets.uh,
            "ih": targets.ih,
            HOLD_S_KEY: targets.hold_s,
            HOLD_PA_PCT_KEY: targets.hold_pa_pct,
        },
        "srk": {
            "delta_ua": steps.delta_ua,
            "delta_ug1": steps.delta_ug1,
            "delta_ug2": steps.delta_ug2 if own_screen else None,
            "points": steps.n_points,
            "repeats": steps.n_repeats,
            "r_center": steps.r_center,
            "r_method": steps.r_method,
            "sg2_center": steps.sg2_center if own_screen else None,
            "sg2_method": steps.sg2_method if own_screen else None,
        },
        "emission": {
            "enabled": bool(emission_enabled),
            "uh_ratio": emission_ratio_of(targets, cfg),
            # The requested mode (resolved like uh_ratio), not what ran:
            # with emission disabled nothing runs, but the plan choice
            # must still round-trip.
            "mode": emission_mode_of(targets, cfg),
        },
        "bias_servo": {
            "enabled": bool(targets.bias_servo_enabled),
        },
    }


def _build_health_result(run: HealthRun, targets: HealthTargets, asked: _Asked, found: _Found,
                         compared: _Compared) -> Dict[str, Any]:
    """The record of a test, as it is kept and shown. Its keys and their order
    are the format of the files: the history, other programs and the records of
    before go by them."""
    lamp = run.lamp
    return {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "tube_type": lamp.tube_type,
        "lamp_id": run.lamp_id,
        "name": asked.name or _NAMELESS,
        "topology": lamp.topology,
        "source": "health",
        "srk": _srk_of(found.slopes),
        "health": _health_of(run, targets, asked, found, compared),
        "conditions": _conditions_of(targets, found.is_led, stood_for(targets.hold_s, run.held)),
        "measurement_plan": _plan_of(targets, found.slopes, asked.emission_enabled, run.cfg),
        "measurement_points": run.points,
    }


# ── The test ─────────────────────────────────────────────────────────

def _compare(run: HealthRun, targets: HealthTargets, asked: _Asked, found: _Found,
             refs: ReferenceValues, together: bool) -> _Compared:
    """The tube beside its reference. *together* — the current of the
    reference is that of the anode and the screen."""
    slopes, reference = found.slopes, asked.reference
    gap = _reference_gap(targets, reference)
    # A data sheet gives the S and R of a triode connection as those of the
    # anode and the screen together; a reference that was measured, those of
    # its anode. (K is the same of both.)
    of_both = (slopes.s_both is not None
               and reference_kind(reference) in (None, REFERENCE_KIND_DATASHEET))
    # The index scores the current at the plan bias: the servo's own point
    # carries ~100 % by construction.
    current: Optional[float] = compared_current(found.at_plan, together)
    s, r = (slopes.s_both, slopes.r_both) if of_both else (slopes.s, slopes.r)
    own_s = slopes.s_both if together and slopes.s_both is not None else slopes.s
    s_of_ia, stood_at = compared_current(found.point_op, together), found.at_plan.get("ug1")
    # (two connections of a tube are two tubes, wherever each of them stands)
    is_elsewhere = bool(gap.off) and not gap.connections
    if is_elsewhere:
        brought = _at_the_point_of_the_reference(
            gap, current, stood_at, grid_off_v(reference), own_s, s_of_ia,
            k=slopes.k, mu_g1g2=slopes.mu_g1g2, tied=targets.ug2_track_ua)
    else:
        brought = _at_the_bias_of_the_reference(
            current, stood_at, targets.op_plan.get("ug1", run.lamp.ug1), grid_off_v(reference), own_s, s_of_ia)
    if brought is not None:
        current = brought.ia
    elif is_elsewhere:
        current = None
    if is_elsewhere and not found.is_led:
        # S follows the current, and S x R stays: to that of the reference at its
        # point or, where a servo had led its tube on before they were read, to
        # that one. (Led to it, the tube has shown the slopes to be compared.)
        share = (0.0 if brought is None else brought.ia / brought.ia_read if refs.ia_srk is None
                 else refs.ia_srk / found.ia_op)
        steeper = slope_share(share) if within_reach(share) else None
        s, r = (s * steeper if s and steeper else None), (r / steeper if r and steeper else None)
    scores = _compute_scores(
        Measured(
            ia_op=current, ia_plan=current, s=s, r=r,
            k=slopes.k, mu_g1g2=slopes.mu_g1g2, point_op=found.point_op,
            ia80=found.emission.ia80, ia100=found.emission.ia100, emission_heater=emission_ratio_of(targets, run.cfg),
            led_to=found.servo.ref_ia if found.is_led else None, out_of_reach=is_elsewhere and brought is None),
        refs, run.lamp, run.cfg, emission_enabled=asked.emission_enabled, tied=targets.ug2_track_ua)
    return _Compared(scores, together, of_both, brought,
                     srk_of_ia=None if found.is_led or is_elsewhere else refs.ia_srk,
                     gap=gap, carried=brought is not None if is_elsewhere else None)


def run_health_test(
    client: LM19Serial,
    lamp: LampConfig,
    cfg: HealthConfig,
    calibration: CalibrationData,
    lamp_id: str,
    name: str,
    reference_mode: str,
    reference: Optional[Dict] = None,
    emission_enabled: Optional[bool] = None,
    measurement_plan: Optional[Dict] = None,
    warmup_s: Optional[int] = None,
    progress: Optional[Callable[[HealthProgress], None]] = None,
    stop: Optional[Callable[[], bool]] = None,
    heater_goes_off: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Test a tube that is warm in the socket; returned is the record to keep.

    *reference* — what it is compared with (``health_refs.resolve_reference``),
    *reference_mode* — the mode that asked for it. What *measurement_plan*, the
    emission switch and the warm-up do not say is taken of the card of the tube
    and of the config. *progress* hears every step and reading
    (``health_events``), *stop* is asked between them.

    The outputs stand at the operating point when it is over: whoever started
    the test takes them off. It ends early with an error of its own kind — a
    stop (``RuntimeError``), a power over its limit (``HealthProtectionError``),
    a trip of the tester (``ProtectionError``), an output, a grid or a heater
    that does not hold — and leaves no record then. The heater an emission step
    has lowered is given back whatever ended it, unless *heater_goes_off* says
    that whoever stopped the test takes it off.
    """
    targets = _parse_health_targets(measurement_plan, lamp, cfg)
    asked = _Asked(
        name=name, reference=reference, reference_mode=reference_mode,
        emission_enabled=bool(cfg.health_emission_enabled_default) if emission_enabled is None else emission_enabled,
        warmup_s=int(lamp.warmup_s if warmup_s is None else warmup_s))
    refs = _extract_refs(reference, lamp)
    ref_ia, together = _current_of_the_reference(refs, reference, targets.ug2_track_ua)
    refs = replace(refs, ia=ref_ia)

    run = _begin_a_test(client, cfg, calibration, targets, lamp_id, progress, stop)
    if asked.emission_enabled and run.stands.heater is None:
        # (it goes by lowering the heater: told of one that heats nothing, the
        # test ended on its last step with "the thread is broken")
        log.warning("Health: the tester does not feed the heater of this tube — its emission is not tested")
        asked = replace(asked, emission_enabled=False)
    at_plan = _setup_op(run, targets)

    # The servo brings Ia to the reference current before the slopes are
    # measured: S is then that of the same point of the curve as the reference's.
    servo = _servo_ug1_to_ref_ia(
        run, enabled=targets.bias_servo_enabled,
        # (of a reference made with a servo of its own S, R and K are of the
        # current that one had brought its tube to)
        ref_ia=(refs.ia_srk if refs.ia_srk is not None
                else _servo_reference(refs.ia, at_plan, together)),
        target_ug1=targets.target_ug1, ug1_top=_grid_top_for_s(cfg, targets), point_at_target=at_plan)
    point_op = at_plan
    if servo.status == BIAS_SERVO_OK:
        # The OP moved: every downstream consumer (Ia%, SRK centre, Pa,
        # emission sensitivity) must see where the tube actually sits.
        point_op, targets = servo.point, replace(targets, target_ug1=float(servo.ug1))

    slopes = _run_srk_phase(run, targets, point_op)
    # The sweeps break (not raise) on stop, leaving partial S/R/K. Abort
    # here so a stopped test never produces a "complete" result that could be
    # saved as a personal baseline.
    run.end_if_stopped()

    emission = EmissionOutcome()
    if asked.emission_enabled:
        emission = _run_emission(
            run, targets, asked.warmup_s, steepest=plateau_steepest(slopes.s, float(point_op.get("ia", 0.0))),
            heater_goes_off=heater_goes_off)
    else:
        # (the emission step begins with this reading)
        point_end = run.read(cfg.health_ia_samples)
        run.show(point_end, STEP_OP_END)
        run.keep(point_end, STEP_OP_END)

    found = _Found(at_plan=at_plan, point_op=point_op, servo=servo, slopes=slopes, emission=emission)
    compared = _compare(run, targets, asked, found, refs, together)
    record = _build_health_result(run, targets, asked, found, compared)
    drift = drift_of(record)
    if drift is not None and abs(drift.pct) > cfg.health_drift_mark_pct:
        log.warning("Health: the current of the tube has gone by %+.1f %% within the test - it had not settled, "
                    "and the figures are to be taken again", drift.pct)
    before = gone_while_held(record)
    if before is not None and abs(before.pct) > cfg.health_op_hold_drift_mark_pct:
        log.warning("Health: the current of the tube went by %+.1f %% while it was held - it is waking up after "
                    "a shelf, or has a poor contact", before.pct)
    return record
