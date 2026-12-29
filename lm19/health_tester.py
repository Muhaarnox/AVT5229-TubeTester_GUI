"""What a Health test sends to the tester and what it reads of it.

A :class:`HealthRun` is one test under way. Every command of a test and every
reading of the tube goes through it, so what has to be done with each of them
is done once: an output is brought by its correction and heard to come, the
grid is looked at whether it holds, a reading with an error of the tester or
off the heater is no reading, a stop is heard everywhere. The phases of a
test — the point here, the servo, the slopes and the emission in modules of
their own — are told in its words.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple

from .calibration import (
    CHANNEL_UA,
    CHANNEL_UG1,
    CHANNEL_UG2,
    CalibrationData,
    bias_it_comes_to,
)
from .config import LampConfig
from .constants import EPS_COARSE, MS_PER_S, MW_PER_W, PERCENT
from .health_config import HealthConfig
from .health_events import (
    HEALTH_EVENT_ANODE_SYNC,
    HEALTH_EVENT_LIVE_POINT,
    HEALTH_EVENT_OP_RAMP,
    HEALTH_EVENT_STEP,
    HEALTH_PHASE_OP,
    STEP_OP,
    HealthProgress,
)
from .health_hold import hold_at_the_point
from .health_targets import HealthTargets, powers_at_w, trips_at_w
from .protocol import (
    PARAM_AN,
    PARAM_UA,
    PARAM_UG1,
    PARAM_UG2,
    LM19Serial,
    decode_ug1,
    encode_ug1,
    reads_as_told,
)
from .safe_reset import PORT_ERRORS, VOLTAGES_ON_THE_TUBE, begin_on_anode
from .scan import _read_measurement_point, _set_param_calibrated, _set_param_with_settle
from .scan.exceptions import (
    PROTECTION_OF_THE_ANODE,
    PROTECTION_OF_THE_SCREEN,
    HealthProtectionError,
    HealthProtectionPayload,
    OutputNotThereError,
    ProtectionError,
)
from .scan.io import end_over_an_open_grid, trip_words
from .scan.protection import (
    _exceeds_pa,
    _exceeds_pg2,
    end_off_the_heater,
    heater_the_tester_feeds,
    until_the_heater_stands,
)

log = logging.getLogger(__name__)

# ── module local constants ──
# The pause between two readings of a point where the config names none, ms.
_SAMPLE_DELAY_MS = 50
# The grid comes to the operating point by no smaller steps, V.
_LEAST_RAMP_STEP_V = 0.1
# The way of the anode of a triode, or of a screen, under the locked grid: by so
# much at a time above the voltage the lock shuts the tube up to. That is the
# bias times the amplification factor of the card, as far as one specimen is
# like the next - or the least factor there is, where the card says none.
_RISE_STEP_V = 25.0
_MU_IS_THIS_SURE = 0.8
_LEAST_MU_OF_A_TRIODE = 2.0
_LEAST_MU_OF_A_SCREEN = 6.0


def _raise_on_hw_error(er_raw: int) -> None:
    """The protection of the tester has tripped: the test is over."""
    if er_raw:
        raise ProtectionError(trip_words(er_raw), er_raw)


@dataclass
class Stands:
    """Where the outputs of the tester stand, as a test knows them: physical
    volts, as it found each and then as it read it once it was set. How long
    an output is waited for goes by how far it is."""

    ua: float
    ug1: float
    ug2: float
    # what the grid was told, as far as it goes (0: nothing yet)
    told_ug1: float = 0.0
    # whether the heater is set by its voltage, and where it is to stand:
    # where the test found it, then where its emission steps put it (None:
    # the tester feeds none, and nothing is asked of it)
    heater: Optional[Tuple[bool, float]] = None


@dataclass
class HealthRun:
    """A Health test under way: the tester it drives, the tube in it, who
    listens to the test and who may stop it, and what its record keeps of the
    readings: the points, and how the current went while the tube was held."""

    client: LM19Serial
    cfg: HealthConfig
    calibration: CalibrationData
    lamp: LampConfig
    lamp_id: str
    ug2_mode: str
    stands: Stands
    progress: Optional[Callable[[HealthProgress], None]] = None
    stop: Optional[Callable[[], bool]] = None
    points: List[Dict] = field(default_factory=list)
    held: Optional[Dict[str, Any]] = None

    # ── who listens, and who may stop it ─────────────────────────────

    def is_stopped(self) -> bool:
        return self.stop is not None and self.stop()

    def end_if_stopped(self) -> None:
        if self.is_stopped():
            raise RuntimeError("Health test stopped")

    def tell(self, event: HealthProgress) -> None:
        if self.progress is not None:
            self.progress(event)

    def show(self, point: Dict, step: str, **more: Any) -> None:
        """A reading, for whoever watches the test."""
        self.tell({"event": HEALTH_EVENT_LIVE_POINT, "point": {**point, "step": step, **more}})

    def keep(self, point: Dict, step: str, **more: Any) -> None:
        """... and for the record."""
        self.points.append({**point, "step": step, **more})

    # ── the outputs ──────────────────────────────────────────────────

    def set_ua(self, volts: float, *, has_to_come: bool = False) -> None:
        """The anode to a voltage. *has_to_come* - the test is of no use
        without it (``OutputNotThereError``); else it goes on where it came."""
        cfg = self.cfg
        self.stands.ua = _set_param_calibrated(
            self.client, PARAM_UA, volts, self.stands.ua, self.calibration,
            settle_per_volt_s=cfg.health_ua_settle_per_volt_s,
            settle_base_s=cfg.health_ua_settle_base_s,
            tolerance=cfg.health_ua_tolerance_v, max_retries=cfg.health_ua_retries,
            stop=self.stop, refuse=partial(OutputNotThereError, PARAM_UA) if has_to_come else None)

    def set_ug2(self, volts: float, *, has_to_come: bool = False) -> None:
        """The screen, in the same way."""
        cfg = self.cfg
        self.stands.ug2 = _set_param_calibrated(
            self.client, PARAM_UG2, volts, self.stands.ug2, self.calibration,
            settle_per_volt_s=cfg.health_ug2_settle_per_volt_s,
            settle_base_s=cfg.health_ug2_settle_base_s,
            tolerance=cfg.health_ug2_tolerance_v, max_retries=cfg.health_ug2_retries,
            stop=self.stop, refuse=partial(OutputNotThereError, PARAM_UG2) if has_to_come else None)

    def set_the_grid(self, ug1: float) -> None:
        """The grid to a bias of the test, by its correction - and a look at
        whether it holds it (``GridNotHeldError``)."""
        cfg, stands = self.cfg, self.stands
        # on its way it stands at either of the two
        stands.told_ug1 = max(stands.told_ug1, ug1)
        stands.ug1 = _set_param_calibrated(
            self.client, PARAM_UG1, ug1, stands.ug1, self.calibration,
            settle_per_volt_s=cfg.health_ug1_settle_per_volt_s,
            settle_base_s=cfg.health_ug1_settle_base_s,
            tolerance=cfg.health_ug1_tolerance_v, max_retries=cfg.health_ug1_retries,
            encode_fn=encode_ug1, decode_fn=decode_ug1, stop=self.stop)
        if self.is_stopped():
            return
        stands.told_ug1 = bias_it_comes_to(self.calibration, ug1)
        end_over_an_open_grid(self.client, stands.told_ug1, stands.ug1)

    def lock_the_grid(self, *, as_it_begins: bool = False) -> None:
        """Drive Ug1 to the safe lock: the tube is closed - or, its grid standing
        open, the test ends here with nothing on it (``GridNotHeldError``).

        The command goes out RAW: apply_set could shift
        the bias toward 0 V = maximum anode current, the dangerous direction.
        The reading that is waited for is that of a grid told so: where the raw
        command brings it (``set_inverse``), as the instrument reads it there
        (``read_inverse``). Either left out, a correction larger than the
        tolerance burns every retry here.

        A stop does not cut it short: whatever ends the test, the tube is to
        be closed. *as_it_begins* - the test has put nothing on the tube yet:
        whoever stops it takes all of it off, and is not kept waiting for the
        grid to come there. (From the point of an EL84 left by hand that takes
        five seconds, and the port could not be closed.)
        """
        cfg, calibration, stands = self.cfg, self.calibration, self.stands
        lock = float(cfg.ug1_after_stop)
        try:
            comes_to = calibration.set_inverse(CHANNEL_UG1, lock)
            reads = calibration.read_inverse(CHANNEL_UG1, comes_to)
        except ValueError as exc:
            # a correction that says nothing: the lock goes out all the same
            log.warning("Where the locked grid stands is not known: %s", exc)
            comes_to = reads = lock
        raw_actual = _set_param_with_settle(
            self.client, PARAM_UG1, lock, stands.ug1,
            cfg.health_ug1_settle_per_volt_s, cfg.health_ug1_settle_base_s,
            cfg.health_ug1_tolerance_v, cfg.health_ug1_retries,
            encode_fn=encode_ug1, decode_fn=decode_ug1,
            verify_target=reads, stop=self.stop if as_it_begins else None,
        )
        stands.ug1 = calibration.apply_read(CHANNEL_UG1, raw_actual)
        stands.told_ug1 = comes_to
        end_over_an_open_grid(self.client, comes_to, stands.ug1)

    def lock_the_grid_after(self, trip: Optional[BaseException]) -> None:
        """Drive Ug1 back to the safe lock after a protection trip.

        Shared by every phase that drives Ug1 under protection, so a new
        phase cannot ship a subtly different restore.
        """
        try:
            self.lock_the_grid()
        except Exception as restore_exc:
            # whatever it is, the tube may stand open: that has to be told
            log.warning("Failed to restore Ug1 to safe lock after protection trip: %s",
                        restore_exc)
            # The tube may NOT be cut off — flag it so the protection
            # dialog warns the operator (failure-visibility rule).
            payload = getattr(trip, "payload", None)
            if payload is not None:
                payload.ug1_restore_failed = True

    # ── the readings ─────────────────────────────────────────────────

    def read(self, samples: int) -> Dict:
        """One point of the test, its current averaged over so many readings.
        An error of the tester ends it, and so does a grid that has let go of
        its bias since it was set: a short that comes with the heat reads as a
        strong tube, and stood at twice its power."""
        delay_s = getattr(self.cfg, "health_ia_sample_delay_ms", _SAMPLE_DELAY_MS) / MS_PER_S
        point = _read_measurement_point(self.client, self.calibration, samples, delay_s)
        _raise_on_hw_error(point.get("er", 0))
        end_over_an_open_grid(self.client, self.stands.told_ug1, float(point["ug1"]))
        self.end_off_its_heater(point)
        return point

    def end_off_its_heater(self, point: Dict) -> None:
        """End a test whose heater has gone or sagged since it was set - a
        contact of its pin, its supply: the phases of the test looked at the
        errors of the tester alone, and a tube that cooled down on the way came
        out "replace, 37 %", with the emission of a spent cathode."""
        if self.stands.heater is not None:
            end_off_the_heater(point, *self.stands.heater)

    # ── the powers of the tube ───────────────────────────────────────

    def trips_at_w(self) -> Dict[str, float]:
        """The power of the anode and of the screen the test is ended over."""
        return trips_at_w(self.lamp, self.cfg)

    def held_under_w(self, pa_pct: float) -> Dict[str, float]:
        """... and the power the tube is kept at its point under, *pa_pct* being
        that of the anode, % of its rating. (Never less than the ratings: a nought
        would be nothing watched.)"""
        return powers_at_w(self.lamp, max(PERCENT, pa_pct), max(PERCENT, self.cfg.health_op_hold_pig2_pct))

    @staticmethod
    def over_its_power(point: Dict, limits_w: Dict[str, float]) -> Optional[str]:
        """Which of the two powers is over its limit; ``None`` - neither is."""
        if _exceeds_pa(point, limits_w[PROTECTION_OF_THE_ANODE]):
            return PROTECTION_OF_THE_ANODE
        if _exceeds_pg2(point, limits_w[PROTECTION_OF_THE_SCREEN], ug2_nominal=point.get("ug2", 0.0)):
            return PROTECTION_OF_THE_SCREEN
        return None

    def read_on_the_way(self) -> Dict:
        """The single reading a step of the way to a point is judged by. Over a
        power it is taken once more: one wild reading - of a contact, of the
        converter - ended the test of a sound tube at "23.3 W" of the 7.8 it
        stood at."""
        point = self.read(1)
        return self.read(1) if self.over_its_power(point, self.trips_at_w()) is not None else point

    def end_over_a_power(self, point: Dict, *, step_idx: int, total_steps: int,
                         start_ug1: float, target_ug1: float, held_s: Optional[float] = None) -> None:
        """Raise ``HealthProtectionError`` if Pa or Pg2 exceed the safety
        limit. The screen is watched where a voltage stands on it. *held_s* - the
        tube has come to its point and has been held there for so long.

        DELIBERATELY called only on the way to an operating point, NOT in the
        S/R/Sg2 sweep phases (accepted by design): the steps the program takes
        around the OP are small (S·δUg1, ±δUa) and last seconds, while a soft
        check there would add false-trip aborts on a single noisy point — and
        those of a plan are held back beforehand (``health_targets.srk_steps``).
        The hardware Er register remains the per-point backstop in every phase.
        """
        lamp, cfg, kind = self.lamp, self.cfg, self.over_its_power(point, self.trips_at_w())
        if kind is None:
            return
        if kind == PROTECTION_OF_THE_ANODE:
            name, volts, current = "Pa", "ua", "ia"
            rating_w, safety_pct = lamp.pa_max, float(cfg.health_pa_safety_pct)
        else:
            name, volts, current = "Pg2", "ug2", "ig2"
            rating_w, safety_pct = lamp.pig2_max, float(cfg.health_pig2_safety_pct)
        measured_w, limit_w = point[volts] * point[current] / MW_PER_W, self.trips_at_w()[kind]
        raise HealthProtectionError(
            f"{name} protection: {name}={measured_w:.2f} W > limit={limit_w:.2f} W "
            f"({volts.capitalize()}={point[volts]:.1f} V, {current.capitalize()}={point[current]:.2f} mA) "
            + (f"at ramp step {step_idx}/{total_steps}" if held_s is None
               else f"after {held_s:.0f} s at the operating point"),
            HealthProtectionPayload(
                kind=kind,
                ua=float(point["ua"]), ug1=float(point["ug1"]), ug2=float(point.get("ug2", 0.0)),
                ia_ma=float(point["ia"]), ig2_ma=float(point.get("ig2", 0.0)),
                measured_w=measured_w, limit_w=limit_w, datasheet_max_w=rating_w, safety_pct=safety_pct,
                step_idx=step_idx, total_steps=total_steps, start_ug1=start_ug1, target_ug1=target_ug1,
                tube_type=lamp.tube_type, lamp_id=self.lamp_id, topology=lamp.topology,
                ug2_mode=self.ug2_mode, held_s=held_s))


# ── The beginning of a test ──────────────────────────────────────────

def _set_an_with_readback(client: LM19Serial, requested_an: int,
                          stop: Optional[Callable[[], bool]] = None) -> Dict:
    """Set anode selector and return confirmed value from device."""
    begin_on_anode(client, requested_an, stop=stop)
    try:
        confirmed_raw = client.get_param(PARAM_AN, real=True)
        confirmed_an = int(confirmed_raw)
        return {
            "confirmed": True,
            "requested_an": int(requested_an),
            "actual_an": confirmed_an,
        }
    except PORT_ERRORS as exc:
        log.warning("An readback failed, keeping last confirmed LivePanel value: %s", exc)
        return {
            "confirmed": False,
            "requested_an": int(requested_an),
            "actual_an": None,
            "error": str(exc),
        }


def _heater_it_stands_on(client: LM19Serial, calibration: CalibrationData,
                         stop: Optional[Callable[[], bool]]) -> Optional[Tuple[bool, float]]:
    """The heater as the test finds it: the test sets it only for its emission
    steps, and until then it is to stay where it is. One still on its way to
    where it was told is waited for, before anything stands on the tube: the
    test before has just given it its whole voltage back."""
    heater = heater_the_tester_feeds(client, calibration)
    if heater is not None:
        until_the_heater_stands(client, *heater, calibration, stop=stop)
    return heater


def _begin_a_test(client: LM19Serial, cfg: HealthConfig, calibration: CalibrationData,
                  targets: HealthTargets, lamp_id: str,
                  progress: Optional[Callable[[HealthProgress], None]],
                  stop: Optional[Callable[[], bool]]) -> HealthRun:
    """A test begins: the tube is on the anode of its plan, and it is known
    where the outputs and the heater stand."""
    an_sync = _set_an_with_readback(client, targets.an, stop)
    if progress is not None:
        progress({"event": HEALTH_EVENT_ANODE_SYNC, **an_sync})

    if targets.lamp.is_triode:
        # It has no screen to set, and what the Manual tab or the tube before
        # has left on that output would stand there to the end of the test:
        # taken off raw, before anything is raised, as a scan and S/R/K do
        client.set_param(PARAM_UG2, 0)

    # (physical volts: the settle converts to the command domain itself, so
    # what is read at the start is calibrated)
    stands = Stands(
        ua=calibration.apply_read(CHANNEL_UA, float(client.get_param(PARAM_UA, real=True))),
        ug1=calibration.apply_read(CHANNEL_UG1, float(decode_ug1(client.get_param(PARAM_UG1, real=True)))),
        ug2=calibration.apply_read(CHANNEL_UG2, float(client.get_param(PARAM_UG2, real=True))),
    )
    stands.heater = _heater_it_stands_on(client, calibration, stop)
    return HealthRun(client, cfg, calibration, targets.lamp, lamp_id, targets.ug2_mode, stands, progress, stop)


# ── The way to the operating point ───────────────────────────────────

def _way_from_the_lock(cfg: HealthConfig, target_ug1: float) -> List[float]:
    """The biases the grid goes through from its lock to *target_ug1*."""
    start_ug1 = float(cfg.ug1_after_stop)
    step_v = max(_LEAST_RAMP_STEP_V, float(cfg.health_op_ug1_ramp_step_v))
    distance = abs(target_ug1 - start_ug1)
    total = max(1, int(distance / step_v))
    if total * step_v < distance - EPS_COARSE:
        total += 1
    direction = 1.0 if target_ug1 > start_ug1 else -1.0
    # (the last step always lands exactly on the target)
    return [start_ug1 + direction * step_v * i for i in range(1, total)] + [target_ug1]


def _ramp_ug1_to_op(run: HealthRun, target_ug1: float) -> Dict:
    """Step Ug1 from safe lock to target with Pa/Pg2 protection per step.

    Pre-condition: caller has already set Ug1 to ``cfg.ug1_after_stop``
    (safe lock), Ua to target, and Ug2 to target. The tube is therefore
    biased fully closed before any anode/screen voltage was applied.

    Steps Ug1 toward ``target_ug1`` by ``cfg.health_op_ug1_ramp_step_v``
    (default 1 V). After each step, takes a single-shot measurement and looks
    at the powers of the tube (``end_over_a_power``). On trip, the function
    restores Ug1 to the safe-lock value before re-raising, so the tube is left
    closed.

    Returns the last of them, taken at the target. ``_setup_op`` takes an
    averaged reading of its own there.
    """
    start_ug1, way = float(run.cfg.ug1_after_stop), _way_from_the_lock(run.cfg, target_ug1)
    has_a_screen = not run.lamp.is_triode
    try:
        for i, step_ug1 in enumerate(way, start=1):
            run.end_if_stopped()
            run.set_the_grid(step_ug1)
            pt = run.read_on_the_way()
            run.end_over_a_power(pt, step_idx=i, total_steps=len(way),
                                 start_ug1=start_ug1, target_ug1=target_ug1)
            run.tell({
                "event": HEALTH_EVENT_OP_RAMP,
                "step_idx": i,
                "total_steps": len(way),
                "ug1": float(pt["ug1"]),
                "target_ug1": float(target_ug1),
                "start_ug1": start_ug1,
                "ua": float(pt["ua"]),
                "ug2": float(pt.get("ug2", 0.0)),
                # Heater travels with every ramp step: a live display fed
                # a heater-less event cannot tell "not reported" from
                # "heater off" and renders a false 0 V / 0 A.
                "uh": float(pt.get("uh", 0.0)),
                "ih": float(pt.get("ih", 0.0)),
                "ia_ma": float(pt["ia"]),
                "ig2_ma": float(pt.get("ig2", 0.0)) if has_a_screen else None,
                "pa_w": float(pt["ua"]) * float(pt["ia"]) / MW_PER_W,
                "pg2_w": (float(pt.get("ug2", 0.0)) * float(pt.get("ig2", 0.0))
                          / MW_PER_W) if has_a_screen else None,
            })
        return pt
    except HealthProtectionError as trip:
        run.lock_the_grid_after(trip)
        raise


def _rises_under_the_lock(start: float, target: float, lamp: LampConfig,
                          cfg: HealthConfig) -> List[float]:
    """The voltages on the way of one that tells on the current of the tube -
    the anode of a triode, the screen of a pentode - with the grid at its lock.

    Up to where the lock shuts the tube, by the amplification factor of its
    card, it goes in one step: for most tubes that is all of the way. Above
    it, or where the card does not say, by ``_RISE_STEP_V`` at a time."""
    mu = float(lamp.k or 0.0) or (_LEAST_MU_OF_A_TRIODE if lamp.is_triode
                                  else _LEAST_MU_OF_A_SCREEN)
    shut_up_to = abs(float(cfg.ug1_after_stop)) * mu * _MU_IS_THIS_SURE
    first = max(start, min(target, shut_up_to))
    if target <= first:
        return [target]
    count = math.ceil((target - first) / _RISE_STEP_V)
    steps = [first + (target - first) * i / count for i in range(1, count + 1)]
    return steps if first <= start else [first, *steps]


def _look_under_the_lock(run: HealthRun, target_ug1: float) -> None:
    """What the tube draws with its grid locked, against its powers. Over one
    of them the voltages are taken off: there is nothing left to close it
    with."""
    if run.is_stopped():
        return
    try:
        run.end_over_a_power(
            run.read_on_the_way(), step_idx=0, total_steps=len(_way_from_the_lock(run.cfg, target_ug1)),
            start_ug1=float(run.cfg.ug1_after_stop), target_ug1=target_ug1)
    except HealthProtectionError:
        for name in VOLTAGES_ON_THE_TUBE:
            run.client.set_param(name, 0)
        raise


def _setup_op(run: HealthRun, targets: HealthTargets) -> Dict:
    """Drive the tube to OP via a safe-locked Ug1 ramp. Returns the reading
    there, the first point of the record.

    Sequence:
      1. Ug1 → safe lock (``cfg.ug1_after_stop``, typically −24 V) before any
         anode/screen voltage is applied.
      2. Ua → target_ua, Ug2 → target_ug2 (skipped for true triodes). The lock
         does not shut every tube: the one of the two that tells on its current
         comes up in steps, with Pa/Pg2 protection after each
         (``_rises_under_the_lock``).
      3. Ramp Ug1: safe_lock → target_ug1 in ``cfg.health_op_ug1_ramp_step_v``
         steps (default 1 V), with the same protection.
      4. The tube is held there (``targets.hold_s``, ``hold_pa_pct``): what is
         read after it is of a tube warmed by its own power (``health_hold``).
      5. Final precise OP read on ``cfg.health_ia_samples`` samples.

    The steps are what protects the tube: a dud / shorted / over-emissive
    tube trips before reaching the planned point instead of running at it.
    """
    lamp, cfg, target_ug1 = run.lamp, run.cfg, targets.target_ug1
    run.tell({"event": HEALTH_EVENT_STEP, "step": HEALTH_PHASE_OP})
    run.lock_the_grid(as_it_begins=True)
    if lamp.is_triode:
        for ua in _rises_under_the_lock(run.stands.ua, targets.target_ua, lamp, cfg):
            run.set_ua(ua, has_to_come=True)
            _look_under_the_lock(run, target_ug1)
    else:
        # (a pentode takes next to nothing of its anode while its screen is down)
        run.set_ua(targets.target_ua, has_to_come=True)
        for ug2 in _rises_under_the_lock(run.stands.ug2, targets.target_ug2, lamp, cfg):
            run.set_ug2(ug2, has_to_come=True)
            _look_under_the_lock(run, target_ug1)

    _ramp_ug1_to_op(run, target_ug1)
    if not reads_as_told(PARAM_UG1, bias_it_comes_to(run.calibration, target_ug1), run.stands.ug1,
                         cfg.health_ug1_tolerance_v):
        raise OutputNotThereError(PARAM_UG1, target_ug1, run.stands.ug1)

    if targets.hold_s > 0:
        run.held = hold_at_the_point(run, targets.hold_s, targets.hold_pa_pct)
    point = run.read(cfg.health_ia_samples)
    run.show(point, STEP_OP)
    run.keep(point, STEP_OP)
    return point
