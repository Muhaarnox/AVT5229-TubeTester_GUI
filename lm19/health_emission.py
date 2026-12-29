"""The emission test: the current of the tube on a lowered heater.

One lowered step tells how much of its current the cathode still gives; a
sweep goes on down until it has seen the knee (``health_knee``). The heater is
seconds on its way to every step and the cathode tens of seconds after it, with
the voltages on the tube, so the tube is looked at all the while — and
whatever ends the test, it gets back the heater the test has found it on.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple

from .analysis import _linear_regression
from .calibration import (
    CHANNEL_IA,
    CHANNEL_IG2,
    CHANNEL_IH,
    CHANNEL_UA,
    CHANNEL_UG1,
    CHANNEL_UH,
    CalibrationData,
)
from .constants import EPS, EPS_COARSE, IA_HW_SCALE
from .health_config import HealthConfig
from .health_events import (
    HEALTH_EVENT_EMISSION_SWEEP,
    HEALTH_EVENT_HEATER_NOT_BACK,
    HEALTH_EVENT_STEP,
    HEALTH_EVENT_UH80_STABILIZING,
    HEALTH_PHASE_UH80,
    HEATER_SHARE_KEY,
    STEP_EMISSION_100,
    STEP_EMISSION_80,
    HealthProgress,
)
from .health_knee import (
    KNEE_CONF_LOW,
    KNEE_CONF_OK,
    _PLATEAU_MAX_REL_SLOPE,
    EmissionKnee,
    _find_emission_knee,
    _sweep_needs_extension,
)
from .health_targets import (
    EMISSION_MODE_SINGLE,
    EMISSION_MODE_SWEEP,
    EMISSION_MODES,
    HealthTargets,
    _emission_grid_step,
    _emission_ratio_grid,
    emission_floor,
    emission_mode_of,
    emission_ratio_of,
)
from .health_tester import HealthRun, _raise_on_hw_error
from .protocol import PARAM_IH, PARAM_UH, encode_ih, encode_uh
from .safe_reset import PORT_ERRORS, ProtectionStands, bring, put_whatever_stands
from .scan.exceptions import ProtectionError
from .scan.io import _interruptible_sleep, end_over_an_open_grid, everything_read
from .scan.protection import HeaterOnItsWay, end_over_a_dead_heater, heater_reads_off

log = logging.getLogger(__name__)

# ── module local constants ──

# Empirical ETA heuristic for the Uh80 stabilization phase
# (``_run_stabilized_ia80``): when the Ia slope is above the stability
# threshold by some fraction f = (|slope| - slope_thr) / |slope|, the
# remaining time-to-stable is estimated as ``f × _UH80_ETA_MAX_S``
# seconds. f saturates at 1 (slope ≫ thr), so this constant sets the
# **upper bound** of any single ETA estimate; the caller still clamps
# to ``t_max_s - elapsed``. 10 s matches the typical observed
# stabilization tail across pentodes/triodes with cfg-default sample
# period of 0.5 s and window of 6 points.
_UH80_ETA_MAX_S = 10.0

# The current of a step of the emission test has settled when it goes on by no
# more than this share of itself in a second - or by the milliamperes of the
# config, where those are less. A cathode cools down in some ten seconds, and
# what is still to come is then a fiftieth of the current: a hundredth of a
# milliampere in a second, which an EL84 stands still by, is a per cent of an
# ECC83, whose worn cathode was read on its way down and passed for a sound one.
SETTLED_SHARE_PER_S = 0.002
# ... judged no oftener than this, and by no fewer readings.
_LEAST_SAMPLE_PERIOD_S = 0.5
_LEAST_READINGS_JUDGED = 3

# How often the heater of a step is looked at while it is on its way
# (``_bring_the_heater``), and the tube with it.
_HEATER_LOOK_S = 0.3


# ── A look at the tube while it waits ────────────────────────────────

def _what_stands(run: HealthRun) -> Dict[str, float]:
    """One look at the tube, for a wait that keeps an eye on it: corrected
    readings, those the user sees meanwhile. An error of the tester and a grid
    that has let go of its bias end the test here."""
    reads = everything_read(run.client, run.calibration)
    _raise_on_hw_error(int(reads["er"]))
    end_over_an_open_grid(run.client, run.stands.told_ug1, reads[CHANNEL_UG1])
    return reads


def _stabilizing(stands: Dict[str, float], elapsed_s: float, longest_s: int,
                 eta_s: float, slope: float = 0.0, stable: bool = False) -> HealthProgress:
    """What the window shows while a step of the emission test settles: the
    readings of the tube (it works out Pa from them) and the time left."""
    return {
        "event": HEALTH_EVENT_UH80_STABILIZING,
        "ua": stands[CHANNEL_UA],
        "elapsed_s": int(elapsed_s),
        "t_max_s": int(longest_s),
        "eta_s": int(eta_s),
        "ia_ma": stands[CHANNEL_IA],
        "ig2_ma": stands[CHANNEL_IG2],
        "uh": stands[CHANNEL_UH],
        "ih": stands[CHANNEL_IH],
        "slope_ma_per_s": slope,
        "stable": stable,
    }


# ── The heater to a step, and back ───────────────────────────────────

def _heater_on_the_wire(calibration: CalibrationData, by_voltage: bool, level: float) -> Tuple[str, int]:
    """The command that sets the heater of the tube to a level, V or A, on the
    channel it is fed by: a tube heated by its current (PCC84: uh=0) told a
    voltage of nothing would go cold in the middle of its test."""
    name, channel, encode = ((PARAM_UH, CHANNEL_UH, encode_uh) if by_voltage
                             else (PARAM_IH, CHANNEL_IH, encode_ih))
    return name, encode(calibration.apply_set(channel, level))


def _bring_the_heater(run: HealthRun, by_voltage: bool, level: float, settling_s: int) -> None:
    """The heater to a level of the emission test, until it stands there.

    It is seconds on its way with the voltages on the tube, and everything is
    looked at all the while. Waited for by the clock, a stop was not heard: the
    window had taken the heater off and said so when the test put it back. And
    a contact of the heater that had gone was waited for by the minute."""
    run.stands.heater = (by_voltage, level)
    try:
        bring(run.client, *_heater_on_the_wire(run.calibration, by_voltage, level))
    except ProtectionStands as exc:
        _raise_on_hw_error(exc.error)
    on_its_way = HeaterOnItsWay(by_voltage, level)
    while True:
        run.end_if_stopped()
        stands = _what_stands(run)
        end_over_a_dead_heater(stands, by_voltage, level)
        if on_its_way.is_there(stands[CHANNEL_UH if by_voltage else CHANNEL_IH]):
            return
        if on_its_way.comes_no_nearer(stands[CHANNEL_UH]):
            log.warning("The heater was told %.2f %s and stands at %.2f V, %.2f A: the step is read there",
                        level, "V" if by_voltage else "A", stands[CHANNEL_UH], stands[CHANNEL_IH])
            return
        run.tell(_stabilizing(stands, 0, settling_s, settling_s))
        _interruptible_sleep(_HEATER_LOOK_S, run.stop)


def _give_the_heater_back(run: HealthRun, by_voltage: bool, found_at: float,
                          heater_goes_off: Optional[Callable[[], bool]]) -> None:
    """The heater of the tube as the test found it, whatever ended its emission
    test: a cathode left short of heat under load is poisoned, and a tube kept
    by hand at 5.7 V stood at the 6.3 of its card after the test, with 5.7 in
    the field. Not waited for - nothing more is measured, and the voltages stand
    on the tube till the test is over - and not told at all when whoever stopped
    the test takes the heater off."""
    if heater_goes_off is not None and heater_goes_off():
        return
    run.stands.heater = (by_voltage, found_at)
    name, code = _heater_on_the_wire(run.calibration, by_voltage, found_at)
    try:
        put_whatever_stands(run.client, name, code)
    except PORT_ERRORS as exc:
        # (what ended the test, if anything did, is told by its own error)
        log.warning("The heater may not have its %.2f %s back: %s",
                    found_at, "V" if by_voltage else "A", exc)
        run.tell({"event": HEALTH_EVENT_HEATER_NOT_BACK, "channel": name, "failure": exc})


# ── Until the current has settled ────────────────────────────────────

def _slope(x: List[float], y: List[float]) -> float:
    result = _linear_regression(x, y)
    return result if result is not None else 0.0


def _settled_ma_per_s(cfg: HealthConfig, ia_ma: float, watched_s: float) -> float:
    """How fast a current that has settled may still go on, mA in a second. A
    share of it, up to the figure of the config - and no less than one step of
    its reading makes over the time it is judged by."""
    by_config = abs(float(cfg.health_emission_stable_slope_threshold_ma_per_s))
    return max(IA_HW_SCALE / max(watched_s, EPS_COARSE),
               min(by_config, SETTLED_SHARE_PER_S * abs(ia_ma)))


def _watched_s(cfg: HealthConfig) -> Tuple[float, int]:
    """How often the current of a step is read while it settles, s, and over
    how many of its readings it is judged."""
    return (max(_LEAST_SAMPLE_PERIOD_S, float(cfg.health_emission_sample_period_s)),
            max(_LEAST_READINGS_JUDGED, int(cfg.health_emission_stable_window_points)))


def _settles_within_s(cfg: HealthConfig, warmup_s: int) -> int:
    """How long the current of a step is given to settle, at most: past the
    least time there is to be room for judging it once more."""
    ratio = float(cfg.health_emission_stable_warmup_ratio)
    least, most = int(cfg.health_emission_stable_min_s), int(cfg.health_emission_stable_max_s)
    period_s, readings = _watched_s(cfg)
    return max(least + math.ceil(period_s * readings), min(most, int(ratio * max(0, warmup_s))))


@dataclass(frozen=True)
class Settled:
    """How the current of a step came to rest; empty where none was taken."""

    ia80: Optional[float] = None        # mA, the last that was read
    stable: Optional[bool] = None       # False — the longest time ran out first
    elapsed_s: Optional[int] = None
    t_max_s: Optional[int] = None
    eta_s_last: Optional[int] = None    # None as well where it ended before it was judged


def _run_stabilized_ia80(run: HealthRun, warmup_s: int) -> Settled:
    """The current of the tube on a lowered heater, once it has settled. The
    cathode cools down to it over some tens of seconds, and the current of a
    worn one stands still on the way, until the cathode can no longer give it:
    before the least time of the config it is not taken for settled. The tube is
    under voltage for up to two minutes, and its heater is looked at all the
    while."""
    cfg = run.cfg
    t_max_s, t_min_s = _settles_within_s(cfg, warmup_s), int(cfg.health_emission_stable_min_s)
    sample_period_s, window = _watched_s(cfg)

    started = time.monotonic()
    t_hist: List[float] = []
    ia_hist: List[float] = []
    eta_s_last: Optional[int] = None

    while True:
        run.end_if_stopped()
        elapsed = time.monotonic() - started
        stands = _what_stands(run)
        run.end_off_its_heater(stands)
        ia_ma = stands[CHANNEL_IA]
        t_hist.append(elapsed)
        ia_hist.append(ia_ma)

        stable = False
        slope_val = 0.0
        if len(ia_hist) >= window:
            x = t_hist[-window:]
            slope_val = _slope(x, ia_hist[-window:])
            slope_thr = _settled_ma_per_s(cfg, ia_ma, x[-1] - x[0])
            stable = abs(slope_val) <= slope_thr and elapsed >= t_min_s
            denom = max(abs(slope_val), EPS_COARSE)
            eta_s_last = 0 if stable else int(max(0.0, t_min_s - elapsed, min(
                t_max_s - elapsed,
                (abs(slope_val) - slope_thr) / denom * _UH80_ETA_MAX_S,
            )))

        run.tell(_stabilizing(
            stands, elapsed, t_max_s,
            eta_s_last if eta_s_last is not None else max(0.0, t_max_s - elapsed),
            slope_val, stable))
        if stable or elapsed >= t_max_s:
            return Settled(ia80=ia_ma, stable=stable, elapsed_s=int(elapsed), t_max_s=int(t_max_s),
                           eta_s_last=eta_s_last)
        _interruptible_sleep(sample_period_s, run.stop)


# ── The phase ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EmissionOutcome:
    """What the emission test has found; empty for a test taken without it."""

    ia100: Optional[float] = None       # mA, on the whole heater
    # mA, at the share of the heater the plan names (``emission_ratio_of``),
    # that heater as it was read, V or A, and how the current came to rest there
    ia80: Optional[float] = None
    uh80: Optional[float] = None
    settled: Settled = Settled()
    # one of KNEE_CONFIDENCES: low where a step did not settle, or the sweep
    # was cut short
    confidence: str = KNEE_CONF_OK
    mode: str = EMISSION_MODE_SINGLE    # one of EMISSION_MODES
    truncated: bool = False             # the time the config gives a sweep ran out
    # of a sweep alone: its steps, how far off its plateau a point is a fall,
    # and the knee found by it
    curve: Optional[List[Dict]] = None
    drop_pct: Optional[float] = None
    knee: EmissionKnee = EmissionKnee()


class _EmissionTest:
    """The heater taken down step by step, the current read at each."""

    def __init__(self, run: HealthRun, targets: HealthTargets, warmup_s: int, steepest: float) -> None:
        self._run = run
        self._targets = targets
        self._warmup_s = warmup_s
        self._steepest = steepest
        # Drive the heater on the channel the lamp actually uses. Current-heater
        # lamps (PCC84/85: uh=0, ih>0) driven by voltage would get Uh=0 — switching
        # the heater OFF mid-test and making the emission ratio garbage.
        self.by_voltage = targets.uh > 0.0
        self.whole = targets.uh if self.by_voltage else targets.ih
        found = run.stands.heater
        self.found_at = found[1] if found is not None and found[0] == self.by_voltage else self.whole
        self._settling_s = _settles_within_s(run.cfg, warmup_s)
        # reduced-heater life test from "Accurate Tube Testing Information
        # (tubetesting.yolasite.com)", see SOURCES_INDEX.md
        self._ratio = emission_ratio_of(targets, run.cfg)
        self._drop_pct = float(run.cfg.health_emission_knee_drop_pct)
        self._mode = EMISSION_MODE_SINGLE
        self._curve: List[Dict] = []
        self._ia100 = 0.0
        self._ia80: Optional[float] = None
        self._uh80 = self.whole
        self._settled = Settled()
        self._all_settled = True
        self._truncated = False

    def on_the_whole_heater(self) -> None:
        """The current every step is a share of."""
        run = self._run
        _bring_the_heater(run, self.by_voltage, self.whole, self._settling_s)
        if heater_reads_off(self.whole, self.found_at, self.by_voltage):
            # A tube tested on a lowered heater gets its whole one here, and its
            # cathode takes its time to warm up to it as it does to cool down: read
            # at once, the whole heater gave less than the lowered one after it.
            self._all_settled = bool(_run_stabilized_ia80(run, self._warmup_s).stable)
        point = run.read(run.cfg.health_ia_samples)
        run.keep(point, STEP_EMISSION_100)
        run.show(point, STEP_EMISSION_100)
        self._ia100 = float(point.get("ia", 0.0))
        self._curve = [{"uh": self.whole, "ia": self._ia100, "ratio": 1.0, "stable": True}]
        self._settled = Settled(ia80=self._ia100, stable=True, elapsed_s=0, t_max_s=0, eta_s_last=0)
        if abs(self._ratio - 1.0) <= EPS_COARSE:
            # A 1.0 single-point ratio means "no reduction": the plateau point
            # IS the reference point. The sweep grid excludes 1.0 (already
            # measured as ia100), so without this seed the ratio would come
            # back None in sweep mode but ~1.0 in single mode.
            self._ia80 = self._ia100

    def step_down(self) -> None:
        """The steps of the plan; a sweep goes on below them until it has seen
        its knee, for as long as the config gives it."""
        run = self._run
        self._mode = self._known_mode()
        sweeps = self._mode == EMISSION_MODE_SWEEP
        pending = ([r for r in _emission_ratio_grid(run.cfg, self._ratio) if r < 1.0]
                   if sweeps else [self._ratio])
        budget_s = max(0.0, float(run.cfg.health_emission_sweep_max_total_s))
        started, done = time.monotonic(), 0
        while pending:
            ratio = pending.pop(0)
            run.end_if_stopped()
            if sweeps and budget_s > 0.0 and done and time.monotonic() - started > budget_s:
                self._truncated = True
                log.warning("Emission sweep budget of %.0f s exhausted after %d "
                            "points — knee estimate uses the partial curve", budget_s, done)
                return
            done += 1
            self._step_to(ratio, done, len(pending))
            if sweeps and not pending:
                pending += self._deeper_than(ratio)

    def _known_mode(self) -> str:
        mode = emission_mode_of(self._targets, self._run.cfg)
        if mode in EMISSION_MODES:
            return mode
        log.warning("Unknown emission mode %r — falling back to %s",
                    mode, EMISSION_MODE_SINGLE)
        return EMISSION_MODE_SINGLE

    def _step_to(self, ratio: float, number: int, left: int) -> None:
        """The current at a share of the heater, once it has settled there."""
        run = self._run
        _bring_the_heater(run, self.by_voltage, self.whole * ratio, self._settling_s)
        settled = _run_stabilized_ia80(run, self._warmup_s)
        point = run.read(run.cfg.health_ia_samples)
        # (the one its current was read on, not the one it was told)
        heat = float(point[CHANNEL_UH if self.by_voltage else CHANNEL_IH])
        ia = float(point.get("ia", settled.ia80))
        run.keep(point, STEP_EMISSION_80, **{HEATER_SHARE_KEY: ratio})
        self._curve.append({"uh": heat, "ia": ia, "ratio": ratio, "stable": settled.stable})
        self._all_settled = self._all_settled and bool(settled.stable)
        run.show(point, STEP_EMISSION_80, **{HEATER_SHARE_KEY: ratio})
        if self._mode == EMISSION_MODE_SWEEP:
            run.tell({
                "event": HEALTH_EVENT_EMISSION_SWEEP,
                "step_idx": number,
                "total_steps": number + left,
                "uh": heat,
                "ratio": float(ratio),
                "ia_ma": ia,
                "ia100_ma": self._ia100,
            })
        # The configured single-point ratio is the one that defines
        # emission_ratio in every mode.
        if abs(ratio - self._ratio) <= EPS_COARSE:
            self._ia80, self._uh80, self._settled = ia, heat, settled

    def _deeper_than(self, ratio: float) -> List[float]:
        """The next step of the adaptive Miram descent, if there is to be one:
        past the configured grid the sweep keeps stepping down (same pace)
        until the steep branch holds two points, bounded by the absolute floor
        — brief starved operation is standard Miram practice, but the floor
        keeps the cathode out of prolonged deep emission limitation — and by
        the time budget. The last step clamps TO the floor rather than stopping
        one pace above it — the swept span (and so the reported
        "reserve at least ...") reaches the floor exactly."""
        if not _sweep_needs_extension(self._curve, self.whole, self._drop_pct, self._steepest):
            return []
        cfg = self._run.cfg
        deeper = max(round(ratio - _emission_grid_step(cfg), 4), round(emission_floor(cfg), 4))
        return [deeper] if deeper <= ratio - EPS else []

    def outcome(self) -> EmissionOutcome:
        sure = self._settled.stable and self._all_settled and not self._truncated
        found = EmissionOutcome(
            ia100=self._ia100, ia80=self._ia80, uh80=self._uh80, settled=self._settled,
            confidence=KNEE_CONF_OK if sure else KNEE_CONF_LOW, mode=self._mode, truncated=self._truncated)
        if self._mode != EMISSION_MODE_SWEEP:
            return found
        return replace(found, curve=self._curve, drop_pct=self._drop_pct,
                       knee=_find_emission_knee(self._curve, self.whole, self._drop_pct, self._steepest))


def _run_emission(run: HealthRun, targets: HealthTargets, warmup_s: int, *,
                  steepest: float = _PLATEAU_MAX_REL_SLOPE,
                  heater_goes_off: Optional[Callable[[], bool]] = None) -> EmissionOutcome:
    """Run emission test (100% Uh → reduced Uh → stabilize → measure).

    In ``EMISSION_MODE_SWEEP`` the heater walks a descending grid instead
    of a single reduced point, so the knee of the Ia(Uh) characteristic
    can be located. The configured single-point ratio always stays on the
    grid, which keeps ``emission_ratio`` comparable across modes and with
    every stored baseline. *steepest* — how steep the plateau of this tube
    may be (``plateau_steepest``). *heater_goes_off* — whether whoever stops
    the test takes the heater off: it is not given its whole back then.
    """
    run.tell({"event": HEALTH_EVENT_STEP, "step": HEALTH_PHASE_UH80})
    test = _EmissionTest(run, targets, warmup_s, steepest)
    test.on_the_whole_heater()
    tripped = False
    try:
        test.step_down()
    except ProtectionError:
        # (the tester has taken everything off: the cathode is under no load,
        # and what has tripped it may be this very heater)
        tripped = True
        raise
    finally:
        if not tripped:
            _give_the_heater_back(run, test.by_voltage, test.found_at, heater_goes_off)
    return test.outcome()
