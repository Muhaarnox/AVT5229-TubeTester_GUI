"""Hardware I/O helpers for scan: settle/verify + measurement read.

These functions wrap the raw protocol layer with retry / verification /
calibration application. Used by both ``run_scan`` (in runner.py) and
``measure_srk`` (in srk.py).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import partial
from statistics import median
from typing import Callable, Dict, List, Mapping, Optional, Tuple
from lm19.calibration import (
    CAL_SET,
    CHANNEL_IA,
    CHANNEL_IG2,
    CHANNEL_IH,
    CHANNEL_OF_PARAM,
    CHANNEL_UA,
    CHANNEL_UG1,
    CHANNEL_UG2,
    CHANNEL_UH,
    CalibrationData,
    bias_it_comes_to,
)
from lm19.protocol import (
    PARAM_IH, PARAM_UA, PARAM_UG1, PARAM_UG2, PARAM_UH,
    LM19Serial, decode_err, decode_snapshot, decode_ug1, encode_ih, encode_ug1,
    encode_uh, reads_as_told,
)
from lm19.constants import (
    GRID_NOT_HELD_LEAST_V,
    GRID_NOT_HELD_SHARE,
    GRID_NOT_HELD_V,
)
from lm19.safe_reset import OUTPUT_ANODE, OUTPUT_SCREEN, PORT_ERRORS, holds, standing_error
from lm19.scan.exceptions import GridNotHeldError, OutputNotThereError, ProtectionError
from lm19.scan.events import COUNT_OFF_SETPOINT, COUNT_READ_AGAIN, COUNT_UNSTABLE
from lm19.scan.transition import Outputs

log = logging.getLogger(__name__)


_IA_OUTLIER_FLOOR = 0.5  # mA — outlier check needs one sample above this
_SETTLE_CHUNK_S = 0.05   # interruptible-sleep granularity for settle waits

# Sample-count thresholds of _robust_average
_TRIMMED_MEAN_MIN_N = 5  # drop min+max, average the rest
_MEDIAN_MIN_N = 3        # below this a plain mean is all the data allows

# MAD rejection of Ia samples, applied only after an outlier was detected
_MAD_REJECT_K = 3.0     # distance from the median, in MADs
_MAD_FLOOR_MA = 0.05    # ~2.5 LSB of the 20 mA range — tolerance floor for
                        # MAD = 0 (identical samples) and quantization noise
_MIN_KEPT_SAMPLES = 3   # never average fewer than this many survivors
_TOL_REL_EPS = 1e-9     # boundary padding against float round-off


def _interruptible_sleep(
    duration_s: float, stop: Optional[Callable[[], bool]]
) -> bool:
    """Sleep ``duration_s`` in small chunks, returning ``True`` as soon as
    ``stop()`` becomes true (without sleeping the remainder); ``False`` if the
    full duration elapsed. With ``stop=None`` it is a plain blocking sleep.

    Failure-visibility principle 3: worker-thread waits must be cancellable so Cancel
    is responsive even during a multi-second settle (SRK Ug1 can reach ~28 s).
    """
    if stop is None:
        if duration_s > 0:
            time.sleep(duration_s)
        return False
    if stop():
        return True
    slept = 0.0
    while slept < duration_s:
        chunk = min(_SETTLE_CHUNK_S, duration_s - slept)
        time.sleep(chunk)
        slept += chunk
        if stop():
            return True
    return False


def release_other_heater_channel(client: LM19Serial, by_voltage: bool) -> None:
    """Take off the setpoint of the heater channel a tube does not use.

    The tester keeps Uh and Ih as two setpoints and moves one PWM by both:
    set together, the two loops undo each other and the heater stays where
    it stood. A tube heated by its current, put in after one of 12.6 V,
    stayed at the 12.5 V of the tube before. The zero goes first, so that
    the tube gets its own heater from nothing, and raw, as every zero does."""
    client.set_param(PARAM_IH if by_voltage else PARAM_UH, 0)


def command_heater(client: LM19Serial, uh: float, ih: float,
                   calibration: Optional[CalibrationData] = None, *,
                   stop: Optional[Callable[[], bool]] = None) -> None:
    """Command the heater of a run: its voltage or, with none, its current.
    With neither the heater is left as it is — and so it is after a stop was
    asked for (*stop*): an emergency stop zeroes the heater on another
    thread, and set after that it would stay on under the word "stopped"."""
    if uh <= 0 and ih <= 0:
        return
    by_voltage = uh > 0
    channel, value = (CHANNEL_UH, uh) if by_voltage else (CHANNEL_IH, ih)
    if calibration is not None:
        value = calibration.apply_set(channel, value)
    release_other_heater_channel(client, by_voltage)
    if stop is not None and stop():
        return
    if by_voltage:
        client.set_param(PARAM_UH, encode_uh(value))
    else:
        client.set_param(PARAM_IH, encode_ih(value))


def _came(name: str, target: float, expected: float, reads: float, tolerance: float) -> bool:
    """Whether an output reads as one that was told *target* should
    (*expected*, both as the tester has them). Of one that was switched off no
    reading is too low: what a calibration expects there is the far end of a
    line drawn through the voltages it was made at."""
    if target <= 0.0 and name != PARAM_UG1 and reads <= expected:
        return True
    return reads_as_told(name, expected, reads, tolerance)


def everything_read(client: LM19Serial, calibration: Optional[CalibrationData]) -> Dict[str, float]:
    """All that the tester measures, of one frame: keyed like a point and
    corrected; the range of the anode current (``ia_range``) and the error
    register (``er``) as they come."""
    reads = decode_snapshot(client.get_snapshot())
    if calibration is None:
        return reads
    corrected = {channel: calibration.apply_read(channel, reads[channel]) for channel in (
        CHANNEL_UA, CHANNEL_UG1, CHANNEL_UG2, CHANNEL_IG2, CHANNEL_UH, CHANNEL_IH)}
    corrected[CHANNEL_IA] = calibration.apply_read(CHANNEL_IA, reads["ia"], ia_range=reads["ia_range"])
    return {**reads, **corrected}


def trip_words(er: int) -> str:
    """What the error register of the tester says, for a message."""
    return "Hardware protection: " + (
        ", ".join(short for short, _key in decode_err(er)) or f"Er=0x{er:02X}")


def _count(stats: Optional[Dict[str, int]], what: str) -> None:
    """One more of these (``COUNTS_OF_A_RUN``), for a run that counts."""
    if stats is not None:
        stats[what] = stats.get(what, 0) + 1


def _is_held(client: LM19Serial, name: str, code: int) -> bool:
    """Whether the tester holds the setpoint it was sent, as the wire carries
    it. One that says nothing is not known to have lost it: whoever waits for
    the output finds out."""
    try:
        return holds(client, name, code)
    except PORT_ERRORS as exc:
        log.info("What is held for %s was not read: %s", name, exc)
        return True


def _may_go_out(client: LM19Serial, name: str, target: float,
                tolerance: float, stop: Optional[Callable[[], bool]]) -> bool:
    """Whether a setpoint may be sent: asked right before every command, the
    first one and a repeat.

    Not after a stop was asked for: if an emergency zero just ran, the
    setpoint would re-energize the output.

    And no high voltage over the error of a trip (raises). The protection
    of the tester takes it off and keeps its error until somebody turns
    the knob; the anode trips no second time, and 250 V sent again stood
    on the short for as long as the run asked the user what to do. (The
    bias of the grid, a zero and the heater go out whatever error stands:
    they make a tube safe, or their protection trips again.) The question
    takes its time: a stop may have come meanwhile.
    """
    if stop is not None and stop():
        return False
    if name not in (OUTPUT_ANODE, OUTPUT_SCREEN) or abs(target) <= tolerance:
        return True
    er = standing_error(client)
    if er:
        raise ProtectionError(
            f"{trip_words(er)} ({name}: target={target:.1f})", er)
    return stop is None or not stop()


def _raise_a_trip(client: LM19Serial, name: str, target: float,
                  tolerance: float, actual: float,
                  decode: Callable[[int], float]) -> None:
    """Of an output that did not come where it was told: ``ProtectionError``
    where the firmware has zeroed its setpoint. OVERIA zeroes uaset/ug2set,
    OVERIH zeroes uhset/ihset."""
    if abs(target) <= tolerance:
        return
    try:
        held = decode(client.get_param(name, real=False))
        if abs(held) >= tolerance:
            return
        er = standing_error(client)
    except PORT_ERRORS:
        return
    raise ProtectionError(
        f"{trip_words(er) if er else 'Device protection active'} "
        f"({name}: target={target:.1f}, setpoint={held:.1f}, "
        f"actual={actual:.1f})", er)


def _set_param_with_settle(
    client: LM19Serial,
    name: str,
    target: float,
    prev_value: float,
    settle_per_volt_s: float,
    settle_base_s: float,
    tolerance: float,
    max_retries: int,
    encode_fn: Optional[Callable[[float], int]] = None,
    decode_fn: Optional[Callable[[int], float]] = None,
    *,
    verify_target: Optional[float] = None,
    stop: Optional[Callable[[], bool]] = None,
    stats: Optional[Dict[str, int]] = None,
    refuse: Optional[Callable[[float, float], Exception]] = None,
) -> float:
    """Set a parameter with dynamic settle time and verification.

    Settle time = |target - prev_value| * settle_per_volt_s + settle_base_s.
    After settle, reads back the real value and retries if outside tolerance.
    Returns the actual (decoded) value read from the device.

    The pipe is raw — no calibration inside. *verify_target* is the
    device-domain reading expected for the commanded target
    (``calibration.read_inverse(target_phys)``); ``None``
    compares the reading against *target* itself. The setpoint
    protection check always uses *target*: the setpoint never passes
    through the ADC, so the command domain is the correct one there.

    An output that does not come where it was told is written to the log and
    counted in *stats*, and what it reads is returned. For a run that is of
    no use without it *refuse* makes the error to raise, of the target and
    the reading: asked again by the caller, against the target alone, an
    output that was switched off was one that did not come down.
    """
    expected = target if verify_target is None else verify_target
    raw = encode_fn(target) if encode_fn else int(round(target))
    decode = decode_fn or float

    if not _may_go_out(client, name, target, tolerance, stop):
        # Return the device-domain expected value (the worker discards it at
        # its next boundary; see the settle path).
        return expected
    client.set_param(name, raw)
    settle = abs(target - prev_value) * settle_per_volt_s + settle_base_s
    if _interruptible_sleep(settle, stop):
        # Cancelled — return the device-domain *expected* value (not the
        # command-domain target): the calibrated wrapper feeds it through
        # apply_read, which then round-trips to the physical target, so a
        # cancelled S/R/K set is not one that did not come. The
        # worker exits at its next boundary and discards the value anyway.
        return expected
    # Verify with retries
    tries_left, was_lost = max(max_retries, 1), False
    while True:
        actual = decode(client.get_param(name, real=True))
        if _came(name, target, expected, actual, tolerance):
            return actual
        tries_left -= 1
        # A command with a byte spoiled on the way is dropped without a word.
        # The output has not set out then: it is sent again, once more than
        # the retries there are, and given its whole way - read within the
        # tolerance as it came up, a corner of S/R/K was 3 % off.
        lost = not was_lost and not _is_held(client, name, raw)
        if tries_left <= 0 and not lost:
            break
        if not _may_go_out(client, name, target, tolerance, stop):
            # The path that could re-energize an output after an emergency
            # zero or a trip (readback ~0 != target → resend target).
            return expected
        if lost:
            was_lost = True
            log.warning("%s=%.2f was not taken by the tester: sent again", name, target)
        client.set_param(name, raw)
        if _interruptible_sleep(settle if lost else settle_base_s, stop):
            return expected  # cancelled mid-retry (device-domain, see above)

    _raise_a_trip(client, name, target, tolerance, actual, decode)
    # Out-of-tolerance after exhausting retries (and no protection
    # trip) — the point is measured OFF the requested operating point.
    # Callers thread ``stats`` so the scan summary can show the count.
    log.warning("%s failed to settle after %d retries: target=%.2f, "
                "expected=%.2f, actual=%.2f (tolerance %.2f)",
                name, max_retries, target, expected, actual, tolerance)
    _count(stats, COUNT_OFF_SETPOINT)
    if refuse is not None:
        raise refuse(target, actual)
    return actual


def end_over_an_open_grid(client: LM19Serial, told: float, reads: float) -> None:
    """After the grid was told its bias, and after every reading of a tube
    that stands at it, in volts: a grid found open by ``GRID_NOT_HELD_V``, or
    by half of a small bias, ends the run. The screen and the anode are taken
    off first, whatever they were: with them on, a tube whose grid is shorted
    to the cathode stands at twice its power. *told* is the bias the grid of
    this tester can be brought to: one it does not reach is not let go."""
    room = max(GRID_NOT_HELD_LEAST_V, min(GRID_NOT_HELD_V, GRID_NOT_HELD_SHARE * abs(told)))
    if reads - told <= room:
        return
    client.set_param(OUTPUT_SCREEN, 0)
    client.set_param(OUTPUT_ANODE, 0)
    raise GridNotHeldError(told, reads)


def _set_param_calibrated(
    client: LM19Serial,
    name: str,
    target_phys: float,
    prev_phys: float,
    calibration: Optional[CalibrationData],
    *,
    settle_per_volt_s: float,
    settle_base_s: float,
    tolerance: float,
    max_retries: int,
    encode_fn: Optional[Callable[[float], int]] = None,
    decode_fn: Optional[Callable[[int], float]] = None,
    stop: Optional[Callable[[], bool]] = None,
    stats: Optional[Dict[str, int]] = None,
    refuse: Optional[Callable[[float, float], Exception]] = None,
) -> float:
    """Feedforward calibration adapter around ``_set_param_with_settle``.

    The caller domain is physical,
    the pipe stays raw; all conversions happen here, once per call:

        channel  = CHANNEL_OF_PARAM[name]
        cmd      = command_for(channel, target_phys)  — pre-corrected command
        expected = read_inverse(channel, target_phys) — verify target
        returns    apply_read(channel, decoded actual) — physical actual

    An output is switched off by a plain zero (``command_for``). And the wire
    has no sign: nothing is expected to read past zero.

    ``calibration=None`` and default coefficients degrade to the exact
    raw behaviour. *tolerance* is given in physical units but compared
    in the device-reading domain — the distortion equals the READ gain
    (within a few percent), an accepted approximation. *refuse* is given
    volts and amperes, as the caller asked for them.
    """
    if calibration is None:
        return _set_param_with_settle(
            client, name, target_phys, prev_phys,
            settle_per_volt_s, settle_base_s, tolerance, max_retries,
            encode_fn=encode_fn, decode_fn=decode_fn, stop=stop, stats=stats,
            refuse=refuse,
        )
    channel = CHANNEL_OF_PARAM[name]
    of_the_grid = channel == CHANNEL_UG1
    cmd = calibration.command_for(channel, target_phys)
    # Settle-time delta only — unclamped linear transform, no warning noise
    prev_cmd = calibration.get_channel(channel, CAL_SET).apply(prev_phys)
    expected = calibration.read_inverse(channel, target_phys)
    expected = min(expected, 0.0) if of_the_grid else max(expected, 0.0)

    def refuse_in_volts(_command: float, reading: float) -> Exception:
        assert refuse is not None
        return refuse(target_phys, calibration.apply_read(channel, reading))

    actual_dev = _set_param_with_settle(
        client, name, cmd, prev_cmd,
        settle_per_volt_s, settle_base_s, tolerance, max_retries,
        encode_fn=encode_fn, decode_fn=decode_fn,
        verify_target=expected, stop=stop, stats=stats,
        refuse=refuse_in_volts if refuse is not None else None,
    )
    return calibration.apply_read(channel, actual_dev)


@dataclass(frozen=True)
class Settle:
    """How an output is brought to a voltage and verified there."""
    per_volt_s: float           # the wait for every volt of its way
    base_s: float               # ... and the one on top of it
    tolerance: float            # how far off it may come
    retries: int                # how often it is told again


class Supplies:
    """The anode, the grid and the screen as a run drives them: each is told a
    voltage (physical, as everywhere outside the wire), given its time, read,
    and remembered where it stands. Until a run has told them anything it goes
    by a reading of each.

    The grid has to hold what it was told: one found open ends the run
    (``end_over_an_open_grid``) - here, and by whoever reads the tube over
    ``told_ug1``. A scan goes on with an output off its voltage and counts it
    in *stats*; S/R/K is of no use then (*refuses*: ``OutputNotThereError``).
    """

    def __init__(self, client: LM19Serial,
                 calibration: Optional[CalibrationData],
                 settles: Mapping[str, Settle], *,
                 stop: Optional[Callable[[], bool]],
                 stats: Optional[Dict[str, int]] = None,
                 refuses: bool = False) -> None:
        self._client = client
        self._calibration = calibration
        self._settles = settles
        self._stop = stop
        self._stats = stats
        self._refuses = refuses
        self._stands: Dict[str, float] = {}
        self.look_where_they_stand()
        # What the grid was last told, as far as the grid of this tester goes
        # (0: nothing yet). On its way to another bias it may stand at either:
        # the more open of the two, so that only a grid let go is refused.
        self.told_ug1 = 0.0

    def look_where_they_stand(self) -> None:
        """Take each for what it reads. (With a stop asked for nothing will be
        told any more, and nothing is asked: the wire may be the window's, that
        takes everything off.)"""
        is_over = self._stop is not None and self._stop()
        self._stands = {name: 0.0 if is_over else self._as_read(name)
                        for name in (PARAM_UA, PARAM_UG1, PARAM_UG2)}

    def _as_read(self, name: str) -> float:
        raw = self._client.get_param(name, real=True)
        volts = decode_ug1(raw) if name == PARAM_UG1 else float(raw)
        if self._calibration is None:
            return volts
        return self._calibration.apply_read(CHANNEL_OF_PARAM[name], volts)

    def outputs(self) -> Outputs:
        return Outputs(ua=self._stands[PARAM_UA], ug1=self._stands[PARAM_UG1],
                       ug2=self._stands[PARAM_UG2])

    def stand_at(self, outputs: Outputs) -> None:
        """Somebody else has moved them: the protection of the tester."""
        self._stands = {PARAM_UA: outputs.ua, PARAM_UG1: outputs.ug1,
                        PARAM_UG2: outputs.ug2}

    def zero_the_screen(self) -> None:
        """A true triode has no screen: its supply is zeroed raw, with
        nothing to verify."""
        self._client.set_param(PARAM_UG2, 0)
        self._stands[PARAM_UG2] = 0.0

    def settle_ua(self, target: float) -> float:
        return self.set(PARAM_UA, target)

    def settle_ug1(self, target: float) -> float:
        return self.set(PARAM_UG1, target)

    def settle_ug2(self, target: float) -> float:
        return self.set(PARAM_UG2, target)

    def set(self, name: str, target: float) -> float:
        """Bring an output to a voltage; returns the one it stands at."""
        how, is_the_grid = self._settles[name], name == PARAM_UG1
        if is_the_grid:
            self.told_ug1 = max(self.told_ug1, target)
        actual = _set_param_calibrated(
            self._client, name, target, self._stands[name], self._calibration,
            settle_per_volt_s=how.per_volt_s, settle_base_s=how.base_s,
            tolerance=how.tolerance, max_retries=how.retries,
            encode_fn=encode_ug1 if is_the_grid else None,
            decode_fn=decode_ug1 if is_the_grid else None,
            stop=self._stop, stats=self._stats,
            refuse=(partial(OutputNotThereError, name)
                    if self._refuses and not is_the_grid else None))
        self._stands[name] = actual
        if is_the_grid:
            # (whether it holds comes first: an open grid takes the voltages off)
            self.told_ug1 = bias_it_comes_to(self._calibration, target)
            end_over_an_open_grid(self._client, self.told_ug1, actual)
            if self._refuses and not reads_as_told(name, self.told_ug1, actual, how.tolerance):
                raise OutputNotThereError(name, target, actual)
        return actual


def _robust_average(values: List[float]) -> float:
    """Trimmed mean for >= 5 values, median for 3–4, mean for 1–2."""
    if len(values) >= _TRIMMED_MEAN_MIN_N:
        trimmed = sorted(values)[1:-1]
        return sum(trimmed) / len(trimmed)
    if len(values) >= _MEDIAN_MIN_N:
        return median(values)
    return sum(values) / len(values) if values else 0.0


def _ia_spread(values: List[float]) -> float:
    """max/min of *values*, or 0.0 when the check is not armed.

    Armed by the LARGEST sample: a reading that collapses towards zero
    (intermittent contact) is the loudest instability signal there is, so
    gating on the smallest sample would silence exactly the severe case.
    Below the floor the whole point is near-zero noise, where max/min
    carries no information. A sample of exactly zero leaves the ratio
    undefined, which counts as an outlier outright.

    Shared by the detection pass and the post-rejection control pass, so
    the two can never judge the same samples by different rules.
    """
    if not values:
        return 0.0
    lo, hi = min(values), max(values)
    if hi <= _IA_OUTLIER_FLOOR:
        return 0.0
    return hi / lo if lo > 0 else float("inf")


def _reject_outlier_indices(
    values: List[float],
) -> Tuple[List[int], List[int]]:
    """Split sample indices into kept / rejected by MAD distance.

    Scale-adaptive by construction — the tolerance follows the scatter of
    the samples themselves, so one rule covers 0.5 mA and 150 mA alike,
    unlike a ratio (meaningless near zero) or an absolute band (blind at
    high currents). Identical samples give MAD = 0, where the floor keeps
    the rule from rejecting everything but the median.

    A majority always survives, by construction: at least half of the
    deviations are <= MAD (that is what a median is), and the tolerance
    is at least ``_MAD_REJECT_K`` MADs, so the rule can never strip the
    pool down to a couple of samples. Pools of ``_MIN_KEPT_SAMPLES`` or
    fewer are returned untouched — there the caller uses the median.
    """
    n = len(values)
    if n <= _MIN_KEPT_SAMPLES:
        return list(range(n)), []
    med = median(values)
    tol = max(_MAD_REJECT_K * median([abs(v - med) for v in values]),
              _MAD_FLOOR_MA)
    # Pad the boundary against float round-off: a sample sitting exactly
    # at k*MAD must not be kept or rejected by the last bit of |v - med|.
    limit = tol * (1.0 + _TOL_REL_EPS)
    kept = [i for i, v in enumerate(values) if abs(v - med) <= limit]
    kept_set = set(kept)
    return kept, [i for i in range(n) if i not in kept_set]


class _Burst:
    """The samples one reading is made of, each of them one snapshot of the
    tester."""

    _ON_THE_AVERAGE = ("ua", "ug1", "ug2", "uh", "ih")

    def __init__(self, client: LM19Serial, calibration: CalibrationData) -> None:
        self._client = client
        self._calibration = calibration
        self._sums = dict.fromkeys(self._ON_THE_AVERAGE, 0.0)
        # The anode current in mA, corrected sample by sample: the two ranges
        # of the tester have corrections of their own, and a burst may be
        # taken on both.
        self.ia: List[float] = []
        self.ranges: List[int] = []
        # ... and the screen current as the tester has it
        self.ig2: List[float] = []
        self.er = 0             # the error register, with the last sample

    def take(self, count: int, delay_s: float = 0.0) -> None:
        """So many samples more, with a pause between any two."""
        for _ in range(count):
            if self.ia and delay_s > 0:
                time.sleep(delay_s)
            sample = decode_snapshot(self._client.get_snapshot())
            self.ia.append(self._calibration.apply_read(
                CHANNEL_IA, sample["ia"], ia_range=sample["ia_range"]))
            self.ranges.append(sample["ia_range"])
            self.ig2.append(sample["ig2"])
            for name in self._ON_THE_AVERAGE:
                self._sums[name] += sample[name]
            self.er = sample["er"]

    def mean(self, name: str) -> float:
        """The mean of a value over all the samples, as the tester has it."""
        return self._sums[name] / len(self.ia)

    def place(self) -> Tuple[float, float, float]:
        """Where the tube stood, for a message: Ua, Ug1, Ug2 — of the samples
        the message is about, before any correction. Without it a warning
        cannot be placed on the curve it came from."""
        return self.mean("ua"), self.mean("ug1"), self.mean("ug2")


def _over_an_outlier(burst: _Burst, spread: float, ratio: float, reread: int,
                     delay_s: float, stats: Optional[Dict[str, int]],
                     ) -> Tuple[float, float, List[int]]:
    """Ia and Ig2 of a burst whose Ia samples lie too far apart: *reread* more
    are taken, the pool is cleaned by ``_reject_outlier_indices``, and the two
    become the mean of the survivors — Ig2 follows the sample positions Ia
    rejected, since a transient corrupts the whole sample, not one channel of
    it. With nothing to reject the median of the pool is used instead. Returns
    the places of the samples kept as well.

    An unstable Ia reading is a data-quality signal (bad contact, unstable
    tube) — never re-read silently.
    """
    log.warning("Ia outlier at Ua=%.1f V, Ug1=%.2f V, Ug2=%.1f V:"
                " spread %.3f–%.3f mA (ratio %.2f > %.2f)"
                " — re-reading %d extra samples, robust averaging",
                *burst.place(), min(burst.ia), max(burst.ia), spread, ratio,
                reread)
    _count(stats, COUNT_READ_AGAIN)
    burst.take(reread, delay_s)
    total = len(burst.ia)
    kept, rejected = _reject_outlier_indices(burst.ia)
    survivors = [burst.ia[i] for i in kept]
    if rejected:
        ia = sum(survivors) / len(kept)
        ig2 = sum(burst.ig2[i] for i in kept) / len(kept)
        method = f"mean of {len(kept)} kept"
    else:
        # Nothing stood out from the rest: the spike is still in the
        # set (that is why we are here), so the mean would carry it —
        # the median is the only safe estimator left.
        ia, ig2 = median(burst.ia), median(burst.ig2)
        method = f"median of {total}"
    # Resolution of the warning above: the whole pool with rejected
    # samples in brackets, and the value that ends up in the point.
    pool = ", ".join(f"[{value:.3f}]" if i in rejected else f"{value:.3f}"
                     for i, value in enumerate(burst.ia))
    log.warning("Ia outlier resolved: samples [%s] mA (brackets rejected),"
                " %s → Ia=%.3f mA, Ig2=%.3f mA", pool, method, ia, ig2)
    # Second control pass: rejection removes single spikes, but a
    # point that is simply unstable keeps its spread afterwards, and
    # no averaging rule can fix that — say so instead of shipping a
    # confident-looking number.
    # Only meaningful when rejection had a chance at all: on a pool
    # too small to reject from, "still unstable" would just restate
    # the detection above.
    residual = _ia_spread(survivors)
    if total > _MIN_KEPT_SAMPLES and residual > ratio:
        log.warning("Ia still unstable after re-read at Ua=%.1f V,"
                    " Ug1=%.2f V, Ug2=%.1f V: kept %.3f–%.3f mA"
                    " (ratio %.2f > %.2f) — rejection could not clean"
                    " it up", *burst.place(), min(survivors), max(survivors),
                    residual, ratio)
        _count(stats, COUNT_UNSTABLE)
    return ia, ig2, kept


def _read_measurement_point(
    client: LM19Serial,
    calibration: CalibrationData,
    ia_samples: int = 1,
    sample_delay_s: float = 0.0,
    ia_outlier_ratio: float = 0.0,
    ia_outlier_reread_samples: int = 3,
    stats: Optional[Dict[str, int]] = None,
) -> Dict:
    """Read all real parameters from device and return a measurement point dict.

    Every sample is one ``?:Ms;`` snapshot: all values of one firmware
    frame in a CRC-checked reply, so the channels of a sample belong
    together and a damaged reply is repeated instead of averaged in.
    If ia_samples > 1, the snapshot is read multiple times.
    Calibration corrections are applied to all channels.

    When *ia_outlier_ratio* > 0 and ia_samples >= 3, an outlier check is
    performed on Ia samples (see ``_ia_spread``). On a hit,
    *ia_outlier_reread_samples* extra samples are read and the outlier is
    taken out of the average (``_over_an_outlier``).

    A control pass then re-measures the spread of the survivors: a point
    that stays beyond the threshold is unstable rather than spiky, which
    no averaging rule can repair, so it is logged and counted in
    ``COUNT_UNSTABLE``.

    ``ia_outlier_reread_samples=0`` keeps the warning and the counters but
    skips the extra batch — diagnostics without the extra read time.

    Points without a detected outlier keep the plain robust average, and
    other channels always use the arithmetic mean over all samples.

    The point carries ``ia_range`` when every kept sample came from the same
    range (a switch inside the sample burst leaves the key out).
    """
    burst = _Burst(client, calibration)
    burst.take(max(ia_samples, 1), sample_delay_s)
    spread = _ia_spread(burst.ia)
    if 0 < ia_outlier_ratio < spread and len(burst.ia) >= _MEDIAN_MIN_N:
        ia, ig2, kept = _over_an_outlier(
            burst, spread, ia_outlier_ratio, max(ia_outlier_reread_samples, 0),
            sample_delay_s, stats)
    else:
        ia, ig2 = _robust_average(burst.ia), _robust_average(burst.ig2)
        kept = list(range(len(burst.ia)))

    point = {
        "ua": calibration.apply_read(CHANNEL_UA, burst.mean("ua")),
        "ug1": calibration.apply_read(CHANNEL_UG1, burst.mean("ug1")),
        "ug2": calibration.apply_read(CHANNEL_UG2, burst.mean("ug2")),
        "ia": ia,
        "ig2": calibration.apply_read(CHANNEL_IG2, ig2),
        "uh": calibration.apply_read(CHANNEL_UH, burst.mean("uh")),
        "ih": calibration.apply_read(CHANNEL_IH, burst.mean("ih")),
        "er": burst.er,
    }
    ranges = {burst.ranges[i] for i in kept}
    if len(ranges) == 1:
        point["ia_range"] = ranges.pop()
    else:
        log.debug("Ia range switched inside the sample burst at Ua=%.1f V: "
                  "ranges %s — point left without ia_range",
                  burst.mean("ua"), sorted(ranges))
    return point


def _try_reopen(client: LM19Serial) -> None:
    """Attempt to reopen the serial port after USB-Serial adapter reconnect."""
    try:
        client.reopen()
        log.info("Serial port reopened successfully")
    except PORT_ERRORS as exc:
        log.warning("Failed to reopen serial port: %s", exc)
