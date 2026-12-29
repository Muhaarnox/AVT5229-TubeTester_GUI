"""Heater alive checks + Pa/Pg2/Ig2 limit predicates + recovery primitives.

These guard scan loops from over-power, lost-heater, and hardware errors.
``_wait_for_err_clear`` and ``_restore_heater_and_wait`` are used by
``run_scan`` after a hardware-protection event.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import (
    Callable, Dict, List, Optional, Protocol, Tuple, TypeVar, TYPE_CHECKING,
    runtime_checkable,
)
from lm19.calibration import CHANNEL_IH, CHANNEL_UH, CalibrationData
from lm19.constants import EPS, HEATER_NEAR_ZERO_A, HEATER_NEAR_ZERO_V, MW_PER_W
from lm19.safe_reset import PORT_ERRORS, NoAnswer, ProtectionStands, held, standing_error
from lm19.protocol import (
    PARAM_ERRORS,
    PARAM_IH,
    PARAM_UH,
    LM19Serial,
    WireTaken,
    decode_ih,
    decode_uh,
    COMES_WITHIN,
    WIRE_STEP,
    reads_as_told,
)
from lm19.scan.events import SCAN_EVENT_HEATER_RESTORING, ScanProgress
from lm19.scan.exceptions import HeaterNotHeldError, LinkSilentError, ProtectionError
from lm19.scan.io import _interruptible_sleep, command_heater, everything_read, trip_words

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from lm19.scan.settings import ScanSettings


# ── Hardware error recovery constants ────────────────────────────────
_ERR_POLL_INTERVAL_S = 0.3
_ERR_POLL_TIMEOUT_S = 15.0
# The supply of a heater goes up and down alike by some 0.65 V a second, 23 s
# from nothing to its most. So long it is waited for, and so many looks in a
# row that show it at one place show that it comes no nearer.
_HEATER_COMES_WITHIN_S = 30.0
_HEATER_STANDS_LOOKS = 6
_HEATER_POLL_INTERVAL_S = 0.5
_WARM_UP_TICK_S = 1.0
# So many looks on end tell that a heater has gone while the tube warms up on
# it: one that has just come to its level may read a step short of it.
_OFF_BY_LOOKS = 2
# ... and a tester silent for so long will not be heard by itself any more. (An
# answer lost now and then takes a second or two.)
_SILENT_S = 10.0
# What stands for the error register of a tester that does not answer.
_ERR_UNKNOWN = -1

# How far off where it was set a heater may stand at a reading: a share of
# the setpoint, and no less than two steps of its own reading. The tester
# holds it within a step (42 thousand readings: half a per cent), and at 85 %
# a fresh tube reads "good, 80 %", at 70 % a spent one.
_HEATER_HELD_SHARE = 0.05
_HEATER_GRAIN = {True: 0.2, False: 0.02}        # by voltage, V; by current, A


@runtime_checkable
class HeatedRun(Protocol):
    """The settings of a run as far as its heater goes: those of a scan, those
    of S/R/K. Its voltage or, with none, its current; both 0 - a cold tube."""
    uh: float
    ih: float
    calibration: CalibrationData


_Settings = TypeVar("_Settings", bound=HeatedRun)


def _error_now(client: LM19Serial) -> int:
    """The error register. A tester that does not answer has cleared nothing
    yet: an answer was lost, its cable is out, or it is being switched off
    and on, which is one of the ways to clear it."""
    try:
        return client.get_param(PARAM_ERRORS, real=False)
    except PORT_ERRORS as exc:
        log.info("The error of the tester was not read: %s", exc)
        return _ERR_UNKNOWN


def _wait_for_err_clear(
    client: LM19Serial,
    timeout: float = _ERR_POLL_TIMEOUT_S,
    stop: Optional[Callable[[], bool]] = None,
) -> int:
    """Poll Er until firmware clears it (user resets on device).

    Args:
        client: serial connection.
        timeout: maximum seconds to wait before giving up.
        stop: optional callable returning True when caller wants to abort.
            Checked between polls so the worker can exit promptly when
            the user clicks Cancel; without it the function would block
            for the full ``timeout`` (~15 s) ignoring the request.

    Returns:
        Last Er value. 0 = cleared successfully; non-zero = either
        timeout reached or stop callback fired (caller should re-check
        ``stop()`` to distinguish); negative - the tester does not answer.
    """
    start = time.monotonic()
    er = _error_now(client)
    while er != 0 and time.monotonic() - start < timeout:
        if stop and stop():
            log.info("Er-clear poll cancelled by user (Er=0x%02X)", er)
            return er
        time.sleep(_ERR_POLL_INTERVAL_S)
        er = _error_now(client)
    if er != 0:
        log.warning("Er did not clear within %.0fs", timeout)
    return er


def _setpoint_held(client: LM19Serial, name: str) -> int:
    """What the tester holds for an output (``held``): a tube of 6.3 V whose
    63 came as 93 would get 9.3 V after a trip. 0 if it does not say."""
    try:
        return held(client, name)
    except (NoAnswer, WireTaken) as exc:
        log.warning("The tester does not say what stands on %s: %s", name, exc)
        return 0


def _is_on(client: LM19Serial, name: str,
           decode: Callable[[int], float], least: float) -> bool:
    """Whether something is really there, by two readings: a setpoint may
    stand with nothing on its terminals, and the tube be heated from
    elsewhere."""
    try:
        return all(decode(client.get_param(name, real=True)) >= least
                   for _ in range(2))
    except ValueError as exc:
        log.info("%s was not read: %s", name, exc)
        return False


def heater_the_tester_feeds(
    client: LM19Serial, calibration: Optional[CalibrationData],
) -> Optional[Tuple[bool, float]]:
    """The heater of the tube: whether it is set by its voltage, and the level
    it was told, V or A (physical). None - the tester feeds none: nothing is
    set, or a voltage stands and nothing flows. The tube is heated from
    elsewhere then, with the setpoint of the one before left on the terminals
    - or its thread is broken: whoever starts a run asks which."""
    for by_voltage, channel, name, decode, least in (
            (True, CHANNEL_UH, PARAM_UH, decode_uh, HEATER_NEAR_ZERO_V),
            (False, CHANNEL_IH, PARAM_IH, decode_ih, HEATER_NEAR_ZERO_A)):
        stands = _setpoint_held(client, name)
        if not stands or not _is_on(client, name, decode, least):
            continue
        if by_voltage and not _is_on(client, PARAM_IH, decode_ih, HEATER_NEAR_ZERO_A):
            log.warning("%s stands on the heater and nothing flows: the tube is taken for one "
                        "that is heated from elsewhere", name)
            return None
        told = decode(stands)
        return by_voltage, (told if calibration is None
                            else calibration.set_inverse(channel, told))
    return None


def with_the_heater_it_finds(client: LM19Serial, settings: _Settings) -> _Settings:
    """The settings of a run with the heater that stands on the tube, where
    the run has none of its own: the tube was warmed by hand, or for the run
    before. A trip takes that heater off as well, and whoever does not know
    of it can neither bring it back nor miss it: the curves after the trip
    were taken on a tube that cooled."""
    if settings.uh > 0 or settings.ih > 0:
        return settings
    found = heater_the_tester_feeds(client, settings.calibration)
    if found is None:
        return settings
    by_voltage, level = found
    return replace(settings, **{"uh" if by_voltage else "ih": level})


def end_unless_the_tester_heats(client: LM19Serial, settings: HeatedRun) -> None:
    """For a run right after another one of the same tube, which the tester
    heated: a heater that is not found now has failed between the two
    (``HeaterNotHeldError``), and is not one of another source. The S/R/K after
    a scan went on for forty seconds on a tube without a heater, and ended with
    "not enough data". Where the protection of the tester has taken it off with
    everything else, that is said (``ProtectionError``), and not to look at the
    contacts of the heater."""
    if settings.uh > 0 or settings.ih > 0:
        return
    error = standing_error(client)
    if error:
        raise ProtectionError(trip_words(error), error)
    told = _setpoint_held(client, PARAM_UH)
    uh, ih = _heater_reads(client, settings.calibration)
    end_over_a_dead_heater({"uh": uh, "ih": ih}, told > 0,
                           decode_uh(told) if told else decode_ih(_setpoint_held(client, PARAM_IH)))


class HeaterOnItsWay:
    """A heater that was told its level, by its readings: come there, still
    on its way - or standing short of it, and not worth waiting for."""

    def __init__(self, by_voltage: bool, level: float) -> None:
        self._name = PARAM_UH if by_voltage else PARAM_IH
        self._level = level
        self._looks: List[float] = []
        self._ends = time.monotonic() + _HEATER_COMES_WITHIN_S

    def is_there(self, reads: float) -> bool:
        return reads_as_told(self._name, self._level, reads, COMES_WITHIN[self._name])

    def is_late(self) -> bool:
        return time.monotonic() >= self._ends

    def comes_no_nearer(self, uh: float) -> bool:
        """... by the voltage on it at this look and at those before: to be
        asked once a look. (Of a heater fed by its current as well: that one
        moves by less than a step of its reading from look to look, and one
        still on its way was taken for one that stands.)"""
        self._looks = [*self._looks, uh][-_HEATER_STANDS_LOOKS:]
        stands = (len(self._looks) == _HEATER_STANDS_LOOKS
                  and max(self._looks) - min(self._looks) <= WIRE_STEP[PARAM_UH] + EPS)
        return stands or self.is_late()


def _heater_of(settings: HeatedRun) -> Optional[Tuple[bool, float]]:
    """The heater of a run - whether it is set by its voltage, and its level;
    None for a run on a cold tube."""
    by_voltage = settings.uh > 0
    level = settings.uh if by_voltage else settings.ih
    return (by_voltage, level) if level > 0 else None


def _heater_reads(client: LM19Serial, cal: Optional[CalibrationData]) -> Tuple[float, float]:
    """What stands on the heater, V, and flows through it, A: physical
    values."""
    uh, ih = (decode_uh(client.get_param(PARAM_UH, real=True)),
              decode_ih(client.get_param(PARAM_IH, real=True)))
    if cal is not None:
        uh, ih = cal.apply_read(CHANNEL_UH, uh), cal.apply_read(CHANNEL_IH, ih)
    return uh, ih


def wait_for_the_heater(
    client: LM19Serial,
    settings: HeatedRun,
    progress: Optional[Callable[[ScanProgress], None]],
    stop: Optional[Callable[[], bool]],
) -> None:
    """Until the heater of a run stands at its level. A run on a cold tube, or
    one whose heater stands there already, waits for nothing.

    ``HeaterNotHeldError`` - it comes no nearer: a supply that gives out, a pin
    that makes no contact. What would be measured on is another tube, one that
    reads as worn out."""
    heater = _heater_of(settings)
    if heater is not None:
        until_the_heater_stands(client, *heater, settings.calibration, progress, stop=stop)


def until_the_heater_stands(
    client: LM19Serial,
    by_voltage: bool, level: float,
    calibration: Optional[CalibrationData],
    progress: Optional[Callable[[ScanProgress], None]] = None,
    *,
    stop: Optional[Callable[[], bool]],
) -> None:
    """... that one, for a run without settings of a scan. A trip on the way is
    named at once (``ProtectionStands``): the tester has taken the heater off
    and holds the error, and half a minute was waited for a heater nobody fed,
    to say in the end that it had not come."""
    on_its_way = HeaterOnItsWay(by_voltage, level)
    while not (stop and stop()):
        try:
            uh, ih = _heater_reads(client, calibration)
        except ValueError as exc:
            # (an answer is lost now and then)
            if on_its_way.is_late():
                raise
            log.warning("The heater was not read on its way: %s", exc)
        else:
            reads = uh if by_voltage else ih
            if on_its_way.is_there(reads):
                return
            # (an answer has no checksum: an error is believed the second time)
            error = _error_now(client)
            if error > 0 and _error_now(client) == error:
                raise ProtectionStands(error)
            if on_its_way.comes_no_nearer(uh):
                raise HeaterNotHeldError(level, reads, by_voltage)
            if progress:
                progress({"event": SCAN_EVENT_HEATER_RESTORING, "uh": uh, "ih": ih})
        _interruptible_sleep(_HEATER_POLL_INTERVAL_S, stop)


def _restore_heater_and_wait(
    client: LM19Serial,
    settings: ScanSettings,
    progress: Optional[Callable[[ScanProgress], None]],
    stop: Optional[Callable[[], bool]],
    *,
    last_warm: Optional[float] = None,
) -> None:
    """Re-send the heater of a run and wait until it stands at its level, then
    for the tube to be warm: a cathode that was off cools, and the level of its
    heater does not say so. It is given as long as it was without, from
    ``last_warm`` (``time.monotonic``, the last reading with the heater on),
    and no longer than its warm-up; a heater that stood at its level all the
    time gives it nothing to wait for.

    ``HeaterNotHeldError`` - the heater did not come back: what would be
    measured now is another tube. ``LinkSilentError`` - the tester was not heard
    on the way, with the warm-up that is due: found at its level after that, the
    heater says nothing of a tube it has not warmed yet.

    The heater restore is a working-point command: SET feedforward applies,
    and what is read is compared in the physical domain - a READ offset
    larger than the tolerance would otherwise read as a heater that does not
    come."""
    heater = _heater_of(settings)
    if heater is None:
        return
    if stop and stop():
        return
    by_voltage, level = heater
    try:
        uh, ih = _heater_reads(client, settings.calibration)
        stood = HeaterOnItsWay(by_voltage, level).is_there(uh if by_voltage else ih)
    except ValueError as exc:
        log.warning("The heater was not read before it was told again: %s", exc)
        stood = False
    began = time.monotonic()
    due_s = 0.0 if stood or last_warm is None else min(began - last_warm, settings.warmup_s)
    try:
        command_heater(client, settings.uh, settings.ih, settings.calibration, stop=stop)
        if stood:
            return
        wait_for_the_heater(client, settings, progress, stop)
    except (HeaterNotHeldError, ProtectionStands, WireTaken):
        raise
    except PORT_ERRORS as exc:
        raise LinkSilentError(time.monotonic() - began, due_s) from exc
    if last_warm is not None:
        let_the_tube_warm_up(client, settings, min(time.monotonic() - last_warm, settings.warmup_s),
                             progress, stop)


def warm_up_ahead_s(client: LM19Serial, settings: ScanSettings) -> float:
    """For how long the tube is to stand on the heater of the run before its
    curves: for what whoever starts the run has counted - and for the whole of
    its warm-up where the tester holds that heater off, whatever was counted.
    To be asked before the run sets it. A run without a heater of its own waits
    for none."""
    heater = _heater_of(settings)
    if heater is None:
        return 0.0
    stands = _setpoint_held(client, PARAM_UH if heater[0] else PARAM_IH)
    return settings.warm_up_left_s if stands else settings.warmup_s


def let_the_tube_warm_up(
    client: LM19Serial,
    settings: HeatedRun,
    seconds: float,
    progress: Optional[Callable[[ScanProgress], None]],
    stop: Optional[Callable[[], bool]],
) -> None:
    """With the heater at its level, and nothing else on the tube, wait for the
    cathode: a cold one gives less, and the first curves came out too low.

    The heater is looked at all the while. One that goes, or that the
    protection of the tester takes off, ends the wait there
    (``HeaterNotHeldError``, ``ProtectionStands``), not minutes later. An answer
    that is lost ends nothing: the tester holds the heater, heard or not. A
    tester that is silent does (``LinkSilentError``): the count went on for a
    minute over a line that was dead, and the scan fell over its first question
    after it. So the wait is over with a look that was answered."""
    heater = _heater_of(settings)
    if heater is None or seconds <= 0 or (stop and stop()):
        return
    log.info("%.0f s for the tube to warm up", seconds)
    heard_at = time.monotonic()
    ends, looks_off, is_heard = heard_at + seconds, 0, True
    while (left := ends - time.monotonic()) > 0 or not is_heard:
        # (0 says that it is over)
        told: ScanProgress = {"event": SCAN_EVENT_HEATER_RESTORING,
                              "remaining_s": left if left > 0 else _WARM_UP_TICK_S}
        try:
            reads = everything_read(client, settings.calibration)
        except PORT_ERRORS as exc:
            is_heard, now = False, time.monotonic()
            if now - heard_at >= _SILENT_S and not (stop and stop()):
                raise LinkSilentError(now - heard_at, max(0.0, ends - now)) from exc
            log.info("The tester was not heard while the tube warms up: %s", exc)
        else:
            is_heard, heard_at = True, time.monotonic()
            if reads["er"]:
                raise ProtectionStands(int(reads["er"]))
            try:
                end_off_the_heater(reads, *heater)
                looks_off = 0
            except HeaterNotHeldError:
                looks_off += 1
                if looks_off == _OFF_BY_LOOKS:
                    raise
            told.update(reads)
        if stop and stop():
            # (an emergency stop has the wire, or has taken the heater off: what
            # was read under it is nothing to be told)
            return
        if progress:
            progress(told)
        if _interruptible_sleep(min(left, _WARM_UP_TICK_S) if left > 0 else _WARM_UP_TICK_S, stop):
            return
    if progress:
        progress({"event": SCAN_EVENT_HEATER_RESTORING, "remaining_s": 0.0})


def heater_is_dead(uh: float, ih: float, by_voltage: bool) -> bool:
    """The heater of the tube is not fed - or stands under its voltage and
    draws nothing: its thread is broken, or a pin makes no contact. Of that the
    tester shows nothing wrong, it holds the voltage it was told; the tube goes
    cold, and reads as one whose cathode is spent."""
    return ih < HEATER_NEAR_ZERO_A or (by_voltage and uh < HEATER_NEAR_ZERO_V)


def end_over_a_dead_heater(point: Dict, by_voltage: bool, told: float) -> None:
    """End a run whose heater is not fed at all, or draws nothing of what it is
    fed: ``HeaterNotHeldError``."""
    if heater_is_dead(point["uh"], point["ih"], by_voltage):
        reads = float(point["uh" if by_voltage else "ih"])
        raise HeaterNotHeldError(told, reads, by_voltage,
                                 no_current=by_voltage and reads >= HEATER_NEAR_ZERO_V)


def heater_reads_off(told: float, reads: float, by_voltage: bool) -> bool:
    """Whether a heater told a level, V or A, is read further from it than one
    that stands there is."""
    return abs(reads - told) > max(_HEATER_HELD_SHARE * told, _HEATER_GRAIN[by_voltage])


def end_off_the_heater(point: Dict, by_voltage: bool, told: float) -> None:
    """End a run whose heater has gone or sagged since it was set - a contact
    of its pin, its supply: ``HeaterNotHeldError``. No error of the tester says
    so, and a tube that cools down on the way reads "replace, 37 %", with
    curves that are complete, each of them, and too low."""
    end_over_a_dead_heater(point, by_voltage, told)
    reads = float(point["uh" if by_voltage else "ih"])
    if heater_reads_off(told, reads, by_voltage):
        raise HeaterNotHeldError(told, reads, by_voltage)


def _check_heater(point: Dict, settings: HeatedRun) -> None:
    """... for a run that has a heater, at one of its readings."""
    heater = _heater_of(settings)
    if heater is not None:
        end_off_the_heater(point, *heater)


# ---------------------------------------------------------------------------
# Limit-check helpers (eliminate repetition in sweep loops)
# ---------------------------------------------------------------------------

def _exceeds_pa(point: Dict, pa_limit: float) -> bool:
    """True if anode power exceeds pa_limit (W). Returns False if limit is 0."""
    if pa_limit <= 0:
        return False
    return point["ua"] * point["ia"] / MW_PER_W > pa_limit


def _exceeds_pg2(point: Dict, pg2_limit: float, ug2_nominal: float = 0.0) -> bool:
    """True if screen-grid power exceeds pg2_limit (W)."""
    if pg2_limit <= 0 or ug2_nominal <= 0:
        return False
    return point["ug2"] * point["ig2"] / MW_PER_W > pg2_limit


def _exceeds_ig2(point: Dict, ig2_limit: float) -> bool:
    """True if screen-grid current exceeds ig2_limit (mA)."""
    if ig2_limit <= 0:
        return False
    return point["ig2"] > ig2_limit
