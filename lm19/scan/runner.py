"""Top-level ``run_scan`` orchestrator.

Coordinates settle wrappers, comm-error retry, hardware-protection recovery,
and the three sweep modes (triode / Ug2-track / independent-Ug2). Emits
structured progress events for UI. What a scan under way knows of the tester
and of itself is one object (``_Run``).
"""

from __future__ import annotations

import logging
import math
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, NoReturn, Optional, Tuple, TypeVar

from serial import SerialException
from lm19.protocol import (
    PARAM_UA,
    PARAM_UG1,
    PARAM_UG2,
    LM19Serial,
    WireTaken,
    decode_err,
)
from lm19.constants import PERCENT, TOPOLOGY_TRIODE
from lm19.safe_reset import (
    PORT_ERRORS,
    ProtectionStands,
    begin_on_anode,
    leave_the_tube_unfed,
    put_on_anode,
)
from lm19.scan.approach import excess
from lm19.scan.events import (
    ASKS_ABOUT_A_TRIP,
    ASKS_ABOUT_THE_LINK,
    COMM_RETRY,
    CURVE_STATUS_LINK_LOST,
    CURVE_STATUS_TRIPPED,
    CurveOutcome,
    OverLimit,
    ScanProgress,
    ScanQuestion,
    SCAN_EVENT_HEATER_LOST,
    SCAN_EVENT_HW_PROTECTION,
    SCAN_EVENT_HW_PROTECTION_CLEARED,
    SCAN_EVENT_PROTECTION,
    SCAN_EVENT_SUMMARY,
    COUNTS_OF_A_RUN,
    CURVE_STATUS_HEATER_LOST,
    CURVE_STATUS_USER_STOP,
    curve_outcomes,
)
from lm19.scan.forecast import Limits, run_limits
from lm19.scan.exceptions import (
    HeaterNotHeldError,
    LinkSilentError,
    ProtectionError,
    _BreakSweep,
    _SkipPoint,
)
from lm19.scan.io import (
    Settle,
    Supplies,
    command_heater,
    end_over_an_open_grid,
    everything_read,
    _interruptible_sleep,
    _read_measurement_point,
    _try_reopen,
    trip_words,
)
from lm19.scan.protection import (
    _ERR_POLL_TIMEOUT_S,
    _check_heater,
    _restore_heater_and_wait,
    _wait_for_err_clear,
    let_the_tube_warm_up,
    warm_up_ahead_s,
    with_the_heater_it_finds,
    wait_for_the_heater,
)
from lm19.scan.settings import (
    COMM_AUTO_RETRY_DELAY_S,
    COMM_USER_RETRY_DELAY_S,
    ScanSettings,
    _frange,
    check_that_the_ranges_rise,
    scan_point_count,
)
from lm19.scan.sweepers import (
    _SweepCtx,
    _sweep_triode,
    _sweep_ug2_independent,
    _sweep_ug2_track,
)
from lm19.scan.transition import Outputs

log = logging.getLogger(__name__)

# ── module local constants ──
# Where the bookkeeping puts the grid after a trip, when nobody knows its
# bias: wider open than any curve has it. So it is commanded whatever curve
# comes next, and before the anode. (As 0 V it passed for the bias of a
# curve next to it, and the curve at 0 V was taken at the -24 V the tester
# had put there.)
_GRID_UNKNOWN_V = 1.0

# How long a tester whose link was lost has to answer once the user says that
# it is back, before they are asked again.
_LINK_ANSWERS_WITHIN_S = 3.0

_Got = TypeVar("_Got")


def _note_over_limit(tally: Dict[str, OverLimit], point: Dict,
                     limits: Limits, saved: bool = False) -> None:
    """Count a reading (or, with ``saved``, a point of the result) into
    the tally of what a run read above its limits: limit → readings,
    points saved, the highest reading as a share of the limit."""
    for name, share in excess(point, limits).items():
        entry = tally.setdefault(
            name, {"readings": 0, "saved": 0, "worst_share": 0.0})
        if saved:
            entry["saved"] += 1
        else:
            entry["readings"] += 1
            entry["worst_share"] = max(entry["worst_share"], share)


def run_scan(
    client: LM19Serial,
    settings: ScanSettings,
    progress: Optional[Callable[[ScanProgress], None]] = None,
    stop: Optional[Callable[[], bool]] = None,
    on_comm_error: Optional[Callable[[ScanQuestion], str]] = None,
) -> List[Dict]:
    """Run a full IV scan.

    *on_comm_error(question)* is asked what to do when the tester has
    tripped, or does not answer after the silent auto-retries; it returns one
    of ``COMM_DECISIONS``. ``COMM_RETRY``: the run goes on with the next curve
    once the tester answers and its error is cleared; ``COMM_ABORT``: it ends
    here, with the points it has - they are returned, and the summary names
    what it has ended over (``ended_by``). With nobody to ask the failure
    is raised.
    """
    check_that_the_ranges_rise(settings)
    # An selector stays raw (discrete channel). Initial heater setpoints
    # are working-point commands → SET feedforward;
    # settings.calibration may be None (bare test settings) → raw.
    begin_on_anode(client, settings.an, stop=stop)
    warms_up_s = warm_up_ahead_s(client, settings)      # (before it is told)
    command_heater(client, settings.uh, settings.ih, settings.calibration,
                   stop=stop)
    settings = with_the_heater_it_finds(client, settings)
    if warms_up_s <= 0:
        wait_for_the_heater(client, settings, progress, stop)

    # The limits of the run: each catalogue power with its allowance over
    # it; the screen current and the anode current of the instrument as
    # they stand (hard, no allowance).
    limits = run_limits(settings.pa_max_w, settings.pa_over_pct,
                        settings.pig2_max_w, settings.pig2_over_pct,
                        settings.ig2_max_ma, settings.ia_max_ma)
    _log_the_start(settings, limits)

    run = _Run(client, settings, limits, progress, stop, on_comm_error)
    run.warm_up(warms_up_s)
    began = time.monotonic()
    points = run.sweep()
    run.sum_up(points, began)
    return points


def _log_the_start(settings: ScanSettings, limits: Limits) -> None:
    if settings.is_triode:
        mode = TOPOLOGY_TRIODE
    elif settings.ug2_track_ua:
        mode = f"ug2_track (offset={settings.ug2_offset:+.0f})"
    else:
        mode = "pentode (independent Ug2)"
    log.info("Scan start: mode=%s, Ua=%.0f..%.0f/%.0f, Ug1=%.1f..%.1f/%.1f, "
             "Ug2=%.0f..%.0f/%.0f, Uh=%.1f, Ih=%.2f, An=%d, "
             "Pa_limit=%.2fW, Pg2_limit=%.2fW, Ig2_limit=%.2fmA, "
             "Ia_limit=%.1fmA, refine=%s, points=%d",
             mode,
             settings.ua.start, settings.ua.stop, settings.ua.step,
             settings.ug1.start, settings.ug1.stop, settings.ug1.step,
             settings.ug2.start, settings.ug2.stop, settings.ug2.step,
             settings.uh, settings.ih, settings.an,
             limits.pa_w, limits.pg2_w, settings.ig2_max_ma, limits.ia_ma,
             settings.refine_enabled,
             scan_point_count(settings))


@dataclass(frozen=True)
class _Trouble:
    """What a run cannot get over by itself, and asks about."""
    about: str                  # one of ``events.SCAN_QUESTIONS``
    failure: Exception
    er: int = 0                 # the error register of the tester, of a trip

    @classmethod
    def of_a_trip(cls, er: int) -> "_Trouble":
        return cls(ASKS_ABOUT_A_TRIP, ProtectionError(trip_words(er), er), er)


class _Run:
    """A scan under way: where its outputs stand, what it has read, and what
    has ended it.

    The sweeps work with its three settles and its reading (``_SweepCtx``).
    What goes wrong at any of them goes one way: a failure of the line is
    tried again, a trip and a line that goes on failing are asked about.
    """

    def __init__(self, client: LM19Serial, settings: ScanSettings,
                 limits: Limits,
                 progress: Optional[Callable[[ScanProgress], None]],
                 stop: Optional[Callable[[], bool]],
                 on_comm_error: Optional[Callable[[ScanQuestion], str]],
                 ) -> None:
        self._client = client
        self._settings = settings
        self._limits = limits
        self._progress = progress
        self._stop = stop
        self._on_comm_error = on_comm_error

        # What has ended the run before its last curve: the heater of the tube,
        # or what the user was asked about and has not gone on from.
        self._ended_by: Optional[Exception] = None

        self._curves: List[CurveOutcome] = []
        # Settle/outlier degradation counters (filled by io helpers)
        # — reported in the scan_summary event so the UI dialog can show them.
        self._counts: Counter[str] = Counter()
        # ... those of a reading, by the identity of its point: the summary
        # counts the points of the scan, and most readings of a walk are none of
        # them (42 "points" were unstable in a scan of 15).
        self._counts_of: Dict[int, Counter[str]] = {}
        # What the run read above its limits. The forecast and the walks keep
        # the tube under them; a reading that is over all the same is told in
        # the summary, not left to the log.
        self._over_limit: Dict[str, OverLimit] = {}

        self._supplies = Supplies(client, settings.calibration, {
            PARAM_UA: Settle(settings.ua_settle_per_volt_s,
                             settings.ua_settle_base_s,
                             settings.ua_tolerance, settings.ua_retries),
            PARAM_UG1: Settle(settings.ug1_settle_per_volt_s,
                              settings.ug1_settle_base_s,
                              settings.ug1_tolerance, settings.ug1_retries),
            PARAM_UG2: Settle(settings.ug2_settle_per_volt_s,
                              settings.ug2_settle_base_s,
                              settings.ug2_tolerance, settings.ug2_retries),
        }, stop=stop, stats=self._counts)
        # when the tube was last known to have its heater
        self._last_warm = time.monotonic()
        # ... and from when it is warm (``time.monotonic``), its warm-up over
        self._warm_from = -math.inf

    # ── the run from end to end ──────────────────────────────────────────

    def warm_up(self, seconds: float) -> None:
        """With nothing on the tube but its heater, wait for that to come up and
        then, for so long, for the cathode (``let_the_tube_warm_up``). A tester
        that falls silent meanwhile is asked about like one that does it in a
        curve; the run goes on with what is left of the wait."""
        if seconds <= 0:
            return
        # (it has not been warm yet: without its heater now, it begins anew)
        self._last_warm, left_s = -math.inf, seconds
        try:
            wait_for_the_heater(self._client, self._settings, self._progress, self._stop)
            left_s = 0.0
            let_the_tube_warm_up(self._client, self._settings, seconds, self._progress, self._stop)
            # (what was on its way down as the run began has come there)
            self._supplies.look_where_they_stand()
        except (HeaterNotHeldError, ProtectionStands, WireTaken):
            raise
        except PORT_ERRORS as exc:
            self._warm_from = time.monotonic() + (exc.left_s if isinstance(exc, LinkSilentError) else left_s)
            try:
                self._ask_until_it_goes_on(_Trouble(ASKS_ABOUT_THE_LINK, exc))
            except _BreakSweep:
                return                          # (stopped under the question)
        self._last_warm = time.monotonic()

    def sweep(self) -> List[Dict]:
        """The points of the scan, in the order of its curves."""
        settings, limits = self._settings, self._limits
        ctx = _SweepCtx(
            settle_ua=self._settle_ua, settle_ug1=self._settle_ug1,
            settle_ug2=self._settle_ug2, read_point=self._read_point,
            stopped=self._is_over, stop_status=self._stop_status,
            progress=self._progress, stop=self._stop, settings=settings,
            pa_limit=limits.pa_w, pg2_limit=limits.pg2_w,
            ig2_limit=limits.ig2_ma, ia_limit=limits.ia_ma,
            ua_values=_frange(settings.ua.start, settings.ua.stop,
                              settings.ua.step),
            ug1_values=_frange(settings.ug1.start, settings.ug1.stop,
                               settings.ug1.step),
            outputs_now=self._supplies.outputs, curves_summary=self._curves)
        if settings.is_triode:
            if not self._is_over():
                self._supplies.zero_the_screen()
            points = _sweep_triode(ctx)
        elif settings.ug2_track_ua:
            points = _sweep_ug2_track(ctx)
        else:
            points = _sweep_ug2_independent(ctx)
        if isinstance(self._ended_by, HeaterNotHeldError):
            self._tell({"event": SCAN_EVENT_HEATER_LOST,
                        "failure": self._ended_by})
        # Sort for consistent ordering (refine points were appended inline)
        if settings.refine_enabled and points:
            points.sort(key=lambda p: (round(p["ug2"], 1), round(p["ug1"], 1),
                                       p["ua"]))
        return points

    def sum_up(self, points: List[Dict], began: float) -> None:
        """The last word of a run that began at ``began``: how its curves
        ended, how long it took, what of its readings is not to be trusted —
        to the log and to the dialog of the window."""
        settings, duration_s = self._settings, time.monotonic() - began
        for point in points:
            _note_over_limit(self._over_limit, point, self._limits, saved=True)
            self._counts.update(self._counts_of.get(id(point), ()))
        for name, told in sorted(self._over_limit.items()):
            log.warning(
                "Above the %s limit of the run: %d reading(s), %d of them among "
                "the saved points; the highest at %.0f%% of the limit", name,
                told["readings"], told["saved"], told["worst_share"] * PERCENT)
        statuses = ", ".join(f"{status}={count}" for status, count
                             in sorted(curve_outcomes(self._curves).items()))
        took = f"{int(duration_s // 60)}m{int(duration_s % 60):02d}s"
        log.info("Scan end: %d points in %s, %d curves (%s)%s",
                 len(points), took, len(self._curves), statuses or "none",
                 f", ended by: {self._ended_by}" if self._ended_by else "")
        self._tell({
            "event": SCAN_EVENT_SUMMARY,
            "duration_s": duration_s,
            "total_points": len(points),
            "curves": self._curves,
            "ended_by": self._ended_by,
            **{what: self._counts[what] for what in COUNTS_OF_A_RUN},
            "over_limit": self._over_limit,
            "uh": settings.uh,
            "ih": settings.ih if settings.uh <= 0 else 0.0,
        })

    def _tell(self, said: ScanProgress) -> None:
        if self._progress:
            self._progress(said)

    def _asked_to_stop(self) -> bool:
        return self._stop is not None and self._stop()

    def _is_over(self) -> bool:
        return self._ended_by is not None or self._asked_to_stop()

    def _stop_status(self) -> str:
        return (CURVE_STATUS_HEATER_LOST
                if isinstance(self._ended_by, HeaterNotHeldError)
                else CURVE_STATUS_USER_STOP)

    # ── a reading ────────────────────────────────────────────────────────

    def _read_point(self) -> Optional[Dict]:
        """A reading of the tube, with every check it has to pass: the one
        way every reading of a scan is taken.

        A reading is not begun once a stop is asked for, and a reading
        that ends with a stop asked for is not kept: an emergency stop
        switches the outputs off on another thread while the samples are
        taken, so such a reading mixes the tube at its point with the tube
        switched off (Ia to 0, the grid at the cutoff bias). It is not
        counted into the summary either — its spread is the switch-off,
        not the tube or its contact."""
        try:
            point, counts = self._tried_again(self._take_a_reading,
                                              "reading point")
        except _SkipPoint:
            return None
        if self._asked_to_stop():
            log.info("A reading at Ua=%.1f V, Ug1=%.2f V ended after "
                     "a stop was asked for: not kept (the outputs "
                     "may have been switched off under it)",
                     point.get("ua", 0.0), point.get("ug1", 0.0))
            return None
        self._counts_of[id(point)] = counts
        er = point.get("er", 0)
        if er:
            self._ask_and_go_on(_Trouble.of_a_trip(er))
        end_over_an_open_grid(self._client, self._supplies.told_ug1,
                              point["ug1"])
        if self._ended_by is None:
            try:
                _check_heater(point, self._settings)
            except HeaterNotHeldError as lost:
                self._ended_by = lost
                log.warning("Heater lost: %s", lost)
                return None
            self._last_warm = time.monotonic()
        _note_over_limit(self._over_limit, point, self._limits)
        return point

    def _take_a_reading(self) -> Tuple[Dict, Counter[str]]:
        """The point, and what its samples were counted for."""
        if self._asked_to_stop():
            raise _SkipPoint()
        settings = self._settings
        counts: Counter[str] = Counter()
        point = _read_measurement_point(
            self._client, settings.calibration, settings.ia_samples,
            ia_outlier_ratio=settings.ia_outlier_ratio,
            ia_outlier_reread_samples=settings.ia_outlier_reread_samples,
            stats=counts)
        return point, counts

    # ── an output ────────────────────────────────────────────────────────

    def _settle_ua(self, target: float) -> float:
        return self._settled(PARAM_UA, target)

    def _settle_ug1(self, target: float) -> float:
        return self._settled(PARAM_UG1, target)

    def _settle_ug2(self, target: float) -> float:
        return self._settled(PARAM_UG2, target)

    def _settled(self, name: str, target: float) -> float:
        """An output brought to a voltage - or, a stop asked for meanwhile, on
        its way there: whoever goes on asks for it. ``_SkipPoint`` - it was
        asked for while a lost exchange was tried again, ``_BreakSweep`` - the
        curve is over."""
        what = f"{name} settle"
        try:
            return self._tried_again(
                lambda: self._supplies.set(name, target), f"in {what}")
        except ProtectionError as exc:
            # Protection is persistent — auto-retries are pointless,
            # go straight to user dialog.
            log.warning("Protection detected in %s: %s", what, exc)
            self._tell_where_it_tripped(what)
            self._ask_and_go_on(_Trouble(ASKS_ABOUT_A_TRIP, exc, exc.er))

    # ── what goes wrong at either ────────────────────────────────────────

    def _tried_again(self, exchange: Callable[[], _Got], where: str) -> _Got:
        """An exchange with the tester, tried again after a failure of the
        line, silently and a few times (``comm_retries``); one that goes on
        failing is asked about. ``_SkipPoint`` - a stop was asked for
        meanwhile. A trip is none of the line and goes to the caller."""
        max_retries = max(self._settings.comm_retries, 0)
        attempt = 0
        while True:
            try:
                return exchange()
            except ProtectionError:
                raise
            except PORT_ERRORS as exc:
                attempt += 1
                if attempt > max_retries or isinstance(exc, SerialException):
                    self._ask_and_go_on(_Trouble(ASKS_ABOUT_THE_LINK, exc))
                log.warning("Comm error %s (auto-retry %d/%d): %s", where,
                            attempt, max_retries, exc)
                if _interruptible_sleep(COMM_AUTO_RETRY_DELAY_S, self._stop):
                    raise _SkipPoint()

    def _tell_where_it_tripped(self, what: str) -> None:
        """Read current real values and emit a 'protection' progress event."""
        if not self._progress:
            return
        try:
            self._progress({"event": SCAN_EVENT_PROTECTION, "param": what,
                            **everything_read(self._client, self._settings.calibration)})
        except PORT_ERRORS as exc:
            # Best-effort telemetry: a transient read/decode failure must not
            # abort the scan. Narrow catch + WARNING (principle 1) so a
            # programming-error regression (AttributeError/TypeError) surfaces
            # instead of being swallowed at the default INFO log level.
            log.warning("Failed to emit protection event: %s", exc)

    def _ask_and_go_on(self, trouble: _Trouble) -> NoReturn:
        """The one way on from what a run cannot get over by itself: a trip
        of the tester, whether a reading showed it or an output that did not
        settle, or a tester that does not answer any more.

        The tube is off before anybody is asked, and nothing is put on before
        the tester answers and its error is cleared there: the anode trips no
        second time, and a voltage sent meanwhile would stand on the short
        for as long as the question waits. The run goes on with the next
        curve; or it ends, and takes no other (``_ended_by``). This curve is
        broken off either way (``_BreakSweep``)."""
        self._ask_until_it_goes_on(trouble)
        raise _BreakSweep(CURVE_STATUS_TRIPPED if trouble.about == ASKS_ABOUT_A_TRIP
                          else CURVE_STATUS_LINK_LOST)

    def _ask_until_it_goes_on(self, trouble: _Trouble) -> None:
        """... until nothing is in the way of the run, or it is to end."""
        log.warning("%s (Er=0x%02X)", trouble.failure, trouble.er)
        # (it stood at its point under the question)
        off = leave_the_tube_unfed(self._client)
        if trouble.er:
            self._tell({"event": SCAN_EVENT_HW_PROTECTION, "er": trouble.er,
                        "errors": decode_err(trouble.er)})
        still: Optional[_Trouble] = trouble
        while still is not None:
            if not self._on_comm_error:
                raise still.failure
            self._leave_if_stopped()
            answer = self._on_comm_error(ScanQuestion(
                still.about, still.failure, off,
                take_off=self._off_under_a_question))
            if answer != COMM_RETRY:
                self._leave_if_stopped()
                self._ended_by = still.failure
                break
            still, off = self._go_on_after(still)
        self._supplies.stand_at(Outputs(ua=0.0, ug1=_GRID_UNKNOWN_V, ug2=0.0))
        if self._ended_by is None:
            self._tell({"event": SCAN_EVENT_HW_PROTECTION_CLEARED})

    def _go_on_after(self, trouble: _Trouble,
                     ) -> Tuple[Optional[_Trouble], bool]:
        """The user has said to go on. What a trip takes off, and a tester
        switched off and on, is brought back: the anode the run measures on,
        for the tester goes back to its first one, and the heater. Returns
        what is still in the way of that, to be asked about, and whether the
        tube is known to be off. (A heater that does not come back ends the
        run.)"""
        client, settings, stop = self._client, self._settings, self._stop
        if trouble.about == ASKS_ABOUT_THE_LINK:
            _try_reopen(client)
            _interruptible_sleep(COMM_USER_RETRY_DELAY_S, stop)
        # Pass stop so this poll exits promptly on cancel
        # instead of blocking for all of its timeout.
        said = _wait_for_err_clear(client, stop=stop, timeout=(
            _ERR_POLL_TIMEOUT_S if trouble.about == ASKS_ABOUT_A_TRIP
            else _LINK_ANSWERS_WITHIN_S))
        self._leave_if_stopped()
        # (what did not get through while nobody answered does now)
        off = leave_the_tube_unfed(client)
        if said > 0:
            return _Trouble.of_a_trip(said), off
        if said:
            return _Trouble(ASKS_ABOUT_THE_LINK, LinkSilentError(_LINK_ANSWERS_WITHIN_S, 0.0)), off
        try:
            put_on_anode(client, settings.an, stop=stop)
            _restore_heater_and_wait(client, settings, self._progress, stop,
                                     last_warm=self._last_warm)
            # (what an earlier wait has left, broken off by a silent tester)
            let_the_tube_warm_up(client, settings, self._warm_from - time.monotonic(),
                                 self._progress, stop)
        except LinkSilentError as silent:
            self._warm_from = max(self._warm_from, time.monotonic() + silent.left_s)
            return _Trouble(ASKS_ABOUT_THE_LINK, silent), off
        except HeaterNotHeldError as lost:
            log.warning("The heater did not come back: %s", lost)
            self._ended_by = lost
        except ProtectionStands as trip:
            # (its own supply has tripped again on the way up)
            return _Trouble.of_a_trip(trip.error), off
        except PORT_ERRORS as exc:
            return _Trouble(ASKS_ABOUT_THE_LINK, exc), off
        return None, off

    def _leave_if_stopped(self) -> None:
        """A stop asked for while something is in the way of the run is a
        stop like any other: what has been measured is kept."""
        if self._asked_to_stop():
            raise _BreakSweep(CURVE_STATUS_USER_STOP)

    def _off_under_a_question(self) -> bool:
        """The same once more while a question waits, through a port opened
        anew: an adapter plugged in again is not heard through the old one.
        (Said once, before the question; here it may go on for an hour.)
        Not after a stop: the window may have let the port go by then."""
        if self._asked_to_stop():
            return False
        try:
            self._client.reopen()
        except PORT_ERRORS as exc:
            log.debug("The port does not open: %s", exc)
            return False
        if not leave_the_tube_unfed(self._client, told=logging.DEBUG):
            return False
        log.warning("The tester answers again: the anode and the screen are "
                    "off, the question still open")
        return True
