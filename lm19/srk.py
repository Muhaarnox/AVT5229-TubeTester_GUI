"""SRK (S, R, K) measurement at zone corner points.

Drives its outputs with ``Supplies`` and reads its points with
``_read_measurement_point`` of ``lm19.scan.io``, so SRK shares the same
feedforward/settle/verify behaviour as the main scan (caller domain is
physical).
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
from lm19.analysis import (
    Zone,
    compute_k,
    compute_sr_zone,
    estimate_srk_uncertainty,
    noise_of_a_current,
    with_room,
)
from lm19.calibration import CalibrationData, bias_it_comes_to, rest_bias
from lm19.app_config import AppConfig
from lm19.constants import EPS
from lm19.protocol import (
    PARAM_UA,
    PARAM_UG1,
    PARAM_UG2,
    UA_RESOLUTION_V,
    LM19Serial,
    reads_as_told,
    wire_room,
)
from lm19.scan.approach import GRID_WALK, REST_WALK, WalkEnd, WalkPlan, excess, over, walk
from lm19.scan.forecast import Limits
from lm19.scan.io import (
    Settle,
    Supplies,
    _read_measurement_point,
    end_over_an_open_grid,
    trip_words,
)
from lm19.scan.protection import _check_heater
from lm19.scan.transition import move_outputs, screen_behind
from lm19.scan.settings import (
    DEFAULT_SRK_SETTLE_BASE_S,
    DEFAULT_SRK_SETTLE_PER_VOLT_S,
    DEFAULT_SRK_UA_TOLERANCE,
    DEFAULT_SRK_UG2_TOLERANCE,
    DEFAULT_SRK_VERIFY_RETRIES,
)
from lm19.scan.exceptions import OutputNotThereError, ProtectionError

log = logging.getLogger(__name__)

# ── module local constants ──

# The narrowest zone S and R can still be read from. The anode span has
# to stand clear of the tolerance its two voltages are verified to; the
# grid span of the step the grid supply can tell apart.
SRK_MIN_UA_SPAN_V = 5.0
SRK_MIN_UG1_SPAN_V = 0.2
# of a span between two voltages typed with two decimals
_SPAN_TOLERANCE = 1e-6

# How the anode is walked up a zone: zones are some twenty volts tall.
_ZONE_ANODE_WALK = WalkPlan(first_step=2.0, min_step=UA_RESOLUTION_V,
                            max_step=10.0, resolution=UA_RESOLUTION_V)

# How many times the upper grid bias of a zone is brought down while
# room is looked for above its lowest anode voltage.
_MAX_ZONE_FITS = 4

# One reading tells a walk where the tube stands; the corners are what
# is averaged.
_WALK_SAMPLES = 1

# The step the grid setpoint is carried in. A narrowed zone ends on it:
# a bound between two setpoints would leave its own corner outside it.
_UG1_SETPOINT_STEP_V = 0.01


def _grid_setpoint_below(ug1: float) -> float:
    """The grid setpoint at or just more negative than ``ug1``."""
    steps = math.floor(round(ug1 / _UG1_SETPOINT_STEP_V, 6))
    return round(steps * _UG1_SETPOINT_STEP_V, 2)


class SrkLimitError(Exception):
    """A limit of the run leaves no zone to measure S/R/K in, or a corner
    of the zone was read over a limit.

    ``limit`` is the limit in the way (one of the ``CROSSES_*`` names of
    the scan forecast); ``ua`` and ``ug1`` say where the tube stood;
    ``read_over`` what it was read at on the way there, as a share of that
    limit (above one), or None: it was not taken over it.
    """

    def __init__(self, message: str, limit: str, ua: float,
                 ug1: float, read_over: Optional[float] = None) -> None:
        super().__init__(message)
        self.limit = limit
        self.ua = ua
        self.ug1 = ug1
        self.read_over = read_over


@dataclass
class SrkSettings:
    ua_min: float
    ua_max: float
    ug1_min: float
    ug1_max: float
    ug2: float
    samples: int = AppConfig.srk_samples
    settle_s: float = AppConfig.srk_settle_s
    calibration: CalibrationData = None  # type: ignore[assignment]
    # (how long the grid settles is settle_per_volt_s and settle_base_s of
    # srk.json; ug1_settle_s of app.json is that of a reset)
    ug1_verify_tolerance: float = AppConfig.ug1_verify_tolerance
    verify_retries: int = DEFAULT_SRK_VERIFY_RETRIES
    ua_tolerance: float = DEFAULT_SRK_UA_TOLERANCE
    ug2_tolerance: float = DEFAULT_SRK_UG2_TOLERANCE
    settle_per_volt_s: float = DEFAULT_SRK_SETTLE_PER_VOLT_S
    settle_base_s: float = DEFAULT_SRK_SETTLE_BASE_S
    is_triode: bool = False
    ug2_track_ua: bool = False
    ug2_offset: float = 0.0
    ug1_step: float = 0.0
    # The heater the tube stands on, found before the first reading
    # (``with_the_heater_it_finds``): it is to stay there, and a tube without
    # one (0) is asked nothing.
    uh: float = 0.0
    ih: float = 0.0
    # The tester's anode the tube is measured with (0 = not said: the
    # selector stays where it stands).
    an: int = 0
    # The limits of the run the measurement belongs to (0 = not set): the
    # zone is fitted under them before it is measured, and every corner
    # reading is checked against them.
    pa_limit_w: float = 0.0
    pg2_limit_w: float = 0.0
    ig2_limit_ma: float = 0.0
    ia_limit_ma: float = 0.0
    # ug1_step > 0 enables Ug1 sweep (mini-scan) for higher S/R/K precision.
    # Hardware limit: min reliable step = 0.04V (≥1 ADC LSB per step).
    # ATmega16 10-bit ADC, Ug1 charge pump comparator: ug1set = round(val*1024/Vref).
    # Steps < 0.04V may map to the same ug1set → same physical voltage.
    # Recommended: 0.04V (max points, good) or 0.08V (≥2 LSB, ironclad).

    @property
    def screen_follows(self) -> bool:
        """The screen stands behind the anode (a true triode has none)."""
        return self.ug2_track_ua and not self.is_triode


def _srk_ug1_values(settings: SrkSettings) -> List[float]:
    """Build the list of Ug1 values for SRK measurement.

    When ``ug1_step > 0``, generates values from *ug1_min* to *ug1_max*
    (inclusive) with the given step.  Otherwise falls back to the classic
    2-point list ``[ug1_min, ug1_max]``.

    Both *ug1_min* and *ug1_max* are negative (e.g. -4, -2), so stepping
    goes from more-negative to less-negative.

    Hardware context: each step must produce a distinct ``ug1set`` value
    in the firmware (10-bit ADC).  At 0.04V, the minimum ADC LSB diff is 1
    across the full 0-24V range.  At 0.08V, it's always ≥2 LSB.
    """
    if settings.ug1_step <= 0:
        return [settings.ug1_min, settings.ug1_max]

    step = settings.ug1_step
    vals: List[float] = []
    v = settings.ug1_min
    while v < settings.ug1_max - step * 0.01:  # tolerance for float rounding
        vals.append(round(v, 4))
        v += step
    # Always include ug1_max
    if not vals or abs(vals[-1] - settings.ug1_max) > step * 0.01:
        vals.append(round(settings.ug1_max, 4))
    return vals


def _limits(settings: SrkSettings) -> Limits:
    return Limits(pa_w=settings.pa_limit_w, pg2_w=settings.pg2_limit_w,
                  ig2_ma=settings.ig2_limit_ma, ia_ma=settings.ia_limit_ma)


def _supplies_of(client: LM19Serial, settings: SrkSettings,
                 stop: Optional[Callable[[], bool]]) -> Supplies:
    """The three supplies as S/R/K commands them: each is held to its
    tolerance (``OutputNotThereError``), the anode and the screen are given
    the same time whatever their way."""
    return Supplies(client, settings.calibration, {
        PARAM_UA: Settle(0.0, settings.settle_s, settings.ua_tolerance,
                         settings.verify_retries),
        PARAM_UG1: Settle(settings.settle_per_volt_s, settings.settle_base_s,
                          settings.ug1_verify_tolerance,
                          settings.verify_retries),
        PARAM_UG2: Settle(0.0, settings.settle_s, settings.ug2_tolerance,
                          settings.verify_retries),
    }, stop=stop, refuses=True)


def _move(supplies: Supplies, *, ua: Optional[float] = None,
          ug1: Optional[float] = None, ug2: Optional[float] = None) -> None:
    """Take the supplies to these voltages from wherever they stand, in the
    order that is safe from there."""
    move_outputs(supplies.outputs(), ua=ua, ug1=ug1, ug2=ug2,
                 settle_ua=supplies.settle_ua, settle_ug1=supplies.settle_ug1,
                 settle_ug2=supplies.settle_ug2)


def _read_checked(client: LM19Serial, settings: SrkSettings,
                  samples: int,
                  stop: Optional[Callable[[], bool]] = None,
                  told_ug1: float = 0.0) -> Optional[Dict]:
    """One reading of the tube, refused when the instrument reports an
    error, the heater has gone or the grid has let go of the bias it was
    told: each yields garbage S/R/K, and must end the measurement loudly
    rather than be averaged in.

    ``None`` when a stop is asked for before the reading or by its end:
    an emergency stop switches the outputs off while the samples are
    taken, and such a reading is neither a corner nor a heater that
    went."""
    if stop is not None and stop():
        return None
    point = _read_measurement_point(client, settings.calibration, samples)
    if stop is not None and stop():
        log.info("SRK: a reading ended after a stop was asked for: not kept")
        return None
    er = int(point.get("er", 0) or 0)
    if er:
        raise ProtectionError(trip_words(er), er)
    end_over_an_open_grid(client, told_ug1, point["ug1"])
    _check_heater(point, settings)
    return point


@dataclass(frozen=True)
class ZoneFit:
    """The zone S/R/K is measured in, once it has been fitted under the
    limits of the run."""
    # the settings to measure with: the zone as asked, or narrower
    settings: SrkSettings
    # the limit that made it narrower (None: the zone is as asked)
    narrowed_by: Optional[str] = None
    # the fitting was stopped before it was done
    interrupted: bool = False

    def zone(self) -> Dict[str, float]:
        """The bounds of the zone that is measured."""
        return {"ua_min": self.settings.ua_min,
                "ua_max": self.settings.ua_max,
                "ug1_min": self.settings.ug1_min,
                "ug1_max": self.settings.ug1_max}


def zone_too_narrow(settings: SrkSettings) -> bool:
    """Whether the zone asked for is too small to read S and R from, before
    any limit has a say in it."""
    return (settings.ua_max - settings.ua_min < SRK_MIN_UA_SPAN_V
            or _too_near(settings.ug1_max, settings.ug1_min))


def _too_near(ug1_max: float, ug1_min: float) -> bool:
    """Whether two biases are too near each other to read S between them. The
    least distance is one a half of a zone comes to: worked out in binary
    fractions, half of 0.4 V is a little under 0.2."""
    return ug1_max - ug1_min < SRK_MIN_UG1_SPAN_V - _SPAN_TOLERANCE


class _FittingStopped(Exception):
    """A stop was asked for while a zone was fitted."""


class _WayThroughAZone:
    """The way to the hottest corner of a zone nobody has read yet: one supply
    after another, in sub-steps that stop short of a limit of the run."""

    def __init__(self, client: LM19Serial, settings: SrkSettings,
                 stop: Optional[Callable[[], bool]]) -> None:
        self._client = client
        self._settings = settings
        self._stop = stop
        self._limits = _limits(settings)
        self._supplies = _supplies_of(client, settings, stop)
        if settings.is_triode:
            self._supplies.zero_the_screen()
        # the limit that has made the zone narrower
        self.narrowed_by: Optional[str] = None

    def to_the_lower_corner(self) -> WalkEnd:
        """To the lower corner, from rest: nothing is known of the tube with
        the grid where it stands and the supplies of the zone. Nor does the
        rest bias shut every tube: the supply that tells on its current - the
        screen of its own, the anode of a triode - is walked up under it."""
        settings, supplies = self._settings, self._supplies
        now = supplies.outputs()
        rest = min(rest_bias(settings.calibration), settings.ug1_min)
        if settings.is_triode or settings.screen_follows:
            settle, wanted = self._settle_the_anode, settings.ua_min
            stands, screen = min(now.ua, wanted), None
            if settings.screen_follows:
                if now.ug2 < screen_behind(stands, settings.ug2_offset):
                    stands = 0.0        # (the screen has a way up of its own)
                screen = min(now.ug2,
                             screen_behind(stands, settings.ug2_offset))
            _move(supplies, ug1=rest, ua=stands, ug2=screen)
        else:
            settle, wanted = supplies.settle_ug2, settings.ug2
            stands = min(now.ug2, wanted)
            _move(supplies, ug1=rest, ua=settings.ua_min, ug2=stands)
        foot = self._walk(start=stands, target=wanted, settle=settle,
                          plan=REST_WALK)
        if foot.reached:
            foot = self._walk(start=rest, target=settings.ug1_min,
                              settle=supplies.settle_ug1, plan=GRID_WALK,
                              before=foot.last)
        if not foot.reached:
            raise self._blocked(foot, "the zone cannot be entered")
        return foot

    def open_the_grid(self, corner: WalkEnd) -> Tuple[float, Optional[Dict]]:
        """On to the upper grid bias, still at the lower anode voltage: the
        corner where a screen on its own supply takes the most. Returns the
        bias the zone ends at, and the reading there."""
        settings = self._settings
        end = self._walk(start=settings.ug1_min, target=settings.ug1_max,
                         settle=self._supplies.settle_ug1, plan=GRID_WALK,
                         before=corner.last, after=corner)
        top = settings.ug1_max
        if not end.reached:
            top = _grid_setpoint_below(end.at)
            self.narrowed_by = end.stopped_by
        if _too_near(top, settings.ug1_min):
            # (before the anode goes up: there is nothing to measure at its top,
            # and the refusal names the place the limit was met at)
            raise self._blocked(end, "no zone is left to measure in")
        return top, end.last

    def raise_the_anode(self, ug1_top: float, foot: Optional[Dict],
                        ) -> Tuple[float, float]:
        """Then the anode up, at the upper grid bias: the hottest corner. If
        it leaves no room above the lower anode voltage, the upper grid
        bias comes down and the anode is tried again. Returns the upper
        anode voltage and the upper bias of what can be measured."""
        settings = self._settings
        for _ in range(_MAX_ZONE_FITS):
            up = self._walk(start=settings.ua_min, target=settings.ua_max,
                            settle=self._settle_the_anode,
                            plan=_ZONE_ANODE_WALK, before=foot)
            ua_top = settings.ua_max
            if not up.reached:
                ua_top = math.floor(up.at / UA_RESOLUTION_V) * UA_RESOLUTION_V
                self.narrowed_by = self.narrowed_by or up.stopped_by
            if ua_top - settings.ua_min >= SRK_MIN_UA_SPAN_V:
                return ua_top, ug1_top
            ug1_top = _grid_setpoint_below(
                settings.ug1_min + (ug1_top - settings.ug1_min) / 2.0)
            if _too_near(ug1_top, settings.ug1_min):
                break
            self.narrowed_by = up.stopped_by or self.narrowed_by
            # back to the foot of the zone with the grid half-way down: the
            # grid closes before the anode moves
            _move(self._supplies, ua=settings.ua_min, ug1=ug1_top,
                  ug2=self._screen_at(settings.ua_min))
            foot = self._read()
        raise self._blocked(up, "no zone is left to measure in")

    def _screen_at(self, ua: float) -> Optional[float]:
        """Where a screen that follows the anode goes with it; None for one
        that is left alone."""
        settings = self._settings
        return (screen_behind(ua, settings.ug2_offset)
                if settings.screen_follows else None)

    def _settle_the_anode(self, ua: float) -> float:
        """Take the anode — and a screen that follows it — to ``ua``."""
        _move(self._supplies, ua=ua, ug2=self._screen_at(ua))
        return self._supplies.outputs().ua

    def _read(self) -> Optional[Dict]:
        """The reading a step of the walk is judged by. Over a limit it is taken
        once more: one wild reading left 7 V of the 50 V of a zone, or none, to
        a tube that stood at half of its power."""
        point = self._read_once()
        if point is None or over(point, self._limits) is None:
            return point
        return self._read_once()

    def _read_once(self) -> Optional[Dict]:
        return _read_checked(self._client, self._settings, _WALK_SAMPLES,
                             self._stop, self._supplies.told_ug1)

    def _walk(self, *, start: float, target: float,
              settle: Callable[[float], float], plan: WalkPlan,
              before: Optional[Dict] = None,
              after: Optional[WalkEnd] = None) -> WalkEnd:
        end = walk(start=start, target=target, settle=settle, read=self._read,
                   limits=self._limits, plan=plan, before=before, after=after,
                   stopped=self._stop)
        if end.interrupted:
            raise _FittingStopped()
        return end

    def _blocked(self, end: WalkEnd, what: str) -> SrkLimitError:
        stands, limit = self._supplies.outputs(), end.stopped_by or ""
        return SrkLimitError(
            f"{what}: the {end.stopped_by} limit stands in the way at "
            f"Ua={stands.ua:.0f} V, Ug1={stands.ug1:.2f} V",
            limit, stands.ua, stands.ug1,
            read_over=None if end.over_reading is None
            else excess(end.over_reading, self._limits).get(limit))


def fit_zone_to_limits(
    client: LM19Serial,
    settings: SrkSettings,
    stop: Optional[Callable[[], bool]] = None,
) -> ZoneFit:
    """Find how much of the zone can be measured under the limits of the
    run — before a corner of it is measured.

    The corners of a zone are operating points nothing has read: the zone
    is a catalogue point with a margin around it, and a tube that draws
    more than its type, or a limit set below the catalogue's, puts its
    upper corners over the limit. So the zone is walked first, the way a
    scan walks into a curve: the grid from rest to the lower bias at the
    lower anode voltage, on to the upper bias, then the anode up to the
    upper voltage — each in sub-steps that stop short of a limit.

    Where a walk stops, the zone is narrowed to what was reached: its
    upper anode voltage first, and — when the upper grid bias leaves no
    room above the lower anode voltage — its upper grid bias. The lower
    corner is never moved. ``SrkLimitError`` when the lower corner cannot
    be reached, or what is left is too small to read S and R from.
    """
    if not _limits(settings).any_set():
        return ZoneFit(settings)
    way = _WayThroughAZone(client, settings, stop)
    try:
        corner = way.to_the_lower_corner()
        ug1_top, foot = way.open_the_grid(corner)
        ua_top, ug1_top = way.raise_the_anode(ug1_top, foot)
    except _FittingStopped:
        return ZoneFit(settings, interrupted=True)
    if way.narrowed_by is None:
        return ZoneFit(settings)
    fitted = dataclasses.replace(settings, ua_max=float(ua_top),
                                 ug1_max=float(ug1_top))
    log.warning(
        "SRK zone narrowed by the %s limit: Ua %.0f..%.0f V (asked "
        "..%.0f), Ug1 %.2f..%.2f V (asked ..%.2f)", way.narrowed_by,
        fitted.ua_min, fitted.ua_max, settings.ua_max, fitted.ug1_min,
        fitted.ug1_max, settings.ug1_max)
    return ZoneFit(fitted, narrowed_by=way.narrowed_by)


def _zone_as_verified(settings: SrkSettings) -> Zone:
    """The zone with room for what its corners are verified to: every point
    was read where it was asked for, within these tolerances. Held to the
    bounds themselves, the zone loses the corners of an instrument that reads
    its grid a few hundredths of a volt low — and with them S and K."""
    ua_room = settings.ua_tolerance + wire_room(PARAM_UA)
    return with_room(Zone(
        ua_min=settings.ua_min, ua_max=settings.ua_max,
        ug1_min=settings.ug1_min, ug1_max=settings.ug1_max,
        ug2=settings.ug2,
        # (a screen behind the anode: the two of them are read)
        ug2_tolerance=ua_room + settings.ug2_tolerance + wire_room(PARAM_UG2) + EPS,
        is_triode=settings.is_triode,
        ug2_track_ua=settings.ug2_track_ua,
        ug2_offset=settings.ug2_offset,
    ), ua=ua_room, ug1=settings.ug1_verify_tolerance + wire_room(PARAM_UG1))


def _read_corner(client: LM19Serial, settings: SrkSettings,
                 supplies: Supplies, ug1: float,
                 stop: Optional[Callable[[], bool]]) -> Optional[Dict]:
    """The point of a corner the supplies stand at, its grid told ``ug1``,
    held to all that a corner has to be. None - a stop was asked for."""
    stands = supplies.outputs()
    point = _read_checked(client, settings, settings.samples, stop,
                          supplies.told_ug1)
    if point is None:
        return None
    # The grid, while the anode and the screen moved: by the readings
    # of the point, which come with a checksum. Asked for alone, a
    # -7.7 V that lost a digit was a grid that had let go.
    if not reads_as_told(PARAM_UG1, bias_it_comes_to(settings.calibration, ug1), point["ug1"],
                         settings.ug1_verify_tolerance):
        raise OutputNotThereError(PARAM_UG1, ug1, float(point["ug1"]))
    # Override with verified voltage values for accuracy
    point["ua"] = stands.ua
    point["ug2"] = stands.ug2
    # A corner over a limit of the run is not a point to measure
    # S/R/K at: the zone is fitted under the limits beforehand,
    # and what still reads over them ends the measurement.
    crossed = over(point, _limits(settings))
    if crossed is not None:
        raise SrkLimitError(
            f"corner Ua={stands.ua:.0f} V, Ug1={point['ug1']:.2f}"
            f" V reads over the {crossed} limit", crossed,
            stands.ua, point["ug1"])
    return point


def measure_srk(
    client: LM19Serial,
    settings: SrkSettings,
    progress: Optional[Callable[[int, int], None]] = None,
    stop: Optional[Callable[[], bool]] = None,
) -> Tuple[Optional[float], Optional[float], Optional[float], List[Dict], Dict[str, Optional[float]]]:
    """Measure S, R, K parameters in the zone.

    When ``settings.ug1_step > 0``, Ug1 is swept from *ug1_min* to
    *ug1_max* with the given step (mini-scan), producing many more
    points and significantly higher precision for S (transconductance)
    via linear regression.

    When ``ug1_step == 0`` (default), the classic 4-corner-point mode
    is used: only ``ug1_min`` and ``ug1_max``.

    Its outputs are set and its points read by the helpers of a scan. An
    output that stands farther from where it was told than the tolerance of
    S/R/K ends the measurement (``OutputNotThereError``), where a scan goes on
    and says so in its summary.

    Returns S, R, K, the points they are of and the standard error of each,
    by its name; what the points do not give is ``None``.
    """
    points: List[Dict] = []
    # the bias each of them was asked at
    asked_ug1: List[float] = []

    ua_values = [settings.ua_min, settings.ua_max]
    ug1_values = _srk_ug1_values(settings)

    supplies = _supplies_of(client, settings, stop)
    # True triode: set Ug2=0 once, no verification needed
    if settings.is_triode:
        supplies.zero_the_screen()
    # A screen with its own supply is commanded once, on the way to the
    # first corner; a triode has none to command.
    screen_stands = settings.is_triode

    corners = [(ug1, ua, first) for ug1 in ug1_values
               for ua, first in zip(ua_values, (True, False))]
    for ug1, ua, first in corners:
        if stop and stop():
            break
        target_ug2: Optional[float] = None
        if settings.screen_follows:
            target_ug2 = screen_behind(ua, settings.ug2_offset)
        elif not screen_stands:
            target_ug2 = settings.ug2

        # The grid is commanded on the way to the first corner of its
        # curve only. The supplies may stand at rest, at the end of a
        # scan or at the far corner of the previous curve — the order
        # of the three commands follows from where they stand.
        _move(supplies, ua=ua, ug1=ug1 if first else None, ug2=target_ug2)
        if stop and stop():
            # A settle asked to stop returns without reaching its
            # setpoint, and an emergency stop has switched the outputs
            # off: the grid read back now is no drift.
            break
        screen_stands = True
        point = _read_corner(client, settings, supplies, ug1, stop)
        if point is None:
            break
        points.append(point)
        asked_ug1.append(ug1)
        if progress:
            progress(len(points), len(corners))

    # Compute S, R, K
    s, r = compute_sr_zone(points, _zone_as_verified(settings), asked_ug1)
    k = compute_k(s, r)

    delta_ua = (settings.ua_max - settings.ua_min) / 2.0
    delta_ug1 = (settings.ug1_max - settings.ug1_min) / 2.0
    uncertainty = estimate_srk_uncertainty(
        s, r, delta_ua, delta_ug1, settings.samples, levels=len(set(asked_ug1)),
        sigma_ia=noise_of_a_current(max((point["ia"] for point in points), default=0.0)))

    return s, r, k, points, uncertainty
