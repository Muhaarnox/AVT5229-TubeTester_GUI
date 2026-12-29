"""ScanRange / ScanSettings dataclasses + constants + scan_point_count.

Pure data layer — no hardware I/O. Imported by every other scan submodule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.constants import EPS
from lm19.protocol import PARAM_UA, PARAM_UG1

# ── Internal numeric constants ─────────────────────────────────────────
_UA_DELTA_MIN = 0.01            # V — minimum Ua delta for slope calculation
_FRANGE_PRECISION = 6           # decimal digits for _frange rounding
_IA_RANGE_MIN = 0.1             # mA — floor for Ia range in interval analysis
_DOWN_SWEEP_GAP_FACTOR = 1.01   # gap tolerance for inserting sub-steps
_GRID_INTERVAL_MARGIN = 0.5     # V — overlap margin for _mark_grid_intervals

# The parabola a forecast continues a curve with (lm19/scan/forecast.py::
# extrapolated) is unstable when its three points span little anode
# voltage: the noise of the readings is divided by that span, and the
# square of the step ahead carries it off the chart. _UA_DELTA_MIN above
# only keeps a slope from dividing by zero; the span below is what keeps
# the bend of the parabola a property of the tube — at 0.5 V the noise is
# amplified ~50× less than at 0.01 V. Over a narrower span the line of the
# last two points is taken.
_QUADRATIC_MIN_BASELINE_V = 0.5

# Sanity ceiling for predicted Ig2: anything above this multiple of the
# Ig2 limit is clearly an extrapolation blow-up (real screen-grid currents
# don't 5×-overshoot the protection limit before the actual hardware trip
# fires). Predictions above this are dropped (None returned), so they
# don't trigger the predictive break with garbage data.
_PREDICT_MAX_OVER_LIMIT = 5.0

# If Pa is exceeded on the very first Ua point for this many consecutive
# Ug1 curves, abort the Ug1 sweep — further curves will only be worse.
# (UI guarantees Ua ascending and Ug1 from closed to open, so Pa only grows.
#  For independent Ug2 sweep, abort requires both up- and down-sweep empty.)
_MAX_CONSECUTIVE_PA_BREAKS = 1

# ── Public defaults (used by ScanSettings + UI / SRK) ──────────────────
# Settle floors come from the tester's measured step responses (see
# docs/SCAN_LOGIC.md, "Measured settling times"): 93 ms ADC frames, a
# capacitor-current tail in Ia for three frames after a Ua/Ug2 ramp, and
# a grid node that discharges toward 0 V ever more slowly near 0 V.
DEFAULT_SCAN_UA_SETTLE_PER_VOLT_S = AppConfig.scan_ua_settle_per_volt_s
DEFAULT_SCAN_UA_SETTLE_BASE_S = AppConfig.scan_ua_settle_base_s
DEFAULT_SCAN_UA_TOLERANCE = AppConfig.scan_ua_tolerance
DEFAULT_SCAN_UA_RETRIES = AppConfig.scan_ua_retries
DEFAULT_SCAN_UG1_SETTLE_PER_VOLT_S = AppConfig.scan_ug1_settle_per_volt_s
DEFAULT_SCAN_UG1_SETTLE_BASE_S = AppConfig.scan_ug1_settle_base_s
DEFAULT_SCAN_UG1_TOLERANCE = AppConfig.scan_ug1_tolerance
DEFAULT_SCAN_UG1_RETRIES = AppConfig.scan_ug1_retries
DEFAULT_SCAN_UG2_SETTLE_PER_VOLT_S = AppConfig.scan_ug2_settle_per_volt_s
DEFAULT_SCAN_UG2_SETTLE_BASE_S = AppConfig.scan_ug2_settle_base_s
DEFAULT_SCAN_UG2_TOLERANCE = AppConfig.scan_ug2_tolerance
DEFAULT_SCAN_UG2_RETRIES = AppConfig.scan_ug2_retries
DEFAULT_SRK_VERIFY_RETRIES = AppConfig.srk_verify_retries
DEFAULT_SRK_UA_TOLERANCE = AppConfig.srk_ua_tolerance
DEFAULT_SRK_UG2_TOLERANCE = AppConfig.srk_ug2_tolerance
DEFAULT_SRK_SETTLE_PER_VOLT_S = AppConfig.srk_settle_per_volt_s
DEFAULT_SRK_SETTLE_BASE_S = AppConfig.srk_settle_base_s

# Comm-error retry delays: short pause for automatic retries,
# longer pause when user explicitly requests retry via dialog.
COMM_AUTO_RETRY_DELAY_S = 0.1
COMM_USER_RETRY_DELAY_S = 0.2


@dataclass
class ScanRange:
    start: float
    stop: float
    step: float


@dataclass
class ScanSettings:
    ua: ScanRange
    ug1: ScanRange
    ug2: ScanRange
    uh: float
    ih: float
    an: int = 1
    is_triode: bool = False
    ug2_track_ua: bool = False
    ug2_offset: float = 0.0
    calibration: CalibrationData = None  # type: ignore[assignment]
    pa_max_w: float = 0.0
    pa_over_pct: float = 0.0
    # Per-parameter settle/verify settings
    ua_settle_per_volt_s: float = DEFAULT_SCAN_UA_SETTLE_PER_VOLT_S
    ua_settle_base_s: float = DEFAULT_SCAN_UA_SETTLE_BASE_S
    ua_tolerance: float = DEFAULT_SCAN_UA_TOLERANCE
    ua_retries: int = DEFAULT_SCAN_UA_RETRIES
    ug1_settle_per_volt_s: float = DEFAULT_SCAN_UG1_SETTLE_PER_VOLT_S
    ug1_settle_base_s: float = DEFAULT_SCAN_UG1_SETTLE_BASE_S
    ug1_tolerance: float = DEFAULT_SCAN_UG1_TOLERANCE
    ug1_retries: int = DEFAULT_SCAN_UG1_RETRIES
    ug2_settle_per_volt_s: float = DEFAULT_SCAN_UG2_SETTLE_PER_VOLT_S
    ug2_settle_base_s: float = DEFAULT_SCAN_UG2_SETTLE_BASE_S
    ug2_tolerance: float = DEFAULT_SCAN_UG2_TOLERANCE
    ug2_retries: int = DEFAULT_SCAN_UG2_RETRIES
    ia_samples: int = AppConfig.scan_ia_samples
    ia_outlier_ratio: float = AppConfig.scan_ia_outlier_ratio
    ia_outlier_reread_samples: int = AppConfig.scan_ia_outlier_reread_samples
    comm_retries: int = AppConfig.scan_comm_retries
    # What the tube needs to be warm again after its heater was off; the
    # wait after a trip is as long as it was off, and no longer than this.
    warmup_s: float = 0.0
    # What is left of that as the run begins, by the count of whoever starts
    # it: for so long the tube stands on its heater alone before its curves.
    warm_up_left_s: float = 0.0
    pig2_max_w: float = 0.0
    pig2_over_pct: float = 0.0
    ig2_max_ma: float = 0.0
    # The anode current the run keeps the tube under: a share of what the
    # instrument measures up to (0 = not held). Past the top of its range
    # the instrument trips and the run is over.
    ia_max_ma: float = 0.0
    # Adaptive refine (two-pass)
    refine_enabled: bool = AppConfig.scan_refine_enabled
    refine_max_depth: int = AppConfig.scan_refine_max_depth
    refine_min_step_ua: float = AppConfig.scan_refine_min_step_ua
    refine_onset_ma: float = AppConfig.scan_refine_onset_ma
    refine_curvature_thr: float = AppConfig.scan_refine_curvature_thr
    refine_gradient_ratio: float = AppConfig.scan_refine_gradient_ratio
    refine_ig2_delta_min: float = AppConfig.scan_refine_ig2_delta_min
    refine_delta_ia_thr: float = AppConfig.scan_refine_delta_ia_thr
    down_max_step_v: float = AppConfig.scan_down_max_step_v


def _frange(start: float, stop: float, step: float) -> List[float]:
    """Inclusive float-range list with rounding to ``_FRANGE_PRECISION`` digits.

    Supports both ascending (``start <= stop``) and descending sweeps.
    Returns ``[start]`` for ``step == 0``. ``ValueError`` - a step below zero
    on the way up: it leads away from the end of the range, and never there.
    """
    values: List[float] = []
    if step == 0:
        return [start]
    if step < 0 and start <= stop:
        raise ValueError(f"a step of {step:g} does not lead from {start:g} up to {stop:g}")
    if start <= stop:
        v = start
        while v <= stop + EPS:
            values.append(round(v, _FRANGE_PRECISION))
            v += step
    else:
        v = start
        while v >= stop - EPS:
            values.append(round(v, _FRANGE_PRECISION))
            v -= abs(step)
    return values


def check_that_the_ranges_rise(settings: ScanSettings) -> None:
    """``ValueError`` - the range of the anode or of the grid begins above its
    end. A sweep goes from the safest end of them up, and that way it is
    watched: with the anode led down from the top nobody looked at the screen,
    and that of an EL84 stood at four times its power for two seconds and a
    half. (The levels of the screen are taken in the order they come.)"""
    for name, one in ((PARAM_UA, settings.ua), (PARAM_UG1, settings.ug1)):
        if one.start > one.stop:
            raise ValueError(f"the range of {name} goes down, from {one.start:g} to {one.stop:g} V")


def scan_point_count(settings: ScanSettings) -> int:
    """Total number of points the scan will produce (no refine)."""
    ua_n = len(_frange(settings.ua.start, settings.ua.stop, settings.ua.step))
    ug1_n = len(_frange(settings.ug1.start, settings.ug1.stop, settings.ug1.step))
    if settings.is_triode or settings.ug2_track_ua:
        return ua_n * ug1_n
    ug2_n = len(_frange(settings.ug2.start, settings.ug2.stop, settings.ug2.step))
    return ua_n * ug1_n * ug2_n


# The pace of the tester, beside the waits a scan is set to: a setpoint sent,
# come to and read back; a sample of a reading.
_SETPOINT_TAKES_S = 0.3
_SAMPLE_TAKES_S = 0.1
# How far the anode goes at once, to the next point of its curve or back to the
# first one of the next.
_AT_ONCE_V = 25.0


def scan_takes_s(settings: ScanSettings) -> float:
    """About how long a scan takes, with every point of its grid taken and
    every voltage led there by steps. A tube that draws little is not led so,
    and a curve that meets a limit ends sooner; but on its way to one the steps
    are small, and a scan of a pentode along its limits took a third longer. A
    refinement adds points of its own."""
    move_s = settings.ua_settle_base_s + _SETPOINT_TAKES_S
    if settings.ug2_track_ua:
        move_s += settings.ug2_settle_base_s + _SETPOINT_TAKES_S
    step_v = abs(settings.ua.step)
    point_s = (max(1.0, step_v / _AT_ONCE_V) * move_s + step_v * settings.ua_settle_per_volt_s
               + settings.ia_samples * _SAMPLE_TAKES_S)
    way_back = abs(settings.ua.stop - settings.ua.start) / _AT_ONCE_V
    curve_s = (settings.ug1_settle_base_s + abs(settings.ug1.step) * settings.ug1_settle_per_volt_s
               + _SETPOINT_TAKES_S + way_back * move_s)
    points = scan_point_count(settings)
    curves = points / len(_frange(settings.ua.start, settings.ua.stop, settings.ua.step))
    return points * point_s + curves * curve_s
