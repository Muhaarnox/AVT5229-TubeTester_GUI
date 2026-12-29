
from __future__ import annotations

import logging
import math
from dataclasses import Field, dataclass, fields
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Collection, Dict, Iterable, List, Optional, Tuple

from .calibration import CalibrationData
from .config import DEFAULT_LIMITS, ConfigProblem, read_device_limits
from .data_paths import DATA_DIRS
from .io_utils import RecordUnreadable, read_record, write_json
from .plot_look import (
    CONFIG_LABEL,
    CONFIG_PREFIX,
    CORNER_TOP_LEFT,
    GRID_NORMAL,
    LABEL_DETAIL_NUMBER,
    TUBE_PALETTE_STANDARD,
)
from .plot_style import (
    COLOR_MAPS,
    DEFAULT_LINE_WIDTH,
    PLOT_FONT_PT,
    SERIES_MARKER_SIZE,
)

LOGGER = logging.getLogger(__name__)

SCAN_REQUIRED_KEYS = (
    "ua_settle_per_volt_s", "ua_settle_base_s", "ua_tolerance", "ua_retries",
    "ug1_settle_per_volt_s", "ug1_settle_base_s", "ug1_tolerance", "ug1_retries",
    "ug2_settle_per_volt_s", "ug2_settle_base_s", "ug2_tolerance", "ug2_retries",
    "ia_samples", "pa_over_pct", "pig2_over_pct",
)

SRK_REQUIRED_KEYS = (
    "samples", "settle_s", "verify_retries", "ua_tolerance", "ug2_tolerance",
    "settle_per_volt_s", "settle_base_s", "ug1_step",
)

HEALTH_REQUIRED_KEYS = (
    "ua_tolerance_v", "ug1_tolerance_v", "ug2_tolerance_v",
    "ua_retries", "ug1_retries", "ug2_retries",
    "ua_settle_per_volt_s", "ua_settle_base_s",
    "ug1_settle_per_volt_s", "ug1_settle_base_s",
    "ug2_settle_per_volt_s", "ug2_settle_base_s",
    "ia_samples",
    "emission_enabled_default", "emission_uh_ratio",
    "emission_stable_warmup_ratio", "emission_stable_min_s", "emission_stable_max_s",
    "preheat_required_ratio",
    "weight_ia", "weight_s", "weight_rh", "weight_screen", "weight_emission",
    "verdict_strong_min", "verdict_good_min", "verdict_weak_min",
)


@dataclass
class AppConfig:
    """The settings of the program, each with the value it ships with: a file
    that is not there, or does not name one, leaves it at that. Whatever else
    has a default of the same thing (``ScanSettings``, ``SrkSettings``) takes
    it from here."""

    locale: str = "en"
    default_com_port: str = ""
    live_poll_ms: int = 500
    live_poll_during_test: bool = True
    manual_heater_tolerance_pct: float = 10.0
    serial_timeout_s: float = 0.3
    serial_write_timeout_s: float = 0.3
    read_param_timeout_s: float = 1.0
    read_lcd_timeout_s: float = 2.0
    serial_set_param_delay_s: float = 0.05
    plot_ia_max: float = 100.0
    ug1_after_stop: float = -24.0
    ug1_settle_s: float = 0.5
    ug1_verify_tolerance: float = 0.1
    srk_samples: int = 5
    srk_settle_s: float = 0.7
    srk_verify_retries: int = 3
    srk_ua_tolerance: float = 1.0
    srk_ug2_tolerance: float = 1.0
    srk_settle_per_volt_s: float = 0.23
    srk_settle_base_s: float = 0.7
    srk_ug1_step: float = 0.04
    # srk_ug1_step: Ug1 step for SRK sweep mode (V). 0 = classic 2-point.
    # Min reliable: 0.04V (≥1 ADC LSB per step on ATmega16 10-bit ADC).
    # 0.08V = ironclad (≥2 LSB). < 0.04V may give identical ug1set values.
    # Settle floors: the firmware reports 93 ms frame means, and the Ia
    # frame overlapping a Ua/Ug2 ramp carries the output-capacitor current
    # (~7 mA), with a +0.2/+0.1/+0.05 mA tail over the next three frames —
    # 0.4 s keeps the first Ia sample three frames past the ramp. The Ug1
    # node discharges passively toward 0 V and slows down near it (0.11 s/V
    # at −20 V, 0.72 s/V below −1 V): 0.23 s/V + 0.7 s covers every step
    # measured over 0…−24 V, including the −24 V lock → −0.5 V jump (5 s).
    scan_ua_settle_per_volt_s: float = 0.0025
    scan_ua_settle_base_s: float = 0.4
    scan_ua_tolerance: float = 1.0
    scan_ua_retries: int = 2
    scan_ug1_settle_per_volt_s: float = 0.23
    scan_ug1_settle_base_s: float = 0.7
    scan_ug1_tolerance: float = 0.1
    scan_ug1_retries: int = 2
    scan_ug2_settle_per_volt_s: float = 0.005
    scan_ug2_settle_base_s: float = 0.45
    scan_ug2_tolerance: float = 1.0
    scan_ug2_retries: int = 2
    scan_ia_samples: int = 3
    scan_ia_outlier_ratio: float = 1.1
    scan_ia_outlier_reread_samples: int = 3
    scan_pa_over_pct: float = 20.0
    scan_pig2_over_pct: float = 20.0
    scan_comm_retries: int = 2
    # Adaptive refine (two-pass)
    scan_refine_enabled: bool = False
    scan_refine_max_depth: int = 2
    scan_refine_min_step_ua: float = 3.0
    scan_refine_onset_ma: float = 0.5
    scan_refine_curvature_thr: float = 0.15
    scan_refine_gradient_ratio: float = 3.0
    scan_refine_ig2_delta_min: float = 0.5
    scan_refine_delta_ia_thr: float = 0.25
    scan_down_max_step_v: float = 25.0
    ig2_hw_margin_pct: int = 80
    ia_hw_margin_pct: int = 90
    heater_zero_warn_uh_v: float = 0.1
    heater_zero_warn_ih_a: float = 0.1
    amp_sweep_amplitude_steps: int = 40
    amp_sweep_ra_min_factor: float = 0.2
    amp_sweep_ra_max_factor: float = 5.0
    amp_sweep_ra_min_abs_kohm: float = 0.5
    amp_sweep_ra_max_abs_kohm: float = 100.0
    amp_sweep_ra_steps: int = 60
    amp_opt_ra_min_factor: float = 0.1
    amp_opt_ra_max_factor: float = 10.0
    amp_opt_ra_min_abs_kohm: float = 0.5
    amp_opt_ra_max_abs_kohm: float = 200.0
    amp_opt_ra_steps: int = 100
    ra_dialog_max_factor: float = 4.0
    ra_dialog_max_abs_kohm: float = 20.0
    ra_dialog_min_abs_kohm: float = 0.5
    ra_dialog_steps: int = 80
    marker_lock_px: int = 10
    ua_cluster_threshold: float = 2.0
    ug1_cluster_threshold: float = 0.3
    ug2_cluster_threshold: float = 2.0
    cal_measure_samples: int = 10
    cal_measure_interval_ms: int = 200
    # Tube Health config (config/health.json)
    health_ua_tolerance_v: float = 1.0
    health_ug1_tolerance_v: float = 0.2
    health_ug2_tolerance_v: float = 1.0
    health_ua_retries: int = 2
    health_ug1_retries: int = 2
    health_ug2_retries: int = 2
    # Same floors as the scan (see scan_*_settle_* above).
    health_ua_settle_per_volt_s: float = 0.0025
    health_ua_settle_base_s: float = 0.5
    health_ug1_settle_per_volt_s: float = 0.23
    health_ug1_settle_base_s: float = 0.7
    health_ug2_settle_per_volt_s: float = 0.005
    health_ug2_settle_base_s: float = 0.45
    health_delta_pct: int = 5
    health_delta_ua_min_v: float = 10.0
    health_delta_ua_max_v: float = 50.0
    health_delta_ug1_min_v: float = 0.5
    health_delta_ug1_max_v: float = 2.0
    health_delta_ug2_pct: int = 5
    health_delta_ug2_min_v: float = 5.0
    health_delta_ug2_max_v: float = 50.0
    health_ia_samples: int = 5
    health_ia_sample_delay_ms: int = 50
    health_emission_enabled_default: bool = True
    health_preheat_required_ratio: float = 0.95
    health_emission_uh_ratio: float = 0.8
    health_emission_stable_warmup_ratio: float = 0.50
    health_emission_stable_min_s: int = 35
    health_emission_stable_max_s: int = 120
    health_emission_stable_slope_threshold_ma_per_s: float = 0.01
    health_emission_stable_window_points: int = 5
    health_emission_sample_period_s: float = 2.0
    health_weight_ia: float = 0.35
    health_weight_s: float = 0.40
    health_weight_rh: float = 0.10
    health_weight_screen: float = 0.0
    health_weight_emission: float = 0.15
    health_renormalize_weights_if_metric_missing: bool = True
    health_verdict_strong_min: float = 90.0
    health_verdict_good_min: float = 75.0
    health_verdict_weak_min: float = 55.0
    health_emission_ratio_nominal: float = 0.90
    health_emission_ratio_good_min: float = 0.70
    health_emission_ratio_weak_min: float = 0.50
    # Emission-probe sensitivity: below this fraction of Ik_max the tube
    # stays space-charge limited even with a depleted cathode, so the
    # ratio stops discriminating and the result is flagged.
    health_emission_min_ik_ratio: float = 0.30
    # Deep-emission (Ia vs Uh sweep) — locates the space-charge knee.
    health_emission_mode_default: str = "single"
    health_emission_uh_sweep_steps: int = 5
    health_emission_uh_sweep_min_ratio: float = 0.70
    # Adaptive Miram descent: past the configured grid the sweep keeps
    # stepping down until the falling branch holds two points — but never
    # below this absolute floor. Below ~50% the cathode sits in deep
    # emission limitation (the thinned space-charge cloud stops shielding
    # it from ion bombardment) and Ia is too small to measure anyway.
    health_emission_uh_sweep_abs_min_ratio: float = 0.50
    health_emission_knee_drop_pct: float = 10.0
    health_emission_sweep_max_total_s: float = 600.0
    # Bias servo — drive Ia to the reference current before measuring S.
    health_bias_servo_enabled_default: bool = False
    health_bias_servo_tol_ma: float = 0.5
    # Absolute excursion ceiling. The WORKING limit is per-tube:
    # margin * |deficit| / lamp.s, capped by this value — 6 V covers a
    # 6L6-class tetrode at 50% wear, while a 12AX7 auto-limits to ~0.5 V.
    health_bias_servo_max_shift_v: float = 6.0
    health_bias_servo_shift_margin: float = 2.0
    # Walk step: overshoot is bounded by S*step (~6 mA on an EL84).
    # The servo must approach the reference gradually — commanding the
    # excursion limit in one move drives a steep tube into the Pa trip.
    health_bias_servo_step_v: float = 0.5
    health_bias_servo_max_iter: int = 12
    # Stop walking up once Pa exceeds this % of the protection trip
    # limit — the trip stays a backstop, never the expected stop.
    health_bias_servo_pa_ceiling_pct: float = 90.0
    # Bisection stops when the bracket is below what the hardware can
    # actually set (device Ug1 resolution + settle tolerance).
    health_bias_servo_ug1_floor_v: float = 0.1
    # OP-approach soft start (Ug1 ramp from safe lock to target with
    # Pa/Pg2 protection after each step).
    health_op_ug1_ramp_step_v: float = 1.0
    # The tube stands at its point before it is read: its own power warms it
    # on for some minutes (``lm19/health_hold.py``).
    health_op_hold_enabled_default: bool = True
    health_op_hold_s: float = 180.0
    # ... and is not kept there over so much of its ratings, %: what a tube
    # bears for the seconds of a reading it does not bear for minutes, its
    # screen least of all.
    health_op_hold_pa_pct: float = 120.0
    health_op_hold_pig2_pct: float = 110.0
    # A current that has gone by more than this while the tube was held is
    # marked: warming up it goes by some per cent, waking up after years on a
    # shelf or on a poor contact by far more.
    health_op_hold_drift_mark_pct: float = 10.0
    # A current that has gone by more than this from the first reading of the
    # point to the last is marked: the tube had not settled.
    health_drift_mark_pct: float = 3.0
    health_pa_safety_pct: float = 135.0
    # A plan whose point, at the current of the reference, stands at
    # this share of the anode rating or above is told before the
    # test: a tube that draws more than the reference runs above
    # the rating for the whole test.
    health_pa_plan_warn_pct: float = 90.0
    health_pig2_safety_pct: float = 120.0
    # Tube matching defaults
    health_matching_weight_ia: float = 0.5
    health_matching_weight_s: float = 0.5
    health_matching_weight_r: float = 0.0
    health_matching_max_delta: float = 0.0
    health_matching_group_size: int = 2
    health_matching_use: str = "latest"
    # which sections of a tube with two systems stand for it in a match
    # (lm19.tube_matching.SECTION_MODES)
    health_matching_anode: str = "both"
    health_matching_algorithm: str = "greedy"  # "greedy" | "optimal"
    # how groups of three and more are made (lm19.tube_matching.GROUP_RULES)
    health_matching_group_rule: str = "least_spread"
    # Matching protocol — what "matched" means for the buyer's amplifier
    # (lm19.tube_matching.MATCHING_PROTOCOLS): "strict" (servo and
    # fixed-bias runs never mix), "shared_bias" (one bias adjustment for
    # both tubes: plan-point Ia + δIq gate), "individual_bias" (per-tube
    # bias: S/R at reference current + adjustment-range gate).
    health_matching_protocol: str = "strict"
    # shared_bias gate: max predicted quiescent-current imbalance as a
    # percent of the pair's mean plan current (0 = off).
    health_matching_max_iq_imbalance_pct: float = 10.0
    # individual_bias gate: the amplifier's bias-adjustment authority as
    # a percent of the plan bias voltage (0 = off). Percent, not volts —
    # a fixed volt span would be huge for a −2 V high-mu triode and
    # negligible for a −60 V transmitting tube.
    health_matching_bias_adjust_range_pct: float = 30.0
    ia_dead_threshold: float = 0.30  # mA — dead-data detection threshold
    # Compare tab curve-matching algorithm (separate from Health).
    # ``optimal`` (min-sum) preserves legacy behaviour; user can
    # switch to ``greedy`` via the Compare-tab dropdown.
    compare_matching_algorithm: str = "optimal"
    # ... and its rule for groups of three and more
    compare_matching_group_rule: str = "least_spread"
    # PDF report export defaults (config/app.json). Dialog choices are
    # remembered per-session only — config files are read-only for the UI
    # (same pattern as health_matching_algorithm).
    report_language: str = ""  # "" = follow app locale; else a locales/*.json code
    report_sections: str = ""  # CSV of enabled section ids; "" = section defaults
    report_ask: bool = True    # show the report-options dialog before PDF export
    # draw the plots of a scan report for a black-and-white printer
    report_bw_print: bool = False
    # Defaults of the "View" window — how the 2D, Transfer and Curves
    # plots are drawn. They have a file of their own, config/view.json:
    # the one config file the program writes ("Save as defaults" of the
    # window; see save_view_settings). The window opens with them and
    # its reset returns to them; its own choices live a session. A value
    # outside its vocabulary or range is replaced by the default here,
    # with a WARNING (lm19.plot_look.view_defaults).
    view_line_width: float = DEFAULT_LINE_WIDTH
    view_overlay_style: int = 0     # 0 solid, 1 dashed, 2 dotted, 3 dash-dot
    view_markers: bool = False
    view_marker_size: int = SERIES_MARKER_SIZE
    view_marker_every: int = 1
    view_marker_hollow: bool = False
    view_labels: bool = True
    view_label_detail: str = LABEL_DETAIL_NUMBER    # number | unit | named
    view_label_levels: bool = True
    view_tube_palette: str = TUBE_PALETTE_STANDARD  # standard | color_blind | grey
    view_colormap: str = COLOR_MAPS[0]
    view_scale_cut: bool = False
    view_grid: str = GRID_NORMAL                    # off | light | normal | strong
    view_font_pt: int = PLOT_FONT_PT
    view_legend_corner: str = CORNER_TOP_LEFT       # top_left | top_right | bottom_left | bottom_right
    view_legend_names: bool = False
    # LTspice verification working directory: "" = system temp; else a
    # per-run verify_<timestamp> subdir is created under it (relative
    # paths resolve against the application folder, same rule as measurements_dir).
    ltspice_verify_dir: str = ""
    # LTspice executable override: "" = standard install path
    # (lm19/ltspice_raw.py:LTSPICE_EXE).
    ltspice_exe: str = ""
    debug_params: bool = False
    debug_params_file: str = "logs/params_debug.log"
    log_file: str = "logs/lm19.log"
    log_level: str = "INFO"
    log_file_level: str = "DEBUG"


def _warn_config(message: str) -> None:
    text = f"[config] {message}"
    print(text)
    LOGGER.warning(text)


def _read_config_file(path: Path, optional: bool) -> Tuple[Dict[str, Any], Optional[ConfigProblem]]:
    """The object of a config file and, where there is none, the problem.
    ``optional``: a file the program writes itself is not there until it is
    first written — its absence is none."""
    if not path.exists():
        return {}, None if optional else ConfigProblem(path)
    try:
        return read_record(path), None
    except RecordUnreadable as exc:
        return {}, ConfigProblem(path, why=str(exc))


def _load_json_or_empty(path: Path, label: str, required_keys: tuple[str, ...] = (),
                        optional: bool = False) -> Dict[str, Any]:
    """The object of a config file, empty where there is none; what is wrong
    with the file is logged."""
    data, problem = _read_config_file(path, optional)
    if problem is not None:
        _warn_config(f"Failed to parse {label} file: {path}. Error: {problem.why}. "
                     "Defaults will be used." if problem.why else
                     f"Missing {label} file: {path}. Defaults will be used.")
        return {}
    missing = [k for k in required_keys if k not in data]
    if missing:
        _warn_config(
            f"{label} file missing keys ({len(missing)}): {', '.join(missing)}. "
            "Defaults will be used for missing values."
        )
    return data


# ── the loader: defaults live ONLY in the dataclass ─────────────────
# Routing rule: field-name prefix → config file, JSON key = field name
# minus the prefix; everything else reads app.json under the field name.
# Pre-refactor pre-flight check: all 139 fields map 1:1 and no
# loader default diverged from its dataclass default. The full mapping
# is pinned in tests/test_app_config_split.py::TestGenericLoaderEquivalence.
_CONFIG_FILE_PREFIXES: tuple = (
    ("scan_", "scan"),
    ("srk_", "srk"),
    ("health_", "health"),
    (CONFIG_PREFIX, CONFIG_LABEL),
)


def _text(raw: object) -> str:
    if isinstance(raw, (dict, list)):
        raise ValueError(raw)
    return str(raw)


def _number(raw: object) -> float:
    """(A number in quotes is taken; "not a number" and infinity are none.)"""
    number = float(raw)     # type: ignore[arg-type]
    if isinstance(raw, bool) or not math.isfinite(number):
        raise ValueError(raw)
    return number


def _whole(raw: object) -> int:
    return int(_number(raw))


def _within(least: float, most: float, kind: Callable[[object], float] = _number) -> Callable[[object], float]:
    """The converter of a number that is cut to a range."""
    return lambda raw: max(least, min(most, kind(raw)))


def _bias_at_rest(raw: object) -> float:
    """The grid of a tester at rest: what is no bias is none, and one deeper
    than the tester gives is the deepest it has. Told -30 V, it stood at -24,
    and every stop ended with "the outputs are NOT reset"."""
    volts = _number(raw)
    if volts >= 0.0:
        raise ValueError(raw)
    return max(volts, -DEFAULT_LIMITS["ug1_max"])


def _flag(raw: object) -> bool:
    if raw not in (True, False):        # (1 and 0 are; the text "false" is true to Python)
        raise ValueError(raw)
    return bool(raw)


def _level_name(raw: object) -> str:
    """A level of the log by its name, in any case; another word is none."""
    name = _text(raw).upper()
    if name not in logging.getLevelNamesMapping():
        raise ValueError(raw)
    return name


def _one_of(*registries: Tuple[str, str]) -> Callable[[object], str]:
    """The converter of a setting that is a word of these registries, each
    by its module and its name; another word is none. The list of the window
    passes over a word it does not offer, and stood on its own default. (They
    are looked up when a file is read: numpy lives behind them.)"""
    def convert(raw: object) -> str:
        word = _text(raw)
        if not any(word in getattr(import_module(module), name) for module, name in registries):
            raise ValueError(raw)
        return word
    return convert


_MATCHING = "lm19.tube_matching"
# A value of a file as one of the field's kind; an exception where it is none.
_FIELD_CONVERTERS: Dict[str, Any] = {
    "str": _text, "float": _number, "int": _whole, "bool": _flag,
}
# The fields that take less than any value of their kind.
_FIELD_TRANSFORMS: Dict[str, Any] = {
    "ig2_hw_margin_pct": _within(10, 90, _whole),
    # at the top of its range the instrument trips: the share stays below
    "ia_hw_margin_pct": _within(10, 95, _whole),
    "ug1_after_stop": _bias_at_rest,
    # (an emergency stop waits for one read of the port, and beside a poll
    # without a pause nobody else is heard)
    "serial_timeout_s": _within(0.02, 1.0),
    "live_poll_ms": _within(50, 60_000, _whole),
    "log_level": _level_name,
    # (left empty, the file has the level of the console)
    "log_file_level": lambda v: v if v == "" else _level_name(v),
    "health_emission_mode_default": _one_of(("lm19.health", "EMISSION_MODES")),
    "health_matching_use": _one_of((_MATCHING, "MATCH_USES")),
    # (a file written before the modes were renamed says what it meant)
    "health_matching_anode": _one_of((_MATCHING, "SECTION_MODES"), (_MATCHING, "LEGACY_SECTION_MODES")),
    "health_matching_algorithm": _one_of((_MATCHING, "PAIR_ALGORITHMS")),
    "health_matching_group_rule": _one_of((_MATCHING, "GROUP_RULES")),
    "health_matching_protocol": _one_of((_MATCHING, "MATCHING_PROTOCOLS")),
    "compare_matching_algorithm": _one_of((_MATCHING, "PAIR_ALGORITHMS")),
    "compare_matching_group_rule": _one_of((_MATCHING, "GROUP_RULES")),
}


def config_file_and_key(field_name: str) -> tuple[str, str]:
    """Route an AppConfig field to its (config file label, JSON key)."""
    for prefix, label in _CONFIG_FILE_PREFIXES:
        if field_name.startswith(prefix):
            return label, field_name[len(prefix):]
    return "app", field_name


# The keys each file has to have: one without them is told of.
_REQUIRED_KEYS: Dict[str, Tuple[str, ...]] = {
    "app": (), "scan": SCAN_REQUIRED_KEYS, "srk": SRK_REQUIRED_KEYS,
    "health": HEALTH_REQUIRED_KEYS, CONFIG_LABEL: (),
}


def config_path(label: str) -> Path:
    return Path(__file__).resolve().parents[1] / "config" / f"{label}.json"


def reference_models_path() -> Path:
    """The file of the tube models of the reference (``lm19.tube_params``)."""
    return config_path("tube_params")


def _file_of(label: str) -> Tuple[Path, bool]:
    """The file under this label, and whether it is the one the program
    writes itself."""
    own = label == CONFIG_LABEL
    return (view_config_path() if own else config_path(label)), own


def _taken(field_: Field, raw: object) -> Tuple[Any, bool]:
    """What a field gets of a value of the file, and whether it is the value
    as it is written."""
    convert = (_FIELD_TRANSFORMS.get(field_.name)
               or _FIELD_CONVERTERS.get(field_.type))
    if convert is None:
        # Programming error: a new field with an unsupported
        # annotation must extend _FIELD_CONVERTERS consciously
        # (CI pin: test_converter_covers_all_field_types).
        raise TypeError(
            f"AppConfig.{field_.name}: unsupported field type {field_.type!r} "
            "for the generic loader — extend _FIELD_CONVERTERS")
    try:
        stands = convert(raw)
        return stands, isinstance(stands, (bool, str)) or stands == float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return field_.default, False


def setting(name: str, raw: object) -> Any:
    """What the configuration says of a setting the file has ``raw`` of: for
    what is wanted before it is loaded."""
    (field_,) = (one for one in fields(AppConfig) if one.name == name)
    return field_.default if raw is None else _taken(field_, raw)[0]


def _values_in_force(
    data: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[ConfigProblem]]:
    """The fields the files have a value for, and which of the values are not
    in force as they are written: one of another kind gives its place to the
    default, one that is cut to the range or to a whole number is cut."""
    values: Dict[str, Any] = {}
    problems: List[ConfigProblem] = []
    for f in fields(AppConfig):
        label, key = config_file_and_key(f.name)
        raw = data[label].get(key)
        if raw is None:
            continue  # dataclass default applies — the single source
        stands, as_written = _taken(f, raw)
        values[f.name] = stands
        if not as_written:
            problems.append(ConfigProblem(_file_of(label)[0], key=key, asked=raw, stands=stands))
    return values, problems


def load_app_config() -> AppConfig:
    data: Dict[str, Dict[str, Any]] = {}
    for label, required in _REQUIRED_KEYS.items():
        path, own = _file_of(label)
        data[label] = _load_json_or_empty(path, label, required, optional=own)
    values, problems = _values_in_force(data)
    for problem in problems:
        _warn_config(str(problem))
    return AppConfig(**values)


def config_problems(locales: Collection[str]) -> List[ConfigProblem]:
    """What of the config files is not in force, for the window to say: the
    files that cannot be read, then the values that are not taken as they are
    written. ``locales`` — the languages there are."""
    data: Dict[str, Dict[str, Any]] = {}
    files: List[Optional[ConfigProblem]] = []
    for label in _REQUIRED_KEYS:
        path, own = _file_of(label)
        data[label], problem = _read_config_file(path, optional=own)
        files.append(problem)
    files.append(_read_config_file(calibration_path(), optional=True)[1])
    files.append(_read_config_file(reference_models_path(), optional=False)[1])
    values = _values_in_force(data)[1]
    app_json, app = config_path("app"), data["app"]
    values += [ConfigProblem(app_json, key=key, asked=app[key], stands=default)
               for key, default in DATA_DIRS.items()
               if app.get(key) is not None and not isinstance(app[key], str)]
    locale = app.get("locale")
    if isinstance(locale, str) and locale.casefold() not in {name.casefold() for name in locales}:
        values.append(ConfigProblem(app_json, key="locale", asked=locale,
                                    stands=AppConfig().locale))
    return [problem for problem in files if problem is not None] + [
        *read_device_limits()[1], *values]


def view_config_path() -> Path:
    """The file of the defaults of the "View" window."""
    return config_path(CONFIG_LABEL)


# the key of config/view.json that lists the favourite tubes of the
# reference; no field of AppConfig: nothing but the reference reads it
FAVOURITE_TUBES_KEY = "favourite_tubes"


def load_favourite_tubes() -> List[str]:
    """The tubes that have a star in the reference, in the order given.
    A file that is not there yet has none; a list of another shape is
    reported and read as none."""
    data = _load_json_or_empty(view_config_path(), CONFIG_LABEL, optional=True)
    stored = data.get(FAVOURITE_TUBES_KEY, [])
    if not isinstance(stored, list) or not all(isinstance(x, str) for x in stored):
        _warn_config(f"{view_config_path()}: '{FAVOURITE_TUBES_KEY}' is not a "
                     "list of tube names; no favourites are shown.")
        return []
    return list(dict.fromkeys(stored))


def save_favourite_tubes(tubes: Iterable[str]) -> Path:
    """Write the favourite tubes into ``config/view.json``, next to the
    settings of the "View" window; raises as :func:`save_view_settings`."""
    return _update_view_file({FAVOURITE_TUBES_KEY: list(dict.fromkeys(tubes))})


def save_view_settings(values: Dict[str, Any]) -> Path:
    """Write the ``view_*`` fields of :class:`AppConfig` given into
    ``config/view.json`` and return its path. Keys of the file that are
    not given stay as they are; the file is made when it is not there.
    No other config file is written by the program.

    ``ValueError`` — a name that is no field of that file (a programming
    error), or a file that cannot be read as a JSON object (it is not
    overwritten). ``OSError`` — the file could not be written."""
    known = {f.name for f in fields(AppConfig)}
    keys: Dict[str, Any] = {}
    for name, value in values.items():
        label, key = (config_file_and_key(name) if name in known
                      else ("", name))
        if label != CONFIG_LABEL:
            raise ValueError(
                f"{name!r} is not a field of config/{CONFIG_LABEL}.json")
        keys[key] = value
    return _update_view_file(keys)


def _update_view_file(keys: Dict[str, Any]) -> Path:
    """Set these keys of ``config/view.json``; the others stay."""
    path = view_config_path()
    try:
        data = read_record(path) if path.exists() else {}
    except RecordUnreadable as exc:
        raise ValueError(f"{path}: {exc}") from exc
    data.update(keys)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, data)
    return path


def calibration_path() -> Path:
    return config_path("calibration")


def load_calibration() -> CalibrationData:
    return CalibrationData.load(calibration_path())
