"""What a Health test reads of the configuration of the program."""

from __future__ import annotations

from typing import Protocol

from .constants import EPS

# The share of the heater the scale of the emission ratio is made for: what of it
# is normal, weakened or exhausted, and the ratio a new tube is taken to have
# (``health_emission_ratio_*``); and how far beside that share it stands. At half
# its heater a new EL84 gives half its current: by this scale its cathode was
# exhausted, and its index 80 for 89.
EMISSION_SCALE_HEATER = 0.80
EMISSION_SCALE_WITHIN = 0.03


def emission_is_rated_at(heater: float) -> bool:
    """Whether an emission ratio told at this share of the heater has a place on
    the scale. Elsewhere it is a figure, and no word of the cathode."""
    return abs(heater - EMISSION_SCALE_HEATER) <= EMISSION_SCALE_WITHIN + EPS


class HealthConfig(Protocol):
    """The settings of the config a Health test goes by.

    Structural typing: tests pass lightweight stand-ins.
    ``tests/test_conventions_guards.py`` keeps this in step both ways (every
    ``cfg.<attr>`` of the modules of the test ⊆ Protocol ⊆ AppConfig): a
    slip in the name of a setting is found there. What is read by
    ``getattr(cfg, ..., default)`` may be missing, and stays out.
    """

    health_delta_pct: int
    health_delta_ua_min_v: float
    health_delta_ua_max_v: float
    health_delta_ug1_min_v: float
    health_delta_ug1_max_v: float
    health_delta_ug2_pct: int
    health_delta_ug2_min_v: float
    health_delta_ug2_max_v: float
    health_bias_servo_max_iter: int
    health_bias_servo_max_shift_v: float
    health_bias_servo_pa_ceiling_pct: float
    health_bias_servo_shift_margin: float
    health_bias_servo_step_v: float
    health_bias_servo_tol_ma: float
    health_bias_servo_ug1_floor_v: float
    health_op_hold_enabled_default: bool
    health_op_hold_s: float
    health_op_hold_pa_pct: float
    health_op_hold_pig2_pct: float
    health_op_hold_drift_mark_pct: float
    health_drift_mark_pct: float
    health_emission_enabled_default: bool
    health_emission_knee_drop_pct: float
    health_emission_min_ik_ratio: float
    health_emission_mode_default: str
    health_emission_ratio_good_min: float
    health_emission_ratio_nominal: float
    health_emission_ratio_weak_min: float
    health_emission_sweep_max_total_s: float
    health_emission_uh_sweep_abs_min_ratio: float
    health_emission_uh_sweep_min_ratio: float
    health_emission_uh_sweep_steps: int
    health_emission_sample_period_s: float
    health_emission_stable_max_s: int
    health_emission_stable_min_s: int
    health_emission_stable_slope_threshold_ma_per_s: float
    health_emission_stable_warmup_ratio: float
    health_emission_stable_window_points: int
    health_emission_uh_ratio: float
    health_ia_samples: int
    health_op_ug1_ramp_step_v: float
    health_pa_safety_pct: float
    health_pig2_safety_pct: float
    health_renormalize_weights_if_metric_missing: bool
    health_ua_retries: int
    health_ua_settle_base_s: float
    health_ua_settle_per_volt_s: float
    health_ua_tolerance_v: float
    health_ug1_retries: int
    health_ug1_settle_base_s: float
    health_ug1_settle_per_volt_s: float
    health_ug1_tolerance_v: float
    health_ug2_retries: int
    health_ug2_settle_base_s: float
    health_ug2_settle_per_volt_s: float
    health_ug2_tolerance_v: float
    health_verdict_good_min: float
    health_verdict_strong_min: float
    health_verdict_weak_min: float
    health_weight_emission: float
    health_weight_ia: float
    health_weight_rh: float
    health_weight_s: float
    health_weight_screen: float
    ug1_after_stop: float
