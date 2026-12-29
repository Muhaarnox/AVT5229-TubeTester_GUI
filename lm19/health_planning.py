"""Pure planning logic for health-test step preview.

Qt-free function that builds the list consumed by
``HealthTab._refresh_planned_info`` to populate the planned-steps
preview table — ``ua/ug1/ug2/uh/ih`` per step plus a localized
``step``/``details`` label. Lives outside the widget so it can be
unit-tested directly and reused for CLI/batch processing.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from i18n_setup import t

from lm19.calibration import CHANNEL_UA, CHANNEL_UG1, CHANNEL_UG2, SET_LIMITS
from lm19.config import LampConfig
from lm19.constants import EPS_COARSE, PERCENT
from lm19.health_config import HealthConfig
from lm19.health_events import (
    STEP_EMISSION_100, STEP_EMISSION_80, STEP_OP, STEP_OP_END, STEP_R, STEP_S, STEP_SG2,
)
from lm19.health_targets import (
    CENTER_SHIFTED,
    EMISSION_MODE_SWEEP,
    _emission_ratio_grid,
    _parse_health_targets,
    emission_floor,
    emission_mode_of,
    steps_of_a_plan,
)
from lm19.label_formats import format_label

# ── module local constants ──
# Where a step of two stands about the operating point.
BELOW, ABOVE = "-", "+"


def s_step_names(count: int, below_alone: bool) -> List[str]:
    """What the steps of S are called, in the order they are taken. Two of them
    are its two sides; more are numbered along the whole of the sweep, in which
    the operating point stands in the middle - unless all are to one side."""
    if below_alone:
        return [f"S{turn}" for turn in range(1, count + 1)]
    if count == 2:
        return [f"S{BELOW}", f"S{ABOVE}"]
    return [f"S{turn}" for turn in range(1, count + 2) if turn != count // 2 + 1]


def r_step_name(side: str) -> str:
    return f"R{side}"


def sg2_step_name(side: str) -> str:
    return f"Sg2{side}"


def emission_step_name(pct: float) -> str:
    """A step of the emission test, by the share of the heater it is made on."""
    return t("health.step_emission_at", pct=f"{pct:.0f}")


def beyond_the_tester(steps: Sequence[Dict]) -> Dict[str, float]:
    """The voltages of a plan the tester does not give: by the output, the one
    of all the steps that is furthest out of its range. Set all the same, the
    output stops at its end, and the test fails once the tube is warm."""
    found: Dict[str, float] = {}
    for output in (CHANNEL_UA, CHANNEL_UG1, CHANNEL_UG2):
        low, high = SET_LIMITS[output]
        worst = max((float(step[output]) for step in steps if step.get(output) is not None),
                    key=lambda volts: max(low - volts, volts - high), default=low)
        if not low - EPS_COARSE <= worst <= high + EPS_COARSE:
            found[output] = worst
    return found


def compute_planned_steps(
    *,
    plan: Dict,
    lamp: LampConfig,
    emission_enabled: bool,
    uh_ratio_default: float,
    cfg: HealthConfig,
) -> List[Dict]:
    """Build the list of measurement steps planned for a health test.

    Pure function: no Qt dependencies, no I/O. The returned list is the
    UI's preview of what ``run_health_test`` will execute given the
    user-configured ``plan`` dict.

    Args:
        plan: the plan as the Health tab collects it from its fields — a
            dict with ``op`` (Ua/Ug1/Ug2 targets), ``srk`` (deltas,
            points, repeats), ``emission`` (uh_ratio), ``ug2_track_ua``
            (bool), ``ug2_offset`` (float).
        lamp: ``LampConfig`` for the tube under test. Used for fallback
            target voltages and heater values (``uh``/``ih``).
        emission_enabled: True when emission test is requested. Adds two
            extra steps (Ia at 100% Uh, then at ``uh_ratio_default`` Uh) - or,
            of a sweep, every level of its grid; how far below that it goes on
            to find the knee, the tube says.
        uh_ratio_default: Default ratio for emission Uh reduction
            (typically 0.8). Overridden by ``plan['emission']['uh_ratio']``
            when present.
        cfg: the config the steps a plan does not name come from — by
            the rule the test takes them by (``health_targets.srk_steps``).

    Returns:
        List of step dicts. Each step has keys:
          - ``step``: localized label ("OP", "S-", "S+", "R-", "R+",
            "Sg2-", "Sg2+", "Em100%", "Em80%")
          - ``of``: which step of the test it is (``STEP_*``), whatever the
            language calls it
          - ``ua``, ``ug1``, ``ug2``: target voltages (V)
          - ``uh``: heater voltage (V) or ``None`` (current-driven heater)
          - ``ih``: heater current (A) or ``None`` (voltage-driven heater)
          - ``details``: localized human-readable description
    """
    targets = _parse_health_targets(plan, lamp, cfg)
    ua0, ug1_0 = targets.target_ua, targets.target_ug1
    planned: List[Dict] = []

    def add(name: str, of: str, details: str, *, ua: float = ua0, ug1: float = ug1_0,
            ug2: Optional[float] = None, heater: float = 1.0) -> None:
        planned.append({
            "step": name, "of": of,
            "ua": ua, "ug1": ug1, "ug2": targets.screen_at(ua) if ug2 is None else ug2,
            "uh": (lamp.uh * heater) if lamp.uh > 0 else None,
            "ih": (lamp.ih * heater) if lamp.uh <= 0 and lamp.ih > 0 else None,
            "details": details})

    def suffix_of(method: str) -> str:
        """Around another point than that of the plan: the steps would not fit
        within the limit of the card, or of the tester, there."""
        return t("health.step_shifted_suffix") if method == CENTER_SHIFTED else ""

    add(t("health.step_op"), STEP_OP, t("health.step_op_held_details", seconds=f"{targets.hold_s:g}")
        if targets.hold_s > 0 else t("health.step_op_details"))

    # ── S sweep (Gm) ──
    # The biases the test itself goes through (two, S-/S+, when only 3 Ug1
    # points are planned; an evenly-spaced sweep skipping the centre point,
    # which equals OP; all below the point where there is no room above it).
    steps = steps_of_a_plan(plan, lamp, cfg)
    two_sides = len(steps.biases) == 2 and not steps.s_from_below
    for name, ug1 in zip(s_step_names(len(steps.biases), steps.s_from_below), steps.biases):
        if not two_sides:
            details = t("health.step_gm_sweep_details", ug1=format_label("ug1_value", ug1))
        else:
            details = t("health.step_gm_minus_details") if ug1 < ug1_0 else t("health.step_gm_plus_details")
        add(name, STEP_S, details, ug1=ug1)

    # ── R sweep (plate resistance) ──
    suffix = suffix_of(steps.r_method)
    add(r_step_name(BELOW), STEP_R, t("health.step_r_minus_details", suffix=suffix), ua=steps.r_center - steps.delta_ua)
    add(r_step_name(ABOVE), STEP_R, t("health.step_r_plus_details", suffix=suffix), ua=steps.r_center + steps.delta_ua)

    # ── Sg2 sweep (pentode-only, independent Ug2) ──
    if targets.has_own_screen:
        suffix = suffix_of(steps.sg2_method)
        add(sg2_step_name(BELOW), STEP_SG2, t("health.step_sg2_minus_details", suffix=suffix),
            ug2=steps.sg2_center - steps.delta_ug2)
        add(sg2_step_name(ABOVE), STEP_SG2, t("health.step_sg2_plus_details", suffix=suffix),
            ug2=steps.sg2_center + steps.delta_ug2)

    # ── Emission test (optional) ──
    if emission_enabled:
        add(emission_step_name(PERCENT), STEP_EMISSION_100, t("health.step_emission_100_details"))
        uh_ratio = float(targets.emission_plan.get("uh_ratio", uh_ratio_default))
        sweep = emission_mode_of(targets, cfg) == EMISSION_MODE_SWEEP
        ratios = [r for r in _emission_ratio_grid(cfg, uh_ratio) if r < 1.0] if sweep else [uh_ratio]
        for ratio in ratios:
            details = (t("health.step_emission_80_details", ratio=f"{ratio * PERCENT:.0f}")
                       if abs(ratio - uh_ratio) <= EPS_COARSE else t("health.step_emission_sweep_details"))
            if sweep and ratio == ratios[-1]:
                details = t("health.step_emission_deeper", floor=f"{emission_floor(cfg) * PERCENT:.0f}")
            add(emission_step_name(ratio * PERCENT), STEP_EMISSION_80, details, heater=ratio)
    else:
        # (the emission begins with that reading)
        add(t("health.step_op_end"), STEP_OP_END, t("health.step_op_end_details"))

    return planned
