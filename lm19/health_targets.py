"""What a Health test is set to do: its plan, worked out for the tube.

The operating point and the connection of the tube in it; the steps around
the point that S, R and the slope of the screen are measured by; the levels of
the heater its emission sweep goes through; where the plan stands against the
point of its reference, and the power it runs the tube at. The window shows
all of it before a test (``health_planning`` as a list of steps) and the test
goes by it, so there is one answer to each. No tester here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Collection, Dict, List, Optional, Tuple

from .analysis import S_OVER_IA_POWER, current_after, slope_share
from .config import DEFAULT_LIMITS, LampConfig
from .constants import (
    EPS,
    EPS_COARSE,
    MW_PER_W,
    PERCENT,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from .health_config import HealthConfig
from .health_hold import HOLD_PA_PCT_KEY, HOLD_S_KEY
from .health_refs import REFERENCE_POINT_KEYS, reference_connection, reference_point
from .protocol import (
    DELTA_UA_MAX_V,
    DELTA_UA_MIN_V,
    DELTA_UG1_MAX_V,
    DELTA_UG1_MIN_V,
    DELTA_UG2_MAX_V,
    DELTA_UG2_MIN_V,
    UA_RESOLUTION_V,
    UG1_RESOLUTION_V,
    UG2_RESOLUTION_V,
)
from .scan.exceptions import PROTECTION_OF_THE_ANODE, PROTECTION_OF_THE_SCREEN
from .scan.transition import screen_behind

# ── emission mode vocabulary ─────────────────────────────────────────
# "single" probes the Ia(Uh) curve at one reduced heater point; "sweep"
# walks it and locates the knee where emission stops being space-charge
# limited. The knee voltage is what migrates upward as the cathode's
# emitting material is consumed, so it is the wear signal proper.
EMISSION_MODE_SINGLE = "single"
EMISSION_MODE_SWEEP = "sweep"
EMISSION_MODES = frozenset({EMISSION_MODE_SINGLE, EMISSION_MODE_SWEEP})

# Around what the anode and the screen slopes of a test are read: the point
# of the plan or, where its steps would pass a limit of the tester, a point
# moved off it.
CENTER_OF_THE_PLAN = "central"
CENTER_SHIFTED = "shifted_op"
CENTERS = frozenset({CENTER_OF_THE_PLAN, CENTER_SHIFTED})

# ── module local constants ──
# How many points S and R are measured by, two of them those of R, where the
# plan does not say.
_POINTS_OF_SRK = 5
# The widest step S is taken by below the point alone, V (it goes down by two
# of them): a longer stretch runs into the cut-off of a tube of a high µ, and
# a parabola does not follow it there. With less room than this above the
# point a step to both sides is not worth taking.
_S_STEP_BELOW_V = 0.5
# How many times less a screen tells on the current than the grid does, of a
# tube whose card does not say: the least of the pentodes here.
_LEAST_MU_OF_A_SCREEN = 8.0
# Halvings of the interval a step is looked for in.
_HALVINGS_OF_A_STEP = 20
# The shares of the whole heater a sweep may be set to end at.
_LEAST_HEATER, _MOST_LOWERED_HEATER = 0.05, 0.99
# One step of a setpoint is not another operating point.
_POINT_STEP_V: Dict[str, float] = {
    "ua": UA_RESOLUTION_V, "ug1": UG1_RESOLUTION_V, "ug2": UG2_RESOLUTION_V}
# The current at the point of a reference is told by a test at another one while
# it is no more than so many times another there: further off the tube is in
# another region of its curves.
_FURTHEST_CARRIED = 2.0
# A reading of the anode power within this share above the rating is
# the rating read with the error of the instrument, not a tube run over it.
PA_OVER_RATING_TOLERANCE = 0.02


# ── The plan of a test ───────────────────────────────────────────────

@dataclass(frozen=True)
class HealthTargets:
    """A plan worked out for its tube: the parts of it as they came, and the
    voltages it comes to."""

    lamp: LampConfig
    op_plan: Dict
    srk_plan: Dict
    emission_plan: Dict
    an: int
    # the screen follows the anode, *ug2_offset* volts off it: a pentode
    # tested in triode connection
    ug2_track_ua: bool
    ug2_offset: float
    target_ua: float
    # where the test measures: the bias of the plan or, once a bias servo
    # has moved the tube, the one it brought it to
    target_ug1: float
    target_ug2: float
    bias_servo_enabled: bool = False
    # how long the tube stands at its point before it is read, s; 0 - it does not
    hold_s: float = 0.0
    # ... and up to what share of its anode rating it is kept there, %
    hold_pa_pct: float = PERCENT

    @property
    def has_own_screen(self) -> bool:
        """A pentode with its screen on a supply of its own."""
        return not self.lamp.is_triode and not self.ug2_track_ua

    @property
    def ug2_mode(self) -> str:
        """The connection of the tube, in the words of a scan. One answer for
        the conditions a record keeps and for whoever asks of a plan: a
        matching pool keyed on it empties silently when the two drift apart."""
        if self.lamp.is_triode:
            return TOPOLOGY_TRIODE
        return TOPOLOGY_TRIODE_CONNECTED if self.ug2_track_ua else TOPOLOGY_PENTODE

    @property
    def plan_ug1(self) -> float:
        """The bias the plan names, wherever a servo went from it."""
        return float(self.op_plan.get("ug1", self.lamp.ug1))

    @property
    def uh(self) -> float:
        """The whole heater of the plan, V; 0 of a tube heated by its current."""
        return float(self.op_plan.get("uh", self.lamp.uh))

    @property
    def ih(self) -> float:
        """The same, A."""
        return float(self.op_plan.get("ih", self.lamp.ih))

    def screen_at(self, ua: float) -> float:
        """Where the screen stands with the anode at *ua*: one that follows
        it, that far off it."""
        return screen_behind(ua, self.ug2_offset) if self.ug2_track_ua else self.target_ug2


def _parse_health_targets(measurement_plan: Optional[Dict], lamp: LampConfig,
                          cfg: Optional[HealthConfig] = None) -> HealthTargets:
    """A plan worked out: what it does not name is that of the card."""
    plan = measurement_plan or {}

    def part(said: object) -> Dict:
        return said if isinstance(said, dict) else {}

    op_plan = part(plan.get("op"))
    ug2_track_ua = bool(plan.get("ug2_track_ua", False)) and not lamp.is_triode
    has_own_screen = not lamp.is_triode and not ug2_track_ua
    # A plan that says nothing about the servo falls back to the config,
    # exactly like the emission mode does — otherwise a programmatic
    # caller silently ignores health_bias_servo_enabled_default.
    servo_default = bool(getattr(cfg, "health_bias_servo_enabled_default", False)) if cfg else False
    # ... and so does one that says nothing of the hold.
    hold_default = cfg.health_op_hold_s if cfg and cfg.health_op_hold_enabled_default else 0.0
    targets = HealthTargets(
        lamp=lamp, op_plan=op_plan, srk_plan=part(plan.get("srk")), emission_plan=part(plan.get("emission")),
        an=int(plan.get("an", 1)), ug2_track_ua=ug2_track_ua, ug2_offset=float(plan.get("ug2_offset", 0.0)),
        target_ua=float(op_plan.get("ua", lamp.ua)), target_ug1=float(op_plan.get("ug1", lamp.ug1)),
        target_ug2=float(op_plan.get("ug2", lamp.ug2)) if has_own_screen else 0.0,
        bias_servo_enabled=bool(part(plan.get("bias_servo")).get("enabled", servo_default)),
        hold_s=max(0.0, float(op_plan.get(HOLD_S_KEY, hold_default))),
        hold_pa_pct=float(op_plan.get(HOLD_PA_PCT_KEY, cfg.health_op_hold_pa_pct if cfg else PERCENT)),
    )
    # (one that follows the anode stands where that one puts it, whatever the
    # plan says of it)
    return replace(targets, target_ug2=targets.screen_at(targets.target_ua))


def plan_mode(measurement_plan: Optional[Dict], lamp: LampConfig) -> str:
    """The connection a test of ``measurement_plan`` is taken in — the
    same answer a run of that plan records with its conditions."""
    return _parse_health_targets(measurement_plan, lamp).ug2_mode


def plan_screen_offset(measurement_plan: Optional[Dict],
                       lamp: LampConfig) -> Optional[float]:
    """Where the screen of a test of ``measurement_plan`` stands from the
    anode (V, screen minus anode) when it follows the anode; ``None``
    when the screen has its own supply or the tube has none."""
    targets = _parse_health_targets(measurement_plan, lamp)
    return targets.ug2_offset if targets.ug2_track_ua else None


# ── The steps around the point ───────────────────────────────────────

def _clamp_delta(raw_delta: float, min_v: float, max_v: float,
                 resolution: float) -> float:
    """Clamp a delta value to [min_v, max_v], rounded to resolution."""
    clamped = max(min_v, min(max_v, raw_delta))
    return round(clamped / resolution) * resolution


def clamp_delta_ua(raw_delta: float,
                   min_v: float = DELTA_UA_MIN_V,
                   max_v: float = DELTA_UA_MAX_V,
                   resolution: float = UA_RESOLUTION_V) -> float:
    return _clamp_delta(raw_delta, min_v, max_v, resolution)


def clamp_delta_ug1(raw_delta: float,
                    min_v: float = DELTA_UG1_MIN_V,
                    max_v: float = DELTA_UG1_MAX_V,
                    resolution: float = UG1_RESOLUTION_V) -> float:
    return _clamp_delta(raw_delta, min_v, max_v, resolution)


def clamp_delta_ug2(raw_delta: float,
                    min_v: float = DELTA_UG2_MIN_V,
                    max_v: float = DELTA_UG2_MAX_V,
                    resolution: float = UG2_RESOLUTION_V) -> float:
    return _clamp_delta(raw_delta, min_v, max_v, resolution)


def default_deltas(cfg: HealthConfig, ua: float, ug1: float,
                   ug2: float) -> Tuple[float, float, float]:
    """``(δUa, δUg1, δUg2)`` a Health test steps around its operating
    point when the plan names none — ONE rule for the plan the window
    fills in, the test itself and the preview of its steps: a share of
    the voltage of each electrode (``health_delta_pct`` of the anode and
    the grid, ``health_delta_ug2_pct`` of the screen), held within the
    limits of the config and set on the step of its supply. A screen at
    no voltage (a triode) takes the smallest step. Each had its own
    default — the share of the config, a constant share, fixed volts —
    and a plan without steps was tested with other steps than its
    preview showed."""
    share = cfg.health_delta_pct / PERCENT
    return (
        clamp_delta_ua(ua * share, cfg.health_delta_ua_min_v,
                       cfg.health_delta_ua_max_v),
        clamp_delta_ug1(abs(ug1) * share, cfg.health_delta_ug1_min_v,
                        cfg.health_delta_ug1_max_v),
        clamp_delta_ug2(max(ug2, 0.0) * cfg.health_delta_ug2_pct / PERCENT,
                        cfg.health_delta_ug2_min_v,
                        cfg.health_delta_ug2_max_v),
    )


def _compute_shifted_center(
    target: float, delta: float, limit: float,
) -> Tuple[float, str]:
    """Return (center, method) ensuring center ± delta fits within [0, limit].

    The method is one of ``CENTERS``.
    """
    if target + delta <= limit and target - delta >= 0:
        return target, CENTER_OF_THE_PLAN
    center = min(target, limit - delta)
    center = max(center, delta)
    return round(center), CENTER_SHIFTED


def compute_shifted_r_center(
    target_ua: float, delta_ua: float,
    ua_max: float = DEFAULT_LIMITS["ua_max"],
) -> Tuple[float, str]:
    """Return (r_phase_center, method) for the R-phase Ua sweep."""
    return _compute_shifted_center(target_ua, delta_ua, ua_max)


def r_step_top(lamp: LampConfig, target_ua: float, screen_above: float = 0.0) -> float:
    """The most the anode goes to in the R step: what the card allows it. A
    tube may be specified at just that, and a step to either side took 262 V
    to one of 250. A plan that goes above the card itself was let through by
    whoever set it, and has the range of the tester. With a screen that
    follows the anode, *screen_above* it, the screen has to get there too:
    at 40 V above it stood at the 300 V of its supply for the upper step alone,
    and R came out a tenth too high."""
    top = lamp.ua_reach if target_ua <= lamp.ua_reach else DEFAULT_LIMITS["ua_max"]
    return min(top, DEFAULT_LIMITS["ug2_max"] - max(screen_above, 0.0))


def compute_shifted_sg2_center(
    target_ug2: float, delta_ug2: float,
    ug2_max: float = DEFAULT_LIMITS["ug2_max"],
) -> Tuple[float, str]:
    """Return (sg2_phase_center, method) for the Sg2-phase Ug2 sweep."""
    return _compute_shifted_center(target_ug2, delta_ug2, ug2_max)


def _grid_top_for_s(cfg: HealthConfig, targets: HealthTargets) -> float:
    """The bias nearest to zero with room above it for the steps of S
    (``_build_ug1_sweep``), by the plan of a test."""
    own = default_deltas(cfg, targets.target_ua, targets.target_ug1, targets.target_ug2)[1]
    return -(float(targets.srk_plan.get("delta_ug1", own)) + UG1_RESOLUTION_V)


def step_of_s(target_ug1: float, delta_ug1: float) -> Tuple[float, bool]:
    """The step S is measured by at this bias, V, and whether below the point
    alone. At zero the grid begins to conduct: a step of the plan with no room
    for it above the point is cut to what there is, to both sides alike. Where
    that is next to nothing the steps go below the point, and S is still that
    of the point itself (``slope_at_the_first``): the data sheet of a triode
    may put it at no bias at all."""
    if target_ug1 + delta_ug1 < 0.0:
        return delta_ug1, False
    room = -target_ug1 - UG1_RESOLUTION_V
    if room >= _S_STEP_BELOW_V:
        return room, False
    return min(delta_ug1, _S_STEP_BELOW_V), True


def _ug1_steps_of_s(target_ug1: float, delta_ug1: float, n_ug1: int) -> List[float]:
    """The biases S is measured at beside that of the operating point: around
    it or, with no room above, as many over as wide a stretch below it."""
    if target_ug1 > 0.0:
        raise ValueError(f"The grid of the plan stands above zero: {target_ug1} V")
    step, below = step_of_s(target_ug1, delta_ug1)
    if not below:
        return _build_ug1_sweep(target_ug1, step, n_ug1)
    steps = max(2, n_ug1 - 1)
    return [round(target_ug1 - 2.0 * step * i / steps, 4) for i in range(1, steps + 1)]


def _build_ug1_sweep(target_ug1: float, delta_ug1: float, n_ug1: int) -> List[float]:
    # Defense-in-depth (``_ug1_steps_of_s`` comes here with room above alone): a
    # sweep top at/above 0 V is the onset of grid conduction → grid current +
    # garbage S-measurement. Fail loud rather than silently produce such a sweep
    # (failure-visibility).
    if target_ug1 + delta_ug1 >= 0.0:
        raise ValueError(
            f"Ug1 sweep reaches/crosses zero: target_ug1={target_ug1} + "
            f"delta_ug1={delta_ug1} >= 0 (positive grid)")
    if n_ug1 <= 3:
        return [target_ug1 - delta_ug1, target_ug1 + delta_ug1]
    step_v = 2.0 * delta_ug1 / (n_ug1 - 1)
    result = []
    for i in range(n_ug1):
        v = target_ug1 - delta_ug1 + i * step_v
        if abs(v - target_ug1) > EPS_COARSE:
            result.append(round(v, 4))
    return result


# ── How wide the steps may be ────────────────────────────────────────

def powers_at_w(lamp: LampConfig, pa_pct: float, pig2_pct: float) -> Dict[str, float]:
    """So many per cent of the ratings of the card, W, by whose power it is
    (``PROTECTION_KINDS``). 0 - the card gives no rating, and nothing is
    watched."""
    return {
        PROTECTION_OF_THE_ANODE: float(lamp.pa_max or 0.0) * float(pa_pct) / PERCENT,
        PROTECTION_OF_THE_SCREEN: float(lamp.pig2_max or 0.0) * float(pig2_pct) / PERCENT}


def trips_at_w(lamp: LampConfig, cfg: HealthConfig) -> Dict[str, float]:
    """The power of the anode and of the screen a test is ended over: what the
    config lets over their ratings (120 - a trip at 120 % of the datasheet
    maximum)."""
    return powers_at_w(lamp, cfg.health_pa_safety_pct, cfg.health_pig2_safety_pct)


@dataclass(frozen=True)
class _AtThePoint:
    """What a tube draws at the point of a plan, mA, and how fast that grows
    with each of its voltages, mA/V."""

    targets: HealthTargets
    ia: float
    ig2: float
    per_volt: Dict[str, float]

    def powers_w(self, output: str, step_v: float) -> Dict[str, float]:
        """Its powers with one of the outputs so many volts above the point."""
        above = {output: step_v}
        ua = self.targets.target_ua + above.get("ua", 0.0)
        ug2 = self.targets.screen_at(ua) + above.get("ug2", 0.0)
        ia = self.ia + self.per_volt[output] * step_v
        return {PROTECTION_OF_THE_ANODE: ua * ia / MW_PER_W,
                PROTECTION_OF_THE_SCREEN: ug2 * self.ig2 * ia / self.ia / MW_PER_W}


def _at_the_point(targets: HealthTargets, read: Optional[Dict]) -> Optional[_AtThePoint]:
    """... by the reading of the point (*read*) or, before a test, by the card
    brought to the plan. None - the card says nothing of the tube in this
    connection."""
    card = targets.lamp.nominal_for(targets.ug2_mode)
    if card is None or card.ia <= 0.0 or card.s <= 0.0:
        return None
    r = card.r or (card.k / card.s if targets.lamp.is_triode else 0.0)
    per_volt = {"ug1": card.s, "ua": 1.0 / r if r > 0.0 else 0.0,
                "ug2": card.s / (card.k or _LEAST_MU_OF_A_SCREEN) if targets.has_own_screen else 0.0}
    if read is not None:
        ia, ig2 = float(read["ia"]), float(read.get("ig2") or 0.0)
    else:
        # (a servo leads the tube to the current of the reference, wherever its
        # grid comes to stand for that)
        ia = card.ia if targets.bias_servo_enabled else card.ia + (
            per_volt["ug1"] * (targets.target_ug1 - card.ug1) + per_volt["ua"] * (targets.target_ua - card.ua)
            + per_volt["ug2"] * (targets.target_ug2 - card.ug2))
        ig2 = card.ig2 * ia / card.ia
    if ia <= 0.0:
        return None
    # (a stronger tube is steeper by as much as it draws more, and one that is
    # only opened less loses less of its slope than of its current)
    share = ia / card.ia
    steeper = max(share, share ** S_OVER_IA_POWER)
    return _AtThePoint(targets, ia, ig2, {output: slope * steeper for output, slope in per_volt.items()})


@dataclass(frozen=True)
class HeldStep:
    """A step of a plan taken narrower than it was asked for: the wide one would
    bring the tube over a power a test is ended at."""

    output: str             # whose step: "ua", "ug1", "ug2"
    asked_v: float
    taken_v: float
    kind: str               # whose power it is (``PROTECTION_KINDS``),
    power_w: float          # what it would come to on the wide one
    limit_w: float          # ... and what a test is ended at


def _widest(least: float, most: float, is_too_wide: Callable[[float], bool], resolution: float) -> float:
    """The widest step from *least* to *most* that is not too wide, by whole
    steps of its supply; no less than *least*, whatever that comes to."""
    low, high = least, most
    for _ in range(_HALVINGS_OF_A_STEP):
        middle = (low + high) / 2.0
        if is_too_wide(middle):
            high = middle
        else:
            low = middle
    return max(least, math.floor(low / resolution + EPS_COARSE) * resolution)


def _held_steps(targets: HealthTargets, cfg: HealthConfig, asked: Dict[str, float], own: Dict[str, float],
                read: Optional[Dict]) -> Dict[str, HeldStep]:
    """The steps up from the point that are too wide for the tube, by the output
    they are of: a grid ten volts wide of an EL84 brought it to 31 W of 12, with
    3.5 on a screen of 2, for three seconds. A step the program takes by itself
    (*own*) is not narrowed: a steep tube is over its rating on that one too,
    and its S would be another than that of the tests before."""
    drawn, limits = _at_the_point(targets, read), trips_at_w(targets.lamp, cfg)
    held: Dict[str, HeldStep] = {}
    if drawn is None:
        return held
    for output, asked_v in asked.items():
        def over(step_v: float) -> Dict[str, float]:
            powers = drawn.powers_w(output, step_v)
            return {kind: powers[kind] for kind, limit in limits.items() if limit > 0.0 and powers[kind] > limit}

        too_much = over(asked_v)
        if asked_v <= own[output] or not too_much:
            continue
        kind = max(too_much, key=lambda one: too_much[one] / limits[one])
        held[output] = HeldStep(output, asked_v, _widest(own[output], asked_v, lambda step_v: bool(over(step_v)),
                                                         _POINT_STEP_V[output]),
                                kind, too_much[kind], limits[kind])
    return held


@dataclass(frozen=True)
class SrkSteps:
    """What S, R and the slope of the screen of a test are measured by."""

    delta_ua: float
    # as wide as there is room for it (``step_of_s``)
    delta_ug1: float
    # nothing without a screen supply of its own: Sg2 is not measured then
    delta_ug2: float
    n_points: int
    n_repeats: int
    # the biases of S beside that of the point, and whether all below it
    biases: List[float]
    s_from_below: bool
    # around what the anode and the screen are stepped, and why there
    # (``CENTERS``)
    r_center: float
    r_method: str
    sg2_center: float
    sg2_method: str
    # those of them the plan had wider
    held: Tuple[HeldStep, ...] = ()


def srk_steps(targets: HealthTargets, cfg: HealthConfig, read: Optional[Dict] = None) -> SrkSteps:
    """The steps around the point of a plan: those it names - as far as the tube
    bears them (``_held_steps``; by *read*, the reading of the point, once there
    is one) -, and by the rule the window fills a plan in with those it does
    not. ``ValueError`` — its grid stands above zero."""
    asked = targets.srk_plan
    own_ua, own_ug1, own_ug2 = default_deltas(
        cfg, targets.target_ua, targets.target_ug1, targets.target_ug2)
    delta_ua = float(asked.get("delta_ua", own_ua))
    delta_ug1 = float(asked.get("delta_ug1", own_ug1))
    delta_ug2 = float(asked.get("delta_ug2", own_ug2)) if targets.has_own_screen else 0.0
    # (as wide as there is room for it; one taken below the point alone closes
    # the tube, whatever its width)
    step_v, s_from_below = step_of_s(targets.target_ug1, delta_ug1)
    held = _held_steps(targets, cfg, {
        "ua": delta_ua, **({} if s_from_below else {"ug1": step_v}),
        **({"ug2": delta_ug2} if targets.has_own_screen else {})},
        {"ua": own_ua, "ug1": own_ug1, "ug2": own_ug2}, read)
    if "ug1" in held:
        held["ug1"] = replace(held["ug1"], asked_v=delta_ug1)       # (not what there was room for)
        step_v = delta_ug1 = held["ug1"].taken_v
    delta_ua = held["ua"].taken_v if "ua" in held else delta_ua
    delta_ug2 = held["ug2"].taken_v if "ug2" in held else delta_ug2
    n_points = int(asked.get("points", _POINTS_OF_SRK))
    n_repeats = int(asked.get("repeats", cfg.health_ia_samples))

    r_center, r_method = compute_shifted_r_center(targets.target_ua, delta_ua, r_step_top(
        targets.lamp, targets.target_ua, targets.ug2_offset if targets.ug2_track_ua else 0.0))
    sg2_center, sg2_method = (compute_shifted_sg2_center(targets.target_ug2, delta_ug2)
                              if targets.has_own_screen else (targets.target_ug2, CENTER_OF_THE_PLAN))
    biases = _ug1_steps_of_s(targets.target_ug1, delta_ug1, n_points - 2)
    return SrkSteps(
        delta_ua=delta_ua, delta_ug1=step_v, delta_ug2=delta_ug2, n_points=n_points, n_repeats=n_repeats,
        biases=biases, s_from_below=s_from_below,
        r_center=r_center, r_method=r_method, sg2_center=sg2_center, sg2_method=sg2_method,
        held=tuple(held.values()))


def steps_of_a_plan(plan: Optional[Dict], lamp: LampConfig, cfg: HealthConfig) -> SrkSteps:
    """... of a plan for its tube, before a test of it."""
    targets = _parse_health_targets(plan, lamp, cfg)
    return srk_steps(replace(targets, target_ug1=min(targets.target_ug1, 0.0)), cfg)


# ── The heater of the emission test ──────────────────────────────────

def emission_mode_of(targets: HealthTargets, cfg: HealthConfig) -> str:
    """The mode a plan asks for (``EMISSION_MODES``), else that of the config."""
    return str(targets.emission_plan.get("mode", cfg.health_emission_mode_default))


def emission_ratio_of(targets: HealthTargets, cfg: HealthConfig) -> float:
    """The share of the whole heater ``emission_ratio`` is told at, whatever
    the mode: that of the plan, else of the config. No plan and no config
    raises a heater over its whole: at 1.2 an EL84 was told 7.6 V."""
    return min(1.0, float(targets.emission_plan.get("uh_ratio", cfg.health_emission_uh_ratio)))


def _lowered_heater(ratio: float) -> float:
    """A share of the heater a sweep is set to end at, within what makes sense."""
    return min(_MOST_LOWERED_HEATER, max(_LEAST_HEATER, float(ratio)))


def emission_floor(cfg: HealthConfig) -> float:
    """The least share of the heater a sweep steps down to for its knee."""
    return _lowered_heater(cfg.health_emission_uh_sweep_abs_min_ratio)


def _emission_grid_step(cfg: HealthConfig) -> float:
    """Ratio decrement between sweep grid points (also the adaptive
    descent step, so extension points continue the configured pace)."""
    steps = max(2, int(cfg.health_emission_uh_sweep_steps))
    return (1.0 - _lowered_heater(cfg.health_emission_uh_sweep_min_ratio)) / (steps - 1)


def _emission_ratio_grid(cfg: HealthConfig, uh_ratio: float) -> List[float]:
    """Descending heater ratios for the sweep, always hitting *uh_ratio*.

    Keeping the configured single-point ratio on the grid is what lets
    ``emission_ratio`` stay bit-comparable between the two modes (and so
    with every historical measurement and saved baseline).
    """
    step = _emission_grid_step(cfg)
    grid = {1.0, uh_ratio, _lowered_heater(cfg.health_emission_uh_sweep_min_ratio)}
    for i in range(max(2, int(cfg.health_emission_uh_sweep_steps))):
        grid.add(round(1.0 - step * i, 4))
    return sorted((r for r in grid if 0.0 < r <= 1.0), reverse=True)


# ── The plan against the point of its reference ──────────────────────

@dataclass(frozen=True)
class ReferenceGap:
    """Where a plan stands against the operating point of its reference.

    ``plan`` and ``reference`` are the two points (the reference is
    ``None`` when it names none); ``off`` — the voltages of the plan
    that differ, empty when the plan stands at the point of the
    reference or the reference names none. ``connections`` — the
    connection of the tube the plan is taken in and the one the
    reference was measured in, where the two differ (a pentode against
    a reference taken with its screen on the anode compares two tubes
    as far as the numbers go, whatever the voltages); ``None`` where
    they are the same or the reference does not say.
    """

    plan: Dict[str, float]
    reference: Optional[Dict[str, float]]
    off: Tuple[str, ...]
    connections: Optional[Tuple[str, str]] = None


def _reference_gap(targets: HealthTargets, reference: Optional[Dict]) -> ReferenceGap:
    # (the PLAN bias: a servo moves the bias to meet the current of the
    # reference, the point compared is the planned one)
    plan = {"ua": targets.target_ua, "ug1": targets.plan_ug1, "ug2": targets.target_ug2}
    planned, measured_in = targets.ug2_mode, reference_connection(reference)
    connections = ((planned, measured_in)
                   if measured_in and measured_in != planned else None)
    point = reference_point(reference, targets.lamp)
    return ReferenceGap(plan, None, (), connections) if point is None else gap_between(plan, point, connections)


def gap_between(plan: Dict[str, float], point: Dict[str, float],
                connections: Optional[Tuple[str, str]] = None) -> ReferenceGap:
    """... of two points as they are. (The screen of a triode stands at zero in
    both.)"""
    return ReferenceGap(plan, point, tuple(
        key for key in REFERENCE_POINT_KEYS
        if abs(plan[key] - point[key]) > _POINT_STEP_V[key]), connections)


def reference_gap(measurement_plan: Optional[Dict], lamp: LampConfig,
                  reference: Optional[Dict]) -> ReferenceGap:
    """The gap between the operating point of ``measurement_plan`` and
    the point the values of ``reference`` belong to — the same answer a
    run of that plan records with its result."""
    return _reference_gap(_parse_health_targets(measurement_plan, lamp), reference)


def grid_volts_between(one: Dict[str, float], other: Dict[str, float], off: Collection[str], *,
                       k: Optional[float], mu_g1g2: Optional[float], tied: bool) -> Optional[float]:
    """How far the grid would have to go, V, to change the current of a tube as
    its anode and its screen do from *one* point to the *other*; *off* - the
    voltages the two differ by, the bias not counted here. The anode tells *k*
    times less than the grid, and a screen with a supply of its own *mu_g1g2*
    times less. Of a screen *tied* to the anode *k* is of the two together, and
    nearly all of it is the screen's: where the two did not go alike, its step
    counts. ``None`` - a voltage is another, and nobody knows how much it tells."""
    steps = {name: other[name] - one[name] if name in off else 0.0 for name in ("ua", "ug2")}
    told = {"ua": k, "ug2": mu_g1g2}
    if tied:
        steps["ua"], told["ug2"] = 0.0, k
    if any(abs(step) > EPS and not (told[name] or 0.0) > 0.0 for name, step in steps.items()):
        return None
    return sum(step / told[name] for name, step in steps.items() if abs(step) > EPS)


def within_reach(share: float) -> bool:
    """Whether a current so many times that of a test can be told by the test."""
    return 1.0 / _FURTHEST_CARRIED <= share <= _FURTHEST_CARRIED


def index_can_be_carried(measurement_plan: Optional[Dict], lamp: LampConfig, reference: Optional[Dict]) -> bool:
    """Whether a test of ``measurement_plan`` stands near enough to the point of
    its reference to be given an index, by a tube like the reference. (The test
    itself goes by the tube it has read.)"""
    targets = _parse_health_targets(measurement_plan, lamp)
    gap = _reference_gap(targets, reference)
    values = reference.get("reference") if isinstance(reference, dict) else None
    if not gap.off or not isinstance(values, dict):
        return True
    ia, there = values.get("ia"), _current_at_the_plan(values, gap, targets)
    return not ia or there is None or (there > EPS and within_reach(ia / there))


# ── The anode power of a plan ────────────────────────────────────────

@dataclass(frozen=True)
class AnodePower:
    """The anode power at an operating point beside the rating of the
    tube."""

    pa_w: float
    pa_max_w: float
    # by a current that nobody has measured at that point
    estimated: bool = False

    @property
    def pct(self) -> float:
        return PERCENT * self.pa_w / self.pa_max_w

    @property
    def over_rating(self) -> bool:
        return self.pa_w > self.pa_max_w * (1.0 + PA_OVER_RATING_TOLERANCE)


def _anode_power(ua: float, ia_ma: Optional[float],
                 lamp: LampConfig) -> Optional[AnodePower]:
    if not lamp.pa_max or lamp.pa_max <= 0 or ia_ma is None or ia_ma <= 0:
        return None
    return AnodePower(pa_w=ua * ia_ma / MW_PER_W,
                      pa_max_w=float(lamp.pa_max))


def _current_at_the_plan(values: Dict, gap: ReferenceGap, targets: HealthTargets) -> Optional[float]:
    """The current the tube of a reference draws at the point of the plan: its
    own at its point, and off that worked out by its slopes. None without a
    slope for a voltage that is another."""
    ia, s, r, k, mu, ia_srk = (values.get(key) for key in ("ia", "s", "r", "k", "mu_g1g2", "ia_srk"))
    if not isinstance(ia, (int, float)):
        return None
    if not gap.off:
        return ia
    # The card of a triode may give its factor and no resistance. (The one a card
    # gives a pentode is of its screen, and tells nothing of its anode.)
    of_the_anode = s * r if s and r else None if targets.has_own_screen else k
    besides = grid_volts_between(gap.reference, gap.plan, gap.off,
                                 k=of_the_anode, mu_g1g2=mu, tied=targets.ug2_track_ua)
    if besides is None or not s or ia <= EPS:
        return None
    if ia_srk:          # (a servo had led the tube of the reference on before its S was read)
        s *= slope_share(ia / ia_srk)
    return current_after(ia, s, gap.plan["ug1"] - gap.reference["ug1"] + besides)


def plan_anode_power(measurement_plan: Optional[Dict], lamp: LampConfig,
                     reference: Optional[Dict]) -> Optional[AnodePower]:
    """The anode power the tube of ``reference`` dissipates at the point
    of the plan — where a test of that plan runs unless the tube draws
    more or less than the reference. At a point the reference was not
    measured at it is an estimate (``AnodePower.estimated``): a plan moved
    by a volt towards zero ran a good tube over its rating, and the plan
    spoke of the point alone.

    Nothing is claimed (None) where nothing can be: the tube has no
    rating, the reference names no operating point, no current or not the
    slopes to bring it by, or the bias servo is on — it brings the current
    to the reference, and with it the power to this figure.
    """
    targets = _parse_health_targets(measurement_plan, lamp)
    gap = _reference_gap(targets, reference)
    if (gap.reference is None or gap.connections
            or targets.bias_servo_enabled):
        # (a reference of another connection: its current is not the one
        # this plan will draw)
        return None
    values = reference.get("reference") if isinstance(reference, dict) else None
    ia = _current_at_the_plan(values, gap, targets) if isinstance(values, dict) else None
    power = _anode_power(targets.target_ua, ia, lamp)
    return replace(power, estimated=bool(gap.off)) if power is not None else None
