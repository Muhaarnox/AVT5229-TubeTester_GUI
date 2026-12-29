"""What a stored test tells that its record does not say in so many words.

The history, the certificate and the export read records of every version of
the program: made before a figure was kept, or found by a rule that was
mended since. What a test would say of the same readings now is worked out
here, and the files are left as they are.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Tuple

from .analysis import slope_share
from .app_config import AppConfig
from .calibration import CHANNEL_IH, CHANNEL_UH
from .config import LampConfig
from .constants import HEATER_NEAR_ZERO_A, HEATER_NEAR_ZERO_V, PERCENT, TOPOLOGY_TRIODE_CONNECTED
from .health_config import HealthConfig, emission_is_rated_at
from .health_events import (
    HEATER_SHARE_KEY,
    STEP_BIAS_SERVO_OP,
    STEP_EMISSION_100,
    STEP_EMISSION_80,
)
from .health_index import (
    CARRIED_KEY,
    COMPARED_CURRENT_KEY,
    EMISSION_VERDICT_NA,
    INDEX_COMPONENT_EMISSION,
    INDEX_COMPONENT_IA,
    INDEX_COMPONENT_RH,
    INDEX_COMPONENT_S,
    INDEX_COMPONENT_SCREEN,
    BroughtCurrent,
    _at_the_bias_of_the_reference,
    _at_the_point_of_the_reference,
    _clamp_score,
    _emission_verdict,
    _safe_pct,
    _verdict,
    _weighted_index,
    compared_current,
    index_weights,
)
from .health_knee import KNEE_CONF_LOW, EmissionKnee, _find_emission_knee, plateau_steepest
from .health_refs import (
    REFERENCE_KIND_DATASHEET,
    REFERENCE_POINT_KEYS,
    compared_with,
    emission_heater_of,
    point_of_the_plan,
)
from .health_targets import AnodePower, _anode_power, gap_between
from .scan.protection import heater_reads_off

# In the conditions of a record: the user let the test begin on a tube that had
# not stood its time on the heater yet. By its readings the heater is right.
WARM_UP_UNFINISHED_KEY = "warm_up_unfinished"

# ── module local constants ──
# Two values of an index further apart than this are two, whatever its weights.
_ANOTHER_INDEX = 1.0


# ── The sweep of the heater ──────────────────────────────────────────

def _curve_as_read(record: Dict, curve: List[Dict]) -> List[Dict]:
    """The sweep of a record, each level of its heater as it was read with the
    current. The curve itself once kept what was read when the heater had been
    told the level, on its way down still: 9.1 V beside a current read at 8.8,
    and a reserve of 22 % for one of 27."""
    points = [point for point in record.get("measurement_points") or []
              if point.get("step") in (STEP_EMISSION_100, STEP_EMISSION_80)]
    if len(points) != len(curve):
        return curve
    level = CHANNEL_UH if _is_heated_by_voltage(record) else CHANNEL_IH
    # (the first one is the nominal, which the reserve is a share of)
    return curve[:1] + [{**step, "uh": point.get(level) or step.get("uh")}
                        for step, point in zip(curve[1:], points[1:])]


def _knee_of_the_record(record: Dict) -> Optional[EmissionKnee]:
    """The knee in the sweep of a record, found anew, as a test made now finds
    it; None - it has no sweep, or none a knee can be told of."""
    health = record.get("health") or {}
    sweep = health.get("emission_sweep") or {}
    curve = sweep.get("curve") or []
    if not curve:
        return None
    knee = _find_emission_knee(
        _curve_as_read(record, curve), float(curve[0].get("uh") or 0.0),
        # (kept beside the curve since it is read from there)
        float(sweep.get("drop_pct") or AppConfig.health_emission_knee_drop_pct),
        plateau_steepest((record.get("srk") or {}).get("s"),
                         (health.get("raw") or {}).get("ia_op")))
    return knee if knee.reserve_pct is not None else None


def recorded_reserve(record: Dict) -> Tuple[Optional[float], bool]:
    """The cathode reserve of a record, per cent of the nominal heater, and
    whether it is no more than a lower bound.

    Found in its sweep anew, as a test made now finds it. One made when
    anything up to twice as steep passed for a plateau tells of a spent
    cathode "50 % or more"; one made when the knee was where the current
    crossed a threshold tells it of a sound tube whose plateau only leans.
    A record without a sweep of its own keeps what it says."""
    knee = _knee_of_the_record(record)
    if knee is not None:
        return knee.reserve_pct, knee.below_range
    health = record.get("health") or {}
    return ((health.get("metrics") or {}).get("emission_reserve_pct"),
            bool((health.get("emission_sweep") or {}).get("knee_below_range")))


def reserve_is_an_estimate(record: Dict) -> bool:
    """Whether the reserve ``recorded_reserve`` tells of a record rests on a
    knee that could not be told exactly."""
    knee = _knee_of_the_record(record)
    confidence = (knee.knee_confidence if knee is not None else
                  ((record.get("health") or {}).get("metrics") or {}).get("emission_knee_confidence"))
    return confidence == KNEE_CONF_LOW


# ── The heater and the power of a test ───────────────────────────────

def _planned_heater(record: Dict) -> Dict:
    plan = record.get("measurement_plan") or {}
    return plan.get("op") or record.get("conditions") or {}


def _is_heated_by_voltage(record: Dict) -> bool:
    return float(_planned_heater(record).get("uh") or 0.0) > 0.0


@dataclass(frozen=True)
class HeaterOff:
    """The heater a tube was tested on, where that was not its own."""

    reads: float            # V, or A of a tube heated by its current
    nominal: float
    by_voltage: bool

    @property
    def pct(self) -> float:
        return PERCENT * self.reads / self.nominal


def begun_before_it_was_warm(record: Dict) -> bool:
    """Whether a test was begun on a tube still warming up: its Ia and its S
    may be lower than those of the tube."""
    return bool((record.get("conditions") or {}).get(WARM_UP_UNFINISHED_KEY))


def recorded_heater_off(record: Dict) -> Optional[HeaterOff]:
    """The heater the operating point of a test was measured on, where it is
    not that of the tube (``heater_reads_off``): its Ia, its S and the index
    tell of a cold cathode then, and not of a worn one. None - it was, or the
    record does not say."""
    by_voltage = _is_heated_by_voltage(record)
    key = CHANNEL_UH if by_voltage else CHANNEL_IH
    nominal, reads = _planned_heater(record).get(key), point_of_the_plan(record).get(key)
    if not nominal or not isinstance(reads, (int, float)):
        return None
    nominal, reads = float(nominal), float(reads)
    return HeaterOff(reads, nominal, by_voltage) if heater_reads_off(nominal, reads, by_voltage) else None


def heater_share_of(point: Dict, record_points: List[Dict]) -> Optional[float]:
    """The share of the whole heater a step of the emission test was made on:
    the one it was told or, of a record that does not keep it, by its reading
    and that of the step on the whole heater. None where neither tells."""
    told = point.get(HEATER_SHARE_KEY)
    if isinstance(told, (int, float)):
        return float(told)
    whole = next((p for p in record_points if p.get("step") == STEP_EMISSION_100), {})
    for key, near_zero in ((CHANNEL_UH, HEATER_NEAR_ZERO_V), (CHANNEL_IH, HEATER_NEAR_ZERO_A)):
        reads, at_whole = point.get(key), whole.get(key)
        if reads and at_whole and at_whole > near_zero:
            return float(reads) / float(at_whole)
    return None


def recorded_power(record: Dict, lamp: Optional[LampConfig]) -> Optional[AnodePower]:
    """The anode power a test ran at beside the rating of its tube: as the test
    kept them or, of a record made before they were kept, by its voltage, its
    current and the card. None where there is nothing to tell by."""
    health = record.get("health") or {}
    pa_w, pa_max_w = health.get("pa_op_w"), health.get("pa_max_w")
    if isinstance(pa_w, (int, float)) and isinstance(pa_max_w, (int, float)) and pa_max_w > 0:
        return AnodePower(float(pa_w), float(pa_max_w))
    ua = (record.get("conditions") or {}).get("ua")
    ia = (health.get("raw") or {}).get("ia_op")
    if "pa_op_w" in health or lamp is None or not isinstance(ua, (int, float)) or not isinstance(ia, (int, float)):
        return None
    return _anode_power(float(ua), float(ia), lamp)


# ── What it says of the tube, by the scales in force ─────────────────

def emission_told_elsewhere(record: Dict) -> Optional[float]:
    """The share of the heater the emission of a record was told at, where the
    scale of the ratio is not made for it; None - it is, or there is no ratio."""
    heater, ratio = emission_heater_of(record), ((record.get("health") or {}).get("metrics") or {}).get("emission_ratio")
    return None if heater is None or ratio is None or emission_is_rated_at(heater) else heater


def cathode_verdict_of(record: Dict, cfg: HealthConfig) -> str:
    """The word for the cathode of a record, by its ratio: one of
    ``EMISSION_VERDICTS``. (The first tests kept the ratio and no word for it.)"""
    ratio = ((record.get("health") or {}).get("metrics") or {}).get("emission_ratio")
    if not isinstance(ratio, (int, float)) or emission_told_elsewhere(record) is not None:
        return EMISSION_VERDICT_NA
    return _emission_verdict(float(ratio), cfg)


def verdict_of(record: Dict, cfg: HealthConfig) -> Optional[str]:
    """The word for the tube of a record, by its index and its cathode: one of
    ``HEALTH_VERDICTS``; None - it has no index."""
    index = (record.get("health") or {}).get("index")
    return _verdict(index, cfg, cathode_verdict_of(record, cfg)) if isinstance(index, (int, float)) else None


# ── The current and the index, as a test counts them now ─────────────

def scored_point(record: Dict) -> Dict:
    """The reading the current and the screen of a run were scored at: its
    operating point or, where the bias servo moved that, the one it took."""
    points = record.get("measurement_points") or [{}]
    taken = [point for point in points if point.get("step") == STEP_BIAS_SERVO_OP]
    return taken[-1] if taken else points[0]


def brought_current(record: Dict) -> Optional[BroughtCurrent]:
    """The current a test was compared by, where that is not the one it read;
    of a record made before a test looked at that and compared with a data
    sheet - the one it would be compared by now."""
    health, srk = record.get("health") or {}, record.get("srk") or {}
    if COMPARED_CURRENT_KEY in health:
        kept = health[COMPARED_CURRENT_KEY] or {}
        figures = [kept.get(figure.name) for figure in fields(BroughtCurrent)]
        return BroughtCurrent(*figures) if all(isinstance(value, (int, float)) for value in figures) else None
    if compared_with(record)[0] != REFERENCE_KIND_DATASHEET:
        return None
    together = bool(health.get("cathode_current"))
    at_plan = point_of_the_plan(record)
    s_both = srk.get("s_both") if together else None
    return _at_the_bias_of_the_reference(
        compared_current(at_plan, together), at_plan.get("ug1"), (record.get("conditions") or {}).get("ug1"), 0.0,
        srk.get("s") if s_both is None else s_both, compared_current(scored_point(record), together))


@dataclass(frozen=True)
class IndexNow:
    """The index of a record as a test counts it now."""
    index: float
    # the record has it by the current its bias servo had brought the tube to
    by_the_servo: bool
    # ... and the current it is counted by now is not the one that was read
    brought: Optional[BroughtCurrent]
    # ... and with an emission told at this share of the heater, which the scale
    # is not made for
    emission_heater: Optional[float] = None
    # ... and of two operating points: it was taken off that of its reference,
    # where its figures are worked out now
    carried: bool = False


def _ia_of_the_plan_pct(record: Dict, led: float) -> float:
    """The current at the bias of the plan, per cent of the reference: as a
    record keeps it or, of the first runs of the servo, that did not, by the
    reading of that step beside the one the servo brought the tube to (*led*,
    per cent)."""
    health = record.get("health") or {}
    kept = (health.get("metrics") or {}).get("ia_plan_pct")
    if isinstance(kept, (int, float)):
        return float(kept)
    taken = scored_point(record)
    if taken.get("step") != STEP_BIAS_SERVO_OP:
        return led
    together = bool(health.get("cathode_current"))
    before, after = compared_current(point_of_the_plan(record), together), compared_current(taken, together)
    return led * before / after if before > 0.0 and after > 0.0 else led


def _scores_at_the_card(record: Dict, lamp: Optional[LampConfig]) -> Optional[Tuple[float, Optional[float]]]:
    """Ia and S, per cent of the card, of a test that was taken off the point of
    the card before a test worked them out there; None for every other record,
    and where they cannot be told. (A card may give no S for a connection.)"""
    health, srk = record.get("health") or {}, record.get("srk") or {}
    conditions, metrics = record.get("conditions") or {}, health.get("metrics") or {}
    mode = conditions.get("ug2_mode")
    card = lamp.nominal_for(mode) if lamp is not None else None
    if (card is None or CARRIED_KEY in health or compared_with(record)[0] != REFERENCE_KIND_DATASHEET
            or not all(isinstance(conditions.get(key), (int, float)) for key in REFERENCE_POINT_KEYS)):
        return None
    tied, together = mode == TOPOLOGY_TRIODE_CONNECTED, bool(health.get("cathode_current"))
    # (a card names no screen for the triode connection: it stands on the anode)
    gap = gap_between({key: float(conditions[key]) for key in REFERENCE_POINT_KEYS},
                      {"ua": card.ua, "ug1": card.ug1, "ug2": card.ua if tied else card.ug2})
    if not gap.off or (tied and not together):
        return None
    at_plan, s = point_of_the_plan(record), srk.get("s_both") if together else srk.get("s")
    brought = _at_the_point_of_the_reference(
        gap, compared_current(at_plan, together), at_plan.get("ug1"), 0.0, s,
        compared_current(scored_point(record), together), k=srk.get("k"), mu_g1g2=srk.get("mu_g1g2"), tied=tied)
    if brought is None:
        return None
    # (of a servo run S is of the current of the reference already)
    s_pct = metrics.get("s_pct") if conditions.get("bias_servo") else _safe_pct(
        s * slope_share(brought.ia / brought.ia_read), card.s)
    ia_pct = _safe_pct(brought.ia, card.ia)
    return None if ia_pct is None else (_clamp_score(ia_pct), _clamp_score(s_pct))


def index_as_counted_now(record: Dict, cfg: HealthConfig, lamp: Optional[LampConfig] = None) -> Optional[IndexNow]:
    """What a test would make of the figures of a record now, where that is
    another index than it holds; None for one that is of the same scale. *lamp*
    - the card of its tube, for a test taken off the point of the card.

    Once a servo run was counted by the current its bias servo had brought the
    tube to - about 100 % of any tube, so a worn one kept a third of the index
    at full marks. And the current was compared with a data sheet as it was
    read, with the grid some hundredths of a volt below the bias of the sheet.
    And an emission ratio was counted by one scale at whatever heater it was
    told."""
    health = record.get("health") or {}
    metrics = health.get("metrics") or {}
    index, led = health.get("index"), metrics.get("ia_pct")
    if not all(isinstance(value, (int, float)) for value in (index, led)):
        return None
    at_plan = _ia_of_the_plan_pct(record, led)
    weights = index_weights(cfg, is_triode=metrics.get("screen_score") is None,
                            emission_enabled=metrics.get("emission_score") is not None)

    def by(ia_pct: Optional[float], emission: Optional[float], s_pct: Optional[float] = metrics.get("s_pct")) -> float:
        return _weighted_index({
            INDEX_COMPONENT_IA: ia_pct, INDEX_COMPONENT_S: s_pct,
            INDEX_COMPONENT_RH: metrics.get("rh_score"), INDEX_COMPONENT_SCREEN: metrics.get("screen_score"),
            INDEX_COMPONENT_EMISSION: emission,
        }, weights, bool(cfg.health_renormalize_weights_if_metric_missing)) or 0.0

    emission = metrics.get("emission_score")
    as_read, of_servo = by(_clamp_score(at_plan), emission), by(led, emission)
    by_the_servo = abs(index - of_servo) < abs(index - as_read)
    brought = None if COMPARED_CURRENT_KEY in health else brought_current(record)
    elsewhere = emission_told_elsewhere(record) if emission is not None else None
    at_the_card = _scores_at_the_card(record, lamp)
    if at_the_card is not None:
        ia_pct, s_pct = at_the_card
        return IndexNow(by(ia_pct, emission if elsewhere is None else None, s_pct), by_the_servo, None, carried=True)
    now = by(_clamp_score(at_plan if brought is None else at_plan * brought.ia / brought.ia_read),
             emission if elsewhere is None else None)
    if abs(now - (of_servo if by_the_servo else as_read)) <= _ANOTHER_INDEX:
        return None
    return IndexNow(now, by_the_servo, brought, elsewhere)
