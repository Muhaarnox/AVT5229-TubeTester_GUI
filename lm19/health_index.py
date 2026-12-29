"""What a Health test makes of its figures: shares of the reference, the index
and the verdict.

The figures of a tube are compared with those of its reference like with
like: at the bias the reference stands at, of the anode alone or of the anode
and the screen together. The shares are weighted into the index, the index is
given a word; the reserve of the cathode has a scale of its own.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .analysis import current_after, slope_share
from .config import LampConfig
from .constants import (
    EPS,
    PERCENT,
    VERDICT_GOOD,
    VERDICT_NA,
    VERDICT_REPLACE,
    VERDICT_STRONG,
    VERDICT_WEAK,
    VERDICTS,
)
from .health_config import EMISSION_SCALE_HEATER, HealthConfig, emission_is_rated_at
from .health_refs import REFERENCE_KIND_DATASHEET, reference_kind
from .health_targets import ReferenceGap, grid_volts_between, within_reach

log = logging.getLogger(__name__)

# ── emission verdict vocabulary ──────────────────────────────────────
# Standalone cathode-reserve scale, deliberately independent of the
# weighted index: Ia and S carry 0.75 of the index weight, so a tube
# whose cathode reserve is already gone can still score "Strong" overall.
# The reserve verdict is the one signal that says "the cathode itself
# is on the way out", so it must not be averaged away: it holds the verdict
# down by itself (``BEST_WITH_THE_CATHODE``).
EMISSION_VERDICT_NORMAL = "normal"
EMISSION_VERDICT_WEAKENED = "weakened"
EMISSION_VERDICT_EXHAUSTED = "exhausted"
EMISSION_VERDICT_NA = "na"
# wear scale from "Emission Labs TB-08" and the Emission Labs bulletin
# "About Lifetime of our tubes", see SOURCES_INDEX.md
EMISSION_VERDICTS = frozenset({
    EMISSION_VERDICT_NORMAL,
    EMISSION_VERDICT_WEAKENED,
    EMISSION_VERDICT_EXHAUSTED,
    EMISSION_VERDICT_NA,
})

# ── composite verdict vocabulary ─────────────────────────────────────
# Contract codes, not display text: they are persisted in every saved
# measurement and compared as strings by the history filter, so they must
# survive a locale change. Translation happens at the UI edge.
# The words are those of a scan's verdict (``lm19.constants.VERDICTS``).
HEALTH_VERDICT_STRONG = VERDICT_STRONG
HEALTH_VERDICT_GOOD = VERDICT_GOOD
HEALTH_VERDICT_WEAK = VERDICT_WEAK
HEALTH_VERDICT_REPLACE = VERDICT_REPLACE
HEALTH_VERDICT_NA = VERDICT_NA
HEALTH_VERDICTS = VERDICTS
# Ordered worst-to-best for anything that needs to rank them.
HEALTH_VERDICT_ORDER = (
    HEALTH_VERDICT_REPLACE,
    HEALTH_VERDICT_WEAK,
    HEALTH_VERDICT_GOOD,
    HEALTH_VERDICT_STRONG,
)

# ── health index composition ─────────────────────────────────────────
# What enters the weighted index is decided in ONE place,
# ``index_weights``: the computation and the explanation the UI shows
# for the index both read it, so the two cannot describe different
# formulas. R% and K% are deliberately absent — they are reported, not
# scored. Ordered for display.
INDEX_COMPONENT_IA = "ia"
INDEX_COMPONENT_S = "s"
INDEX_COMPONENT_RH = "rh"
INDEX_COMPONENT_SCREEN = "screen"
INDEX_COMPONENT_EMISSION = "emission"
INDEX_COMPONENTS = (
    INDEX_COMPONENT_IA,
    INDEX_COMPONENT_S,
    INDEX_COMPONENT_RH,
    INDEX_COMPONENT_SCREEN,
    INDEX_COMPONENT_EMISSION,
)
# Upper clamp of every percentage score (Ia%, S%, R%, K% and the index
# components): a tube may beat its reference, but a wild reading must
# not outvote the other components.
SCORE_CLAMP_MAX_PCT = 130.0

# Where a record keeps the current it was compared by, as ``BroughtCurrent``.
COMPARED_CURRENT_KEY = "compared_current"
# ... and whether its figures were carried to the operating point of its
# reference, the test having been taken at another one: True - they were; False
# - it is too far off, and there is no index; None - it is the same point, or
# one of another connection, where they are compared as they are. No key at all
# in a record of before: its figures are those of two points.
CARRIED_KEY = "carried"


# ── The figures of a reference ───────────────────────────────────────

@dataclass(frozen=True)
class ReferenceValues:
    """What a tube is compared with. None — the reference does not give it,
    and nothing is compared with it."""

    ia: Optional[float] = None              # mA
    ig2: Optional[float] = None             # mA, kept by a reference that was measured
    # mA, the current its own servo had brought its tube to, S, R and K being
    # of that one
    ia_srk: Optional[float] = None
    s: Optional[float] = None               # mA/V
    r: Optional[float] = None               # kOhm
    k: Optional[float] = None
    mu_g1g2: Optional[float] = None
    rh: Optional[float] = None              # Ohm, of the heater
    screen_ratio: Optional[float] = None    # Ig2 / Ia
    # A per-tube reserve baseline beats the global nominal: the
    # expected Ia80/Ia100 depends on how deep the operating point
    # sits in space-charge limitation, which is per tube type.
    emission_ratio: Optional[float] = None


def _extract_refs(ref: Optional[Dict], lamp: LampConfig) -> ReferenceValues:
    """The figures of a reference; the heater and the screen of one that keeps
    none are those of the card."""
    ref = ref or {}
    values = ref["reference"] if isinstance(ref.get("reference"), dict) else ref

    def figure(key: str) -> Optional[float]:
        value = values.get(key)
        return None if value is None else float(value)

    rh = values.get("rh")
    if rh is None:
        rh = (lamp.uh / lamp.ih) if lamp.ih > 0 else None
    screen = values.get("screen_ratio")
    if screen is None and lamp.ia > 0:
        screen = lamp.ig2 / lamp.ia
    emission_ratio = values.get("emission_ratio")
    return ReferenceValues(
        ia=figure("ia"), ig2=figure("ig2"), ia_srk=figure("ia_srk"),
        s=figure("s"), r=figure("r"), k=figure("k"), mu_g1g2=figure("mu_g1g2"),
        rh=rh, screen_ratio=screen,
        emission_ratio=float(emission_ratio) if isinstance(emission_ratio, (int, float)) else None)


def _current_of_the_reference(refs: ReferenceValues, reference: Optional[Dict],
                              tied: bool) -> Tuple[Optional[float], bool]:
    """The current of a reference, and whether it is that of the anode and
    the screen together: like is compared with like.

    With the screen tied to the anode the data sheet gives the two together.
    A reference that was measured holds them apart - or, made before it kept
    the screen, its anode alone: compared with both currents of the tube, that
    one told of the very same tube "111 %", and the servo set it to another
    bias."""
    if not tied or refs.ia is None:
        return refs.ia, tied
    if reference_kind(reference) in (None, REFERENCE_KIND_DATASHEET):
        return refs.ia, True
    if refs.ig2 is None:
        return refs.ia, False
    return refs.ia + refs.ig2, True


# ── The current of the tube, as it is compared ───────────────────────

def compared_current(point: Dict, tied: bool) -> float:
    """The current of a reading that is compared with the reference: the
    anode current — and, of a pentode with its screen tied to the anode,
    the current into the two together, which is what a data sheet gives
    for that connection."""
    ia = float(point.get("ia", 0.0) or 0.0)
    return ia + (float(point.get("ig2", 0.0) or 0.0) if tied else 0.0)


def _servo_reference(ref_ia: Optional[float], point: Dict,
                     tied: bool) -> Optional[float]:
    """The ANODE current the bias servo brings the tube to. With the
    screen on the anode the reference is the current of the two
    together; the servo watches the anode alone, so it is given the
    anode's share of that current — the share the tube shows at the plan
    point, which a small move of the bias does not change."""
    if ref_ia is None or not tied:
        return ref_ia
    together = compared_current(point, tied)
    if together <= EPS:
        return ref_ia
    return float(ref_ia) * float(point.get("ia", 0.0) or 0.0) / together


@dataclass(frozen=True)
class BroughtCurrent:
    """The current of a test as it is compared with its reference: at the
    bias the current of that one stands at."""
    ia: float               # mA, there
    ug1: float              # V, that bias
    ia_read: float          # mA, as it was read
    ug1_read: float         # V, where the grid stood then


def _at_the_bias_of_the_reference(
    ia: float, read_ug1: object, plan_ug1: object, grid_off: Optional[float],
    s: Optional[float], s_of_ia: float,
) -> Optional[BroughtCurrent]:
    """The current read at the bias of the plan, brought along the tube's own
    slope to where the current of the reference stands.

    The grid of a tester stands some hundredths of a volt below the bias it
    was told. That is up to a fifteenth of the current of a tube with its point
    at -2 V, and a data sheet knows nothing of it: a good tube came out worn. A
    reference the tester has taken itself was read as low, and tells by how
    much (*grid_off*). ``None`` - there is nothing to bring the current by, or
    the reference does not tell: the two are then off alike, and compared as
    they were read.

    *s* is that of the tube at the current *s_of_ia*, another one where the
    bias servo has moved it from the plan.
    """
    known = (read_ug1, plan_ug1, grid_off, s)
    if not all(isinstance(value, (int, float)) for value in known) or min(ia, s_of_ia, s) <= EPS:
        return None
    to = float(plan_ug1) + float(grid_off)
    brought = current_after(ia, s * slope_share(ia / s_of_ia), to - float(read_ug1))
    if brought <= 0.0 or abs(brought - ia) <= EPS:
        return None
    return BroughtCurrent(brought, to, ia, float(read_ug1))


def _at_the_point_of_the_reference(
    gap: ReferenceGap, ia: float, read_ug1: object, grid_off: Optional[float],
    s: Optional[float], s_of_ia: float, *, k: Optional[float], mu_g1g2: Optional[float], tied: bool,
) -> Optional[BroughtCurrent]:
    """The current of a test taken off the operating point of its reference,
    worked out there: by the slopes the tube itself has shown (*s*, at the
    current *s_of_ia*; *k*, *mu_g1g2* and *tied* as ``grid_volts_between`` takes
    them). ``None`` - it cannot be told: a slope is lacking, or the point is too
    far off (``within_reach``)."""
    besides = grid_volts_between(gap.plan, gap.reference, gap.off, k=k, mu_g1g2=mu_g1g2, tied=tied)
    if besides is None or s is None or not isinstance(read_ug1, (int, float)) or min(ia, s_of_ia, s) <= EPS:
        return None
    # (a reference that does not tell how its grid stood: as far from its bias as this one)
    stood_off = float(read_ug1) - gap.plan["ug1"] if grid_off is None else float(grid_off)
    to = gap.reference["ug1"] + stood_off
    there = current_after(ia, s * slope_share(ia / s_of_ia), to - float(read_ug1) + besides)
    return BroughtCurrent(there, to, ia, float(read_ug1)) if within_reach(there / ia) else None


# ── Shares, weights, words ───────────────────────────────────────────

def _safe_pct(value: Optional[float], ref: Optional[float]) -> Optional[float]:
    if value is None or ref is None or abs(ref) < EPS:
        return None
    return PERCENT * value / ref


def _clamp_score(v: Optional[float], max_pct: float = SCORE_CLAMP_MAX_PCT) -> Optional[float]:
    if v is None:
        return None
    return max(0.0, min(max_pct, v))


def at_the_ceiling(score: Optional[float]) -> bool:
    """A percentage of the reference that stands on the ceiling scores
    are limited to: the tube's own figure may be anywhere above it."""
    return score is not None and score >= SCORE_CLAMP_MAX_PCT


def _weighted_index(metrics: Dict[str, Optional[float]], weights: Dict[str, float], renormalize: bool) -> Optional[float]:
    pairs = [(metrics.get(k), float(weights.get(k, 0.0))) for k in weights]
    valid = [(v, w) for v, w in pairs if v is not None and w > 0]
    if not valid:
        return None
    if renormalize:
        sum_w = sum(w for _, w in valid) or 1.0
        return sum(v * (w / sum_w) for v, w in valid)
    return sum(v * w for v, w in valid)


def index_weights(cfg: HealthConfig, *, is_triode: bool,
                  emission_enabled: bool) -> Dict[str, float]:
    """Configured weight of every index component for one test.

    A triode has no screen ratio and a test without the emission step has
    no emission score, so those weights drop to zero there. Called with
    ``is_triode=False, emission_enabled=True`` it describes the complete
    formula — the form the UI explains.
    """
    return {
        INDEX_COMPONENT_IA: cfg.health_weight_ia,
        INDEX_COMPONENT_S: cfg.health_weight_s,
        INDEX_COMPONENT_RH: cfg.health_weight_rh,
        INDEX_COMPONENT_SCREEN: 0.0 if is_triode else cfg.health_weight_screen,
        INDEX_COMPONENT_EMISSION: (cfg.health_weight_emission
                                   if emission_enabled else 0.0),
    }


# The best word a tube has beside a worn cathode, whatever its index.
BEST_WITH_THE_CATHODE = {
    EMISSION_VERDICT_WEAKENED: HEALTH_VERDICT_GOOD,
    EMISSION_VERDICT_EXHAUSTED: HEALTH_VERDICT_WEAK,
}


def _verdict(index: Optional[float], cfg: HealthConfig, cathode: str = EMISSION_VERDICT_NA) -> str:
    """The word for an index, and for the *cathode* (one of ``EMISSION_VERDICTS``)
    beside it."""
    if index is None:
        return HEALTH_VERDICT_NA
    by_the_index = (HEALTH_VERDICT_STRONG if index >= cfg.health_verdict_strong_min
                    else HEALTH_VERDICT_GOOD if index >= cfg.health_verdict_good_min
                    else HEALTH_VERDICT_WEAK if index >= cfg.health_verdict_weak_min
                    else HEALTH_VERDICT_REPLACE)
    return min(by_the_index, BEST_WITH_THE_CATHODE.get(cathode, by_the_index), key=HEALTH_VERDICT_ORDER.index)


# ── The reserve of the cathode ───────────────────────────────────────

def _emission_verdict(emission_ratio: Optional[float], cfg: HealthConfig) -> str:
    """Absolute cathode-reserve scale for ``EmissionRatio = Ia80/Ia100``.

    Absolute on purpose: unlike ``emission_score`` it is not divided by a
    reference ratio, so it still answers "is this cathode near depletion"
    when the reference itself came from an already-worn tube.
    """
    if emission_ratio is None:
        return EMISSION_VERDICT_NA
    if emission_ratio >= cfg.health_emission_ratio_good_min:
        return EMISSION_VERDICT_NORMAL
    if emission_ratio >= cfg.health_emission_ratio_weak_min:
        return EMISSION_VERDICT_WEAKENED
    return EMISSION_VERDICT_EXHAUSTED


@dataclass(frozen=True)
class EmissionSensitivity:
    """How much of the current its cathode can give a tube draws at a point."""

    ratio: Optional[float] = None       # None — the card does not say what it can
    low: bool = False                   # too little for a lowered heater to tell on
    ik_op: Optional[float] = None       # mA, the two sides of the ratio
    ik_max: Optional[float] = None


def _emission_sensitivity(
    point_op: Dict, lamp: LampConfig, cfg: HealthConfig,
) -> EmissionSensitivity:
    """How much the reduced-heater probe can actually see at this OP.

    Ia(Uh) is flat while the cathode is space-charge limited, so a probe
    run at a small fraction of the tube's current capability returns
    ~1.0 even for a badly depleted cathode. Reporting the ratio turns a
    false "reserve normal" into a qualified one.
    """
    ik_max = lamp.ia_max_limit
    if not ik_max or ik_max <= EPS:
        return EmissionSensitivity()
    ik_op = float(point_op.get("ia", 0.0)) + float(point_op.get("ig2", 0.0))
    ratio = ik_op / float(ik_max)
    low = ratio < float(cfg.health_emission_min_ik_ratio)
    if low:
        log.warning("Emission test sensitivity is low: Ik=%.2f mA is %.0f%% of "
                    "Ik_max=%.2f mA (threshold %.0f%%)",
                    ik_op, PERCENT * ratio, float(ik_max),
                    PERCENT * float(cfg.health_emission_min_ik_ratio))
    return EmissionSensitivity(ratio, low, ik_op, float(ik_max))


# ── The scores of a test ─────────────────────────────────────────────

@dataclass(frozen=True)
class Measured:
    """What a test has read of a tube, in the figures of its reference."""

    # mA: of the anode or, where the reference has them so, of the anode and
    # the screen together (``compared_current``); None - not to be told at the
    # point of the reference, and neither are S and R then
    ia_op: Optional[float]
    s: Optional[float]                      # mA/V, of the same
    r: Optional[float]                      # kOhm, of the same
    k: Optional[float]                      # S x R
    # the reading the test measured at: its heater and its screen
    point_op: Dict
    # mA, of the emission test; None without it
    ia80: Optional[float] = None
    ia100: Optional[float] = None
    # the share of the heater the first of the two was read at
    emission_heater: float = EMISSION_SCALE_HEATER
    # mA at the bias of the PLAN, compared as ``ia_op``: what the index
    # scores. Once the bias servo has moved the measuring point until Ia met
    # the reference, ``ia_pct`` sits at ~100 by construction and no longer
    # shows any current deficit — a worn tube would keep a third of the index
    # at full marks. Where the servo did not move the point the two are the
    # same current. None scores ``ia_op``.
    ia_plan: Optional[float] = None
    # S ÷ Sg2, of a pentode with a screen supply of its own
    mu_g1g2: Optional[float] = None
    # mA of the anode the servo was to bring the tube to, of which ``ia_pct``
    # is a share then (it is not that of the plan where the reference was made
    # with a servo as well)
    led_to: Optional[float] = None
    # the test was taken too far from the point of its reference: no index
    out_of_reach: bool = False


@dataclass(frozen=True)
class Scores:
    """What a tube is worth beside its reference, per cent of it where the
    name says so. None — there is nothing to tell it by."""

    ia_pct: Optional[float]
    s_pct: Optional[float]
    r_pct: Optional[float]
    k_pct: Optional[float]
    ia_plan_pct: Optional[float]        # as it is, over the ceiling of the scores too
    rh_score: Optional[float]
    screen_score: Optional[float]
    emission_ratio: Optional[float]     # Ia80 / Ia100
    emission_score: Optional[float]
    emission_ratio_ref: float           # the ratio that one is a share of
    emission_verdict: str               # one of EMISSION_VERDICTS
    emission_sensitivity_ratio: Optional[float]
    emission_low_sensitivity: bool
    index: Optional[float]
    verdict: str                        # one of HEALTH_VERDICTS


def _heater_score(point_op: Dict, refs: ReferenceValues) -> Optional[float]:
    """The resistance of the heater beside that of the reference."""
    uh, ih = point_op.get("uh"), point_op.get("ih")
    measured = float(uh) / float(ih) if ih and ih > EPS else None
    return _clamp_score(_safe_pct(refs.rh, measured) if (refs.rh and measured) else None)


def _screen_score(point_op: Dict, refs: ReferenceValues) -> Optional[float]:
    """The share of the screen in the current, the less the better."""
    if not (point_op.get("ia", 0) > EPS and refs.screen_ratio):
        return None
    screen_ratio = point_op.get("ig2", 0.0) / point_op.get("ia", EPS)
    return _clamp_score(PERCENT * (refs.screen_ratio / screen_ratio) if screen_ratio > EPS else None)


def _compute_scores(found: Measured, refs: ReferenceValues, lamp: LampConfig, cfg: HealthConfig, *,
                    emission_enabled: bool, tied: bool = False) -> Scores:
    """Compute all health scores, weighted index, and verdict.

    *tied* — a pentode tested with its screen on the anode: the screen has
    no share to score, and the currents of *found* are those the reference
    has (``compared_current``): of the two together, or of the anode.

    With neither a current nor a transconductance to compare with — the
    card of the tube gives none for this connection — there is no index:
    the heater and the emission alone say nothing of wear.

    The K of a pentode tested with a screen supply of its own is compared as
    the amplification factor of its first grid to its screen (S ÷ Sg2): the K
    a card gives a pentode is that factor. S × R of a pentode is a figure of
    its anode in the hundreds, the same kind as nothing on the card; a triode
    and a triode connection compare S × R with K.

    An emission ratio told at a heater the scale is not made for is a figure
    alone: it has no rating, and the index does not count it.
    """
    point_op, own_screen = found.point_op, not (lamp.is_triode or tied)
    ia_pct = _clamp_score(_safe_pct(found.ia_op, refs.ia) if found.led_to is None
                          else _safe_pct(point_op.get("ia"), found.led_to))
    ia_plan_pct = _safe_pct(found.ia_plan, refs.ia)
    s_pct = _clamp_score(_safe_pct(found.s, refs.s))
    r_pct = _clamp_score(_safe_pct(found.r, refs.r))
    k_pct = _clamp_score(_safe_pct(found.mu_g1g2, refs.mu_g1g2) if own_screen
                         else _safe_pct(found.k, refs.k))
    rh_score = _heater_score(point_op, refs)
    screen_score = _screen_score(point_op, refs) if own_screen else None

    ia80, ia100 = found.ia80, found.ia100
    emission_ratio = (ia80 / ia100) if (ia80 is not None and ia100 and ia100 > EPS) else None
    emission_ratio_ref = (refs.emission_ratio if refs.emission_ratio is not None and refs.emission_ratio > EPS
                          else float(cfg.health_emission_ratio_nominal))
    rated = emission_enabled and emission_is_rated_at(found.emission_heater)
    emission_score = (None if emission_ratio is None or not rated else
                      _clamp_score(PERCENT * (emission_ratio / max(EPS, float(emission_ratio_ref)))))
    cathode = _emission_verdict(emission_ratio, cfg) if rated else EMISSION_VERDICT_NA
    sensitivity = _emission_sensitivity(point_op, lamp, cfg)

    index = _weighted_index({
        INDEX_COMPONENT_IA: ia_pct if ia_plan_pct is None else _clamp_score(ia_plan_pct),
        INDEX_COMPONENT_S: s_pct,
        INDEX_COMPONENT_RH: rh_score,
        INDEX_COMPONENT_SCREEN: screen_score,
        INDEX_COMPONENT_EMISSION: emission_score,
    }, index_weights(cfg, is_triode=not own_screen, emission_enabled=emission_enabled),
        bool(cfg.health_renormalize_weights_if_metric_missing))
    if found.out_of_reach or (refs.ia is None and refs.s is None):
        index = None
    return Scores(
        ia_pct=ia_pct, s_pct=s_pct, r_pct=r_pct, k_pct=k_pct, ia_plan_pct=ia_plan_pct,
        rh_score=rh_score, screen_score=screen_score,
        emission_ratio=emission_ratio, emission_score=emission_score, emission_ratio_ref=emission_ratio_ref,
        emission_verdict=cathode,
        emission_sensitivity_ratio=sensitivity.ratio,
        emission_low_sensitivity=bool(emission_enabled and emission_ratio is not None and sensitivity.low),
        index=index, verdict=_verdict(index, cfg, cathode))
