"""The protocol of a match: what "matched" means in the amplifier the tubes go
into.

It decides which measurements make a pool, by which figures the tubes of it
are compared, and which two of them may stand in one group at all.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Tuple

from .analysis import slope_share
from .constants import PERCENT, TOPOLOGY_PENTODE
from .match_records import (
    SERVO_OF_THE_KEY,
    Conditions,
    TubeRecord,
    _compared,
    _conditions_key,
)
from .match_result import EMPTY_GATE_LIMIT, EMPTY_GATE_UNKNOWN, EMPTY_OTHER_TARGET

# ── Matching protocols ───────────────────────────────────────────────
# What "matched" means depends on how the buyer's amplifier biases its
# tubes (theory sources: external_sources/theory/, aiken/apex/tubesound):
#   strict          — conservative default: servo and fixed-bias runs
#                     never mix (exact conditions-key equality).
#   shared_bias     — ONE bias adjustment feeds both tubes: they must
#                     draw the same current at the SAME grid voltage, so
#                     the Ia term uses the plan-point current and pairs
#                     whose predicted quiescent-current imbalance exceeds
#                     the gate are incomparable (inf BEFORE selection —
#                     the algorithm then picks the next-best candidates).
#   individual_bias — each tube has its own bias adjustment: the operator
#                     dials DC balance regardless of bias spread, so Ia
#                     carries no weight and matching ranks S (and R) at
#                     the reference current; a tube whose bias shift
#                     exceeds the amp's adjustment range cannot be biased
#                     there at all and is incomparable.
MATCHING_PROTOCOL_STRICT = "strict"
MATCHING_PROTOCOL_SHARED = "shared_bias"
MATCHING_PROTOCOL_INDIVIDUAL = "individual_bias"
# protocol semantics follow "Aiken — The Last Word On Biasing",
# "Apex Tube Matching" and "TubeSound — Tube Matching with a Tube
# Tester", see SOURCES_INDEX.md
MATCHING_PROTOCOLS = (
    MATCHING_PROTOCOL_STRICT,
    MATCHING_PROTOCOL_SHARED,
    MATCHING_PROTOCOL_INDIVIDUAL,
)
DEFAULT_MATCHING_PROTOCOL = MATCHING_PROTOCOL_STRICT
# The bias-servo flag of a pool that holds runs with and without the
# servo — shared bias pools both at one operating point. Neither True nor
# False: such a pool is neither of the two kinds.
SERVO_AND_FIXED = None

# ── module local constants ──
# Two servo runs were taken at one current when the servo sought the same:
# one reference gives one figure, two baselines of single lamps two. A
# difference of a per cent shifts S by half of one.
_SAME_TARGET = 0.01
# Of a record that does not keep what the servo sought the current it reached
# tells: it stands off that by what the servo is content with.
_SAME_REACHED = 0.05


# ── Who is in the pool ───────────────────────────────────────────────

def _conditions_compatible(key: Tuple, conditions: Tuple, protocol: str) -> bool:
    """Protocol-aware pool membership test.

    strict: exact 5-tuple equality — servo runs only match servo runs.
    shared_bias: the operating point (ua, plan ug1, ug2, ug2_mode) must
        match; the bias-servo flag is ignored — plan-point currents make
        the two run kinds comparable.
    individual_bias: the operating point must match AND the entry must be
        a servo run (only servo runs sit at the reference current where S
        values are comparable).
    """
    if protocol == MATCHING_PROTOCOL_STRICT:
        return key == conditions
    if key[:SERVO_OF_THE_KEY] != conditions[:SERVO_OF_THE_KEY]:
        return False
    if protocol == MATCHING_PROTOCOL_INDIVIDUAL:
        return bool(key[SERVO_OF_THE_KEY])
    return True


def servo_of_pool(keys: Iterable[Tuple]) -> Optional[bool]:
    """The bias-servo flag of a pool of measurements whose keys of
    conditions are ``keys``: True — servo runs only, False — fixed-bias
    runs only (and no run at all), ``SERVO_AND_FIXED`` — both."""
    kinds = {bool(key[SERVO_OF_THE_KEY]) for key in keys}
    if len(kinds) > 1:
        return SERVO_AND_FIXED
    return kinds.pop() if kinds else False


# ── What the tubes of it are compared by ─────────────────────────────

def _weights_for_protocol(weights: Dict[str, float],
                          protocol: str) -> Dict[str, float]:
    """individual_bias: Ia carries no information (the operator dials DC
    balance per tube) — its weight is zero, and where nothing else was
    weighed the slope is."""
    if protocol != MATCHING_PROTOCOL_INDIVIDUAL:
        return weights
    w = {**weights, "ia": 0.0}
    if w.get("s", 0.0) + w.get("r", 0.0) <= 0:
        w["s"] = 1.0
    return w


def _at_the_plan_bias(records: List[TubeRecord],
                      protocol: str) -> List[TubeRecord]:
    """shared_bias: ONE grid voltage feeds both tubes, so what is compared
    is what each of them is at the plan bias. A fixed-bias run was measured
    there. A servo run knows its current there — its op Ia sits at the
    reference by construction and would fake a perfect match — but its S
    and R are those at the reference current: compared as they are, one and
    the same tube tested both ways stood several per cent apart. They are
    brought to the current at the plan bias (and marked ``brought``): S by
    ``slope_share`` of the two currents; R so that S x R, the amplification
    factor of a triode, stays, and against the current for a pentode with a
    screen supply of its own. Records keep their identity. Legacy servo
    entries without a plan current keep op Ia but are excluded pairwise by
    the protocol gate (never matched silently).
    """
    if protocol != MATCHING_PROTOCOL_SHARED:
        return records
    out = []
    for r in records:
        if r.ia_plan is None or r.ia_plan == r.ia:
            out.append(r)
            continue
        if not r.ia or r.ia_plan <= 0:
            out.append(replace(r, ia=r.ia_plan))
            continue
        share = r.ia_plan / r.ia
        slope = slope_share(share)
        mode = _conditions_key(r.entry or {}).ug2_mode
        out.append(replace(
            r, ia=r.ia_plan, brought=True,
            s=None if r.s is None else r.s * slope,
            r=None if r.r is None else (
                r.r / share if mode == TOPOLOGY_PENTODE else r.r / slope)))
    return out


# ── Two tubes in one amplifier ───────────────────────────────────────

def predicted_iq_imbalance_ma(a: TubeRecord, b: TubeRecord) -> Optional[float]:
    """Predicted quiescent-current imbalance in a shared-bias amplifier.

    With one common grid voltage the two tubes settle at their plan-point
    currents, so the imbalance is directly |ia_plan(a) − ia_plan(b)| —
    the same quantity as |Δbias_a − Δbias_b|·S̄ but observed, not
    estimated. None when either plan current is unknown (legacy servo
    entry without ``raw.ia_plan_ma``).
    """
    if a.ia_plan is None or b.ia_plan is None:
        return None
    return abs(a.ia_plan - b.ia_plan)


def tube_iq_imbalance_ma(a: TubeRecord, b: TubeRecord) -> Optional[float]:
    """The predicted imbalance of two tubes: of tubes compared section
    by section — the larger one of their sections; unknown when it is
    unknown for any of them."""
    figures = [predicted_iq_imbalance_ma(one, other)
               for _an, one, other in _compared(a, b)]
    if not figures or any(figure is None for figure in figures):
        return None
    return max(figures)


def _brought_apart(a: TubeRecord, b: TubeRecord) -> bool:
    """Whether the bias servo brought two tubes to different currents: S
    and R of the one are then those of another operating point."""
    if not (a.servo and b.servo):
        return False
    one, other, within = a.servo_target, b.servo_target, _SAME_TARGET
    if one is None or other is None:
        one, other, within = a.ia, b.ia, _SAME_REACHED
    if one is None or other is None:
        return False
    return abs(one - other) > within * max(one, other)


@dataclass(frozen=True)
class Gate:
    """What a protocol lets two tubes of a pool stand in one group by.

    It is asked BEFORE the selection (a blocked pair turns to inf in the
    distance matrix, so the grouping algorithm walks on to the next-best
    candidates instead of post-filtering).

    shared_bias: both plan currents must be known; predicted δIq above
        ``max_iq_imbalance_pct`` (percent of the pair's mean plan
        current) is incomparable. 0 disables the δIq gate.
    individual_bias: both bias shifts must be known and each must fit the
        amplifier's bias-adjustment authority ``bias_adjust_limit_v``
        (absolute volts; 0 disables the range gate).
    strict and individual_bias: two servo runs must have been brought to
        one current. (shared_bias compares the tubes at the plan bias,
        wherever the servo took them.)
    """

    protocol: str
    max_iq_imbalance_pct: float = 0.0
    bias_adjust_limit_v: float = 0.0

    @classmethod
    def of_the_pool(cls, protocol: str, max_iq_imbalance_pct: float, bias_adjust_range_pct: float,
                    conditions: Optional[Conditions]) -> "Gate":
        """The gate of a pool taken at *conditions*. The authority over the
        bias is a share of the PLAN bias of the pool — common to all its
        tubes by the making of the key, so one limit serves them all."""
        limit_v = (bias_adjust_range_pct / PERCENT * abs(conditions.ug1)
                   if bias_adjust_range_pct > 0 and conditions is not None else 0.0)
        return cls(protocol, max_iq_imbalance_pct, limit_v)

    def refusal(self, a: TubeRecord, b: TubeRecord) -> Optional[str]:
        """Why two tubes are not let through: what refuses the first of the
        sections they are compared by — every one has to pass, both systems
        of a tube sit in the same amplifier. None — they are."""
        for _an, one, other in _compared(a, b):
            refusal = self._refusal_of_one(one, other)
            if refusal is not None:
                return refusal
        return None

    def lets_through(self, a: TubeRecord, b: TubeRecord) -> bool:
        return self.refusal(a, b) is None

    def _refusal_of_one(self, a: TubeRecord, b: TubeRecord) -> Optional[str]:
        """``EMPTY_GATE_UNKNOWN`` — the figure it judges by is not known;
        ``EMPTY_GATE_LIMIT`` — the figure is beyond the limit;
        ``EMPTY_OTHER_TARGET`` — the servo brought the two to different
        currents."""
        if self.protocol == MATCHING_PROTOCOL_SHARED:
            diq = predicted_iq_imbalance_ma(a, b)
            if diq is None:
                return EMPTY_GATE_UNKNOWN
            mean_ia = 0.5 * (a.ia_plan + b.ia_plan)
            if (self.max_iq_imbalance_pct > 0 and mean_ia > 0
                    and diq > self.max_iq_imbalance_pct / PERCENT * mean_ia):
                return EMPTY_GATE_LIMIT
            return None
        if _brought_apart(a, b):
            return EMPTY_OTHER_TARGET
        if self.protocol == MATCHING_PROTOCOL_INDIVIDUAL:
            for r in (a, b):
                if r.bias_shift is None:
                    return EMPTY_GATE_UNKNOWN
                if 0 < self.bias_adjust_limit_v < abs(r.bias_shift):
                    return EMPTY_GATE_LIMIT
        return None
