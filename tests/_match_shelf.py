"""Four double triodes with the figures of both sections, as the stored
records of a Health test: what the tests of matching pick pairs from. And the
distance of two of them, and of two families of curves, by its definition,
apart from the program."""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from lm19.constants import TOPOLOGY_TRIODE
from lm19.quality import AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B
from lm19 import match_records, tube_matching
from lm19.tube_matching import (
    DEFAULT_MATCHING_PROTOCOL,
    DEFAULT_SECTION_MODE,
    DEFAULT_WEIGHTS_TRIODE,
    MATCH_USE_LATEST,
    TubeRecord,
)

WEIGHTS = dict(DEFAULT_WEIGHTS_TRIODE)
# (Ia mA, S mA/V, R kOhm) of the two sections of four double triodes.
# A and B mirror each other: their means are the same tube, their
# sections two different ones. C stands next to A on the first section
# and next to B on the second; D the other way round.
SHELF: Dict[str, Tuple[Tuple[float, float, float],
                       Tuple[float, float, float]]] = {
    "A": ((7.0, 4.2, 8.6), (9.0, 5.4, 7.0)),
    "B": ((9.0, 5.4, 7.0), (7.0, 4.2, 8.6)),
    "C": ((7.2, 4.3, 8.4), (7.3, 4.4, 8.3)),
    "D": ((9.3, 5.6, 6.8), (9.2, 5.5, 6.9)),
}
UA_V, UG1_V = 250.0, -8.0
PERCENT = 100.0


def shelf_entry(lamp: str, an: Optional[int], figures: Tuple[float, float, float],
                when: str = "", mode: str = TOPOLOGY_TRIODE,
                ua: float = UA_V, **more: object) -> Dict:
    ia, s, r = figures
    conditions = {"ua": ua, "ug1": UG1_V, "ug2": 0.0, "ug2_mode": mode}
    if an is not None:
        conditions["an"] = an
    conditions.update(more.pop("conditions", {}))
    health = {"raw": {"ia_op": ia}, "index": 90.0}
    health.update(more.pop("health", {}))
    return {"lamp_id": lamp, "tube_type": "6N1P",
            "timestamp": when or f"2026-03-0{an or 1}T10:00:00",
            "conditions": conditions, "srk": {"s": s, "r": r},
            "health": health}


def shelf() -> List[Dict]:
    """Both sections of the four tubes; the second section of each was
    measured a day after the first."""
    return [shelf_entry(lamp, an, SHELF[lamp][an - 1])
            for lamp in SHELF for an in (1, 2)]


def means_of(samples: Iterable[Tuple[float, float, float]]) -> Tuple[float, ...]:
    samples = list(samples)
    return tuple(sum(sample[i] for sample in samples) / len(samples)
                 for i in range(3))


def distance(one: Sequence[float], other: Sequence[float],
             weights: Optional[Dict[str, float]] = None) -> float:
    """The distance of two measurements, by the definition: the
    difference of each figure as a share of its mean over the two, the
    shares weighted and summed in squares, the root in per cent."""
    weights = weights or WEIGHTS
    total = sum(weight * (2.0 * (a - b) / (a + b)) ** 2 for weight, a, b in zip(
        (weights["ia"], weights["s"], weights["r"]), one, other))
    return PERCENT * math.sqrt(total)


# What a class of the stage holds important: its working point, all of the
# curve, or something between the two.
IMPORTANCE: Dict[str, Callable[[float], float]] = {
    AMP_CLASS_A: lambda ma: ma, AMP_CLASS_AB: math.sqrt, AMP_CLASS_B: lambda ma: 1.0}
_STEP_V = 1.0


def _reads(curve: Sequence[Dict], ua: float) -> float:
    """The current of a curve at an anode voltage inside it, along the
    straight line between the two points around."""
    for left, right in zip(curve, curve[1:]):
        if ua <= right["ua"]:
            share = (ua - left["ua"]) / (right["ua"] - left["ua"])
            return left["ia"] + share * (right["ia"] - left["ia"])
    return curve[-1]["ia"]


def distance_of_curves(one: Sequence[Dict], other: Sequence[Dict], amp_class: str) -> float:
    """The distance of two families of curves, by the definition: volt by
    volt along every curve both have, over the anode voltages both cover, the
    difference of the two currents in squares, each by its importance; the
    root of their mean as a share of the mean current, in per cent."""
    def curves(family: Sequence[Dict]) -> Dict[Tuple[float, float], List[Dict]]:
        found: Dict[Tuple[float, Optional[float]], List[Dict]] = {}
        for point in sorted(family, key=lambda point: point["ua"]):
            found.setdefault((point["ug1"], point.get("ug2")), []).append(point)
        return found

    of_one, of_other = curves(one), curves(other)
    weight = squares = current = 0.0
    for key in of_one.keys() & of_other.keys():
        first, second = of_one[key], of_other[key]
        ua = max(first[0]["ua"], second[0]["ua"])
        while ua <= min(first[-1]["ua"], second[-1]["ua"]):
            a, b = _reads(first, ua), _reads(second, ua)
            important = IMPORTANCE[amp_class]((a + b) / 2)
            weight += important
            squares += important * (a - b) ** 2
            current += important * (a + b) / 2
            ua += _STEP_V
    return PERCENT * math.sqrt(squares / weight) / (current / weight)


def mean_of(lamp: str) -> Tuple[float, ...]:
    return means_of(SHELF[lamp])


def select_measurements(entries: List[Dict], use: str = MATCH_USE_LATEST, sections: str = DEFAULT_SECTION_MODE,
                        conditions: Optional[Tuple] = None, protocol: str = DEFAULT_MATCHING_PROTOCOL) -> List[TubeRecord]:
    """The records a match goes by, one for each tube, as it takes them: of a
    tube and a section one measurement, of its sections what the mode asks."""
    taken = tube_matching._one_per_section(entries, use=use, conditions=conditions, protocol=protocol)
    return match_records._whole_tubes(match_records._sections_taken(taken, sections), sections)
