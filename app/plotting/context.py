"""What the drawings of all the plots go by."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence, Set

from lm19.constants import UA_CLUSTER_THR, UG1_CLUSTER_THR, UG2_CLUSTER_THR


@dataclass
class RendererContext:
    """How the points of a measurement are read into curves: which series are of
    no screen level of their own — a triode, a screen that follows the anode —
    (``track_sids``) and how far apart the readings of one level may stand,
    volts."""

    track_sids: Set[int] = field(default_factory=set)
    ua_cluster_thr: float = UA_CLUSTER_THR
    ug1_cluster_thr: float = UG1_CLUSTER_THR
    ug2_cluster_thr: float = UG2_CLUSTER_THR

    def at_no_level(self, points: Sequence[Dict]) -> bool:
        """True if every point belongs to a series that is of no screen level.

        The lamp of the selector has no say in it: picking a triode after a
        pentode scan bypassed the Ug2 slice filter — every screen level
        then averaged into one Ia(Ua, Ug1) grid and the maps reported
        plausible but wrong Gm/Rp. It is resolved from the data by the
        manager of the plots (a true-triode scan is always among them).
        """
        if not self.track_sids:
            return False
        return all(p.get("series_id", 0) in self.track_sids for p in points)
