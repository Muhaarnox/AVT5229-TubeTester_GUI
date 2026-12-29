"""The knee of a sweep of the heater: where the current falls off its plateau.

The classic Miram fit: one line through the space-charge plateau, one through
the branch the emission limits, the knee where they meet. It is what tells how
much heater a cathode has to spare. Curves in, figures out: a test calls it on
the sweep it has just made, the history on the ones it keeps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .constants import EPS, PERCENT

# How far a figure of the emission test is to be trusted: the knee of a
# sweep, and the test as a whole (stored in health JSON, compared
# stringly by the UI — constants, not literals).
KNEE_CONF_OK = "ok"
KNEE_CONF_LOW = "low"
KNEE_CONFIDENCES = frozenset({KNEE_CONF_OK, KNEE_CONF_LOW})

# ── module local constants ──
# A point belongs to the plateau while it stays within this fraction of
# the knee criterion (drop_pct) of the EXTRAPOLATED plateau line. The
# line may tilt (cathode temperature shifts the contact potential, and
# work-function nonuniformity softens the plateau) — which is exactly
# why the drop is measured from the line, not from Ia at nominal.
_PLATEAU_MEMBER_FRACTION = 0.5
# A fitted "plateau" steeper than this many multiples of
# plateau_ia/uh_nom is no plateau at all: such a tube is emission-limited at
# nominal already. One - a current that falls as fast as the heater voltage
# itself - is more than the tilt of a sound tube: 0.5 to 0.7 on the EL84 and
# ECC82 measured so far, against 1.3 to 1.7 on an ECC82 whose emission gives
# out from the nominal heater down.
_PLATEAU_MAX_REL_SLOPE = 1.0
# A cooler cathode acts on a sound tube as a little more bias does, and one
# that gives a small current at a high transconductance loses a larger share
# of it to the same volts. Over the whole of the heater voltage sound tubes
# of five types lost, by their current at 80 % of it, a fifth of the current
# and what one volt of bias takes: 0.27 of it a 6P1P, 0.36 a 6P18P, 0.42 an
# EL84, 1.02 a 6AC7, whose S/Ia is 0.09 to 0.87 1/V. A third over that is the
# most a sound one may lose.
_TILT_OF_ANY_TUBE = 0.35
_BIAS_OF_THE_HEATER_V = 1.25


def plateau_steepest(s_ma_v: Optional[float], ia_ma: Optional[float]) -> float:
    """How steep the plateau of a tube of this transconductance at this
    current may be, in multiples of its own current over the nominal heater
    voltage."""
    if not s_ma_v or not ia_ma or s_ma_v <= 0.0 or ia_ma <= 0.0:
        return _PLATEAU_MAX_REL_SLOPE
    return max(_PLATEAU_MAX_REL_SLOPE,
               _TILT_OF_ANY_TUBE + _BIAS_OF_THE_HEATER_V * s_ma_v / ia_ma)


def _hottest_first(curve: List[Dict]) -> List[Dict]:
    """The points of a sweep that can be used, from the whole heater down."""
    return sorted((p for p in curve if p.get("ia") is not None and p.get("uh") is not None),
                  key=lambda p: -float(p["uh"]))


def _fit_line(pts: List[Dict]) -> Tuple[float, float]:
    """Least-squares ``ia = m*uh + b`` over points (exact for two)."""
    n = len(pts)
    mx = sum(float(p["uh"]) for p in pts) / n
    my = sum(float(p["ia"]) for p in pts) / n
    sxx = sum((float(p["uh"]) - mx) ** 2 for p in pts)
    sxy = sum((float(p["uh"]) - mx) * (float(p["ia"]) - my) for p in pts)
    m = sxy / sxx if sxx > EPS else 0.0
    return m, my - m * mx


def _classify_emission_curve(
    curve: List[Dict], drop_pct: float, steepest: float = _PLATEAU_MAX_REL_SLOPE,
) -> Tuple[List[Dict], List[Dict], Optional[Tuple[float, float]]]:
    """Split a descending sweep into plateau and steep-branch points.

    The first two (hottest) points seed the plateau line; each next point
    joins the plateau while it stays within half the knee criterion of
    the line's extrapolation (refitting as it grows) and does not tilt the
    line past what a plateau may be (``steepest``, of ``plateau_steepest``):
    refitted to whatever came, the line followed a falling curve to its end.
    The first point that falls away — and everything below it, the emission
    branch is monotone — is steep.

    Returns ``(plateau_pts, steep_pts, (m, b))``, or ``(usable, [],
    None)`` when fewer than two usable points exist.
    """
    usable = _hottest_first(curve)
    if len(usable) < 2:
        return usable, [], None
    ref = abs(float(usable[0]["ia"]))
    tol = ref * (drop_pct / PERCENT) * _PLATEAU_MEMBER_FRACTION
    plateau = usable[:2]
    steep: List[Dict] = []
    m, b = _fit_line(plateau)
    most = steepest * ref / max(float(usable[0]["uh"]), EPS)
    for p in usable[2:]:
        if not steep:
            predicted = m * float(p["uh"]) + b
            tilted = _fit_line(plateau + [p])
            if predicted - float(p["ia"]) <= tol and tilted[0] <= max(most, m):
                plateau.append(p)
                m, b = tilted
                continue
        steep.append(p)
    return plateau, steep, (m, b)


def _sweep_needs_extension(
    curve: List[Dict], uh_nom: float, drop_pct: float,
    steepest: float = _PLATEAU_MAX_REL_SLOPE,
) -> bool:
    """Adaptive Miram descent predicate: keep stepping the heater down
    while the steep branch holds fewer than two points AND the curve
    still has a plateau to fall from. A tube that is emission-limited at
    nominal (no plateau) or dead resolves without going deeper."""
    plateau, steep, line = _classify_emission_curve(curve, drop_pct, steepest)
    if line is None:
        return True
    plateau_ia = float(plateau[0]["ia"]) if plateau else 0.0
    if plateau_ia <= EPS or uh_nom <= EPS:
        return False
    if line[0] > steepest * plateau_ia / uh_nom:
        return False
    return len(steep) < 2


@dataclass(frozen=True)
class EmissionKnee:
    """What a sweep of the heater tells of its cathode; empty where it tells
    nothing."""

    uh_knee: Optional[float] = None         # V (A of a heater fed by its current)
    # per cent of the nominal heater, from it down to the knee
    reserve_pct: Optional[float] = None
    # ... or to the end of the sweep, which did not go down to the knee: the
    # reserve is no less than that
    below_range: bool = False
    knee_confidence: Optional[str] = None   # one of KNEE_CONFIDENCES
    plateau_slope_ma_per_v: Optional[float] = None


def _find_emission_knee(
    curve: List[Dict], uh_nom: float, drop_pct: float,
    steepest: float = _PLATEAU_MAX_REL_SLOPE,
) -> EmissionKnee:
    """Locate the space-charge/emission knee — classic Miram two-line fit.

    The knee is the INTERSECTION of two fitted lines — the (possibly
    tilted) space-charge plateau and the emission-limited branch — not a
    threshold crossing: a healthy tube whose plateau merely sags a few
    percent by 80% heater must not read as "knee found".

    Outcomes:
      * >=2 steep points — two-line intersection, confidence "ok"
        (clamped into the bracket between the last plateau and the first
        steep point; needing the clamp demotes confidence to "low");
      * exactly 1 steep point — bracket midpoint, confidence "low";
      * no steep points — ``below_range``: the knee, if any, is deeper
        than the sweep went, the reserve is at least the swept span;
      * no plateau (the "plateau" fit is itself steep) — the tube is
        emission-limited at nominal already: knee at the top point,
        reserve 0, confidence "low".

    A plateau steeper than that of most tubes (``_PLATEAU_MAX_REL_SLOPE``)
    that this one may have (``steepest``) is never told with confidence
    "ok": its own tilt and a cathode that gives out look alike.
    """
    usable = _hottest_first(curve)
    if len(usable) < 2 or uh_nom <= EPS:
        return EmissionKnee()
    plateau_ia = float(usable[0]["ia"])
    if plateau_ia <= EPS:
        return EmissionKnee()
    plateau, steep, line = _classify_emission_curve(curve, drop_pct, steepest)
    m1, b1 = line

    def reserve_down_to(uh: float) -> float:
        return PERCENT * (uh_nom - uh) / uh_nom

    def knee_at(uh: float, confidence: str) -> EmissionKnee:
        return EmissionKnee(uh, reserve_down_to(uh), knee_confidence=confidence, plateau_slope_ma_per_v=m1)

    if m1 > steepest * plateau_ia / uh_nom:
        return knee_at(float(usable[0]["uh"]), KNEE_CONF_LOW)
    doubtful = m1 > _PLATEAU_MAX_REL_SLOPE * plateau_ia / uh_nom
    if not steep:
        return EmissionKnee(None, reserve_down_to(float(usable[-1]["uh"])), below_range=True,
                            knee_confidence=KNEE_CONF_LOW if doubtful else None, plateau_slope_ma_per_v=m1)
    hi_uh = float(plateau[-1]["uh"])   # last (lowest) plateau point
    lo_uh = float(steep[0]["uh"])      # first (highest) steep point
    if len(steep) == 1:
        return knee_at(0.5 * (hi_uh + lo_uh), KNEE_CONF_LOW)
    m2, b2 = _fit_line(steep)
    if m2 - m1 <= EPS:
        # Degenerate: the "steep" points run parallel to the plateau
        # line (offset shelf) — the intersection does not exist, but the
        # bracket does.
        return knee_at(0.5 * (hi_uh + lo_uh), KNEE_CONF_LOW)
    uh_knee = (b1 - b2) / (m2 - m1)
    if lo_uh - EPS <= uh_knee <= hi_uh + EPS:
        return knee_at(uh_knee, KNEE_CONF_LOW if doubtful else KNEE_CONF_OK)
    return knee_at(min(max(uh_knee, lo_uh), hi_uh), KNEE_CONF_LOW)
