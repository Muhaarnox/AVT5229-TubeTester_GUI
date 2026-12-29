"""Load lines of the stages, in the coordinates of their tube.

The ``LoadLine`` protocol every method accepts, a class for each kind of stage,
and the geometry of the line a stage works on.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import (
    Callable, ClassVar, List, Optional, Protocol, Tuple, Union, runtime_checkable,
)

import numpy as np


# ─── Shared linear load-line endpoints + Ia formula ────────────────────

def _linear_endpoints(ub: float, r: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Endpoints of `Ia = (Ub - Ua) / R` line: (0, Ub/R) → (Ub, 0)."""
    ia_max = ub / r if r > 0 else 0.0
    return ((0.0, ia_max), (ub, 0.0))


def _linear_ia_at_ua(ub: float, ua: float, r: float) -> float:
    """Compute Ia (mA) on `Ia = (Ub - Ua) / R`. Returns 0 for r ≤ 0."""
    if r <= 0:
        return 0.0
    return (ub - ua) / r


def line_through(
    point: Tuple[float, float], ra: float,
) -> Callable[[float], float]:
    """The load line of slope -1/``ra`` through ``point`` (anode voltage,
    load current): the load current at an anode voltage, or at an array of
    them. A load of zero holds the current of the point."""
    ua_0, il_0 = point
    if ra <= 0:
        return lambda ua: il_0
    return lambda ua: il_0 - (ua - ua_0) / ra


# ─── Public protocol + concrete load-line classes ─────────────────────

@runtime_checkable
class LoadLine(Protocol):
    """What a method asks of the load of a stage, whatever its kind.

    Attributes:
        ub: Supply voltage, V.
        feedback, feedback_at_rest: What the stage feeds back to its grid (see
            :class:`TransformerLoadLine`); 0 of one that feeds nothing back.
    """

    ub: float
    feedback: float
    feedback_at_rest: bool

    def ia_at_ua(self, ua: float) -> float:
        """Return Ia (mA) at given Ua (V)."""
        ...

    def endpoints(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Return ((ua_start, ia_start), (ua_end, ia_end)) for drawing."""
        ...


@dataclass
class ResistiveLoadLine:
    """Classic resistive load: Ia = (Ub - Ua) / Ra.

    Attributes:
        ub: Supply voltage, V.
        ra: Anode load resistance, kOhm.
    """
    ub: float
    ra: float
    feedback: ClassVar[float] = 0.0
    feedback_at_rest: ClassVar[bool] = False

    def ia_at_ua(self, ua: float) -> float:
        return _linear_ia_at_ua(self.ub, ua, self.ra)

    def endpoints(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return _linear_endpoints(self.ub, self.ra)


@dataclass
class TransformerLoadLine:
    """Transformer-coupled load line with separate DC and AC paths.

    DC load line: Ra_dc = winding resistance (low, tens-hundreds Ohm).
    AC load line: Ra_ac = reflected load (typically kOhm).
    Q-point at intersection of DC load line and tube curve.
    The signal swings along the AC line through the point of the DC line
    with the MEAN current of the cycle: the winding lets no direct voltage
    stand across it but the drop on its own resistance. A curved
    characteristic rectifies, so under a signal that lasts it is not the
    point the tube rests at ("Radiotron Designer's Handbook, 4th ed.",
    Ch. 13 Sect. 2(ii)D, see SOURCES_INDEX.md); for a small signal the two
    are one.

    Attributes:
        ub: Supply voltage, V.
        ra_dc: DC resistance of primary winding, kOhm (typically 0.05-0.5).
        ra_ac: Reflected impedance of load, kOhm (typically 2-10).
        feedback: Share of the anode-to-cathode swing that a cathode
            winding feeds back to the grid (0 = none). Read ONLY by the
            methods that work on measured curves: those curves are
            grid-to-cathode levels, and the drive that reaches a level
            is higher by the cathode voltage. A stage model carries its
            own feedback and ignores this.
        feedback_at_rest: where the fed-back voltage is counted from.
            ``False`` — from the supply: the drive is the grid-to-ground
            voltage. ``True`` — from the rest point: the drive at rest
            IS the grid-to-cathode bias (a cathode follower, whose
            cathode stands tens of volts above ground at rest).
        mean_ma: Mean load current of the signal the stage is taken
            under, mA; ``None`` — that of the rest point.
    """
    ub: float
    ra_dc: float
    ra_ac: float
    feedback: float = 0.0
    mean_ma: Optional[float] = None
    feedback_at_rest: ClassVar[bool] = False

    def under_signal(self, mean_ma: float) -> "TransformerLoadLine":
        """This line under a signal with that mean load current."""
        line = copy.copy(self)
        line.mean_ma = mean_ma
        return line

    def signal_point(
        self, rest: Optional[Tuple[float, float]] = None,
    ) -> Optional[Tuple[float, float]]:
        """The point of the DC line the AC line runs through: that of the
        mean current, else ``rest`` — (anode voltage, load current) of the
        tube at rest."""
        if self.mean_ma is None:
            return rest
        return self.ub - self.ra_dc * self.mean_ma, self.mean_ma

    def ia_at_ua(self, ua: float) -> float:
        return _linear_ia_at_ua(self.ub, ua, self.ra_ac)

    def endpoints(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return _linear_endpoints(self.ub, self.ra_ac)

    def endpoints_dc(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return _linear_endpoints(self.ub, self.ra_dc)


def follower_ac_load(rk: float, rl: float) -> float:
    """Signal load of a cathode follower, kOhm: the cathode resistor in
    parallel with the external load; ``rl`` <= 0 — no external load."""
    if rl <= 0.0:
        return rk
    if rk <= 0.0:
        return 0.0
    return rk * rl / (rk + rl)


class CathodeFollowerLoadLine(TransformerLoadLine):
    """Cathode follower: the load sits in the cathode.

    In the tube's own coordinates (``ua`` — anode to cathode) a follower
    is a stage with a DC path and an AC path, like a transformer stage:

      DC   the cathode resistor: Ia = (Ub - Ua) / Rk sets the rest point;
      AC   Rk in parallel with the external load Rl (fed through a
           capacitor): a line through the rest point.

    The whole output swing comes back to the grid: ``feedback`` is 1,
    counted from the rest point (``feedback_at_rest``) — the bias of a
    follower is its grid-to-cathode voltage at rest, and the drive is
    what the grid moves by against ground.

    Attributes:
        ub: Supply voltage, V.
        rk: Cathode resistor, kOhm.
        rl: External load, kOhm (AC only); 0 — none.
    """

    feedback_at_rest: ClassVar[bool] = True

    def __init__(self, ub: float, rk: float, rl: float) -> None:
        super().__init__(ub, ra_dc=rk, ra_ac=follower_ac_load(rk, rl),
                         feedback=1.0)
        self.rk = rk
        self.rl = rl

    @property
    def load_share(self) -> float:
        """The share of the output power the external load receives: the
        cathode resistor beside it takes the rest. 1 without one: the
        resistor is the load."""
        return self.ra_ac / self.rl if self.rl > 0.0 else 1.0


@dataclass
class PushPullLoadLine:
    """Push-pull load line for transformer-coupled output stage.

    Each tube sees Ra_aa/4 (for matched transformer with center-tapped primary).
    Reflected impedance from "VTADiy — Push-Pull Loadline in Class AB"
    and "Vacuum-tube.eu — Push-Pull Transformer Impedance",
    see SOURCES_INDEX.md.
    The DC load line uses winding resistance; the AC line uses reflected load.

    Attributes:
        ub: Supply voltage, V (B+).
        ra_aa: Anode-to-anode load impedance, kOhm.
        ra_dc: DC winding resistance per half-primary, kOhm (default 0.1).
        feedback: Share of the anode-to-cathode swing that a cathode
            winding feeds back to the grid (0 = none) — see
            ``TransformerLoadLine.feedback``.
    """
    ub: float
    ra_aa: float
    ra_dc: float = 0.1
    feedback: float = 0.0
    feedback_at_rest: ClassVar[bool] = False

    @property
    def ra_per_tube(self) -> float:
        """Ra_aa / 4 — the COMPOSITE load-line slope (exact) and the
        per-tube load in class B (half the primary → (N/2)² reflection).

        In class A each tube individually sees Ra_aa/2 (the partner's
        antiphase current doubles the flux), kinking to Ra_aa/4 when the
        partner cuts off: the joint solve of the pair
        (``circuit_solver._pp_joint_solve_vec``) brings that kink out by
        itself, with this value for the slope of the composite; the line of
        one tube alone is ``pp_working_line_ia``.
        """
        return self.ra_aa / 4.0

    @property
    def ra_class_a(self) -> float:
        """Ra_aa / 2 — per-tube load while the PARTNER still conducts
        (class-A region): the partner's antiphase current doubles the
        flux, so each tube sees half the anode-to-anode impedance. At
        the partner's cutoff (i = 2·Iq) the per-tube load kinks to
        ``ra_per_tube`` (Ra_aa/4). See ``pp_working_line_ia``."""
        return self.ra_aa / 2.0

    def rest_power_mw(self, rest_ma: float) -> float:
        """What the anode of a tube with this current at rest takes: its half
        of the primary drops a part of the supply."""
        return rest_ma * (self.ub - rest_ma * self.ra_dc)

    def ia_at_ua(self, ua: float) -> float:
        return _linear_ia_at_ua(self.ub, ua, self.ra_per_tube)

    def endpoints(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return _linear_endpoints(self.ub, self.ra_per_tube)

    def endpoints_dc(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return _linear_endpoints(self.ub, self.ra_dc)


# ─── Working-line geometry (single source for branches and drawing) ───

def pp_working_line_ia(
    ua: Union[float, np.ndarray], q_ua: float, q_ia: float, ra_aa: float,
) -> np.ndarray:
    """Per-tube PP working-line current Ia(Ua), mA — KINKED trajectory.

    Physics (see PushPullLoadLine.ra_per_tube; from "Vacuum-tube.eu — Push-Pull
    Transformer Impedance", see SOURCES_INDEX.md): while the
    partner conducts (class A, this tube's current below 2·Iq) the tube
    sees ``Z2 = Ra_aa/2``; at the partner's cutoff — kink point
    ``K = (Ua_q − Iq·Z2, 2·Iq)`` — the load flattens to ``Z4 = Ra_aa/4``.
    The straight −1/Z4 line through Q (the naive display path)
    matches this trajectory only at K and asymptotically in class B; its
    middle understates current above Q and overstates it below.

    Of one voltage, or of an array of them; one gives a numpy scalar
    back (cast if the plain-float type is load-bearing). Like the straight
    lines, the formula is NOT clamped at cutoff — beyond ``Ua_q + Iq·Z2`` it
    goes negative, which the sign-change intersection search relies on.

    Degenerate ``ra_aa <= 0`` → constant ``q_ia``, as :func:`line_through`.
    """
    if ra_aa <= 0:
        return q_ia + 0.0 * np.asarray(ua, dtype=float)
    z2 = ra_aa / 2.0
    z4 = ra_aa / 4.0
    kink_ua = q_ua - q_ia * z2
    ua_arr = np.asarray(ua, dtype=float)
    class_a = q_ia - (ua_arr - q_ua) / z2
    class_b = 2.0 * q_ia + (kink_ua - ua_arr) / z4
    return np.where(ua_arr >= kink_ua, class_a, class_b)


def working_line_polyline(
    load_line: "LoadLine",
    q_ua: Optional[float] = None,
    q_ia: Optional[float] = None,
) -> List[Tuple[float, float]]:
    """Vertices (ua, ia) of the circuit's working line for drawing.

    Single source of the line SHAPE:
      - Resistive: the DC line, 2 vertices (Q not needed);
      - Transformer (SE) and cathode follower: the signal line through
        Q — under a signal the point of its mean current — with slope
        −1/Ra_ac, 2 vertices (requires Q — [] without it);
      - Push-Pull: the kinked per-tube trajectory, 3 vertices
        [(0, ia_top), (kink_ua, 2·Iq), (cutoff_ua, 0)] — same geometry
        as ``pp_working_line_ia`` (equivalence is pinned). Degenerate
        Iq <= 0 → plain −1/Z4 line through (Ua_q, 0). If the kink lies
        left of ua=0 (huge Iq·Z2), the class-A segment is truncated at
        ua=0 and only 2 vertices are returned.

    Returns [] when the line is undefined (missing Q for Q-dependent
    circuits, non-positive impedances) — callers hide the overlay.
    """
    if isinstance(load_line, PushPullLoadLine):
        if q_ua is None or q_ia is None or load_line.ra_aa <= 0:
            return []
        z2 = load_line.ra_class_a
        z4 = load_line.ra_per_tube
        if q_ia <= 0:
            # Both tubes biased at cutoff: pure class-B line through Q.
            return [(0.0, q_ua / z4), (q_ua, 0.0)]
        kink_ua = q_ua - q_ia * z2
        cutoff_ua = q_ua + q_ia * z2
        if kink_ua <= 0.0:
            # Kink beyond the plot: class-A segment alone spans ua >= 0.
            return [(0.0, q_ia + q_ua / z2), (cutoff_ua, 0.0)]
        ia_top = 2.0 * q_ia + kink_ua / z4
        return [(0.0, ia_top), (kink_ua, 2.0 * q_ia), (cutoff_ua, 0.0)]
    if isinstance(load_line, TransformerLoadLine):
        if q_ua is None or q_ia is None or load_line.ra_ac <= 0:
            return []
        ra_ac = load_line.ra_ac
        ua, ia = load_line.signal_point((q_ua, q_ia))
        return [(0.0, ia + ua / ra_ac), (ua + ia * ra_ac, 0.0)]
    if load_line.ra <= 0 or load_line.ub <= 0:
        return []
    return list(load_line.endpoints())
