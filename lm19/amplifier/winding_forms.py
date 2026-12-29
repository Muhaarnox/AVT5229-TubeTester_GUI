"""How a cathode feedback winding is stated on a datasheet.

The stage model takes the cathode winding as turns relative to the
ANODE winding (see ``StageCoupling``). Transformer makers print it in
three different ways, and with the third one the load impedance printed
next to it means something else as well. This module converts between
the printed forms and the model's own, so that the user can enter what
the datasheet says.

Pure arithmetic of turns ratios: impedances of windings on one core go
as the square of their turns. No Qt imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from lm19.constants import OHM_PER_KOHM, PERCENT

# ── the forms (contract vocabulary: UI combo data, saved settings) ──
# Cathode turns as a percentage of the ANODE winding turns
# ("cfb = 10 %", "ratio tertiary/primary 6 %").
CATHODE_FORM_ANODE_TURNS = "anode_turns_pct"
# Impedance of the cathode winding in ohms, stated over the same span
# as the load: cathode-to-cathode against anode-to-anode in push-pull,
# the single cathode winding against the single anode winding otherwise.
CATHODE_FORM_IMPEDANCE = "impedance_ohm"
# Cathode turns as a percentage of the WHOLE anode-plus-cathode winding
# ("25 % cathode feedback"). The load printed with it belongs to that
# whole winding too.
CATHODE_FORM_TOTAL_TURNS = "total_turns_pct"
# Order of the forms in a selector: the model's own form first.
CATHODE_FORM_ORDER = (
    CATHODE_FORM_ANODE_TURNS,
    CATHODE_FORM_IMPEDANCE,
    CATHODE_FORM_TOTAL_TURNS,
)
CATHODE_FORMS = frozenset(CATHODE_FORM_ORDER)

# ── module local constants ──
# A cathode winding cannot be the whole winding: the share of the total
# stays below this.
MAX_TOTAL_SHARE_PCT = 99.0


@dataclass(frozen=True)
class CathodeWinding:
    """A cathode winding together with the load it was stated with.

    ``gamma`` is cathode turns over anode turns, ``load_anode_kohm`` the
    impedance of the anode winding alone (anode-to-anode in push-pull).
    The properties give the same winding in every printed form.
    """

    gamma: float
    load_anode_kohm: float

    @property
    def anode_turns_pct(self) -> float:
        return PERCENT * self.gamma

    @property
    def total_turns_pct(self) -> float:
        return PERCENT * self.gamma / (1.0 + self.gamma)

    @property
    def impedance_ohm(self) -> float:
        return self.gamma ** 2 * self.load_anode_kohm * OHM_PER_KOHM

    @property
    def load_tube_kohm(self) -> float:
        """Impedance of the whole anode-plus-cathode winding: the load
        the tube works into."""
        return self.load_anode_kohm * (1.0 + self.gamma) ** 2

    @property
    def beta(self) -> float:
        """Share of the anode-to-cathode swing fed back to the grid."""
        return self.gamma / (1.0 + self.gamma)

    def value_in(self, form: str) -> float:
        """The winding as ``form`` prints it (percent or ohms)."""
        if form == CATHODE_FORM_ANODE_TURNS:
            return self.anode_turns_pct
        if form == CATHODE_FORM_IMPEDANCE:
            return self.impedance_ohm
        if form == CATHODE_FORM_TOTAL_TURNS:
            return self.total_turns_pct
        raise ValueError(f"unknown cathode-winding form {form!r}")

    def load_in(self, form: str) -> float:
        """The load as ``form`` prints it (kOhm): the whole winding for
        the share-of-total form, the anode winding otherwise."""
        if form not in CATHODE_FORMS:
            raise ValueError(f"unknown cathode-winding form {form!r}")
        if form == CATHODE_FORM_TOTAL_TURNS:
            return self.load_tube_kohm
        return self.load_anode_kohm


def resolve_cathode_winding(
    form: str, value: float, load_kohm: float,
) -> CathodeWinding:
    """Cathode winding from the numbers a datasheet prints.

    ``value`` is the winding in ``form`` (percent or ohms), ``load_kohm``
    the load impedance printed next to it. A non-positive ``value``
    means no cathode winding.
    """
    if form not in CATHODE_FORMS:
        raise ValueError(f"unknown cathode-winding form {form!r}")
    if load_kohm <= 0.0:
        raise ValueError(f"load must be positive, got {load_kohm}")
    if value <= 0.0:
        return CathodeWinding(0.0, load_kohm)
    if form == CATHODE_FORM_ANODE_TURNS:
        return CathodeWinding(value / PERCENT, load_kohm)
    if form == CATHODE_FORM_IMPEDANCE:
        return CathodeWinding(
            math.sqrt(value / (load_kohm * OHM_PER_KOHM)), load_kohm)
    if value > MAX_TOTAL_SHARE_PCT:
        raise ValueError(
            "a cathode winding cannot be the whole winding: share of the "
            f"total must not exceed {MAX_TOTAL_SHARE_PCT:g} %, got {value}")
    share = value / PERCENT
    gamma = share / (1.0 - share)
    # the printed load is that of the whole winding
    return CathodeWinding(gamma, load_kohm / (1.0 + gamma) ** 2)


def cathode_winding_at_load(
    gamma: float, form: str, printed_load_kohm: float,
) -> CathodeWinding:
    """The winding of turns ratio ``gamma`` next to a load printed in
    ``form`` — the same turns moved to another load.

    :func:`resolve_cathode_winding` reads a printed winding figure
    against the load; this keeps the turns instead, so in the ohmic form
    the figure of the winding changes with the load. It is what a load
    COMPUTED for a stage has to be written back with: the stage it was
    computed for had these turns.
    """
    if form not in CATHODE_FORMS:
        raise ValueError(f"unknown cathode-winding form {form!r}")
    if printed_load_kohm <= 0.0:
        raise ValueError(f"load must be positive, got {printed_load_kohm}")
    if form == CATHODE_FORM_TOTAL_TURNS:
        return CathodeWinding(
            gamma, printed_load_kohm / (1.0 + gamma) ** 2)
    return CathodeWinding(gamma, printed_load_kohm)
