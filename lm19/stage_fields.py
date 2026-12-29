"""What the fields of the amplifier panel hold of a stage.

A tool that offers a stage offers it for these fields, and between two steps
of a field there is no stage the panel can show. A search that goes over any
figures finds its best where the figures of its method break — at a swing that
just takes one more measured level in, a hundredth of a volt from one that does
not: the stage it offered was computed, the one the panel then made of it was
another, or none.

So a search goes over the stages the fields hold, and the figures of a point are
those of the point as the panel will have it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from lm19.amplifier.winding_forms import (
    CATHODE_FORM_ANODE_TURNS,
    CATHODE_FORM_IMPEDANCE,
    CathodeWinding,
    cathode_winding_at_load,
    resolve_cathode_winding,
)

# A figure within this share of a step of one is that step: 5.95 is stored a
# hair short of itself, and what is computed from it comes back another hair off.
_AT_THE_STEP = 1e-6


def _down(value: float, decimals: int) -> float:
    """The highest figure of ``decimals`` places not above ``value``."""
    scale = 10 ** decimals
    return round(math.floor(value * scale + _AT_THE_STEP) / scale, decimals)


def _nearest(value: float, decimals: Optional[int],
             within: Optional[Tuple[float, float]] = None) -> float:
    """The figure a field of ``decimals`` places holds nearest to ``value``,
    inside the range asked for: rounded out of it, a bias would stand past the
    last level the tube was measured at."""
    if decimals is None:
        return value
    held = round(value, decimals)
    if within is not None:
        low, high = sorted(within)
        held = max(held, -_down(-low, decimals))
        held = min(held, _down(high, decimals))
    return held


@dataclass(frozen=True)
class StageFields:
    """The places after the point each field of the panel holds; ``None`` —
    any figure (a search with no panel behind it)."""

    ub: Optional[int] = None
    ug1: Optional[int] = None
    ug2: Optional[int] = None
    load: Optional[int] = None
    swing: Optional[int] = None
    winding: Optional[int] = None
    # The highest load the field takes, kOhm.
    load_most: float = math.inf
    # The form the cathode winding, and the load beside it, are entered in
    # (``CATHODE_FORMS``): in one of them the field of the load holds the
    # impedance of the whole winding, not of that of the anode.
    form: str = CATHODE_FORM_ANODE_TURNS

    def supply_at(self, ub: float,
                  within: Optional[Tuple[float, float]] = None) -> float:
        return _nearest(ub, self.ub, within)

    def bias_at(self, ug1: float,
                within: Optional[Tuple[float, float]] = None) -> float:
        return _nearest(ug1, self.ug1, within)

    def screen_at(self, ug2: float,
                  within: Optional[Tuple[float, float]] = None) -> float:
        return _nearest(ug2, self.ug2, within)

    def load_at(self, load_anode_kohm: float, gamma: float = 0.0,
                within: Optional[Tuple[float, float]] = None) -> float:
        """The impedance of the anode winding nearest to the one given that
        the field of the load can hold beside a cathode winding of ``gamma``
        turns to one of the anode."""
        if self.load is None:
            return load_anode_kohm

        def printed(load: float) -> float:
            return CathodeWinding(gamma, load).load_in(self.form)

        held = _nearest(
            min(printed(load_anode_kohm), self.load_most), self.load,
            None if within is None else (
                printed(min(within)), min(printed(max(within)), self.load_most)))
        return cathode_winding_at_load(gamma, self.form, held).load_anode_kohm

    def swing_at(self, half_swing: float) -> float:
        """The widest swing the field holds not wider than the one given: the
        next one up may take the grid where the tube was not measured."""
        return (half_swing if self.swing is None
                else _down(half_swing, self.swing))

    def holds_the_swing(self, half_swing: float) -> bool:
        return (self.swing is None
                or abs(self.swing_at(half_swing) - half_swing)
                <= _AT_THE_STEP / 10 ** self.swing)

    def winding_at(self, gamma: float) -> float:
        """The turns of a cathode winding nearest to ``gamma`` its field can
        hold. In ohms the field follows the load, and a tenth of an ohm of it
        is no other winding: any turns."""
        if (self.winding is None or gamma <= 0.0
                or self.form == CATHODE_FORM_IMPEDANCE):
            return gamma
        # (the load does not tell on a share of turns)
        value = round(CathodeWinding(gamma, 1.0).value_in(self.form), self.winding)
        return resolve_cathode_winding(self.form, value, 1.0).gamma
