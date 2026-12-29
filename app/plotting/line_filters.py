"""What the filters of the line plots leave in sight.

Three lists choose what the 2D, Transfer and Curves plots show: the tubes,
the screen levels and - on the Transfer plot - the anode voltages. A curve is
in sight while every one of them leaves it, whichever was touched last: a
filter that showed and hid the items by itself brought back what another had
hidden.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, FrozenSet, List, Optional, Sequence, Tuple

from lm19.curve_data import CURVE_UA, CurveData

if TYPE_CHECKING:
    from app.plotting.curve_labels import LabelAsk

# The values a list leaves ticked, and how far from one of them a curve may
# stand and be of it, volts.
Ticked = Tuple[Tuple[float, ...], float]


def is_ticked(value: float, ticked: Optional[Ticked]) -> bool:
    return ticked is None or any(abs(value - v) <= ticked[1] for v in ticked[0])


@dataclass
class LineFilters:
    """What each of the lists leaves ticked; ``None`` - it was not asked yet,
    and leaves everything."""

    series: Optional[FrozenSet[int]] = None
    screens: Optional[Ticked] = None
    anodes: Optional[Ticked] = None

    def keeps_series(self, series_id: int) -> bool:
        return self.series is None or series_id in self.series

    def keeps_screen(self, level: Optional[float]) -> bool:
        """The list of the screen levels leaves this one in sight. A tube
        whose curves are of no screen level - a triode, a screen that follows
        the anode - is not its to hide."""
        return level is None or is_ticked(level, self.screens)

    def keeps_anode(self, ua: Optional[float]) -> bool:
        return ua is None or is_ticked(ua, self.anodes)

    def keeps_ask(self, ask: "LabelAsk") -> bool:
        return (self.keeps_series(ask.series_id) and self.keeps_screen(ask.ug2_key)
                and self.keeps_anode(ask.ua_key))

    def curves_in_sight(self, curves: Sequence[CurveData],
                        are_slices: bool = False) -> List[CurveData]:
        """The curves a marker may read; ``are_slices`` - each is taken at one
        anode voltage, which its filter knows it by."""
        return [curve for curve in curves
                if self.keeps_series(curve.extra.get("series_id", 0))
                and self.keeps_screen(curve.screen_level)
                and self.keeps_anode(float(curve.extra[CURVE_UA][0]) if are_slices else None)]
