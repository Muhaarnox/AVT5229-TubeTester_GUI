"""The second tube of a push-pull pair made of two, and whether the two
make a pair at all.

Which tube it is, only the user says. A pair whose second tube is not
chosen, is off the plots or is the analysed tube itself has no figures — and
least of all those of a matched pair, which it is not. Both screens of a pair
are fed from one supply: a tube measured at another screen voltage has no
curves at the voltage of this one, and is not computed in its place.

One answer for whatever computes a pair: the analysis and the line on the
plot, the optimizer, the load sweep.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from lm19.amplifier.tube_curves import screen_slice
from lm19.constants import (
    SCREEN_ON_ANODE_TOLERANCE_V,
    TOPOLOGY_TRIODE_CONNECTED,
    UG2_ZONE_TOLERANCE,
)
from lm19.label_formats import as_set, tracked_screen_text
from lm19.measurements import connection_shown_by
from lm19.plotting.grids import has_screen, screen_levels, tracking_offset

if TYPE_CHECKING:
    from lm19.amp_result import AmpParams


@dataclass(frozen=True)
class PairRefusal:
    """Why two tubes make no pair: the code of the reason and the figures
    its text names."""

    code: str
    figures: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ScreenFeed:
    """What fed the screen of a measured tube at the points a stage reads:
    a supply of its own, at these voltages, or the anode it went along
    with, that far from it."""

    levels: Tuple[float, ...] = ()
    from_anode: Optional[float] = None

    def at(self, ua: float) -> Optional[float]:
        """The voltage of the screen with the anode at ``ua``; ``None`` —
        the points read hold several levels, and no one of them."""
        if self.from_anode is not None:
            return ua + self.from_anode
        return self.levels[0] if len(self.levels) == 1 else None

    def text(self) -> str:
        """Where the screen stood, for a message: every level of several, for
        the one looked for may lie between two of them."""
        if self.from_anode is not None:
            return tracked_screen_text(self.from_anode)
        return ", ".join(as_set(volts) for volts in sorted(self.levels)) + " V"


def points_of_tube_b(points: List[Dict],
                     params: "AmpParams") -> Optional[List[Dict]]:
    """The points of the second tube of the stage of ``params``: those of
    the series named and of no other — a series taken for it in its absence
    would be computed as that tube without a word. Empty where there is no
    second tube: none is named, the one named is not among ``points``, or it
    is the analysed tube, which makes no pair with itself. ``None`` — the
    stage is no pair of two tubes."""
    if not params.two_tubes:
        return None
    sid = params.pp_tube_b_sid
    if sid is None or sid == (params.series_id or 0):
        return []
    return [p for p in points if p.get("series_id") == sid]


def screen_feed(points: List[Dict], ug2_filter: Optional[float],
                mode: Optional[str] = None) -> Optional[ScreenFeed]:
    """What fed the screen of a tube at the points a stage asked at the
    level ``ug2_filter`` reads of it — all of them where the level holds
    none, as the analysis takes them. ``mode`` — the mode of its run where
    the points do not carry it. ``None`` — a tube without a screen."""
    if not has_screen(points, mode):
        return None
    if (mode or connection_shown_by(points)) == TOPOLOGY_TRIODE_CONNECTED:
        return ScreenFeed(from_anode=tracking_offset(points))
    return ScreenFeed(levels=tuple(screen_levels(
        screen_slice(points, ug2_filter) or points)))


def _fed_alike(one: ScreenFeed, other: ScreenFeed) -> bool:
    if one.from_anode is not None and other.from_anode is not None:
        return (abs(one.from_anode - other.from_anode)
                <= SCREEN_ON_ANODE_TOLERANCE_V)
    if one.from_anode is not None or other.from_anode is not None:
        return False

    def among(level: float, levels: Tuple[float, ...]) -> bool:
        return any(abs(level - near) <= UG2_ZONE_TOLERANCE for near in levels)

    return (all(among(level, other.levels) for level in one.levels)
            and all(among(level, one.levels) for level in other.levels))


def screens_apart(
    one: Optional[ScreenFeed], other: Optional[ScreenFeed],
) -> Optional[Tuple[ScreenFeed, ScreenFeed]]:
    """The feeds of the screens of two tubes that were not fed alike, as
    those of a pair are: at the same voltage, as closely as the analysis
    tells two levels apart, or both from the anode at the same distance.
    ``None`` — they were, or one of the tubes has no screen and takes
    nothing of the supply."""
    if one is None or other is None or _fed_alike(one, other):
        return None
    return one, other
