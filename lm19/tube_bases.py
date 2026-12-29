"""Tube bases: which pins a base has and where each one sits.

Pins are numbered clockwise in a view from below — the pin side — the
way datasheets draw a base. Angles are degrees clockwise from 12 o'clock
with the base's reference mark at 12: the gap of a miniature base (noval,
B7G) between its last pin and pin 1, the key of an octal spigot, the
locating pip of a rimlock skirt, the bayonet pin on the shell of a jumbo
four-pin base (between its pins 2 and 3). A UX4 base has no mark; its two
heavy filament pins sit at the bottom. A septar (seven pins sealed into
the glass of the bulb) has none either: its heavy cathode pin 4 sits at
12. The pins of a jumbo base are all of one size.

A drawing may turn the whole base (it puts the heater pins at the bottom)
and may mirror it for a view from above; both keep the numbering intact.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Tuple

# ── base codes (the catalogue and the panel description use these) ──
BASE_NOVAL = "noval"
BASE_OCTAL = "octal"
BASE_B7G = "b7g"
BASE_RIMLOCK = "rimlock"
BASE_UX4 = "ux4"
BASE_JUMBO4 = "jumbo4"
BASE_SEPTAR = "septar"

# ── what marks the reference position of a base ──
MARK_GAP = "gap"
MARK_SPIGOT_KEY = "spigot_key"
MARK_RIM_PIP = "rim_pip"
MARK_BAYONET = "bayonet"
MARK_NONE = "none"
MARKS = frozenset({MARK_GAP, MARK_SPIGOT_KEY, MARK_RIM_PIP, MARK_BAYONET, MARK_NONE})

# ── module local constants ──
_FULL_TURN_DEG = 360.0
_NOVAL_PITCH_DEG = 36.0          # ten positions, one of them the gap
_B7G_PITCH_DEG = 45.0            # eight positions, one of them the gap
_EIGHT_PIN_PITCH_DEG = 45.0      # octal and rimlock: eight pins, no gap
# a four-pin base: plate and grid on top, the two filament pins below
_FOUR_PIN_ANGLES_DEG = {1: 225.0, 2: 315.0, 3: 45.0, 4: 135.0}
_FOUR_PIN_HEAVY = frozenset({1, 4})
# a septar: the dimensioned bottom view of RCA 829B (7-63), outline
# 92CM-6397R5, https://frank.pocnet.net/sheets/049/8/829B.pdf -- pins 7 and
# 1 at 26 degrees either side of the line opposite pin 4, then 52, 51 and
# 51 degrees on to pin 4; pin 4, the cathode, is the heavy one
_SEPTAR_ANGLES_DEG = {4: 0.0, 5: 51.0, 6: 102.0, 7: 154.0, 1: 206.0, 2: 258.0,
                      3: 309.0}
_SEPTAR_HEAVY = frozenset({4})


@dataclass(frozen=True)
class BaseGeometry:
    """Where the pins of one base sit, in the bottom view."""

    angles: Dict[int, float]       # pin number -> degrees from the mark
    mark: str                      # one of MARKS
    heavy_pins: FrozenSet[int]     # drawn larger (UX4 filament, septar cathode)

    @property
    def pins(self) -> Tuple[int, ...]:
        return tuple(sorted(self.angles))


def _evenly(count: int, pitch: float, first: float) -> Dict[int, float]:
    return {n: (first + pitch * (n - 1)) % _FULL_TURN_DEG
            for n in range(1, count + 1)}


BASE_GEOMETRY: Dict[str, BaseGeometry] = {
    BASE_NOVAL: BaseGeometry(_evenly(9, _NOVAL_PITCH_DEG, _NOVAL_PITCH_DEG),
                             MARK_GAP, frozenset()),
    BASE_B7G: BaseGeometry(_evenly(7, _B7G_PITCH_DEG, _B7G_PITCH_DEG),
                           MARK_GAP, frozenset()),
    BASE_OCTAL: BaseGeometry(_evenly(8, _EIGHT_PIN_PITCH_DEG,
                                     _EIGHT_PIN_PITCH_DEG / 2),
                             MARK_SPIGOT_KEY, frozenset()),
    BASE_RIMLOCK: BaseGeometry(_evenly(8, _EIGHT_PIN_PITCH_DEG,
                                       _EIGHT_PIN_PITCH_DEG / 2),
                               MARK_RIM_PIP, frozenset()),
    BASE_UX4: BaseGeometry(dict(_FOUR_PIN_ANGLES_DEG), MARK_NONE,
                           _FOUR_PIN_HEAVY),
    BASE_JUMBO4: BaseGeometry(dict(_FOUR_PIN_ANGLES_DEG), MARK_BAYONET,
                              frozenset()),
    BASE_SEPTAR: BaseGeometry(dict(_SEPTAR_ANGLES_DEG), MARK_NONE, _SEPTAR_HEAVY),
}
KNOWN_BASES = frozenset(BASE_GEOMETRY)


def pin_numbers(base: str) -> Tuple[int, ...]:
    """The pin numbers a base has; KeyError for an unknown base."""
    return BASE_GEOMETRY[base].pins


def pin_angles(base: str, *, turn_deg: float = 0.0,
               from_above: bool = False) -> Dict[int, float]:
    """Pin number -> degrees clockwise from 12 o'clock.

    *turn_deg* turns the whole base clockwise. *from_above* mirrors the
    drawing for a view from the tube side: the numbering then runs
    counter-clockwise, as it does on a socket seen from above.
    """
    out: Dict[int, float] = {}
    for pin, angle in BASE_GEOMETRY[base].angles.items():
        turned = (angle + turn_deg) % _FULL_TURN_DEG
        out[pin] = (_FULL_TURN_DEG - turned) % _FULL_TURN_DEG if from_above else turned
    return out


def mark_angle(*, turn_deg: float = 0.0, from_above: bool = False) -> float:
    """Where the reference mark of a base is drawn, in the same degrees: it is
    what they are counted from on every one."""
    turned = turn_deg % _FULL_TURN_DEG
    return (_FULL_TURN_DEG - turned) % _FULL_TURN_DEG if from_above else turned
