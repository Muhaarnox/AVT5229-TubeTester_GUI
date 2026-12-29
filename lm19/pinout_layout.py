"""Where everything of a pinout drawing goes, as plain geometry.

A pinout is drawn the way tube datasheets draw it: the base seen from
below with the pins on its outline, and inside the outline an upright
symbol of the electrodes -- the anode at the top, the heater at the
bottom -- with a thin lead from each electrode to each of its pins. The
base is turned so that the heater pins sit at the bottom; a view from
above mirrors the whole drawing.

This module decides the geometry and nothing else. Coordinates are in
units of the radius of the pin circle, with the centre at the origin and
y pointing down as on a screen; a widget scales them and paints. Every
rule of the drawing can therefore be checked without pixels: one lead
per electrode and pin, ending on that pin; none to a pin the tube
connects inside or leaves free; a dot where electrodes are joined inside
the tube; each system of a two-system tube next to its own pins.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from lm19.tube_bases import BASE_GEOMETRY, mark_angle, pin_angles
from lm19.tube_catalog import (
    ELECTRODE_ANODE,
    ELECTRODE_BEAM_PLATES,
    ELECTRODE_CATHODE,
    ELECTRODE_FILAMENT,
    ELECTRODE_FILAMENT_TAP,
    ELECTRODE_FREE,
    ELECTRODE_GRID1,
    ELECTRODE_GRID2,
    ELECTRODE_GRID3,
    ELECTRODE_HEATER,
    ELECTRODE_HEATER_TAP,
    ELECTRODE_INTERNAL,
    ELECTRODE_SHIELD,
    HEATING_ELECTRODES,
    UNWIRED_ELECTRODES,
    Basing,
    PinElectrode,
    cap_pin,
    is_cap,
)

# ── what a shape of the symbol is ──
FORM_ANODE = "anode_bar"          # a bold bar
FORM_GRID = "grid_dashes"         # a row of dashes
FORM_CATHODE = "cathode_bracket"  # a bar with its ends bent down
FORM_HEATER = "heater_chevron"    # a small chevron under the cathodes
FORM_FILAMENT = "filament_chevron"  # a chevron in place of the cathode
FORM_PLATE = "beam_plate"         # one beam plate, upright beside the grids
FORM_SHIELD = "shield_line"       # a dashed screen line
FORMS = frozenset({FORM_ANODE, FORM_GRID, FORM_CATHODE, FORM_HEATER,
                   FORM_FILAMENT, FORM_PLATE, FORM_SHIELD})
CHEVRON_FORMS = frozenset({FORM_HEATER, FORM_FILAMENT})

# The legend lists the electrodes of a pinout in this order: the symbol
# from the top down, then what a pin may carry that is not wired.
LEGEND_ORDER = (
    ELECTRODE_ANODE, ELECTRODE_BEAM_PLATES, ELECTRODE_GRID3, ELECTRODE_GRID2,
    ELECTRODE_GRID1, ELECTRODE_CATHODE, ELECTRODE_FILAMENT,
    ELECTRODE_FILAMENT_TAP, ELECTRODE_HEATER, ELECTRODE_HEATER_TAP,
    ELECTRODE_SHIELD, ELECTRODE_INTERNAL, ELECTRODE_FREE,
)

# ── module local constants ──
_FULL_TURN_DEG = 360.0
_HALF_TURN_DEG = 180.0
_BOTTOM_DEG = 180.0
_MEAN_EPS = 1e-9                 # heater pins straight across: no mean direction
_PIN_RADIUS = 0.15
_HEAVY_PIN_RADIUS = 0.19         # UX4 filament pins, the septar cathode pin
_CAP_RADIUS = 0.17
_CAP_DISTANCE = 1.45             # the top cap sits above the base outline
_CAP_SPACING = 0.6               # several top terminals of no system, apart
# terminals with a pin of the base high up between them stand this far out,
# clear of that pin's label; a pin above this height counts as high up
_CAP_SPREAD = 0.62
_UNDER_CAPS_Y = 0.9
# On a pin shared by several electrodes the first of these takes the lead
# to the pin; the others are tied to it inside the tube.
_HOST_PRIORITY = (
    ELECTRODE_CATHODE, ELECTRODE_FILAMENT, ELECTRODE_HEATER, ELECTRODE_ANODE,
    ELECTRODE_GRID1, ELECTRODE_GRID2, ELECTRODE_GRID3, ELECTRODE_SHIELD,
    ELECTRODE_BEAM_PLATES, ELECTRODE_FILAMENT_TAP, ELECTRODE_HEATER_TAP,
)
_BARS = (ELECTRODE_ANODE, ELECTRODE_GRID3, ELECTRODE_GRID2, ELECTRODE_GRID1,
         ELECTRODE_CATHODE)
_BAR_FORMS = {ELECTRODE_ANODE: FORM_ANODE, ELECTRODE_CATHODE: FORM_CATHODE,
              ELECTRODE_GRID1: FORM_GRID, ELECTRODE_GRID2: FORM_GRID,
              ELECTRODE_GRID3: FORM_GRID}
# rows of the electrodes, from the anode down
_ROWS_TRIODE = {ELECTRODE_ANODE: -0.26, ELECTRODE_GRID1: -0.03,
                ELECTRODE_CATHODE: 0.19}
_ROWS_TETRODE = {ELECTRODE_ANODE: -0.34, ELECTRODE_GRID2: -0.12,
                 ELECTRODE_GRID1: 0.05, ELECTRODE_CATHODE: 0.25}
_ROWS_PENTODE = {ELECTRODE_ANODE: -0.34, ELECTRODE_GRID3: -0.20,
                 ELECTRODE_GRID2: -0.06, ELECTRODE_GRID1: 0.08,
                 ELECTRODE_CATHODE: 0.25}
# a triode beside a taller system stretches to its height
_ROWS_TALL_TRIODE = {ELECTRODE_ANODE: -0.34, ELECTRODE_GRID1: -0.05,
                     ELECTRODE_CATHODE: 0.25}
_HEATER_APEX_BELOW = 0.13        # the heater apex below the lowest cathode
_HEATER_FEET_BELOW = 0.12        # its feet below the apex
_FILAMENT_FEET_BELOW = 0.14
_PLATE_TOP_BELOW_ANODE = 0.05
_PLATE_BRIDGE_ABOVE = 0.08       # plates with their own pin are bridged here
_SHIELD_ABOVE_ANODE = 0.10
_SHIELD_PAST_SYSTEMS = 0.02
_EXIT_CLEARANCE = 0.07           # a lead's horizontal exit ends past the grids
_CHANNEL_STEP = 0.06             # each further lead on that side one step out
_PLATE_OFFSET = 0.035            # beam plates stand this far beside the grids
_TAP_ABOVE_ANODE = 0.14          # a heater tap rises above the anodes
_TAP_BELOW_FEET = 0.10           # or runs below the heater feet
_TAP_SIDE = 0.10
_TAP_SHIELD_SHIFT = 0.05         # and clears a shield between the systems
_POINT_EPS = 1e-9


class Pt(NamedTuple):
    x: float
    y: float


@dataclass(frozen=True)
class _Widths:
    """Half-widths of the electrodes and where the systems stand."""

    anode: float
    grid: float
    cathode: float
    dashes: int
    centres: Tuple[float, ...]
    heater: float
    filament: float

    def half(self, code: str) -> float:
        if code == ELECTRODE_ANODE:
            return self.anode
        if code == ELECTRODE_CATHODE:
            return self.cathode
        return self.grid


_ONE_SYSTEM = _Widths(anode=0.25, grid=0.36, cathode=0.25, dashes=3,
                      centres=(0.0,), heater=0.11, filament=0.16)
_TWO_SYSTEMS = _Widths(anode=0.14, grid=0.17, cathode=0.14, dashes=2,
                       centres=(-0.27, 0.27), heater=0.10, filament=0.10)
_MAX_SYSTEMS = len(_TWO_SYSTEMS.centres)


class PinoutLayoutError(ValueError):
    """A basing these drawing rules cannot lay out."""


@dataclass(frozen=True)
class PinSpot:
    """A pin where the drawing puts it."""

    number: int                       # cap_pin(i) for a top terminal
    at: Pt
    angle: float                      # degrees clockwise from 12 o'clock, as drawn
    radius: float
    electrodes: Tuple[PinElectrode, ...]


@dataclass(frozen=True)
class Shape:
    """One electrode of the symbol. Bars, grids, a cathode and a shield
    have two ends; a chevron has foot, apex, foot; a beam plate has its
    top and bottom."""

    electrode: PinElectrode
    form: str
    points: Tuple[Pt, ...]
    dashes: int = 0


@dataclass(frozen=True)
class Lead:
    """A wire from an electrode to one of its pins, ending at the pin's edge."""

    electrode: PinElectrode
    pin: int
    points: Tuple[Pt, ...]


@dataclass(frozen=True)
class Join:
    """An electrode tied to another inside the tube; the dot marks where
    the tie meets the other electrode or its lead. Two beam plates bridged
    to each other meet nothing else and carry no dot."""

    electrode: PinElectrode
    to: PinElectrode
    points: Tuple[Pt, ...]
    dot: Optional[Pt]


@dataclass(frozen=True)
class PinoutLayout:
    base: str
    turn: float
    from_above: bool
    pins: Tuple[PinSpot, ...]
    mark: str
    mark_angle: float
    shapes: Tuple[Shape, ...]
    leads: Tuple[Lead, ...]
    joins: Tuple[Join, ...]
    legend: Tuple[str, ...]

    def pin(self, number: int) -> PinSpot:
        return next(spot for spot in self.pins if spot.number == number)


def _on_circle(angle_deg: float, radius: float) -> Pt:
    rad = math.radians(angle_deg)
    return Pt(radius * math.sin(rad), -radius * math.cos(rad))


def _half_pitch(base: str) -> float:
    angles = sorted(BASE_GEOMETRY[base].angles.values())
    gaps = [b - a for a, b in zip(angles, angles[1:])]
    gaps.append(angles[0] + _FULL_TURN_DEG - angles[-1])
    return min(gaps) / 2.0


def heater_turn(basing: Basing) -> float:
    """The turn, in degrees clockwise, that brings the heater pins to the
    bottom, rounded to half the pin pitch so that they sit symmetrically."""
    angles = BASE_GEOMETRY[basing.base].angles
    heater = [angles[pin] for pin, els in basing.pins.items()
              if any(e.code in HEATING_ELECTRODES for e in els)]
    if not heater:
        return 0.0
    sin_sum = sum(math.sin(math.radians(a)) for a in heater)
    cos_sum = sum(math.cos(math.radians(a)) for a in heater)
    if math.hypot(sin_sum, cos_sum) > _MEAN_EPS:
        mean = math.degrees(math.atan2(sin_sum, cos_sum))
    else:
        mean = heater[0]
    step = _half_pitch(basing.base)
    # the shortest way round: a mean of -180 and one of +180 are the same
    # direction, and the step of an uneven base does not divide a full turn
    delta = (_BOTTOM_DEG - mean + _HALF_TURN_DEG) % _FULL_TURN_DEG - _HALF_TURN_DEG
    return (round(delta / step) * step) % _FULL_TURN_DEG


def _electrodes(basing: Basing) -> List[PinElectrode]:
    return [e for els in basing.terminals().values() for e in els]


def _priority(electrode: PinElectrode) -> Tuple[int, str]:
    rank = (_HOST_PRIORITY.index(electrode.code)
            if electrode.code in _HOST_PRIORITY else len(_HOST_PRIORITY))
    return rank, electrode.section or ""


def _edge(spot: PinSpot, towards: Pt) -> Pt:
    """The point of the pin's circle that faces *towards*."""
    dx, dy = towards.x - spot.at.x, towards.y - spot.at.y
    length = math.hypot(dx, dy) or 1.0
    return Pt(spot.at.x + dx / length * spot.radius,
              spot.at.y + dy / length * spot.radius)


def _side(x: float, centre: float) -> int:
    return -1 if x < centre else 1


class _Symbol:
    """The electrode symbol of one basing: systems, rows and shapes."""

    def __init__(self, basing: Basing, pins: Dict[int, PinSpot], from_above: bool) -> None:
        electrodes = _electrodes(basing)
        systems = sorted({e.section for e in electrodes if e.section is not None})
        if len(systems) > _MAX_SYSTEMS:
            raise PinoutLayoutError(
                f"basing {basing.key}: {len(systems)} systems, at most "
                f"{_MAX_SYSTEMS} can be drawn")
        self.multi = len(systems) > 1
        self.widths = _TWO_SYSTEMS if self.multi else _ONE_SYSTEM
        # a hint names the systems from left to right as seen from below:
        # the view from above mirrors it with the pins
        hinted = list(basing.layout.sections)
        order = ((hinted[::-1] if from_above else hinted) if hinted
                 else self._by_pins(systems or [None], pins))
        self.order: List[Optional[str]] = order
        self.centre: Dict[Optional[str], float] = dict(zip(order, self.widths.centres))
        self.codes: Dict[Optional[str], Set[str]] = {sec: set() for sec in order}
        self.common: Set[str] = set()
        for e in electrodes:
            if e.section in self.codes:
                self.codes[e.section].add(e.code)
            elif e.section is None:
                self.common.add(e.code)
        if not self.multi:
            self.codes[order[0]] |= self.common
            self.common = set()
        stacks = {sec: self._stack(self.codes[sec] | self.common) for sec in order}
        tall = any(rows is not _ROWS_TRIODE for rows in stacks.values())
        self.rows: Dict[Optional[str], Dict[str, float]] = {
            sec: (_ROWS_TALL_TRIODE if tall and rows is _ROWS_TRIODE else rows)
            for sec, rows in stacks.items()}
        self.shapes: List[Shape] = []
        self._build()

    @staticmethod
    def _by_pins(systems: List[Optional[str]], pins: Dict[int, PinSpot]) -> List[Optional[str]]:
        def mean_x(section: Optional[str]) -> float:
            xs = [spot.at.x for spot in pins.values()
                  if any(e.section == section for e in spot.electrodes)]
            return sum(xs) / len(xs) if xs else 0.0
        if len(systems) == 1:
            return list(systems)
        return sorted(systems, key=lambda sec: (mean_x(sec), sec or ""))

    @staticmethod
    def _stack(codes: Set[str]) -> Dict[str, float]:
        if ELECTRODE_GRID3 in codes:
            return _ROWS_PENTODE
        if ELECTRODE_GRID2 in codes:
            return _ROWS_TETRODE
        return _ROWS_TRIODE

    def row(self, code: str, section: Optional[str]) -> float:
        rows = self.rows[section if section in self.rows else self.order[0]]
        if code == ELECTRODE_FILAMENT:
            return rows[ELECTRODE_CATHODE]
        return rows[code]

    def system_of(self, electrode: PinElectrode) -> Optional[str]:
        """The system an electrode is drawn in; ``None`` for one common to
        both systems of a two-system tube."""
        if not self.multi:
            return self.order[0]
        return electrode.section

    def lowest_cathode(self) -> float:
        return max(rows[ELECTRODE_CATHODE] for rows in self.rows.values())

    def shapes_of(self, electrode: PinElectrode) -> List[Shape]:
        system = self.system_of(electrode)
        return [s for s in self.shapes
                if s.electrode.code == electrode.code
                and self.system_of(s.electrode) == system]

    def _span(self, section: Optional[str], half: float) -> Tuple[float, float]:
        if section is None and self.multi:
            return (self.centre[self.order[0]] - half,
                    self.centre[self.order[-1]] + half)
        centre = self.centre[section]
        return centre - half, centre + half

    def _build(self) -> None:
        w = self.widths
        groups: List[Tuple[Optional[str], Set[str]]] = [
            (sec, self.codes[sec]) for sec in self.order]
        if self.multi and self.common:
            groups.append((None, self.common))
        for section, codes in groups:
            for code in _BARS:
                if code in codes:
                    left, right = self._span(section, w.half(code))
                    y = self.row(code, section)
                    dashes = w.dashes if _BAR_FORMS[code] == FORM_GRID else 0
                    self.shapes.append(Shape(PinElectrode(code, section),
                                             _BAR_FORMS[code],
                                             (Pt(left, y), Pt(right, y)), dashes))
            if ELECTRODE_FILAMENT in codes:
                centre = 0.0 if section is None else self.centre[section]
                apex = self.row(ELECTRODE_FILAMENT, section)
                feet = apex + _FILAMENT_FEET_BELOW
                self.shapes.append(Shape(
                    PinElectrode(ELECTRODE_FILAMENT, section), FORM_FILAMENT,
                    (Pt(centre - w.filament, feet), Pt(centre, apex),
                     Pt(centre + w.filament, feet))))
            if ELECTRODE_BEAM_PLATES in codes:
                left, right = self._span(section, w.grid + _PLATE_OFFSET)
                rows = self.rows[section if section in self.rows else self.order[0]]
                top = rows[ELECTRODE_ANODE] + _PLATE_TOP_BELOW_ANODE
                bottom = rows.get(ELECTRODE_GRID2, rows[ELECTRODE_GRID1])
                for x in (left, right):
                    self.shapes.append(Shape(
                        PinElectrode(ELECTRODE_BEAM_PLATES, section), FORM_PLATE,
                        (Pt(x, top), Pt(x, bottom))))
            if ELECTRODE_SHIELD in codes:
                self.shapes.append(self._shield(section))
        if any(ELECTRODE_HEATER in codes for _, codes in groups):
            apex = self.lowest_cathode() + _HEATER_APEX_BELOW
            feet = apex + _HEATER_FEET_BELOW
            self.shapes.append(Shape(
                PinElectrode(ELECTRODE_HEATER), FORM_HEATER,
                (Pt(-w.heater, feet), Pt(0.0, apex), Pt(w.heater, feet))))

    def _shield(self, section: Optional[str]) -> Shape:
        if section is None and self.multi:
            top = min(rows[ELECTRODE_ANODE] for rows in self.rows.values())
            return Shape(PinElectrode(ELECTRODE_SHIELD), FORM_SHIELD,
                         (Pt(0.0, top - _SHIELD_PAST_SYSTEMS),
                          Pt(0.0, self.lowest_cathode() + _SHIELD_PAST_SYSTEMS)))
        left, right = self._span(section, self.widths.grid)
        y = self.row(ELECTRODE_ANODE, section) - _SHIELD_ABOVE_ANODE
        return Shape(PinElectrode(ELECTRODE_SHIELD, section), FORM_SHIELD,
                     (Pt(left, y), Pt(right, y)))


def _is_upright(shape: Shape) -> bool:
    return abs(shape.points[0].x - shape.points[-1].x) < _POINT_EPS and \
        shape.form not in CHEVRON_FORMS


class _Wiring:
    """Leads from the electrodes to their pins and the ties inside the tube."""

    def __init__(self, symbol: _Symbol, pins: Dict[int, PinSpot]) -> None:
        self.symbol = symbol
        self.pins = pins
        self.leads: List[Lead] = []
        self.joins: List[Join] = []
        self._exits: List[Tuple[PinElectrode, PinSpot, Pt, int, float, float]] = []
        self._tied: Dict[Tuple[PinElectrode, PinElectrode], List[int]] = {}
        hosts: Dict[int, PinElectrode] = {}
        for number in sorted(pins):
            wired = [e for e in pins[number].electrodes if e.code not in UNWIRED_ELECTRODES]
            if not wired:
                continue
            host = min(wired, key=_priority)
            hosts[number] = host
            for other in wired:
                if other != host:
                    self._tied.setdefault((other, host), []).append(number)
        feet = self._feet(hosts)
        for number, host in hosts.items():
            self._lead(host, pins[number], feet)
        self._route_exits()
        for (tied, host), shared in self._tied.items():
            self._join(tied, host, shared)
        self._bridge_plates(hosts)

    # ── leads ──
    def _feet(self, hosts: Dict[int, PinElectrode]) -> Dict[int, Pt]:
        """Which chevron foot each heater or filament pin is fed from."""
        out: Dict[int, Pt] = {}
        for shape in self.symbol.shapes:
            if shape.form not in CHEVRON_FORMS:
                continue
            code = shape.electrode.code
            numbers = sorted((n for n, h in hosts.items() if h.code == code
                              and self.symbol.system_of(h) == self.symbol.system_of(shape.electrode)),
                             key=lambda n: self.pins[n].at.x)
            left, right = shape.points[0], shape.points[-1]
            for i, number in enumerate(numbers):
                if i == 0:
                    out[number] = left
                elif i == len(numbers) - 1:
                    out[number] = right
                else:
                    x = self.pins[number].at.x
                    out[number] = left if abs(x - left.x) <= abs(x - right.x) else right
        return out

    def _lead(self, host: PinElectrode, spot: PinSpot, feet: Dict[int, Pt]) -> None:
        if spot.number in feet:
            foot = feet[spot.number]
            self.leads.append(Lead(host, spot.number, (foot, _edge(spot, foot))))
            return
        if host.code in (ELECTRODE_HEATER_TAP, ELECTRODE_FILAMENT_TAP):
            self.leads.append(Lead(host, spot.number, self._tap_path(host, spot)))
            return
        shapes = self.symbol.shapes_of(host)
        if not shapes:
            return
        if any(_is_upright(s) for s in shapes):
            shape = min(shapes, key=lambda s: abs(s.points[0].x - spot.at.x))
            start = min(shape.points, key=lambda p: math.dist(p, spot.at))
            self.leads.append(Lead(host, spot.number, (start, _edge(spot, start))))
            return
        shape = shapes[0]
        left, right = shape.points[0], shape.points[-1]
        if is_cap(spot.number) and host.code == ELECTRODE_ANODE:
            middle = Pt((left.x + right.x) / 2.0, left.y)
            self.leads.append(Lead(host, spot.number, (middle, _edge(spot, middle))))
            return
        system = self.symbol.system_of(host)
        if system is None:
            side = _side(spot.at.x, 0.0)
            group = self.symbol.centre[self.symbol.order[0 if side < 0 else -1]]
        else:
            group = self.symbol.centre[system]
            side = _side(spot.at.x, group)
        start = left if side < 0 else right
        self._exits.append((host, spot, start, side, group, abs(spot.at.y - start.y)))

    def _route_exits(self) -> None:
        grid = self.symbol.widths.grid
        channels: Dict[Tuple[float, int], int] = {}
        for host, spot, start, side, group, _ in sorted(
                self._exits, key=lambda item: (item[5], item[1].number)):
            chan = channels.get((group, side), 0)
            channels[(group, side)] = chan + 1
            corner = Pt(group + side * (grid + _EXIT_CLEARANCE + _CHANNEL_STEP * chan), start.y)
            self.leads.append(Lead(host, spot.number, (start, corner, _edge(spot, corner))))

    def _tap_path(self, tap: PinElectrode, spot: PinSpot) -> Tuple[Pt, ...]:
        chevron_code = (ELECTRODE_HEATER if tap.code == ELECTRODE_HEATER_TAP
                        else ELECTRODE_FILAMENT)
        chevrons = [s for s in self.symbol.shapes if s.electrode.code == chevron_code]
        if not chevrons:
            return (spot.at,)
        apex = chevrons[0].points[1]
        feet = chevrons[0].points[0].y
        if self.symbol.multi and spot.at.y < apex.y:
            x = apex.x
            if any(s.form == FORM_SHIELD and _is_upright(s) for s in self.symbol.shapes):
                x += _TAP_SHIELD_SHIFT
            top = min(rows[ELECTRODE_ANODE] for rows in self.symbol.rows.values())
            up = Pt(x, top - _TAP_ABOVE_ANODE)
            return (apex, Pt(x, apex.y), up, _edge(spot, up)) if x != apex.x \
                else (apex, up, _edge(spot, up))
        side = _side(spot.at.x, apex.x)
        below = Pt(apex.x, feet + _TAP_BELOW_FEET)
        out = Pt(apex.x + side * (self.symbol.widths.grid + _TAP_SIDE), below.y)
        return (apex, below, out, _edge(spot, out))

    # ── ties inside the tube ──
    def _host_lead_on(self, host: PinElectrode, pins: Sequence[int], side: int,
                      centre: float) -> Optional[Lead]:
        for lead in self.leads:
            if lead.electrode == host and lead.pin in pins:
                anchor = lead.points[1] if len(lead.points) > 2 else lead.points[0]
                if _side(anchor.x, centre) == side:
                    return lead
        return None

    def _join(self, tied: PinElectrode, host: PinElectrode, shared: List[int]) -> None:
        for shape in self.symbol.shapes_of(tied):
            system = self.symbol.system_of(tied)
            centre = 0.0 if system is None else self.symbol.centre[system]
            if _is_upright(shape):
                side = _side(shape.points[0].x, centre)
                start = shape.points[-1]
            else:
                side = _side(self.pins[shared[0]].at.x, centre)
                start = shape.points[0] if side < 0 else shape.points[-1]
            lead = self._host_lead_on(host, shared, side, centre)
            if lead is not None:
                target = lead.points[1] if len(lead.points) > 2 else lead.points[0]
            else:
                target = self._host_end(host, side)
            if target is None:
                continue
            if _is_upright(shape):
                points = (start, Pt(start.x, target.y), target)
            else:
                points = (start, Pt(target.x, start.y), target)
            self.joins.append(Join(tied, host, points, target))

    def _host_end(self, host: PinElectrode, side: int) -> Optional[Pt]:
        shapes = self.symbol.shapes_of(host)
        if not shapes:
            return None
        points = shapes[0].points
        return points[0] if side < 0 else points[-1]

    def _bridge_plates(self, hosts: Dict[int, PinElectrode]) -> None:
        """Plates with a pin of their own are bridged above the anode, so
        that the one lead reaches both."""
        for section in {self.symbol.system_of(h) for h in hosts.values()
                        if h.code == ELECTRODE_BEAM_PLATES}:
            plates = [s for s in self.symbol.shapes if s.form == FORM_PLATE
                      and self.symbol.system_of(s.electrode) == section]
            if len(plates) != 2:
                continue
            left, right = sorted(plates, key=lambda s: s.points[0].x)
            top = left.points[0].y
            anode = min(s.points[0].y for s in self.symbol.shapes if s.form == FORM_ANODE) \
                if any(s.form == FORM_ANODE for s in self.symbol.shapes) else top
            bridge = anode - _PLATE_BRIDGE_ABOVE
            self.joins.append(Join(left.electrode, right.electrode,
                                   (left.points[0], Pt(left.points[0].x, bridge),
                                    Pt(right.points[0].x, bridge), right.points[0]),
                                   None))


def _cap_x(symbol: _Symbol, cap: Tuple[PinElectrode, ...], index: int, count: int) -> float:
    """Where a top terminal stands across the drawing: the middle for the
    one terminal of a bulb, above its own system for one of several, else
    spread evenly."""
    if count == 1:
        return 0.0
    section = next((e.section for e in cap if e.section in symbol.centre), None)
    if section is not None and len(symbol.order) > 1:
        return symbol.centre[section]
    return (index - (count - 1) / 2.0) * _CAP_SPACING


def _pin_between(xs: Sequence[float], pins: Dict[int, PinSpot]) -> bool:
    """Whether a pin of the base sits high up between two top terminals,
    where its label, drawn above it, would run into them."""
    if len(xs) < 2:
        return False
    low, high = min(xs), max(xs)
    return any(low < spot.at.x < high and spot.at.y < -_UNDER_CAPS_Y
               for spot in pins.values() if not is_cap(spot.number))


def layout_pinout(basing: Basing, *, from_above: bool = False) -> PinoutLayout:
    """The drawing of *basing*: the base turned so its heater pins are at
    the bottom (or as the basing's layout hint says), seen from below, or
    mirrored for a view from above.

    Raises ``PinoutLayoutError`` for a basing with more systems than the
    drawing can place."""
    turn = basing.layout.turn if basing.layout.turn is not None else heater_turn(basing)
    geometry = BASE_GEOMETRY[basing.base]
    pins: Dict[int, PinSpot] = {}
    for number, angle in pin_angles(basing.base, turn_deg=turn,
                                    from_above=from_above).items():
        radius = _HEAVY_PIN_RADIUS if number in geometry.heavy_pins else _PIN_RADIUS
        pins[number] = PinSpot(number, _on_circle(angle, 1.0), angle, radius,
                               basing.pins.get(number, ()))
    # the systems stand by the pins of the base; a top terminal then
    # stands above the system it serves, or further out on that side when
    # a pin of the base sits between the terminals (its lead then slants)
    symbol = _Symbol(basing, pins, from_above)
    count = len(basing.top_caps)
    xs = [_cap_x(symbol, cap, index, count) for index, cap in enumerate(basing.top_caps)]
    if _pin_between(xs, pins):
        xs = [math.copysign(max(abs(x), _CAP_SPREAD), x) for x in xs]
    for index, cap in enumerate(basing.top_caps):
        number = cap_pin(index)
        pins[number] = PinSpot(number, Pt(xs[index], -_CAP_DISTANCE), 0.0, _CAP_RADIUS, cap)
    wiring = _Wiring(symbol, pins)
    present = {e.code for e in _electrodes(basing)}
    return PinoutLayout(
        base=basing.base, turn=turn, from_above=from_above,
        pins=tuple(pins[n] for n in sorted(pins)),
        mark=geometry.mark,
        mark_angle=mark_angle(turn_deg=turn, from_above=from_above),
        shapes=tuple(symbol.shapes), leads=tuple(wiring.leads),
        joins=tuple(wiring.joins),
        legend=tuple(code for code in LEGEND_ORDER if code in present))
