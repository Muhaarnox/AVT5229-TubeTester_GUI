"""The tube catalogue and the tester's socket panel.

``config/tube_catalog.json`` says what a physical tube is: its kind, how
its electrodes are brought out to the pins (a *basing*, one per family of
tubes wired alike), its heater options, every name it is sold under, its
typical operating modes from the datasheets, the tester entries it serves
and the reference model it uses. ``config/sockets.json`` says how the
tester's socket panel is wired: which signal of the tester reaches which
pin of each socket, and the order of the signals on the external connector.

Both files are read-only reference data. A malformed entry is skipped
with a WARNING and named in ``problems``, so the rest stays usable and the
loss is visible. The format is described in ``docs/TUBE_REFERENCE.md``.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING, Callable, Container, Dict, FrozenSet, Iterator, List, Optional, Set, Tuple,
)

from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.tube_bases import KNOWN_BASES, pin_numbers

if TYPE_CHECKING:
    from lm19.config import LampConfig

log = logging.getLogger(__name__)

# ── electrodes (what a pin carries) ──
ELECTRODE_HEATER = "h"
ELECTRODE_HEATER_TAP = "hct"
ELECTRODE_FILAMENT = "f"
ELECTRODE_FILAMENT_TAP = "fct"
ELECTRODE_CATHODE = "k"
ELECTRODE_GRID1 = "g1"
ELECTRODE_GRID2 = "g2"
ELECTRODE_GRID3 = "g3"
ELECTRODE_BEAM_PLATES = "bp"
ELECTRODE_ANODE = "a"
ELECTRODE_SHIELD = "s"
ELECTRODE_INTERNAL = "ic"
ELECTRODE_FREE = "nc"
ELECTRODES = frozenset({
    ELECTRODE_HEATER, ELECTRODE_HEATER_TAP, ELECTRODE_FILAMENT,
    ELECTRODE_FILAMENT_TAP, ELECTRODE_CATHODE, ELECTRODE_GRID1,
    ELECTRODE_GRID2, ELECTRODE_GRID3, ELECTRODE_BEAM_PLATES, ELECTRODE_ANODE,
    ELECTRODE_SHIELD, ELECTRODE_INTERNAL, ELECTRODE_FREE,
})
HEATING_ELECTRODES = frozenset({ELECTRODE_HEATER, ELECTRODE_FILAMENT})
HEATER_TAPS = frozenset({ELECTRODE_HEATER_TAP, ELECTRODE_FILAMENT_TAP})
# pins that must not be wired from outside
UNWIRED_ELECTRODES = frozenset({ELECTRODE_INTERNAL, ELECTRODE_FREE})
# electrodes a grounded socket pin may land on: the cathode itself, the
# electrodes a tube ties to it, a shield, or a pin nothing uses
GROUNDABLE_ELECTRODES = frozenset({
    ELECTRODE_CATHODE, ELECTRODE_GRID3, ELECTRODE_BEAM_PLATES,
    ELECTRODE_SHIELD, ELECTRODE_INTERNAL, ELECTRODE_FREE,
})

# ── sections of a tube with more than one system ──
SECTION_FIRST = "1"
SECTION_SECOND = "2"
SECTION_TRIODE = "t"
SECTION_PENTODE = "p"
SECTIONS = frozenset({SECTION_FIRST, SECTION_SECOND, SECTION_TRIODE,
                      SECTION_PENTODE})
SECTION_SEPARATOR = ":"

# ── kinds of tube ──
KIND_TRIODE = "triode"
KIND_DUAL_TRIODE = "dual_triode"
KIND_PENTODE = "pentode"
KIND_BEAM_TETRODE = "beam_tetrode"
KIND_DUAL_BEAM_TETRODE = "dual_beam_tetrode"
KIND_TRIODE_PENTODE = "triode_pentode"
KIND_DIRECT_HEATED_TRIODE = "direct_heated_triode"
KINDS = frozenset({
    KIND_TRIODE, KIND_DUAL_TRIODE, KIND_PENTODE, KIND_BEAM_TETRODE,
    KIND_DUAL_BEAM_TETRODE, KIND_TRIODE_PENTODE, KIND_DIRECT_HEATED_TRIODE,
})

# ── how a name or another tube relates to a catalogue tube ──
RELATION_EQUIVALENT = "equivalent"        # the same tube under another name
RELATION_VARIANT = "variant"              # a version of it (GT, GTB, ...)
RELATION_PIN_COMPATIBLE = "pin_compatible"  # fits the same socket, differs
RELATION_SIMILAR = "similar"              # alike electrically, wired apart
NAME_RELATIONS = frozenset({RELATION_EQUIVALENT, RELATION_VARIANT})
LINK_RELATIONS = frozenset({RELATION_PIN_COMPATIBLE, RELATION_SIMILAR})

# ── where a name comes from ──
ORIGIN_US = "US"
ORIGIN_EUROPE = "EU"
ORIGIN_UK = "GB"
ORIGIN_SOVIET = "SU"
ORIGIN_CHINA = "CN"
ORIGIN_JAPAN = "JP"
ORIGINS = frozenset({ORIGIN_US, ORIGIN_EUROPE, ORIGIN_UK, ORIGIN_SOVIET,
                     ORIGIN_CHINA, ORIGIN_JAPAN})

# ── typical operating modes ──
MODE_CLASS_A = "A"
MODE_CLASS_A1 = "A1"
MODE_CLASS_A2 = "A2"
MODE_CLASS_AB = "AB"
MODE_CLASS_AB1 = "AB1"
MODE_CLASS_AB2 = "AB2"
MODE_CLASS_B = "B"
MODE_CLASSES = frozenset({MODE_CLASS_A, MODE_CLASS_A1, MODE_CLASS_A2,
                          MODE_CLASS_AB, MODE_CLASS_AB1, MODE_CLASS_AB2,
                          MODE_CLASS_B})
MODE_CIRCUIT_SINGLE = "single"
MODE_CIRCUIT_PUSH_PULL = "push_pull"
MODE_CIRCUITS = frozenset({MODE_CIRCUIT_SINGLE, MODE_CIRCUIT_PUSH_PULL})
# the screen on a tap of the anode winding: a way to use a tube in an
# amplifier, not one the tester measures in
MODE_CONNECTION_ULTRALINEAR = "ultralinear"
MODE_CONNECTIONS = frozenset({TOPOLOGY_PENTODE, TOPOLOGY_TRIODE,
                              TOPOLOGY_TRIODE_CONNECTED,
                              MODE_CONNECTION_ULTRALINEAR})
# Units: V, V, V, ohm, mA per tube, mA per tube, mA/V, kohm, -, ohm (plate
# to plate in push-pull), W (all tubes of the stage), %, % of the anode
# winding's turns between the supply and the tap of the screen
# (ultra-linear modes only).
MODE_TAP = "tap"
MODE_FIELDS = ("ua", "ug2", "ug1", "rk", "ia", "ig2", "s", "ri", "mu", "ra",
               "pout", "thd", MODE_TAP)

# ── the tester's signals on a socket pin ──
SIGNAL_A1 = "A1"
SIGNAL_A2 = "A2"
SIGNAL_G1 = "G1"
SIGNAL_G2 = "G2"
SIGNAL_K = "K"
SIGNAL_SCREEN = "SCR"
SIGNAL_H1 = "H1"
SIGNAL_H2 = "H2"
SIGNALS = frozenset({SIGNAL_A1, SIGNAL_A2, SIGNAL_G1, SIGNAL_G2, SIGNAL_K,
                     SIGNAL_SCREEN, SIGNAL_H1, SIGNAL_H2})
ANODE_SIGNALS = (SIGNAL_A1, SIGNAL_A2)       # tester anode 1, anode 2
GROUND_SIGNALS = frozenset({SIGNAL_K, SIGNAL_SCREEN})
HEATER_SIGNALS = frozenset({SIGNAL_H1, SIGNAL_H2})
# what electrode each driven signal must land on
SIGNAL_ELECTRODE = {
    SIGNAL_A1: ELECTRODE_ANODE, SIGNAL_A2: ELECTRODE_ANODE,
    SIGNAL_G1: ELECTRODE_GRID1, SIGNAL_G2: ELECTRODE_GRID2,
}

# ── how a pinout can disagree with a socket of the panel ──
FIT_OTHER_BASE = "fit_other_base"            # the base does not go into the socket
FIT_GROUNDED = "fit_grounded"                # a grounded pin carries a working electrode
FIT_NOT_HEATER = "fit_not_heater"            # the heater feed lands on no heater
FIT_SCREEN_OFF = "fit_screen_off"            # a triode card's idle screen feed hits one
FIT_WRONG_ELECTRODE = "fit_wrong_electrode"  # a driven pin carries another electrode
FIT_NO_HEATER_OPTION = "fit_no_heater_option"  # no heater option matches the card
FIT_HEATER_ENDS = "fit_heater_ends"          # the card's heater is not what the socket feeds
FIT_ANODE_ELSEWHERE = "fit_anode_elsewhere"  # the card's anode reaches another system
FIT_NOT_REACHED = "fit_not_reached"          # an electrode the tester needs gets no feed
FIT_PROBLEMS = frozenset({FIT_OTHER_BASE, FIT_GROUNDED, FIT_NOT_HEATER, FIT_SCREEN_OFF,
                          FIT_WRONG_ELECTRODE, FIT_NO_HEATER_OPTION, FIT_HEATER_ENDS,
                          FIT_ANODE_ELSEWHERE, FIT_NOT_REACHED})

# ── hints a basing may give its drawing where the automatic one is cramped ──
LAYOUT_TURN = "turn"            # degrees clockwise, instead of heater pins down
LAYOUT_SECTIONS = "sections"    # the systems from left to right
LAYOUT_HINTS = frozenset({LAYOUT_TURN, LAYOUT_SECTIONS})

# the number the (first) top terminal of a bulb goes by among the pins
CAP_PIN = 0

# ── module local constants ──
_CATALOGUE_FILE = "tube_catalog.json"
_PANEL_FILE = "sockets.json"
_SCHEMA_VERSION = 1
# a heater voltage or current on the tester card matches a catalogue
# heater option within this relative tolerance (cards round 6.3 / 12.6)
_HEATER_MATCH_REL = 0.03


@dataclass(frozen=True)
class Source:
    """Where a piece of reference data comes from."""

    url: str
    page: Optional[int]
    doc: str


@dataclass(frozen=True)
class PinElectrode:
    """One electrode on a pin; *section* names the system of a tube with
    more than one, ``None`` for a single-system tube and for the heater."""

    code: str
    section: Optional[str] = None


@dataclass(frozen=True)
class LayoutHints:
    """How to draw a basing whose automatic drawing comes out cramped: a
    turn of the base, the order of its systems from left to right."""

    turn: Optional[float] = None
    sections: Tuple[str, ...] = ()


def cap_pin(index: int) -> int:
    """The number the top terminal *index* (from 0) goes by among the pins:
    ``CAP_PIN`` for the first, the numbers below it for the others — no
    pin of a base is numbered so."""
    return CAP_PIN - index


def is_cap(number: int) -> bool:
    return number <= CAP_PIN


@dataclass(frozen=True)
class Basing:
    """How a family of tubes is brought out to the pins of a base and to
    the terminals at the top of the bulb (none, one, or one per system)."""

    key: str
    base: str
    pins: Dict[int, Tuple[PinElectrode, ...]]
    top_caps: Tuple[Tuple[PinElectrode, ...], ...]
    source: Source
    cross_check: Optional[Source]
    layout: LayoutHints = field(default_factory=LayoutHints)

    def terminals(self) -> Dict[int, Tuple[PinElectrode, ...]]:
        """The pins and the top terminals (numbered by ``cap_pin``)."""
        out = dict(self.pins)
        for index, cap in enumerate(self.top_caps):
            out[cap_pin(index)] = cap
        return out

    def pins_of(self, code: str, section: Optional[str] = None) -> Tuple[int, ...]:
        """The pins that carry electrode *code* (of *section*, when given)."""
        return tuple(sorted(
            pin for pin, els in self.pins.items()
            if any(e.code == code and (section is None or e.section == section)
                   for e in els)))

    def systems(self) -> Tuple[str, ...]:
        """The systems with an anode of their own, in the order of their
        names; empty for a tube of one system."""
        return tuple(sorted({e.section for els in self.terminals().values()
                             for e in els if e.code == ELECTRODE_ANODE and e.section}))

    def is_common(self, code: str) -> bool:
        """Whether the systems of the tube have one electrode *code*
        between them, brought out once for all."""
        owners = {e.section for els in self.terminals().values()
                  for e in els if e.code == code}
        return len(self.systems()) > 1 and owners == {None}


@dataclass(frozen=True)
class HeaterOption:
    """One way to heat the tube: a voltage (or a series current) between
    two terminals, each a group of pins joined together."""

    uh: Optional[float]
    ih: Optional[float]
    between: Tuple[Tuple[int, ...], Tuple[int, ...]]


@dataclass(frozen=True)
class TubeName:
    name: str
    relation: str
    origin: Optional[str]


@dataclass(frozen=True)
class TubeLink:
    tube: str
    relation: str


@dataclass(frozen=True)
class TypicalMode:
    """One typical operating point printed in a datasheet. *mode_class* is
    ``None`` for a static characteristic point the sheet gives no
    amplifier class for."""

    mode_class: Optional[str]
    circuit: str
    connection: str
    values: Dict[str, float]
    computed: FrozenSet[str]
    source: Source
    note: str
    # the system the mode is of, in a tube of two different ones
    section: Optional[str] = None


@dataclass(frozen=True)
class EntryScope:
    """What one tester entry measures of a catalogue tube: a section
    (``None``: the whole tube) and, for a tube whose sections are
    different systems, the reference model of that section."""

    section: Optional[str]
    model: Optional[str] = None


@dataclass(frozen=True)
class StillAir:
    """What a tube whose limits are printed for forced air stands without
    it: the dissipation of all its anodes together, W."""

    pa: float
    source: Source


@dataclass(frozen=True)
class CatalogTube:
    key: str
    kind: str
    basing: Optional[str]
    heater: Tuple[HeaterOption, ...]
    names: Tuple[TubeName, ...]
    related: Tuple[TubeLink, ...]
    modes: Tuple[TypicalMode, ...]
    tester: Dict[str, EntryScope]       # lamps.json type -> what it measures
    model: Optional[str]                 # tube_params.json key
    still_air: Optional[StillAir] = None

    def model_of(self, entry: str) -> Optional[str]:
        """The reference model a tester entry of this tube uses."""
        own = self.tester.get(entry)
        return own.model if own is not None and own.model else self.model


@dataclass(frozen=True)
class SearchTables:
    """Letter tables the search applies to every name and to the query:
    one maps letters to their transliteration, the other to the letters
    of another script they look like."""

    transliteration: Dict[str, str]
    lookalike: Dict[str, str]


@dataclass(frozen=True)
class Catalogue:
    tubes: Dict[str, CatalogTube]
    basings: Dict[str, Basing]
    search: SearchTables
    problems: Tuple[str, ...]


@dataclass(frozen=True)
class PanelSocket:
    letter: str
    base: str
    pins: Dict[int, str]           # pin -> tester signal
    series_ohm: Dict[str, float]   # signal -> series resistor on the panel
    column: float
    row: float


@dataclass(frozen=True)
class Panel:
    name: str
    source: Optional[Source]
    sockets: Dict[str, PanelSocket]
    external_letter: str
    external_signals: Tuple[str, ...]
    problems: Tuple[str, ...]


@dataclass(frozen=True)
class EntryLink:
    """The catalogue tube behind one tester entry, the section the entry
    measures (``None``: the whole tube) and the reference model it uses."""

    tube: str
    section: Optional[str]
    model: Optional[str]


class CatalogError(ValueError):
    """A catalogue or panel entry that cannot be read."""


# ── parsing ─────────────────────────────────────────────────────────────
# What stands in a field of a file edited by hand may be of any shape. A
# field is looked at only through these three: a slip in one entry is that
# entry's own (``CatalogError``), and never an error that ends the reading
# of the whole file.

def _is_one_of(value: object, words: Container[str]) -> bool:
    return isinstance(value, str) and value in words


def _listed(raw: Dict, name: str, where: str) -> List:
    """The list a field holds; an empty one where the entry has no such
    field."""
    value = raw.get(name, [])
    if not isinstance(value, list):
        raise CatalogError(f"{where}: '{name}' is a list")
    return value


def _mapped(raw: Dict, name: str, where: str) -> Dict:
    """The object a field holds; an empty one where the entry has no such
    field."""
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise CatalogError(f"{where}: '{name}' is an object")
    return value


def _source(raw: object, where: str) -> Source:
    if not isinstance(raw, dict) or not isinstance(raw.get("url"), str) \
            or not raw["url"]:
        raise CatalogError(f"{where}: a source needs a url")
    page = raw.get("page")
    if page is not None and not isinstance(page, int):
        raise CatalogError(f"{where}: the page of a source is a number")
    return Source(url=raw["url"], page=page, doc=str(raw.get("doc", "")))


def parse_electrode(token: str, where: str) -> PinElectrode:
    """``"a"`` or ``"a:2"`` (code, section) — the form pins are written in."""
    code, _, section = token.partition(SECTION_SEPARATOR)
    if code not in ELECTRODES:
        raise CatalogError(f"{where}: unknown electrode {code!r}")
    if section and section not in SECTIONS:
        raise CatalogError(f"{where}: unknown section {section!r}")
    return PinElectrode(code, section or None)


def _pin_list(raw: object, valid_pins: Optional[Tuple[int, ...]],
              where: str) -> Tuple[int, ...]:
    """A terminal: pins joined together. Without a basing (``valid_pins``
    is ``None``) a pin can only be checked to be a pin number."""
    if not isinstance(raw, list) or not raw:
        raise CatalogError(f"{where}: a terminal is a non-empty list of pins")
    pins = []
    for value in raw:
        if (isinstance(value, bool) or not isinstance(value, int) or value < 1
                or not (valid_pins is None or value in valid_pins)):
            raise CatalogError(f"{where}: no pin {value!r} on this base")
        pins.append(value)
    return tuple(pins)


def _basing(key: str, raw: object) -> Basing:
    where = f"basing {key}"
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}: not an object")
    base = raw.get("base")
    if not _is_one_of(base, KNOWN_BASES):
        raise CatalogError(f"{where}: unknown base {base!r}")
    valid = pin_numbers(base)
    pins_raw = raw.get("pins")
    if not isinstance(pins_raw, dict) or not pins_raw:
        raise CatalogError(f"{where}: no pins")
    pins: Dict[int, Tuple[PinElectrode, ...]] = {}
    for pin_text, tokens in pins_raw.items():
        try:
            pin = int(pin_text)
        except ValueError:
            raise CatalogError(f"{where}: pin {pin_text!r} is not a number") from None
        if pin not in valid:
            raise CatalogError(f"{where}: no pin {pin} on a {base} base")
        if not isinstance(tokens, list) or not tokens:
            raise CatalogError(f"{where}: pin {pin} carries nothing")
        pins[pin] = tuple(parse_electrode(str(t), f"{where} pin {pin}")
                          for t in tokens)
    missing = [p for p in valid if p not in pins]
    if missing:
        raise CatalogError(f"{where}: pins {missing} not described")
    caps = _top_caps(raw, where)
    cross = raw.get("cross_check")
    used = {e.section for els in (*pins.values(), *caps) for e in els if e.section}
    return Basing(key=key, base=base, pins=pins, top_caps=caps,
                  source=_source(raw.get("source"), where),
                  cross_check=_source(cross, where) if cross is not None else None,
                  layout=_layout_hints(raw.get("layout", {}), used, where))


def _top_caps(raw: Dict, where: str) -> Tuple[Tuple[PinElectrode, ...], ...]:
    """``top_cap`` — the electrodes on the one top terminal; ``top_caps`` —
    a list of them per terminal, for a bulb with several."""
    if "top_cap" in raw and "top_caps" in raw:
        raise CatalogError(f"{where}: top_cap and top_caps both given")
    if "top_caps" in raw:
        terminals = raw["top_caps"]
        if not isinstance(terminals, list) or not all(
                isinstance(t, list) and t for t in terminals):
            raise CatalogError(f"{where}: top_caps is a list of terminals, each "
                               f"a non-empty list of electrodes")
    else:
        one = raw.get("top_cap", [])
        if not isinstance(one, list):
            raise CatalogError(f"{where}: top_cap is a list of electrodes")
        terminals = [one] if one else []
    return tuple(tuple(parse_electrode(str(t), f"{where} top terminal {i + 1}")
                       for t in terminal)
                 for i, terminal in enumerate(terminals))


def _layout_hints(raw: object, used_sections: Set[str], where: str) -> LayoutHints:
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}: layout hints are an object")
    unknown = sorted(set(raw) - LAYOUT_HINTS)
    if unknown:
        raise CatalogError(f"{where}: unknown layout hints {unknown}")
    order = raw.get(LAYOUT_SECTIONS, [])
    if not isinstance(order, list) or not all(isinstance(s, str) for s in order) or (
            order and (len(set(order)) != len(order) or set(order) != used_sections)):
        raise CatalogError(f"{where}: the section order names each section "
                           f"{sorted(used_sections)} once")
    return LayoutHints(turn=_number(raw.get(LAYOUT_TURN), where),
                       sections=tuple(str(s) for s in order))


def _number(raw: object, where: str) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise CatalogError(f"{where}: {raw!r} is not a number")
    return float(raw)


def _heater(raw: object, valid_pins: Optional[Tuple[int, ...]], where: str) -> HeaterOption:
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}: a heater option is an object")
    uh, ih = _number(raw.get("uh"), where), _number(raw.get("ih"), where)
    if uh is None and ih is None:
        raise CatalogError(f"{where}: a heater option needs uh or ih")
    between = raw.get("between")
    if not isinstance(between, list) or len(between) != 2:
        raise CatalogError(f"{where}: a heater option is between two terminals")
    return HeaterOption(uh=uh, ih=ih, between=(
        _pin_list(between[0], valid_pins, where),
        _pin_list(between[1], valid_pins, where)))


def _mode(raw: object, kind: str, where: str) -> TypicalMode:
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}: a mode is an object")
    mode_class, circuit = raw.get("class"), raw.get("circuit")
    connection = raw.get("connection")
    if mode_class is not None and not _is_one_of(mode_class, MODE_CLASSES):
        raise CatalogError(f"{where}: unknown class {mode_class!r}")
    if not _is_one_of(circuit, MODE_CIRCUITS):
        raise CatalogError(f"{where}: unknown circuit {circuit!r}")
    if not _is_one_of(connection, MODE_CONNECTIONS):
        raise CatalogError(f"{where}: unknown connection {connection!r}")
    values: Dict[str, float] = {}
    for name in MODE_FIELDS:
        value = _number(raw.get(name), f"{where} {name}")
        if value is not None:
            values[name] = value
    if (connection == MODE_CONNECTION_ULTRALINEAR) != (MODE_TAP in values):
        raise CatalogError(f"{where}: a tap and an ultra-linear connection "
                           "go together")
    named = _listed(raw, "computed", where)
    if not all(_is_one_of(name, values) for name in named):
        raise CatalogError(f"{where}: 'computed' names a value the mode lacks")
    computed = frozenset(named)
    section = raw.get("section")
    if section is not None and not _is_one_of(section, SECTIONS):
        raise CatalogError(f"{where}: unknown section {section!r}")
    if section is None and kind == KIND_TRIODE_PENTODE:
        section = SECTION_TRIODE if connection == TOPOLOGY_TRIODE else SECTION_PENTODE
    return TypicalMode(mode_class=mode_class, circuit=circuit,
                       connection=connection, values=values,
                       computed=computed, source=_source(raw.get("source"), where),
                       note=str(raw.get("note", "")), section=section)


def _tester_entry(raw: object, where: str) -> EntryScope:
    """``null`` (the whole tube), a section, or ``{"section", "model"}``."""
    if raw is None:
        return EntryScope(None)
    if isinstance(raw, str):
        if raw not in SECTIONS:
            raise CatalogError(f"{where}: unknown section {raw!r}")
        return EntryScope(raw)
    if isinstance(raw, dict):
        section, model = raw.get("section"), raw.get("model")
        if section is not None and not _is_one_of(section, SECTIONS):
            raise CatalogError(f"{where}: unknown section {section!r}")
        if model is not None and not isinstance(model, str):
            raise CatalogError(f"{where}: a model is named by its key")
        return EntryScope(section, model)
    raise CatalogError(f"{where}: expected null, a section or an object")


def _still_air(raw: object, where: str) -> Optional[StillAir]:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}: 'still_air' is an object")
    pa = _number(raw.get("pa"), f"{where} still_air pa")
    if pa is None or pa <= 0:
        raise CatalogError(f"{where}: 'still_air' needs a dissipation")
    return StillAir(pa, _source(raw.get("source"), f"{where} still_air"))


def _tube(key: str, raw: object, basings: Dict[str, Basing]) -> CatalogTube:
    where = f"tube {key}"
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}: not an object")
    kind = raw.get("kind")
    if not _is_one_of(kind, KINDS):
        raise CatalogError(f"{where}: unknown kind {kind!r}")
    basing_key = raw.get("basing")
    if basing_key is not None and not _is_one_of(basing_key, basings):
        raise CatalogError(f"{where}: no basing {basing_key!r}")
    valid_pins = pin_numbers(basings[basing_key].base) if basing_key else None
    heater = tuple(_heater(h, valid_pins, f"{where} heater")
                   for h in _listed(raw, "heater", where))
    names = []
    for item in _listed(raw, "names", where):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise CatalogError(f"{where}: a name is an object with a name")
        if not _is_one_of(item.get("relation"), NAME_RELATIONS):
            raise CatalogError(f"{where}: name {item.get('name')!r} has an "
                               f"unknown relation {item.get('relation')!r}")
        origin = item.get("origin")
        if origin is not None and not _is_one_of(origin, ORIGINS):
            raise CatalogError(f"{where}: unknown origin {origin!r}")
        names.append(TubeName(item["name"], item["relation"], origin))
    related = []
    for item in _listed(raw, "related", where):
        if not isinstance(item, dict) or not _is_one_of(item.get("relation"), LINK_RELATIONS):
            raise CatalogError(f"{where}: a link needs a known relation")
        related.append(TubeLink(str(item.get("tube", "")), item["relation"]))
    modes = tuple(_mode(m, kind, f"{where} mode {i + 1}")
                  for i, m in enumerate(_listed(raw, "modes", where)))
    tester_raw = raw.get("tester", {})
    if not isinstance(tester_raw, dict):
        raise CatalogError(f"{where}: 'tester' maps tester entries to sections")
    tester: Dict[str, EntryScope] = {}
    for entry, value in tester_raw.items():
        tester[str(entry)] = _tester_entry(value, f"{where} tester entry {entry}")
    model = raw.get("model")
    return CatalogTube(key=key, kind=kind, basing=basing_key, heater=heater,
                       names=tuple(names), related=tuple(related), modes=modes,
                       tester=tester,
                       model=str(model) if model is not None else None,
                       still_air=_still_air(raw.get("still_air"), where))


def _letter_table(raw: object, where: str) -> Dict[str, str]:
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}: a letter table is an object")
    table: Dict[str, str] = {}
    for letter, latin in raw.items():
        if (len(letter) != 1 or not isinstance(latin, str) or not latin
                or not latin.isascii() or latin == letter):
            raise CatalogError(f"{where}: bad entry {letter!r} -> {latin!r}")
        table[letter] = latin
    return table


def _object(data: Dict[str, object], name: str,
            lose: Callable[[str], None]) -> Dict[str, object]:
    """A section of a file that must be a JSON object: another value is
    lost and named instead of stopping the whole file (and the window)."""
    value = data.get(name)
    if value is None or isinstance(value, dict):
        return value or {}
    lose(f"{name}: not an object")
    return {}


def parse_catalogue(data: object) -> Catalogue:
    """Build a catalogue from the parsed JSON; bad entries are skipped and
    named in ``problems`` (each one also logged as a WARNING)."""
    problems: List[str] = []

    def lose(message: str) -> None:
        log.warning("Tube catalogue: %s — entry skipped", message)
        problems.append(message)

    if not isinstance(data, dict):
        lose("the file is not a JSON object")
        return Catalogue({}, {}, SearchTables({}, {}), tuple(problems))
    version = data.get("_schema_version")
    if version != _SCHEMA_VERSION:
        lose(f"schema version {version!r}, expected {_SCHEMA_VERSION}")
    basings: Dict[str, Basing] = {}
    for key, raw in _object(data, "basings", lose).items():
        try:
            basings[key] = _basing(key, raw)
        except CatalogError as exc:
            lose(str(exc))
    tubes: Dict[str, CatalogTube] = {}
    for key, raw in _object(data, "tubes", lose).items():
        try:
            tubes[key] = _tube(key, raw, basings)
        except CatalogError as exc:
            lose(str(exc))
    search_raw = _object(data, "search", lose)
    try:
        search = SearchTables(
            transliteration=_letter_table(search_raw.get("transliteration", {}),
                                          "transliteration"),
            lookalike=_letter_table(search_raw.get("lookalike", {}), "lookalike"))
    except CatalogError as exc:
        lose(str(exc))
        search = SearchTables({}, {})
    return Catalogue(tubes=tubes, basings=basings, search=search,
                     problems=tuple(problems))


def _socket(letter: str, raw: object) -> PanelSocket:
    where = f"socket {letter}"
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}: not an object")
    base = raw.get("base")
    if not _is_one_of(base, KNOWN_BASES):
        raise CatalogError(f"{where}: unknown base {base!r}")
    valid = pin_numbers(base)
    pins: Dict[int, str] = {}
    for pin_text, signal in _mapped(raw, "pins", where).items():
        try:
            pin = int(pin_text)
        except ValueError:
            raise CatalogError(f"{where}: pin {pin_text!r} is not a number") from None
        if pin not in valid:
            raise CatalogError(f"{where}: no pin {pin} on a {base} base")
        if not _is_one_of(signal, SIGNALS):
            raise CatalogError(f"{where}: unknown signal {signal!r}")
        pins[pin] = signal
    if not pins:
        raise CatalogError(f"{where}: no pins wired")
    series = {}
    for signal, ohm in _mapped(raw, "series_ohm", where).items():
        if signal not in SIGNALS:
            raise CatalogError(f"{where}: unknown signal {signal!r}")
        series[signal] = float(_number(ohm, where) or 0.0)
    return PanelSocket(letter=letter, base=base, pins=pins, series_ohm=series,
                       column=float(_number(raw.get("column"), where) or 0.0),
                       row=float(_number(raw.get("row"), where) or 0.0))


def parse_panel(data: object) -> Panel:
    """Build the panel description; bad sockets are skipped and named."""
    problems: List[str] = []

    def lose(message: str) -> None:
        log.warning("Socket panel: %s — entry skipped", message)
        problems.append(message)

    if not isinstance(data, dict):
        lose("the file is not a JSON object")
        return Panel("", None, {}, "", (), tuple(problems))
    if data.get("_schema_version") != _SCHEMA_VERSION:
        lose(f"schema version {data.get('_schema_version')!r}, "
             f"expected {_SCHEMA_VERSION}")
    panel_raw = _object(data, "panel", lose)
    try:
        source = _source(panel_raw.get("source"), "panel")
    except CatalogError as exc:
        lose(str(exc))
        source = None
    sockets: Dict[str, PanelSocket] = {}
    for letter, raw in _object(data, "sockets", lose).items():
        try:
            sockets[letter] = _socket(letter, raw)
        except CatalogError as exc:
            lose(str(exc))
    external = _object(data, "external", lose)
    try:
        signals = tuple(_listed(external, "signals", "external connector"))
        unknown = [s for s in signals if not _is_one_of(s, SIGNALS)]
        if unknown:
            raise CatalogError(f"external connector: unknown signals {unknown}")
    except CatalogError as exc:
        lose(str(exc))
        signals = ()
    return Panel(name=str(panel_raw.get("name", "")), source=source,
                 sockets=sockets, external_letter=str(external.get("letter", "")),
                 external_signals=signals, problems=tuple(problems))


# ── files and the cached copies ─────────────────────────────────────────

def _config_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "config"


def _read(path: Path) -> Tuple[object, Optional[str]]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except FileNotFoundError:
        return None, f"{path.name} not found"
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"{path.name} unreadable: {exc}"


def load_catalogue(path: Optional[Path] = None) -> Catalogue:
    """Read and parse the catalogue file (the shipped one by default)."""
    data, error = _read(path or _config_dir() / _CATALOGUE_FILE)
    if error is not None:
        log.warning("Tube catalogue: %s — the reference is empty", error)
        return Catalogue({}, {}, SearchTables({}, {}), (error,))
    return parse_catalogue(data)


def load_panel(path: Optional[Path] = None) -> Panel:
    """Read and parse the socket panel file (the shipped one by default)."""
    data, error = _read(path or _config_dir() / _PANEL_FILE)
    if error is not None:
        log.warning("Socket panel: %s — no socket is known", error)
        return Panel("", None, {}, "", (), (error,))
    return parse_panel(data)


_cache_lock = threading.Lock()
_catalogue: Optional[Catalogue] = None
_panel: Optional[Panel] = None


def catalogue() -> Catalogue:
    """The shipped catalogue, read once (thread-safe, published whole)."""
    global _catalogue
    if _catalogue is None:
        with _cache_lock:
            if _catalogue is None:
                _catalogue = load_catalogue()
    return _catalogue


def panel() -> Panel:
    """The shipped socket panel, read once (thread-safe, published whole)."""
    global _panel
    if _panel is None:
        with _cache_lock:
            if _panel is None:
                _panel = load_panel()
    return _panel


def reset_caches() -> None:
    """Forget the cached copies (a test that swaps the files calls this)."""
    global _catalogue, _panel
    with _cache_lock:
        _catalogue = None
        _panel = None


# ── questions the catalogue answers ─────────────────────────────────────

def index_tester_entries(cat: Catalogue) -> Dict[str, EntryLink]:
    """Tester entry (a ``lamps.json`` type) -> the catalogue tube behind it.
    An entry claimed by two tubes is an error of the data; the first claim
    wins here and the data guard reports the clash."""
    index: Dict[str, EntryLink] = {}
    for tube in cat.tubes.values():
        for entry, own in tube.tester.items():
            index.setdefault(entry, EntryLink(tube.key, own.section,
                                               tube.model_of(entry)))
    return index


def borrowed_model(tube: Optional[CatalogTube], model: Optional[str],
                   cat: Catalogue) -> Optional[str]:
    """The catalogue tube whose reference model stands in for *tube*;
    ``None`` when the model is its own (or there is none)."""
    if tube is None or model is None or model == tube.key or model not in cat.tubes:
        return None
    return model


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= _HEATER_MATCH_REL * max(abs(a), abs(b))


def heater_option_for(tube: CatalogTube, lamp: "LampConfig") -> Optional[HeaterOption]:
    """The heater option the tester card heats the tube with: by voltage
    for a voltage-heated card, by series current otherwise."""
    for option in tube.heater:
        if lamp.heated_by_current:
            if option.ih is not None and _close(option.ih, lamp.ih):
                return option
        elif lamp.uh > 0 and option.uh is not None and _close(option.uh, lamp.uh):
            return option
    return None


@dataclass(frozen=True)
class FitProblem:
    """One way a pinout disagrees with a socket; the window words it."""

    code: str                                    # one of FIT_PROBLEMS
    pins: Tuple[int, ...] = ()                   # the pins concerned
    found: Tuple[PinElectrode, ...] = ()         # what the tube has there
    signal: str = ""                             # the tester signal concerned
    expected: Tuple[int, ...] = ()               # the pins it should be on
    bases: Tuple[str, ...] = ()                  # the tube's base, the socket's


def socket_fit_problems(tube: CatalogTube, basing: Basing, socket: PanelSocket,
                        lamp: "LampConfig", section: Optional[str]) -> List[FitProblem]:
    """Where the pinout of *tube* disagrees with the wiring of *socket*.

    Every driven signal must land on the electrode it drives, a grounded
    pin on something that may be grounded, the heater supply on the two
    terminals of the heater option the card uses — and every electrode
    the tester needs must be reached. An empty list means the tube is
    wired the way the socket expects.
    """
    if basing.base != socket.base:
        return [FitProblem(FIT_OTHER_BASE, bases=(basing.base, socket.base))]
    return [*_wrong_pins(basing, socket, lamp.is_triode),
            *_heater_elsewhere(tube, socket, lamp),
            *_anode_elsewhere(basing, socket, lamp, section),
            *_not_reached(basing, socket, lamp.is_triode, section)]


def _wrong_pins(basing: Basing, socket: PanelSocket, is_triode: bool) -> Iterator[FitProblem]:
    """The pins where a signal meets another electrode than it is for."""
    for pin, signal in sorted(socket.pins.items()):
        electrodes = basing.pins.get(pin, ())
        codes = {e.code for e in electrodes}
        if signal in GROUND_SIGNALS:
            fits, problem = codes <= GROUNDABLE_ELECTRODES, FIT_GROUNDED
        elif signal in HEATER_SIGNALS:
            fits, problem = bool(codes & HEATING_ELECTRODES), FIT_NOT_HEATER
        elif signal == SIGNAL_G2 and is_triode:
            # a triode card leaves the screen supply off: the pin sits near
            # ground and must only not carry an electrode that needs drive
            fits, problem = codes <= GROUNDABLE_ELECTRODES, FIT_SCREEN_OFF
        else:
            fits, problem = SIGNAL_ELECTRODE[signal] in codes, FIT_WRONG_ELECTRODE
        if not fits:
            yield FitProblem(problem, (pin,), electrodes, signal)


def _heater_elsewhere(tube: CatalogTube, socket: PanelSocket,
                      lamp: "LampConfig") -> Iterator[FitProblem]:
    """The heater supply reaches other pins than the ends of the heater option
    the card uses."""
    fed = tuple(sorted(p for p, s in socket.pins.items() if s in HEATER_SIGNALS))
    option = heater_option_for(tube, lamp)
    if option is None:
        yield FitProblem(FIT_NO_HEATER_OPTION)
        return
    ends = [set(terminal) for terminal in option.between]
    if not (all(len(end) == 1 for end in ends) and ends[0] | ends[1] == set(fed)):
        yield FitProblem(FIT_HEATER_ENDS, fed, expected=tuple(sorted(ends[0] | ends[1])))


def _anode_elsewhere(basing: Basing, socket: PanelSocket, lamp: "LampConfig",
                     section: Optional[str]) -> Iterator[FitProblem]:
    """A card measures with one of the tester's anodes (anode 1, or anode 2
    if a two-anode card names it): an entry measuring one system needs it
    on that system's anode, else the card's mode reaches the other system."""
    if section is None:
        return
    signal = ANODE_SIGNALS[lamp.measuring_anode - 1]
    driven = tuple(sorted(p for p, s in socket.pins.items() if s == signal))
    own = basing.pins_of(ELECTRODE_ANODE, section)
    if own and not set(driven) & set(own):
        yield FitProblem(FIT_ANODE_ELSEWHERE, driven,
                         (PinElectrode(ELECTRODE_ANODE, section),), signal, own)


def _not_reached(basing: Basing, socket: PanelSocket, is_triode: bool,
                 section: Optional[str]) -> Iterator[FitProblem]:
    """The electrodes the tester has to feed that no signal of theirs reaches."""
    needed = [(ELECTRODE_ANODE, frozenset(ANODE_SIGNALS)),
              (ELECTRODE_CATHODE, GROUND_SIGNALS),
              (ELECTRODE_GRID1, frozenset({SIGNAL_G1}))]
    if not is_triode:
        needed.append((ELECTRODE_GRID2, frozenset({SIGNAL_G2})))
    for code, signals in needed:
        for own_section, pins in _pins_by_section(basing, code).items():
            if section is not None and own_section not in (None, section):
                continue
            if not any(socket.pins.get(p) in signals for p in pins):
                yield FitProblem(FIT_NOT_REACHED, pins, (PinElectrode(code, own_section),))


def _pins_by_section(basing: Basing, code: str) -> Dict[Optional[str], Tuple[int, ...]]:
    """The pins of electrode *code*, grouped by the section they belong to."""
    groups: Dict[Optional[str], List[int]] = {}
    for pin, electrodes in basing.pins.items():
        for electrode in electrodes:
            if electrode.code == code:
                groups.setdefault(electrode.section, []).append(pin)
    return {sec: tuple(sorted(pins)) for sec, pins in groups.items()}
