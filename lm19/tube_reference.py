"""The rows of the tube reference and what the window says about each.

A row is either a tester entry (a ``lamps.json`` type — what the tester
can measure) or a catalogue tube no tester entry serves (reference only:
it can be looked up and simulated, not measured). A row joins the tester
card, the catalogue tube and section behind it, the reference model it
uses and how many measurements of it the user has.

Rows of tester entries the catalogue does not describe yet still work:
their names then come from the reference model table and their kind from
the card. Everything here is plain data; the window only renders it.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple, Union

from lm19 import health_measurements as _health_store, measurements as _measurement_store
from lm19.constants import (
    FILE_NAME_PARTS,
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    TOPOLOGY_TRIODE_CONNECTED,
    MA_PER_A,
)
from lm19.data_paths import (
    datasheets_root, health_measurements_root, measurements_root, unreachable,
)
from lm19.tube_catalog import (
    ANODE_SIGNALS,
    ELECTRODE_ANODE,
    ELECTRODE_CATHODE,
    ELECTRODE_GRID1,
    ELECTRODE_GRID2,
    ELECTRODE_SHIELD,
    GROUNDABLE_ELECTRODES,
    KIND_BEAM_TETRODE,
    KIND_DIRECT_HEATED_TRIODE,
    KIND_DUAL_BEAM_TETRODE,
    KIND_DUAL_TRIODE,
    KIND_PENTODE,
    KIND_TRIODE,
    KIND_TRIODE_PENTODE,
    SIGNAL_G1,
    SIGNAL_G2,
    SIGNAL_H1,
    SIGNAL_H2,
    SIGNAL_K,
    SIGNAL_SCREEN,
    Basing,
    CatalogTube,
    Catalogue,
    FitProblem,
    Panel,
    PinElectrode,
    SearchTables,
    Source,
    TypicalMode,
    borrowed_model,
    catalogue,
    heater_option_for,
    index_tester_entries,
    is_cap,
    socket_fit_problems,
)
from lm19.tube_params import lookup_tube
from lm19.tube_search import named_so
from lm19.io_utils import stored_name
from lm19.label_formats import when_text

if TYPE_CHECKING:
    from lm19.config import LampConfig, LampNominal

log = logging.getLogger(__name__)

# ── what the pinout of a row is checked against ──
PINOUT_FITS_SOCKET = "fits_socket"          # agrees with the panel socket
PINOUT_MISFITS_SOCKET = "misfits_socket"    # the panel socket contradicts it
PINOUT_TWO_SOURCES = "two_sources"          # two datasheets agree
PINOUT_ONE_SOURCE = "one_source"            # one datasheet only
PINOUT_UNKNOWN = "unknown"                  # no pinout entered yet
PINOUT_VERDICTS = frozenset({PINOUT_FITS_SOCKET, PINOUT_MISFITS_SOCKET,
                             PINOUT_TWO_SOURCES, PINOUT_ONE_SOURCE,
                             PINOUT_UNKNOWN})

# ── why the tester cannot test a reference-only tube ──
BEYOND_HEATER_VOLTS = "beyond_heater_volts"      # its heater voltage exceeds the tester's
BEYOND_HEATER_AMPS = "beyond_heater_amps"        # its heater current exceeds the tester's
# ... and what keeps the nearest of its datasheet modes out of reach
BEYOND_PLATE_VOLTS = "beyond_plate_volts"        # the plate voltage
BEYOND_GRID_VOLTS = "beyond_grid_volts"          # the bias, deeper than the tester's
BEYOND_SCREEN_VOLTS = "beyond_screen_volts"      # the screen voltage
BEYOND_PLATE_AMPS = "beyond_plate_amps"          # the plate current
BEYOND_NO_MODE = "beyond_no_mode"                # no datasheet mode to test at
BEYOND_REASONS = frozenset({BEYOND_HEATER_VOLTS, BEYOND_HEATER_AMPS,
                            BEYOND_PLATE_VOLTS, BEYOND_GRID_VOLTS,
                            BEYOND_SCREEN_VOLTS, BEYOND_PLATE_AMPS,
                            BEYOND_NO_MODE})

# ── what a card measures of a tube of two systems, where it must be said ──
CARD_BOTH_SYSTEMS = "card_both_systems"      # both at once: what it states is the pair's
CARD_SCREEN_COMMON = "card_screen_common"    # one of them: the idle one loads their common screen
CARD_NOTES = frozenset({CARD_BOTH_SYSTEMS, CARD_SCREEN_COMMON})

# ── where a row of the modes table comes from ──
MODE_ROW_TESTER = "tester_card"                          # the tester card
MODE_ROW_TESTER_TRIODE = "tester_card_triode_connected"  # the card, triode wiring
MODE_ROW_SHEET = "datasheet"                             # a datasheet mode
MODE_ROW_KINDS = frozenset({MODE_ROW_TESTER, MODE_ROW_TESTER_TRIODE,
                            MODE_ROW_SHEET})

# ── quick kind groups of the filter bar ──
GROUP_TRIODES = "triodes"
GROUP_DUAL_TRIODES = "dual_triodes"
GROUP_PENTODES = "pentodes"
GROUP_TRIODE_PENTODES = "triode_pentodes"
KIND_GROUPS = (GROUP_TRIODES, GROUP_DUAL_TRIODES, GROUP_PENTODES,
               GROUP_TRIODE_PENTODES)
_GROUP_OF_KIND = {
    KIND_TRIODE: GROUP_TRIODES,
    KIND_DIRECT_HEATED_TRIODE: GROUP_TRIODES,
    KIND_DUAL_TRIODE: GROUP_DUAL_TRIODES,
    KIND_PENTODE: GROUP_PENTODES,
    KIND_BEAM_TETRODE: GROUP_PENTODES,
    KIND_DUAL_BEAM_TETRODE: GROUP_PENTODES,
    KIND_TRIODE_PENTODE: GROUP_TRIODE_PENTODES,
}

# ── heater classes of the filter bar ──
HEATER_6V3 = "6v3"
HEATER_12V6 = "12v6"
HEATER_SERIES = "series"         # current-heated, for a series string
HEATER_OTHER = "other"
HEATER_CLASSES = (HEATER_6V3, HEATER_12V6, HEATER_SERIES, HEATER_OTHER)
# the heater voltage of each class of the filter that is one
HEATER_CLASS_VOLTS = {HEATER_6V3: 6.3, HEATER_12V6: 12.6}

# ── the values of a table row (the tester's mode and S, Ri, mu) ──
TABLE_FIELDS = ("ua", "ug2", "ug1", "ia", "ig2", "s", "ri", "mu", "pa_max")

# ── module local constants ──
_VALUE_MATCH_REL = 0.02          # a sheet mode is at the tester point within this
_DIFFERENCE_REL = 0.02           # a card value differs from the sheet beyond this
_DATASHEET_GLOB = "{prefix}_*.pdf"
# the electrode a lead of the external connector is soldered to (an anode has a
# system to choose, the heater and the shield rules of their own)
_LEAD_ELECTRODES = {SIGNAL_G1: ELECTRODE_GRID1, SIGNAL_G2: ELECTRODE_GRID2,
                    SIGNAL_K: ELECTRODE_CATHODE}
_STAMP_TIME = "T"                # between the date and the time of a stamp


@dataclass(frozen=True)
class TubeRecord:
    """One row of the reference."""

    key: str
    names: Tuple[str, ...]
    kind: str
    tube: Optional[CatalogTube]
    section: Optional[str]
    basing: Optional[Basing]
    lamp: Optional["LampConfig"]
    model: Optional[str]
    model_borrowed_from: Optional[str]
    models: Tuple[str, ...]
    measurements: int
    health_records: int

    @property
    def base(self) -> Optional[str]:
        return self.basing.base if self.basing is not None else None

    @property
    def socket(self) -> str:
        return self.lamp.socket if self.lamp is not None else ""

    @property
    def reference_only(self) -> bool:
        return self.lamp is None

    @property
    def topology(self) -> Optional[str]:
        return self.lamp.topology if self.lamp is not None else None

    @property
    def systems_together(self) -> bool:
        """Whether the card measures the two systems of the tube at once: a
        one-anode card that names no system has their anodes joined on the
        tester's, and its current, S and limits are those of the pair."""
        return (self.lamp is not None and self.basing is not None
                and self.section is None and self.lamp.anodes < 2
                and len(self.basing.systems()) > 1)

    @property
    def heater(self) -> Tuple[Optional[float], Optional[float]]:
        """(volts, amps) the tube is heated with: the catalogue option the
        card uses, else the card itself (amps unknown for a voltage card)."""
        if self.tube is not None and self.tube.heater:
            option = (heater_option_for(self.tube, self.lamp)
                      if self.lamp is not None else None) or self.tube.heater[0]
            return option.uh, option.ih
        if self.lamp is None:
            return None, None
        return (self.lamp.uh or None), (self.lamp.ih or None)


@dataclass(frozen=True)
class ModeRow:
    """One row of the card's modes table."""

    kind: str
    mode_class: Optional[str]
    circuit: Optional[str]
    connection: str
    values: Dict[str, float]
    computed: FrozenSet[str]
    source: Optional[Source]
    note: str


@dataclass(frozen=True)
class ExternalLead:
    """What one signal of the external connector reaches on this tube."""

    signal: str
    pins: Tuple[int, ...]
    electrodes: Tuple[PinElectrode, ...]


@dataclass(frozen=True)
class Datasheet:
    path: Path
    maker: str


@dataclass(frozen=True)
class RecordFilter:
    """The filter bar: ``None`` means "any"."""

    group: Optional[str] = None
    socket: Optional[str] = None
    base: Optional[str] = None
    heater: Optional[str] = None
    with_measurements: bool = False
    tester_can: bool = False


# ── building the rows ───────────────────────────────────────────────────

def _count_json(folder: Path) -> int:
    return len(list(folder.glob("*.json"))) if folder.is_dir() else 0


def count_user_records(entries: Iterable[str]) -> Dict[str, Tuple[int, int]]:
    """(scan files, Health files) the user has for each tester entry; read
    from the stores' own roots, so a redirected store is what is counted."""
    stores = (measurements_root(_measurement_store._root()),
              health_measurements_root(_health_store._root()))
    # (a store on a drive that is not there is asked once, not for each tube)
    scans, health = (None if unreachable(store) else store for store in stores)

    def count(store: Optional[Path], entry: str) -> int:
        return 0 if store is None else _count_json(store / stored_name(entry))

    return {entry: (count(scans, entry), count(health, entry)) for entry in entries}


def _models_of(model: Optional[str]) -> Tuple[str, ...]:
    if model is None:
        return ()
    ref = lookup_tube(model)
    if ref is None:
        return ()
    sets = ((MODEL_TYPE_KOREN, ref.koren), (MODEL_TYPE_REEFMAN, ref.reefman),
            (MODEL_TYPE_DEMPWOLF, ref.dempwolf))
    return tuple(kind for kind, params in sets if params is not None)


def _card_kind(lamp: "LampConfig") -> str:
    if lamp.is_triode:
        return KIND_DUAL_TRIODE if lamp.anodes >= 2 else KIND_TRIODE
    return KIND_PENTODE


def _unique(names: Iterable[str], skip: Iterable[str]) -> Tuple[str, ...]:
    seen = set(skip)
    out = []
    for name in names:
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return tuple(out)


def linked_tubes(tube: CatalogTube, tubes: Iterable[CatalogTube]) -> List[Tuple[str, str]]:
    """(catalogue key, relation) of the tubes linked to *tube*: its own
    links first, then the tubes that link to it. A link (pin-compatible or
    similar) holds both ways, so the catalogue enters it on one side only."""
    out: List[Tuple[str, str]] = []
    seen = {tube.key}
    for link in tube.related:
        if link.tube not in seen:
            seen.add(link.tube)
            out.append((link.tube, link.relation))
    for other in sorted(tubes, key=lambda candidate: candidate.key):
        if other.key in seen:
            continue
        back = next((link for link in other.related if link.tube == tube.key), None)
        if back is not None:
            seen.add(other.key)
            out.append((other.key, back.relation))
    return out


def build_records(lamps: Sequence["LampConfig"], cat: Catalogue,
                  counts: Optional[Dict[str, Tuple[int, int]]] = None) -> List[TubeRecord]:
    """Every row: one per tester entry, then the catalogue tubes no tester
    entry serves. *counts* maps an entry to (scans, Health records)."""
    counts = counts or {}
    index = index_tester_entries(cat)
    rows: List[TubeRecord] = []
    for lamp in lamps:
        entry = lamp.tube_type
        link = index.get(entry)
        tube = cat.tubes.get(link.tube) if link is not None else None
        basing = cat.basings.get(tube.basing) if tube is not None and tube.basing else None
        if tube is not None:
            model = link.model
            names = _unique([tube.key, *(n.name for n in tube.names)], [entry])
            kind = tube.kind
        else:
            ref = lookup_tube(entry)
            model = ref.name if ref is not None else None
            names = _unique([ref.name] if ref is not None else [], [entry])
            kind = _card_kind(lamp)
        scans, health = counts.get(entry, (0, 0))
        rows.append(TubeRecord(
            key=entry, names=names, kind=kind, tube=tube,
            section=link.section if link is not None else None, basing=basing,
            lamp=lamp, model=model, model_borrowed_from=borrowed_model(tube, model, cat),
            models=_models_of(model), measurements=scans, health_records=health))
    # a tube whose tester entries are all missing from the cards (the
    # user's lamps.json) is still described: it shows for calculation only
    served = {row.tube.key for row in rows if row.tube is not None}
    for tube in cat.tubes.values():
        if tube.key in served:
            continue
        rows.append(TubeRecord(
            key=tube.key, names=_unique([n.name for n in tube.names], [tube.key]),
            kind=tube.kind, tube=tube, section=None,
            basing=cat.basings.get(tube.basing) if tube.basing else None,
            lamp=None, model=tube.model,
            model_borrowed_from=borrowed_model(tube, tube.model, cat),
            models=_models_of(tube.model), measurements=0, health_records=0))
    rows.sort(key=lambda r: r.key.casefold())
    return rows


def tubes_called(name: str, records: Sequence[TubeRecord],
                 tables: SearchTables) -> List[TubeRecord]:
    """The rows a name stands for, its type or another of its names, in any
    spelling: none for a tube nobody has entered, several for one the tester
    has more entries of (the two systems of an ECL82)."""
    return [records[index] for index in named_so(records, name, tables)]


def cards_of_a_model(model: str, lamps: "Sequence[LampConfig]") -> "List[LampConfig]":
    """The tester's cards of the tubes the reference model *model* is of: its
    own and those of its variants (the ECC83 and the ECC803 of a 12AX7), the
    plain one first. Not of a tube that has it on loan from another."""
    cards = [row.lamp for row in build_records(lamps, catalogue())
             if row.model == model and row.model_borrowed_from is None and row.lamp is not None]
    return sorted(cards, key=lambda card: len(card.tube_type))


# ── the table and the modes of a row ────────────────────────────────────

def _card_values(nominal: "Union[LampConfig, LampNominal]",
                 pentode: bool) -> Dict[str, float]:
    """A card's mode as table values; a zero on a card means "not given" —
    except the grid bias: a mode that has an anode voltage has its bias
    too, and a zero one is a value (the triode of the ECL82)."""
    raw = {"ua": nominal.ua, "ug1": nominal.ug1, "ia": nominal.ia,
           "s": nominal.s, "ri": nominal.r, "mu": nominal.k}
    if pentode:
        raw.update(ug2=nominal.ug2, ig2=nominal.ig2)
    return {k: float(v) for k, v in raw.items()
            if v or (k == "ug1" and nominal.ua)}


def table_values(record: TubeRecord, triode_connected: bool = False) -> Dict[str, float]:
    """The tester's mode and S, Ri, mu of a row (absent values left out).

    With *triode_connected* a pentode shows its card's triode-connected
    values (nothing when the card gives none); a triode is a triode in
    either view."""
    lamp = record.lamp
    if lamp is None:
        return {}
    pentode = not lamp.is_triode
    if triode_connected and pentode:
        tied = lamp.triode_connected
        values = _card_values(tied, False) if tied is not None else {}
    else:
        values = _card_values(lamp, pentode)
    if lamp.pa_max:
        values["pa_max"] = float(lamp.pa_max)
    return values


def own_modes(record: TubeRecord) -> Tuple[TypicalMode, ...]:
    """The datasheet modes of what the row stands for: of a tube of two
    different systems only those of the system the row measures."""
    if record.tube is None:
        return ()
    return tuple(mode for mode in record.tube.modes
                 if record.section is None or mode.section in (None, record.section))


def mode_rows(record: TubeRecord) -> List[ModeRow]:
    """The card's mode, its triode-connected mode, then the datasheet's."""
    rows: List[ModeRow] = []
    lamp = record.lamp
    if lamp is not None:
        pentode = not lamp.is_triode
        rows.append(ModeRow(MODE_ROW_TESTER, None, None, lamp.topology,
                            _card_values(lamp, pentode), frozenset(),
                            None, ""))
        if pentode and lamp.triode_connected is not None:
            rows.append(ModeRow(MODE_ROW_TESTER_TRIODE, None, None,
                                TOPOLOGY_TRIODE_CONNECTED,
                                _card_values(lamp.triode_connected, False),
                                frozenset(), None, ""))
    rows += [ModeRow(MODE_ROW_SHEET, mode.mode_class, mode.circuit,
                     mode.connection, dict(mode.values), mode.computed,
                     mode.source, mode.note) for mode in own_modes(record)]
    return rows


def _same(a: Optional[float], b: Optional[float], rel: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-9)


def sheet_twin(rows: Sequence[ModeRow]) -> Optional[ModeRow]:
    """The datasheet mode taken at the tester's own point, if any."""
    tester = next((r for r in rows if r.kind == MODE_ROW_TESTER), None)
    if tester is None:
        return None
    for row in rows:
        if row.kind != MODE_ROW_SHEET or row.connection != tester.connection:
            continue
        if all(_same(tester.values.get(k), row.values.get(k), _VALUE_MATCH_REL)
               for k in ("ua", "ug2", "ug1")):
            return row
    return None


def differing_values(tester: ModeRow, sheet: ModeRow,
                     names: Sequence[str] = ("s", "ri", "mu", "ia")) -> FrozenSet[str]:
    """The values the card states differently from the datasheet."""
    return frozenset(n for n in names
                     if n in tester.values and n in sheet.values
                     and not _same(tester.values[n], sheet.values[n], _DIFFERENCE_REL))


# ── wiring ──────────────────────────────────────────────────────────────

def pinout_verdict(record: TubeRecord, panel: Panel) -> Tuple[str, List[FitProblem]]:
    """How far the pinout of a row can be trusted, and why not when not."""
    if record.basing is None or record.tube is None:
        return PINOUT_UNKNOWN, []
    socket = panel.sockets.get(record.socket)
    if socket is not None and record.lamp is not None:
        problems = socket_fit_problems(record.tube, record.basing, socket,
                                       record.lamp, record.section)
        return (PINOUT_MISFITS_SOCKET, problems) if problems else (PINOUT_FITS_SOCKET, [])
    if record.basing.cross_check is not None:
        return PINOUT_TWO_SOURCES, []
    return PINOUT_ONE_SOURCE, []


def card_note(record: TubeRecord) -> Optional[str]:
    """What has to be known of a card of a tube of two systems before it is
    wired or read (one of ``CARD_NOTES``), ``None`` where nothing has."""
    lamp, basing = record.lamp, record.basing
    if lamp is None or basing is None:
        return None
    if record.systems_together:
        return CARD_BOTH_SYSTEMS
    # the system not measured keeps its bias and the screen voltage, and its
    # anode has no supply: the screen collects what its cathode emits
    if not lamp.is_triode and basing.is_common(ELECTRODE_GRID2):
        return CARD_SCREEN_COMMON
    return None


def anode_pins_of_tester(record: TubeRecord, panel: Panel) -> Dict[int, Tuple[int, ...]]:
    """Tester anode number (1, 2) -> the pins its supply reaches."""
    socket = panel.sockets.get(record.socket)
    if socket is None:
        return {}
    out = {}
    for number, signal in enumerate(ANODE_SIGNALS, start=1):
        pins = tuple(sorted(p for p, s in socket.pins.items() if s == signal))
        if pins:
            out[number] = pins
    return out


def _pins(basing: Basing, codes: Iterable[str], section: Optional[str],
          grounded: bool = False) -> Tuple[Tuple[int, ...], Tuple[PinElectrode, ...]]:
    """The terminals carrying one of *codes* and what they carry;
    *grounded* — those of them only that may be tied to ground."""
    codes = set(codes)
    pins, electrodes = [], []
    # a top terminal counts as a pin (``cap_pin``): an anode brought out
    # at the top of the bulb is reached by a lead of its own; it comes
    # after the pins of the base, the first terminal first
    for pin, els in sorted(basing.terminals().items(),
                           key=lambda item: (is_cap(item[0]), abs(item[0]))):
        if grounded and not {e.code for e in els} <= GROUNDABLE_ELECTRODES:
            continue
        for e in els:
            if e.code in codes and (section is None or e.section in (None, section)):
                pins.append(pin)
                electrodes.append(e)
                break
    return tuple(pins), tuple(electrodes)


def _section_by_anode(record: TubeRecord, sections: Sequence[str]) -> Dict[int, Optional[str]]:
    """The section each tester anode (0: A1, 1: A2) reaches (``None``: every
    anode of the tube); an anode not in the map stays unused. An entry
    measuring one system puts it on the anode its card measures with -- a
    two-anode card the other system on the other anode; a tube of one
    system, and one measured with both at once, has all it has on A1; a
    card measuring the systems in turn takes them in order."""
    measured, lamp = record.section, record.lamp
    if measured is None:
        return dict(enumerate(sections)) if sections and not record.systems_together else {0: None}
    first = (lamp.measuring_anode if lamp is not None else 1) - 1
    others = [s for s in sections if s != measured]
    if lamp is not None and lamp.anodes >= 2 and others:
        return {first: measured, 1 - first: others[0]}
    return {first: measured}


def external_wiring(record: TubeRecord, panel: Panel) -> List[ExternalLead]:
    """Signal of the external connector -> the pins of this tube it should
    reach, in the connector's own order, derived from the pinout."""
    if record.basing is None or record.tube is None or not panel.external_signals:
        return []
    basing = record.basing
    section_by_anode = _section_by_anode(record, basing.systems())
    heater = (heater_option_for(record.tube, record.lamp)
              if record.lamp is not None else None)

    def reached(signal: str) -> Tuple[Tuple[int, ...], Tuple[PinElectrode, ...]]:
        if signal in ANODE_SIGNALS:
            index = ANODE_SIGNALS.index(signal)
            if index in section_by_anode:
                return _pins(basing, [ELECTRODE_ANODE], section_by_anode[index])
        elif signal in _LEAD_ELECTRODES:
            return _pins(basing, [_LEAD_ELECTRODES[signal]], record.section)
        elif signal == SIGNAL_SCREEN:
            # a shield brought out together with a grid is driven with it:
            # grounded, its pin would short the grid's supply
            return _pins(basing, [ELECTRODE_SHIELD], record.section, grounded=True)
        elif signal in (SIGNAL_H1, SIGNAL_H2) and heater is not None:
            terminal = heater.between[0 if signal == SIGNAL_H1 else 1]
            return tuple(terminal), tuple(e for p in terminal for e in basing.pins.get(p, ())[:1])
        return (), ()

    return [ExternalLead(signal, *reached(signal)) for signal in panel.external_signals]


# ── neighbours, documents, filters ──────────────────────────────────────

def _features(record: TubeRecord, use_ri: bool) -> Optional[Tuple[float, ...]]:
    lamp = record.lamp
    if lamp is None:
        return None
    third = lamp.r if use_ri else lamp.k
    values = (lamp.s, lamp.pa_max or 0.0, third)
    if any(v <= 0 for v in values):
        return None
    return tuple(math.log(v) for v in values)


def similar_records(record: TubeRecord, records: Sequence[TubeRecord],
                    count: int) -> List[TubeRecord]:
    """The rows nearest *record* by S, Pa max and Ri (mu when the row has
    no Ri), of the same topology, nearest first. Another entry of the same
    tube (one half of a GU-29 beside both) is no analog of it."""
    if record.lamp is None:
        return []
    use_ri = record.lamp.r > 0
    own = _features(record, use_ri)
    if own is None:
        return []
    scored = []
    for other in records:
        if other.key == record.key or other.lamp is None:
            continue
        if record.tube is not None and other.tube is not None \
                and other.tube.key == record.tube.key:
            continue
        if other.lamp.topology != record.lamp.topology:
            continue
        theirs = _features(other, use_ri)
        if theirs is None:
            continue
        scored.append((math.dist(own, theirs), other.key, other))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [other for _, _, other in scored[:count]]


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def datasheet_folder() -> Path:
    """The local copies of tube datasheets: ``datasheets_dir`` of app.json."""
    return datasheets_root(_root())


def local_datasheets(record: TubeRecord, folder: Optional[Path] = None) -> List[Datasheet]:
    """The local PDF copies for a row; empty when the folder or the copies
    are missing (the window then offers none). A file is named
    ``<tube>_<publisher>.pdf``, with more words after it where one
    publisher has several documents of the tube. One called after another name
    of the tube (``6Zh4_...`` of the 6AC7) comes after them, by its whole name."""
    folder = folder or datasheet_folder()
    if not folder.is_dir():
        return []
    prefixes = [record.tube.key] if record.tube is not None else []
    prefixes += [p for p in (record.model, record.key) if p and p not in prefixes]
    seen, out = set(), []
    for prefix in prefixes:
        for path in sorted(folder.glob(_DATASHEET_GLOB.format(prefix=prefix))):
            if path.name in seen:
                continue
            seen.add(path.name)
            out.append(Datasheet(path, path.stem[len(prefix) + 1:].replace("_", " ")))
        if out:
            break
    others = [name.name for name in record.tube.names] if record.tube is not None else []
    for name in others:
        # (no name of a file, and that of the tube is taken already)
        if "/" in name or name in prefixes:
            continue
        for path in sorted(folder.glob(_DATASHEET_GLOB.format(prefix=name))):
            if path.name not in seen:
                seen.add(path.name)
                out.append(Datasheet(path, path.stem.replace("_", " ")))
    return out


@dataclass(frozen=True)
class ScanFile:
    """One of the user's scan files, as it says of itself."""

    path: Path
    lamp_id: str
    when: str
    name: str


def _stamp_of_a_record(stamp: str) -> str:
    """The moment in a file name, ``YYYY-MM-DDThh_mm_ss``, as a record has it;
    anything else (the name part of an imported file) as it is."""
    day, sep, time = stamp.partition(_STAMP_TIME)
    return f"{day}{sep}{time.replace('_', ':')}" if sep and day[:1].isdigit() else stamp


def user_scan_files(entry: str) -> List[ScanFile]:
    """The user's scan files of a tester entry, by the labels at the head of
    each (``labels_of_a_file``); what a file does not say its name tells
    (``<lamp id>__<time>__<name>.json``). The name alone has Latin letters
    only: two lamps called in another alphabet were both "_1" there. A missing
    folder is not created. Dated files come first, newest first; those that say
    no date after them."""
    folder = measurements_root(_measurement_store._root()) / stored_name(entry)
    if not folder.is_dir():
        return []
    files = []
    for path in folder.glob("*.json"):
        lamp_id, _, rest = path.stem.partition(FILE_NAME_PARTS)
        stamp, _, name = rest.partition(FILE_NAME_PARTS)
        said = _measurement_store.labels_of_a_file(path)
        taken = said.get("timestamp") or _stamp_of_a_record(stamp)
        files.append((taken, ScanFile(path, said.get("lamp_id") or lamp_id, when_text(taken),
                                      said.get("name") or name)))
    files.sort(key=lambda f: (f[0][:1].isdigit(), f[0], f[1].lamp_id), reverse=True)
    return [file for _taken, file in files]


def kind_group(record: TubeRecord) -> str:
    return _GROUP_OF_KIND.get(record.kind, GROUP_PENTODES)


def is_a_triode(record: TubeRecord) -> Optional[bool]:
    """Whether the tube of a row has no screen grid; ``None`` for a row that
    stands for both systems of a triode-pentode."""
    if record.lamp is not None:
        return record.lamp.is_triode
    return {GROUP_TRIODES: True, GROUP_DUAL_TRIODES: True,
            GROUP_PENTODES: False}.get(kind_group(record))


def heater_class(record: TubeRecord) -> str:
    """The class of the heater filter: a card heated by current belongs to
    a series string; otherwise the heater's voltage decides."""
    if record.lamp is not None and record.lamp.heated_by_current:
        return HEATER_SERIES
    uh, ih = record.heater
    if uh:
        return next((heater for heater, volts in HEATER_CLASS_VOLTS.items()
                     if math.isclose(uh, volts, rel_tol=_VALUE_MATCH_REL)), HEATER_OTHER)
    return HEATER_SERIES if ih else HEATER_OTHER


@dataclass(frozen=True)
class BeyondTester:
    """One reason the tester cannot test a tube; the window words it."""

    code: str                 # one of BEYOND_REASONS
    value: float = 0.0        # what the tube needs
    limit: float = 0.0        # what the tester gives


def _out_of_reach(values: Dict[str, float], limits: Dict[str, float]) -> List[BeyondTester]:
    """What the tester does not reach in a datasheet mode."""
    found = [BeyondTester(code, values[name], limits[limit])
             for name, limit, code in (("ua", "ua_max", BEYOND_PLATE_VOLTS),
                                       ("ug2", "ug2_max", BEYOND_SCREEN_VOLTS),
                                       ("ia", "ia_max", BEYOND_PLATE_AMPS))
             if name in values and values[name] > limits.get(limit, math.inf)]
    # the config states the deepest bias of the tester without its sign
    deepest = -limits.get("ug1_max", math.inf)
    bias = _bias_of(values)
    if bias < deepest:
        found.append(BeyondTester(BEYOND_GRID_VOLTS, bias, deepest))
    return found


def _bias_of(values: Dict[str, float]) -> float:
    """The grid bias of a datasheet mode: printed, or the drop the current of
    one tube makes over the cathode resistor (the least it can be: a pair may
    share the resistor); 0 where the sheet gives neither."""
    if "ug1" in values:
        return values["ug1"]
    current = values.get("ia", 0.0) + values.get("ig2", 0.0)
    return -values.get("rk", 0.0) * current / MA_PER_A


def fits_the_tester(record: TubeRecord,
                    limits: Dict[str, float]) -> Tuple[bool, List[BeyondTester]]:
    """Can the tester measure this row? A tester entry can by definition;
    a reference-only tube can when its heater and one of its datasheet
    modes fit the device limits. The reasons name what does not fit: of the
    modes, what is missing to the one that misses least."""
    if record.lamp is not None:
        return True, []
    reasons: List[BeyondTester] = []
    uh, ih = record.heater
    if uh is not None and uh > limits.get("uh_max", math.inf):
        reasons.append(BeyondTester(BEYOND_HEATER_VOLTS, uh, limits["uh_max"]))
    if ih is not None and ih > limits.get("ih_max", math.inf):
        reasons.append(BeyondTester(BEYOND_HEATER_AMPS, ih, limits["ih_max"]))
    misses = [("ug1" not in mode.values, _out_of_reach(mode.values, limits))
              for mode in own_modes(record)]
    if misses:
        # (a printed bias is told before one worked out of a resistor)
        reasons += min(misses, key=lambda miss: (
            len(miss[1]), miss[0], [abs(m.value / m.limit) for m in miss[1]]))[1]
    else:
        reasons.append(BeyondTester(BEYOND_NO_MODE))
    return not reasons, reasons


def passes(record: TubeRecord, flt: RecordFilter, limits: Dict[str, float]) -> bool:
    """Whether a row passes the filter bar."""
    if flt.group is not None and kind_group(record) != flt.group:
        return False
    if flt.socket is not None and record.socket != flt.socket:
        return False
    if flt.base is not None and record.base != flt.base:
        return False
    if flt.heater is not None and heater_class(record) != flt.heater:
        return False
    if flt.with_measurements and not (record.measurements or record.health_records):
        return False
    if flt.tester_can and not fits_the_tester(record, limits)[0]:
        return False
    return True
