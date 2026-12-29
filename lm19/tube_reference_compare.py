"""Tube types side by side, by their reference data.

Two to four tubes the user marks are compared; the first one marked is
the base and the others are read against it. Four views:

- parameters: the tester card's mode and S, Ri, mu, the limits, the
  heater, the reference models and the user's records, with the change
  from the base where the value is a number;
- pinouts: pin by pin against the base — the same pinout, another one
  (which pins), another base, or a pinout the reference does not have;
- typical modes: the datasheet modes grouped by kind (class family,
  circuit, connection), each tube's modes of each kind;
- curves: the reference models of the tubes on common grid levels and a
  common screen voltage.

Everything here is plain data; the window renders it.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.plotting.grids import is_screen_voltage
from lm19.tube_catalog import (
    ELECTRODE_BEAM_PLATES,
    ELECTRODE_FREE,
    ELECTRODE_GRID3,
    ELECTRODE_INTERNAL,
    KIND_BEAM_TETRODE,
    KIND_DUAL_BEAM_TETRODE,
    KIND_PENTODE,
    MODE_CIRCUIT_PUSH_PULL,
    MODE_CIRCUIT_SINGLE,
    MODE_CLASS_A,
    MODE_CLASS_A1,
    MODE_CLASS_A2,
    MODE_CLASS_AB,
    MODE_CLASS_AB1,
    MODE_CLASS_AB2,
    MODE_CLASS_B,
    MODE_CONNECTION_ULTRALINEAR,
    Panel,
    PinElectrode,
    TypicalMode,
)
from lm19.dempwolf import load_dempwolf_model
from lm19.reefman import load_reefman_model
from lm19.tube_reference import (
    TubeRecord,
    linked_tubes,
    own_modes,
    similar_records,
    table_values,
)
from lm19.tube_sim import load_model

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

# ── how many tubes are compared ──
COMPARE_MIN = 2
COMPARE_MAX = 4
# a value of a compared tube differing from the base's by this share or
# more is marked: below it two types are alike within the spread of the
# datasheets they come from
DIFFERENCE_SHOWN_REL = 0.05

# ── the rows of the parameters view, in the order shown ──
ROW_KIND = "row_kind"
ROW_BASE = "row_base_socket"
ROW_HEATER = "row_heater"
ROW_TESTER_MODE = "row_tester_mode"
ROW_IA = "row_ia"
ROW_IG2 = "row_ig2"
ROW_S = "row_s"
ROW_RI = "row_ri"
ROW_MU = "row_mu"
ROW_UA_MAX = "row_ua_max"
ROW_PA_MAX = "row_pa_max"
ROW_PG2_MAX = "row_pg2_max"
ROW_IK_MAX = "row_ik_max"
ROW_MODELS = "row_models"
ROW_MINE = "row_mine"
PARAM_ROWS = (ROW_KIND, ROW_BASE, ROW_HEATER, ROW_TESTER_MODE, ROW_IA, ROW_IG2,
              ROW_S, ROW_RI, ROW_MU, ROW_UA_MAX, ROW_PA_MAX, ROW_PG2_MAX,
              ROW_IK_MAX, ROW_MODELS, ROW_MINE)
# rows holding one number: the change from the base is given for them
NUMBER_ROWS = frozenset({ROW_IA, ROW_IG2, ROW_S, ROW_RI, ROW_MU, ROW_UA_MAX,
                         ROW_PA_MAX, ROW_PG2_MAX, ROW_IK_MAX})
# rows that tell rather than compare: never marked as differing
TOLD_ROWS = frozenset({ROW_MODELS, ROW_MINE})

# ── a pinout against the base's ──
PINOUT_SAME_AS_BASE = "same_as_base"          # every pin carries what the base's does
PINOUT_DIFFERS_FROM_BASE = "differs_from_base"  # the same base, other pins: not interchangeable
PINOUT_OTHER_BASE = "other_base"              # another base: it does not go into the base's socket
PINOUT_NOT_KNOWN = "not_known"                # one of the two pinouts is not in the reference
PINOUT_COMPARISONS = frozenset({PINOUT_SAME_AS_BASE, PINOUT_DIFFERS_FROM_BASE,
                                PINOUT_OTHER_BASE, PINOUT_NOT_KNOWN})

# ── how the tube of a mode is connected ──
# as itself: a triode, or a pentode with a supply for its screen — the same
# kind of mode for both, or a triode beside a pentode has none of its kinds
CONNECTION_OWN = "own"

# ── why a tube has no mode of a kind ──
MODES_NONE_OF_KIND = "none_of_kind"            # its datasheet gives none of this kind
MODES_NOT_IN_REFERENCE = "not_in_reference"    # the reference has no datasheet of it
MODE_ABSENCES = frozenset({MODES_NONE_OF_KIND, MODES_NOT_IN_REFERENCE})

# ── what the curves view does with a tube ──
CURVES_DRAWN = "curves_drawn"
CURVES_NO_MODEL = "curves_no_model"      # no reference model to draw
CURVES_SAME_MODEL = "curves_same_model"  # its model is a tube's drawn before: the curves would repeat
CURVES_NO_SCREEN = "curves_no_screen"    # a screen tube, and no tube gives a screen voltage
CURVE_STATES = frozenset({CURVES_DRAWN, CURVES_NO_MODEL, CURVES_SAME_MODEL, CURVES_NO_SCREEN})

# ── module local constants ──
# kinds drawn at a screen voltage whatever modes their datasheet gives
_SCREEN_KINDS = frozenset({KIND_PENTODE, KIND_BEAM_TETRODE, KIND_DUAL_BEAM_TETRODE})
# the model a tube is drawn with: the first one it has, Koren first
# because every reference model has its parameters
_MODEL_ORDER = (MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN, MODEL_TYPE_DEMPWOLF)
_MODEL_LOADERS: Dict[str, Callable[[str], object]] = {
    MODEL_TYPE_KOREN: load_model, MODEL_TYPE_REEFMAN: load_reefman_model,
    MODEL_TYPE_DEMPWOLF: load_dempwolf_model}
_FAMILY_OF_CLASS = {MODE_CLASS_A: MODE_CLASS_A, MODE_CLASS_A1: MODE_CLASS_A,
                    MODE_CLASS_A2: MODE_CLASS_A, MODE_CLASS_AB: MODE_CLASS_AB,
                    MODE_CLASS_AB1: MODE_CLASS_AB, MODE_CLASS_AB2: MODE_CLASS_AB,
                    MODE_CLASS_B: MODE_CLASS_B}
_CONNECTION_ORDER = (CONNECTION_OWN, MODE_CONNECTION_ULTRALINEAR,
                     TOPOLOGY_TRIODE_CONNECTED)
_CIRCUIT_ORDER = (MODE_CIRCUIT_SINGLE, MODE_CIRCUIT_PUSH_PULL)
_FAMILY_ORDER = (None, MODE_CLASS_A, MODE_CLASS_AB, MODE_CLASS_B)
# electrodes a pin may carry where nothing outside may be wired: alike
# for the purpose of fitting one tube's socket with another
_UNUSED = frozenset({ELECTRODE_INTERNAL, ELECTRODE_FREE})
# beam plates do the suppressor grid's job and are wired the same way
_SAME_ROLE = {ELECTRODE_BEAM_PLATES: ELECTRODE_GRID3}
# the rows read off the tester card's mode, and off its limits
_CARD_VALUE_OF_ROW = {ROW_IA: "ia", ROW_IG2: "ig2", ROW_S: "s", ROW_RI: "ri", ROW_MU: "mu"}
_LIMIT_OF_ROW = {ROW_UA_MAX: "ua_max_limit", ROW_PA_MAX: "pa_max",
                 ROW_PG2_MAX: "pig2_max", ROW_IK_MAX: "ia_max_limit"}
# grid levels of the curves: a round step of about a third of the mean
# bias, the outer levels at least this many steps apart, at most this
# many levels
LEVEL_STEPS = (0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0)
LEVEL_SHARE = 3.0
_LEVEL_SPREAD_STEPS = 2
_LEVELS_MAX = 6
_LEVEL_DIGITS = 6
UA_SPAN = 1.6                   # the curves run to this many of the highest tester Ua
# two screen voltages are one regime within this share of them: of a tester
# point and the common one of the curves, of two scans laid over a model
SAME_SCREEN_REL = 0.03
_TINY = 1e-12


# ── parameters ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ParamCell:
    """What one row holds for one tube, and how it stands against the base."""

    value: object                 # None: not known
    change: Optional[float]       # relative change from the base (number rows)
    differs: bool                 # marked as differing from the base


@dataclass(frozen=True)
class ParamRow:
    code: str
    cells: Tuple[ParamCell, ...]  # the base first, then the others in their order


def relative_change(value: Optional[float], base: Optional[float]) -> Optional[float]:
    """(value - base) / |base|; None when either is unknown or the base is zero."""
    if value is None or base is None or abs(base) < _TINY:
        return None
    return (value - base) / abs(base)


def models_in_order(record: TubeRecord) -> List[str]:
    """The model types a row has, in the order a plot takes them."""
    return [m for m in _MODEL_ORDER if m in record.models]


def load_reference_model(key: str, model_type: str) -> Optional["TubeModelProtocol"]:
    """The reference model *key* of one type (None: the type has none)."""
    loader = _MODEL_LOADERS.get(model_type)
    return loader(key) if loader is not None else None  # type: ignore[return-value]


def _heater_change(value: Tuple[Optional[float], Optional[float]],
                   base: Tuple[Optional[float], Optional[float]]) -> Optional[float]:
    """How much more power one heater (volts, amps) takes than another: a
    current says nothing of it beside another voltage. Two of which only the
    current is known -- tubes of a series string -- take it at one current;
    a heater of a voltage no sheet states against one that states it: None."""
    (uh, ih), (base_uh, base_ih) = value, base
    if uh and base_uh:
        return relative_change(ih * uh if ih else None, base_ih * base_uh if base_ih else None)
    return relative_change(ih, base_ih) if not uh and not base_uh else None


def _differs(change: Optional[float]) -> bool:
    return change is not None and abs(change) >= DIFFERENCE_SHOWN_REL - _TINY


def row_value(record: TubeRecord, code: str) -> object:
    """The value of one row of the parameters view for one tube."""
    lamp = record.lamp
    values = table_values(record)
    if code == ROW_KIND:
        return record.kind
    if code == ROW_BASE:
        return record.base, record.socket
    if code == ROW_HEATER:
        return record.heater
    if code == ROW_TESTER_MODE:
        if lamp is None:
            return None
        return values.get("ua"), values.get("ug2"), values.get("ug1")
    if code in _CARD_VALUE_OF_ROW:
        return values.get(_CARD_VALUE_OF_ROW[code])
    if code in _LIMIT_OF_ROW:
        return getattr(lamp, _LIMIT_OF_ROW[code]) if lamp is not None else None
    if code == ROW_MODELS:
        return record.models, record.model_borrowed_from
    if code == ROW_MINE:
        return record.measurements, record.health_records
    raise ValueError(f"unknown row {code!r}")


def _numbers_differ(a: Optional[float], b: Optional[float]) -> bool:
    """Two values of a group (a mode, a heater) differ: one is missing
    where the other is given, or they are apart by the shown share."""
    if a is None or b is None:
        return (a is None) != (b is None)
    return _differs(relative_change(a, b))


def _cell(code: str, value: object, base: object, is_base: bool) -> ParamCell:
    if is_base or code in TOLD_ROWS:
        return ParamCell(value, None, False)
    if code in NUMBER_ROWS:
        change = relative_change(value, base)  # type: ignore[arg-type]
        return ParamCell(value, change, _differs(change))
    if code == ROW_HEATER:
        # a voltage or a current one of the two does not state is no difference
        change = _heater_change(value, base)  # type: ignore[arg-type]
        return ParamCell(value, change, _differs(change) or any(
            _differs(relative_change(own, its)) for own, its in zip(value, base)))  # type: ignore[call-overload]
    if code == ROW_TESTER_MODE:
        if value is None or base is None:
            return ParamCell(value, None, (value is None) != (base is None))
        differs = any(_numbers_differ(a, b) for a, b in zip(value, base))  # type: ignore[call-overload]
        return ParamCell(value, None, differs)
    return ParamCell(value, None, value != base)


def parameter_rows(records: Sequence[TubeRecord]) -> List[ParamRow]:
    """The parameters view: one row per ``PARAM_ROWS`` code, a cell per
    tube; the first record is the base."""
    rows: List[ParamRow] = []
    for code in PARAM_ROWS:
        values = [row_value(r, code) for r in records]
        base = values[0] if values else None
        rows.append(ParamRow(code, tuple(_cell(code, v, base, i == 0)
                                         for i, v in enumerate(values))))
    return rows


# ── pinouts ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PinDifference:
    """A pin the two tubes use apart; a top terminal by its ``cap_pin``."""

    pin: int
    base: Tuple[PinElectrode, ...]
    other: Tuple[PinElectrode, ...]
    signal: Optional[str]          # what the base's tester socket puts on the pin


@dataclass(frozen=True)
class PinoutComparison:
    verdict: str
    differences: Tuple[PinDifference, ...]
    same_socket: bool              # both are tester entries of one socket
    renumbered: bool = False       # the sheets number the systems the other way


def _pin_use(electrodes: Sequence[PinElectrode],
             sections: Optional[Dict[str, str]] = None) -> frozenset:
    """What a pin is used for: a pin wired to nothing outside counts as
    unused whatever the datasheet calls it, beam plates as a suppressor;
    *sections* reads the tube's systems as another tube's."""
    sections = sections or {}
    return frozenset((_SAME_ROLE.get(e.code, e.code), sections.get(e.section, e.section))
                     for e in electrodes if e.code not in _UNUSED)


def _section_readings(ours: Dict[int, Tuple[PinElectrode, ...]],
                      theirs: Dict[int, Tuple[PinElectrode, ...]]) -> List[Dict[str, str]]:
    """Every way of reading the other tube's systems as the base's, its own
    numbering first. A sheet calls first whichever system it likes, so two
    tubes wired alike may number the same system 1 and 2."""
    mine = sorted({e.section for els in ours.values() for e in els if e.section})
    yours = sorted({e.section for els in theirs.values() for e in els if e.section})
    if len(mine) != len(yours) or not yours:
        return [{}]
    straight = {s: s for s in yours} if yours == mine else dict(zip(yours, mine))
    others = [dict(zip(yours, order)) for order in itertools.permutations(mine)]
    return [straight] + [m for m in others if m != straight]


def compare_pinout(base: TubeRecord, other: TubeRecord, panel: Panel) -> PinoutComparison:
    """The pinout of *other* read against the base's, pin by pin, under the
    numbering of its systems that leaves the fewest pins apart."""
    same_socket = bool(base.socket) and base.socket == other.socket
    if base.basing is None or other.basing is None:
        return PinoutComparison(PINOUT_NOT_KNOWN, (), same_socket)
    if base.basing.base != other.basing.base:
        return PinoutComparison(PINOUT_OTHER_BASE, (), same_socket)
    socket = panel.sockets.get(base.socket)
    ours, theirs = base.basing.terminals(), other.basing.terminals()
    readings = _section_readings(ours, theirs)
    best: Optional[List[PinDifference]] = None
    renumbered = False
    for index, reading in enumerate(readings):
        differences = []
        for pin in sorted(set(ours) | set(theirs)):
            mine, yours = ours.get(pin, ()), theirs.get(pin, ())
            if _pin_use(mine) != _pin_use(yours, reading):
                signal = socket.pins.get(pin) if socket is not None else None
                differences.append(PinDifference(pin, mine, yours, signal))
        if best is None or len(differences) < len(best):
            best = differences
            renumbered = index > 0 and any(k != v for k, v in reading.items())
    differences = best or []
    verdict = PINOUT_DIFFERS_FROM_BASE if differences else PINOUT_SAME_AS_BASE
    return PinoutComparison(verdict, tuple(differences), same_socket,
                            renumbered and not differences)


# ── typical modes ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModeKind:
    """A kind of typical mode: the class family (``None`` for a point of
    the characteristics), the circuit and how the tube is connected
    (``CONNECTION_OWN`` or one of the other connections of a pentode)."""

    family: Optional[str]
    circuit: str
    connection: str


@dataclass(frozen=True)
class ModeCell:
    modes: Tuple[TypicalMode, ...]    # the tube's modes of the kind, as the sheet lists them
    absence: Optional[str]            # why there are none (``MODE_ABSENCES``)


def mode_family(mode_class: Optional[str]) -> Optional[str]:
    """A1 and A2 are of family A, AB1 and AB2 of AB."""
    return _FAMILY_OF_CLASS.get(mode_class) if mode_class is not None else None


def kind_of(mode: TypicalMode) -> ModeKind:
    connection = (CONNECTION_OWN if mode.connection in (TOPOLOGY_TRIODE, TOPOLOGY_PENTODE)
                  else mode.connection)
    return ModeKind(mode_family(mode.mode_class), mode.circuit, connection)


def _kind_order(kind: ModeKind) -> Tuple[int, int, int]:
    def place(order: Sequence[object], value: object) -> int:
        return order.index(value) if value in order else len(order)
    return (place(_CONNECTION_ORDER, kind.connection), place(_CIRCUIT_ORDER, kind.circuit),
            place(_FAMILY_ORDER, kind.family))


def mode_kinds(records: Sequence[TubeRecord]) -> List[ModeKind]:
    """Every kind of mode any of the tubes has, in the order shown:
    connection, then circuit, then class family."""
    kinds = {kind_of(m) for r in records for m in own_modes(r)}
    return sorted(kinds, key=_kind_order)


def mode_cell(record: TubeRecord, kind: ModeKind) -> ModeCell:
    if record.tube is None:
        return ModeCell((), MODES_NOT_IN_REFERENCE)
    modes = tuple(m for m in own_modes(record) if kind_of(m) == kind)
    return ModeCell(modes, None if modes else MODES_NONE_OF_KIND)


# ── curves ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CurveTube:
    key: str
    state: str                         # ``CURVE_STATES``
    model: Optional[str]               # the reference model drawn (its key)
    model_type: Optional[str]
    same_as: Optional[str]             # the tube whose model it shares
    screen: float                      # the screen voltage it is drawn at; 0 for a triode
    point: Optional[Tuple[float, float]]  # its tester mode (Ua, Ia) on the plot
    pa_max: Optional[float]


@dataclass(frozen=True)
class CurvePlan:
    tubes: Tuple[CurveTube, ...]
    levels: Tuple[float, ...]          # common grid levels, least negative first
    screen: Optional[float]            # the common screen voltage; None without a pentode
    ua_end: float


class RatedPoint(NamedTuple):
    """The mode a tube's curves are drawn around."""

    ua: float
    ug1: float
    ug2: float
    ia: Optional[float]        # None: the mode gives no current, no point to mark
    from_card: bool            # the tester card's mode, else a datasheet's


def operating_point(record: TubeRecord) -> Optional[RatedPoint]:
    """The tester card's mode; else the first datasheet mode giving Ua and
    Ug1 -- preferring one that gives Ia too and, for a tube with a screen,
    its screen voltage."""
    lamp = record.lamp
    if lamp is not None and lamp.ua > 0:
        return RatedPoint(lamp.ua, lamp.ug1, 0.0 if lamp.is_triode else lamp.ug2,
                          lamp.ia, True)
    if record.tube is None:
        return None
    usable = [m.values for m in own_modes(record)
              if m.values.get("ua") and "ug1" in m.values]
    if not usable:
        return None
    screen = record.kind in _SCREEN_KINDS
    values = min(usable, key=lambda v: (not v.get("ia"), screen and not v.get("ug2")))
    return RatedPoint(values["ua"], values["ug1"], values.get("ug2", 0.0),
                      values.get("ia") or None, False)


def _has_screen(record: TubeRecord) -> bool:
    """A tube drawn at a screen voltage: by its card when it has one, else
    by its kind -- a reference-only pentode may give no whole mode."""
    if record.lamp is not None:
        return not record.lamp.is_triode
    if record.kind in _SCREEN_KINDS:
        return True
    point = operating_point(record)
    return point is not None and is_screen_voltage(point.ug2)


def _screen_of(record: TubeRecord) -> Optional[float]:
    """The screen voltage a tube with a screen is rated at, if it gives one."""
    point = operating_point(record)
    if point is not None and is_screen_voltage(point.ug2):
        return point.ug2
    for mode in own_modes(record):
        ug2 = mode.values.get("ug2")
        if ug2 is not None and is_screen_voltage(ug2):
            return ug2
    return None


def common_levels(biases: Sequence[float]) -> Tuple[float, ...]:
    """Round grid levels spanning the biases of the tubes compared: a step
    of about a third of their mean bias, from the least negative bias
    (rounded towards zero) to the most negative one (rounded away), at
    least two steps wide, none above zero, at most ``_LEVELS_MAX`` of them.
    A tube specified at zero bias (the triode of an ECL82) has its curve at
    zero."""
    biases = [min(b, 0.0) for b in biases]
    if not biases:
        return ()
    negative = [-b for b in biases if b < 0]
    target = (sum(negative) / len(negative) / LEVEL_SHARE if negative
              else LEVEL_STEPS[0])
    start = min(range(len(LEVEL_STEPS)),
                key=lambda i: abs(math.log(LEVEL_STEPS[i] / target)))
    for step in LEVEL_STEPS[start:]:
        top = math.ceil(max(biases) / step - _TINY) * step
        bottom = math.floor(min(biases) / step + _TINY) * step
        if top - bottom < _LEVEL_SPREAD_STEPS * step - _TINY:
            top, bottom = top + step, bottom - step
        top = min(top, 0.0)
        bottom = min(bottom, top - _LEVEL_SPREAD_STEPS * step)
        count = int(round((top - bottom) / step)) + 1
        if count <= _LEVELS_MAX:
            break
    return tuple(round(top - i * step, _LEVEL_DIGITS) for i in range(count))


def curve_plan(records: Sequence[TubeRecord]) -> CurvePlan:
    """What the curves view draws: each tube's model once (a model two
    tubes share is drawn for the first), on common levels and screen."""
    points = {r.key: operating_point(r) for r in records}
    screen = next((s for s in (_screen_of(r) for r in records if _has_screen(r))
                   if s is not None), None)
    levels = common_levels([p.ug1 for p in points.values() if p is not None])
    plates = [p.ua for p in points.values() if p is not None]
    ua_end = max(plates) * UA_SPAN if plates else 0.0
    drawn: Dict[str, str] = {}
    tubes: List[CurveTube] = []
    for record in records:
        own = points[record.key]
        has_screen = _has_screen(record)
        tube_screen = screen if (screen is not None and has_screen) else 0.0
        model_type = next(iter(models_in_order(record)), None)
        if record.model is None or model_type is None:
            state, same_as = CURVES_NO_MODEL, None
        elif has_screen and screen is None:
            state, same_as = CURVES_NO_SCREEN, None
        elif record.model in drawn:
            state, same_as = CURVES_SAME_MODEL, drawn[record.model]
        else:
            state, same_as = CURVES_DRAWN, None
            drawn[record.model] = record.key
        point = None
        if own is not None and own.ia is not None and (
                tube_screen == 0.0 or abs(own.ug2 - tube_screen) <= SAME_SCREEN_REL * tube_screen):
            point = (own.ua, own.ia)
        pa = record.lamp.pa_max if record.lamp is not None else None
        tubes.append(CurveTube(record.key, state, record.model if model_type else None,
                               model_type, same_as, tube_screen, point, pa))
    return CurvePlan(tuple(tubes), levels, screen, ua_end)


# ── marking ─────────────────────────────────────────────────────────────

def analogs_to_mark(record: TubeRecord, records: Sequence[TubeRecord],
                    limit: int = COMPARE_MAX) -> List[str]:
    """The row and its analogs among the rows, up to *limit* in all: other
    entries of the same tube and section, the tubes the catalogue links it
    to, then the rows nearest by values."""
    keys = [record.key]

    def add(other: TubeRecord) -> None:
        if other.key not in keys and len(keys) < limit:
            keys.append(other.key)

    if record.tube is not None:
        for other in records:
            if other.tube is not None and other.tube.key == record.tube.key \
                    and other.section == record.section:
                add(other)
        tubes = [other.tube for other in records if other.tube is not None]
        for key, _relation in linked_tubes(record.tube, tubes):
            for other in records:
                if other.tube is not None and other.tube.key == key:
                    add(other)
    for other in similar_records(record, records, limit):
        add(other)
    return keys
