
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from lm19.constants import (
    SCAN_UG1_STEP_SMALL_IA_V,
    SCAN_UG1_STEP_V,
    SMALL_IA_AT_REST_MA,
    TOPOLOGIES,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    MA_PER_A,
)
from lm19.io_utils import RecordUnreadable, read_record

log = logging.getLogger(__name__)


@dataclass
class LampRange:
    min: float
    max: float
    step: float


@dataclass(frozen=True)
class LampNominal:
    """The catalogue values of a tube in ONE way of connecting it: the
    operating point and what the tube shows there."""

    ua: float
    ug1: float
    ug2: float
    ia: float
    ig2: float
    s: float
    r: float
    k: float


# The catalogue values a nominal is made of, as the lamp cards name them.
NOMINAL_KEYS = ("ua", "ug1", "ug2", "ia", "ig2", "s", "r", "k")


@dataclass
class LampConfig:
    tube_type: str
    socket: str
    anodes: int
    warmup_s: int
    topology: str  # "triode" or "pentode"
    uh: float
    ih: float
    ug1: float
    ua: float
    ia: float
    ug2: float
    ig2: float
    s: float
    r: float
    k: float
    ranges: Dict[str, LampRange]
    limits: Dict[str, float]
    pa_max: Optional[float] = None
    pig2_max: Optional[float] = None
    ua_max_limit: Optional[float] = None
    ia_max_limit: Optional[float] = None
    ra: Optional[float] = None
    anode_default: Optional[int] = None
    # The catalogue values of a pentode with its screen tied to the
    # anode — another tube as far as its numbers go. None: the card
    # gives none.
    triode_connected: Optional[LampNominal] = None

    @property
    def is_triode(self) -> bool:
        """True triode — no screen grid, Ug2 not applicable."""
        return self.topology == TOPOLOGY_TRIODE

    @property
    def heated_by_current(self) -> bool:
        """A card heating the tube with a series-string current, not a voltage."""
        return self.uh <= 0 < self.ih

    @property
    def limits_missing(self) -> Tuple[str, ...]:
        """The powers this card does not limit, by the names of their fields:
        a run of the tube has nothing to stop at."""
        given = {_PA_MAX: self.pa_max, **({} if self.is_triode else {_PG2_MAX: self.pig2_max})}
        return tuple(name for name, limit in given.items() if not limit)

    @property
    def measuring_anode(self) -> int:
        """The tester anode (1 or 2) the card measures with until the user
        picks the other: anode 2 only on a two-anode card that names it."""
        return 2 if self.anodes >= 2 and self.anode_default == 2 else 1

    @property
    def ua_reach(self) -> float:
        """How far the anode of this tube goes by itself: to what its card
        allows it, within what the tester gives."""
        gives = self.limits.get("ua_max", DEFAULT_LIMITS["ua_max"])
        return min(gives, self.ua_max_limit) if self.ua_max_limit else gives

    @property
    def scan_ug1_step(self) -> float:
        """The step of the grid a scan of this tube is offered with, V."""
        return SCAN_UG1_STEP_SMALL_IA_V if self.ia <= SMALL_IA_AT_REST_MA else SCAN_UG1_STEP_V

    @property
    def only_anode(self) -> Optional[int]:
        """The tester anode a pentode has to be on to have one at all: on the
        other its screen stands fed alone and takes the whole cathode current.
        None where no harm comes of either: a triode, or a pentode of two
        equal systems whose card does not name the second."""
        if self.is_triode:
            return None
        return 1 if self.anodes < 2 else (2 if self.anode_default == 2 else None)

    def nominal_for(self, mode: Optional[str]) -> Optional[LampNominal]:
        """The catalogue values a measurement taken in ``mode`` is
        compared with. A pentode measured with its screen tied to the
        anode has the internal resistance and the amplification factor
        of a triode: against the pentode values it reads "weak" whatever
        its state. It is compared with the values of that connection —
        or, where the card gives none, with nothing (``None``)."""
        if mode == TOPOLOGY_TRIODE_CONNECTED and not self.is_triode:
            return self.triode_connected
        return LampNominal(**{key: float(getattr(self, key))
                              for key in NOMINAL_KEYS})


DEFAULT_LIMITS = {
    "ua_max": 300.0,
    "ug2_max": 300.0,
    "ug1_max": 24.0,
    "uh_max": 15.0,
    "ih_max": 2.5,
    "ia_max": 200.0,
    "ig2_max": 40.0,     # the screen supply's rating; the firmware's OVERIG sits at the top of this scale
}

# A card's ``ih_max`` is the NOMINAL heater current of the data sheet, in mA,
# at the heater connection of the card; the loader converts it to A and adds
# the headroom. ``uh_max`` carries its own already: it is the highest heater
# voltage the sheet prints, or the nominal one with the same 10 %.
IH_MAX_HEADROOM = 1.1


# What can be wrong with a field of a card. The words are the ends of the keys
# the window has its texts under (``msg.<word>``).
CARD_FIELD_MISSING = "card_field_missing"
CARD_FIELD_NOT_A_NUMBER = "card_field_not_a_number"
CARD_FIELD_NOT_AN_OBJECT = "card_field_not_an_object"
CARD_WORD_UNKNOWN = "card_word_unknown"
CARD_FIELD_IMPOSSIBLE = "card_field_impossible"     # a limit below nothing, a heater of 63 V
CARD_FIELD_UNKNOWN = "card_field_unknown"       # a limit under a mistyped name is no limit
CARD_LIMIT_MISSING = "card_limit_missing"
CARD_PROBLEMS = frozenset({
    CARD_FIELD_MISSING, CARD_FIELD_NOT_A_NUMBER, CARD_FIELD_NOT_AN_OBJECT, CARD_FIELD_IMPOSSIBLE,
    CARD_WORD_UNKNOWN, CARD_FIELD_UNKNOWN, CARD_LIMIT_MISSING,
})
# ... with the card in use all the same.
_CARD_STAYS_WITH = frozenset({CARD_FIELD_UNKNOWN, CARD_LIMIT_MISSING})

# Marks a line of the log that says what the window tells the user itself, in
# the language of the interface: the list of what was logged at the start is
# without it, or it would go on saying what has been put right since.
TOLD_BY_THE_WINDOW = "told_by_the_window"

# ── module local constants ──
_FIELDS_OF_A_CARD = frozenset({
    "type", "socket", "topology", "anodes", "anode_default", "warmup_s",
    "uh", "uh_max", "ih", "ih_max", "ua", "ua_max", "ug1", "ug2", "ug2_max",
    "ia", "ia_max", "ig2", "s", "r", "k", "Pa_max", "Pig2_max", "Ra",
    "ranges", "limits", TOPOLOGY_TRIODE_CONNECTED,
})
_COMMENT_MARK = "_"         # a field of a card that is a remark begins with it
# The powers a tube bears, by the fields of its card: what a run is held to.
_PA_MAX, _PG2_MAX = "Pa_max", "Pig2_max"
# The grid is the one figure of a card below zero.
_BELOW_ZERO = "ug1"


def _default_range(center: float, max_val: float, step: float, span: float) -> LampRange:
    """*span* to both sides of a point, as far as the instrument reaches; a
    point beyond it (a 6L6G is specified at 350 V) leaves the top *span* of
    the reach, and not a range of one voltage."""
    high = min(max_val, center + span)
    low = max(0.0, min(center - span, high - span))
    return LampRange(min=low, max=high, step=step)


def _resolve_paths() -> Path:
    return Path(__file__).resolve().parents[1]


class LampsFileError(ValueError):
    """The file of the cards cannot be read at all; the message names it."""


@dataclass(frozen=True)
class ConfigProblem:
    """What of a config file is not in force. Without a ``key`` — the file as
    a whole: it cannot be read, ``why`` says it, or is not there. With one — a
    value of it: what the file has (``asked``) and what is in force instead
    (``stands``)."""

    path: Path
    why: str = ""
    key: str = ""
    asked: object = None
    stands: object = None

    def __str__(self) -> str:
        if self.key:
            return (f"{self.path}: {self.key!r} is {self.asked!r} there; "
                    f"in force is {self.stands!r}")
        return f"{self.path}: {self.why or 'there is no such file'}"


@dataclass(frozen=True)
class CardProblem:
    """What is wrong with a card of ``lamps.json``: the tube it is of, the
    field, what kind of slip it is (one of ``CARD_PROBLEMS``) and what stands
    there."""

    tube: str
    field: str
    problem: str
    value: str = ""

    @property
    def card_is_lost(self) -> bool:
        """The program is without the card. (A field it does not know leaves
        the rest of the card in use.)"""
        return self.problem not in _CARD_STAYS_WITH

    def __str__(self) -> str:
        value = f" ({self.value})" if self.value else ""
        return f"{self.tube}: field {self.field!r}: {self.problem}{value}"


class _CardError(ValueError):
    """A field of a card that cannot be used."""

    def __init__(self, field: str, problem: str, value: object = None) -> None:
        super().__init__(field, problem)
        self.field, self.problem = field, problem
        self.value = "" if value is None else repr(value)


def _number(value: object, name: str) -> float:
    try:
        number = math.nan if isinstance(value, bool) else float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number):
        raise _CardError(name, CARD_FIELD_NOT_A_NUMBER, value)
    if number < 0.0 and _BELOW_ZERO not in name.split("."):
        raise _CardError(name, CARD_FIELD_IMPOSSIBLE, value)
    # (the minus forgotten: a test was planned at 0 V, and led an EL84 to 18.7 W)
    if number > 0.0 and name.split(".")[-1] == _BELOW_ZERO:
        raise _CardError(name, CARD_FIELD_IMPOSSIBLE, value)
    return number


def _figure(card: Dict[str, Any], key: str, default: float = 0.0, *, of: str = "") -> float:
    """A figure of a card; ``default`` where the card has none. ``of`` — the
    part of the card it is in, for the name of the field."""
    value = card.get(key)
    return default if value is None else _number(value, f"{of}.{key}" if of else key)


def _figure_or_none(card: Dict[str, Any], key: str) -> Optional[float]:
    return None if card.get(key) is None else _figure(card, key)


def _figure_it_needs(card: Dict[str, Any], key: str) -> float:
    if card.get(key) is None:
        raise _CardError(key, CARD_FIELD_MISSING)
    return _figure(card, key)


def _part(card: Dict[str, Any], key: str, of: str = "") -> Dict[str, Any]:
    """A part of a card that is an object; empty where the card has none."""
    value = card.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise _CardError(f"{of}.{key}" if of else key, CARD_FIELD_NOT_AN_OBJECT, value)
    return value


def _heater_maximum(tube: str, key: str, unit: str, nominal: float, card_max: float) -> float:
    """The most a card allows the heater, never under the heater the same
    card gives (a maximum below the nominal, seen on 12.6 V tubes carrying
    6.9 V, would silently hold the heater at under-voltage)."""
    if not 0 < card_max < nominal:
        return card_max
    log.warning("%s: %s=%.2f%s below the nominal %.2f%s — flooring at nominal+%d%%",
                tube, key, card_max, unit, nominal, unit, round((IH_MAX_HEADROOM - 1) * 100))
    return nominal * IH_MAX_HEADROOM


def _by_its_names(card: Dict[str, Any]) -> Dict[str, Any]:
    """A card with its fields under the names the program has for them, in
    whatever case they were typed: ``pa_max`` beside a dozen names in small
    letters was no ``Pa_max``, and a tube of 1.5 W went to 8.4."""
    names = {name.lower(): name for name in _FIELDS_OF_A_CARD}
    own = {names.get(str(key).lower(), key): value for key, value in card.items()}
    # (typed twice, the one under the right name holds)
    return {**own, **{key: card[key] for key in card if key in _FIELDS_OF_A_CARD}}


def _heater_the_tester_gives(card: Dict[str, Any], key: str,
                             device: Dict[str, float]) -> float:
    """The heater of a card, V or A: 63 typed for 6.3 stood in the field as the
    15 V the tester gives at most."""
    level = _figure(card, key)
    if level > device[f"{key}_max"]:
        raise _CardError(key, CARD_FIELD_IMPOSSIBLE, card[key])
    return level


def _lamp_of(item: object, device: Dict[str, float]) -> LampConfig:
    """A tube as its card gives it, held to the limits of the instrument.
    ``_CardError`` — a field of the card cannot be used."""
    if not isinstance(item, dict):
        raise _CardError("{…}", CARD_FIELD_NOT_AN_OBJECT, item)
    item = _by_its_names(item)
    tube = item.get("type")
    if not isinstance(tube, str) or not tube.strip():
        raise _CardError("type", CARD_FIELD_MISSING)
    topology = item.get("topology", TOPOLOGY_PENTODE)
    if not isinstance(topology, str) or topology not in TOPOLOGIES:
        raise _CardError("topology", CARD_WORD_UNKNOWN, topology)

    limits = device.copy()
    limits.update({key: min(_number(value, f"limits.{key}"), device.get(key, math.inf))
                   for key, value in _part(item, "limits").items()})
    # Per-lamp top-level limit overrides: they stand on the
    # lamp card; if the loader ignored them, the per-lamp heater/screen
    # protection would be dead. The device limit stays the hard ceiling.
    # Units: uh_max V (a maximum), ih_max mA (the nominal of the data
    # sheet, converted here), ug2_max V.
    uh, ih = (_heater_the_tester_gives(item, key, device) for key in ("uh", "ih"))
    uh_max, ih_max = _figure_or_none(item, "uh_max"), _figure_or_none(item, "ih_max")
    if uh_max is not None:
        limits["uh_max"] = min(device["uh_max"],
                               _heater_maximum(tube, "uh_max", "V", uh, uh_max))
    if ih_max is not None:
        limits["ih_max"] = min(device["ih_max"], _heater_maximum(
            tube, "ih_max", "A", ih, ih_max / MA_PER_A * IH_MAX_HEADROOM))
    ug2_max = _figure_or_none(item, "ug2_max")
    if ug2_max is not None:
        limits["ug2_max"] = min(device["ug2_max"], ug2_max)

    ua_max_limit = _figure_or_none(item, "ua_max")
    # What a scan is offered does not go above what the card allows the
    # anode, though the instrument does: 300 V for a tube of 130.
    ua_reach = min(limits["ua_max"], ua_max_limit or limits["ua_max"])
    ua, ug1, ug2 = (_figure_it_needs(item, key) for key in ("ua", "ug1", "ug2"))
    ranges = {
        "ua": _default_range(ua, ua_reach, 10.0, 50.0),
        "ug1": _default_range(abs(ug1), limits["ug1_max"], 1.0, 5.0),
        "ug2": _default_range(ug2, limits["ug2_max"], 10.0, 50.0),
    }
    given = _part(item, "ranges")
    for key in given:
        name, own = f"ranges.{key}", _part(given, key, of="ranges")
        top = _figure(own, "max", of=name)
        if own and top <= _figure(own, "min", of=name):
            raise _CardError(f"{name}.max", CARD_FIELD_IMPOSSIBLE if "max" in own else CARD_FIELD_MISSING,
                             own.get("max"))
        if key == "ug2":
            # An explicit card range must not exceed the per-lamp
            # screen-voltage cap.
            top = min(top, limits["ug2_max"])
        ranges[key] = LampRange(min=_figure(own, "min", of=name), max=top,
                                step=_figure(own, "step", 1.0, of=name))

    # a card keeps the values of a mode under the name of that mode
    tied = _part(item, TOPOLOGY_TRIODE_CONNECTED)
    if _figure(item, "anodes", 1.0) not in (1.0, 2.0):
        raise _CardError("anodes", CARD_WORD_UNKNOWN, item["anodes"])
    anodes = int(_figure(item, "anodes", 1.0))
    anode_default = _figure_or_none(item, "anode_default")
    if anode_default not in (None, 1.0, 2.0):
        raise _CardError("anode_default", CARD_WORD_UNKNOWN, item["anode_default"])
    return LampConfig(
        tube_type=tube,
        socket=str(item.get("socket") or ""),
        anodes=anodes,
        warmup_s=int(_figure(item, "warmup_s", 120.0)),
        topology=topology,
        uh=uh,
        ih=ih,
        ug1=ug1,
        ua=ua,
        ia=_figure(item, "ia"),
        ug2=ug2,
        ig2=_figure(item, "ig2"),
        s=_figure(item, "s"),
        r=_figure(item, "r"),
        k=_figure(item, "k"),
        ranges=ranges,
        limits=limits,
        pa_max=_figure_or_none(item, _PA_MAX),
        pig2_max=_figure_or_none(item, _PG2_MAX),
        ua_max_limit=ua_max_limit,
        ia_max_limit=_figure_or_none(item, "ia_max"),
        ra=_figure_or_none(item, "Ra"),
        anode_default=int(anode_default) if anodes > 1 and anode_default else None,
        triode_connected=(LampNominal(**{
            key: _figure(tied, key, of=TOPOLOGY_TRIODE_CONNECTED) for key in NOMINAL_KEYS})
            if tied else None),
    )


def _name_of_the_card(item: object, number: int) -> str:
    """The tube a card is of or, with none named, where it stands in the file
    and the texts in it: a slip in the word ``type`` leaves the name of the
    tube under another one."""
    texts = {key: value for key, value in item.items()
             if isinstance(value, str)} if isinstance(item, dict) else {}
    if texts.get("type", "").strip():
        return texts["type"]
    said = ", ".join(f"{key}: {value}" for key, value in texts.items())
    return f"#{number} ({said})" if said else f"#{number}"


def lamps_file() -> Path:
    """The file of the cards of the tubes."""
    return _resolve_paths() / "config" / "lamps.json"


def read_lamp_cards() -> Tuple[List[LampConfig], List[CardProblem]]:
    """The tubes of ``lamps.json``, and what is wrong with its cards.

    A card with a slip in it costs that one tube, not the list: it is left
    out, named with the field, and logged. ``FileNotFoundError`` — there is
    no such file; ``LampsFileError`` — it cannot be read at all."""
    path = lamps_file()
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")
    try:
        cards = read_record(path).get("lamps")
    except RecordUnreadable as exc:
        raise LampsFileError(f"{path}: {exc}") from exc
    if not isinstance(cards, list):
        raise LampsFileError(f"{path}: it has no list 'lamps'")

    device = load_device_limits()
    lamps: List[LampConfig] = []
    problems: List[CardProblem] = []
    for number, item in enumerate(cards, start=1):
        name = _name_of_the_card(item, number)
        try:
            lamps.append(_lamp_of(item, device))
        except _CardError as exc:
            problems.append(CardProblem(name, exc.field, exc.problem, exc.value))
            continue
        problems += [CardProblem(name, key, CARD_FIELD_UNKNOWN) for key in _by_its_names(item)
                     if key not in _FIELDS_OF_A_CARD and not key.startswith(_COMMENT_MARK)]
        problems += [CardProblem(name, key, CARD_LIMIT_MISSING) for key in lamps[-1].limits_missing]
    for problem in problems:
        log.warning("%s: %s — %s", path, problem,
                    "the card is left out" if problem.card_is_lost else "the card stays",
                    extra={TOLD_BY_THE_WINDOW: True})
    return lamps, problems


def load_lamps() -> List[LampConfig]:
    """The tubes of ``lamps.json`` whose cards can be used."""
    return read_lamp_cards()[0]


def read_device_limits() -> Tuple[Dict[str, float], List[ConfigProblem]]:
    """The limits of the instrument, ``config/device.json`` over
    ``DEFAULT_LIMITS``, and what of the file is not in force."""
    path = _resolve_paths() / "config" / "device.json"
    limits = DEFAULT_LIMITS.copy()
    if not path.exists():
        return limits, []
    try:
        given = read_record(path)
    except RecordUnreadable as exc:
        return limits, [ConfigProblem(path, why=str(exc))]
    problems = []
    for key, value in given.items():
        try:
            limits[key] = _number(value, key)
        except _CardError:
            if key in limits:
                problems.append(ConfigProblem(path, key=key, asked=value, stands=limits[key]))
    return limits, problems


def load_device_limits() -> Dict[str, float]:
    """Load device limits from config/device.json, merged with DEFAULT_LIMITS."""
    limits, problems = read_device_limits()
    for problem in problems:
        log.warning("Failed to load device limits from %s", problem)
    return limits


def find_lamp(lamps: List[LampConfig], tube_type: str) -> Optional[LampConfig]:
    for lamp in lamps:
        if lamp.tube_type == tube_type:
            return lamp
    return None
