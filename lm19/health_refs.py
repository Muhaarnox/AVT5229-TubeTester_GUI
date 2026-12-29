"""What a tube is compared with: the values of its card, a reference of its
type, or the baseline of the lamp itself.

The references that were measured are files of the user
(``config/health_refs/``): they are read, saved and taken away here. A test is
given the one ``resolve_reference`` finds for its mode; what that one is, what
point and what connection its values belong to, the functions below tell.
"""

from __future__ import annotations

import logging
import math
import statistics
import zlib
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from .config import LampConfig
from .constants import TOPOLOGY_TRIODE_CONNECTED
from .data_paths import health_refs_root, unreachable
from .health_config import emission_is_rated_at
from .health_events import STEP_OP
from .io_utils import RecordUnreadable, lamp_key, read_record, stored_name, write_json
from .quality import offset_off_the_anode

log = logging.getLogger(__name__)

# ── module local constants ──
# The source of a reference made of the catalogue values of the lamp.
REFERENCE_SOURCE_DATASHEET = "datasheet"
# ...of one measured: a test saved as a reference, of a type or of a lamp.
REFERENCE_SOURCE_MEASURED = "measured"
# ...and of one made of the median of the references of a type.
REFERENCE_SOURCE_TYPE_MEDIAN = "type_median"
# What a reference a test was compared with is (``reference_kind``), in
# the words of the modes that ask for one: the data sheet, a reference of
# the type, the baseline of the lamp.
REFERENCE_KIND_DATASHEET = REFERENCE_SOURCE_DATASHEET
REFERENCE_KIND_TYPE = "type"
REFERENCE_KIND_PERSONAL = "personal"
# The voltages that name the operating point of a reference.
REFERENCE_POINT_KEYS = ("ua", "ug1", "ug2")
# Where a catalogue reference keeps the operating point its values
# belong to: the catalogue point of the connection it was made for.
REFERENCE_POINT_KEY = "point"
# A catalogue reference made for a connection the card of the tube gives
# no values for carries that connection under this key — and no values.
REFERENCE_NO_VALUES_KEY = "no_values_for"
# ...and one made for a triode connection whose screen is set away from
# the anode carries the offset (V) under this key: the card gives the
# connection with the screen ON the anode, and its values do not hold.
REFERENCE_SCREEN_AWAY_KEY = "screen_away_v"
# The values a tube is compared with, as a reference file holds them.
_REFERENCE_VALUE_KEYS = ("ia", "ig2", "ia_srk", "s", "r", "k", "mu_g1g2", "rh",
                         "screen_ratio", "emission_ratio")
# A measured reference some of whose values no tube can have carries
# them — taken out of its values — under this key.
REFERENCE_BAD_VALUES_KEY = "bad_values"
# How far from the bias of its point the grid stood while the current of a
# measured reference was read, V: beside its values (``grid_off_v``).
REFERENCE_GRID_OFF_KEY = "ug1_off_v"
# Without either of these there is nothing to compare a tube by.
_A_REFERENCE_NEEDS = ("ia", "s")
# The section a test is of when it names none: a tube with one system.
_FIRST_SECTION = 1


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _type_dir(tube_type: str) -> Path:
    """Where the references of a type are kept; there may be no such folder
    yet (choosing a tube asks for them, and asking makes none)."""
    return health_refs_root(_root()) / "type" / stored_name(tube_type)


def _personal_dir(tube_type: str) -> Path:
    """The same for the baselines of single tubes."""
    return health_refs_root(_root()) / "personal" / stored_name(tube_type)


def _save(path: Path, payload: Dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, payload)
    return path


def _type_refs_there(tube_type: str) -> Iterator[Tuple[Path, Dict]]:
    """The references of a type that can be read, each with its file."""
    folder = _type_dir(tube_type)
    if unreachable(folder):         # nothing kept of the type yet, or no drive
        return
    for path in folder.glob("*.json"):
        try:
            ref = read_record(path)
        except RecordUnreadable as exc:
            # a broken reference shifts the base of the scores: said
            log.warning("Skipping unreadable type ref %s: %s", path, exc)
            continue
        yield path, ref


def list_type_refs(tube_type: str) -> List[Dict]:
    """The references of a type, the latest first."""
    refs = [{**ref, "_path": str(path)} for path, ref in _type_refs_there(tube_type)]
    return sorted(refs, key=lambda ref: str(ref.get("timestamp", "")), reverse=True)


def load_type_ref(tube_type: str, ref_id: str) -> Optional[Dict]:
    path = _type_dir(tube_type) / f"{stored_name(ref_id)}.json"
    if unreachable(path.parent) or not path.exists():
        return None
    try:
        return read_record(path)
    except RecordUnreadable as exc:
        log.warning("Failed to load type ref %s: %s", path, exc)
        return None


def get_active_type_ref(tube_type: str) -> Optional[Dict]:
    for ref in list_type_refs(tube_type):
        if bool(ref.get("active")):
            return ref
    return None


def save_type_ref(tube_type: str, ref_id: str, payload: Dict) -> Path:
    return _save(_type_dir(tube_type) / f"{stored_name(ref_id)}.json", payload)


def delete_type_ref(tube_type: str, ref_id: str) -> bool:
    """Take a reference of the type away for good; whether it is gone."""
    path = _type_dir(tube_type) / f"{stored_name(ref_id)}.json"
    try:
        path.unlink()
    except OSError as exc:
        log.warning("The type reference %s was not deleted: %s", path, exc)
        return False
    log.info("Deleted type reference: %s", path)
    return True


def set_active_type_ref(tube_type: str, ref_id: str) -> None:
    """Make one reference of the type the active one, and no other."""
    for path, ref in _type_refs_there(tube_type):
        write_json(path, {**ref, "active": path.stem == stored_name(ref_id)})


def section_measured(record: Dict) -> int:
    """The section of its tube a test, or a reference made of one, is of."""
    conditions = record.get("conditions")
    an = conditions.get("an") if isinstance(conditions, dict) else None
    return int(an) if isinstance(an, (int, float)) else _FIRST_SECTION


def point_of_the_plan(record: Dict) -> Dict:
    """The reading of a stored test at the point of its plan, taken before a
    bias servo moved the tube; empty where the record keeps none."""
    return next((point for point in record.get("measurement_points") or []
                 if point.get("step") == STEP_OP), {})


def _own_name(lamp_id: str) -> str:
    """What the files of a lamp are called. The name of a file cannot hold
    every letter: of "L1" typed with a letter it cannot, and of "B1" typed
    so, "_1" is left alike, and the two lamps shared one baseline. A name
    that has lost something says of what."""
    kept = stored_name(lamp_id)
    whole = lamp_key(lamp_id)
    return kept if lamp_key(kept) == whole else f"{kept}-{zlib.crc32(whole.encode('utf-8')):08x}"


def _baseline_files(tube_type: str, lamp_id: str, an: int) -> List[Path]:
    """Where the baseline of a section of a lamp may be: under the name of
    the lamp, with its section where the other one has that name — and where
    an ID that a file name cannot hold was kept before its files told so."""
    own = _own_name(lamp_id)
    of_section = f"{own}_an{an}"
    names = [own, of_section] if an == _FIRST_SECTION else [of_section, own]
    folder = _personal_dir(tube_type)
    return [folder / f"{name}.json" for name in dict.fromkeys([*names, stored_name(lamp_id)])]


def _is_the_baseline_of(payload: Dict, path: Path, lamp_id: str, an: int) -> bool:
    """Whose a baseline is it says itself: its file is only called after it.
    One that names no lamp is that of the lamp its file is called after."""
    named = payload.get("lamp_id")
    of_the_lamp = (lamp_key(named) == lamp_key(lamp_id) if named is not None
                   else path.stem.startswith(_own_name(lamp_id)))
    return of_the_lamp and section_measured(payload) == an


def _baselines_there(tube_type: str, lamp_id: str, an: int) -> Iterator[Tuple[Path, Optional[Dict]]]:
    """The files that may hold the baseline of a section of a lamp and are
    there, each with what is in it: None — it cannot be read."""
    if unreachable(_personal_dir(tube_type)):
        return
    for path in _baseline_files(tube_type, lamp_id, an):
        if not path.exists():
            continue
        try:
            yield path, read_record(path)
        except RecordUnreadable as exc:
            log.warning("Failed to load personal baseline %s: %s", path, exc)
            yield path, None


def _baseline_at(tube_type: str, lamp_id: str, an: int) -> Tuple[Optional[Path], Optional[Dict]]:
    for path, payload in _baselines_there(tube_type, lamp_id, an):
        if payload is not None and _is_the_baseline_of(payload, path, lamp_id, an):
            return path, payload
    return None, None


def load_personal_baseline(tube_type: str, lamp_id: str, an: int = _FIRST_SECTION) -> Optional[Dict]:
    """The baseline of a lamp: of a tube of two systems, that of the section
    ``an`` — the two halves are two tubes in one envelope, and the second
    read "good, 75 %" against the first."""
    return _baseline_at(tube_type, lamp_id, an)[1]


def unreadable_baseline(tube_type: str, lamp_id: str, an: int = _FIRST_SECTION) -> Optional[Path]:
    """The file of a baseline that is there and cannot be read; None - it can,
    or there is none. It may be all that tells what the tube was when it was
    new: the next test wrote its own result over it, 27.0 mA for 38.6."""
    if load_personal_baseline(tube_type, lamp_id, an) is not None:
        return None
    return next((path for path, payload in _baselines_there(tube_type, lamp_id, an)
                 if payload is None and path.stem.startswith(_own_name(lamp_id))), None)


def save_personal_baseline(tube_type: str, lamp_id: str, payload: Dict) -> Path:
    """Keep the baseline of a lamp - of the section it was measured on - in
    the place of the one it has."""
    an = section_measured(payload)
    held, _baseline = _baseline_at(tube_type, lamp_id, an)
    names = _baseline_files(tube_type, lamp_id, an)
    return _save(held or next((path for path in names if not path.exists()), names[0]), payload)


def delete_personal_baseline(tube_type: str, lamp_id: str, an: int = _FIRST_SECTION) -> bool:
    """Take the baseline of a section of a lamp away; whether it is gone."""
    path, _baseline = _baseline_at(tube_type, lamp_id, an)
    if path is None:
        return True
    try:
        path.unlink()
    except OSError as exc:
        log.warning("The baseline %s was not deleted: %s", path, exc)
        return False
    log.info("Deleted personal baseline: %s", path)
    return True


# ---------------------------------------------------------------------------
# Reference resolution
# ---------------------------------------------------------------------------

def _datasheet_reference(lamp: LampConfig, label: str, tube_mode: Optional[str],
                         screen_offset_v: Optional[float]) -> Dict:
    """The values of the card for the connection the tube is tested in
    (``resolve_reference`` tells of the two arguments); none, where it gives
    none for it."""
    rh = lamp.uh / lamp.ih if lamp.ih > 0 else None
    base = {"id": REFERENCE_SOURCE_DATASHEET, "label": label,
            "source": REFERENCE_SOURCE_DATASHEET}
    none = {"ia": None, "s": None, "r": None, "k": None, "rh": rh,
            "screen_ratio": None}
    nominal = lamp.nominal_for(tube_mode)
    if nominal is None:
        return {**base, REFERENCE_NO_VALUES_KEY: tube_mode,
                "reference": none}
    tied = tube_mode == TOPOLOGY_TRIODE_CONNECTED and not lamp.is_triode
    away = offset_off_the_anode(screen_offset_v) if tied else None
    if away is not None:
        return {**base, REFERENCE_NO_VALUES_KEY: tube_mode,
                REFERENCE_SCREEN_AWAY_KEY: float(away),
                "reference": none}
    if not tied:
        # The K a card gives a pentode is the amplification factor of
        # its first grid to its screen (µg1g2), not S × R of its anode
        # (EL84: 19 against 11 × 40): it is compared as that factor.
        own_screen = not lamp.is_triode
        return {**base, "reference": {
            "ia": nominal.ia, "s": nominal.s, "r": nominal.r,
            "k": None if own_screen else nominal.k,
            "mu_g1g2": nominal.k if own_screen else None,
            "rh": rh,
            "screen_ratio": ((nominal.ig2 / nominal.ia)
                             if nominal.ia > 0 else None)}}
    # The card of a connection holds only what the data sheet prints
    # for it; what it leaves out is no value, not a zero. The current
    # is the one into the joined anode and screen, and there is no
    # share of the screen to compare. The screen of the point stands
    # where its anode does: that is the connection.
    return {**base,
            REFERENCE_POINT_KEY: {"ua": nominal.ua, "ug1": nominal.ug1,
                                  "ug2": nominal.ua},
            "reference": {
                "ia": nominal.ia or None, "s": nominal.s or None,
                "r": nominal.r or None, "k": nominal.k or None,
                "rh": rh, "screen_ratio": None}}


def _median_reference(refs: List[Dict], label: str) -> Dict:
    """One reference out of several: of each value the median of those that
    have it."""
    values_of = [ref.get("reference") or {} for ref in refs]
    median: Dict[str, float] = {}
    for key in _REFERENCE_VALUE_KEYS:
        known = [float(values[key]) for values in values_of
                 if isinstance(values.get(key), (int, float))]
        if known:
            median[key] = statistics.median(known)
    if any(values.get("ia") is not None and values.get("ig2") is None for values in values_of):
        # (the screens of some beside the anodes of all: no current of a tube)
        median.pop("ig2", None)
    if any(values.get("ia_srk") is None for values in values_of):
        # (the S of some at the point of the plan, of others not)
        median.pop("ia_srk", None)
    grids = [grid_off_v(ref) for ref in refs]
    if None not in grids:
        median[REFERENCE_GRID_OFF_KEY] = statistics.median(grids)
    return {
        "id": REFERENCE_SOURCE_TYPE_MEDIAN,
        "label": label,
        "source": REFERENCE_SOURCE_TYPE_MEDIAN,
        "reference": median,
    }


def _reference_of_the_type(tube_type: str, ref_id: Optional[str], median_label: str) -> Optional[Dict]:
    """The reference of a type that was asked for, else the active one, else
    the median of them all; None — nothing is kept of the type."""
    chosen = (load_type_ref(tube_type, ref_id) if ref_id else None) or get_active_type_ref(tube_type)
    if chosen:
        return usable_reference(chosen)
    # the median is taken of what a tube can have: a value that is
    # none does not pull it
    refs = [usable_reference(ref) for ref in list_type_refs(tube_type)]
    return _median_reference(refs, median_label) if refs else None


def resolve_reference(
    mode: str,
    tube_type: str,
    lamp_id: str,
    ref_id: Optional[str],
    lamp: LampConfig,
    *,
    datasheet_label: str = "Datasheet",
    type_median_label: str = "Type median",
    tube_mode: Optional[str] = None,
    screen_offset_v: Optional[float] = None,
    an: int = _FIRST_SECTION,
) -> Dict:
    """Resolve health reference using fallback chain.

    Lookup order depends on *mode*:
      - "personal" → personal baseline of the section *an*; fallback to "type"
      - "type"     → specific ref_id → active type ref → median of all type refs
      - "datasheet" (or final fallback) → values from LampConfig

    *tube_mode* is the connection the tube is tested in. The catalogue
    reference is the one of that connection: a pentode with its screen
    tied to the anode is another tube as far as its numbers go, and
    against its pentode values it reads weak whatever its state. Where
    the card gives no values for the connection the reference carries
    none, and says so (``REFERENCE_NO_VALUES_KEY``). *screen_offset_v* is
    where the screen of a triode connection is set (screen minus anode):
    the card gives that connection with the screen on the anode, and a
    screen set away from it carries no values either — with the offset
    under ``REFERENCE_SCREEN_AWAY_KEY``.
    """
    found: Optional[Dict] = None
    if mode == REFERENCE_KIND_PERSONAL:
        baseline = load_personal_baseline(tube_type, lamp_id, an)
        found = usable_reference(baseline) if baseline else None
    if found is None and mode in (REFERENCE_KIND_PERSONAL, REFERENCE_KIND_TYPE):
        found = _reference_of_the_type(tube_type, ref_id, type_median_label)
    return found or _datasheet_reference(lamp, datasheet_label, tube_mode, screen_offset_v)


def grid_off_v(reference: Optional[Dict]) -> Optional[float]:
    """How far from the bias of its point the grid stood while the current of a
    reference was read, V: a data sheet gives it at that bias. ``None`` - a
    reference measured before that was kept with it, and nobody knows."""
    if reference_kind(reference) in (None, REFERENCE_KIND_DATASHEET):
        return 0.0
    off = (reference.get("reference") or {}).get(REFERENCE_GRID_OFF_KEY)
    return float(off) if isinstance(off, (int, float)) and math.isfinite(off) else None


def usable_reference(reference: Dict) -> Dict:
    """A measured reference without the values no tube can have.

    A current, a slope, a resistance, an amplification factor or a ratio
    that is not a positive finite number is a measurement that failed,
    not a property of a tube: a reference holding "R −45 kOhm" was
    compared with all the same. Such values are taken out (nothing is
    compared with them), named under ``REFERENCE_BAD_VALUES_KEY`` and
    said in the log. A reference without such values comes back as it
    is.
    """
    values = reference.get("reference")
    if not isinstance(values, dict):
        return reference
    bad = {key: value for key, value in values.items()
           if key in _REFERENCE_VALUE_KEYS
           and isinstance(value, (int, float))
           and not (math.isfinite(value) and value > 0)}
    if not bad:
        return reference
    log.warning("Health reference %r holds values no tube can have — they "
                "are not compared with: %s",
                reference.get("label") or reference.get("lamp_id")
                or reference.get("id"), bad)
    return {**reference,
            "reference": {key: (None if key in bad else value)
                          for key, value in values.items()},
            REFERENCE_BAD_VALUES_KEY: bad}


def reference_name(reference: Optional[Dict]) -> str:
    """What a reference is called: its label, else its id. The baseline
    of a lamp carries neither — it is called by its lamp, not "the data
    sheet"; no reference at all is the catalogue."""
    if not isinstance(reference, dict):
        return REFERENCE_SOURCE_DATASHEET
    return str(reference.get("label") or reference.get("id")
               or reference.get("lamp_id") or REFERENCE_SOURCE_DATASHEET)


def reference_kind(reference: Optional[Dict]) -> Optional[str]:
    """What a reference resolved for a test is — the data sheet, a
    reference of the type (one of them, or their median) or the baseline
    of the lamp — whatever mode asked for it: a personal or a type mode
    falls back to the data sheet while nothing is measured yet, and the
    test is compared with that. ``None`` — no reference, or one that
    says nothing of itself."""
    if not isinstance(reference, dict):
        return None
    if reference.get("source") == REFERENCE_SOURCE_DATASHEET:
        return REFERENCE_KIND_DATASHEET
    if (reference.get("id")
            or reference.get("source") == REFERENCE_SOURCE_TYPE_MEDIAN):
        return REFERENCE_KIND_TYPE
    if reference.get("lamp_id"):
        return REFERENCE_KIND_PERSONAL
    return None


def compared_with(record: Dict) -> Tuple[str, str]:
    """What the index and the percentages of a stored test were taken
    against: the kind of its reference (one of ``REFERENCE_KIND_*``; "" where
    the record does not say) and the name of it — "" for the data sheet,
    which is one whatever it was called. A record kept before the kind was
    told has the mode that was asked for."""
    health = record.get("health") or {}
    kind = str(health.get("reference_kind")
               or health.get("reference_mode") or "")
    name = str(health.get("reference_label") or "")
    return kind, "" if kind == REFERENCE_KIND_DATASHEET else name


def reference_connection(reference: Optional[Dict]) -> Optional[str]:
    """The connection of the tube a measured reference was taken in.
    ``None`` for a reference that does not say: the catalogue values
    (they are those of the connection asked for), the median of several
    references, a file kept without its conditions."""
    if not isinstance(reference, dict):
        return None
    conditions = reference.get("conditions")
    mode = conditions.get("ug2_mode") if isinstance(conditions, dict) else None
    return str(mode) if mode else None


def reference_point(
    reference: Optional[Dict], lamp: LampConfig,
) -> Optional[Dict[str, float]]:
    """The operating point the values of ``reference`` belong to.

    The current and the transconductance of a tube are those of one
    operating point; measured at another, they are other numbers, and a
    percentage of the reference then compares two points, not two
    tubes. The catalogue values belong to the catalogue point of the
    lamp; a reference made of a measurement keeps the conditions of
    that measurement. ``None`` — the reference names no point (the
    median of several references, a file kept without its conditions,
    no reference at all): nothing can be said then.
    """
    if not isinstance(reference, dict):
        return None
    if reference.get(REFERENCE_NO_VALUES_KEY):
        # no values, so no point they belong to
        return None
    if reference.get("source") == REFERENCE_SOURCE_DATASHEET:
        point = reference.get(REFERENCE_POINT_KEY)
        if isinstance(point, dict):
            # the catalogue point of the connection the reference is for
            return {key: float(point[key]) for key in REFERENCE_POINT_KEYS}
        return {"ua": float(lamp.ua), "ug1": float(lamp.ug1),
                "ug2": float(lamp.ug2)}
    conditions = reference.get("conditions")
    try:
        return {key: float(conditions[key]) for key in REFERENCE_POINT_KEYS}
    except (KeyError, TypeError, ValueError):
        # no conditions kept, or not those of an operating point
        return None


def lacks_as_a_reference(measurement: Dict) -> List[str]:
    """What a test has none of, or no figure a tube can have, though nothing
    can be compared with it otherwise: a baseline made of it answered every
    later test of the lamp with "N/A"."""
    values = build_reference_from_measurement(measurement)
    usable = usable_reference({"reference": values})["reference"]
    return [name for name in _A_REFERENCE_NEEDS if usable.get(name) is None]


def baseline_from_measurement(measurement: Dict) -> Dict:
    """The baseline of its lamp a test makes. (Its plan goes whole: a list of
    its keys kept here went on asking for those of a plan the test no longer
    has.)"""
    return {
        "tube_type": str(measurement.get("tube_type", "")),
        "lamp_id": str(measurement.get("lamp_id", "")),
        "name": measurement.get("name", ""),
        "timestamp": str(measurement.get("timestamp", "")),
        "source": REFERENCE_SOURCE_MEASURED,
        "conditions": measurement.get("conditions", {}),
        "measurement_plan": measurement.get("measurement_plan") or {},
        "reference": build_reference_from_measurement(measurement),
    }


def emission_heater_of(measurement: Dict) -> Optional[float]:
    """The share of the heater the emission of a test was told at, by its plan;
    None - the record does not say."""
    told = ((measurement.get("measurement_plan") or {}).get("emission") or {}).get("uh_ratio")
    return float(told) if isinstance(told, (int, float)) else None


def build_reference_from_measurement(measurement: Dict) -> Dict:
    """Extract reference values from a completed health measurement.

    The current is the one at the bias of the plan, which the reference keeps
    as its point. A test whose servo has moved the bias has another one beside
    it, and S, R and K are of that one (``ia_srk``): filed as the current of
    the plan it made "48.3 mA at -7.3 V" of an EL84 that draws 27 there, and
    the next test called the same tube weak, at 56 %."""
    health = measurement.get("health") or {}
    raw, srk = health.get("raw") or {}, measurement.get("srk") or {}
    heater = emission_heater_of(measurement)
    at_plan = raw.get("ia_plan_ma")
    led = at_plan is not None
    of_plan = point_of_the_plan(measurement)
    plan_ug1 = (measurement.get("conditions") or {}).get("ug1")
    return {
        "ia": at_plan if led else raw.get("ia_op"),
        # ... and how far from that bias the grid stood while it was read
        REFERENCE_GRID_OFF_KEY: (float(of_plan["ug1"]) - float(plan_ug1)
                                 if isinstance(of_plan.get("ug1"), (int, float))
                                 and isinstance(plan_ug1, (int, float)) else None),
        # the screen current at the same point, of a tube that has one: with
        # its screen tied to the anode it is compared by the two together
        "ig2": (of_plan.get("ig2") if led else raw.get("ig2_op")) or None,
        "ia_srk": raw.get("ia_op") if led else None,
        "s": srk.get("s"),
        "r": srk.get("r"),
        "k": srk.get("k"),
        # a pentode's K is compared as the factor of its first grid to
        # its screen: a reference made of it carries that factor too
        "mu_g1g2": srk.get("mu_g1g2"),
        # (one told at another share of the heater is nothing to be a share of)
        "emission_ratio": ((health.get("metrics") or {}).get("emission_ratio")
                           if heater is None or emission_is_rated_at(heater) else None),
    }
