"""Reference tube parameter database for SPICE model generation.

Loads tube parameters from config/tube_params.json and provides lookup by
the name of a tube. The file holds the sets only; which tube a name means
and which set that tube uses is said once, in the tube catalogue
(``names``, ``tester`` and ``model`` of a tube there).

The database contains:
  - Koren model parameters (mu, ex, kg1, kp, kvb, [kg2]) for fitting
  - Interelectrode capacitances (ccg, cgp, ccp) in pF
  - Grid current model resistor (rgi) in ohms
  - Topology (triode/pentode)

A name is resolved in this order:
  - the key of a set: "12AT7", "PCL86_triode"
  - a tester entry of the catalogue: "PCL86T", "ECC832_1" → "12AU7"
  - any name of a catalogue tube, in any spelling: "ECC81" → "12AT7"
  - the firmware-emitted form with a socket suffix (from UART):
    "ECC81_G11" → "ECC81", "PCL86TJ12" → "PCL86_triode"
  - the name without a trailing letter of its version: "12AX7A" → "12AX7"

Sources: Norman Koren tube.lib, Reefman TubeLib.inc, Tube_IM.lib,
published datasheets (each set names its own).
"""


from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type, TypeVar

from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    MODEL_TYPES,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.tube_catalog import borrowed_model, catalogue, index_tester_entries
from lm19.tube_search import spellings

log = logging.getLogger(__name__)

# The resistor in series with the grid, ohms, of a set that names none.
DEFAULT_RGI_OHM = 2000

# Lazy-init guard for ``_db`` / ``_lookup``. Without this lock, concurrent
# first-time callers of ``lookup_tube`` would race on the ``if _db is None``
# check in ``_ensure_loaded``: the second thread sees ``_db = {}`` (set on
# entry to ``_load_db``) before the first thread has populated it, and
# returns ``None`` for an existing tube. Empirically reproducible 5/5 with
# 8 threads + Barrier on a fresh module state.
_load_lock = threading.Lock()


@dataclass
class KorenParams:
    """Koren model parameters for fitting initial guess / reference."""
    mu: float
    ex: float
    kg1: float
    kp: float
    kvb: float
    kg2: Optional[float] = None  # pentode only


@dataclass
class DempwolfParams:
    """Dempwolf Extended v2 model parameters.

    See docs/DEMPWOLF_EXTENDED_MODEL.md §14.5 for equations.

    Core (all topologies):
        mu, G, gamma, C     — cathode emission
        Gg, xi, Cg          — grid current

    Triode only:
        Kvb_t               — Region A correction (V²)
        Kw                  — growth of the width of the cut-off bend with
                              the anode voltage (V/V): the width is
                              1/C + Kw·Va. Zero is the published triode,
                              whose bend has one width everywhere

    Pentode / beam tetrode:
        Kvb, Kvb1, Kn       — knee shape
        fg2                  — geometric screen interception (v2)
        A                    — anode Durchgriff (v2)

    Beam tetrode:
        sigma, Ks            — secondary emission yield / shape
        lam, nu, w           — crossover voltage Vco(Vg, Vg2) (v2)

    Variable-mu:
        mu_b, gamma_b, svar  — second cathode section
    """
    # Core (7 params)
    mu: float
    G: float
    gamma: float
    C: float
    Gg: float
    xi: float
    Cg: float
    # Triode: Region A, the bend that widens with the anode voltage
    Kvb_t: float = 300.0
    Kw: float = 0.0
    # Pentode knee
    Kvb: float = 24.0
    Kvb1: float = 0.0
    Kn: float = 1.0
    # v2: screen interception + Durchgriff
    fg2: float = 0.0
    A: float = 0.0
    # Beam tetrode secondary emission
    sigma: float = 0.0
    Ks: float = 4.0
    # v2: crossover voltage
    lam: float = 1.0
    nu: float = 2.0
    w: float = 0.0
    # Variable-mu
    mu_b: Optional[float] = None
    gamma_b: Optional[float] = None
    svar: float = 0.0


# The variants of the Reefman model, by the names of TubeLib.inc, and what
# each adds to the common core. The kernel and the SPICE writer choose their
# equations by these sets: written out at both, they could differ.
REEFMAN_PENTHODE_D = "PenthodeD"
REEFMAN_PENTHODE_DE = "PenthodeDE"
REEFMAN_PENTHODE_VD = "PenthodeVD"
REEFMAN_PENTHODE_VDE = "PenthodeVDE"
REEFMAN_BTETRODE_D = "BTetrodeD"
REEFMAN_BTETRODE_DE = "BTetrodeDE"
REEFMAN_TYPES = frozenset({
    REEFMAN_PENTHODE_D, REEFMAN_PENTHODE_DE, REEFMAN_PENTHODE_VD,
    REEFMAN_PENTHODE_VDE, REEFMAN_BTETRODE_D, REEFMAN_BTETRODE_DE})
# exp(-(β·Va)^1.5) between the anode and the screen; the others 1/(1+β·Va)
REEFMAN_EXPONENTIAL = frozenset({
    REEFMAN_PENTHODE_DE, REEFMAN_PENTHODE_VDE, REEFMAN_BTETRODE_DE})
# secondary emission: beam tetrodes
REEFMAN_BEAM = frozenset({REEFMAN_BTETRODE_D, REEFMAN_BTETRODE_DE})
# two cathode sections blended: variable mu
REEFMAN_VARIABLE_MU = frozenset({REEFMAN_PENTHODE_VD, REEFMAN_PENTHODE_VDE})


@dataclass
class ReefmanParams:
    """Reefman (Derk/DerkE) model parameters.

    Based on Reefman Theory.pdf (2016) and TubeLib.inc subcircuits.

    Core (all variants):
        mu, ex, kg1, kg2, kp, kvb  — cathode current (Koren core)
        als, be, A                  — current splitting (αs, β, Durchgriff)

    Secondary emission (BTetrodeD/BTetrodeDE only):
        Sc, ap, w, nu, lam         — Psec = Sc/Kg2·Va·(1+tanh(...))

    Variable-mu (PenthodeVD/PenthodeVDE only):
        mu_b, ex_b, svar           — second cathode section blend
    """
    type: str       # one of REEFMAN_TYPES
    # Core
    mu: float
    ex: float
    kg1: float
    kg2: float
    kp: float
    kvb: float
    # Splitting
    als: float      # αs
    be: float       # β
    A: float        # Durchgriff
    # Secondary emission (BTetrode only)
    Sc: float = 0.0
    ap: float = 0.0
    w: float = 0.0
    nu: float = 0.0
    lam: float = 1.0
    # Variable-mu (V-variants)
    mu_b: Optional[float] = None
    ex_b: Optional[float] = None
    svar: float = 0.0

    def __post_init__(self) -> None:
        """A name outside the list would be computed as the plain pentode,
        without a word."""
        if self.type not in REEFMAN_TYPES:
            raise ValueError(f"unknown Reefman variant {self.type!r}; one of "
                             f"{', '.join(sorted(REEFMAN_TYPES))}")


@dataclass
class TubeCaps:
    """Interelectrode capacitances in pF.

    Triodes use:  ccg, cgp, ccp  (3 values)
    Pentodes use: ccg1, ccg2, cpg1, cg1g2, ccp  (5 values)

    Pentode values are those of the pentode connection: ccg1 is grid 1 to
    all but the anode, the screen among them.
    """
    # Triode (cathode-grid, grid-plate, cathode-plate)
    ccg: float = 0.0
    cgp: float = 0.0
    # Pentode (cathode-g1, cathode-g2, plate-g1, g1-g2)
    ccg1: float = 0.0
    ccg2: float = 0.0
    cpg1: float = 0.0
    cg1g2: float = 0.0
    # Shared: cathode-plate
    ccp: float = 0.0
    # The document they are printed in, with its page and address
    source: str = ""


@dataclass
class TubeRefParams:
    """Complete reference parameters for a tube type."""
    name: str
    topology: str          # "triode" or "pentode"
    koren: Optional[KorenParams] = None
    dempwolf: Optional[DempwolfParams] = None
    reefman: Optional[ReefmanParams] = None
    caps: Optional[TubeCaps] = None
    # of a pentode with its screen on the anode, where a data sheet prints
    # them: ccg, cgp and ccp, as of a triode
    caps_tied: Optional[TubeCaps] = None
    rgi: int = DEFAULT_RGI_OHM    # grid current resistor, ohms
    source: str = ""
    # where the numbers of each model are from, by its kind
    model_sources: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _Named:
    """What a name stands for: the key of a set and, where it was not the
    key itself that was named, the catalogue tube the name belongs to."""

    set_key: str
    tube: Optional[str] = None


# Module-level cache
_db: Optional[Dict[str, TubeRefParams]] = None
_lookup: Optional[Dict[str, _Named]] = None  # spelling of a name → what it stands for


def _resolve_config_path() -> Path:
    """Return path to tube_params.json."""
    return Path(__file__).resolve().parents[1] / "config" / "tube_params.json"


def _an_object(value: object, what: str) -> Dict:
    """An object of the file; ``TypeError`` for whatever else a slip has
    left in its place."""
    if not isinstance(value, dict):
        raise TypeError(f"{what}: an object expected, got {type(value).__name__}")
    return value


def _caps(data: Optional[Dict]) -> Optional[TubeCaps]:
    """The capacitances of one block of the file; ``None`` without it."""
    if not data:
        return None
    _an_object(data, "the capacitances")
    values = {f.name: data.get(f.name, 0.0) for f in fields(TubeCaps) if f.name != "source"}
    return TubeCaps(**values, source=data.get("_source", ""))


_Numbers = TypeVar("_Numbers", KorenParams, DempwolfParams, ReefmanParams)


def _numbers_of(cls: Type[_Numbers], data: Optional[Dict]) -> Optional[_Numbers]:
    """The numbers of one model of a set; ``None`` without them. What the
    class has no default for has to be there (``KeyError``)."""
    if not data:
        return None
    return cls(**{f.name: data[f.name] if f.default is MISSING else data.get(f.name, f.default)
                  for f in fields(cls)})


def _load_tube_entry(key: str, item: Dict, db: Dict[str, TubeRefParams]) -> None:
    """Build one TubeRefParams from its JSON dict.

    Raises KeyError/TypeError/ValueError on an incomplete or typo'd
    entry — the caller skips that tube with a WARNING: one bad
    hand-edited record must not take down the whole reference DB.
    """
    _an_object(item, "the set")
    koren = _numbers_of(KorenParams, item.get(MODEL_TYPE_KOREN))
    dempwolf = _numbers_of(DempwolfParams, item.get(MODEL_TYPE_DEMPWOLF))
    reefman = _numbers_of(ReefmanParams, item.get(MODEL_TYPE_REEFMAN))

    # (numbers that name no source of their own are from where the set is)
    sources = {MODEL_TYPE_KOREN: item.get("source", "")}
    sources.update({kind: item[kind]["_source"]
                    for kind in (MODEL_TYPE_DEMPWOLF, MODEL_TYPE_REEFMAN)
                    if (item.get(kind) or {}).get("_source")})

    db[key] = TubeRefParams(
        name=key,
        topology=item.get("topology", TOPOLOGY_TRIODE),
        koren=koren,
        dempwolf=dempwolf,
        reefman=reefman,
        caps=_caps(item.get("caps_pF")),
        caps_tied=_caps(item.get("caps_pF_triode_connected")),
        rgi=item.get("rgi", DEFAULT_RGI_OHM),
        source=item.get("source", ""),
        model_sources=sources,
    )


def _index_names(db: Dict[str, TubeRefParams]) -> Dict[str, _Named]:
    """Every spelling of every name that finds a set. The key of a set
    wins over a tester entry, that over the other names of a tube."""
    cat = catalogue()
    entries = index_tester_entries(cat)
    named: List[Tuple[str, _Named]] = [(key, _Named(key)) for key in db]
    named += [(entry, _Named(link.model, link.tube))
              for entry, link in entries.items() if link.model in db]
    named += [(name, _Named(tube.model, tube.key))
              for tube in cat.tubes.values() if tube.model in db
              for name in (tube.key, *(known.name for known in tube.names))]
    index: Dict[str, _Named] = {}
    for name, meant in named:
        for spelling in spellings(name, cat.search):
            index.setdefault(spelling, meant)
    return index


def _load_db() -> None:
    """Load and index tube_params.json (called once, cached).

    Builds the database in **local** dicts and only assigns to the
    module-level ``_db`` / ``_lookup`` once fully populated. This makes
    publication atomic from the perspective of other threads: they
    either see ``_db is None`` (still loading) or a fully-populated
    dict — never a half-built one.
    """
    global _db, _lookup
    db: Dict[str, TubeRefParams] = {}

    config_path = _resolve_config_path()
    if not config_path.exists():
        log.warning("tube_params.json not found at %s", config_path)
        # Publish empty dicts so subsequent calls don't re-attempt the load.
        _lookup = {}
        _db = db
        return

    try:
        data = _an_object(json.loads(config_path.read_text(encoding="utf-8")), "the file")
        tubes = _an_object(data.get("tubes", {}), "tubes")
    except (json.JSONDecodeError, OSError, UnicodeDecodeError, TypeError) as exc:
        # tube_params.json is hand-edited (curated datasheet data): a typo
        # must neither crash lookup_tube with a raw exception nor leave _db
        # None, to be loaded anew on every lookup. Degrade loudly to an empty
        # reference DB instead.
        log.warning("Failed to load %s: %s — reference params disabled",
                    config_path, exc)
        _lookup = {}
        _db = db
        return

    for key, item in tubes.items():
        if key.startswith("_"):
            continue
        try:
            _load_tube_entry(key, item, db)
        except (KeyError, TypeError, ValueError) as exc:
            # Incomplete/typo'd hand-edited entry: skip THIS tube loudly,
            # keep the rest of the reference DB usable.
            log.warning("Skipping tube entry %r in tube_params.json: %s",
                        key, exc)

    # Atomic publication: assign the fully-built dicts to module-level
    # bindings only now, ``_db`` last: it is what other threads check, so
    # a thread that sees it sees the names too.
    _lookup = _index_names(db)
    _db = db
    log.info("Loaded %d tube reference entries from %s", len(_db), config_path)


def _ensure_loaded() -> None:
    # Double-checked locking: fast path for the common case (already loaded)
    # avoids lock acquisition; slow path serializes the one-time init.
    if _db is None:
        with _load_lock:
            if _db is None:
                _load_db()


# ---------- Name extraction from lamps.json type codes --------------------

# Patterns for suffix stripping (firmware-emitted names from UART):
#   "ECC81_G11"  → base="ECC81"  suffix="G11"
#   "6N1P__G21"  → base="6N1P"   suffix="G21"
#   "6SL7__I12"  → base="6SL7"   suffix="I12"
#   "EL84__B02"  → base="EL84"   suffix="B02"
#   "E180CCG12"  → base="E180CC" suffix="G12"
#   "ECC832G11"  → base="ECC832" suffix="G11"
#   "PCL86TJ12"  → base="PCL86"  section="T" suffix="J12"

_SUFFIX_RE = re.compile(
    r'^(.{3,}?)_*([TPUD]?)([A-J]\d{1,2})$'
    #  base(≥3)  section  panel+num
)
# The letter a maker puts after the name for a version of the tube (12AX7A,
# EL34B, ECC83S). Not a P: no maker marks a version with it, and it ends the
# Soviet names of the tubes in a miniature bulb, which are tubes of their own
# — 6J4P is another pentode than the 6J4.
_VERSION_LETTER_RE = re.compile(r"[A-OQ-Z]$")
_COMBO_SHORT_RE = re.compile(r'^(PCL86|ECL86|ECL82|PCL82|PCL85)([TP])$')

# Known combo tube prefixes with separate triode/pentode sections
_COMBO_PREFIXES = {"PCL86", "ECL86", "ECL82", "PCL82", "PCL85"}


def _extract_base_type(lamp_type: str) -> str:
    """Extract base tube type from lamps.json type code.

    Examples:
        "ECC81"      → "ECC81"
        "ECC832_1"   → "ECC832_1"
        "PCL86T"     → "PCL86_triode"
        "ECC81_G11"  → "ECC81"
        "6N1P__G21"  → "6N1P"
        "PCL86TJ12"  → "PCL86_triode"
        "PCL86PJ22"  → "PCL86_pentode"
        "ECC832G11"  → "ECC832_1"
        "ECC832G21"  → "ECC832_2"
    """
    combo_short = _COMBO_SHORT_RE.match(lamp_type)
    if combo_short:
        suffix = (TOPOLOGY_TRIODE if combo_short.group(2) == "T"
                  else TOPOLOGY_PENTODE)
        return f"{combo_short.group(1)}_{suffix}"

    if re.match(r"^.+_[12]$", lamp_type):
        return lamp_type

    m = _SUFFIX_RE.match(lamp_type)
    if not m:
        return lamp_type

    base = m.group(1)
    section_letter = m.group(2)  # T/P/U/D or empty
    panel_code = m.group(3)      # e.g. G11, I12, J22

    # Combo tubes: triode/pentode section
    if base in _COMBO_PREFIXES and section_letter:
        if section_letter == "T":
            return f"{base}_triode"
        elif section_letter == "P":
            return f"{base}_pentode"

    # Dual-section tubes like ECC832: section from panel code digit
    # G11 → section 1, G21 → section 2
    if len(panel_code) >= 2 and panel_code[1] in "12":
        section_num = panel_code[1]
        section_key = f"{base}_{section_num}"
        # Only a section the catalogue's tester entries know
        if _named(section_key) is not None:
            return section_key

    return base


def _named(name: str) -> Optional[_Named]:
    """What *name*, as it is written, stands for."""
    _ensure_loaded()
    for spelling in spellings(name, catalogue().search):
        meant = _lookup.get(spelling)
        if meant is not None:
            return meant
    return None


def _resolve(lamp_type: str) -> Optional[_Named]:
    """What a tube type stands for, in the order of the module docstring."""
    # The FULL name first — the suffix regex in
    # _extract_base_type false-positives on legitimate names ending in
    # [A-J]+digit(s) ("RCA 2A3" → "RCA 2", "12BH7" → "12B"), which made
    # such names unfindable. A name that resolves as-is is never mangled.
    meant = _named(lamp_type)
    if meant is not None:
        return meant
    base = _extract_base_type(lamp_type)
    for name in dict.fromkeys((base, _VERSION_LETTER_RE.sub("", base))):
        meant = _named(name)
        if meant is not None:
            return meant
    log.debug("No reference params found for '%s' (base='%s')", lamp_type, base)
    return None


# ---------- Public API ---------------------------------------------------

def lookup_tube(lamp_type: str) -> Optional[TubeRefParams]:
    """Reference parameters of a tube by any of its names.

    Args:
        lamp_type: a name of the tube — a lamps.json type, the form the
            firmware sends ("ECC81_G11"), any name of the catalogue

    Returns:
        TubeRefParams or None if not found.
    """
    meant = _resolve(lamp_type)
    return _db[meant.set_key] if meant is not None else None


def reference_borrowed_from(lamp_type: str) -> Optional[str]:
    """The tube whose reference set stands in for *lamp_type*, which has
    none of its own; ``None`` when the set is the tube's own, or there is
    no set at all (:func:`lookup_tube` tells the two apart)."""
    meant = _resolve(lamp_type)
    if meant is None:
        return None
    cat = catalogue()
    return borrowed_model(cat.tubes.get(meant.tube or ""), meant.set_key, cat)


def catalogue_tube_of(lamp_type: str) -> Optional[str]:
    """The key of the catalogue tube a name belongs to, whether the set that
    draws it is its own or another tube's; ``None`` for an unknown name."""
    meant = _resolve(lamp_type)
    return (meant.tube or meant.set_key) if meant is not None else None


def tube_of_reference_model(model: object) -> Optional[str]:
    """The tube whose reference model *model* is, told by its numbers;
    ``None`` for a model fitted to a measurement — that one is of the tube
    measured, whatever it is called."""
    ref = lookup_tube(str(getattr(model, "name", "") or ""))
    if ref is None:
        return None
    for kind in MODEL_TYPES:            # a model keeps its numbers under its kind
        numbers = getattr(model, kind, None)
        if numbers is not None:
            return ref.name if numbers == getattr(ref, kind) else None
    return None


def origin_of_reference_model(model: object) -> Optional[str]:
    """Where the numbers of a reference model are from, as the reference
    says; ``None`` for a model fitted to a measurement."""
    key = tube_of_reference_model(model)
    if key is None:
        return None
    return _db[key].model_sources.get(getattr(model, "model_type", ""), "")


def names_of_set(key: str) -> List[str]:
    """The names of the catalogue tubes whose own set *key* is, the key
    first: what else the tube may be called in another database."""
    names = [key]
    for tube in catalogue().tubes.values():
        if tube.model == key == tube.key:
            names += [known.name for known in tube.names]
    return list(dict.fromkeys(names))


def list_tubes() -> List[str]:
    """Return list of all primary tube type keys in the database."""
    _ensure_loaded()
    return [k for k in _db.keys() if not k.startswith("_")]


def tubes_with_a_set_of(kind: str) -> List[str]:
    """... of those that have the numbers of one of the models (``MODEL_TYPES``:
    a set keeps them under its name)."""
    return [name for name in list_tubes()
            if getattr(lookup_tube(name), kind, None) is not None]
