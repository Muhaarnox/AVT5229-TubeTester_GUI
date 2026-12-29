"""The virtual tube: a specimen of a catalogued type.

Physics is not reimplemented here. The current at an operating point comes
from the project's own models — Reefman where its parameters exist, Koren
otherwise, since Koren parameters are published for every catalogued type.
What this module adds is what a model has no notion of: a cathode with a
finite emission reserve, a heater the current depends on, specimens of one
type that differ from each other, and the envelope: which of its systems has
its anode on which contact of the tester. An anode that is not fed leaves the
whole cathode current to the screen.

Cathode emission limits the *cathode* current, so a pentode's anode and
screen currents are scaled together once the cathode runs out — a tube
starved of emission does not keep its Ia/Ig2 split.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

from lm19 import tube_params
from lm19.config import LampConfig, find_lamp
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.dempwolf import DempwolfModel
from lm19.reefman import ReefmanModel
from lm19.simulator import constants as sim
from lm19.tube_catalog import (
    KIND_DIRECT_HEATED_TRIODE,
    KIND_DUAL_TRIODE,
    KIND_TRIODE_PENTODE,
    MODE_CIRCUIT_SINGLE,
    CatalogTube,
    borrowed_model,
    catalogue,
    index_tester_entries,
)
from lm19.tube_model_base import TubeModelProtocol
from lm19.tube_reference import build_records
from lm19.tube_sim import TubeModel

log = logging.getLogger(__name__)

SPECIMEN_NOMINAL = "L1"
SPECIMEN_WEAK = "weak"
SPECIMEN_WORN = "worn"
SPECIMEN_UNBALANCED = "unbalanced"
SPECIMEN_IDS = (SPECIMEN_NOMINAL, SPECIMEN_WEAK, SPECIMEN_WORN,
                SPECIMEN_UNBALANCED)

# The contacts of the tester an anode may be on: a tube with one has it on
# the first.
ANODE_FIRST = 1
ANODE_SECOND = 2

# Two systems on one heater have half of its power each.
_SYSTEMS_OF_A_DOUBLE_TUBE = 2

# A published model whose screen current at the point of the card is off by
# more than this, either way, is not the one a tube is drawn with unasked: a
# 6V6 that hardly loads its screen makes a run over that screen look safe.
_SCREEN_OFF_AT_MOST = 2.0

# Of the anode current that does not reach the anode, the share the screen
# takes; the rest turns back to the cathode.
_SCREEN_TAKES = 0.7


class UnknownTubeTypeError(ValueError):
    """The requested type is not in the parameter database."""


@dataclass(frozen=True)
class SpecimenSpec:
    """How one physical tube differs from the type's reference.

    ``gm_scale`` scales the space-charge current, which moves Ia and the
    transconductance together, the way a tired tube behaves. ``emission_wear``
    runs from 0 (fresh cathode, reserve well above the sweep) to 1 (spent,
    the knee sits inside the heater sweep). ``anode_balance`` is the second
    section's transconductance relative to the first, so a double tube can
    be the unmatched pair it really is.

    ``specimen_id`` is stored with every measurement as the identity of the
    tube, so a population of specimens is a population of identities: a
    history, a pair, a quad.
    """

    specimen_id: str
    gm_scale: float = 1.0
    emission_wear: float = 0.0
    anode_balance: float = 1.0

    def __post_init__(self) -> None:
        if not self.specimen_id:
            raise ValueError("specimen_id must not be empty")
        if not 0.0 <= self.emission_wear <= 1.0:
            raise ValueError(f"emission_wear out of range: {self.emission_wear}")
        if self.gm_scale <= 0.0:
            raise ValueError(f"gm_scale must be positive: {self.gm_scale}")
        if self.anode_balance <= 0.0:
            raise ValueError(f"anode_balance must be positive: "
                             f"{self.anode_balance}")


def standard_specimens() -> List[SpecimenSpec]:
    """The specimens every type is offered with, one fault each.

    Kept one fault per specimen on purpose: low transconductance with an
    intact cathode, a spent cathode with normal transconductance and two
    mismatched sections are different findings, and the health test is
    expected to tell them apart.
    """
    return [
        SpecimenSpec(SPECIMEN_NOMINAL),
        SpecimenSpec(SPECIMEN_WEAK, gm_scale=sim.SPECIMEN_WEAK_GM_SCALE),
        SpecimenSpec(SPECIMEN_WORN,
                     gm_scale=sim.SPECIMEN_WORN_GM_SCALE,
                     emission_wear=sim.SPECIMEN_WORN_WEAR),
        SpecimenSpec(SPECIMEN_UNBALANCED,
                     anode_balance=sim.SPECIMEN_ANODE_BALANCE),
    ]


def resolve_specimen(value: Union[str, SpecimenSpec]) -> SpecimenSpec:
    """A specimen from either a preset's name or a specification itself.

    A name that is not one of the presets becomes a nominal specimen under
    that identity, which is how a population of plain tubes is built: the
    identity is the only thing that differs.
    """
    if isinstance(value, SpecimenSpec):
        return value
    for candidate in standard_specimens():
        if candidate.specimen_id == value:
            return candidate
    return SpecimenSpec(value)


def simulated_tube_types(lamps: Sequence[LampConfig]) -> List[str]:
    """Every tube the socket can hold: each row of the tube reference with a
    model, by its name there — the tester's cards and the tubes the tester
    has no card of.

    Tubes and not reference sets: one set may draw several tubes, and they
    are heated differently (ECC83 with 12.6 V, 6N2P, drawn with the same
    set, with 6.3 V).
    """
    return sorted(row.key for row in build_records(lamps, catalogue())
                  if row.model is not None)


def card_of(tube_type: str, lamps: Optional[Sequence[LampConfig]]) -> Optional[LampConfig]:
    """The tester card of a tube, by the name of the card or of the
    reference set that is its own (``12AX7`` — ``ECC83``). A tube without a
    card has none, also when the set it is drawn with is of a tube that has
    one (``7027`` — ``6L6``)."""
    if not lamps:
        return None
    named = find_lamp(lamps, tube_type)
    if named is not None:
        return named
    refs = tube_params.lookup_tube(tube_type)
    if refs is None or tube_params.reference_borrowed_from(tube_type) is not None:
        return None
    cat = catalogue()
    for entry, link in index_tester_entries(cat).items():
        if (link.model == refs.name
                and borrowed_model(cat.tubes.get(link.tube), link.model, cat) is None):
            lamp = find_lamp(lamps, entry)
            if lamp is not None:
                return lamp
    return None


@dataclass(frozen=True)
class _Nominal:
    """How a tube is heated — by its voltage, or with 0 V by its current —
    and the point it is specified at."""

    uh: float
    ih: float
    point: Optional[Tuple[float, float, float]] = None      # Ua, Ug1, Ug2
    ia: float = 0.0
    ig2: float = 0.0

    def rated(self, name: str, tube: Optional[CatalogTube]) -> Tuple[float, float]:
        """Volts and amperes of the heater together: a card gives one of
        them, the data sheets both."""
        for option in tube.heater if tube is not None else ():
            if option.uh and option.ih and (
                    option.uh == self.uh if self.uh > 0 else option.ih == self.ih):
                return option.uh, option.ih
        rated = self.uh or _MODEL_UH_FALLBACK_V, self.ih or _MODEL_IH_FALLBACK_A
        log.warning("simulator: no data sheet on file prints the voltage and the current of "
                    "the heater of %s together, taking %.1f V at %.2f A", name, *rated)
        return rated


def _nominal_of_card(lamp: LampConfig) -> _Nominal:
    return _Nominal(lamp.uh, lamp.ih, (lamp.ua, lamp.ug1, lamp.ug2), lamp.ia, lamp.ig2)


def _nominal_of_sheet(tube: CatalogTube, topology: str) -> _Nominal:
    """Of a tube the tester has no card of: the heater and the first point
    of a single tube its data sheets print."""
    heater = tube.heater[0] if tube.heater else None
    uh, ih = ((heater.uh or 0.0, heater.ih or 0.0) if heater is not None
              else (_MODEL_UH_FALLBACK_V, _MODEL_IH_FALLBACK_A))
    for mode in tube.modes:
        v = mode.values
        if (mode.circuit == MODE_CIRCUIT_SINGLE and mode.connection == topology
                and "ua" in v and "ug1" in v
                and (topology != TOPOLOGY_PENTODE or "ug2" in v)):
            return _Nominal(uh, ih, (v["ua"], v["ug1"], v.get("ug2", 0.0)),
                            v.get("ia", 0.0), v.get("ig2", 0.0))
    return _Nominal(uh, ih)


def _nominal_of(tube_type: str, topology: str,
                lamps: Optional[Sequence[LampConfig]]) -> _Nominal:
    """The card where there is one, else the data sheets."""
    lamp = card_of(tube_type, lamps)
    if lamp is not None:
        return _nominal_of_card(lamp)
    tube = catalogue().tubes.get(tube_params.catalogue_tube_of(tube_type) or "")
    if tube is not None:
        return _nominal_of_sheet(tube, topology)
    return _Nominal(_MODEL_UH_FALLBACK_V, _MODEL_IH_FALLBACK_A)


class _System:
    """One electrode system: its model, how much of the type's current this
    specimen draws, and what its cathode can give."""

    def __init__(self, refs: tube_params.TubeRefParams, model_type: Optional[str],
                 nominal: _Nominal, heater_w: float, scale: float, wear: float,
                 contact: int) -> None:
        self.contact = contact
        self.is_triode: bool = refs.topology == TOPOLOGY_TRIODE
        self.model: TubeModelProtocol = _build_model(refs, model_type, nominal)
        self._scale = scale
        # An anode current that falls with the anode voltage goes to the
        # screen from here down, for a model that does not say so itself.
        self._knee_from_v = (
            nominal.point[0] if nominal.point is not None and not self.is_triode
            and self.model.model_type == MODEL_TYPE_KOREN else 0.0)

        # The emission ceiling is anchored to what the model itself draws at
        # the catalogued operating point, not to the catalogue's nominal Ia:
        # a model is fitted to the curves and points of data sheets and does
        # not have to agree with the catalogue figure (it stands within a
        # quarter of it; a tube with a borrowed model further off), and an
        # anchor taken from the catalogue would put the knee of a fresh tube
        # inside the heater sweep.
        self.demand_ma: float = self._nominal_demand(refs.name, nominal)
        fresh = max(sim.EMISSION_MA_PER_HEATER_W * heater_w / self.demand_ma,
                    sim.EMISSION_RESERVE_LEAST)
        # (emission is lost by shares, not by milliamperes: half worn is half
        # way down between the two on a logarithmic scale)
        self.available_ma: float = (
            self.demand_ma * fresh ** (1.0 - wear) * sim.EMISSION_RESERVE_SPENT ** wear)

    def _nominal_demand(self, name: str, nominal: _Nominal) -> float:
        """Cathode current the type draws at its nominal operating point.

        Taken without the specimen's transconductance scale, because the
        cathode's capability does not depend on it.
        """
        if nominal.point is not None:
            demand = sum(self._of_the_model(*nominal.point))
            if demand > 0.0:
                return demand
        log.warning("simulator: no nominal point %s draws a current at, "
                    "falling back to the catalogue figure", name)
        return nominal.ia if nominal.ia > 0.0 else _IA_NOMINAL_FALLBACK_MA

    def _of_the_model(self, ua: float, ug1: float, ug2: float) -> Tuple[float, float]:
        if self.is_triode:
            return max(self.model.ia(ua, ug1), 0.0), 0.0
        return (max(self.model.ia(ua, ug1, ug2), 0.0),
                max(self.model.ig2(ua, ug1, ug2), 0.0))

    def space_charge(self, ua: float, ug1: float, ug2: float) -> Tuple[float, float]:
        """Current this specimen draws while its cathode has enough."""
        ia, ig2 = self._of_the_model(ua, ug1, ug2)
        if ua < self._knee_from_v:
            ig2 += _SCREEN_TAKES * max(
                self._of_the_model(self._knee_from_v, ug1, ug2)[0] - ia, 0.0)
        return ia * self._scale, ig2 * self._scale

    def currents(self, ua: float, ug1: float, ug2: float,
                 heater_ratio: float) -> Tuple[float, float]:
        ia, ig2 = self.space_charge(ua, ug1, ug2)
        plateau = max(1.0 + sim.PLATEAU_HEATER_SLOPE * (heater_ratio - 1.0), 0.0)
        ia, ig2 = ia * plateau, ig2 * plateau
        available = self.available_ma * heater_ratio ** sim.EMISSION_HEATER_EXP
        if ia + ig2 > available:
            # Emission-limited: the cathode cannot supply what the field asks
            # for, so anode and screen share what there is, keeping their
            # proportion.
            share = available / (ia + ig2)
            ia, ig2 = ia * share, ig2 * share
        return ia, ig2

    @property
    def reserve(self) -> float:
        return self.available_ma / (self.demand_ma * self._scale)


class VirtualTube:
    """One specimen of one type, ready to be asked for its currents."""

    # nothing in it changes with time but the warmth of its cathode, which
    # the instrument keeps along with the heater
    at_rest = True
    has_heater = True

    def __init__(self, tube_type: str, specimen: SpecimenSpec,
                 lamps: Optional[List[LampConfig]] = None,
                 model_type: Optional[str] = None) -> None:
        refs = tube_params.lookup_tube(tube_type)
        if refs is None:
            raise UnknownTubeTypeError(tube_type)

        self.tube_type: str = tube_type
        self._set_of: Optional[str] = tube_params.reference_borrowed_from(tube_type)
        self.specimen: SpecimenSpec = specimen
        self.topology: str = refs.topology

        sheet = catalogue().tubes.get(tube_params.catalogue_tube_of(tube_type) or "")
        kind = sheet.kind if sheet is not None else ""
        nominal = _nominal_of(tube_type, refs.topology, lamps)
        self.uh_nominal: float = nominal.uh
        self.ih_nominal: float = nominal.ih
        self._heater_rated: Tuple[float, float] = nominal.rated(tube_type, sheet)
        self.cathode_lag_s: float = (sim.DIRECT_CATHODE_LAG_S if kind == KIND_DIRECT_HEATED_TRIODE
                                     else sim.CATHODE_LAG_S)

        heater_w = self._heater_rated[0] * self._heater_rated[1]
        if kind in (KIND_DUAL_TRIODE, KIND_TRIODE_PENTODE):
            heater_w /= _SYSTEMS_OF_A_DOUBLE_TUBE

        def system(of: tube_params.TubeRefParams, point: _Nominal, contact: int,
                   model: Optional[str] = None, balance: float = 1.0) -> _System:
            return _System(of, model, point, heater_w, specimen.gm_scale * balance,
                           specimen.emission_wear, contact)

        card = card_of(tube_type, lamps)
        first = card.measuring_anode if card is not None and kind == KIND_TRIODE_PENTODE else ANODE_FIRST
        self._own = system(refs, nominal, first, model_type)
        self._systems: List[_System] = [self._own]
        if kind == KIND_DUAL_TRIODE:
            self._systems.append(system(refs, nominal, ANODE_SECOND, model_type,
                                        specimen.anode_balance))
        elif kind == KIND_TRIODE_PENTODE:
            for other in _others_in_the_envelope(tube_type, sheet, lamps):
                of = tube_params.lookup_tube(other.tube_type)
                if of is not None:
                    self._systems.append(system(of, _nominal_of_card(other), other.measuring_anode))
        self.model_type: str = self._own.model.model_type

    # ── public API ───────────────────────────────────────────────────────

    @property
    def lamp_id(self) -> str:
        """Identity the application will store with a measurement."""
        return self.specimen.specimen_id

    @property
    def label(self) -> str:
        """One line naming what is in the socket, for the panel: a tube
        drawn with the reference set of another one says whose."""
        model = (self.model_type if self._set_of is None
                 else f"{self.model_type} ({self._set_of})")
        return f"{self.tube_type} / {self.lamp_id} / {model}"

    @property
    def is_triode(self) -> bool:
        return self.topology == TOPOLOGY_TRIODE

    def advance(self, seconds: float) -> None:
        """Nothing in it changes with time (:attr:`at_rest`)."""

    def currents(self, *, ua: float, ug1: float, ug2: float, uh: float,
                 ih: float = 0.0, anode: int = ANODE_FIRST) -> Tuple[float, float]:
        """Anode and screen current in mA at this operating point, *anode*
        the contact of the tester that is fed.

        Returns zeros below :data:`constants.HEATER_DEAD_RATIO` of the
        nominal heater: with no space-charge cloud the emission law stops
        describing anything, and reporting a plausible number there would be
        an invention.
        """
        heater_ratio = self._heater_ratio(uh, ih)
        if heater_ratio <= sim.HEATER_DEAD_RATIO:
            return 0.0, 0.0
        ia = ig2 = 0.0
        for system in self._systems:
            fed = system.contact == anode
            if fed or not system.is_triode:
                # (a contact that is not selected is open)
                of_it = system.currents(ua if fed else 0.0, ug1, ug2, heater_ratio)
                ia, ig2 = ia + of_it[0], ig2 + of_it[1]
        return ia, ig2

    def heater_current(self, uh: float) -> float:
        """Amperes the heater draws at ``uh`` volts."""
        volts, amperes = self._heater_rated
        return amperes * (max(uh, 0.0) / volts) ** sim.HEATER_CURRENT_EXP

    def heater_voltage(self, ih: float) -> float:
        """Volts across the heater at ``ih`` amperes."""
        volts, amperes = self._heater_rated
        return volts * (max(ih, 0.0) / amperes) ** (1.0 / sim.HEATER_CURRENT_EXP)

    def _heater_ratio(self, uh: float, ih: float) -> float:
        """The heater against its nominal: by its voltage or, for a tube of
        a series string, whose card gives none, by the current it is fed."""
        if self.uh_nominal > 0.0:
            return uh / self.uh_nominal
        return ih / self.ih_nominal if self.ih_nominal > 0.0 else 0.0

    def emission_reserve_ratio(self) -> float:
        """Available cathode current over the demand at the nominal point.

        Diagnostic for tests: it is the quantity the health test estimates,
        and it says whether this specimen's knee falls inside the sweep. A
        specimen with reduced transconductance draws less, so its reserve is
        larger than the type's — low transconductance is not a spent cathode.
        """
        return self._own.reserve

    def space_charge(self, *, ua: float, ug1: float, ug2: float) -> Tuple[float, float]:
        """What its own system would draw with a cathode that has enough."""
        return self._own.space_charge(ua, ug1, ug2)


def _others_in_the_envelope(tube_type: str, sheet: CatalogTube,
                            lamps: Optional[Sequence[LampConfig]]) -> List[LampConfig]:
    """The cards of the systems a triode-pentode holds besides this one."""
    cards = (find_lamp(lamps, name) for name in sheet.tester if name != tube_type) if lamps else ()
    return [card for card in cards if card is not None]


def available_models(tube_type: str) -> List[str]:
    """Model types this tube can be simulated with, in preference order.

    Only those whose parameters the database actually publishes: asking for
    a model a type has no parameters for is an error, not a fallback.
    """
    refs = tube_params.lookup_tube(tube_type)
    if refs is None:
        raise UnknownTubeTypeError(tube_type)
    offered = []
    if refs.reefman is not None:
        offered.append(MODEL_TYPE_REEFMAN)
    if refs.koren is not None:
        offered.append(MODEL_TYPE_KOREN)
    if refs.dempwolf is not None:
        offered.append(MODEL_TYPE_DEMPWOLF)
    return offered


def _build_model(refs: tube_params.TubeRefParams, model_type: Optional[str],
                 nominal: _Nominal) -> TubeModelProtocol:
    """The requested model, or the best available when none is named.

    Unnamed resolves to Reefman where its parameters exist and Koren
    otherwise: Reefman splits the cathode current between anode and screen
    from the published equations, so it is the better choice for a pentode,
    but its parameters are known for only a few types while Koren's are
    published for every catalogued one. Koren it is, too, where the screen
    current of the Reefman set is nowhere near the card. A model named
    explicitly is never substituted — a silent fallback would make the
    simulated physics differ from what the panel says it is.
    """
    builders = {
        MODEL_TYPE_REEFMAN: lambda: ReefmanModel(
            name=refs.name, topology=refs.topology, reefman=refs.reefman),
        MODEL_TYPE_KOREN: lambda: TubeModel(
            name=refs.name, topology=refs.topology, koren=refs.koren),
        MODEL_TYPE_DEMPWOLF: lambda: DempwolfModel(
            name=refs.name, topology=refs.topology, dempwolf=refs.dempwolf),
    }
    params = {
        MODEL_TYPE_REEFMAN: refs.reefman,
        MODEL_TYPE_KOREN: refs.koren,
        MODEL_TYPE_DEMPWOLF: refs.dempwolf,
    }
    if model_type:
        if params.get(model_type) is None:
            raise UnknownTubeTypeError(
                f"{refs.name}: no {model_type} parameters are published")
        return builders[model_type]()
    offered = [builders[candidate]() for candidate in (MODEL_TYPE_REEFMAN, MODEL_TYPE_KOREN)
               if params[candidate] is not None]
    if not offered:
        raise UnknownTubeTypeError(
            f"{refs.name}: neither Reefman nor Koren parameters are available")
    return next((model for model in offered if _loads_its_screen(model, nominal)), offered[0])


def _loads_its_screen(model: TubeModelProtocol, nominal: _Nominal) -> bool:
    """Whether the screen current of a model is of the size of the card's."""
    if nominal.point is None or nominal.ig2 <= 0.0:
        return True
    drawn = model.ig2(*nominal.point)
    return nominal.ig2 / _SCREEN_OFF_AT_MOST <= drawn <= nominal.ig2 * _SCREEN_OFF_AT_MOST


# Used only when neither a card nor the tube catalogue knows the type.
_MODEL_UH_FALLBACK_V = 6.3
_MODEL_IH_FALLBACK_A = 0.3
_IA_NOMINAL_FALLBACK_MA = 10.0
