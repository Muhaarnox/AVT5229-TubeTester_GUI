"""Pins for the virtual tube.

The simulator exists so the application can be exercised without hardware,
which only works while the simulated tube behaves like a tube: current that
follows the published model, a cathode with a finite reserve, and an emission
knee whose position follows wear. Those are the properties pinned here.
"""
from __future__ import annotations

from typing import Dict, List

import pytest

from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import TOPOLOGY_TRIODE
from lm19.scan.io import command_heater
from lm19.simulator import (
    SPECIMEN_NOMINAL,
    SPECIMEN_WEAK,
    SPECIMEN_WORN,
    SpecimenSpec,
    UnknownTubeTypeError,
    VirtualTube,
    simulated_tube_types,
    standard_specimens,
)
from lm19.simulator import constants as sim
from lm19.simulator.device import DeviceLimits
from lm19.simulator.session import SimulatorSession
from tests._sim_rig import quick_link

PENTODE_EXAMPLE = "EL84"
TRIODE_EXAMPLE = "6N6P"


@pytest.fixture(scope="module")
def lamps():
    return load_lamps()


def _nominal_point(lamps, tube_type):
    lamp = find_lamp(lamps, tube_type)
    assert lamp is not None, f"{tube_type} missing from the lamp catalogue"
    return lamp



def _specimens(tube_type: str, lamps: List[LampConfig]) -> Dict[str, VirtualTube]:
    """The standard ones of a type, by their names."""
    return {spec.specimen_id: VirtualTube(tube_type, spec, lamps) for spec in standard_specimens()}


class TestEveryCataloguedTypeIsOffered:
    """The offered list is derived from the database, not maintained by hand."""

    def test_the_cards_with_a_model_and_the_tubes_without_a_card(self, lamps):
        from lm19 import tube_params
        from lm19.tube_catalog import catalogue

        cards = {lamp.tube_type for lamp in lamps}
        cardless = {key for key, tube in catalogue().tubes.items()
                    if tube.model is not None and not cards & set(tube.tester)}
        with_a_model = {name for name in cards if tube_params.lookup_tube(name) is not None}
        assert len(with_a_model) > 40 and {"6550", "300B", "7027"} <= cardless
        offered = simulated_tube_types(lamps)
        assert sorted(with_a_model | cardless) == offered

    def test_no_reference_set_is_out_of_reach(self, lamps):
        from lm19 import tube_params
        assert ({tube_params.lookup_tube(name).name for name in simulated_tube_types(lamps)}
                == set(tube_params.list_tubes()))

    def test_every_type_builds(self, lamps):
        failures = []
        for tube_type in simulated_tube_types(lamps):
            try:
                VirtualTube(tube_type, SpecimenSpec(SPECIMEN_NOMINAL), lamps)
            except Exception as exc:                      # noqa: BLE001 - reported
                failures.append(f"{tube_type}: {type(exc).__name__}: {exc}")
        assert not failures, "types that cannot be simulated: " + "; ".join(failures)

    def test_unknown_type_is_rejected(self, lamps):
        with pytest.raises(UnknownTubeTypeError):
            VirtualTube("no such tube", SpecimenSpec(SPECIMEN_NOMINAL), lamps)


def _cards_with_a_set() -> list:
    """The tester cards a reference set draws, its own or another tube's."""
    from lm19.config import load_lamps
    from lm19.tube_params import lookup_tube
    return [lamp for lamp in load_lamps() if lookup_tube(lamp.tube_type) is not None]


class TestEveryCardMeetsItsTube:
    """The window heats the tube and sets its point by the card: "ECC83" at
    12.6 V, "6N2P", drawn with the same set, at 6.3 V, "PCL86P" at 0.3 A."""

    def test_tubes_drawn_with_the_set_of_another_are_among_them(self):
        from lm19.tube_params import reference_borrowed_from
        assert {"6N2P", "PCC88"} <= {lamp.tube_type for lamp in _cards_with_a_set()
                                     if reference_borrowed_from(lamp.tube_type)}

    @pytest.mark.parametrize("lamp", _cards_with_a_set(), ids=lambda lamp: lamp.tube_type)
    def test_at_the_point_of_the_card_the_tube_draws_its_current(self, lamp, lamps):
        tube = _specimens(lamp.tube_type, lamps)[SPECIMEN_NOMINAL]
        ia, ig2 = tube.currents(ua=lamp.ua, ug1=lamp.ug1, ug2=lamp.ug2,
                                uh=lamp.uh, ih=lamp.ih, anode=lamp.measuring_anode)
        # a published set of one measured tube may stand at 0.57 of its sheet
        assert 0.55 * lamp.ia < ia < 1.35 * lamp.ia, (ia, lamp.ia)
        assert (ig2 > 0.0) != lamp.is_triode

    @pytest.mark.parametrize("lamp", _cards_with_a_set(), ids=lambda lamp: lamp.tube_type)
    def test_its_heater_does_not_trip_the_instrument(self, lamp, lamps):
        """A 6AS7 takes the 2.5 A that is the most a tester can be SET to,
        and its scan ended with no point and "device protection"."""
        session = SimulatorSession()
        session.configure(virtual_clock=True)
        session.insert(lamp.tube_type, SPECIMEN_NOMINAL)
        link = quick_link(session)
        # a little above its card, as the instrument reads it
        command_heater(link, 1.05 * lamp.uh, 1.05 * lamp.ih if lamp.heated_by_current else 0.0)
        session.device.advance(30.0)
        assert link.get_param("Er", real=False) == 0
        assert session.device.state().true["Uh"] > 0.9 * lamp.uh

    def test_the_heater_trips_where_the_firmware_does(self):
        """``adcih > 400`` of one sample; the reading is the sum of 64 of them
        x its reference of 509 / 32768, in steps of 10 mA."""
        from lm19.config import load_device_limits
        levels = DeviceLimits.from_config()
        assert levels.ih_max_a == pytest.approx(400 * 64 * 509 / 32768 / 100, abs=0.005)
        assert levels.ih_max_a > load_device_limits()["ih_max"]

    def test_there_are_tubes_heated_by_current_among_them(self):
        assert {lamp.tube_type for lamp in _cards_with_a_set()
                if lamp.heated_by_current} >= {"PCC84", "PCC85", "PCL86P", "PCL86T"}

    def test_a_tube_heated_by_current_follows_it(self, lamps):
        lamp = _nominal_point(lamps, "PCC84")
        tube = _specimens("PCC84", lamps)[SPECIMEN_NOMINAL]
        point = dict(ua=lamp.ua, ug1=lamp.ug1, ug2=0.0)
        hot = tube.currents(ih=lamp.ih, uh=0.0, **point)[0]
        cool = tube.currents(ih=0.8 * lamp.ih, uh=0.0, **point)[0]
        assert hot > cool > 0.0
        assert tube.currents(ih=0.0, uh=6.3, **point) == (0.0, 0.0)

    def test_the_card_of_a_set_is_that_of_its_own_tube(self, lamps):
        from lm19.simulator.tube import card_of
        assert card_of("12AX7", lamps).tube_type == "ECC83"
        # PCC88 is drawn with the same set and is heated otherwise
        assert card_of("6DJ8", lamps).tube_type == "ECC88"
        assert card_of("PCC88", lamps).tube_type == "PCC88"
        assert card_of("ECC88", None) is None
        # no card of its own, and not that of the tube its set is of
        assert card_of("KT120", lamps) is None
        assert card_of("7027", lamps) is None

    def test_the_label_says_whose_set_draws_a_tube(self, lamps):
        def label(name: str) -> str:
            return VirtualTube(name, SpecimenSpec(SPECIMEN_NOMINAL), lamps).label
        assert label("6N2P").startswith("6N2P / ") and label("6N2P").endswith("(12AX7)")
        assert label("ECC83").startswith("ECC83 / ") and "(" not in label("ECC83")


def _tubes_without_a_card() -> list:
    from lm19.config import load_lamps
    from lm19.simulator.tube import card_of
    lamps = load_lamps()
    return [name for name in simulated_tube_types(lamps) if card_of(name, lamps) is None]


class TestATubeWithoutACard:
    """Heated and specified as its data sheets print it: with a heater of
    6.3 V and a cathode of 10 mA for all, a 2A3 drew a hundredth of its
    current and a 6550 a sixth."""

    @pytest.mark.parametrize("name", _tubes_without_a_card())
    def test_the_cathode_is_enough_for_the_first_printed_point(self, name, lamps):
        from lm19.tube_catalog import MODE_CIRCUIT_SINGLE, catalogue
        sheet = catalogue().tubes[name]
        tube = VirtualTube(name, SpecimenSpec(SPECIMEN_NOMINAL), lamps)
        assert tube.uh_nominal == sheet.heater[0].uh
        point = next(m.values for m in sheet.modes
                     if m.circuit == MODE_CIRCUIT_SINGLE and m.connection == tube.topology
                     and "ug1" in m.values)
        ua, ug1, ug2 = point["ua"], point["ug1"], point.get("ug2", 0.0)
        wanted = tube.space_charge(ua=ua, ug1=ug1, ug2=ug2)
        assert tube.currents(ua=ua, ug1=ug1, ug2=ug2, uh=tube.uh_nominal) == pytest.approx(wanted)
        if "ia" in point:
            assert wanted[0] == pytest.approx(point["ia"], rel=0.35)

    def test_the_heaters_are_not_all_alike(self, lamps):
        assert {VirtualTube(name, SpecimenSpec(SPECIMEN_NOMINAL), lamps).uh_nominal
                for name in _tubes_without_a_card()} >= {2.5, 5.0, 6.3, 10.0}


class TestCurrentsAtTheOperatingPoint:
    def test_pentode_draws_anode_and_screen_current(self, lamps):
        lamp = _nominal_point(lamps, PENTODE_EXAMPLE)
        tube = _specimens(PENTODE_EXAMPLE, lamps)[SPECIMEN_NOMINAL]
        ia, ig2 = tube.currents(ua=lamp.ua, ug1=lamp.ug1, ug2=lamp.ug2, uh=lamp.uh)
        assert ia > 0.0 and ig2 > 0.0
        # The screen takes a minor share of the cathode current, never the bulk.
        assert ig2 < ia / 2.0
        # Same order of magnitude as the catalogued figure: the model is a fit
        # to datasheet curves, so equality is not expected, a factor of three is.
        assert lamp.ia / 3.0 < ia < lamp.ia * 3.0

    def test_triode_has_no_screen_current(self, lamps):
        lamp = _nominal_point(lamps, TRIODE_EXAMPLE)
        tube = _specimens(TRIODE_EXAMPLE, lamps)[SPECIMEN_NOMINAL]
        assert tube.topology == TOPOLOGY_TRIODE
        ia, ig2 = tube.currents(ua=lamp.ua, ug1=lamp.ug1, ug2=0.0, uh=lamp.uh)
        assert ia > 0.0
        assert ig2 == 0.0

    def test_closing_the_grid_reduces_the_current(self, lamps):
        lamp = _nominal_point(lamps, TRIODE_EXAMPLE)
        tube = _specimens(TRIODE_EXAMPLE, lamps)[SPECIMEN_NOMINAL]
        open_ia = tube.currents(ua=lamp.ua, ug1=lamp.ug1, ug2=0.0, uh=lamp.uh)[0]
        closed_ia = tube.currents(ua=lamp.ua, ug1=lamp.ug1 - 4.0, ug2=0.0,
                                  uh=lamp.uh)[0]
        assert closed_ia < open_ia

    def test_a_weak_specimen_draws_less(self, lamps):
        lamp = _nominal_point(lamps, PENTODE_EXAMPLE)
        tray = _specimens(PENTODE_EXAMPLE, lamps)
        point = dict(ua=lamp.ua, ug1=lamp.ug1, ug2=lamp.ug2, uh=lamp.uh)
        assert (tray[SPECIMEN_WEAK].currents(**point)[0]
                < tray[SPECIMEN_NOMINAL].currents(**point)[0])


class TestHeaterAndEmission:
    """The heater sweep has to show a sloped plateau and a knee that moves."""

    def test_plateau_sags_slightly_above_the_knee(self, lamps):
        lamp = _nominal_point(lamps, PENTODE_EXAMPLE)
        tube = _specimens(PENTODE_EXAMPLE, lamps)[SPECIMEN_NOMINAL]
        point = dict(ua=lamp.ua, ug1=lamp.ug1, ug2=lamp.ug2)
        at_nominal = tube.currents(uh=lamp.uh, **point)[0]
        at_eighty = tube.currents(uh=lamp.uh * 0.8, **point)[0]
        drop = 1.0 - at_eighty / at_nominal
        # A real plateau is tilted, not flat: the knee detector must be able to
        # tell this slope apart from an emission knee.
        assert 0.02 < drop < 0.25, f"plateau drop at 80 % heater: {drop:.3f}"

    def test_a_worn_cathode_knees_inside_the_sweep(self, lamps):
        lamp = _nominal_point(lamps, PENTODE_EXAMPLE)
        tray = _specimens(PENTODE_EXAMPLE, lamps)
        point = dict(ua=lamp.ua, ug1=lamp.ug1, ug2=lamp.ug2)

        def drop_at(tube, fraction):
            base = tube.currents(uh=lamp.uh, **point)[0]
            return 1.0 - tube.currents(uh=lamp.uh * fraction, **point)[0] / base

        worn_drop = drop_at(tray[SPECIMEN_WORN], 0.8)
        fresh_drop = drop_at(tray[SPECIMEN_NOMINAL], 0.8)
        # The worn specimen is already emission-limited where the fresh one is
        # still on its plateau — that difference is what the health test reads.
        assert worn_drop > fresh_drop * 2.0
        assert worn_drop > 0.3

    def test_reserve_orders_the_specimens(self, lamps):
        tray = _specimens(TRIODE_EXAMPLE, lamps)
        weak = tray[SPECIMEN_WEAK].emission_reserve_ratio()
        fresh = tray[SPECIMEN_NOMINAL].emission_reserve_ratio()
        worn = tray[SPECIMEN_WORN].emission_reserve_ratio()
        # Reduced transconductance is not a spent cathode: the weak specimen
        # asks for less, so its reserve is the largest of the three.
        assert weak > fresh > worn
        assert worn < 2.0

    def test_a_cold_cathode_emits_nothing(self, lamps):
        lamp = _nominal_point(lamps, TRIODE_EXAMPLE)
        tube = _specimens(TRIODE_EXAMPLE, lamps)[SPECIMEN_NOMINAL]
        cold = lamp.uh * sim.HEATER_DEAD_RATIO * 0.5
        assert tube.currents(ua=lamp.ua, ug1=lamp.ug1, ug2=0.0, uh=cold) == (0.0, 0.0)

    def test_emission_limit_scales_anode_and_screen_together(self, lamps):
        """A starved cathode cannot keep the Ia/Ig2 split it had."""
        lamp = _nominal_point(lamps, PENTODE_EXAMPLE)
        tube = _specimens(PENTODE_EXAMPLE, lamps)[SPECIMEN_WORN]
        point = dict(ua=lamp.ua, ug1=lamp.ug1, ug2=lamp.ug2)
        ia_hot, ig2_hot = tube.currents(uh=lamp.uh, **point)
        ia_cool, ig2_cool = tube.currents(uh=lamp.uh * 0.7, **point)
        assert ia_cool < ia_hot and ig2_cool < ig2_hot
        # Proportion preserved while the limit is the cathode, not the field.
        assert ig2_hot / ia_hot == pytest.approx(ig2_cool / ia_cool, rel=0.05)


class TestSpecimenSpecGuards:
    def test_wear_outside_the_range_is_rejected(self):
        with pytest.raises(ValueError):
            SpecimenSpec("bad", emission_wear=1.5)

    def test_non_positive_scale_is_rejected(self):
        with pytest.raises(ValueError):
            SpecimenSpec("bad", gm_scale=0.0)
