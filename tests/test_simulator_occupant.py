"""What sits in the simulated socket: a specimen of a tube, or a resistor.

Two things are pinned here that nothing else can pin. A resistor is the
load the calibration wizard is built around, so its current has to be
Ohm's law and nothing else — a resistor that behaved like a tube would let
a broken wizard pass. And a double tube's two sections have to differ,
because the anode number is carried through measurements, history and
matching, and with identical sections none of that is exercised.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import pytest

from lm19.config import load_lamps
from lm19.protocol import encode_ih, encode_ug1, encode_uh
from lm19.simulator import constants as sim
from lm19.simulator.device import (
    CHANNEL_IH,
    CHANNEL_UH,
    HEATER_REACH_V,
    VirtualDevice,
)
from lm19.simulator.faults import FaultInjection
from lm19.simulator.occupant import (
    RESISTOR_LAMP_ID,
    SocketOccupant,
    VirtualResistor,
)
from lm19.simulator.tube import (
    ANODE_FIRST,
    SPECIMEN_NOMINAL,
    SPECIMEN_UNBALANCED,
    SpecimenSpec,
    VirtualTube,
    resolve_specimen,
    standard_specimens,
)
from lm19.simulator.timebase import FAST_SETTLE_SCALE

TWIN_TRIODE = "6N6P"
PENTODE = "EL84"

# A resistor from the window the wizard recommends for all three channels.
OHMS = 9_840.0
WATTS = 50.0


@pytest.fixture(scope="module")
def lamps():
    return load_lamps()


class TestTheResistor:
    def test_the_current_is_ohms_law(self):
        resistor = VirtualResistor(OHMS, WATTS)
        ia, ig2 = resistor.currents(ua=100.0, ug1=0.0, ug2=0.0, uh=0.0)
        assert ia == pytest.approx(100.0 / OHMS * 1000.0, rel=1e-9)
        assert ig2 == 0.0

    def test_the_screen_channel_is_the_same_resistor(self):
        """The procedure moves one resistor from channel to channel."""
        resistor = VirtualResistor(OHMS, WATTS)
        _ia, ig2 = resistor.currents(ua=0.0, ug1=0.0, ug2=150.0, uh=0.0)
        assert ig2 == pytest.approx(150.0 / OHMS * 1000.0, rel=1e-9)

    def test_neither_grid_nor_heater_does_anything(self):
        """A resistor has no cathode, which is why it can calibrate a range."""
        resistor = VirtualResistor(OHMS, WATTS)
        cold = resistor.currents(ua=200.0, ug1=-24.0, ug2=0.0, uh=0.0)
        hot = resistor.currents(ua=200.0, ug1=0.0, ug2=0.0, uh=6.3)
        assert cold == hot

    def test_a_negative_source_draws_nothing(self):
        resistor = VirtualResistor(OHMS, WATTS)
        assert resistor.currents(ua=-50.0, ug1=0.0, ug2=0.0, uh=0.0) == (0.0, 0.0)

    def test_an_impossible_resistor_is_refused(self):
        with pytest.raises(ValueError):
            VirtualResistor(0.0, WATTS)
        with pytest.raises(ValueError):
            VirtualResistor(OHMS, 0.0)

    def test_it_is_not_a_tube_and_says_so(self):
        """A measurement file that called a resistor a tube would be a forgery."""
        resistor = VirtualResistor(OHMS, WATTS)
        assert resistor.lamp_id == RESISTOR_LAMP_ID
        assert isinstance(resistor, SocketOccupant)

    def test_an_overload_is_logged(self, caplog):
        resistor = VirtualResistor(1_000.0, 1.0)
        with caplog.at_level("WARNING"):
            resistor.currents(ua=290.0, ug1=0.0, ug2=0.0, uh=0.0)
        assert any("is rated" in record.getMessage()
                   for record in caplog.records), caplog.text


class TestResistorWarmUp:
    """Drift has to develop over time, or it is invisible to a two-point fit.

    A resistance that is already hot at the first point is a uniform gain
    error, and the fit absorbs it: the effect worth reproducing is that the
    early points are cold and the later ones are not.
    """

    def _current_at(self, resistor, seconds):
        resistor.currents(ua=200.0, ug1=0.0, ug2=0.0, uh=0.0)
        resistor.advance(seconds)
        ia, _ig2 = resistor.currents(ua=200.0, ug1=0.0, ug2=0.0, uh=0.0)
        return ia

    def test_a_warm_resistor_passes_less_current(self):
        resistor = VirtualResistor(OHMS, WATTS,
                                   drift_per_w=sim.RESISTOR_DRIFT_PER_W)
        cold = self._current_at(resistor, 0.0)
        warm = self._current_at(resistor, sim.RESISTOR_WARMUP_TAU_S * 4)
        assert warm < cold
        # The measured order of magnitude: a few tenths of a per cent to a
        # couple of per cent, not a factor.
        assert 0.001 < (cold - warm) / cold < 0.05, (cold, warm)

    def test_the_drift_takes_time(self):
        """Half a time constant must not get the whole way there."""
        resistor = VirtualResistor(OHMS, WATTS,
                                   drift_per_w=sim.RESISTOR_DRIFT_PER_W)
        cold = self._current_at(resistor, 0.0)
        early = self._current_at(resistor, sim.RESISTOR_WARMUP_TAU_S * 0.1)
        late = self._current_at(resistor, sim.RESISTOR_WARMUP_TAU_S * 8)
        assert cold > early > late

    def test_without_a_coefficient_nothing_drifts(self):
        """The discriminating half: the default resistor is stable."""
        resistor = VirtualResistor(OHMS, WATTS)
        assert self._current_at(resistor, 0.0) == self._current_at(
            resistor, sim.RESISTOR_WARMUP_TAU_S * 10)


class TestTheResistorInTheSocket:
    def test_the_instrument_reports_the_resistor_current(self):
        device = VirtualDevice(VirtualResistor(OHMS, WATTS), noise=False,
                               settle_scale=FAST_SETTLE_SCALE)
        device.set_raw("Ua", 150)
        device.advance(1.0)
        ia_ma, _ig2 = device.currents_ma()
        assert ia_ma == pytest.approx(150.0 / OHMS * 1000.0, rel=1e-6)
        # And it comes back through the measurement path as well.
        state = device.state()
        assert state.reported["Ia"] == pytest.approx(ia_ma, abs=0.02)


class TestWarmingUpThroughTheInstrument:
    """The call site, not the function: the device has to pass time on.

    A resistor that warms only when a test calls it directly would never
    warm during a calibration, which is the one place it matters.
    """

    def test_a_long_run_heats_the_resistor_in_the_socket(self):
        device = VirtualDevice(
            VirtualResistor(OHMS, WATTS,
                            drift_per_w=sim.RESISTOR_DRIFT_PER_W),
            noise=False, settle_scale=FAST_SETTLE_SCALE)
        device.set_raw("Ua", 250)
        device.advance(1.0)
        cold, _ = device.currents_ma()
        device.advance(sim.RESISTOR_WARMUP_TAU_S * 4)
        warm, _ = device.currents_ma()
        assert warm < cold, (cold, warm)

    def test_a_stable_resistor_does_not_drift_in_the_socket(self):
        device = VirtualDevice(VirtualResistor(OHMS, WATTS), noise=False,
                               settle_scale=FAST_SETTLE_SCALE)
        device.set_raw("Ua", 250)
        device.advance(1.0)
        before, _ = device.currents_ma()
        device.advance(sim.RESISTOR_WARMUP_TAU_S * 4)
        after, _ = device.currents_ma()
        assert after == before


class TestTwinSections:
    def test_the_second_section_differs(self, lamps):
        spec = resolve_specimen(SPECIMEN_UNBALANCED)
        tube = VirtualTube(TWIN_TRIODE, spec, lamps)
        first = tube.currents(ua=150.0, ug1=-4.0, ug2=0.0, uh=6.3,
                              anode=ANODE_FIRST)
        second = tube.currents(ua=150.0, ug1=-4.0, ug2=0.0, uh=6.3, anode=2)
        assert first[0] > 0.0
        assert second[0] == pytest.approx(first[0] * spec.anode_balance,
                                          rel=1e-9)

    def test_a_balanced_specimen_has_equal_sections(self, lamps):
        """The discriminating half: the scale must come from the specimen."""
        tube = VirtualTube(TWIN_TRIODE, resolve_specimen(SPECIMEN_NOMINAL),
                           lamps)
        assert (tube.currents(ua=150.0, ug1=-4.0, ug2=0.0, uh=6.3, anode=2)
                == tube.currents(ua=150.0, ug1=-4.0, ug2=0.0, uh=6.3,
                                 anode=ANODE_FIRST))

    def test_the_instrument_follows_the_anode_selector(self, lamps):
        """The call site: the device has to pass the selected section on."""
        tube = VirtualTube(TWIN_TRIODE, resolve_specimen(SPECIMEN_UNBALANCED),
                           lamps)
        device = VirtualDevice(tube, noise=False,
                               settle_scale=FAST_SETTLE_SCALE)
        device.set_raw("Uh", encode_uh(6.3))
        device.set_raw("Ug1", encode_ug1(-4.0))
        device.set_raw("Ua", 150)
        device.advance(1.0)
        first, _ = device.currents_ma()
        device.set_raw("An", 2)
        second, _ = device.currents_ma()
        assert first > 0.0
        assert second < first

    def test_the_balance_is_part_of_the_specimen_contract(self):
        with pytest.raises(ValueError):
            SpecimenSpec("x", anode_balance=0.0)


class TestATubeOfASeriesString:
    """Its card gives a heater current and no voltage: the window sets Ih."""

    def test_the_heater_current_of_the_device_reaches_it(self, lamps):
        from lm19.config import find_lamp
        lamp = find_lamp(lamps, "PCC84")
        assert lamp.heated_by_current
        device = VirtualDevice(
            VirtualTube("PCC84", SpecimenSpec("L1"), lamps),
            noise=False, settle_scale=FAST_SETTLE_SCALE)
        device.set_raw("Ug1", encode_ug1(lamp.ug1))
        device.set_raw("Ua", int(lamp.ua))
        device.advance(1.0)
        assert device.currents_ma() == (0.0, 0.0)
        device.set_raw("Ih", encode_ih(lamp.ih))
        device.advance(1.0)
        ia, _ = device.currents_ma()
        assert 0.6 * lamp.ia < ia < 1.4 * lamp.ia
        device.set_faults(FaultInjection(heater_sag=0.8))
        device.advance(1.0)
        assert 0.0 < device.currents_ma()[0] < ia


# What the data sheets print of a heater: volts and amperes together.
HEATERS = [("EL84", 6.3, 0.76), ("ECC83", 12.6, 0.15), ("6N2P", 6.3, 0.34),
           ("EL34", 6.3, 1.5), ("300B", 5.0, 1.2),
           ("PCC84", 7.0, 0.3), ("PCL86P", 13.3, 0.3)]


class TestTheHeaterOfATube:
    """The instrument is told the voltage of a heater or its current; the
    other is what the tube makes of it."""

    @pytest.mark.parametrize("name, volts, amperes", HEATERS)
    def test_its_two_figures_go_together(self, lamps, name, volts, amperes):
        tube = VirtualTube(name, SpecimenSpec("L1"), lamps)
        assert tube.heater_current(volts) == pytest.approx(amperes)
        assert tube.heater_voltage(amperes) == pytest.approx(volts)

    def test_a_cooler_filament_has_less_resistance(self, lamps):
        tube = VirtualTube(PENTODE, SpecimenSpec("L1"), lamps)
        at_half = tube.heater_current(6.3 / 2)
        assert 0.6 * 0.76 < at_half < 0.75 * 0.76
        assert tube.heater_voltage(at_half) == pytest.approx(6.3 / 2)
        assert tube.heater_current(0.0) == tube.heater_voltage(0.0) == 0.0

    def test_a_current_no_sheet_prints_is_said_to_be_taken(self, lamps, caplog):
        with caplog.at_level(logging.WARNING):
            VirtualTube(PENTODE, SpecimenSpec("L1"), lamps)
            assert "heater" not in caplog.text
            VirtualTube("KT120", SpecimenSpec("L1"), lamps)
        assert "heater of KT120" in caplog.text


class TestOneSupplyHeatsTheTube:
    """The instrument heats with one supply and has two setpoints for it, a
    voltage and a current. With both set its loops undo each other and the
    heater stays where it stood: a tube of a series string at the 12.6 V of
    the tube before it.

    A step of the supply is some 0.06 V, and a current is held as soon as it
    reads right: coming from above, the voltage behind it stands higher."""

    STEP_V = 0.11
    BEHIND_A_CURRENT_V = 0.45

    @staticmethod
    def _device(name: Optional[str], lamps) -> VirtualDevice:
        tube = VirtualTube(name, SpecimenSpec("L1"), lamps) if name else None
        return VirtualDevice(tube, noise=False,
                             settle_scale=FAST_SETTLE_SCALE)

    @staticmethod
    def _heat(device: VirtualDevice, uh: Optional[float] = None,
              ih: Optional[float] = None) -> Tuple[float, float]:
        """Set what is given, wait, and read the volts and the amperes."""
        for channel, value in ((CHANNEL_UH, uh), (CHANNEL_IH, ih)):
            if value is not None:
                device.set_raw(channel, {"Uh": encode_uh, "Ih": encode_ih}[channel](value))
        device.advance(1.0)
        told = device.state().reported
        return told[CHANNEL_UH], told[CHANNEL_IH]

    @pytest.mark.parametrize("name, volts, amperes", HEATERS)
    def test_the_other_figure_is_that_of_the_tube(self, lamps, name, volts, amperes):
        by_voltage = self._heat(self._device(name, lamps), uh=volts)
        by_current = self._heat(self._device(name, lamps), ih=amperes)
        for read in (by_voltage, by_current):
            assert read == pytest.approx((volts, amperes), abs=0.1)
        assert by_voltage[1] == pytest.approx(amperes, abs=0.011)

    @pytest.mark.parametrize("first, second", [
        ({"uh": 12.6}, {"ih": 0.3}), ({"ih": 0.3}, {"uh": 6.3})])
    def test_with_both_set_it_stays_where_it_stood(self, lamps, first, second):
        device = self._device("PCC84", lamps)
        stood = self._heat(device, **first)
        assert self._heat(device, **second) == pytest.approx(stood, abs=self.STEP_V)

    def test_the_channel_that_is_left_takes_it_over(self, lamps):
        device = self._device("PCC84", lamps)
        assert self._heat(device, uh=12.6)[0] == pytest.approx(12.6)
        volts, amperes = self._heat(device, uh=0.0, ih=0.3)
        assert amperes == pytest.approx(0.3)
        assert volts == pytest.approx(7.0, abs=self.BEHIND_A_CURRENT_V)
        assert self._heat(device, uh=6.3, ih=0.0)[0] == pytest.approx(6.3)
        assert self._heat(device, uh=0.0) == (0.0, 0.0)

    def test_a_current_it_cannot_drive_runs_the_supply_out(self, lamps):
        """0.3 A left on by a series string, through the 0.15 A of an ECC83."""
        device = self._device("ECC83", lamps)
        volts, amperes = self._heat(device, ih=0.3)
        assert volts == pytest.approx(HEATER_REACH_V) == 15.0
        assert 0.15 < amperes < 0.2
        assert self._heat(device) == (volts, amperes)       # and there it stays

    def test_without_a_tube_the_meter_of_the_wizard_stands_there(self, lamps):
        """Its heater pages: a voltmeter, then an ammeter behind a load."""
        for device in (self._device(None, lamps),
                       VirtualDevice(VirtualResistor(OHMS, WATTS), noise=False,
                                     settle_scale=FAST_SETTLE_SCALE)):
            assert self._heat(device, uh=6.3) == pytest.approx((6.3, 0.0))
            volts, amperes = self._heat(device, uh=0.0, ih=0.3)
            assert amperes == pytest.approx(0.3)
            assert volts == pytest.approx(0.3 * sim.AMMETER_LOAD_OHM, abs=0.1)

    def test_a_broken_heater_has_its_voltage_and_no_current(self, lamps):
        device = self._device("EL84", lamps)
        device.set_faults(FaultInjection(heater_open=True))
        assert self._heat(device, uh=6.3) == pytest.approx((6.3, 0.0))
        for name, raw in (("Ug1", 730), ("Ua", 250), ("Ug2", 250)):
            device.set_raw(name, raw)
        device.advance(1.0)
        assert device.currents_ma() == (0.0, 0.0)

    def test_nor_does_a_current_flow_that_is_asked_of_it(self, lamps):
        """The supply does not run away with nothing to measure: half a volt."""
        device = self._device("PCC84", lamps)
        device.set_faults(FaultInjection(heater_open=True))
        volts, amperes = self._heat(device, ih=0.3)
        assert amperes == 0.0 and volts < 0.6


class TestSpecimenResolution:
    def test_a_preset_name_gives_the_preset(self):
        for preset in standard_specimens():
            assert resolve_specimen(preset.specimen_id) == preset

    def test_an_unknown_name_becomes_a_nominal_specimen_of_that_identity(self):
        """How a population of plain tubes is built: only the identity differs."""
        spec = resolve_specimen("EL84-017")
        assert spec.specimen_id == "EL84-017"
        assert spec.gm_scale == 1.0
        assert spec.emission_wear == 0.0
        assert spec.anode_balance == 1.0

    def test_a_specification_passes_through(self):
        spec = SpecimenSpec("hand-made", gm_scale=0.9, emission_wear=0.3)
        assert resolve_specimen(spec) is spec

    def test_an_empty_identity_is_refused(self):
        """The identity is stored with every measurement; blank is not one."""
        with pytest.raises(ValueError):
            SpecimenSpec("")
