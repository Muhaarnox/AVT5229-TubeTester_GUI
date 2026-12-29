"""Pins for the wire-level front end and for the application's own wiring.

The simulator is only worth running if it answers like the instrument: the
same double-send rule, the same snapshot with a valid checksum, the same
silence on an unknown name, and a protection trip that can be cleared only
by a power cycle. The last two classes pin the application side — that the
simulated port name reaches the simulator and that a real one does not.
"""
from __future__ import annotations

import pytest

from lm19.config import load_lamps
from lm19.constants import IA_RANGES, SIMULATED_PORT
from lm19.protocol import (
    ERR_OVERIA,
    LM19Serial,
    decode_snapshot,
    parse_snapshot,
)
from lm19.simulator.device import ReadError, VirtualDevice
from lm19.simulator.protocol_sim import VirtualClock, VirtualTesterPort
from lm19.simulator.session import SimulatorSession, session
from lm19.simulator.tube import SPECIMEN_NOMINAL, SPECIMEN_WORN, VirtualTube, resolve_specimen
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from tests._sim_rig import GRID_OFF_V


@pytest.fixture
def port():
    # The profile an automated run uses: simulated time per operation and a
    # setpoint that has arrived by the time the test reads it.
    device = VirtualDevice(VirtualTube("EL84", resolve_specimen(SPECIMEN_NOMINAL), load_lamps()),
                           noise=False, settle_scale=FAST_SETTLE_SCALE)
    return VirtualTesterPort(device, clock=VirtualClock(), line_scale=FAST_SETTLE_SCALE)


def _talk(port, text, size=256):
    port.write(text.encode("ascii"))
    return port.read(size).decode("ascii")


def _set(port, name, raw):
    """Send a setpoint the way the application does — the pair back to back."""
    command = f"!{name}={raw};".encode("ascii")
    port.write(command)
    port.write(command)


class TestTheDoubleSendRule:
    def test_a_single_command_does_not_move_the_hardware(self, port):
        port.write(b"!Ua=250;")
        assert _talk(port, "?Ua;") == "Ua=0;"

    def test_the_pair_applies(self, port):
        _set(port, "Ua", 250)
        assert _talk(port, "?Ua;") == "Ua=250;"

    @pytest.mark.parametrize("between", ["?Ua;", "!Zz=5;", "?Zz;"])
    def test_neither_a_question_nor_an_unknown_name_breaks_the_pair(self, port, between):
        """The firmware remembers the last setpoint that was one."""
        port.write(b"!Ua=250;")
        _talk(port, between)
        port.write(b"!Ua=250;")
        assert _talk(port, "?Ua;") == "Ua=250;"

    def test_a_third_copy_is_applied_as_well(self, port):
        """It remembers it after it was applied, too: one copy is enough to
        set again what was set last."""
        _set(port, "Ua", 250)
        port_device = port._device
        port_device.set_raw("Ua", 0)
        port.write(b"!Ua=250;")
        assert _talk(port, "?Ua;") == "Ua=250;"

    def test_it_remembers_what_it_took_and_not_what_it_was_sent(self, port):
        """More than it can was taken for the most: one more copy of that is
        not the setpoint it remembers."""
        _set(port, "Ua", 400)
        port._device.set_raw("Ua", 0)
        port.write(b"!Ua=400;")
        assert _talk(port, "?Ua;") == "Ua=0;"

    @pytest.mark.parametrize("name, sent, taken", [
        ("Ua", 301, 300), ("Ug2", 999, 300), ("Uh", 151, 150), ("Ih", 260, 250), ("An", 3, 2),
        ("An", 0, 1)])
    def test_more_than_it_can_is_taken_for_the_most(self, port, name, sent, taken):
        _set(port, name, sent)
        assert _talk(port, f"?{name};") == f"{name}={taken};"

    def test_a_different_value_between_the_two_breaks_the_pair(self, port):
        port.write(b"!Ua=250;")
        port.write(b"!Ua=200;")
        assert _talk(port, "?Ua;") == "Ua=0;"


class TestTheParser:
    def test_an_interrupted_command_is_not_finished_by_the_next(self, port):
        port.write(b"!Ug2=2")              # cut short, no terminator
        _set(port, "Ua", 150)              # a new command starts here
        assert _talk(port, "?Ug2;") == "Ug2=0;"
        assert _talk(port, "?Ua;") == "Ua=150;"

    def test_an_unknown_name_answers_nothing(self, port):
        assert _talk(port, "?Zz;") == ""

    def test_the_range_reply_is_a_valid_code(self, port):
        reply = _talk(port, "?Rg;")
        assert reply.startswith("Rg=") and reply.endswith(";")
        assert int(reply[3:-1]) in IA_RANGES


class TestTheSnapshot:
    def test_the_application_parses_it(self, port):
        for name, raw in (("Ua", 250), ("Ug2", 250), ("Uh", 63), ("Ug1", 730)):
            _set(port, name, raw)
        raw_text = _talk(port, "?:Ms;")
        snap = parse_snapshot(raw_text)        # raises on a bad checksum
        values = decode_snapshot(snap)
        assert values["ua"] == pytest.approx(250.0, abs=2.0)
        assert values["ug1"] == pytest.approx(-7.3, abs=0.2)
        assert snap.ia_range in IA_RANGES

    def test_a_corrupted_checksum_is_rejected(self, port):
        """One bit of the sum and nothing else: the reply has its shape, and
        every value in it is right."""
        values, checksum = _talk(port, "?:Ms;").rstrip(";").split("*")
        with pytest.raises(ValueError, match="CRC mismatch"):
            parse_snapshot(f"{values}*{int(checksum, 16) ^ 0x01:02X};")

    def test_the_snapshot_needs_the_measured_marker(self, port):
        # ``?Ms;`` without the colon is not the snapshot query.
        assert "Ms=" not in _talk(port, "?Ms;")


class TestProtection:
    def _device_at_its_limit(self):
        device = VirtualDevice(None, noise=False)
        return device

    def test_a_trip_zeroes_the_anode_and_screen_setpoints(self):
        from lm19.simulator.device import DeviceLimits
        from lm19.simulator.tube import SpecimenSpec, VirtualTube

        # A limit low enough that the operating point trips it at once.
        limits = DeviceLimits(ia_max_ma=1.0, ig2_max_ma=1.0, ih_max_a=2.5)
        tube = VirtualTube("EL84", SpecimenSpec(SPECIMEN_NOMINAL))
        device = VirtualDevice(tube, limits=limits, noise=False, settle_scale=FAST_SETTLE_SCALE)
        # the grid is opened on purpose: at rest it holds the tube cut off
        for name, raw in (("Ug1", 0), ("Ua", 250), ("Ug2", 250), ("Uh", 63)):
            device.set_raw(name, raw)
        device.advance(1.0)

        assert device.err & ERR_OVERIA
        assert device.setpoint_raw("Ua") == 0
        assert device.setpoint_raw("Ug2") == 0

    def test_a_rested_instrument_holds_the_tube_cut_off(self):
        """The firmware starts with its grid at the most negative bias:
        raising the anode and the screen of a tube just put in the
        socket draws no current — nothing trips, whatever the limits."""
        from lm19.protocol import decode_ug1
        from lm19.simulator.device import REST_UG1_V, DeviceLimits
        from lm19.simulator.tube import SpecimenSpec, VirtualTube

        limits = DeviceLimits(ia_max_ma=1.0, ig2_max_ma=1.0, ih_max_a=2.5)
        tube = VirtualTube("EL84", SpecimenSpec(SPECIMEN_NOMINAL))
        device = VirtualDevice(None, limits=limits, noise=False,
                               settle_scale=FAST_SETTLE_SCALE)
        def rests() -> bool:
            """The grid stands there, it is not merely on its way."""
            return (decode_ug1(device.setpoint_raw("Ug1")) == pytest.approx(REST_UG1_V, abs=GRID_OFF_V)
                    and device.state().true["Ug1"] == pytest.approx(REST_UG1_V, abs=GRID_OFF_V))

        assert REST_UG1_V == -24.0 and rests()
        device.set_raw("Ug1", 0)
        device.advance(1.0)
        assert device.state().true["Ug1"] == pytest.approx(0.0, abs=GRID_OFF_V)
        device.insert(tube)
        assert rests()
        for name, raw in (("Ua", 250), ("Ug2", 250), ("Uh", 63)):
            device.set_raw(name, raw)
        device.advance(1.0)
        assert device.err == 0
        assert device.setpoint_raw("Ua") == 250

        device.set_raw("Ug1", 0)
        device.restart()
        assert rests()


class TestTheSocket:
    def test_an_empty_socket_draws_nothing(self):
        device = VirtualDevice(None, noise=False, settle_scale=FAST_SETTLE_SCALE)
        for name, raw in (("Ua", 250), ("Uh", 63)):
            device.set_raw(name, raw)
        device.advance(1.0)
        assert device.currents_ma() == (0.0, 0.0)

    def test_changing_the_tube_changes_the_reading(self):
        own = SimulatorSession()
        own.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
        own.insert("EL84", SPECIMEN_NOMINAL)
        port = own.open_port()

        def read_ia():
            for name, raw in (("Ua", 250), ("Ug2", 250), ("Uh", 63), ("Ug1", 730)):
                _set(port, name, raw)
            return decode_snapshot(parse_snapshot(_talk(port, "?:Ms;")))["ia"]

        fresh = read_ia()
        own.insert("EL84", SPECIMEN_WORN)
        worn_at_nominal = read_ia()
        own.insert(None)
        empty = read_ia()

        assert fresh > 0.0
        assert worn_at_nominal > 0.0
        assert empty == 0.0
        # The socket is the same port throughout: no reconnect was needed.
        assert own.open_port() is port


class TestTheApplicationOpensTheSimulatedPort:
    def test_the_simulated_name_reaches_the_simulator(self, monkeypatch):
        opened = []
        monkeypatch.setattr("serial.Serial",
                            lambda **kw: opened.append(kw) or object())
        session.reset()
        session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
        session.insert("EL84", SPECIMEN_NOMINAL)

        link = LM19Serial(SIMULATED_PORT)
        link.open()
        try:
            assert isinstance(link.ser, VirtualTesterPort)
            assert not opened, "a serial port must not be opened for the simulator"
        finally:
            link.close()
            session.reset()

    def test_a_real_name_still_goes_to_pyserial(self, monkeypatch):
        """The discriminating half: the branch must not swallow real ports."""
        opened = []

        class _FakeSerial:
            is_open = True

            def __init__(self, **kwargs):
                opened.append(kwargs)

            def close(self):
                self.is_open = False

        monkeypatch.setattr("serial.Serial", _FakeSerial)
        link = LM19Serial("COM7")
        link.open()
        try:
            assert not isinstance(link.ser, VirtualTesterPort)
            assert opened and opened[0]["port"] == "COM7"
        finally:
            link.close()


class TestTimingProfiles:
    def test_a_virtual_clock_does_not_wait_for_the_wall_clock(self):
        device = VirtualDevice(None, noise=False)
        clock = VirtualClock(step_s=0.5)
        port = VirtualTesterPort(device, clock=clock)
        port.write(b"?Rg;")
        port.read(16)
        # Simulated time moved without a single real second being spent.
        assert device.time_s > 0.4

    def test_the_read_error_spoils_the_reading(self):
        # Keyed by the slot the wizard calibrates, not by the channel the
        # protocol names: the panel's table and the wizard's coefficients
        # have to be talking about the same thing.
        error = ReadError(gain={"ua": 1.1}, offset={"ua": 0.0})
        device = VirtualDevice(None, read_error=error, noise=False,
                               settle_scale=FAST_SETTLE_SCALE)
        device.set_raw("Ua", 220)
        device.advance(1.0)
        # The wizard exists to discover exactly this discrepancy.
        assert device.measured_raw("Ua") == pytest.approx(200, abs=1)

    def test_a_channel_name_is_not_a_calibration_slot(self):
        """The discriminating half: spelling it as the channel does nothing."""
        error = ReadError(gain={"Ua": 1.1}, offset={"Ua": -20.0})
        device = VirtualDevice(None, read_error=error, noise=False,
                               settle_scale=FAST_SETTLE_SCALE)
        device.set_raw("Ua", 220)
        device.advance(1.0)
        assert device.measured_raw("Ua") == pytest.approx(220, abs=1)
