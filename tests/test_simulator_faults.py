"""The application's bad-day machinery, walked on purpose.

Comm retries, a reopened port, the one snapshot retry, a heater that has
gone, an outlier re-read, a protection register only a power cycle clears —
all of it exists for failures that never happen in a test with a healthy
port. These scenarios make them happen, through the real serial class.

The budget of a fault is the point of several pins: the application retries
a snapshot exactly once, so one spoiled checksum must be recovered from and
two must not. A fault without a budget could not tell those apart.
"""
from __future__ import annotations

import time

import pytest
from serial import SerialException

from lm19.calibration import CalibrationData
from lm19.constants import SIMULATED_PORT
from lm19.protocol import ERR_OVERIA, ERR_OVERTE, LM19Serial
from lm19.scan import runner
from lm19.scan.exceptions import HeaterNotHeldError
from lm19.scan.protection import _check_heater
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.protocol import encode_ih, encode_ug1, encode_uh
from lm19.simulator.device import DeviceLimits
from lm19.simulator.faults import (
    COMM_FAULT_CRC,
    COMM_FAULT_NONE,
    COMM_FAULT_PORT_ERROR,
    COMM_FAULT_SILENCE,
    COMM_FAULT_TRUNCATE,
    UNTIL_CLEARED,
    FaultInjection,
)
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase
from lm19.simulator.tube import SPECIMEN_NOMINAL
from lm19.scan.events import (
    ASKS_ABOUT_THE_LINK,
    COMM_ABORT,
    COMM_RETRY,
    SCAN_EVENT_SUMMARY,
    COUNT_READ_AGAIN,
)

PENTODE = "EL84"

# The instrument only moves while the application waits, which is what the
# timebase makes free. A scenario that writes a setpoint and reads it back
# at once would be reading an instrument still at zero — so these pins wait
# the way the application does.
_OP_SETTLE_S = 0.5


def _settle():
    time.sleep(_OP_SETTLE_S)


@pytest.fixture
def tester():
    """A simulated instrument on a timebase that costs no wall time.

    The faults here make the application wait out its own timeouts, which
    is a real second each on the wall clock and none at all here.
    """
    own = SimulatorSession()
    # The instrument arrives quickly here: these scenarios are about what
    # the application does with a failure, not about its settle arithmetic.
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        def connect(faults=None, limits=None, tube_type=PENTODE,
                    specimen=SPECIMEN_NOMINAL, noise=False):
            own.set_noise(noise)
            if faults is not None:
                own.set_faults(faults)
            own.set_limits(limits)
            own.insert(tube_type, specimen)
            link = LM19Serial(SIMULATED_PORT)
            link.ser = own.open_port()
            return link

        connect.session = own
        yield connect


def _settings(**kwargs):
    base = dict(
        ua=ScanRange(start=150.0, stop=200.0, step=50.0),
        ug1=ScanRange(start=-8.0, stop=-8.0, step=1.0),
        ug2=ScanRange(start=250.0, stop=250.0, step=1.0),
        uh=6.3, ih=0.76, calibration=CalibrationData(), is_triode=False,
    )
    base.update(kwargs)
    return ScanSettings(**base)


@pytest.mark.parametrize("fault", [COMM_FAULT_CRC, COMM_FAULT_SILENCE, COMM_FAULT_TRUNCATE],
                         ids=["a spoiled checksum", "no answer", "a lost terminator"])
class TestAReplyThatIsNone:
    """The application asks for a snapshot again, once."""

    def test_one_is_recovered_from(self, tester, fault):
        """One fault fits in the retry and is spent by it."""
        link = tester(FaultInjection(comm_fault=fault, comm_remaining=1))
        assert link.get_snapshot() is not None
        assert tester.session.faults.comm_fault == COMM_FAULT_NONE
        assert link.get_snapshot() is not None

    def test_a_second_is_not(self, tester, fault):
        """The discriminating half: the retry is one, not unlimited, and what
        came is no value."""
        link = tester(FaultInjection(comm_fault=fault, comm_remaining=2))
        with pytest.raises(ValueError):
            link.get_snapshot()


class TestAFailingPort:
    def test_the_port_raises_the_way_a_pulled_cable_does(self, tester):
        link = tester(FaultInjection(comm_fault=COMM_FAULT_PORT_ERROR,
                                     comm_remaining=1))
        with pytest.raises(SerialException):
            link.get_snapshot()

    def test_and_then_recovers(self, tester):
        link = tester(FaultInjection(comm_fault=COMM_FAULT_PORT_ERROR,
                                     comm_remaining=1))
        with pytest.raises(SerialException):
            link.get_snapshot()
        assert link.get_snapshot() is not None

    def test_a_write_alone_fails(self, tester):
        """Both halves of the port are guarded: a command never read back
        still has to raise, or a setpoint would be silently lost."""
        link = tester(FaultInjection(comm_fault=COMM_FAULT_PORT_ERROR,
                                     comm_remaining=1))
        with pytest.raises(SerialException):
            link.set_param("Ua", 250)

    def test_a_scan_surfaces_it_instead_of_inventing_points(self, tester):
        """Failure visibility: a broken link must not produce a happy scan.
        A port dead from the start fails the first command of the run, and
        its error comes out as it is, with nobody asked to try again."""
        link = tester(FaultInjection(comm_fault=COMM_FAULT_PORT_ERROR,
                                     comm_remaining=UNTIL_CLEARED))
        asked = []
        with pytest.raises(SerialException):
            run_scan(link, _settings(),
                     on_comm_error=lambda question: (
                         asked.append(question), COMM_RETRY)[1])
        assert asked == []


_PULLED = "the cable was pulled"


class TestALinkThatBreaksUnderAReading:
    """A pulled cable under a reading is not tried again behind the user's
    back: the scan takes the tube off, asks at once and does what it is told
    -- go on with the next curve on the port opened anew, or give up. A
    spoiled reply is read again without a question. The independent screen
    runs its curve from the top: the first reading is that of 200 V."""

    def _scan(self, tester, monkeypatch, answer, error):
        link, self.said = tester(), []
        reopened, asked = [], []
        link.reopen = lambda: reopened.append(True)
        real_read, real_snapshot = runner._read_measurement_point, link.get_snapshot
        readings = {"begun": 0, "inside": False, "broken": False}

        def reading(*args, **kwargs):
            readings["begun"] += 1
            readings["inside"] = True
            try:
                return real_read(*args, **kwargs)
            finally:
                readings["inside"] = False

        def get_snapshot():
            # the first reading of the scan breaks off at its first sample
            if readings["inside"] and readings["begun"] == 1 and not readings["broken"]:
                readings["broken"] = True
                raise error
            return real_snapshot()

        monkeypatch.setattr(runner, "_read_measurement_point", reading)
        link.get_snapshot = get_snapshot

        def on_comm_error(question):
            asked.append((question.about, str(question.failure), question.outputs_off))
            return answer

        points = run_scan(link, _settings(ug1=ScanRange(start=-9.0, stop=-8.0, step=1.0)),
                          on_comm_error=on_comm_error, progress=self.said.append)
        return [(round(point["ug1"]), round(point["ua"], -1)) for point in points], asked, reopened

    # the curves of the run, each from the top
    FIRST, SECOND = [(-9, 200), (-9, 150)], [(-8, 200), (-8, 150)]
    # (only the readings broke off: the tester itself has confirmed the rest)
    ASKED = (ASKS_ABOUT_THE_LINK, _PULLED, True)

    def test_go_on_opens_the_port_anew_and_takes_the_next_curve(
            self, tester, monkeypatch):
        places, asked, reopened = self._scan(
            tester, monkeypatch, COMM_RETRY, SerialException(_PULLED))
        assert asked == [self.ASKED] and reopened == [True]
        assert sorted(places) == sorted(self.SECOND)

    def test_ended_there_it_says_what_the_port_said(self, tester, monkeypatch):
        places, asked, reopened = self._scan(
            tester, monkeypatch, COMM_ABORT, SerialException(_PULLED))
        assert asked == [self.ASKED] and places == [] and reopened == []
        assert _PULLED in str(self.said[-1]["ended_by"])

    def test_a_spoiled_reply_is_read_again_without_a_question(
            self, tester, monkeypatch):
        places, asked, reopened = self._scan(
            tester, monkeypatch, COMM_ABORT, ValueError("checksum does not match"))
        assert asked == [] and reopened == []
        assert sorted(places) == sorted(self.FIRST + self.SECOND)


class TestALinkThatBreaksUnderASetpoint:

    def test_go_on_opens_the_port_anew_for_the_next_curve(self, tester):
        link = tester()
        reopened, asked = [], []
        link.reopen = lambda: reopened.append(True)
        real = link.set_param
        broken = []

        def set_param(name, value, *args, **kwargs):
            # the first voltage commanded to the anode is lost on the line
            if name == "Ua" and value and not broken:
                broken.append((name, value))
                raise SerialException(_PULLED)
            return real(name, value, *args, **kwargs)

        link.set_param = set_param
        points = run_scan(link, _settings(ug1=ScanRange(start=-9.0, stop=-8.0, step=1.0)),
                          on_comm_error=lambda question: (asked.append(question), COMM_RETRY)[1])
        question, = asked
        assert question.about == ASKS_ABOUT_THE_LINK and reopened == [True]
        # (it was the anode of the screen level, on the way to the first curve:
        # none was cut)
        assert sorted({(round(point["ug1"]), round(point["ua"], -1)) for point in points}) == [
            (-9, 150), (-9, 200), (-8, 150), (-8, 200)]


class TestALostHeater:
    def test_the_check_fires_on_a_dead_heater(self, tester):
        link = tester(FaultInjection(heater_sag=0.0))
        settings = _settings()
        for name, raw in (("Uh", encode_uh(settings.uh)),
                          ("Ih", encode_ih(settings.ih))):
            link.set_param(name, raw)
        snapshot = link.get_snapshot()
        from lm19.protocol import decode_snapshot

        point = decode_snapshot(snapshot)
        with pytest.raises(HeaterNotHeldError):
            _check_heater(point, settings)

    def test_a_scan_does_not_begin_on_it(self, tester):
        """... and says so (one that goes on the way ends the scan with what it
        has: ``test_a_run_ends_with_its_heater.py``)."""
        link = tester(FaultInjection(heater_sag=0.0))
        with pytest.raises(HeaterNotHeldError) as ended:
            run_scan(link, _settings())
        assert ended.value.reads == 0.0

    def test_a_healthy_heater_does_not_fire(self, tester):
        """The discriminating half: the sag has to be what trips it."""
        link = tester(FaultInjection(heater_sag=1.0))
        summary = {}
        points = run_scan(link, _settings(),
                          progress=lambda event: summary.update(event)
                          if event.get("event") == SCAN_EVENT_SUMMARY else None)
        assert points
        assert summary["ended_by"] is None, summary

    def test_a_cold_cathode_passes_no_current(self, tester):
        """A heater that has gone is physical, not just a reading."""
        link = tester(FaultInjection(heater_sag=0.0))
        link.set_param("Uh", encode_uh(6.3))
        link.set_param("Ug1", encode_ug1(-8.0))
        link.set_param("Ug2", 250)
        link.set_param("Ua", 200)
        _settle()
        from lm19.protocol import decode_snapshot

        point = decode_snapshot(link.get_snapshot())
        # With a healthy heater this operating point passes current; the
        # pin is only about the heater being gone.
        assert point["ia"] == 0.0


class TestOutlierRereads:
    def test_an_outlier_is_counted_and_re_read(self, tester):
        """The counter has a consumer: the scan summary's warning lines."""
        link = tester(FaultInjection(ia_outlier_period=3,
                                     ia_outlier_factor=5.0))
        summary = {}
        points = run_scan(link, _settings(ia_samples=3),
                          progress=lambda event: summary.update(event)
                          if event.get("event") == SCAN_EVENT_SUMMARY else None)
        assert points
        assert summary.get(COUNT_READ_AGAIN, 0) > 0, summary

    def test_without_outliers_the_counter_stays_at_zero(self, tester):
        """The discriminating half, and proof the counter is not always on."""
        link = tester(FaultInjection())
        summary = {}
        run_scan(link, _settings(ia_samples=3),
                 progress=lambda event: summary.update(event)
                 if event.get("event") == SCAN_EVENT_SUMMARY else None)
        assert summary.get(COUNT_READ_AGAIN, 0) == 0, summary


class TestTheErrorRegister:
    def test_any_flag_can_be_raised(self, tester):
        link = tester()
        tester.session.raise_error(ERR_OVERIA)
        from lm19.protocol import decode_snapshot

        assert decode_snapshot(link.get_snapshot())["er"] & ERR_OVERIA

    def test_a_raised_flag_zeroes_the_high_voltage(self, tester):
        """An overheat takes nothing off with itself: the shut-down does."""
        link = tester()
        link.set_param("Ua", 250)
        tester.session.raise_error(ERR_OVERTE)
        assert link.get_param("Ua") == 250
        _settle()
        assert link.get_param("Ua") == 0

    def test_an_unknown_flag_is_a_programming_error(self, tester):
        tester(None)
        with pytest.raises(ValueError):
            tester.session.device.raise_error(0x80)


class TestTripLevels:
    def test_a_lowered_limit_trips_where_the_configured_one_does_not(self, tester):
        """One click instead of hunting for a tube that exceeds 40 mA."""
        link = tester(limits=DeviceLimits(ia_max_ma=1.0, ig2_max_ma=1.0,
                                          ih_max_a=2.5))
        from lm19.protocol import decode_snapshot

        # Bias first, then the high voltage — the order the instrument is
        # driven in. An open grid at 250 V on the screen is an overcurrent
        # on any limits, configured ones included.
        link.set_param("Uh", encode_uh(6.3))
        link.set_param("Ug1", encode_ug1(-8.0))
        link.set_param("Ug2", 250)
        link.set_param("Ua", 250)
        _settle()
        assert decode_snapshot(link.get_snapshot())["er"] != 0

    def test_the_configured_limits_leave_the_tube_alone(self, tester):
        """The discriminating half: the trip comes from the override."""
        link = tester(limits=None)
        from lm19.protocol import decode_snapshot

        # Bias first, then the high voltage — the order the instrument is
        # driven in. An open grid at 250 V on the screen is an overcurrent
        # on any limits, configured ones included.
        link.set_param("Uh", encode_uh(6.3))
        link.set_param("Ug1", encode_ug1(-8.0))
        link.set_param("Ug2", 250)
        link.set_param("Ua", 250)
        _settle()
        assert decode_snapshot(link.get_snapshot())["er"] == 0

    def test_the_level_in_force_is_the_override(self, tester):
        tester(limits=DeviceLimits(ia_max_ma=7.5, ig2_max_ma=3.0, ih_max_a=1.0))
        assert tester.session.limits.ia_max_ma == 7.5
        tester.session.set_limits(None)
        # Back to the configured instrument, whatever the configuration says.
        assert tester.session.limits.ia_max_ma != 7.5


class TestArmingAFaultOnARunningInstrument:
    """What the panel actually does: arm a fault while a scan is going.

    Setting a fault before the port is opened proves only that the
    instrument picks it up when built. The panel changes it on a live one,
    and that is a different call site.
    """

    def test_a_fault_armed_after_the_port_is_open_takes_effect(self, tester):
        link = tester()                       # healthy to begin with
        assert link.get_snapshot() is not None

        tester.session.set_faults(
            FaultInjection(comm_fault=COMM_FAULT_CRC,
                           comm_remaining=UNTIL_CLEARED))
        with pytest.raises(ValueError):
            link.get_snapshot()

    def test_a_heater_fault_armed_mid_run_reaches_the_tube(self, tester):
        link = tester()
        link.set_param("Uh", encode_uh(6.3))
        link.set_param("Ug1", encode_ug1(-8.0))
        link.set_param("Ug2", 250)
        link.set_param("Ua", 250)
        _settle()
        from lm19.protocol import decode_snapshot

        assert decode_snapshot(link.get_snapshot())["ia"] > 0.0
        tester.session.set_faults(FaultInjection(heater_sag=0.0))
        _settle()
        after = decode_snapshot(link.get_snapshot())
        assert after["uh"] == pytest.approx(0.0, abs=0.05)
        assert after["ia"] == 0.0

    def test_disarming_it_restores_the_instrument(self, tester):
        link = tester(FaultInjection(comm_fault=COMM_FAULT_CRC,
                                     comm_remaining=UNTIL_CLEARED))
        with pytest.raises(ValueError):
            link.get_snapshot()
        tester.session.set_faults(FaultInjection())
        assert link.get_snapshot() is not None


class TestTheWireLog:
    def test_both_directions_are_recorded(self, tester):
        link = tester()
        link.set_param("Ua", 250)
        link.get_param("Ua")
        log = tester.session.wire_log()
        assert any(line.startswith("> !Ua=250;") for line in log), log
        assert any(line.startswith("> ?Ua;") for line in log), log
        assert any(line.startswith("< Ua=250;") for line in log), log

    def test_a_fault_explains_itself_in_the_log(self, tester):
        link = tester(FaultInjection(comm_fault=COMM_FAULT_CRC,
                                     comm_remaining=1))
        link.get_snapshot()
        assert any(line.startswith("! fault") for line in
                   tester.session.wire_log()), tester.session.wire_log()

    def test_it_can_be_emptied(self, tester):
        link = tester()
        link.get_param("Ua")
        tester.session.clear_wire_log()
        assert tester.session.wire_log() == []


class TestTheInstrumentOutlivesThePort:
    def test_a_reconnect_keeps_the_socket_and_the_error_register(self, tester):
        """Rebuilding the instrument on reconnect would undo a trip."""
        link = tester()
        tester.session.raise_error(ERR_OVERTE)
        label = tester.session.socket_label
        link.ser.close()

        again = tester.session.open_port()
        assert again is not tester.session.device  # a new port, not a new device
        assert tester.session.socket_label == label
        assert tester.session.device.err & ERR_OVERTE

    def test_only_a_restart_clears_it(self, tester):
        tester()
        tester.session.raise_error(ERR_OVERTE)
        tester.session.restart_device()
        assert tester.session.device.err == 0
