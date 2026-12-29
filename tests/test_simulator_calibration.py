"""The calibration wizard, driven against a deliberately miscalibrated
instrument.

This is the one scenario that can check the wizard without a bench, and the
claim is exact: whatever gain and offset are injected into the simulated
measuring path, the wizard must come back with those same numbers. The
device reports ``(true - offset) / gain``, the application corrects with
``raw * gain + offset``, so a wizard that recovers the injection restores
the truth — and one that does not would quietly bake the error in.

The current pages need a resistor in the socket, not a tube: that is what
the procedure says, and a non-linear load would make the reference current
the wizard computes from Ohm's law a fiction. The pages are driven the way
a user drives them, which is also how ``tools/cal_wizard_bench.py`` drives
them against the real instrument.

Everything a test needs is read out of a page before the wizard is closed:
closing it destroys the pages, and reading one afterwards reaches a deleted
C++ object.
"""
from __future__ import annotations

import time

import pytest

from lm19.calibration import (
    CAL_RESISTOR_ONE_FOR_ALL_OHM,
    CAL_RESISTOR_ONE_FOR_ALL_W,
    CalibrationData,
    CHANNEL_IA_HIGH,
)
from lm19.constants import SIMULATED_PORT
from lm19.protocol import (
    LM19Serial,
    decode_ih,
    decode_ug1,
    decode_uh,
    encode_ih,
    encode_ug1,
    encode_uh,
)
from lm19.simulator.device import ReadError
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase
from tests._sim_rig import GRID_OFF_V

pytest.importorskip("PySide6")

SAMPLES = 3
SAMPLE_INTERVAL_MS = 1

# Errors a real instrument could plausibly have, and both signs of offset.
INJECTED_GAIN = 1.06
INJECTED_OFFSET_V = -2.5
INJECTED_IA_GAIN = 1.04
INJECTED_IA_OFFSET_MA = 0.20

# A value as the wire carries it, and back.
_WIRE = {"ua": (round, float), "ug1": (encode_ug1, decode_ug1), "ug2": (round, float),
         "uh": (encode_uh, decode_uh), "ih": (encode_ih, decode_ih)}

RESISTOR_OHM = sum(CAL_RESISTOR_ONE_FOR_ALL_OHM) / 2.0

# Enough for the instrument to be at the page's source voltage before the
# samples are taken; simulated, so it costs nothing.
_PAGE_SETTLE_S = 0.1


@pytest.fixture
def instrument(qapp):
    """A simulated instrument whose measuring path is wrong on purpose.

    On the simulated timebase, because the wizard waits in earnest: its pages
    walk the source voltage up in small steps with a settle between them,
    which is minutes of wall time and no time at all here.
    The instrument still arrives at every step — ``settle_scale`` only says
    it does so quickly, and the settle logic has its own pins elsewhere.
    """
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        def build(error: ReadError, *, resistor: bool = False):
            own.set_read_error(error)
            if resistor:
                own.insert_resistor(RESISTOR_OHM, CAL_RESISTOR_ONE_FOR_ALL_W)
            else:
                own.empty_socket()
            link = LM19Serial(SIMULATED_PORT)
            link.ser = own.open_port()
            return link

        build.session = own
        yield build


def _wizard(link, calibration, channel):
    from app.calibration_wizard import CalibrationWizard

    return CalibrationWizard(link, calibration, channel,
                             cal_samples=SAMPLES,
                             cal_interval_ms=SAMPLE_INTERVAL_MS, write_guard=lambda: True)


def _drive_voltage(link, session, calibration, channel, *, apply=False):
    """Walk the voltage pages, typing what a perfect meter would show."""
    wizard = _wizard(link, calibration, channel)
    pages = [wizard.page(index) for index in wizard.pageIds()]
    low, high, result = pages[1], pages[2], pages[-1]
    try:
        for page in (low, high):
            page.initializePage()
            time.sleep(_PAGE_SETTLE_S)
            page._do_measure()
            page._poll_timer.stop()
            # The operator reads an external meter; here the truth is known.
            page.meter_spin.setValue(
                session.state().true[channel.capitalize()])
            assert page.validatePage(), page.dev_label.text()
        result.initializePage()
        outcome = {
            "ok": result._read_ok,
            "gain": result.read_gain,
            "offset": result.read_offset,
            "label": result.read_label.text(),
        }
        if apply:
            outcome["applied"] = result.validatePage()
        return outcome
    finally:
        wizard.done(0)


def _drive_current(link, session, calibration, channel, *, apply=False):
    """Walk the pages of a current without a seam -- the low range of the
    anode, the screen -- with a resistor in the socket."""
    wizard = _wizard(link, calibration, channel)
    prep, low, high, result = [wizard.page(index) for index in wizard.pageIds()]
    try:
        prep.resistor_spin.setValue(RESISTOR_OHM)
        prep.power_spin.setValue(CAL_RESISTOR_ONE_FOR_ALL_W)
        assert prep.validatePage(), prep.problem_label.text()

        source = "ug2" if channel == "ig2" else "ua"
        for page in (low, high):
            page.initializePage()
            page.ref_voltmeter_radio.setChecked(True)
            time.sleep(_PAGE_SETTLE_S)
            page._do_measure()
            page._poll_timer.stop()
            # A perfect voltmeter across the resistor.
            page.meter_spin.setValue(
                session.state().true[source.capitalize()])
            assert page.validatePage(), page.dev_label.text()

        result.initializePage()
        outcome = {
            "ok": result._ok,
            "gain": result.gain,
            "offset": result.offset,
            "quality": dict(result._quality or {}),
            "label": result.result_label.text(),
        }
        if apply:
            outcome["applied"] = result.validatePage()
        return outcome
    finally:
        wizard.done(0)


class TestAVoltageChannelIsRecovered:
    def test_the_wizard_finds_the_injected_error(self, instrument):
        link = instrument(ReadError(gain={"ua": INJECTED_GAIN},
                                    offset={"ua": INJECTED_OFFSET_V}))
        outcome = _drive_voltage(link, instrument.session, CalibrationData(),
                                 "ua")
        assert outcome["ok"], outcome["label"]
        assert outcome["gain"] == pytest.approx(INJECTED_GAIN, rel=0.02)
        # The protocol carries whole volts, so each of the two points is
        # rounded before the fit ever sees it; that rounding lands on the
        # offset to the tune of a few tenths of a volt and no two-point fit
        # can do better. The quantity that has to be right is the corrected
        # reading, which the next test checks.
        assert outcome["offset"] == pytest.approx(INJECTED_OFFSET_V, abs=1.0)

    def test_the_recovered_fit_restores_the_truth(self, instrument):
        """The point of the whole exercise, in the user's own quantity."""
        link = instrument(ReadError(gain={"ua": INJECTED_GAIN},
                                    offset={"ua": INJECTED_OFFSET_V}))
        calibration = CalibrationData()
        outcome = _drive_voltage(link, instrument.session, calibration, "ua",
                                 apply=True)
        assert outcome["applied"], "the fit was not written"

        link.set_param("Ua", 200)
        time.sleep(0.5)
        # Read through the link, the way the application does: on a
        # simulated timebase the instrument moves when the application
        # waits, and catches up on its next exchange.
        reported = float(link.get_param("Ua", real=True))
        truth = instrument.session.state().true["Ua"]
        corrected = calibration.apply_read("ua", reported)
        assert truth == pytest.approx(200.0, abs=1.0), truth
        # Within the volt the protocol quantizes to.
        assert corrected == pytest.approx(truth, abs=1.5), (
            reported, corrected, truth)

    def test_a_healthy_instrument_calibrates_to_unity(self, instrument):
        """The discriminating half: no error to find, nothing invented."""
        link = instrument(ReadError())
        outcome = _drive_voltage(link, instrument.session, CalibrationData(),
                                 "ua")
        assert outcome["gain"] == pytest.approx(1.0, rel=0.01)
        assert outcome["offset"] == pytest.approx(0.0, abs=0.3)


class TestAnErrorIsInTheUnitsOfItsCorrection:
    """Volts and amperes, whatever the wire counts in, and the bias negative.

    The grid and the heater are regulated by what the tester reads of them:
    their reading is what they were told, and it is the output that is off.
    The anode and the screen stand where they are told and read wrong."""

    REGULATED = {"ug1", "uh", "ih"}

    # told, the offset of the reading, what a step of the wire leaves of it
    VOLTAGES = {"ua": (200.0, -2.5, 1.0), "ug1": (-8.0, 0.3, 0.02), "ug2": (180.0, 2.5, 1.0),
                "uh": (6.3, 0.4, 0.15), "ih": (0.76, 0.05, 0.015)}

    @pytest.mark.parametrize("channel", VOLTAGES)
    def test_the_wizard_finds_it_on_every_output(self, instrument, channel: str) -> None:
        _told, offset, near = self.VOLTAGES[channel]
        link = instrument(ReadError(gain={channel: INJECTED_GAIN}, offset={channel: offset}))
        outcome = _drive_voltage(link, instrument.session, CalibrationData(), channel)
        assert outcome["ok"], outcome["label"]
        assert outcome["gain"] == pytest.approx(INJECTED_GAIN, rel=0.02)
        assert outcome["offset"] == pytest.approx(offset, abs=near)

    @pytest.mark.parametrize("channel", VOLTAGES)
    def test_the_same_figures_in_the_calibration_undo_it(self, instrument, channel: str) -> None:
        told, offset, near = self.VOLTAGES[channel]
        name = channel.capitalize()
        encode, decode = _WIRE[channel]
        link = instrument(ReadError(gain={channel: INJECTED_GAIN}, offset={channel: offset}))
        calibration = CalibrationData()
        calibration.set_channel(channel, "read", INJECTED_GAIN, offset)
        link.set_param(name, encode(told))
        time.sleep(2.0)
        read = decode(link.get_param(name, real=True))
        truth = instrument.session.state().true[name]
        as_told = read if channel in self.REGULATED else truth
        assert as_told == pytest.approx(
            told, abs=GRID_OFF_V if channel == "ug1" else near)
        assert abs(read - truth) > near                 # the reading is off
        assert calibration.apply_read(channel, read) == pytest.approx(truth, abs=near)

    def test_the_grid_does_not_go_past_zero(self, instrument) -> None:
        """Held 0.3 V nearer to it than told, there is nowhere to go from
        0.1 V: it stands at zero and reads as what it was off by."""
        link = instrument(ReadError(offset={"ug1": 0.3}))
        link.set_param("Ug1", 10)
        time.sleep(5.0)
        assert decode_ug1(link.get_param("Ug1", real=True)) == pytest.approx(-0.3, abs=0.04)
        assert instrument.session.state().true["Ug1"] == 0.0


class TestACurrentChannelNeedsAResistor:
    def test_the_low_range_error_is_recovered(self, instrument):
        link = instrument(
            ReadError(gain={"ia_low": INJECTED_IA_GAIN},
                      offset={"ia_low": INJECTED_IA_OFFSET_MA}),
            resistor=True)
        outcome = _drive_current(link, instrument.session, CalibrationData(),
                                 "ia_low")
        assert outcome["ok"], outcome["label"]
        assert outcome["gain"] == pytest.approx(INJECTED_IA_GAIN, rel=0.05)
        assert outcome["offset"] == pytest.approx(INJECTED_IA_OFFSET_MA,
                                                  abs=0.1)

    def test_the_reference_current_comes_from_the_resistor(self, instrument):
        """Ohm's law on a known resistor is the whole reference chain."""
        link = instrument(ReadError(), resistor=True)
        outcome = _drive_current(link, instrument.session, CalibrationData(),
                                 "ia_low")
        assert outcome["quality"].get("load_resistor_ohm") == pytest.approx(
            RESISTOR_OHM, rel=1e-6)

    def test_a_healthy_current_path_calibrates_to_unity(self, instrument):
        link = instrument(ReadError(), resistor=True)
        outcome = _drive_current(link, instrument.session, CalibrationData(),
                                 "ia_low")
        assert outcome["gain"] == pytest.approx(1.0, rel=0.02)
        assert outcome["offset"] == pytest.approx(0.0, abs=0.05)

    def test_the_screen_channel_uses_the_screen_as_its_source(self, instrument):
        link = instrument(ReadError(gain={"ig2": INJECTED_IA_GAIN}),
                          resistor=True)
        outcome = _drive_current(link, instrument.session, CalibrationData(),
                                 "ig2")
        assert outcome["ok"], outcome["label"]
        assert outcome["gain"] == pytest.approx(INJECTED_IA_GAIN, rel=0.05)


class TestTheRangeStitch:
    """The seam between the two anode-current ranges.

    Each range has its own slot, so they can disagree; the stitch page
    reads one current on both and shifts the high range's offset until the
    two agree. A linear error leaves nothing for it to do here: two points
    undo that by themselves. The step it takes out comes of a resistor that
    warms up (``test_calibration_wizard_e2e.py``).
    """

    def _calibrated_low(self, instrument, link):
        calibration = CalibrationData()
        outcome = _drive_current(link, instrument.session, calibration,
                                 "ia_low", apply=True)
        assert outcome["applied"], "the low-range fit was not written"
        return calibration

    def test_skipping_it_is_a_deliberate_choice(self, instrument):
        """Not a default: the page blocks until the user says so."""
        link = instrument(ReadError(), resistor=True)
        calibration = self._calibrated_low(instrument, link)
        wizard = _wizard(link, calibration, "ia_high")
        pages = [wizard.page(index) for index in wizard.pageIds()]
        stitch_page = pages[3]
        try:
            stitch_page.initializePage()
            assert not stitch_page.validatePage(), \
                "an unrun stitch must not let the user past"
            stitch_page.skip_cb.setChecked(True)
            assert stitch_page.validatePage()
        finally:
            wizard.done(0)


class TestTheStitchIsTakenWheneverItIsBegun:
    """At the pace of the tester. Back from above the band in one step, the
    current that is missing on the way down took the reading through it, and
    whether it did was chance: "the 200 mA reading did not hold its range"."""

    # (a frame is 93 ms: the step comes at another moment of one each time)
    BEGINS_S = (1.0, 1.02, 1.04, 1.06, 1.08)

    @pytest.mark.parametrize("ohm, watt", [(6_610.0, 50.0), (8_400.0, 25.0), (9_840.0, 50.0)])
    def test_with_the_resistors_it_is_done_with(self, qapp, ohm, watt):
        from app.calibration_wizard import CalibrationWizard
        from app.calibration_stitch_page import RangeStitchPage

        for begins in self.BEGINS_S:
            session = SimulatorSession()
            session.set_noise(False)
            session.insert_resistor(ohm, watt)
            with virtual_timebase(session, settle_scale=1.0):
                link = LM19Serial(SIMULATED_PORT, set_param_delay_s=0.05)
                link.ser = session.open_port()
                wizard = CalibrationWizard(
                    link, CalibrationData(), CHANNEL_IA_HIGH, cal_samples=SAMPLES, cal_interval_ms=200,
                    resistor_ohm=ohm, resistor_w=watt, write_guard=lambda: True)
                page = next(wizard.page(number) for number in wizard.pageIds()
                            if isinstance(wizard.page(number), RangeStitchPage))
                page.initializePage()
                time.sleep(begins)
                page._run()
                taken, said = page.result(), page.result_label.text()
                wizard.done(0)
            assert taken is not None, (begins, said)
            assert taken["dev_high_ma"] == pytest.approx(taken["dev_low_ma"], abs=0.1)


class TestTheWizardLeavesTheInstrumentSafe:
    def test_the_source_is_zeroed_and_the_grid_locked(self, instrument):
        link = instrument(ReadError(), resistor=True)
        _drive_current(link, instrument.session, CalibrationData(), "ia_low")
        time.sleep(0.5)
        state = instrument.session.state()
        assert state.setpoint["Ua"] == pytest.approx(0.0, abs=0.5)
        # The grid goes back to its locking bias, not to zero.
        assert state.setpoint["Ug1"] < -1.0
