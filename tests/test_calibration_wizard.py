"""Tests for the calibration wizard result/measure pages.

Contract for VoltageResultPage:
- SET coefficients are derived from the freshly computed READ via
  CalibrationData.derive_set_two_point (commanded + device readings;
  the multimeter feeds READ only);
- the SET section is marked "auto-derived" (i18n key cal.Wiz_set_auto);
- unchecking "apply READ" disables "apply SET" (SET is derived from
  READ — no basis, no apply);
- ug1 READ fit normalizes signs: canonical lm19/ domain is negative
  physical volts, a negative gain is impossible.

Pinned behavior:
- VoltageMeasurePage commands encoder(target) RAW even when a SET
  calibration is available — the wizard characterizes the
  *uncalibrated* transfer (feedforward would compound the correction);
- derived SET numerically equals the legacy meter-based fit when READ
  is fresh (the two-point READ fit passes exactly through both meter
  points), guarding against deriving from a stale READ.
"""

from typing import List, Tuple
from unittest.mock import MagicMock, patch

import pytest

from serial import SerialException

from PySide6.QtWidgets import QLabel, QWizard

from tests.scan_test_helpers import _make_cal, CalibrationData
from tests._fake_device import wire_get_ia_real
import app.calibration_wizard as wizard_mod
import app.calibration_load as calibration_load
from app import calibration_measure_pages, calibration_result_pages, calibration_stitch_page, calibration_wire
from app.calibration_wizard import CalibrationWizard
from app.calibration_measure_pages import CurrentMeasurePage, VoltageMeasurePage
from app.calibration_result_pages import ReadResultPage, VoltageResultPage
from i18n_setup import t
from lm19.calibration import CAL_POINT_BOUNDS_MA, calibration_points, stitch_voltages
from lm19.constants import IA_RANGE_20MA, IA_RANGE_200MA
from app.ui_theme import STYLE_WARNING_BOLD
from tests._fake_device import (
    FAKE_IA_RANGE_UP_MA, IaRangeHysteresis, obey_every_command,
)

pytestmark = pytest.mark.usefixtures("qapp")


# ── fixtures ──────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _obeyed(monkeypatch: pytest.MonkeyPatch) -> None:
    obey_every_command(monkeypatch)


class _StubMeasurePage:
    """Plain stand-in for VoltageMeasurePage with exactly the attrs the
    result page consumes (commanded, dev_reading, dev_stats,
    meter_reading) — same interface as the real page."""

    def __init__(self, commanded: float, dev_reading: float,
                 meter_reading: float, sigma: float = 0.01, n: int = 10):
        self.commanded = float(commanded)
        self.dev_reading = float(dev_reading)
        self.dev_sigma = float(sigma)
        self.dev_stats = {
            "mean": float(dev_reading), "sigma": float(sigma),
            "min": float(dev_reading), "max": float(dev_reading), "n": n,
        }
        self.meter_reading = float(meter_reading)


def _make_result_page(channel="ua", cal=None, lo=None, hi=None,
                      has_set=True):
    """Result page with distinct commanded / dev / meter values so a
    test can tell exactly which numbers fed which fit."""
    cal = cal if cal is not None else CalibrationData()
    lo = lo or _StubMeasurePage(commanded=50.0, dev_reading=49.1,
                                meter_reading=50.4)
    hi = hi or _StubMeasurePage(commanded=250.0, dev_reading=247.3,
                                meter_reading=251.2)
    page = VoltageResultPage(cal, channel, lo, hi, "V", has_set)
    return page, cal, lo, hi


# ── tests ─────────────────────────────────────────────────────────────

class TestSetDerivedFromRead:
    """SET must come from CalibrationData.derive_set_two_point.

    Numerically the derived SET equals the legacy
    compute_set_two_point(commanded, meter) when READ is freshly
    fitted, so the contract is pinned structurally: the result page
    must call the derive API.  patch.object(create=False) doubles as
    the red trigger — AttributeError until derive_set_two_point exists.
    """

    DERIVED = (0.93, -1.7)

    def test_set_derived_from_read(self):
        page, cal, lo, hi = _make_result_page()
        with patch.object(CalibrationData, "derive_set_two_point",
                          return_value=self.DERIVED) as derive:
            page.initializePage()

        assert derive.call_count == 1
        passed = (list(derive.call_args.args)
                  + list(derive.call_args.kwargs.values()))
        # SET derivation consumes (commanded, device reading) pairs...
        for v in (lo.commanded, lo.dev_reading, hi.commanded, hi.dev_reading):
            assert v in passed
        # ...and never the multimeter entries — those feed READ only.
        for v in (lo.meter_reading, hi.meter_reading):
            assert v not in passed
        # The derive result is what the page exposes for validatePage.
        assert page.set_gain == pytest.approx(self.DERIVED[0])
        assert page.set_offset == pytest.approx(self.DERIVED[1])

    def test_validate_page_writes_derived_set_with_quality(self):
        page, cal, lo, hi = _make_result_page()
        with patch.object(CalibrationData, "derive_set_two_point",
                          return_value=self.DERIVED):
            page.initializePage()
            page.validatePage()

        # READ written from the (meter, dev) fit, with quality metadata.
        exp_gain, exp_offset = CalibrationData.compute_two_point(
            lo.meter_reading, hi.meter_reading,
            lo.dev_reading, hi.dev_reading)
        read_ch = cal.get_channel("ua", "read")
        assert read_ch.gain == pytest.approx(exp_gain)
        assert read_ch.offset == pytest.approx(exp_offset)
        assert read_ch.quality is not None

        # SET written from the derive result, also with quality.
        set_ch = cal.get_channel("ua", "set")
        assert set_ch.gain == pytest.approx(self.DERIVED[0])
        assert set_ch.offset == pytest.approx(self.DERIVED[1])
        assert set_ch.quality is not None

    def test_set_values_equal_meter_based_fit_pin(self):
        """PIN — fresh READ passes through both meter points, so derived
        SET must numerically equal the legacy meter-based fit.

        A pre-existing (stale) READ calibration on the channel makes the
        trap real: deriving from self.calibration's old READ instead of
        the freshly computed one would shift the result.
        """
        stale = _make_cal(channel="ua", read_gain=1.10, read_offset=4.0)
        page, cal, lo, hi = _make_result_page(cal=stale)
        page.initializePage()
        exp_gain, exp_offset = CalibrationData.compute_set_two_point(
            lo.commanded, lo.meter_reading,
            hi.commanded, hi.meter_reading)
        assert page.set_gain == pytest.approx(exp_gain, abs=5e-10)
        assert page.set_offset == pytest.approx(exp_offset, abs=5e-10)


@pytest.mark.parametrize("make", ["_voltage_page", "_current_page"])
def test_the_page_reads_its_channel_while_nothing_is_measured(make: str) -> None:
    client = MagicMock(is_kept_at_rest=False)
    client.get_param.return_value = 100
    wire_get_ia_real(client)
    page = globals()[make](client)
    assert page.live_label.text() == ""
    page._poll_timer.timeout.emit()
    assert page.live_label.text() not in ("", t("live.No_answer_tag"))


class TestTheMeterOfTheChannel:

    def test_goes_into_the_record_of_both_corrections(self) -> None:
        page, cal, _low, _high = _make_result_page()
        cal.set_meter_accuracy("ua", 0.3)
        page.initializePage()
        assert page.validatePage()
        assert [cal.get_channel("ua", way).quality["meter_accuracy_pct"] for way in ("read", "set")] == [0.3, 0.3]

    def test_and_of_a_current(self) -> None:
        cal = CalibrationData()
        cal.set_meter_accuracy("ia_low", 0.7)
        page = ReadResultPage(cal, "ia_low", _StubCurrentPage(5.1, 50.0), _StubCurrentPage(14.9, 150.0), "mA", lambda: 10_000.0)
        page.initializePage()
        assert page.validatePage()
        assert cal.get_channel("ia_low", "read").quality["meter_accuracy_pct"] == 0.7


class TestSetSectionMarkedAuto:
    def test_set_section_marked_auto(self):
        """SET section must be labelled auto-derived via cal.Wiz_set_auto.

        t() falls back to the key itself for a missing key, so a visible
        label proves nothing of the text: which key is asked for does.
        """
        used_keys = []
        real_t = calibration_result_pages.t

        def recording_t(key, **kwargs):
            used_keys.append(key)
            return real_t(key, **kwargs)

        # Page construction AND initializePage both inside the recorder:
        # the implementation may set the marker in either place.
        with patch.object(calibration_result_pages, "t", new=recording_t):
            page, _, _, _ = _make_result_page()
            page.initializePage()

        assert "cal.Wiz_set_auto" in used_keys

        marker = t("cal.Wiz_set_auto")
        texts = [w.text() for w in page.findChildren(QLabel)]
        texts.append(page.apply_set_cb.text())
        assert any(marker in txt for txt in texts), (
            f"auto-derived marker {marker!r} not visible on result page")


class TestSetCheckboxCoupledToRead:
    def test_set_checkbox_disabled_without_read(self):
        """SET is derived from READ: refusing READ removes the basis for
        SET, so unchecking apply_read must disable (and uncheck)
        apply_set — a disabled-but-checked box would still be written
        by validatePage."""
        page, _, _, _ = _make_result_page()
        page.initializePage()
        # Sanity precondition: both sections computed fine.
        assert page.apply_read_cb.isChecked()
        assert page.apply_set_cb.isEnabled()

        page.apply_read_cb.setChecked(False)

        assert not page.apply_set_cb.isEnabled()
        assert not page.apply_set_cb.isChecked()


@pytest.mark.usefixtures("no_waiting")
class TestMeasurePageCommandsRaw:
    """The wizard characterizes the *uncalibrated* transfer: measurement
    pages command encoder(target) raw even when a SET calibration is
    available to the wizard. Feedforward here would compound the
    correction into the new fit.
    """

    def test_measure_page_sets_commanded_raw(self):
        client = MagicMock()
        client.get_param = MagicMock(return_value=0)
        cal = _make_cal(channel="ua", set_gain=0.9, set_offset=2.0)

        wizard = CalibrationWizard(client, cal, "ua",
                                   cal_samples=1, cal_interval_ms=0, write_guard=lambda: True)
        low_page = wizard.page(wizard.pageIds()[1])
        assert isinstance(low_page, VoltageMeasurePage)

        target = low_page.target
        raw = int(round(target))
        # Guard that the pin is meaningful: apply_set would change the
        # command if it leaked into the measure page.
        assert int(round(cal.apply_set("ua", target))) != raw

        low_page.initializePage()
        low_page.cleanupPage()  # stop the live-poll timer

        client.set_param.assert_called_once_with("Ua", raw)
        # Bookkeeping stays in the commanded (raw) domain too.
        assert low_page.commanded == float(target)


@pytest.mark.usefixtures("no_waiting")
class TestHeaterComplementZeroed:
    """The firmware's UART path does not zero the complementary
    heater setpoint (`!Uh=` leaves ihset intact, unlike the internal
    lamp-template paths), and with both setpoints non-zero the firmware
    stabilization loop runs both `if(uhset>0)`/`if(ihset>0)` blocks against
    the same PWM variable — they fight for the heater. Calibrating uh/ih
    must raw-zero the other channel first and safe-reset both on close."""

    def test_uh_measure_page_zeros_ih_first(self):
        client = MagicMock()
        client.get_param = MagicMock(return_value=0)
        page = VoltageMeasurePage(client, "uh", 3.0, "Low", "V", 1, 0, write_guard=lambda: True)
        page.initializePage()
        page.cleanupPage()
        names = [c[0][0] for c in client.set_param.call_args_list]
        assert "Ih" in names
        assert "Uh" in names
        assert names.index("Ih") < names.index("Uh"), (
            "complementary Ih must be zeroed BEFORE Uh is set")
        ih_call = client.set_param.call_args_list[names.index("Ih")]
        assert ih_call[0][1] == 0  # raw zero, not encoded

    def test_ih_measure_page_zeros_uh_first(self):
        client = MagicMock()
        client.get_param = MagicMock(return_value=0)
        page = VoltageMeasurePage(client, "ih", 0.5, "Low", "A", 1, 0, write_guard=lambda: True)
        page.initializePage()
        page.cleanupPage()
        names = [c[0][0] for c in client.set_param.call_args_list]
        assert names.index("Uh") < names.index("Ih"), (
            "complementary Uh must be zeroed BEFORE Ih is set")

    def test_non_heater_channel_has_no_complement_write(self):
        client = MagicMock()
        client.get_param = MagicMock(return_value=0)
        page = VoltageMeasurePage(client, "ua", 50.0, "Low", "V", 1, 0, write_guard=lambda: True)
        page.initializePage()
        page.cleanupPage()
        names = [c[0][0] for c in client.set_param.call_args_list]
        assert names == ["Ua"]

    def test_uh_wizard_safe_resets_both_heater_channels(self):
        client = MagicMock()
        client.get_param = MagicMock(return_value=0)
        wizard = CalibrationWizard(client, CalibrationData(), "uh",
                                   cal_samples=1, cal_interval_ms=0, write_guard=lambda: True)
        assert wizard._touched_channels == ["uh", "ih"]
        client.set_param.reset_mock()
        wizard.done(0)
        names = [c[0][0] for c in client.set_param.call_args_list]
        assert "Uh" in names
        assert "Ih" in names


class TestFitBoundsRefused:
    """Out-of-bounds fits are refused before they become live feedforward.

    A consistent meter scale error (wrong DMM range) produces an
    internally consistent fit with near-zero residuals — the quality
    display cannot catch it, only sanity bounds can. A bad fit once
    stored corrects every command the program sends.
    """

    def _bad_scale_page(self):
        # Meter on the wrong range: ×0.1 readings for the 50/250 V points
        # → internally consistent fit with gain ≈ 0.1.
        lo = _StubMeasurePage(commanded=50.0, dev_reading=49.1,
                              meter_reading=5.04)
        hi = _StubMeasurePage(commanded=250.0, dev_reading=247.3,
                              meter_reading=25.12)
        return VoltageResultPage(
            CalibrationData(), "ua", lo, hi, "V", has_set=True)

    def test_scale_error_refused(self):
        page = self._bad_scale_page()
        page.initializePage()
        assert not page._read_ok
        assert not page.apply_read_cb.isEnabled()
        assert not page.apply_read_cb.isChecked()
        assert not page.apply_set_cb.isChecked()
        page.validatePage()
        assert page.calibration.get_channel("ua", "read").is_default()
        assert page.calibration.get_channel("ua", "set").is_default()

    def test_zero_meter_refused(self):
        # Meter spinboxes left at the default 0.0 at both points → READ
        # gain 0, which would make read_inverse raise on every command.
        lo = _StubMeasurePage(commanded=50.0, dev_reading=49.1,
                              meter_reading=0.0)
        hi = _StubMeasurePage(commanded=250.0, dev_reading=247.3,
                              meter_reading=0.0)
        page = VoltageResultPage(
            CalibrationData(), "ua", lo, hi, "V", has_set=True)
        page.initializePage()
        assert not page._read_ok
        page.validatePage()
        assert page.calibration.get_channel("ua", "read").is_default()


class TestStaleStoredSetReset:
    def test_read_rewrite_without_set_resets_stored_set(self, monkeypatch):
        """READ replaced while SET not rewritten (user opt-out): the
        previously stored SET was derived from the old READ — stale
        feedforward must be reset, and that is said: setpoints go out
        uncorrected from then on."""
        told = []
        monkeypatch.setattr(wizard_mod.QMessageBox, "information", staticmethod(
            lambda _parent, _title, text: told.append(text)))
        stored = _make_cal(channel="ua", set_gain=0.95, set_offset=1.0)
        page, cal, lo, hi = _make_result_page(cal=stored)
        page.initializePage()
        assert page._set_ok
        page.apply_set_cb.setChecked(False)  # user keeps READ only

        page.validatePage()

        assert not cal.get_channel("ua", "read").is_default()
        assert cal.get_channel("ua", "set").is_default()
        assert told == [t("cal.Wiz_set_was_reset", channel="UA")]


class TestResultPageReentry:
    def test_reentry_reevaluates(self):
        """Back → re-measure → Next must re-evaluate from scratch: a
        second visit with degenerate data must refuse what the first
        visit accepted (stale _read_ok/_set_ok must not be written)."""
        page, cal, lo, hi = _make_result_page()
        page.initializePage()
        assert page._read_ok
        assert page._set_ok

        # Re-measured points came back degenerate (identical readings).
        hi.dev_reading = lo.dev_reading
        page.initializePage()
        assert not page._read_ok
        assert not page._set_ok

        page.validatePage()
        assert cal.get_channel("ua", "read").is_default()
        assert cal.get_channel("ua", "set").is_default()


class TestARefusedFitLooksLikeOne:
    """"READ computation error" stood there in the type of a good result,
    over two boxes in gray."""

    def _looks(self, page) -> tuple:
        return tuple(label.styleSheet() == STYLE_WARNING_BOLD
                     for label in (page.read_label, page.set_label))

    def test_both_when_the_meter_is_not_to_be_believed(self):
        page, _cal, lo, hi = _make_result_page()
        page.initializePage()
        assert self._looks(page) == (False, False)
        good, hi.dev_reading = hi.dev_reading, lo.dev_reading
        page.initializePage()
        assert self._looks(page) == (True, True)
        assert "READ" in page.read_label.text()
        assert "SET" in page.set_label.text()
        # ... with a reason in the language of the window
        assert t("cal.Wiz_points_alike") in page.read_label.text()
        assert "identical" not in page.read_label.text() + page.set_label.text()
        hi.dev_reading = good
        page.initializePage()
        assert self._looks(page) == (False, False)

    def test_the_one_of_the_commands_alone(self):
        """An output that gives three quarters of what it is told, and reads
        right: there is nothing to correct in the reading."""
        page = VoltageResultPage(
            CalibrationData(), "ua",
            _StubMeasurePage(commanded=50.0, dev_reading=36.0, meter_reading=36.0),
            _StubMeasurePage(commanded=250.0, dev_reading=180.0, meter_reading=180.0),
            "V", has_set=True)
        page.initializePage()
        assert page._read_ok
        assert not page._set_ok
        assert self._looks(page) == (False, True)


class TestUg1SignNormalization:
    """Canonical ug1 domain in lm19/ is negative physical volts.

    DMMs are commonly hooked up to show the bias magnitude (+), while
    decode_ug1 is always negative. The READ fit must normalize signs —
    a negative gain corrupts every downstream apply_read/read_inverse.
    """

    def _make_ug1_page(self, meter_lo: float, meter_hi: float):
        # Real wizard low/high targets for ug1 are +2 / +20 (commanded
        # domain); device readings come back negative via decode_ug1.
        lo = _StubMeasurePage(commanded=2.0, dev_reading=-2.0,
                              meter_reading=meter_lo)
        hi = _StubMeasurePage(commanded=20.0, dev_reading=-20.0,
                              meter_reading=meter_hi)
        page = VoltageResultPage(CalibrationData(), "ug1", lo, hi, "V",
                                  has_set=False)
        return page, lo, hi

    def test_positive_meter_entry_never_yields_negative_gain(self):
        page, lo, _ = self._make_ug1_page(meter_lo=2.05, meter_hi=20.3)
        page.initializePage()
        assert page.read_gain > 0.0
        # The normalized fit maps device readings into the negative
        # physical domain: apply_read(dev_lo) == -|meter_lo|.
        assert page.read_gain * lo.dev_reading + page.read_offset == (
            pytest.approx(-abs(lo.meter_reading), abs=5e-7))

    def test_negative_meter_entry_unchanged_pin(self):
        """PIN — a correctly signed meter entry must not be flipped:
        normalization is idempotent."""
        page, lo, _ = self._make_ug1_page(meter_lo=-2.05, meter_hi=-20.3)
        page.initializePage()
        assert page.read_gain > 0.0
        assert page.read_gain * lo.dev_reading + page.read_offset == pytest.approx(-2.05, abs=5e-7)


def _voltage_page(client, cal_samples=3):
    return VoltageMeasurePage(
        client, "ua", 50.0, "Low", "V", cal_samples, 0, write_guard=lambda: True)


def _current_page(client, cal_samples=3):
    # Ia is read through get_ia_real (Ia + range flag); the fake derives it
    # from the scripted get_param so every scenario keeps driving one mock.
    wire_get_ia_real(client)
    return CurrentMeasurePage(
        client, "ia_low", "ua", 0, "Low", "mA", cal_samples, 0,
        get_resistor=lambda: 10_000.0, calibration=CalibrationData(), write_guard=lambda: True)


_BOTH_PAGES = pytest.mark.parametrize("page_of", [_voltage_page, _current_page],
                                      ids=["a voltage", "a current"])


@pytest.mark.usefixtures("no_waiting")
class TestMeasureReentrancyGuard:
    """processEvents() in the measure loop lets a queued Next re-enter
    _do_measure mid-flight. The _measuring guard makes the nested call a
    no-op (no nested second measurement, no double serial commanding)."""

    def _reentrant_client(self, page_box):
        client = MagicMock()
        calls = {"n": 0}

        def side_effect(*_a, **_k):
            calls["n"] += 1
            if calls["n"] == 1:
                # Simulate the Next/validatePage slot that processEvents
                # would dispatch mid-measure: re-enter _do_measure.
                page_box[0]._do_measure()
            return 100

        client.get_param.side_effect = side_effect
        return client

    @_BOTH_PAGES
    def test_reentrancy_is_noop(self, page_of):
        box = [None]
        client = self._reentrant_client(box)
        page = page_of(client, cal_samples=3)
        box[0] = page
        page._do_measure()
        # Guarded: exactly 3 reads. Under revert the nested loop runs too → 6.
        # (call_count is the load-bearing check; dev_stats["n"] would be 3
        # either way — the last loop to finish always writes n=3 — so it is
        # NOT a discriminating assertion and is intentionally omitted.)
        assert client.get_param.call_count == 3
        assert page.measure_btn.isEnabled()
        assert not page._measuring  # flag released, not stuck

    def test_nav_buttons_greyed_during_measure(self):
        """The buttons of the wizard are disabled while it measures and
        restored after. Only fires when the page is attached to a real
        QWizard (standalone pages → wizard() is None → _nav_buttons() []),
        so build a real wizard here."""
        client = MagicMock()
        wizard = CalibrationWizard(client, CalibrationData(), "ua",
                                   cal_samples=2, cal_interval_ms=0, write_guard=lambda: True)
        wizard.show()
        wizard.next()
        page = wizard.currentPage()                 # first measure page
        assert page._nav_buttons()  # attached → non-empty
        before = [b.isEnabled() for b in page._nav_buttons()]
        assert True in before
        cancel = wizard.button(QWizard.WizardButton.CancelButton)
        mid = []

        def side_effect(*_a, **_k):
            mid.append([b.isEnabled() for b in page._nav_buttons()])
            assert cancel.isEnabled()
            return 100

        client.get_param.side_effect = side_effect
        page._do_measure()
        # Disabled during every read (revert with no grey-out → all True).
        assert mid
        assert all(not e for snap in mid for e in snap)
        # Restored afterwards by the finally, each to what it was.
        assert [b.isEnabled() for b in page._nav_buttons()] == before
        wizard.done(0)

    def test_validatepage_while_measuring_does_not_advance(self):
        """A Next arriving while a measurement is in flight must not advance
        even if a PRIOR measurement populated dev_stats."""
        client = MagicMock()
        page = _voltage_page(client)
        page.dev_stats = {"mean": 1.0, "sigma": 0.0, "min": 1.0,
                          "max": 1.0, "n": 1}     # a prior measure exists
        page.meter_spin.setValue(1.0)              # ... and what the meter shows
        page._measuring = True                     # a new one is in flight
        client.get_param.reset_mock()
        assert not page.validatePage()  # must NOT advance (revert→True)
        client.get_param.assert_not_called()


class TestWizardDoneSafeResetVisibility:
    """A failed safe-reset on close is surfaced (the operator must
    not believe the tester is de-energized) and only expected comm/data
    errors may be caught; programming errors propagate."""

    # every member of the caught tuple: a typo that dropped one of them would
    # go unnoticed
    @pytest.mark.parametrize("exc", [
        OSError("io"), ValueError("bad"), RuntimeError("Serial port is not open"),
        SerialException("link")], ids=lambda exc: type(exc).__name__)
    @patch.object(wizard_mod.QMessageBox, "warning")
    def test_comm_error_warns_and_surfaces(self, mwarn, exc, caplog):
        client = MagicMock()
        client.set_param.side_effect = exc
        wizard = CalibrationWizard(client, CalibrationData(), "ua",
                                   cal_samples=1, cal_interval_ms=0, write_guard=lambda: True)
        # (the answer of the tester decides: the voltage stands)
        with patch("lm19.safe_reset.rests", return_value=False):
            wizard.done(1)
        mwarn.assert_called_once()       # user-visible signal fired
        said = [record.getMessage().lower() for record in caplog.records
                if record.name == "lm19.safe_reset" and record.levelname in ("WARNING", "ERROR")]
        assert any("ua" in line for line in said)  # channel logged

    @pytest.mark.parametrize("exc", [
        AttributeError("boom"), TypeError("nope"), KeyError("k")],
                             ids=lambda exc: type(exc).__name__)
    @patch.object(wizard_mod.QMessageBox, "warning")
    def test_programming_error_propagates(self, _mwarn, exc):
        """It must NOT be swallowed (a bare except would)."""
        client = MagicMock()
        client.set_param.side_effect = exc
        wizard = CalibrationWizard(client, CalibrationData(), "ua",
                                   cal_samples=1, cal_interval_ms=0, write_guard=lambda: True)
        with pytest.raises(type(exc)):
            wizard.done(1)

    @patch.object(wizard_mod.QMessageBox, "warning")
    def test_happy_path_no_popup(self, mwarn):
        client = MagicMock()           # set_param returns a Mock, no raise
        cal = CalibrationData()
        wizard = CalibrationWizard(client, cal, "ua",
                                   cal_samples=1, cal_interval_ms=0, write_guard=lambda: True)
        # Pin that the dialog actually closes (super().done) — a refactor
        # dropping the close while keeping the reset must fail here.
        with patch.object(wizard_mod.QWizard, "done") as super_done:
            wizard.done(1)
            super_done.assert_called_once_with(1)
        mwarn.assert_not_called()
        client.set_param.assert_any_call("Ua", 0)   # safe-reset attempted


@pytest.mark.usefixtures("no_waiting")
class TestMeasurePageBlocksOnFailure:
    """validatePage refuses to advance past a missing/failed
    measurement instead of carrying a fabricated 0.0 reading forward."""

    @_BOTH_PAGES
    def test_failed_measure_blocks(self, page_of):
        client = MagicMock()
        client.get_param.side_effect = TimeoutError("link down")
        page = page_of(client, cal_samples=1)
        page.meter_spin.setValue(50.1)
        assert page.dev_stats == {}
        ok = page.validatePage()          # auto-retry also fails
        assert not ok  # revert returns True
        assert page.dev_stats == {}
        assert page.dev_label.text()  # user sees a reason
        page.cleanupPage()

    def test_never_measured_shows_required_message(self):
        client = MagicMock()
        page = _voltage_page(client)
        page.meter_spin.setValue(50.1)
        page.dev_stats = {}
        with patch.object(page, "_do_measure"):   # auto-retry does nothing
            ok = page.validatePage()
        assert not ok
        assert page.dev_label.text() == t("cal.Wiz_measure_required")
        page.cleanupPage()

    @_BOTH_PAGES
    def test_success_advances(self, page_of):
        client = MagicMock()
        client.get_param.return_value = 100       # decodes fine
        page = page_of(client, cal_samples=1)
        page._do_measure()
        assert page.dev_stats
        page.meter_spin.setValue(50.1)
        assert page.validatePage()  # N=1 success not over-blocked
        page.cleanupPage()

    def test_success_stops_poll_timer_on_forward_nav(self):
        """P1: forward-nav after a successful auto-measure must NOT leave the
        poll timer running (QWizard skips cleanupPage on Next, so a hidden
        page would keep hitting get_param)."""
        client = MagicMock()
        client.get_param.return_value = 100
        page = _voltage_page(client, cal_samples=1)
        page.meter_spin.setValue(50.1)
        page._poll_timer.start()                  # as initializePage does
        assert page.validatePage()  # empty stats → auto-measure ok
        assert not page._poll_timer.isActive()  # revert → still active
        page.cleanupPage()


class _StubCurrentPage:
    """Stand-in for CurrentMeasurePage as the result page sees it:
    ``meter_reading`` is the voltage across the load (V) and
    ``reference_source()`` says where it came from."""

    def __init__(self, dev_reading_ma: float, volts: float, n: int = 5,
                 reference: str = calibration_measure_pages.REFERENCE_VOLTMETER):
        self.dev_reading = float(dev_reading_ma)
        self.dev_sigma = 0.01
        self.dev_stats = {"mean": float(dev_reading_ma), "sigma": 0.01,
                          "min": float(dev_reading_ma),
                          "max": float(dev_reading_ma), "n": n}
        self.meter_reading = float(volts)
        self._reference = reference

    def reference_source(self) -> str:
        return self._reference


class TestCurrentResultUsesResistorAndVoltmeter:
    """The reference current of a point is voltmeter / resistor — the page
    must take the resistor from the prep page, not assume one."""

    LO = (5.10, 50.0)     # device 5.10 mA at 50.0 V across the load
    HI = (14.90, 150.0)   # device 14.90 mA at 150.0 V

    def _page(self, resistor_ohm):
        lo = _StubCurrentPage(*self.LO)
        hi = _StubCurrentPage(*self.HI)
        page = ReadResultPage(CalibrationData(), "ia_low", lo, hi, "mA",
                               lambda: resistor_ohm, lambda: 25.0)
        page.initializePage()
        return page

    @pytest.mark.parametrize("r", [10_000.0, 9_840.0])    # two resistors, two fits
    def test_fit_from_reference_currents_of_the_entered_resistor(self, r):
        page = self._page(r)
        ref_lo = self.LO[1] / r * 1000.0
        ref_hi = self.HI[1] / r * 1000.0
        exp_gain, exp_offset = CalibrationData.compute_two_point(
            ref_lo, ref_hi, self.LO[0], self.HI[0])
        assert page._ok
        assert page.gain == pytest.approx(exp_gain, abs=5e-10)
        assert page.offset == pytest.approx(exp_offset, abs=5e-10)
        # a fit from the volt values taken as mA would be ~10× off
        assert page.gain * self.HI[0] + page.offset == pytest.approx(ref_hi, abs=5e-7)

    def test_quality_records_the_resistor_and_reference_currents(self):
        page = self._page(10_000.0)
        q = page._quality
        assert q["load_resistor_ohm"] == 10_000.0
        assert q["load_resistor_w"] == 25.0
        assert q["low_point"]["ref"] == pytest.approx(5.0)
        assert q["high_point"]["ref"] == pytest.approx(15.0)

    def test_fit_is_written_on_validate(self):
        page = self._page(10_000.0)
        assert page.validatePage()
        ch = page.calibration.get_channel("ia_low", "read")
        assert ch.gain == pytest.approx(page.gain)
        assert ch.offset == pytest.approx(page.offset)
        assert ch.quality["load_resistor_ohm"] == 10_000.0


@pytest.mark.usefixtures("no_waiting")
class TestCurrentWizardStructure:
    """Current wizards: resistor on the prep page, Ug1 opened to 0 V on the
    measure pages and returned to the safe lock on close."""

    def _wizard(self, channel="ia_low", **kw):
        client = MagicMock(is_kept_at_rest=False)
        wire_get_ia_real(client)
        client.get_param.return_value = 100
        wizard = CalibrationWizard(client, CalibrationData(), channel,
                                   cal_samples=1, cal_interval_ms=0, **{"write_guard": lambda: True, **kw})
        return wizard, client

    @pytest.mark.parametrize("channel", ["ia_low", "ia_high", "ig2"])
    def test_prep_page_offers_the_default_resistor(self, channel):
        wizard, _ = self._wizard(channel)
        assert wizard.resistor_ohm() == wizard_mod._DEFAULT_RESISTOR_OHM

    def test_prep_page_offers_the_resistor_passed_in(self):
        wizard, _ = self._wizard("ia_high", resistor_ohm=9_840.0)
        assert wizard.resistor_ohm() == 9_840.0
        prep = wizard.page(wizard.pageIds()[0])
        prep.resistor_spin.setValue(4_700.0)
        assert wizard.resistor_ohm() == 4_700.0

    def test_prep_page_offers_the_rating_passed_in_or_the_default(self):
        wizard, _ = self._wizard("ia_high")
        assert wizard.resistor_w() == wizard_mod._DEFAULT_RESISTOR_W
        wizard, _ = self._wizard("ia_high", resistor_w=50.0)
        assert wizard.resistor_w() == 50.0
        prep = wizard.page(wizard.pageIds()[0])
        prep.power_spin.setValue(25.0)
        assert wizard.resistor_w() == 25.0
        assert self._wizard("ua")[0].resistor_w() is None

    @pytest.mark.parametrize("channel, r_min, r_max, power, i_low, i_high", [
        ("ia_low", "6", "22", "5", "5", "13"), ("ia_high", "2", "10", "25", "20", "150"),
        ("ig2", "3", "14", "10", "10", "20")])
    def test_recommendation_text_carries_the_numbers_of_the_rule(
            self, channel, r_min, r_max, power, i_low, i_high):
        """The prep page tells the user what to buy; every number comes
        from the rule's constants, none lives in the translation."""
        wizard, _ = self._wizard(channel)
        prep = wizard.page(wizard.pageIds()[0])
        of_the_channel = t(f"cal.Wiz_load_rec_{channel}", r_min=r_min, r_max=r_max,
                           power=power, i_low=i_low, i_high=i_high)
        one_for_all = t("cal.Wiz_load_rec_all", r_min="6.8", r_max="10",
                        power="25", i_top="43", p_top="12")
        assert prep.rec_label.text() == of_the_channel + "\n\n" + one_for_all
        assert prep.rec_label.text() == calibration_load.load_recommendation(channel)

    @pytest.mark.parametrize("channel, r, w, v_lo, v_hi", [
        ("ia_low", 10_000.0, 10.0, 50.0, 130.0),
        ("ia_low", 8_000.0, 10.0, 40.0, 104.0),
        ("ia_low", 6_800.0, 10.0, 34.0, 88.0),
        ("ia_high", 10_000.0, 25.0, 200.0, 290.0),    # 29.0 mA: the source maximum
        ("ia_high", 10_000.0, 10.0, 200.0, 224.0),    # 22.4 mA: half of 10 W
        ("ia_high", 6_800.0, 25.0, 136.0, 290.0),
        ("ia_high", 12_000.0, 25.0, 240.0, 290.0),
        # 111.8 mA: half of 50 W, not the 150 mA cap
        ("ia_high", 2_000.0, 50.0, 40.0, 224.0),
        ("ig2", 10_000.0, 10.0, 100.0, 200.0),
        # 15 / 13 mA: unusable; volts clamped to the source window
        ("ia_low", 2_000.0, 10.0, 30.0, 30.0)])
    def test_point_voltages_follow_the_rule_for_any_resistor_and_rating(
            self, channel, r, w, v_lo, v_hi):
        """U = I*R per point, whole volts, the currents from the rule
        (source window, range bounds, power rating)."""
        assert calibration_load.source_voltage_for(channel, 0, r, w) == v_lo
        assert calibration_load.source_voltage_for(channel, 1, r, w) == v_hi

    def test_point_bounds_sit_on_the_right_side_of_the_range_switch(self):
        """The 20 mA cap stays under the firmware's switch-down, the 200 mA
        floor above its switch-up — both against the fake that models it."""
        switch_down_ma = 14.7
        assert CAL_POINT_BOUNDS_MA["ia_low"][1] < switch_down_ma
        assert CAL_POINT_BOUNDS_MA["ia_high"][0] > FAKE_IA_RANGE_UP_MA
        for channel, (floor, cap) in CAL_POINT_BOUNDS_MA.items():
            assert floor < cap, channel

    @pytest.mark.parametrize("channel, r, w, blocked", [
        ("ia_low", 10_000.0, 10.0, False), ("ia_low", 6_000.0, 10.0, False),
        ("ia_low", 3_750.0, None, False),    # 8.0 / 13 mA: exactly the 5 mA span
        ("ia_low", 3_700.0, None, True),     # 8.1 / 13 mA: just under
        ("ia_low", 29_000.0, None, False),   # 5 / 10.0 mA at 290 V: exactly the span
        ("ia_low", 30_000.0, None, True),
        ("ia_high", 10_000.0, 25.0, False),  # 20 / 29.0 mA
        ("ia_high", 10_000.0, 10.0, True),   # 20 / 22.4 mA: the rating narrows it
        ("ia_high", 11_600.0, None, False),  # 20 / 25.0 mA: exactly the span
        ("ia_high", 12_000.0, None, True),   # 20 / 24.2 mA
        ("ia_high", 2_000.0, 50.0, False),   # 20 / 111.8 mA
        ("ig2", 2_000.0, 10.0, False),       # 15 / 20 mA: exactly the span
        ("ig2", 1_900.0, 10.0, True),        # 15.8 / 20 mA
        ("ig2", 14_000.0, 10.0, False), ("ig2", 29_000.0, 10.0, True)])
    def test_resistor_problem_blocks_only_unusable_loads(self, channel, r, w, blocked):
        problem = calibration_load.resistor_problem(channel, r, w)
        assert (problem is not None) == blocked, problem
        if blocked:
            pts = calibration_points(channel, r, w)
            r_min, r_max = calibration_load.CAL_RESISTOR_RECOMMENDED_OHM[channel]
            assert problem == t(
                "cal.Wiz_resistor_unusable", resistor=f"{r:.0f}", i_low=f"{pts.low_ma:.1f}",
                i_high=f"{pts.high_ma:.1f}", span="5", r_min=f"{r_min / 1000:.0f}",
                r_max=f"{r_max / 1000:.0f}",
                power=f"{calibration_load.recommended_power_w(channel, r):.0f}")

    def test_prep_page_recomputes_the_points_and_blocks_a_bad_load(self):
        wizard, _ = self._wizard("ia_high", resistor_w=25.0)
        prep = wizard.page(wizard.pageIds()[0])
        prep.resistor_spin.setValue(6_800.0)
        assert prep.preview_label.text() == t("cal.Wiz_points_preview", v_low="136", v_high="290",
                                              i_low="20.0", i_high="42.6", p_max="12.4")
        assert prep.problem_label.text() == ""
        assert prep.validatePage()
        prep.resistor_spin.setValue(20_000.0)
        assert prep.problem_label.text() == calibration_load.resistor_problem("ia_high", 20_000.0, 25.0)
        assert not prep.validatePage()
        # the rating alone can make the same resistor unusable
        prep.resistor_spin.setValue(10_000.0)
        assert prep.validatePage()
        prep.power_spin.setValue(10.0)
        assert prep.problem_label.text() == calibration_load.resistor_problem("ia_high", 10_000.0, 10.0)
        assert not prep.validatePage()

    def test_prep_page_notes_a_power_limited_high_point(self):
        wizard, _ = self._wizard("ia_high", resistor_w=15.0)
        prep = wizard.page(wizard.pageIds()[0])
        prep.resistor_spin.setValue(10_000.0)        # 27.4 mA by the rating, 29.0 by the source
        assert t("cal.Wiz_power_limited", i="27.4", p="7.5", i_full="29.0", power="17") in (
            prep.preview_label.text())
        assert prep.validatePage()
        prep.power_spin.setValue(25.0)
        assert t("cal.Wiz_power_limited", i="27.4", p="7.5", i_full="29.0", power="17") not in (
            prep.preview_label.text())

    def test_measure_page_takes_its_voltage_from_the_prep_page_resistor(self):
        """Entering a page recomputes U = I*R from the resistor as it is
        NOW (edited on the prep page after the pages were built)."""
        wizard, client = self._wizard("ia_low")
        prep = wizard.page(wizard.pageIds()[0])
        prep.resistor_spin.setValue(6_800.0)
        low, high = (wizard.page(i) for i in wizard.pageIds()[1:3])
        for page, volts, i_ma, p_w in ((low, 34, "5.0", "0.2"), (high, 88, "12.9", "1.1")):
            client.set_param.reset_mock()
            page.initializePage()
            page.cleanupPage()
            assert page.src_spin.value() == volts
            assert client.set_param.call_args_list[0].args == ("Ua", volts)
            assert page.source_preview.text() == t("cal.Wiz_source_preview", i=i_ma, p=p_w)

    def test_measure_page_takes_the_rating_from_the_prep_page_too(self):
        """Call-site pin: the wizard hands the prep page's rating to the
        measure pages — a page built without it would set the full 290 V."""
        wizard, client = self._wizard("ia_high", resistor_w=25.0)
        prep = wizard.page(wizard.pageIds()[0])
        prep.resistor_spin.setValue(10_000.0)
        high = wizard.page(wizard.pageIds()[2])
        prep.power_spin.setValue(15.0)               # 27.4 mA → 274 V
        high.initializePage()
        high.cleanupPage()
        assert high.src_spin.value() == 274.0
        assert client.set_param.call_args_list[0].args == ("Ua", 274)
        prep.power_spin.setValue(25.0)               # no longer limiting → 290 V
        high.initializePage()
        high.cleanupPage()
        assert high.src_spin.value() == 290.0
        # both measure pages carry the prep page's rating accessor (the low
        # point never depends on the rating, so only identity can show it)
        low = wizard.page(wizard.pageIds()[1])
        prep.power_spin.setValue(15.0)
        assert low._get_power() == 15.0
        assert high._get_power() == 15.0

    def test_source_preview_follows_a_manual_voltage_edit(self):
        wizard, _ = self._wizard("ia_high")
        page = wizard.page(wizard.pageIds()[1])
        page.src_spin.setValue(250.0)       # 10 kOhm: 25 mA, 6.25 W
        assert page.source_preview.text() == t("cal.Wiz_source_preview", i="25.0", p="6.2")

    def test_a_page_told_no_rating_marks_no_power(self):
        page = _current_page(MagicMock())
        page.src_spin.setValue(290.0)       # 10 kOhm: 29 mA, 8.4 W
        assert page.source_preview.text() == t("cal.Wiz_source_preview", i="29.0", p="8.4")

    def test_voltage_wizard_has_no_resistor(self):
        wizard, _ = self._wizard("ua")
        assert wizard.resistor_ohm() is None

    def test_measure_pages_use_the_prep_page_resistor(self):
        wizard, _ = self._wizard("ia_low")
        prep = wizard.page(wizard.pageIds()[0])
        prep.resistor_spin.setValue(5_000.0)
        page = wizard.page(wizard.pageIds()[1])
        page.meter_spin.setValue(100.0)
        assert page.ref_current_ma() == pytest.approx(20.0)

    @pytest.mark.parametrize("channel, source", [("ia_low", "Ua"), ("ig2", "Ug2")])
    def test_measure_page_sets_source_then_opens_the_grid(self, channel, source):
        wizard, client = self._wizard(channel)
        page = wizard.page(wizard.pageIds()[1])
        client.set_param.reset_mock()
        page.initializePage()
        page.cleanupPage()
        names = [c.args[0] for c in client.set_param.call_args_list]
        assert names == [source, "Ug1"]
        # opened with a RAW zero
        assert client.set_param.call_args_list[1].args[1] == 0

    def test_write_guard_blocks_source_and_grid(self):
        wizard, client = self._wizard("ia_low", write_guard=lambda: False)
        page = wizard.page(wizard.pageIds()[1])
        client.set_param.reset_mock()
        page.initializePage()
        page.cleanupPage()
        client.set_param.assert_not_called()
        assert page.info_label.text() == t("msg.Hw_busy")

    @pytest.mark.parametrize("channel, source", [
        ("ia_low", "Ua"), ("ia_high", "Ua"), ("ig2", "Ug2")])
    @patch.object(wizard_mod.QMessageBox, "warning")
    def test_done_returns_the_grid_to_the_safe_lock(self, _mwarn, channel, source):
        wizard, client = self._wizard(channel)
        client.set_param.reset_mock()
        with patch.object(wizard_mod.QWizard, "done"):
            wizard.done(0)
        calls = {c.args[0]: c.args[1] for c in client.set_param.call_args_list}
        assert calls[source] == 0
        assert calls["Ug1"] == calibration_wire.encode_ug1(24.0)

    @patch.object(wizard_mod.QMessageBox, "warning")
    def test_voltage_wizard_done_leaves_the_grid_alone(self, _mwarn):
        wizard, client = self._wizard("ua")
        client.set_param.reset_mock()
        with patch.object(wizard_mod.QWizard, "done"):
            wizard.done(0)
        names = [c.args[0] for c in client.set_param.call_args_list]
        assert names == ["Ua"]


@pytest.mark.usefixtures("no_waiting")
class TestReferenceSource:
    """The voltage across the load comes from the tester's calibrated source
    reading (default once that channel is calibrated) or from a voltmeter;
    an uncalibrated source channel is never used silently."""

    UA_RAW = 100           # the tester reads 100 V
    UA_GAIN, UA_OFFSET = 1.02, -1.0   # calibrated: 101.0 V (raw would be 100.0)

    def _page(self, *, source_calibrated, channel="ia_low", source="ua",
              ua_readings=None, n=3):
        cal = CalibrationData()
        if source_calibrated:
            cal.set_channel(source, "read", self.UA_GAIN, self.UA_OFFSET)
        client = MagicMock()
        wire_get_ia_real(client)
        readings = list(ua_readings) if ua_readings else []
        param = source.capitalize()

        def get_param(name, real=False):
            if name == param and readings:
                return readings.pop(0)
            if name == param:
                return self.UA_RAW
            return 500      # Ia 5.00 mA / Ig2 5.00 mA
        client.get_param.side_effect = get_param
        page = CurrentMeasurePage(
            client, channel, source, 0, "Low", "mA", n, 0,
            get_resistor=lambda: 10_000.0, calibration=cal, write_guard=lambda: True)
        return page, client

    def test_device_reference_is_default_when_the_source_is_calibrated(self):
        page, _ = self._page(source_calibrated=True)
        assert page.ref_device_radio.isEnabled()
        assert page.ref_device_radio.isChecked()
        assert not page.meter_spin.isEnabled()
        assert page.ref_hint_label.text() == ""
        assert page.reference_source() == calibration_measure_pages.REFERENCE_DEVICE

    def test_uncalibrated_source_forces_the_voltmeter_with_a_hint(self):
        page, _ = self._page(source_calibrated=False)
        assert not page.ref_device_radio.isEnabled()
        assert page.ref_voltmeter_radio.isChecked()
        assert page.meter_spin.isEnabled()
        assert page.ref_hint_label.text() == t("cal.Wiz_ref_device_unavailable", source="UA")
        assert page.reference_source() == calibration_measure_pages.REFERENCE_VOLTMETER

    def test_identity_fit_without_a_calibration_date_does_not_count(self):
        """gain 1 / offset 0 straight from the defaults is 'never
        calibrated'; the same numbers written by the wizard do count."""
        page, _ = self._page(source_calibrated=False)
        assert not page.ref_device_radio.isEnabled()
        cal = CalibrationData()
        cal.set_channel("ua", "read", 1.0, 0.0)      # calibrated, found perfect
        client = MagicMock()
        wire_get_ia_real(client)
        client.get_param.return_value = 100
        page = CurrentMeasurePage(client, "ia_low", "ua", 0, "Low", "mA", 1, 0,
                                   get_resistor=lambda: 10_000.0, calibration=cal, write_guard=lambda: True)
        assert page.ref_device_radio.isEnabled()

    def test_device_reference_uses_the_calibrated_source_reading(self):
        page, client = self._page(source_calibrated=True)
        page._do_measure()
        assert page.dev_stats
        expected = self.UA_RAW * self.UA_GAIN + self.UA_OFFSET      # 101.0, not 100.0
        assert page.meter_spin.value() == pytest.approx(expected, abs=0.005)
        assert page.ref_current_ma() == pytest.approx(expected / 10_000.0 * 1000.0, abs=5e-5)
        assert page.validatePage()
        assert page.meter_reading == pytest.approx(expected, abs=0.005)

    def test_device_reference_averages_one_source_reading_per_sample(self):
        page, client = self._page(source_calibrated=True, ua_readings=[98, 100, 102], n=3)
        page._do_measure()
        ua_calls = [c for c in client.get_param.call_args_list if c.args[0] == "Ua"]
        assert len(ua_calls) == 3
        assert page.meter_spin.value() == (
            pytest.approx(100.0 * self.UA_GAIN + self.UA_OFFSET, abs=0.005))

    def test_voltmeter_reference_never_reads_the_source_and_keeps_the_entry(self):
        page, client = self._page(source_calibrated=True)
        page.ref_voltmeter_radio.setChecked(True)
        assert page.meter_spin.isEnabled()
        page.meter_spin.setValue(99.5)
        page._do_measure()
        ua_calls = [c for c in client.get_param.call_args_list if c.args[0] == "Ua"]
        assert ua_calls == []
        assert page.meter_spin.value() == pytest.approx(99.5)
        assert page.reference_source() == calibration_measure_pages.REFERENCE_VOLTMETER

    def test_the_reading_of_the_tester_says_how_coarse_it_is(self):
        """The current was calibrated by a voltage read in whole volts: 1 %
        of 101, 3 of 34, and nothing said so beside "0.1 %" of the meter."""
        page, _ = self._page(source_calibrated=True, ua_readings=[34, 34, 34])
        page._do_measure()
        volts = page.meter_spin.value()
        assert page.ref_label.text() == t(
            "cal.Wiz_ref_current_coarse", value=f"{page.ref_current_ma():.3f}", unit="mA",
            pct=f"{100.0 / volts:.1f}")
        assert volts == pytest.approx(33.7, abs=0.05)
        # ... that of a voltmeter is as good as the meter
        page.ref_voltmeter_radio.setChecked(True)
        page.meter_spin.setValue(33.9)
        assert page.ref_label.text() == t("cal.Wiz_ref_current", value="3.390", unit="mA")

    def test_switching_back_to_the_device_restores_the_measured_voltage(self):
        page, _ = self._page(source_calibrated=True)
        page._do_measure()
        measured = page.meter_spin.value()
        page.ref_voltmeter_radio.setChecked(True)
        page.meter_spin.setValue(50.0)
        page.ref_device_radio.setChecked(True)
        assert page.meter_spin.value() == pytest.approx(measured, abs=0.005)
        assert not page.meter_spin.isEnabled()

    def test_next_without_measure_takes_the_auto_measured_device_voltage(self):
        """Next on an unmeasured page auto-measures; on the device reference
        the voltage captured for the fit must be the one that measurement
        filled in, not the empty field as it stood before."""
        page, _ = self._page(source_calibrated=True)
        assert page.validatePage()
        assert page.meter_reading == (
            pytest.approx(self.UA_RAW * self.UA_GAIN + self.UA_OFFSET, abs=0.005))
        assert page.ref_current_ma() > 0.0

    def test_live_polling_does_not_dilute_the_measured_source_voltage(self):
        """The live poll (1 Hz between measurements) shares the sample read;
        its source readings must stay out of the measured mean, which is
        what the field shows again after switching back to the device."""
        page, client = self._page(source_calibrated=True,
                                  ua_readings=[100, 100, 100, 150, 150, 150], n=3)
        page._do_measure()
        for _ in range(3):
            page._poll_live()
        assert len(page._ref_volts) == 3
        page.ref_voltmeter_radio.setChecked(True)
        page.ref_device_radio.setChecked(True)
        assert page.meter_spin.value() == (
            pytest.approx(100.0 * self.UA_GAIN + self.UA_OFFSET, abs=0.005))
        ua_calls = [c for c in client.get_param.call_args_list if c.args[0] == "Ua"]
        assert len(ua_calls) == 3, "the live poll must not read the source at all"

    def test_failed_measurement_leaves_no_device_voltage_behind(self):
        page, client = self._page(source_calibrated=True)
        client.get_param.side_effect = TimeoutError("link down")
        page._do_measure()
        assert page.dev_stats == {}
        assert page.meter_spin.value() == pytest.approx(0.0)

    def test_failed_remeasure_keeps_the_previous_voltage_not_a_partial_mean(self):
        """A burst that dies on its second sample has one source reading
        collected; writing that half-mean into the field would present a
        failed measurement as a number."""
        page, client = self._page(source_calibrated=True, ua_readings=[100, 100, 100], n=3)
        page._do_measure()
        good = page.meter_spin.value()
        assert good == pytest.approx(100.0 * self.UA_GAIN + self.UA_OFFSET, abs=0.005)
        orig_ia = client.get_ia_real.side_effect
        calls = {"n": 0}

        def dying_ia():
            calls["n"] += 1
            if calls["n"] == 2:
                raise TimeoutError("link down")
            return orig_ia()

        client.get_ia_real.side_effect = dying_ia
        orig_get = client.get_param.side_effect
        client.get_param.side_effect = lambda name, real=False: 90 if name == "Ua" else orig_get(name, real)
        page._do_measure()
        assert page.dev_stats == {}
        assert page.meter_spin.value() == pytest.approx(good, abs=0.005)

    def test_ig2_page_uses_the_calibrated_ug2(self):
        page, client = self._page(source_calibrated=True, channel="ig2", source="ug2")
        page._do_measure()
        ug2_calls = [c for c in client.get_param.call_args_list if c.args[0] == "Ug2"]
        assert len(ug2_calls) == 3
        assert page.meter_spin.value() == (
            pytest.approx(self.UA_RAW * self.UA_GAIN + self.UA_OFFSET, abs=0.005))

    def test_result_quality_records_the_reference_of_each_point(self):
        lo = _StubCurrentPage(5.10, 50.0, reference=calibration_measure_pages.REFERENCE_DEVICE)
        hi = _StubCurrentPage(14.90, 150.0, reference=calibration_measure_pages.REFERENCE_VOLTMETER)
        page = ReadResultPage(CalibrationData(), "ia_low", lo, hi, "mA", lambda: 10_000.0)
        page.initializePage()
        assert page._quality["low_point"]["reference"] == calibration_measure_pages.REFERENCE_DEVICE
        assert page._quality["high_point"]["reference"] == calibration_measure_pages.REFERENCE_VOLTMETER
        assert page.validatePage()
        stored = page.calibration.get_channel("ia_low", "read").quality
        assert stored["low_point"]["reference"] == calibration_measure_pages.REFERENCE_DEVICE

    def test_users_voltmeter_choice_survives_a_page_re_entry(self):
        """Only a voltmeter FORCED by an uncalibrated source gives way to the
        device later; a voltmeter the user picked stays picked."""
        page, _ = self._page(source_calibrated=True)
        page.ref_voltmeter_radio.setChecked(True)
        page.initializePage()
        page.cleanupPage()
        assert page.ref_voltmeter_radio.isChecked()
        assert page.meter_spin.isEnabled()

    def test_reentrant_measure_does_not_disturb_the_device_readings(self):
        """A Next dispatched by processEvents mid-measure re-enters
        _do_measure; the nested call must not reset the source readings
        collected so far (the mean would then describe fewer samples)."""
        page, client = self._page(source_calibrated=True, ua_readings=[98, 100, 102], n=3)
        orig = client.get_param.side_effect
        fired = {"n": 0}

        def reentrant(name, real=False):
            if name == "Ua" and fired["n"] == 0:
                fired["n"] += 1
                page._do_measure()          # the queued Next
            return orig(name, real)

        client.get_param.side_effect = reentrant
        page._do_measure()
        assert len(page._ref_volts) == 3
        assert page.meter_spin.value() == (
            pytest.approx(100.0 * self.UA_GAIN + self.UA_OFFSET, abs=0.005))

    def test_wizard_pages_see_the_live_calibration_object(self):
        """Calibrating Ua in another wizard run makes the device reference
        available here on the next page entry — the pages hold the shared
        CalibrationData, not a snapshot."""
        cal = CalibrationData()
        client = MagicMock()
        wire_get_ia_real(client)
        client.get_param.return_value = 100
        wizard = CalibrationWizard(client, cal, "ia_low", cal_samples=1, cal_interval_ms=0, write_guard=lambda: True)
        page = wizard.page(wizard.pageIds()[1])
        assert not page.ref_device_radio.isEnabled()
        cal.set_channel("ua", "read", 1.01, 0.0)
        with patch("time.sleep"):
            page.initializePage()
        page.cleanupPage()
        assert page.ref_device_radio.isEnabled()
        assert page.ref_device_radio.isChecked()


# ── range stitch: one current on both ranges, 200 mA offset tied to 20 mA ──

class _HysteresisClient(IaRangeHysteresis):
    """Fake tester for the stitch: resistor R between anode and cathode, the
    20 mA range reads 0.95·true + 0.5, the 200 mA range 1.03·true + 0.6
    (tenths), the range holds inside the band as the firmware's does."""

    R_OHM = 9_840.0
    LOW_GAIN, LOW_OFFSET = 0.95, 0.5
    HIGH_GAIN, HIGH_OFFSET = 1.03, 0.6

    def __init__(self, hold_range: bool = True):
        self.setpoints = {"Ua": 0, "Ug1": 2400}
        self.set_log: List[Tuple[str, int]] = []
        self.reads: List[Tuple[float, int]] = []
        self._hold = hold_range

    def set_param(self, name, value):
        self.setpoints[name] = value
        self.set_log.append((name, value))
        if name == "Ua" and self._hold:
            # the firmware decides the range at every frame, read or not
            self.ia_range_for(self._true_ma() * self.LOW_GAIN + self.LOW_OFFSET)

    def get_param(self, name, real=False):
        return self.setpoints.get(name, 0)

    ask_setpoint = get_param

    def _true_ma(self) -> float:
        return self.setpoints["Ua"] / self.R_OHM * 1000.0

    def get_ia_real(self):
        true = self._true_ma()
        on_low = true * self.LOW_GAIN + self.LOW_OFFSET
        rng = self.ia_range_for(on_low) if self._hold else (
            IA_RANGE_200MA if on_low >= FAKE_IA_RANGE_UP_MA else IA_RANGE_20MA)
        if rng == IA_RANGE_200MA:
            value = round(true * self.HIGH_GAIN + self.HIGH_OFFSET, 1)
        else:
            value = on_low
        self.reads.append((value, rng))
        return int(round(value * 100.0)), rng

    def is_open(self):
        return True


@pytest.mark.usefixtures("no_waiting")
class TestRangeStitchPage:

    def _wizard(self, client=None, cal=None, channel="ia_high"):
        client = client or _HysteresisClient()
        wizard = CalibrationWizard(client, cal or CalibrationData(), channel,
                                   cal_samples=3, cal_interval_ms=0,
                                   resistor_ohm=_HysteresisClient.R_OHM, resistor_w=25.0, write_guard=lambda: True)
        return wizard, client

    @pytest.mark.parametrize("channel, pages", [("ia_high", 5), ("ia_low", 4), ("ig2", 4)])
    def test_only_the_200ma_wizard_has_the_stitch_page(self, channel, pages):
        wizard, _ = self._wizard(channel=channel)
        assert len(wizard.pageIds()) == pages

    def test_the_result_page_reads_the_stitch_page(self):
        wizard, _ = self._wizard()
        stitch, result = (wizard.page(at) for at in wizard.pageIds()[3:])
        assert isinstance(stitch, calibration_stitch_page.RangeStitchPage)
        assert result._stitch_page is stitch

    def test_sequence_reads_the_same_current_on_both_ranges(self):
        wizard, client = self._wizard()
        page = wizard.page(wizard.pageIds()[3])
        page.initializePage()
        client.set_log.clear()
        page._run()
        # the grid open, from below, from above the band, and off the load
        from_below, _at, from_above = stitch_voltages(client.R_OHM)
        assert client.set_log == [("Ug1", 0), *(("Ua", v) for v in (*from_below, *from_above)), ("Ua", 0)]
        flags = [rng for _, rng in client.reads]
        assert flags == [IA_RANGE_20MA] * 3 + [IA_RANGE_200MA] * 3
        res = page.result()
        true = 152 / client.R_OHM * 1000.0
        assert res["dev_low_ma"] == pytest.approx(true * 0.95 + 0.5, abs=0.005)
        assert res["dev_high_ma"] == pytest.approx(round(true * 1.03 + 0.6, 1), abs=0.005)
        assert res["n"] == 3
        assert res["source_v"] == 152
        assert page.result_label.text() == t(
            "cal.Wiz_stitch_result", low=f"{res['dev_low_ma']:.3f}",
            high=f"{res['dev_high_ma']:.3f}",
            delta=f"{res['dev_high_ma'] - res['dev_low_ma']:+.3f}", n=3)
        assert page.validatePage()

    def test_result_page_takes_its_offset_from_the_stitch(self):
        """The 200 mA calibration meets the 20 mA calibration at the seam;
        a two-point fit alone would not."""
        cal = CalibrationData()
        cal.set_channel("ia_low", "read", 1 / 0.95, -0.5 / 0.95)   # the 20 mA range already calibrated
        wizard, client = self._wizard(cal=cal)
        prep, low, high, stitch, result = (wizard.page(i) for i in wizard.pageIds())
        prep.resistor_spin.setValue(client.R_OHM)
        for page in (low, high):
            page.initializePage()
            page.ref_voltmeter_radio.setChecked(True)
            page._do_measure()
            page.meter_spin.setValue(float(client.setpoints["Ua"]))
            page.cleanupPage()
            assert page.validatePage(), page.dev_label.text()
        stitch.initializePage()
        stitch._run()
        assert stitch.validatePage()
        result.initializePage()
        assert result._ok, result.result_label.text()
        res = stitch.result()
        seam_low = cal.apply_read("ia", res["dev_low_ma"], ia_range=IA_RANGE_20MA)
        assert result.gain * res["dev_high_ma"] + result.offset == (
            pytest.approx(seam_low, abs=5e-7))
        # the two-point offset would have put the seam elsewhere
        two_point_gain, two_point_offset = CalibrationData.compute_two_point(
            low.ref_current_ma(), high.ref_current_ma(), low.dev_reading, high.dev_reading)
        assert result.gain == pytest.approx(two_point_gain)
        assert result.offset != pytest.approx(two_point_offset, abs=0.005)
        q = result._quality
        assert q["stitch"]["on_low_range_ma"] == pytest.approx(seam_low)
        assert q["stitch"]["step_removed_ma"] == (
            pytest.approx((two_point_gain * res["dev_high_ma"] + two_point_offset) - seam_low))
        assert t("cal.Wiz_read_result_stitched", gain=f"{result.gain:.6f}",
                 offset=f"{result.offset:+.4f}", unit="mA",
                 step=f"{q['stitch']['step_removed_ma']:+.3f}") in result.result_label.text()
        # writes the stitched offset
        assert result.validatePage()
        ch = cal.get_channel("ia_high", "read")
        assert ch.offset == pytest.approx(result.offset)
        assert ch.quality["stitch"]["n"] == 3

    def test_skipping_the_stitch_keeps_the_two_point_offset(self):
        wizard, client = self._wizard()
        prep, low, high, stitch, result = (wizard.page(i) for i in wizard.pageIds())
        prep.resistor_spin.setValue(client.R_OHM)
        for page in (low, high):
            page.initializePage()
            page.ref_voltmeter_radio.setChecked(True)
            page._do_measure()
            page.meter_spin.setValue(float(client.setpoints["Ua"]))
            page.cleanupPage()
            assert page.validatePage()
        stitch.initializePage()
        assert not stitch.validatePage()  # neither run nor skipped
        assert stitch.result_label.text() == t("cal.Wiz_stitch_required")
        stitch.skip_cb.setChecked(True)
        assert stitch.validatePage()
        assert stitch.result() is None
        result.initializePage()
        two_point_gain, two_point_offset = CalibrationData.compute_two_point(
            low.ref_current_ma(), high.ref_current_ma(), low.dev_reading, high.dev_reading)
        assert result.offset == pytest.approx(two_point_offset)
        assert "stitch" not in result._quality
        assert result.result_label.text() == t("cal.Wiz_read_result", gain=f"{result.gain:.6f}",
                                               offset=f"{result.offset:+.4f}", unit="mA")

    def test_a_range_that_does_not_hold_refuses_the_stitch(self):
        client = _HysteresisClient(hold_range=False)     # memoryless: the stitch current reads on the 20 mA range both times
        wizard, _ = self._wizard(client=client)
        page = wizard.page(wizard.pageIds()[3])
        page.initializePage()
        page._run()
        assert page.result() is None
        assert page.result_label.text() == (
            t("cal.Wiz_stitch_wrong_range", range=t("cal.Ia_range_200"), n=3, total=3))
        assert not page.validatePage()

    def test_a_20ma_side_that_does_not_hold_refuses_the_stitch(self):
        """A tester that stays on the 200 mA range during the approach (no
        switch-down) must be refused on the FIRST burst, not averaged."""
        client = _HysteresisClient()
        client.ia_range_for = lambda reported_ma: IA_RANGE_200MA      # range memory stuck high
        wizard, _ = self._wizard(client=client)
        page = wizard.page(wizard.pageIds()[3])
        page.initializePage()
        page._run()
        assert page.result() is None
        assert page.result_label.text() == (
            t("cal.Wiz_stitch_wrong_range", range=t("cal.Ia_range_20"), n=3, total=3))
        assert not page.validatePage()
        # the sequence stopped after the first burst: no excursion above the band
        assert ("Ua", 197) not in client.set_log

    def test_skip_after_a_taken_stitch_discards_it(self):
        wizard, client = self._wizard()
        page = wizard.page(wizard.pageIds()[3])
        page.initializePage()
        page._run()
        assert page.result() is not None
        page.skip_cb.setChecked(True)
        assert page.result() is None  # the box wins over a taken stitch
        assert page.validatePage()
        page.skip_cb.setChecked(False)
        assert page.result() is not None

    def test_write_guard_blocks_the_sequence(self):
        client = _HysteresisClient()
        wizard = CalibrationWizard(client, CalibrationData(), "ia_high", cal_samples=3,
                                   cal_interval_ms=0, resistor_ohm=_HysteresisClient.R_OHM,
                                   resistor_w=25.0, write_guard=lambda: False)
        page = wizard.page(wizard.pageIds()[3])
        client.set_log.clear()
        page._run()
        assert client.set_log == []
        assert page.result() is None
        assert page.status_label.text() == t("msg.Hw_busy")

    def test_reentrant_run_is_ignored(self):
        wizard, client = self._wizard()
        page = wizard.page(wizard.pageIds()[3])
        page._measuring = True
        page._run()
        assert client.set_log == []
        page._measuring = False

    def test_intro_names_the_stitch_point_and_warns_about_an_uncalibrated_20ma_range(self):
        wizard, client = self._wizard()
        page = wizard.page(wizard.pageIds()[3])
        with patch("time.sleep"):
            page.initializePage()
        assert page.intro_label.text() == t("cal.Wiz_stitch_intro", i="15.4", v="152")
        assert page.hint_label.text() == t("cal.Wiz_stitch_low_uncalibrated")
        cal = CalibrationData()
        cal.set_channel("ia_low", "read", 1.0, 0.0)
        wizard, _ = self._wizard(cal=cal)
        page = wizard.page(wizard.pageIds()[3])
        with patch("time.sleep"):
            page.initializePage()
        assert page.hint_label.text() == ""
