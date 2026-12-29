"""End to end: Calibration tab → real wizard on a fake tester → fitted
coefficients in the shared CalibrationData → Save → Load.

The fake tester has a known linear distortion of its 20 mA range, so the
expected fit is arithmetic, and it only speaks the surface the application
uses (``set_param`` / ``get_param`` / ``get_ia_real``). Both references of
the current pages are driven: the typed voltmeter and the tester's own
calibrated Ua.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from PySide6.QtCore import QEvent

from lm19.app_config import AppConfig
from lm19.calibration import (
    REFERENCE_DEVICE,
    REFERENCE_VOLTMETER,
    CalibrationData,
)
from lm19.constants import IA_RANGE_20MA, IA_RANGE_200MA
from tests._fake_device import (  # one threshold for every fake
    FAKE_IA_RANGE_UP_MA as RANGE_UP_MA, FreeWire, IaRangeHysteresis, snapshot_from_params,
)

R_OHM = 9_840.0
R_W = 10.0
# 20 mA range of the fake: reads 0.95 × true + 0.5 mA → the READ fit must
# come out as gain 1/0.95, offset −0.5/0.95.
DEV_GAIN, DEV_OFFSET_MA = 0.95, 0.5
EXP_GAIN, EXP_OFFSET = 1.0 / DEV_GAIN, -DEV_OFFSET_MA / DEV_GAIN


class _FakeTester(FreeWire):
    """Resistor R_OHM between anode and cathode; Ua reads back exactly."""

    def __init__(self) -> None:
        self.setpoints = {"Ua": 0, "Ug2": 0, "Ug1": 2400, "Uh": 0, "Ih": 0}
        self.set_log: list = []

    def is_open(self) -> bool:
        return True

    def set_param(self, name: str, value: int) -> None:
        self.setpoints[name] = value
        self.set_log.append((name, value))

    def _true_ma(self) -> float:
        return self.setpoints["Ua"] / R_OHM * 1000.0

    def get_param(self, name: str, real: bool = False) -> int:
        if name == "Ua":
            return self.setpoints["Ua"]
        if name == "Er":
            return 0
        return self.setpoints.get(name, 0)

    def ask_setpoint(self, name: str) -> int:
        return self.get_param(name)

    def get_ia_real(self):
        true = self._true_ma()
        if true >= RANGE_UP_MA:
            return int(round(true * 100.0)), IA_RANGE_200MA
        return int(round((true * DEV_GAIN + DEV_OFFSET_MA) * 100.0)), IA_RANGE_20MA

    def get_snapshot(self):
        return snapshot_from_params(self)


def _tab(qapp, tester, cal):
    from app.calibration_tab import CalibrationTab
    return CalibrationTab(
        get_client=lambda: tester,
        get_calibration=lambda: cal,
        app_config=AppConfig(),
        get_write_locked=lambda: False,
        get_hw_busy=lambda: None,
    )


def _select(tab, channel: str) -> None:
    from app.calibration_tab import _CHANNEL_ROWS
    tab.coeff_table.setCurrentCell(_CHANNEL_ROWS.index((channel, "read")), 0)


def _drive_pages(wizard, reference: str) -> int:
    """What a user does with the wizard, page by page; returns the dialog code."""
    prep, low, high, result = (wizard.page(i) for i in wizard.pageIds())
    prep.resistor_spin.setValue(R_OHM)
    prep.power_spin.setValue(R_W)
    assert prep.validatePage(), prep.problem_label.text()
    for page in (low, high):
        page.initializePage()
        if reference == REFERENCE_VOLTMETER:
            page.ref_voltmeter_radio.setChecked(True)
        page._do_measure()
        if reference == REFERENCE_VOLTMETER:
            # the "voltmeter" reads the true voltage: the fake's Ua is exact
            page.meter_spin.setValue(float(wizard.client.get_param("Ua", real=True)))
        page.cleanupPage()
        assert page.validatePage(), page.dev_label.text()
        assert page.reference_source() == reference
    result.initializePage()
    assert result._ok, result.result_label.text()
    assert result.validatePage()
    wizard.done(1)
    return 1


@pytest.mark.parametrize("reference", [REFERENCE_VOLTMETER, REFERENCE_DEVICE])
def test_tab_wizard_fit_save_load_round_trip(qapp, monkeypatch, tmp_path, reference):
    import app.calibration_tab as ct
    import app.calibration_wizard as wizard_mod
    tester = _FakeTester()
    cal = CalibrationData()
    if reference == REFERENCE_DEVICE:
        cal.set_channel("ua", "read", 1.0, 0.0)     # Ua calibrated (and exact)
    tab = _tab(qapp, tester, cal)
    _select(tab, "ia_low")

    monkeypatch.setattr(wizard_mod.CalibrationWizard, "exec",
                        lambda self: _drive_pages(self, reference))
    monkeypatch.setattr(ct, "calibration_path", lambda: tmp_path / "calibration.json")
    with patch("time.sleep"):
        tab._start_wizard()

    # the shared calibration object carries the fit the fake implies
    ch = cal.get_channel("ia_low", "read")
    # the fake quantizes its wire value to 0.01 mA — hence the tolerance
    assert ch.gain == pytest.approx(EXP_GAIN, rel=2e-3)
    assert ch.offset == pytest.approx(EXP_OFFSET, abs=0.02)
    assert ch.quality["load_resistor_ohm"] == R_OHM
    assert ch.quality["load_resistor_w"] == R_W
    assert ch.quality["low_point"]["reference"] == reference
    assert ch.quality["high_point"]["reference"] == reference
    # the points sat where the rule puts them for R (5 / 13 mA)
    assert ch.quality["low_point"]["ref"] == pytest.approx(5.0, abs=0.1)
    assert ch.quality["high_point"]["ref"] == pytest.approx(13.0, abs=0.1)
    # the tab remembers the resistor and its rating for the next current channel
    assert tab._wizard_resistor_ohm == R_OHM
    assert tab._wizard_resistor_w == R_W
    # outputs were driven and returned to the safe state by done()
    assert ("Ug1", 0) in tester.set_log
    assert tester.set_log[-2:] == [("Ug1", 2400), ("Ua", 0)]

    # the corrected reading now equals the true current, by the GUI path
    raw, rg = tester.get_ia_real()
    assert rg == IA_RANGE_20MA
    tester.set_param("Ua", 100)
    raw, rg = tester.get_ia_real()
    assert cal.apply_read("ia", raw / 100.0, ia_range=rg) == pytest.approx(
        100.0 / R_OHM * 1000.0, abs=0.02)

    # Save → Load keeps coefficients and the quality record
    assert tab._save() is True
    loaded = CalibrationData.load(tmp_path / "calibration.json")
    lch = loaded.get_channel("ia_low", "read")
    assert lch.gain == pytest.approx(ch.gain)
    assert lch.offset == pytest.approx(ch.offset)
    assert lch.quality["low_point"]["reference"] == reference
    assert lch.quality["load_resistor_ohm"] == R_OHM
    assert lch.quality["load_resistor_w"] == R_W
    assert loaded.get_channel("ia_high", "read").is_default()


def test_device_reference_is_refused_until_ua_is_calibrated(qapp, monkeypatch):
    """With an uncalibrated Ua the wizard offers no device reference — the
    page lands on the voltmeter and says why."""
    import app.calibration_wizard as wizard_mod
    tester = _FakeTester()
    cal = CalibrationData()
    seen = {}

    def inspect(self):
        low = self.page(self.pageIds()[1])
        seen["device_enabled"] = low.ref_device_radio.isEnabled()
        seen["reference"] = low.reference_source()
        seen["hint"] = low.ref_hint_label.text()
        self.done(0)
        return 0

    monkeypatch.setattr(wizard_mod.CalibrationWizard, "exec", inspect)
    tab = _tab(qapp, tester, cal)
    _select(tab, "ia_low")
    with patch("time.sleep"):
        tab._start_wizard()
    assert seen == {"device_enabled": False, "reference": REFERENCE_VOLTMETER,
                    "hint": seen["hint"]} and seen["hint"]


@pytest.mark.parametrize("answer", [0, 1])
def test_a_wizard_that_is_closed_is_gone(qapp, monkeypatch, answer):
    """A child of the tab, every one of them stayed there with its pages and
    its timers till the end of the program."""
    import app.calibration_wizard as wizard_mod
    monkeypatch.setattr(wizard_mod.CalibrationWizard, "exec", lambda self: answer)
    tab = _tab(qapp, _FakeTester(), CalibrationData())
    _select(tab, "ua")
    with patch("time.sleep"):
        tab._start_wizard()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert tab.findChildren(wizard_mod.CalibrationWizard) == []


def test_measurement_file_keeps_the_range_tag(stores):
    """A scan point's ``ia_range`` survives save → load of the measurement
    file (optional key, no schema bump)."""
    import lm19.measurements as m
    (stores / "config").mkdir()
    meas = {"timestamp": "2026-10-04T20:00:00", "tube_type": "EL84", "lamp_id": "e2e",
            "name": "range", "points": [
                {"ua": 100.0, "ug1": -2.0, "ia": 16.0, "ia_range": IA_RANGE_200MA},
                {"ua": 50.0, "ug1": -2.0, "ia": 5.0}]}
    m.save_measurement("EL84", "e2e", meas)
    loaded = [e["data"] for e in m.list_measurement_entries()]
    assert len(loaded) == 1
    pts = loaded[0]["points"]
    assert pts[0]["ia_range"] == IA_RANGE_200MA
    assert "ia_range" not in pts[1]


def test_scan_across_the_range_switch_uses_the_fitted_calibration(stores):
    """Measure-tab path after calibration: run_scan on the fake tester across
    the 20 → 200 mA switch, every point calibrated by its own range flag,
    saved and reloaded with the ``ia_range`` tag."""
    import lm19.measurements as m
    from lm19.scan import ScanRange, ScanSettings, run_scan
    tester = _FakeTester()
    cal = CalibrationData()
    cal.set_channel("ia_low", "read", EXP_GAIN, EXP_OFFSET)   # the wizard's result
    settings = ScanSettings(
        ua=ScanRange(100, 220, 40), ug1=ScanRange(-2.0, -2.0, 0),
        ug2=ScanRange(0, 0, 0), uh=0.0, ih=0.0, is_triode=True,
        ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0, ua_tolerance=1.0, ua_retries=1,
        ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0, ug1_tolerance=999.0, ug1_retries=1,
        ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0, ug2_tolerance=999.0, ug2_retries=1,
        ia_samples=3, calibration=cal, refine_enabled=False,
    )
    with patch("time.sleep"):
        points = run_scan(tester, settings)
    assert [p["ua"] for p in points] == [100.0, 140.0, 180.0, 220.0]
    ranges = [p["ia_range"] for p in points]
    # 10.2 / 14.2 / 18.3 / 22.4 mA: the last two sit above the switch-up of
    # the fake (firmware 1.16.Y.11, 16.5 mA as reported)
    assert ranges == [IA_RANGE_20MA, IA_RANGE_20MA, IA_RANGE_200MA, IA_RANGE_200MA]
    for p in points:
        true_ma = p["ua"] / R_OHM * 1000.0
        assert p["ia"] == pytest.approx(true_ma, abs=0.02), p
    # without the per-range fit the 20 mA points would read 0.95×true + 0.5;
    # at 140 V (14.2 mA) that is 0.2 mA off — the distortion crosses zero
    # near 10 mA, so the 100 V point cannot tell the two apart
    raw_140 = (140.0 / R_OHM * 1000.0) * DEV_GAIN + DEV_OFFSET_MA
    assert abs(points[1]["ia"] - raw_140) > 0.1

    (stores / "config").mkdir()
    m.save_measurement("EL84", "e2e", {"timestamp": "2026-10-04T21:00:00", "tube_type": "EL84",
                                       "lamp_id": "e2e", "name": "scan", "points": points})
    (entry,) = m.list_measurement_entries()
    loaded = entry["points"]
    assert [p["ia_range"] for p in loaded] == ranges


class _HeatingTester(IaRangeHysteresis, _FakeTester):
    """``_FakeTester`` with the firmware's range memory, a 200 mA range that
    reads 1.03·true + 0.6 in tenths, and a load resistor whose value sags
    with the square of the dissipated power (−2 % at 8.5 W, the top point;
    −0.2 % at the stitch current) like a small bench resistor. The wizard's
    reference current uses the nominal value, so it is low at the hot top
    point: the two-point fit of the 200 mA range then extrapolates to the
    seam with an error that only the stitch removes (its two readings share
    the power, so the resistor's value cancels)."""

    HIGH_GAIN, HIGH_OFFSET_MA = 1.03, 0.6
    HEAT_PER_W2 = 0.0003

    def true_ma_at(self, ua: float) -> float:
        p_w = ua * ua / R_OHM
        return ua / (R_OHM * (1.0 - self.HEAT_PER_W2 * p_w * p_w)) * 1000.0

    def _true_ma(self) -> float:
        return self.true_ma_at(self.setpoints["Ua"])

    def set_param(self, name: str, value: int) -> None:
        super().set_param(name, value)
        if name == "Ua":
            # the firmware decides the range at every frame, read or not
            self.ia_range_for(self._true_ma() * DEV_GAIN + DEV_OFFSET_MA)

    def get_ia_real(self):
        true = self._true_ma()
        on_low = true * DEV_GAIN + DEV_OFFSET_MA
        if self.ia_range_for(on_low) == IA_RANGE_200MA:
            return int(round(round(true * self.HIGH_GAIN + self.HIGH_OFFSET_MA, 1) * 100.0)), IA_RANGE_200MA
        return int(round(on_low * 100.0)), IA_RANGE_20MA


def _drive_high_pages(wizard, tester, stitch: bool) -> int:
    prep, low, high, stitch_page, result = (wizard.page(i) for i in wizard.pageIds())
    prep.resistor_spin.setValue(R_OHM)
    prep.power_spin.setValue(25.0)
    assert prep.validatePage(), prep.problem_label.text()
    for page in (low, high):
        page.initializePage()
        page.ref_voltmeter_radio.setChecked(True)
        page._do_measure()
        page.meter_spin.setValue(float(tester.get_param("Ua", real=True)))
        page.cleanupPage()
        assert page.validatePage(), page.dev_label.text()
    stitch_page.initializePage()
    if stitch:
        stitch_page._run()
    else:
        stitch_page.skip_cb.setChecked(True)
    assert stitch_page.validatePage(), stitch_page.result_label.text()
    result.initializePage()
    assert result._ok, result.result_label.text()
    assert result.validatePage()
    wizard.done(1)
    return 1


@pytest.mark.parametrize("stitch", [True, False])
def test_stitch_makes_the_ranges_agree_at_the_seam(qapp, monkeypatch, stitch):
    """Both Ia ranges calibrated through the tab's wizards; the same current
    is then read on each range the way the application reads it (by flag).
    With the stitch the two calibrated values agree; with the two-point fit
    alone the hot high point mis-sets the 200 mA offset."""
    import app.calibration_wizard as wizard_mod
    from lm19.calibration import stitch_voltages
    tester = _HeatingTester()
    cal = CalibrationData()
    tab = _tab(qapp, tester, cal)
    _select(tab, "ia_low")
    monkeypatch.setattr(wizard_mod.CalibrationWizard, "exec",
                        lambda self: _drive_pages(self, REFERENCE_VOLTMETER))
    with patch("time.sleep"):
        tab._start_wizard()
    _select(tab, "ia_high")
    monkeypatch.setattr(wizard_mod.CalibrationWizard, "exec",
                        lambda self: _drive_high_pages(self, tester, stitch))
    with patch("time.sleep"):
        tab._start_wizard()
    high = cal.get_channel("ia_high", "read")
    assert high.calibrated_at is not None
    assert ("stitch" in high.quality) is stitch

    from_below, v_stitch, from_above = stitch_voltages(R_OHM)
    tester._fake_range = IA_RANGE_20MA
    for v in from_below:
        tester.set_param("Ua", v)
    raw, rg = tester.get_ia_real()
    assert rg == IA_RANGE_20MA
    on_low = cal.apply_read("ia", raw / 100.0, ia_range=rg)
    tester.set_param("Ua", from_above[0])
    tester.get_ia_real()                    # the fake's range memory updates on a read
    tester.set_param("Ua", v_stitch)
    raw, rg = tester.get_ia_real()
    assert rg == IA_RANGE_200MA
    on_high = cal.apply_read("ia", raw / 100.0, ia_range=rg)
    # the 20 mA fit carries only the mild heating of its own points
    assert abs(on_low - tester.true_ma_at(v_stitch)) < 0.25
    if stitch:
        assert abs(on_high - on_low) < 0.06, (on_high, on_low)     # the fake's tenths are the residual
    else:
        assert abs(on_high - on_low) > 0.1, (on_high, on_low)
