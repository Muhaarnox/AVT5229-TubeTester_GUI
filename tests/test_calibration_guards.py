"""Calibration and reset: UI-path correctness.

Pins:
- manual coefficient input outside GAIN/OFFSET_BOUNDS asks
  for confirmation (default No blocks the write, Yes is an expert
  override);
- ``prompt_save_if_dirty`` returns False on a failed save
  (a failure != 'changes may be lost');
- the wizard refuses an ia_low/ia_high calibration measurement
  whose samples did not come from the range being calibrated (firmware
  ``?Rg;`` flag of every sample, not the current value);
- ResetWorker honestly performs ``ug1_settle_s`` after
  setting the cutoff Ug1 (used to be a dead parameter).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.constants import IA_RANGE_20MA, IA_RANGE_200MA
from lm19.protocol import encode_ug1
from lm19.config import load_device_limits
from app.hw_ownership import HW_BUSY_HEALTH
from tests._fake_device import obey_every_command


@pytest.fixture(autouse=True)
def _obeyed(monkeypatch: pytest.MonkeyPatch) -> None:
    obey_every_command(monkeypatch)


def _make_tab(qapp):
    from app.calibration_tab import CalibrationTab
    client = MagicMock()
    client.is_open.return_value = True
    cal = CalibrationData()
    tab = CalibrationTab(
        get_client=lambda: client,
        get_calibration=lambda: cal,
        app_config=AppConfig(),
        get_write_locked=lambda: False,
        get_hw_busy=lambda: None,
    )
    return tab, cal


def _select_read_channel(tab, channel: str = "ua") -> None:
    """Select the given READ row in the coefficients table."""
    from app.calibration_tab import _CHANNEL_ROWS
    tab.coeff_table.setCurrentCell(_CHANNEL_ROWS.index((channel, "read")), 0)


# ── manual bounds validation ─────────────────────────────────────────

class TestManualBoundsValidation:

    def test_out_of_bounds_declined_not_stored(self, qapp, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        tab, cal = _make_tab(qapp)
        _select_read_channel(tab, "ua")
        tab.gain_spin.setValue(1.45)  # far outside 0.8–1.2
        asked = {}
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **k: asked.setdefault(
                "v", QMessageBox.StandardButton.No)))
        tab._apply_manual()
        assert asked, "out-of-bounds apply must ask"
        assert cal.get_channel("ua", "read").is_default(), \
            "declined out-of-bounds coefficients must NOT be stored"

    def test_out_of_bounds_confirmed_stores(self, qapp, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        tab, cal = _make_tab(qapp)
        _select_read_channel(tab, "ua")
        tab.gain_spin.setValue(1.45)
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
        tab._apply_manual()
        assert cal.get_channel("ua", "read").gain == pytest.approx(1.45)

    def test_in_bounds_applies_without_dialog(self, qapp, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        tab, cal = _make_tab(qapp)
        _select_read_channel(tab, "ua")
        tab.gain_spin.setValue(1.05)
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **k: pytest.fail("no dialog expected")))
        tab._apply_manual()
        assert cal.get_channel("ua", "read").gain == pytest.approx(1.05)


# ── the window that closes ───────────────────────────────────────────

class TestTheWindowClosesOverAnUnsavedCalibration:
    """It closed without a word, and the work of the wizard was gone: the
    question was written, translated, and asked by nobody."""

    @pytest.fixture
    def changed(self, window, stores, monkeypatch):
        window.show()
        tab = window.calibration_tab
        _select_read_channel(tab, "ua")
        tab.gain_spin.setValue(1.05)
        tab._apply_manual()
        monkeypatch.setattr("app.calibration_tab.calibration_path", lambda: stores / "saved.json")
        return window

    @pytest.mark.parametrize("answer, closed, saved", [
        ("Save", True, True), ("Discard", True, False), ("Cancel", False, False)])
    def test_asks(self, changed, stores, monkeypatch, answer, closed, saved):
        from PySide6.QtWidgets import QMessageBox
        asked = []
        monkeypatch.setattr(QMessageBox, "exec", lambda box: asked.append((
            box.text(), box.defaultButton().text(), box.button(QMessageBox.StandardButton.Discard).text())) or
            getattr(QMessageBox.StandardButton, answer))
        # (what is asked of the run and of the heater stands from then on)
        after = []
        monkeypatch.setattr(changed, "_may_close", lambda: after.append(len(asked)) or True)
        assert changed.close() is closed
        # (in some languages the third of Qt's own words is "Reject")
        one_that_saves = QMessageBox(QMessageBox.Icon.Question, "", "", QMessageBox.StandardButton.Save)
        assert asked == [(t("cal.Unsaved_msg"), one_that_saves.buttons()[0].text(), t("msg.Do_not_save"))]
        assert after == ([1] if closed else [])
        assert (stores / "saved.json").exists() is saved

    def test_of_one_that_is_saved_nothing_is_asked(self, window, monkeypatch):
        window.show()
        monkeypatch.setattr(window, "_may_close", lambda: True)
        assert window.close()


# ── honest prompt_save_if_dirty ──────────────────────────────────────

class TestPromptSaveHonesty:

    def test_failed_save_returns_false(self, qapp, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        tab, cal = _make_tab(qapp)
        # make it dirty
        _select_read_channel(tab, "ua")
        tab.gain_spin.setValue(1.05)
        tab._apply_manual()
        assert tab.has_unsaved_changes()
        monkeypatch.setattr(QMessageBox, "exec", lambda _box: QMessageBox.StandardButton.Save)
        monkeypatch.setattr(
            QMessageBox, "warning", staticmethod(lambda *a, **k: None))
        monkeypatch.setattr(
            CalibrationData, "save",
            lambda self, path: (_ for _ in ()).throw(OSError("disk full")))
        assert tab.prompt_save_if_dirty() is False

    def test_successful_save_returns_true(self, qapp, monkeypatch, tmp_path):
        from PySide6.QtWidgets import QMessageBox
        import app.calibration_tab as ct
        tab, cal = _make_tab(qapp)
        _select_read_channel(tab, "ua")
        tab.gain_spin.setValue(1.05)
        tab._apply_manual()
        monkeypatch.setattr(QMessageBox, "exec", lambda _box: QMessageBox.StandardButton.Save)
        monkeypatch.setattr(ct, "calibration_path",
                            lambda: tmp_path / "calibration.json")
        assert tab.prompt_save_if_dirty() is True
        assert (tmp_path / "calibration.json").exists()


# ── wizard current-range check ───────────────────────────────────────

class TestWizardCurrentRange:
    """The range flag of each sample decides, not the value: 16 mA is a
    legal reading on both ranges (hysteresis band 14.7–16.5 mA)."""

    IA_RAW = 1600  # 16.00 mA on the wire, inside the hysteresis band
    N = 3

    def _page(self, qapp, channel: str):
        from app.calibration_measure_pages import CurrentMeasurePage
        client = MagicMock()
        client.is_open.return_value = True
        client.get_param.return_value = 500          # Ig2 = 5.00 mA
        page = CurrentMeasurePage(
            client, channel, source_ch="ua", point=0,
            title="t", unit="mA", cal_samples=self.N, cal_interval_ms=1,
            get_resistor=lambda: 10_000.0, calibration=CalibrationData(), write_guard=lambda: True)
        page.meter_spin.setValue(100.0)
        return page, client

    @pytest.mark.parametrize("channel,flag,ok", [
        ("ia_low", IA_RANGE_20MA, True),
        ("ia_low", IA_RANGE_200MA, False),
        ("ia_high", IA_RANGE_200MA, True),
        ("ia_high", IA_RANGE_20MA, False),
    ])
    def test_measurement_accepted_only_from_the_calibrated_range(
            self, qapp, channel, flag, ok):
        page, client = self._page(qapp, channel)
        client.get_ia_real.return_value = (self.IA_RAW, flag)
        page._do_measure()
        assert bool(page.dev_stats) is ok
        assert client.get_ia_real.call_count == self.N
        assert page.validatePage() is ok
        if ok:
            assert page.dev_stats["mean"] == pytest.approx(16.0)
            assert page.dev_stats["n"] == self.N
        else:
            # the refusal names the counts and the range the slot is fitted on
            from app.calibration_wire import IA_RANGE_LABEL_KEYS
            expected = IA_RANGE_20MA if channel == "ia_low" else IA_RANGE_200MA
            assert page.dev_label.text() == t(
                "cal.Wiz_current_wrong_range", channel=channel, wrong=self.N,
                n=self.N, range=t(IA_RANGE_LABEL_KEYS[expected]))

    def test_one_sample_from_the_other_range_refuses_the_whole_measurement(
            self, qapp):
        page, client = self._page(qapp, "ia_low")
        client.get_ia_real.side_effect = [
            (self.IA_RAW, IA_RANGE_20MA), (self.IA_RAW, IA_RANGE_200MA),
            (self.IA_RAW, IA_RANGE_20MA)]
        page._do_measure()
        assert page.dev_stats == {}
        assert page.dev_label.text() == t(
            "cal.Wiz_current_wrong_range", channel="ia_low", wrong=1, n=self.N,
            range=t("cal.Ia_range_20"))

    def test_failed_remeasure_drops_the_previous_statistics(self, qapp):
        page, client = self._page(qapp, "ia_low")
        client.get_ia_real.return_value = (self.IA_RAW, IA_RANGE_20MA)
        page._do_measure()
        assert page.dev_stats
        client.get_ia_real.return_value = (self.IA_RAW, IA_RANGE_200MA)
        page._do_measure()
        assert page.dev_stats == {}, "stale stats would let Next advance"

    def test_ig2_has_no_range_gate_and_does_not_use_the_ia_read(self, qapp):
        page, client = self._page(qapp, "ig2")
        page._do_measure()
        assert page.dev_stats["mean"] == pytest.approx(5.0)
        client.get_ia_real.assert_not_called()
        assert page.validatePage() is True

    def test_live_label_names_the_range_of_an_ia_reading(self, qapp):
        page, client = self._page(qapp, "ia_high")
        client.get_ia_real.return_value = (12345, IA_RANGE_200MA)
        page._poll_live()
        assert page.live_label.text() == t(
            "cal.Wiz_live_value_range", value="123.450", unit="mA",
            range=t("cal.Ia_range_200"))

    def test_reference_current_follows_voltmeter_and_resistor(self, qapp):
        page, _ = self._page(qapp, "ia_low")
        page.meter_spin.setValue(150.0)
        assert page.ref_current_ma() == pytest.approx(15.0)
        assert page.ref_label.text() == t(
            "cal.Wiz_ref_current", value="15.000", unit="mA")


# ── wizard launch: one resistor serves the three current channels ────

class TestWizardResistorMemory:

    def _launch(self, tab, monkeypatch, returned_resistor, returned_w=None):
        import app.calibration_wizard as wizard_mod
        seen = {}

        class _FakeWizard:
            def __init__(self, **kwargs):
                seen.update(kwargs)

            def exec(self):
                return 0

            def resistor_ohm(self):
                return returned_resistor

            def resistor_w(self):
                return returned_w

            def deleteLater(self):
                """(it holds nothing)"""

        monkeypatch.setattr(wizard_mod, "CalibrationWizard", _FakeWizard)
        tab._start_wizard()
        return seen

    def test_last_entered_resistor_is_offered_again(self, qapp, monkeypatch):
        tab, _ = _make_tab(qapp)
        _select_read_channel(tab, "ia_low")
        first = self._launch(tab, monkeypatch, returned_resistor=9_840.0, returned_w=25.0)
        # (nothing entered yet, and nothing offered for it)
        assert first["resistor_ohm"] == first["resistor_w"] == 0.0
        _select_read_channel(tab, "ia_high")
        second = self._launch(tab, monkeypatch, returned_resistor=9_840.0, returned_w=25.0)
        assert second["resistor_ohm"] == 9_840.0      # remembered across launches
        assert second["resistor_w"] == 25.0

    @pytest.mark.parametrize("channel, returned", (
        ("ua", None),           # (the wizard of a voltage has no resistor)
        ("ia_low", 0.0)))       # (closed with the field emptied)
    def test_a_wizard_without_a_resistor_does_not_clear_the_memory(
            self, qapp, monkeypatch, channel, returned):
        tab, _ = _make_tab(qapp)
        tab._wizard_resistor_ohm = 4_700.0
        tab._wizard_resistor_w = 50.0
        _select_read_channel(tab, channel)
        self._launch(tab, monkeypatch, returned_resistor=returned)
        assert tab._wizard_resistor_ohm == 4_700.0
        assert tab._wizard_resistor_w == 50.0

    @pytest.mark.parametrize("locked, busy, may", [
        (False, None, True), (True, None, False), (False, HW_BUSY_HEALTH, False)],
        ids=["nobody drives the tester", "after an emergency stop", "under a run"])
    def test_it_asks_whether_it_may_write_before_each_page(
            self, qapp, monkeypatch, locked, busy, may):
        """The wizard stands open while the window behind it goes on: what
        stops the tester or takes it over there is asked for anew."""
        tab, _ = _make_tab(qapp)
        _select_read_channel(tab, "ia_low")
        seen = self._launch(tab, monkeypatch, returned_resistor=None)
        assert seen["write_guard"]() is True
        tab.get_write_locked, tab.get_hw_busy = (lambda: locked), (lambda: busy)
        assert seen["write_guard"]() is may

    @pytest.mark.parametrize("configured, given", (
        (20, 100), (99, 100), (100, 100), (200, 200), (1000, 1000)))
    def test_the_tester_is_not_read_faster_than_it_measures(
            self, qapp, monkeypatch, configured, given):
        """A new reading comes every 0.1 s: asked at 20 ms it gave the same
        one five times, and an output on its way stood still."""
        tab, _ = _make_tab(qapp)
        tab.app_config.cal_measure_interval_ms = configured
        _select_read_channel(tab, "ia_low")
        seen = self._launch(tab, monkeypatch, returned_resistor=None)
        assert seen["cal_interval_ms"] == given


@pytest.mark.parametrize("channel, limit", [
    ("ua", "ua_max"), ("ug1", "ug1_max"), ("ug2", "ug2_max"), ("uh", "uh_max"), ("ih", "ih_max")])
def test_a_test_value_goes_to_what_the_tester_gives_and_no_further(qapp, monkeypatch, channel, limit):
    # (of a tester that gives something else on every channel)
    gives = {name: round(0.9 * value - 0.1 * number, 1)
             for number, (name, value) in enumerate(load_device_limits().items())}
    assert len(set(gives.values())) == len(gives)
    monkeypatch.setattr("app.calibration_tab.load_device_limits", lambda: gives)
    tab, _ = _make_tab(qapp)
    _select_read_channel(tab, channel)
    assert (tab.test_spin.minimum(), tab.test_spin.maximum()) == (0.0, pytest.approx(gives[limit], abs=0.05))


# ── ResetWorker settle ───────────────────────────────────────────────

# the most negative bias the tester gives: the cutoff a reset leaves
_CUTOFF_V = -24.0

class TestResetWorkerSettle:

    def _worker(self, settle: float):
        from app.workers import ResetWorker
        client = MagicMock()
        client.is_open.return_value = True
        w = ResetWorker(client, ug1_value=_CUTOFF_V, ug1_settle_s=settle)
        return w, client

    def test_settle_executed_after_ug1(self, qapp):
        """The bias is given its settle right after the grid is set to
        it, before the anode goes."""
        w, client = self._worker(0.25)
        done_in_order = []
        client.set_param.side_effect = (
            lambda name, value, *args, **kwargs: done_in_order.append((name, value)))
        w.msleep = lambda ms: done_in_order.append(("sleep", ms))  # no real sleep
        done = []
        w.over.connect(lambda: done.append(True))
        w.run()
        grid = done_in_order.index(("Ug1", encode_ug1(_CUTOFF_V)))
        assert done_in_order[grid + 1] == ("sleep", 250), done_in_order
        assert [entry for entry in done_in_order if entry[0] == "sleep"] == [("sleep", 250)]
        assert done

    def test_zero_settle_no_sleep(self, qapp):
        w, client = self._worker(0.0)
        slept = []
        w.msleep = slept.append
        w._execute()
        assert slept == []
