"""The edit fields of the Calibration tab show what the calibration holds.

Gain, Offset and the meter accuracy of the selected channel were put
into the fields only when a row was selected. The wizard, "Reset all"
and anything else that changed the coefficients of the row already
selected left the fields at the old values: they read as the result,
and "Apply" wrote the old values over the new ones.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QMessageBox

import app.calibration_wizard as calibration_wizard
from app.calibration_tab import _CHANNEL_ROWS, CalibrationTab
from app.ui_theme import CAL_ROW_MANUAL_BG, CAL_ROW_OK_BG
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import REFERENCE_DEVICE, REFERENCE_VOLTMETER, CalibrationData
from tests._fake_device import obey_every_command

# what a wizard leaves behind, and what stood in the fields before it
WIZARD_GAIN, WIZARD_OFFSET = 1.020929, -1.7611
METER_PCT = 0.35
CHANNEL, OTHER_CHANNEL = "ua", "ug2"


@pytest.fixture(autouse=True)
def _obeyed(monkeypatch: pytest.MonkeyPatch) -> None:
    obey_every_command(monkeypatch)


def _tab(qapp) -> Tuple[CalibrationTab, CalibrationData]:
    client = MagicMock()
    client.is_open.return_value = True
    calibration = CalibrationData()
    tab = CalibrationTab(
        get_client=lambda: client,
        get_calibration=lambda: calibration,
        app_config=AppConfig(),
        get_write_locked=lambda: False,
        get_hw_busy=lambda: None,
    )
    return tab, calibration


def _select(tab: CalibrationTab, channel: str,
            direction: str = "read") -> None:
    tab.coeff_table.setCurrentCell(
        _CHANNEL_ROWS.index((channel, direction)), 0)


def _fields(tab: CalibrationTab) -> Tuple[float, float, float]:
    return (tab.gain_spin.value(), tab.offset_spin.value(),
            tab.meter_spin.value())


def _calibrated(calibration: CalibrationData, channel: str = CHANNEL) -> None:
    calibration.set_channel(channel, "read", WIZARD_GAIN, WIZARD_OFFSET)
    calibration.meter_accuracy_pct[channel] = METER_PCT


def _told_by_apply(tab: CalibrationTab, monkeypatch: pytest.MonkeyPatch) -> List[Tuple[str, str]]:
    """What the boxes say when "Apply" is pressed: kind and text."""
    told: List[Tuple[str, str]] = []
    for kind in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(
            lambda _parent, _title, text, _kind=kind: told.append((_kind, text))))
    tab.apply_btn.click()
    return told


def _nothing_to_apply(tab: CalibrationTab, monkeypatch: pytest.MonkeyPatch) -> bool:
    return _told_by_apply(tab, monkeypatch) == [
        ("information", t("cal.Nothing_to_apply", channel=CHANNEL.upper()))]


EXPECTED = (pytest.approx(WIZARD_GAIN), pytest.approx(WIZARD_OFFSET),
            pytest.approx(METER_PCT))


def _untouched(channel: str) -> Tuple[float, float, float]:
    """The fields of a channel nothing has calibrated."""
    return (1.0, 0.0, CalibrationData().meter_accuracy_pct[channel])


UNTOUCHED = _untouched(CHANNEL)


class TestTheFieldsFollowTheCalibration:

    def test_a_redraw_of_the_table_brings_the_fields_along(
        self, qapp,
    ) -> None:
        tab, calibration = _tab(qapp)
        _select(tab, CHANNEL)
        assert _fields(tab) == UNTOUCHED
        _calibrated(calibration)
        tab._refresh_table()
        assert _fields(tab) == EXPECTED

    def test_another_channel_changed_leaves_the_fields(self, qapp) -> None:
        tab, calibration = _tab(qapp)
        _select(tab, CHANNEL)
        _calibrated(calibration, OTHER_CHANNEL)
        tab._refresh_table()
        assert _fields(tab) == UNTOUCHED

    def test_no_row_selected_touches_no_field(self, qapp) -> None:
        tab, calibration = _tab(qapp)
        tab.gain_spin.setValue(1.1)
        _calibrated(calibration)
        tab._refresh_table()
        assert tab.gain_spin.value() == 1.1

    def test_selecting_a_row_shows_its_coefficients(self, qapp) -> None:
        tab, calibration = _tab(qapp)
        _calibrated(calibration)
        _select(tab, OTHER_CHANNEL)
        assert _fields(tab) == _untouched(OTHER_CHANNEL)
        _select(tab, CHANNEL)
        assert _fields(tab) == EXPECTED


class TestThePreviewOfACommand:
    """The coefficients of SET were tried on a reading: of an anode that is
    off they made -0.5 V."""

    @pytest.mark.parametrize("channel, asked, sent", [
        ("ua", 200.0, 200.0 * 0.98 + 1.5), ("ua", 0.0, 0.0), ("ug1", 8.0, -8.0 * 0.98 + 1.5)])
    def test_is_what_goes_to_the_tester(self, qapp, channel: str, asked: float, sent: float) -> None:
        tab, calibration = _tab(qapp)
        calibration.set_channel(channel, "set", 0.98, 1.5)
        _select(tab, channel, "set")
        tab.test_spin.setValue(asked)
        digits = 2 if channel == "ug1" else 1
        shown = -asked if channel == "ug1" else asked
        assert tab.preview_label.text() == t(
            "cal.Preview_command", asked=f"{shown:.{digits}f}", sent=f"{sent:.{digits}f}", unit="V")


    @pytest.mark.parametrize("field, coefficient, result", [("gain_spin", 1.02, "204.0"), ("offset_spin", 3.0, "203.0")])
    def test_that_of_a_reading_goes_with_either_coefficient(
            self, qapp, field: str, coefficient: float, result: str) -> None:
        tab, _calibration = _tab(qapp)
        _select(tab, "ua")
        tab._raw_buffers["ua"].append(200.0)
        getattr(tab, field).setValue(coefficient)
        assert tab.preview_label.text() == t("cal.Preview_result", raw="200.0", result=result, unit="V", n=1)


class _Wizard:
    """Stands for the wizard: calibrates the channel it was opened for."""

    def __init__(self, *, calibration: CalibrationData, channel: str,
                 **_rest: object) -> None:
        self._calibration, self._channel = calibration, channel

    def exec(self) -> bool:
        _calibrated(self._calibration, self._channel)
        return True

    def resistor_ohm(self) -> None:
        return None

    def deleteLater(self) -> None:
        """(it holds nothing)"""


class TestApplyAfterTheWizardKeepsItsResult:

    def test_the_fields_show_the_result_of_the_wizard(
        self, qapp, monkeypatch,
    ) -> None:
        tab, _ = _tab(qapp)
        _select(tab, CHANNEL)
        monkeypatch.setattr(calibration_wizard, "CalibrationWizard", _Wizard)
        tab._start_wizard()
        assert _fields(tab) == EXPECTED

    def test_apply_writes_the_result_back_not_the_old_values(
        self, qapp, monkeypatch,
    ) -> None:
        tab, calibration = _tab(qapp)
        _select(tab, CHANNEL)
        monkeypatch.setattr(calibration_wizard, "CalibrationWizard", _Wizard)
        tab._start_wizard()
        assert _nothing_to_apply(tab, monkeypatch)
        kept = calibration.get_channel(CHANNEL, "read")
        assert (kept.gain, kept.offset) == (
            pytest.approx(WIZARD_GAIN), pytest.approx(WIZARD_OFFSET))
        assert calibration.meter_accuracy_pct[CHANNEL] == pytest.approx(
            METER_PCT)

    def test_reset_all_empties_the_fields(self, qapp, monkeypatch) -> None:
        tab, calibration = _tab(qapp)
        _calibrated(calibration)
        _select(tab, CHANNEL)
        assert _fields(tab)[:2] == EXPECTED[:2]
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
        tab._reset_all()
        assert _fields(tab)[:2] == UNTOUCHED[:2]
        assert _nothing_to_apply(tab, monkeypatch)
        assert calibration.get_channel(CHANNEL, "read").gain == 1.0

    def test_the_result_applied_over_itself_is_no_new_calibration(self, qapp, monkeypatch) -> None:
        """It got the date of today, and "SET is stale: READ was changed
        manually" was said of coefficients nobody had touched."""
        tab, calibration = _tab(qapp)
        _calibrated(calibration)
        calibration.set_channel(CHANNEL, "set", 0.98, 1.7)
        for direction in ("read", "set"):
            calibration.get_channel(CHANNEL, direction).calibrated_at = "2026-06-01"
        _select(tab, CHANNEL)
        assert _nothing_to_apply(tab, monkeypatch)
        assert calibration.get_channel(CHANNEL, "read").calibrated_at == "2026-06-01"
        # ... one that was changed is, and there the SET is of the old one
        tab.gain_spin.setValue(1.03)
        assert _told_by_apply(tab, monkeypatch) == [
            ("information", t("cal.Set_stale_warning", channel=CHANNEL.upper()))]
        assert calibration.get_channel(CHANNEL, "read").gain == pytest.approx(1.03)

    def test_another_meter_alone_is_taken(self, qapp, monkeypatch) -> None:
        tab, calibration = _tab(qapp)
        _calibrated(calibration)
        _select(tab, CHANNEL)
        tab.meter_spin.setValue(1.5)
        assert _told_by_apply(tab, monkeypatch) == []
        assert calibration.meter_accuracy_pct[CHANNEL] == 1.5 and calibration.dirty

    def test_both_ranges_of_the_anode_current(self, qapp, monkeypatch) -> None:
        """The one in the fields has the figures already, the other one not."""
        tab, calibration = _tab(qapp)
        calibration.set_channel("ia_low", "read", 1.01, 0.02)
        _select(tab, "ia_low")
        tab.both_ia_cb.setChecked(True)
        assert _told_by_apply(tab, monkeypatch) == []
        other = calibration.get_channel("ia_high", "read")
        assert (other.gain, other.offset) == (pytest.approx(1.01), pytest.approx(0.02))

    def test_a_row_says_whether_it_was_typed_in_by_hand(self, qapp, monkeypatch) -> None:
        """What was typed in looked like the work of the wizard."""
        tab, calibration = _tab(qapp)
        calibration.set_channel(CHANNEL, "read", WIZARD_GAIN, WIZARD_OFFSET, quality=_made(REFERENCE_VOLTMETER))
        tab._refresh_table()
        row = _CHANNEL_ROWS.index((CHANNEL, "read"))
        assert tab.coeff_table.item(row, 0).background().color() == CAL_ROW_OK_BG
        _select(tab, CHANNEL)
        tab.gain_spin.setValue(1.03)
        assert _told_by_apply(tab, monkeypatch) == []
        assert tab.coeff_table.item(row, 0).background().color() == CAL_ROW_MANUAL_BG

    def test_discarded_it_is_not_said_to_be_modified(self, qapp, monkeypatch) -> None:
        tab, calibration = _tab(qapp)
        _select(tab, CHANNEL)
        tab.gain_spin.setValue(1.02)
        assert _told_by_apply(tab, monkeypatch) == []
        assert t("cal.Status_modified") in tab.status_label.text() and tab.has_unsaved_changes()
        tab.discard_btn.click()
        assert tab.status_label.text() == t("cal.Status_defaults")
        assert not tab.has_unsaved_changes() and not calibration.dirty

    @pytest.mark.parametrize("answer, gain", [(None, WIZARD_GAIN), (QMessageBox.StandardButton.Yes, 1.0)])
    def test_everything_is_reset_by_a_yes_and_not_by_enter(
            self, qapp, monkeypatch, answer: Optional[QMessageBox.StandardButton], gain: float) -> None:
        tab, calibration = _tab(qapp)
        _calibrated(calibration)
        asked: List[str] = []

        def question(_parent: Any, _title: str, text: str, _buttons: Any,
                     enter: QMessageBox.StandardButton = QMessageBox.StandardButton.Yes) -> Any:
            asked.append(text)
            return enter if answer is None else answer

        monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
        tab.reset_all_btn.click()
        assert asked == [t("cal.Reset_all_confirm")]
        assert calibration.get_channel(CHANNEL, "read").gain == pytest.approx(gain)

    def test_discard_brings_back_the_fields_of_the_snapshot(
        self, qapp,
    ) -> None:
        tab, calibration = _tab(qapp)
        _select(tab, CHANNEL)
        tab._snapshot = calibration.snapshot()
        _calibrated(calibration)
        tab._refresh_table()
        assert _fields(tab)[:2] == EXPECTED[:2]
        tab._discard()
        assert _fields(tab)[:2] == UNTOUCHED[:2]


def _made(reference: str, **more: Any) -> Dict[str, Any]:
    """What the wizard keeps of a current it has calibrated: whose voltage
    stood for the two points."""
    return {"low_point": {"reference": reference}, "high_point": {"reference": reference}, **more}


class TestWhatWasCalibratedByThatChannel:
    """The lower range of Ia corrected anew, the step between the ranges was
    back without a word; and so were the currents of a resistor whose voltage
    the tester had measured by its old Ua."""

    STITCH = {"dev_low_ma": 15.42, "dev_high_ma": 15.1, "source_v": 154}

    def _calibrated_currents(self, calibration: CalibrationData, reference: str) -> None:
        calibration.set_channel("ia_low", "read", 1.004, 0.01, quality=_made(reference))
        calibration.set_channel("ia_high", "read", 1.012, -0.2, quality=_made(reference, stitch=self.STITCH))
        calibration.set_channel("ig2", "read", 0.991, 0.03, quality=_made(reference))

    @pytest.mark.parametrize("reference, channel, others", [
        (REFERENCE_VOLTMETER, "ia_low", "IA_HIGH"), (REFERENCE_DEVICE, "ia_low", "IA_HIGH"),
        (REFERENCE_DEVICE, "ua", "IA_LOW, IA_HIGH"), (REFERENCE_DEVICE, "ug2", "IG2"),
        (REFERENCE_VOLTMETER, "ua", ""), (REFERENCE_DEVICE, "ia_high", ""), (REFERENCE_DEVICE, "uh", "")])
    def test_is_named_when_its_coefficients_are_changed_by_hand(
            self, qapp, monkeypatch, reference: str, channel: str, others: str) -> None:
        said = [("information", t("cal.Others_stale", channel=channel.upper(), others=others))] if others else []
        tab, calibration = _tab(qapp)
        self._calibrated_currents(calibration, reference)
        _select(tab, channel)
        tab.gain_spin.setValue(1.02)
        assert _told_by_apply(tab, monkeypatch) == said
        # ... and when they are taken back
        told: List[Tuple[str, str]] = []
        monkeypatch.setattr(QMessageBox, "information",
                            staticmethod(lambda _parent, _title, text: told.append(("information", text))))
        tab.reset_sel_btn.click()
        assert told == said
        # (nothing stands there any more that could be taken back)
        tab.reset_sel_btn.click()
        assert told == said

    def test_the_two_ranges_taken_together_are_not_named_to_each_other(self, qapp, monkeypatch) -> None:
        tab, calibration = _tab(qapp)
        self._calibrated_currents(calibration, REFERENCE_VOLTMETER)
        _select(tab, "ia_low")
        tab.both_ia_cb.setChecked(True)
        tab.gain_spin.setValue(1.02)
        assert _told_by_apply(tab, monkeypatch) == []

    @pytest.mark.parametrize("stood, says", [((1.0, 0.0), True), ((WIZARD_GAIN, WIZARD_OFFSET), False)])
    def test_is_named_after_the_wizard_when_that_made_something_new(
            self, qapp, monkeypatch, stood: Tuple[float, float], says: bool) -> None:
        tab, calibration = _tab(qapp)
        self._calibrated_currents(calibration, REFERENCE_DEVICE)
        calibration.set_channel("ua", "read", *stood)
        calibration.set_channel("ua", "set", 0.98, 1.7)     # (of the wizard too: nothing to say of it)
        _select(tab, "ua")
        monkeypatch.setattr(calibration_wizard, "CalibrationWizard", _Wizard)
        told: List[str] = []
        monkeypatch.setattr(QMessageBox, "information",
                            staticmethod(lambda _parent, _title, text: told.append(text)))
        tab._start_wizard()
        assert told == ([t("cal.Others_stale", channel="UA", others="IA_LOW, IA_HIGH")] if says else [])

    def test_all_of_it_is_told_in_one_box(self, qapp, monkeypatch) -> None:
        tab, calibration = _tab(qapp)
        self._calibrated_currents(calibration, REFERENCE_DEVICE)
        calibration.set_channel("ua", "set", 0.98, 1.7)
        _select(tab, "ua")
        tab.gain_spin.setValue(1.02)
        assert _told_by_apply(tab, monkeypatch) == [("information", "\n\n".join((
            t("cal.Set_stale_warning", channel="UA"),
            t("cal.Others_stale", channel="UA", others="IA_LOW, IA_HIGH"))))]
