"""The simulator's control panel: completeness, wiring and no side effects.

Three kinds of pin here, and the third is the one that catches things. The
completeness pins take their expectations from the source of truth — the
device's channel list, the fault registry, the protocol's error table — so
a thing added there cannot stay out of the panel unnoticed. The wiring pins
spy on the session at the call site, because a widget that respects its
value proves nothing about the handler passing it on. And the state view is
pinned to be an observer: a panel that consumed samples would move the
sequence a scan sees, so a run would depend on whether a window was open.
"""
from __future__ import annotations

import pytest

from lm19.config import load_lamps
from lm19.protocol import ERR_FLAGS, ERR_OVERIA
from lm19.simulator.device import (
    MEASURED_CHANNELS,
    READ_ERROR_SLOTS,
    DeviceLimits,
    VirtualDevice,
)
from lm19.simulator.faults import (
    COMM_FAULT_NONE,
    COMM_FAULT_SILENCE,
    COMM_FAULTS,
    FaultInjection,
)
from lm19.simulator.session import SimulatorSession
from lm19.simulator.tube import (
    SpecimenSpec,
    simulated_tube_types,
    standard_specimens,
)

pytest.importorskip("PySide6")


from app.simulator_panel import (
    COMM_FAULT_ORDER,
    OCCUPANT_EMPTY,
    OCCUPANT_KINDS,
    OCCUPANT_RESISTOR,
    OCCUPANT_TUBE,
    SimulatorPanel,
)
from lm19.simulator.timebase import FAST_SETTLE_SCALE

pytestmark = pytest.mark.usefixtures("qapp")


PENTODE = "EL84"


@pytest.fixture
def panel(qapp):
    own = SimulatorSession()
    dialog = SimulatorPanel(None, own)
    dialog.show()
    yield dialog
    dialog.close()


def _spy(monkeypatch, target, name):
    """Record calls to one method while still letting it happen."""
    calls = []
    real = getattr(target, name)

    def recorder(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(target, name, recorder)
    return calls


class TestCompleteness:
    """Every list in the panel comes from its source of truth."""

    def test_the_read_error_table_covers_the_calibration_slots(self, panel):
        rows = [panel.error_table.verticalHeaderItem(row).text()
                for row in range(panel.error_table.rowCount())]
        assert rows == list(READ_ERROR_SLOTS)
        # Anode current must be split by range, or the stitch page has
        # nothing to find.
        assert "ia_low" in rows and "ia_high" in rows and "ia" not in rows

    def test_the_state_view_covers_every_channel(self, panel):
        assert panel.state_rows() == list(MEASURED_CHANNELS)

    def test_the_fault_list_is_the_registry(self, panel):
        offered = {panel.comm_fault_combo.itemData(i)
                   for i in range(panel.comm_fault_combo.count())}
        assert offered == set(COMM_FAULTS)
        assert offered == set(COMM_FAULT_ORDER)

    def test_every_error_flag_has_a_button(self, panel):
        assert set(panel.error_buttons) == {mask for mask, _a, _k in ERR_FLAGS}

    def test_every_catalogued_type_is_offered(self, panel):
        offered = [panel.tube_combo.itemData(i)
                   for i in range(panel.tube_combo.count())]
        assert offered == simulated_tube_types(load_lamps())

    def test_every_standard_specimen_is_offered(self, panel):
        offered = [panel.preset_combo.itemData(i).specimen_id
                   for i in range(panel.preset_combo.count())]
        assert offered == [s.specimen_id for s in standard_specimens()]

    def test_the_socket_offers_every_kind(self, panel):
        offered = [panel.occupant_combo.itemData(i)
                   for i in range(panel.occupant_combo.count())]
        assert offered == list(OCCUPANT_KINDS)


class TestTheSocketWiring:
    def test_inserting_a_tube_passes_every_field_on(self, panel, monkeypatch):
        """The call site, not the widget: all four fields have to travel."""
        calls = _spy(monkeypatch, panel._session, "insert")
        panel.occupant_combo.setCurrentIndex(
            panel.occupant_combo.findData(OCCUPANT_TUBE))
        panel.tube_combo.setCurrentIndex(panel.tube_combo.findData(PENTODE))
        panel.lamp_id_edit.setText("EL84-042")
        panel.gm_spin.setValue(0.93)
        panel.wear_spin.setValue(0.25)
        panel.anode_balance_spin.setValue(0.88)
        panel._on_insert()

        assert len(calls) == 1, calls
        args, _kwargs = calls[0]
        tube_type, specimen = args[0], args[1]
        assert tube_type == PENTODE
        assert isinstance(specimen, SpecimenSpec)
        assert specimen.specimen_id == "EL84-042"
        assert specimen.gm_scale == pytest.approx(0.93)
        assert specimen.emission_wear == pytest.approx(0.25)
        assert specimen.anode_balance == pytest.approx(0.88)

    def test_a_tube_put_in_by_a_script_is_named_in_the_panel(self, panel):
        """The list holds the tubes of the reference; a script may put one in
        under the name of a reference set, which is not among them."""
        name = "12AX7"
        assert panel.tube_combo.findData(name) < 0
        panel._session.insert(name, SpecimenSpec("X1"))
        panel._load_from_session()
        assert panel.tube_combo.currentData() == name
        count = panel.tube_combo.count()
        panel._load_from_session()
        assert panel.tube_combo.count() == count

    def test_the_identity_reaches_the_instrument(self, panel):
        """What the application stores with a measurement comes from here."""
        panel.occupant_combo.setCurrentIndex(
            panel.occupant_combo.findData(OCCUPANT_TUBE))
        panel.tube_combo.setCurrentIndex(panel.tube_combo.findData(PENTODE))
        panel.lamp_id_edit.setText("EL84-099")
        panel._on_insert()
        panel._session.open_port()
        assert panel._session.device.occupant.lamp_id == "EL84-099"

    def test_a_preset_loads_into_the_fields(self, panel):
        worn = next(s for s in standard_specimens() if s.emission_wear > 0.0)
        panel.preset_combo.setCurrentIndex(
            panel.preset_combo.findText(worn.specimen_id))
        assert panel.lamp_id_edit.text() == worn.specimen_id
        assert panel.gm_spin.value() == pytest.approx(worn.gm_scale)
        assert panel.wear_spin.value() == pytest.approx(worn.emission_wear)

    def test_inserting_a_resistor_passes_its_rating(self, panel, monkeypatch):
        calls = _spy(monkeypatch, panel._session, "insert_resistor")
        panel.occupant_combo.setCurrentIndex(
            panel.occupant_combo.findData(OCCUPANT_RESISTOR))
        panel.resistor_ohm_spin.setValue(6_610.0)
        panel.resistor_w_spin.setValue(50.0)
        panel._on_insert()

        assert len(calls) == 1, calls
        args, kwargs = calls[0]
        assert args[0] == pytest.approx(6_610.0)
        assert args[1] == pytest.approx(50.0)
        # The wizard's rule: the power the user says they have, not a
        # constant — and no drift unless it was asked for.
        assert kwargs["drift_per_w"] == 0.0

    def test_the_drift_is_opt_in(self, panel, monkeypatch):
        calls = _spy(monkeypatch, panel._session, "insert_resistor")
        panel.occupant_combo.setCurrentIndex(
            panel.occupant_combo.findData(OCCUPANT_RESISTOR))
        panel.resistor_drift_checkbox.setChecked(True)
        panel._on_insert()
        assert calls[0][1]["drift_per_w"] > 0.0

    def test_emptying_the_socket_empties_it(self, panel, monkeypatch):
        calls = _spy(monkeypatch, panel._session, "empty_socket")
        panel.occupant_combo.setCurrentIndex(
            panel.occupant_combo.findData(OCCUPANT_EMPTY))
        panel._on_insert()
        assert len(calls) == 1

    def test_the_groups_follow_the_kind(self, panel):
        panel.occupant_combo.setCurrentIndex(
            panel.occupant_combo.findData(OCCUPANT_RESISTOR))
        assert panel.resistor_group.isEnabled()
        assert not panel.tube_group.isEnabled()
        panel.occupant_combo.setCurrentIndex(
            panel.occupant_combo.findData(OCCUPANT_TUBE))
        assert panel.tube_group.isEnabled()
        assert not panel.resistor_group.isEnabled()

    def test_only_published_models_are_offered(self, panel):
        """A named model is never substituted, so it must not be offered."""
        panel.tube_combo.setCurrentIndex(panel.tube_combo.findData(PENTODE))
        offered = [panel.model_combo.itemData(i)
                   for i in range(panel.model_combo.count())]
        assert offered[0] is None, "the first entry is the automatic choice"
        assert offered[1:] == panel._session.models_for(PENTODE)


class TestTheDeviceWiring:
    def test_the_limits_reach_the_session(self, panel, monkeypatch):
        calls = _spy(monkeypatch, panel._session, "set_limits")
        panel.ia_max_spin.setValue(12.5)
        panel.ig2_max_spin.setValue(7.5)
        panel.ih_max_spin.setValue(1.25)
        assert calls, "no limits were applied"
        limits = calls[-1][0][0]
        assert isinstance(limits, DeviceLimits)
        assert limits.ia_max_ma == pytest.approx(12.5)
        assert limits.ig2_max_ma == pytest.approx(7.5)
        assert limits.ih_max_a == pytest.approx(1.25)

    def test_resetting_the_limits_restores_the_configuration(self, panel):
        panel.ia_max_spin.setValue(3.0)
        panel._on_limits_reset()
        assert panel._session.limits.ia_max_ma != 3.0
        assert panel.ia_max_spin.value() == pytest.approx(
            panel._session.limits.ia_max_ma)

    def test_the_timing_reaches_the_session(self, panel, monkeypatch):
        calls = _spy(monkeypatch, panel._session, "configure")
        panel.virtual_clock_checkbox.setChecked(True)
        panel.instant_checkbox.setChecked(True)
        panel.time_scale_spin.setValue(4.0)
        assert calls, "no timing was applied"
        _args, kwargs = calls[-1]
        assert kwargs["virtual_clock"] is True
        assert kwargs["time_scale"] == pytest.approx(4.0)
        assert kwargs["settle_scale"] < 1.0

    def test_a_change_of_pace_reaches_an_instrument_that_is_running(self, panel):
        """And leaves the port of the window on it: the panel said "not
        running" beside an application that was connected."""
        own = panel._session
        own.insert(PENTODE, "L1")
        port, device = own.open_port(), own.device
        panel.instant_checkbox.setChecked(True)
        panel.time_scale_spin.setValue(4.0)
        assert own.device is device and own.open_port() is port
        assert device._settle_scale < 1.0 and port._time_scale == pytest.approx(4.0)

    def test_the_clock_is_chosen_before_the_port_is_opened(self, panel):
        """Ticked under a connected program it left the window beside another
        instrument: "not running", and no fault reached the one spoken with."""
        own = panel._session
        own.insert(PENTODE, "L1")
        assert panel.virtual_clock_checkbox.isEnabled()
        port, device = own.open_port(), own.device
        panel._refresh_state()
        assert not panel.virtual_clock_checkbox.isEnabled()
        panel.virtual_clock_checkbox.click()
        assert own.device is device and not own.virtual_clock
        port.close()
        panel._refresh_state()
        assert panel.virtual_clock_checkbox.isEnabled()

    def test_the_ideal_instrument_is_switched_to(self, panel):
        own = panel._session
        own.insert(PENTODE, "L1")
        own.open_port()
        panel.ideal_checkbox.setChecked(True)
        assert own.ideal and own.device.ideal
        panel.ideal_checkbox.setChecked(False)
        assert not own.device.ideal

    def test_the_knob_is_there_when_the_tester_waits_for_it(self, panel):
        own = panel._session
        own.configure(settle_scale=FAST_SETTLE_SCALE)
        own.insert(PENTODE, "L1")
        own.open_port()
        panel._refresh_state()
        assert not panel.knob_btn.isEnabled()
        own.raise_error(ERR_OVERIA)
        panel._refresh_state()
        assert not panel.knob_btn.isEnabled()          # it is still switching off
        own.device.advance(1.0)
        panel._refresh_state()
        assert panel.knob_btn.isEnabled()
        panel.knob_btn.click()
        own.device.advance(1.0)
        assert own.device.err == 0
        panel._refresh_state()
        assert not panel.knob_btn.isEnabled()

    def test_the_restart_button_power_cycles(self, panel, monkeypatch):
        calls = _spy(monkeypatch, panel._session, "restart_device")
        panel.restart_btn.click()
        assert len(calls) == 1


class TestTheFaultWiring:
    def test_the_fault_and_its_budget_reach_the_session(self, panel,
                                                        monkeypatch):
        calls = _spy(monkeypatch, panel._session, "set_faults")
        target = COMM_FAULT_ORDER[1]
        panel.comm_fault_combo.setCurrentIndex(
            panel.comm_fault_combo.findData(target))
        panel.comm_budget_spin.setValue(3)
        assert calls, "no faults were applied"
        faults = calls[-1][0][0]
        assert isinstance(faults, FaultInjection)
        assert faults.comm_fault == target
        assert faults.comm_remaining == 3

    def test_the_reading_faults_reach_the_session(self, panel, monkeypatch):
        calls = _spy(monkeypatch, panel._session, "set_faults")
        panel.heater_sag_spin.setValue(0.4)
        panel.outlier_period_spin.setValue(5)
        panel.outlier_factor_spin.setValue(6.0)
        faults = calls[-1][0][0]
        assert faults.heater_sag == pytest.approx(0.4)
        assert faults.ia_outlier_period == 5
        assert faults.ia_outlier_factor == pytest.approx(6.0)

    TUBE_FAULTS = [
        ("heater_open_checkbox", "heater_open", True, False),
        ("anode_short_checkbox", "anode_shorted", True, False),
        ("grid_short_checkbox", "grid_held_at_v", 0.0, None)]

    @pytest.mark.parametrize("box, field, on, _off", TUBE_FAULTS)
    def test_a_panel_opened_again_shows_what_is_wrong_with_the_tube(self, panel, box, field, on, _off):
        panel._session.set_faults(FaultInjection(**{field: on}))
        again = SimulatorPanel(None, panel._session)
        assert [name for name, *_ in self.TUBE_FAULTS if getattr(again, name).isChecked()] == [box]

    @pytest.mark.parametrize("box, field, on, off", TUBE_FAULTS)
    def test_what_is_wrong_with_the_tube_reaches_the_session(self, panel, box, field, on, off):
        """Each its own, and no other."""
        others = {"heater_open": False, "anode_shorted": False, "grid_held_at_v": None}
        getattr(panel, box).setChecked(True)
        faults = panel._session.faults
        assert {name: getattr(faults, name) for name in others} == {**others, field: on}
        getattr(panel, box).setChecked(False)
        assert getattr(panel._session.faults, field) == off

    def test_a_fault_that_is_spent_is_not_shown_any_more(self, panel):
        own = panel._session
        own.insert(PENTODE, "L1")
        port = own.open_port()
        panel.comm_budget_spin.setValue(1)
        panel.comm_fault_combo.setCurrentIndex(
            panel.comm_fault_combo.findData(COMM_FAULT_SILENCE))
        port.write(b"?Ua;")
        panel._refresh_state()
        assert panel.comm_fault_combo.currentData() == COMM_FAULT_NONE
        # nor has showing it armed anything
        assert own.faults.comm_fault == COMM_FAULT_NONE

    def test_each_error_button_raises_its_own_flag(self, panel, monkeypatch):
        """A shared lambda would raise the same flag for every button."""
        calls = _spy(monkeypatch, panel._session, "raise_error")
        for mask, button in panel.error_buttons.items():
            button.click()
            assert calls[-1][0][0] == mask, (mask, calls[-1])

    def test_a_gain_goes_into_its_own_slot(self, panel, monkeypatch):
        """Keyed by slot: a channel-spelled key would spoil nothing."""
        calls = _spy(monkeypatch, panel._session, "set_read_error")
        panel._gain_spins["ia_high"].setValue(1.07)
        assert calls, "no read error was applied"
        error = calls[-1][0][0]
        assert error.gain["ia_high"] == pytest.approx(1.07)
        assert error.gain["ia_low"] == pytest.approx(1.0)

    def test_an_offset_goes_into_its_own_slot(self, panel, monkeypatch):
        calls = _spy(monkeypatch, panel._session, "set_read_error")
        panel._offset_spins["ua"].setValue(-3.0)
        error = calls[-1][0][0]
        assert error.offset["ua"] == pytest.approx(-3.0)
        assert error.offset["ug2"] == pytest.approx(0.0)

    def test_the_coefficient_ranges_come_from_the_calibration_bounds(self, panel):
        from lm19.calibration import coefficient_bounds

        for slot in READ_ERROR_SLOTS:
            (gain_lo, gain_hi), (off_lo, off_hi) = coefficient_bounds(slot)
            assert panel._gain_spins[slot].minimum() == pytest.approx(gain_lo)
            assert panel._gain_spins[slot].maximum() == pytest.approx(gain_hi)
            assert panel._offset_spins[slot].minimum() == pytest.approx(off_lo)
            assert panel._offset_spins[slot].maximum() == pytest.approx(off_hi)


class TestTheStateView:
    def test_it_shows_commanded_present_and_reported(self, panel):
        own = panel._session
        own.set_noise(False)
        own.configure(settle_scale=FAST_SETTLE_SCALE)
        own.set_read_error(_gain_on("ua", 1.1))
        own.insert(PENTODE, "L1")
        port = own.open_port()
        port.write(b"!Ua=220;")
        port.write(b"!Ua=220;")
        own.device.advance(1.0)
        panel._refresh_state()

        row = panel.state_rows().index("Ua")
        commanded = panel.state_table.item(row, 0).text()
        present = panel.state_table.item(row, 1).text()
        reported = panel.state_table.item(row, 2).text()
        assert float(commanded) == pytest.approx(220.0, abs=0.5)
        assert float(present) == pytest.approx(220.0, abs=0.5)
        # The whole reason the wizard exists: the instrument under-reports.
        assert float(reported) == pytest.approx(200.0, abs=1.0)

    def test_the_summary_counts_exchanges(self, panel):
        own = panel._session
        own.insert(PENTODE, "L1")
        port = own.open_port()
        port.write(b"?Ua;")
        panel._refresh_state()
        assert "1" in panel.state_summary_label.text()

    def test_the_wire_log_is_shown(self, panel):
        own = panel._session
        own.insert(PENTODE, "L1")
        port = own.open_port()
        port.write(b"?Ua;")
        port.read(32)
        panel._refresh_state()
        assert "?Ua;" in panel.wire_log_view.toPlainText()

    def test_watching_does_not_consume_samples(self):
        """An observer with side effects would make a run depend on a window.

        The outlier sequence is counted per reading, so a state view that
        went through the sampling path would shift which sample is wild.
        """
        faults = FaultInjection(ia_outlier_period=2, ia_outlier_factor=4.0)
        device = VirtualDevice(None, faults=faults, noise=False)
        for _ in range(10):
            device.state()
        assert faults._outlier_count == 0

    def test_watching_does_not_disturb_the_readings(self):
        """Two identical instruments, one of them watched, read the same.

        Noise is drawn from a seeded generator, so a state view that went
        through the sampling path would consume draws and shift every
        reading after it — the run would depend on an open window.
        """
        from lm19.simulator.tube import VirtualTube, resolve_specimen

        def readings(watch: bool):
            tube = VirtualTube(PENTODE, resolve_specimen("L1"))
            device = VirtualDevice(tube, noise=True, settle_scale=FAST_SETTLE_SCALE)
            for name, raw in (("Uh", 63), ("Ug1", 800), ("Ug2", 250),
                              ("Ua", 250)):
                device.set_raw(name, raw)
            device.advance(1.0)
            taken = []
            for _ in range(5):
                if watch:
                    for _ in range(4):
                        device.state()
                taken.append(device.measured_raw("Ia"))
            return taken

        assert readings(True) == readings(False)


class TestEveryControlIsExplained:
    def test_no_interactive_widget_is_without_a_tooltip(self, panel):
        """The project's rule, checked on this dialog's own widget tree."""
        from tests._ui_probe import tooltip_complaints

        assert tooltip_complaints(panel,
                                  key_prefixes=("sim.", "tip.")) == []

    def test_the_probe_would_notice(self, panel):
        """A ratchet without a self-pin quietly stops ratcheting."""
        from tests._ui_probe import tooltip_complaints

        panel.insert_btn.setToolTip("")
        assert tooltip_complaints(panel, key_prefixes=("sim.", "tip.")),             "the probe did not see a control stripped of its tooltip"


def _gain_on(slot, value):
    from lm19.simulator.device import ReadError

    return ReadError(gain={slot: value}, offset={})
