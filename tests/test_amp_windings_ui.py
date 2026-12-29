"""Transformer windings in the amplifier panel, results and plot labels.

The fields hold what a transformer's datasheet prints; the engine takes
turns relative to the anode winding and the impedance of the anode
winding. These pins sit on that boundary and on the places that have to
know about the windings: the snapshot, the live-line key, the result
lines, the markers, and the tools that write a load back into a field.
"""

from __future__ import annotations

import dataclasses
import math
from operator import attrgetter
from typing import Dict, Iterator, List
from unittest.mock import MagicMock

import pytest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QSpinBox,
    QWidget,
)

from app.amp_control_panel import SWING_MAX_V, AmpControlPanel
from app.amp_winding_fields import UL_TAP_MAX_PCT
from app.amp_winding_sweeps import WindingSweeps
from app.amplifier_report import format_source_results, windings_lines
from app.checkable_combo import CheckableComboBox
from app.amplifier_controller import AmplifierController
from app.working_line import WorkingLineController
from i18n_setup import t
from lm19.amp_engine import (
    AmpParams,
    AmplifierEngine,
    SourceResult,
    WorkingLineView,
)
from lm19.amplifier import (
    CATHODE_FORM_ANODE_TURNS,
    CATHODE_FORM_IMPEDANCE,
    CATHODE_FORM_ORDER,
    CATHODE_FORM_TOTAL_TURNS,
    KEY_GRID_CATHODE,
    KEY_SCREEN_CATHODE,
    TRANSFORMER_CIRCUITS,
    CoupledStageModel,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    HD_METHOD_DFT,
    TAP_SWEEP_OFF,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.label_formats import format_label
from tests._fixtures import make_triode_points
from tests._main_window import amplifier_of, stages_auto_q_weighs, window_of_tools

pytestmark = [pytest.mark.smoke_ui, pytest.mark.usefixtures("qapp")]

# A cathode winding of a tenth of the anode turns on an 8 kOhm primary:
# the three printed forms and the load the tube then sees.
GAMMA = 0.1
RAA_KOHM = 8.0
ZKK_OHM = 80.0                  # GAMMA^2 * 8 kOhm
TOTAL_PCT = 100.0 * 0.1 / 1.1   # 9.09 %
RAA_WHOLE_KOHM = 8.0 * 1.1 ** 2  # 9.68 kOhm
SE_RA_KOHM = 5.0
WINDING_DC_KOHM = 0.12          # not the default of the request
# what one decimal of a spin box leaves of a converted number
FIELD_ROUNDING = 0.06
GAMMA_ROUNDING = 2e-3


@pytest.fixture()
def panel():
    widget = AmpControlPanel()
    yield widget
    widget.close()


def _select_circuit(panel: AmpControlPanel, circuit: str) -> None:
    panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(circuit))


def _select_form(panel: AmpControlPanel, form: str) -> None:
    panel.windings.cathode_form_combo.setCurrentIndex(
        panel.windings.cathode_form_combo.findData(form))


def _line_key(params: AmpParams) -> tuple:
    """The live line's cache key for a snapshot of the panel."""
    controller = WorkingLineController.__new__(WorkingLineController)
    controller._points_epoch = 0
    return controller._params_key(params)


def _perturb(widget: QWidget) -> bool:
    """Change a control the way a user would; False if it has nothing
    to change to."""
    if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        step = widget.singleStep()
        target = widget.value() + step
        if target > widget.maximum():
            target = widget.value() - step
        if target < widget.minimum() or target == widget.value():
            return False
        widget.setValue(target)
        return True
    if isinstance(widget, CheckableComboBox):
        model = widget.model()
        if model.rowCount() < 2:
            return False
        item = model.item(model.rowCount() - 1)
        item.setCheckState(
            Qt.CheckState.Unchecked
            if item.checkState() == Qt.CheckState.Checked
            else Qt.CheckState.Checked)
        return True
    if isinstance(widget, QComboBox):
        if widget.count() < 2:
            return False
        widget.setCurrentIndex(
            (widget.currentIndex() + 1) % widget.count())
        return True
    if isinstance(widget, QAbstractButton) and widget.isCheckable():
        widget.toggle()
        return True
    return False


class TestWindingsRows:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_rows_exist_only_where_there_is_a_transformer(
        self, panel, circuit: str,
    ) -> None:
        _select_circuit(panel, circuit)
        has_transformer = circuit in TRANSFORMER_CIRCUITS
        assert panel.windings.isHidden() is (not has_transformer)
        assert panel._pp_tail_widget.isHidden() is (circuit != CIRCUIT_PP)

    def test_selector_lists_every_printed_form(self, panel) -> None:
        combo = panel.windings.cathode_form_combo
        assert [combo.itemData(i) for i in range(combo.count())] == list(
            CATHODE_FORM_ORDER)
        assert combo.currentData() == CATHODE_FORM_ANODE_TURNS

    def test_impedance_form_is_named_for_the_circuit(self, panel) -> None:
        index = panel.windings.cathode_form_combo.findData(CATHODE_FORM_IMPEDANCE)
        _select_circuit(panel, CIRCUIT_PP)
        pair_label = panel.windings.cathode_form_combo.itemText(index)
        _select_circuit(panel, CIRCUIT_SE_XFMR)
        single_label = panel.windings.cathode_form_combo.itemText(index)
        assert pair_label == t("amp.cathode_form_impedance_pp")
        assert single_label == t("amp.cathode_form_impedance_se")
        assert pair_label != single_label
        for i in range(panel.windings.cathode_form_combo.count()):
            assert panel.windings.cathode_form_combo.itemText(i).strip()

    def test_screen_tap_takes_both_signs(self, panel) -> None:
        assert panel.windings.ul_tap_spin.minimum() == -UL_TAP_MAX_PCT
        assert panel.windings.ul_tap_spin.maximum() == UL_TAP_MAX_PCT

    def test_drive_field_reaches_cathode_winding_levels(self, panel) -> None:
        """Unity coupling needs hundreds of volts of drive."""
        assert panel.swing_spin.maximum() == SWING_MAX_V
        assert SWING_MAX_V >= 300.0

    def test_conversion_line(self, panel) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        assert panel.windings.windings_info_label.isHidden()
        panel.windings.cathode_winding_spin.setValue(100.0 * GAMMA)
        assert not panel.windings.windings_info_label.isHidden()
        assert panel.windings.windings_info_label.text() == t(
            "amp.windings_info", turns="10.0", ohms="80", total="9.1",
            anode="8.00", tube="9.68", beta="0.091")
        panel.windings.cathode_winding_spin.setValue(0.0)
        assert panel.windings.windings_info_label.isHidden()

    def test_conversion_line_follows_the_load_field(self, panel) -> None:
        """In ohms the winding is read against the load: another load,
        another share of the turns."""
        _select_circuit(panel, CIRCUIT_PP)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        _select_form(panel, CATHODE_FORM_IMPEDANCE)
        panel.windings.cathode_winding_spin.setValue(ZKK_OHM)
        before = panel.windings.windings_info_label.text()
        panel.pp_raa_spin.setValue(RAA_KOHM / 4.0)
        after = panel.windings.windings_info_label.text()
        assert before != after
        assert panel.params_snapshot().cathode_winding == pytest.approx(
            2.0 * GAMMA, abs=GAMMA_ROUNDING)


class TestTapSweepRows:
    """Rows of the optimizer's tap sweep come and go with its mode — as
    whole rows, the labels between the fields included."""

    def test_a_row_shows_and_hides_as_a_whole(self, panel) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        combo = panel.sweeps.ul_sweep_mode_combo
        sweeps = panel.sweeps
        line, _role = sweeps.getWidgetPosition(sweeps._ul_presets_label)
        rows = (
            (sweeps._ul_custom_label, sweeps._ul_custom_row),
            (sweeps._ul_presets_label, sweeps.itemAt(line, QFormLayout.ItemRole.FieldRole).layout()),
        )
        states = set()
        for index in range(combo.count()):
            combo.setCurrentIndex(index)
            for number, (label, row) in enumerate(rows):
                widgets = [row.itemAt(i).widget() for i in range(row.count())]
                widgets = [w for w in widgets if w is not None]
                assert len(widgets) >= 3
                assert {w.isHidden() for w in widgets} == {
                    label.isHidden()}, combo.itemText(index)
                states.add((number, label.isHidden()))
        # either row is hidden in some mode and shown in another
        assert len(states) == 2 * len(rows)
        combo.setCurrentIndex(0)
        assert all(label.isHidden() for label, _row in rows)

    def test_the_cathode_sweep_range_shows_and_hides_as_a_whole(
        self, panel,
    ) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        combo = panel.sweeps.cathode_sweep_mode_combo
        row = panel.sweeps._cathode_sweep_row
        widgets = [row.itemAt(i).widget() for i in range(row.count())]
        widgets = [w for w in widgets if w is not None]
        assert len(widgets) >= 5
        states = []
        for index in range(combo.count()):
            combo.setCurrentIndex(index)
            hidden = {w.isHidden() for w in widgets}
            assert hidden == {panel.sweeps._cathode_sweep_label.isHidden()}
            states.append(panel.sweeps._cathode_sweep_label.isHidden())
        # off first, the range second
        assert states == [True, False]


class TestTheSweepsByThemselves:
    """``WindingSweeps``: the rows of the two sweeps, whatever panel they
    stand on."""

    @pytest.fixture()
    def on_change(self) -> MagicMock:
        return MagicMock()

    @pytest.fixture()
    def sweeps(self, on_change: MagicMock) -> Iterator[WindingSweeps]:
        stands_on = QWidget()
        rows = WindingSweeps(on_change)
        stands_on.setLayout(rows)
        yield rows
        stands_on.close()

    @pytest.mark.parametrize("is_pair, has_screen", [
        (True, True), (True, False), (False, True), (False, False)])
    def test_a_winding_the_stage_has_not_is_not_swept(
        self, sweeps: WindingSweeps, is_pair: bool, has_screen: bool,
    ) -> None:
        from lm19.optimizer import OptimizerConstraints
        for combo in (sweeps.ul_sweep_mode_combo, sweeps.cathode_sweep_mode_combo):
            combo.setCurrentIndex(combo.count() - 1)
        asked = OptimizerConstraints(**sweeps.asked(is_pair=is_pair, has_screen=has_screen))
        assert (asked.ul_tap_mode != TAP_SWEEP_OFF) is (is_pair and has_screen)
        assert (asked.cathode_winding_range is not None) is is_pair

    def test_every_control_tells_of_its_change(
        self, sweeps: WindingSweeps, on_change: MagicMock,
    ) -> None:
        moved = 0
        for control in sweeps.parentWidget().findChildren(QWidget):
            on_change.reset_mock()
            if _perturb(control):
                moved += 1
                assert on_change.called, control.toolTip()
        # the known taps, and of each sweep its mode and its range
        assert moved == len(sweeps.ul_preset_cbs) + 2 * (1 + 3)


def test_the_sweeps_are_told_to_the_optimizer_and_not_to_the_stage(panel) -> None:
    """The stage has nothing of them, and was analysed anew with every tick."""
    told: List[str] = []
    panel.settings_changed.connect(lambda: told.append("the stage"))
    panel.optimizer.optimizer_ranges_changed.connect(lambda: told.append("the optimizer"))
    tap = next(iter(panel.sweeps.ul_preset_cbs.values()))
    tap.setChecked(not tap.isChecked())
    assert told == ["the optimizer"]


class TestWhatTheOptimizerGets:
    """The constraints carry the windings of the stage on the panel —
    and nothing from a field the current circuit does not show."""

    @staticmethod
    def _set_everything(panel: AmpControlPanel) -> None:
        panel.windings.ul_tap_spin.setValue(-43.0)
        panel.windings.cathode_winding_spin.setValue(100.0 * GAMMA)
        panel.sweeps.ul_sweep_mode_combo.setCurrentIndex(
            panel.sweeps.ul_sweep_mode_combo.count() - 1)
        panel.sweeps.cathode_sweep_mode_combo.setCurrentIndex(1)
        panel.sweeps.cathode_sweep_min_spin.setValue(5.0)
        panel.sweeps.cathode_sweep_max_spin.setValue(25.0)
        panel.sweeps.cathode_sweep_steps_spin.setValue(3)

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_fixed_windings_only_with_a_transformer(
        self, panel, circuit: str,
    ) -> None:
        self._set_everything(panel)
        _select_circuit(panel, circuit)
        constraints = panel.optimizer_constraints()
        has_transformer = circuit in TRANSFORMER_CIRCUITS
        assert constraints.circuit == circuit
        assert constraints.ul_tap_manual == pytest.approx(
            -0.43 if has_transformer else 0.0)
        assert constraints.cathode_winding == pytest.approx(
            GAMMA if has_transformer else 0.0)

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_sweeps_only_for_a_pair(self, panel, circuit: str) -> None:
        from lm19.optimizer import OptimizerConstraints
        self._set_everything(panel)
        _select_circuit(panel, circuit)
        constraints = panel.optimizer_constraints()
        no_sweep = OptimizerConstraints()
        is_pair = circuit == CIRCUIT_PP
        assert (constraints.ul_tap_mode != no_sweep.ul_tap_mode) is is_pair
        assert constraints.cathode_winding_range == (
            pytest.approx((0.05, 0.25)) if is_pair else None)
        assert constraints.cathode_winding_steps == 3

    def test_no_sweep_is_no_range(self, panel) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        panel.sweeps.cathode_sweep_max_spin.setValue(25.0)
        assert panel.optimizer_constraints().cathode_winding_range is None

    @pytest.mark.parametrize("form,value,load_field", [
        (CATHODE_FORM_ANODE_TURNS, 100.0 * GAMMA, RAA_KOHM),
        (CATHODE_FORM_IMPEDANCE, ZKK_OHM, RAA_KOHM),
        (CATHODE_FORM_TOTAL_TURNS, TOTAL_PCT, RAA_WHOLE_KOHM),
    ])
    def test_the_winding_is_handed_on_as_turns(
        self, panel, form: str, value: float, load_field: float,
    ) -> None:
        """Whatever form the fields are in: turns relative to the anode
        winding, and the impedance of the anode winding."""
        _select_circuit(panel, CIRCUIT_PP)
        _select_form(panel, form)
        panel.pp_raa_spin.setValue(load_field)
        panel.windings.cathode_winding_spin.setValue(value)
        constraints = panel.optimizer_constraints()
        assert constraints.cathode_winding == pytest.approx(
            GAMMA, abs=GAMMA_ROUNDING)
        assert constraints.pp_raa == pytest.approx(
            RAA_KOHM, abs=FIELD_ROUNDING)

    def test_the_optimizer_and_the_engine_get_the_same_stage(
        self, panel,
    ) -> None:
        """One panel, two readers: what the optimizer optimizes is what
        the analysis shows."""
        _select_circuit(panel, CIRCUIT_SE_XFMR)
        _select_form(panel, CATHODE_FORM_IMPEDANCE)
        panel.ra_spin.setValue(SE_RA_KOHM)
        panel.windings.cathode_winding_spin.setValue(31.0)
        panel.windings.ul_tap_spin.setValue(-12.5)
        params = panel.params_snapshot()
        constraints = panel.optimizer_constraints()
        assert constraints.cathode_winding == params.cathode_winding
        assert constraints.ul_tap_manual == params.ul_tap
        assert params.cathode_winding > 0.0 and params.ul_tap < 0.0


class TestSnapshot:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_windings_reach_the_engine_only_with_a_transformer(
        self, panel, circuit: str,
    ) -> None:
        _select_circuit(panel, circuit)
        panel.windings.ul_tap_spin.setValue(43.0)
        panel.windings.cathode_winding_spin.setValue(100.0 * GAMMA)
        params = panel.params_snapshot()
        has_transformer = circuit in TRANSFORMER_CIRCUITS
        assert params.ul_tap == (
            pytest.approx(0.43) if has_transformer else None)
        assert params.cathode_winding == (
            pytest.approx(GAMMA) if has_transformer else None)

    def test_no_windings_is_none_not_zero(self, panel) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        params = panel.params_snapshot()
        assert params.ul_tap is None and params.cathode_winding is None

    def test_reversed_screen_winding(self, panel) -> None:
        _select_circuit(panel, CIRCUIT_SE_XFMR)
        panel.windings.ul_tap_spin.setValue(-33.0)
        assert panel.params_snapshot().ul_tap == pytest.approx(-0.33)

    @pytest.mark.parametrize("form,value,load_field", [
        (CATHODE_FORM_ANODE_TURNS, 100.0 * GAMMA, RAA_KOHM),
        (CATHODE_FORM_IMPEDANCE, ZKK_OHM, RAA_KOHM),
        (CATHODE_FORM_TOTAL_TURNS, TOTAL_PCT, RAA_WHOLE_KOHM),
    ])
    def test_every_form_gives_the_engine_the_same_stage(
        self, panel, form: str, value: float, load_field: float,
    ) -> None:
        """The engine always gets turns relative to the anode winding
        and the impedance of the anode winding."""
        _select_circuit(panel, CIRCUIT_PP)
        _select_form(panel, form)
        panel.pp_raa_spin.setValue(load_field)
        panel.windings.cathode_winding_spin.setValue(value)
        params = panel.params_snapshot()
        assert params.cathode_winding == pytest.approx(
            GAMMA, abs=GAMMA_ROUNDING)
        assert params.pp_raa == pytest.approx(RAA_KOHM, abs=FIELD_ROUNDING)

    def test_single_ended_stage_reads_its_own_load_field(self, panel) -> None:
        _select_circuit(panel, CIRCUIT_SE_XFMR)
        panel.pp_raa_spin.setValue(RAA_KOHM)          # the other circuit's
        panel.ra_spin.setValue(SE_RA_KOHM * 1.1 ** 2)
        _select_form(panel, CATHODE_FORM_TOTAL_TURNS)
        panel.windings.cathode_winding_spin.setValue(TOTAL_PCT)
        params = panel.params_snapshot()
        assert params.ra == pytest.approx(SE_RA_KOHM, abs=FIELD_ROUNDING)
        assert params.pp_raa == RAA_KOHM
        assert params.cathode_winding == pytest.approx(
            GAMMA, abs=GAMMA_ROUNDING)

    def test_without_a_cathode_winding_the_load_is_taken_as_entered(
        self, panel,
    ) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        _select_form(panel, CATHODE_FORM_TOTAL_TURNS)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        assert panel.params_snapshot().pp_raa == RAA_KOHM


class TestSwitchingTheForm:
    """The form is a notation: switching it keeps the winding."""

    def _enter(self, panel: AmpControlPanel) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        panel.windings.cathode_winding_spin.setValue(100.0 * GAMMA)

    def test_numbers_are_rewritten_and_the_stage_stays(self, panel) -> None:
        self._enter(panel)
        _select_form(panel, CATHODE_FORM_IMPEDANCE)
        assert panel.windings.cathode_winding_spin.value() == pytest.approx(ZKK_OHM)
        assert panel.pp_raa_spin.value() == pytest.approx(RAA_KOHM)
        _select_form(panel, CATHODE_FORM_TOTAL_TURNS)
        assert panel.windings.cathode_winding_spin.value() == pytest.approx(
            TOTAL_PCT, abs=FIELD_ROUNDING)
        # the load field now means the whole winding
        assert panel.pp_raa_spin.value() == pytest.approx(
            RAA_WHOLE_KOHM, abs=FIELD_ROUNDING)
        params = panel.params_snapshot()
        assert params.cathode_winding == pytest.approx(
            GAMMA, abs=GAMMA_ROUNDING)
        assert params.pp_raa == pytest.approx(RAA_KOHM, abs=FIELD_ROUNDING)
        _select_form(panel, CATHODE_FORM_ANODE_TURNS)
        assert panel.windings.cathode_winding_spin.value() == pytest.approx(
            100.0 * GAMMA, abs=FIELD_ROUNDING)
        assert panel.pp_raa_spin.value() == pytest.approx(
            RAA_KOHM, abs=FIELD_ROUNDING)

    def test_field_limits_and_unit_follow_the_form(self, panel) -> None:
        self._enter(panel)
        suffixes: Dict[str, str] = {}
        limits: Dict[str, float] = {}
        for form in CATHODE_FORM_ORDER:
            _select_form(panel, form)
            suffixes[form] = panel.windings.cathode_winding_spin.suffix()
            limits[form] = panel.windings.cathode_winding_spin.maximum()
        assert suffixes[CATHODE_FORM_IMPEDANCE] != suffixes[
            CATHODE_FORM_ANODE_TURNS]
        assert suffixes[CATHODE_FORM_TOTAL_TURNS] == suffixes[
            CATHODE_FORM_ANODE_TURNS]
        # a cathode winding cannot be the whole winding
        assert limits[CATHODE_FORM_TOTAL_TURNS] < 100.0
        # unity coupling (as many cathode turns as anode turns) must fit
        assert limits[CATHODE_FORM_ANODE_TURNS] >= 100.0
        assert limits[CATHODE_FORM_IMPEDANCE] >= 1000.0 * RAA_KOHM

    def test_one_notification_per_switch(self, panel) -> None:
        self._enter(panel)
        seen: List[int] = []
        panel.settings_changed.connect(lambda: seen.append(1))
        _select_form(panel, CATHODE_FORM_TOTAL_TURNS)
        assert len(seen) == 1

    def test_switching_without_a_winding_leaves_the_load_alone(
        self, panel,
    ) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        for form in CATHODE_FORM_ORDER:
            _select_form(panel, form)
            assert panel.pp_raa_spin.value() == RAA_KOHM
            assert panel.windings.cathode_winding_spin.value() == 0.0


class TestWritingALoadBack:
    """A load computed elsewhere is the impedance of the anode winding;
    the field may hold another form of it."""

    def test_push_pull_writes_the_pair_field(self, panel) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        panel.ra_spin.setValue(SE_RA_KOHM)
        panel.set_stage_load(6.6)
        assert panel.pp_raa_spin.value() == pytest.approx(6.6)
        assert panel.ra_spin.value() == SE_RA_KOHM

    @pytest.mark.parametrize(
        "circuit", sorted(CIRCUITS - {CIRCUIT_PP}))
    def test_other_circuits_write_their_own_field(
        self, panel, circuit: str,
    ) -> None:
        """The single-ended circuits — the anode load; a follower has
        none, its load hangs on the cathode."""
        _select_circuit(panel, circuit)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        panel.set_stage_load(6.6)
        assert panel.windings.load_field.value() == pytest.approx(6.6)
        assert panel.windings.load_field is not panel.pp_raa_spin
        assert panel.pp_raa_spin.value() == RAA_KOHM

    def test_share_of_the_whole_winding_gets_the_whole_winding(
        self, panel,
    ) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        panel.pp_raa_spin.setValue(RAA_WHOLE_KOHM)
        _select_form(panel, CATHODE_FORM_TOTAL_TURNS)
        panel.windings.cathode_winding_spin.setValue(TOTAL_PCT)
        panel.set_stage_load(6.0)
        assert panel.pp_raa_spin.value() == pytest.approx(
            6.0 * 1.1 ** 2, abs=FIELD_ROUNDING)
        assert panel.params_snapshot().pp_raa == pytest.approx(
            6.0, abs=FIELD_ROUNDING)

    @pytest.mark.parametrize("form,value,load_field", [
        (CATHODE_FORM_ANODE_TURNS, 100.0 * GAMMA, RAA_KOHM),
        (CATHODE_FORM_IMPEDANCE, ZKK_OHM, RAA_KOHM),
        (CATHODE_FORM_TOTAL_TURNS, TOTAL_PCT, RAA_WHOLE_KOHM),
    ])
    def test_a_load_written_back_keeps_the_turns(
        self, panel, form: str, value: float, load_field: float,
    ) -> None:
        """The load was computed for a stage with these turns. In ohms
        the same figure next to another load would be other turns — the
        figure has to move with the load."""
        _select_circuit(panel, CIRCUIT_PP)
        _select_form(panel, form)
        panel.pp_raa_spin.setValue(load_field)
        panel.windings.cathode_winding_spin.setValue(value)
        seen: List[int] = []
        panel.settings_changed.connect(lambda: seen.append(1))
        panel.set_stage_load(5.0)
        params = panel.params_snapshot()
        assert params.pp_raa == pytest.approx(5.0, abs=FIELD_ROUNDING)
        assert params.cathode_winding == pytest.approx(
            GAMMA, abs=GAMMA_ROUNDING)
        assert len(seen) == 1

    def test_the_conversion_line_follows_a_written_load(self, panel) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        _select_form(panel, CATHODE_FORM_IMPEDANCE)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        panel.windings.cathode_winding_spin.setValue(ZKK_OHM)
        panel.set_stage_load(5.0)
        assert panel.windings.cathode_winding_spin.value() == pytest.approx(50.0)
        assert panel.windings.windings_info_label.text() == t(
            "amp.windings_info", turns="10.0", ohms="50", total="9.1",
            anode="5.00", tube="6.05", beta="0.091")

    def test_real_panel_reproduces_an_applied_point(self, panel) -> None:
        """End to end: the optimizer's load reaches the engine with the
        winding it was found for, whatever the form of the fields."""
        _select_circuit(panel, CIRCUIT_PP)
        _select_form(panel, CATHODE_FORM_IMPEDANCE)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        panel.windings.cathode_winding_spin.setValue(ZKK_OHM)
        host = amplifier_of(panel=panel)
        host.optimizer._put_on_the_panel(300.0, 0.0, -11.0, 6.0, 9.0,
                                         cathode_winding=GAMMA)
        params = panel.params_snapshot()
        assert params.pp_raa == pytest.approx(6.0)
        assert params.cathode_winding == pytest.approx(
            GAMMA, abs=GAMMA_ROUNDING)
        assert panel.windings.cathode_winding_spin.value() == pytest.approx(60.0)

    @pytest.mark.parametrize("form", CATHODE_FORM_ORDER)
    def test_a_point_brings_its_own_cathode_winding(
        self, panel, form: str,
    ) -> None:
        """Whatever is typed on the panel, the stage after applying is
        the point's: its load AND its winding, in the form of the
        fields."""
        _select_circuit(panel, CIRCUIT_PP)
        _select_form(panel, form)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        panel.windings.cathode_winding_spin.setValue(4.0)   # some other winding
        panel.set_stage_load(6.0, cathode_winding=2.0 * GAMMA)
        params = panel.params_snapshot()
        assert params.pp_raa == pytest.approx(6.0, abs=FIELD_ROUNDING)
        assert params.cathode_winding == pytest.approx(
            2.0 * GAMMA, abs=2.0 * GAMMA_ROUNDING)

    @pytest.mark.parametrize("form", CATHODE_FORM_ORDER)
    def test_a_point_without_a_winding_clears_the_field(
        self, panel, form: str,
    ) -> None:
        _select_circuit(panel, CIRCUIT_PP)
        _select_form(panel, form)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        panel.windings.cathode_winding_spin.setValue(4.0)
        panel.set_stage_load(6.0, cathode_winding=0.0)
        params = panel.params_snapshot()
        assert params.cathode_winding is None
        assert params.pp_raa == pytest.approx(6.0)
        assert panel.windings.cathode_winding_spin.value() == 0.0

    def test_a_stage_without_a_transformer_takes_the_load_only(
        self, panel,
    ) -> None:
        _select_circuit(panel, CIRCUIT_SE)
        panel.set_stage_load(6.0, cathode_winding=GAMMA)
        assert panel.ra_spin.value() == pytest.approx(6.0)
        assert panel.params_snapshot().cathode_winding is None

    def test_applied_optimizer_point_goes_through_the_load_writer(
        self,
    ) -> None:
        host = window_of_tools(AmplifierEngine(), AmpParams())
        host.optimizer._put_on_the_panel(300.0, 250.0, -11.0, 6.6, 9.0)
        host.panel.set_stage_load.assert_called_once_with(
            6.6, cathode_winding=0.0)
        host.panel.ra_spin.setValue.assert_not_called()

    def test_click_on_the_load_plot_goes_through_the_load_writer(
        self,
    ) -> None:
        host = amplifier_of()
        host._take_the_load_clicked(7.3)
        host.panel.set_stage_load.assert_called_once_with(7.3)


class TestLiveLineKey:
    """A change the live line must react to has to change its cache key."""

    # Fields that do not move the line or its numbers: how results are
    # shown and how the sweeps of the full analysis are sampled.
    _NOT_IN_THE_LINE = frozenset({
        "pa_max", "pg2_max", "pa_max_b", "pg2_max_b", "nfb_db", "lamp_ug2_default", "ug2_asked", "show_hd45",
        "show_gzp", "amp_steps", "ra_steps", "ra_min_factor",
        "ra_max_factor", "ra_min_abs", "ra_max_abs",
    })

    @staticmethod
    def _other(value: object) -> object:
        if isinstance(value, bool):
            return not value
        if isinstance(value, (int, float)):
            return value + 1
        if isinstance(value, str):
            return value + "_other"
        if isinstance(value, list):
            return value + ["other"]
        return 1

    def _moves_the_key(self, name: str) -> bool:
        base = AmpParams()
        changed = dataclasses.replace(
            base, **{name: self._other(getattr(base, name))})
        return _line_key(changed) != _line_key(base)

    def test_every_stage_field_is_in_the_key(self) -> None:
        missing = [
            field.name for field in dataclasses.fields(AmpParams)
            if field.name not in self._NOT_IN_THE_LINE
            and not self._moves_the_key(field.name)
        ]
        assert missing == []

    def test_exemptions_are_real_fields(self) -> None:
        names = {field.name for field in dataclasses.fields(AmpParams)}
        assert self._NOT_IN_THE_LINE <= names

    def test_exemptions_do_not_move_the_key(self) -> None:
        """A field that moves the key is not an exemption: the list holds
        only what the line really does not depend on."""
        assert [name for name in sorted(self._NOT_IN_THE_LINE)
                if self._moves_the_key(name)] == []

    @pytest.mark.parametrize("control", (
        "windings.cathode_winding_spin", "windings.ul_tap_spin"))
    def test_windings_fields_notify_the_live_line(
        self, panel, control: str,
    ) -> None:
        calls: List[int] = []
        panel.connect_params_changed(lambda *args: calls.append(1))
        _select_circuit(panel, CIRCUIT_PP)
        calls.clear()
        spin = attrgetter(control)(panel)
        spin.setValue(spin.value() + spin.singleStep())
        assert calls

    def test_form_selector_notifies_the_live_line(self, panel) -> None:
        calls: List[int] = []
        panel.connect_params_changed(lambda *args: calls.append(1))
        _select_circuit(panel, CIRCUIT_PP)
        calls.clear()
        _select_form(panel, CATHODE_FORM_IMPEDANCE)
        assert calls


class TestEveryControlThatMovesTheLineNotifies:
    """Completeness from the widget tree: whatever control changes the
    live line's key has to notify the live line, in every circuit. A
    hand-kept list of controls repeats the blind spots of whoever wrote
    the wiring."""

    _CONTROL_KINDS = (QSpinBox, QDoubleSpinBox, QComboBox, QAbstractButton)
    # supply, load, bias, drive, circuit, method, series, sources: every
    # circuit has at least these
    _MIN_MOVING_CONTROLS = 8

    @staticmethod
    def _loaded_panel() -> AmpControlPanel:
        panel = AmpControlPanel()
        # series to analyse and to choose a second tube from, a fitted model
        panel.set_series_items({0: "first", 1: "second", 2: "third"})
        panel.set_available_models({MODEL_TYPE_KOREN: "fit"})
        return panel

    def _walk(self, circuit: str) -> Dict[str, List[str]]:
        """Controls that move the key, split by whether they notified."""
        panel = self._loaded_panel()
        try:
            calls: List[int] = []
            panel.connect_params_changed(lambda *args: calls.append(1))
            names = {id(widget): name
                     for section in (panel, panel.windings, panel.sweeps, panel.optimizer)
                     for name, widget in vars(section).items()
                     if isinstance(widget, QWidget)}
            seen: Dict[str, List[str]] = {"notified": [], "silent": []}
            for kind in self._CONTROL_KINDS:
                for widget in panel.findChildren(kind):
                    _select_circuit(panel, circuit)
                    before = _line_key(panel.params_snapshot())
                    calls.clear()
                    if not _perturb(widget):
                        continue
                    if _line_key(panel.params_snapshot()) == before:
                        continue
                    seen["notified" if calls else "silent"].append(
                        names.get(id(widget), type(widget).__name__))
            return seen
        finally:
            panel.close()

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_no_control_moves_the_line_silently(self, circuit: str) -> None:
        seen = self._walk(circuit)
        assert seen["silent"] == []
        # the walk has to find the controls at all
        assert len(seen["notified"]) >= self._MIN_MOVING_CONTROLS

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_the_walk_reaches_the_windings_controls(
        self, circuit: str,
    ) -> None:
        """The pin is only as good as the walk: the controls of the
        windings have to be among those it changes."""
        seen = self._walk(circuit)
        assert {"ul_tap_spin", "cathode_winding_spin"} <= set(
            seen["notified"])

    def test_the_form_selector_moves_the_line_once_a_winding_is_set(
        self, panel,
    ) -> None:
        """Without a winding the form is a notation of nothing; with one,
        switching it rounds the rewritten numbers — 87 ohms is not a
        round share of the turns — and the line has to follow."""
        _select_circuit(panel, CIRCUIT_PP)
        panel.pp_raa_spin.setValue(RAA_KOHM)
        _select_form(panel, CATHODE_FORM_IMPEDANCE)
        panel.windings.cathode_winding_spin.setValue(ZKK_OHM + 7.0)
        calls: List[int] = []
        panel.connect_params_changed(lambda *args: calls.append(1))
        before = _line_key(panel.params_snapshot())
        _select_form(panel, CATHODE_FORM_TOTAL_TURNS)
        assert _line_key(panel.params_snapshot()) != before
        assert calls


class TestMarkerLabels:

    def test_plain_marker_shows_the_grid_voltage_only(self) -> None:
        assert WorkingLineController._marker_text(
            {"ug1": -7.0, "ua": 200.0, "ia": 30.0}) == format_label(
                "ug1_short", -7.0)

    def test_cathode_winding_adds_the_grid_to_cathode_voltage(self) -> None:
        text = WorkingLineController._marker_text({
            "ug1": 4.6, "ua": 150.0, "ia": 60.0, KEY_GRID_CATHODE: -3.0})
        assert text.splitlines() == [
            format_label("ug1_short", 4.6), format_label("stage_ugk", -3.0)]

    def test_screen_tap_adds_the_screen_voltage(self) -> None:
        """Ultralinear: the grid sits at the drive voltage, the screen
        does not sit at its supply."""
        text = WorkingLineController._marker_text({
            "ug1": -7.0, "ua": 150.0, "ia": 60.0,
            KEY_GRID_CATHODE: -7.0, KEY_SCREEN_CATHODE: 236.4})
        assert text.splitlines() == [
            format_label("ug1_short", -7.0), format_label("stage_ug2k", 236.4)]

    def test_both_windings(self) -> None:
        text = WorkingLineController._marker_text({
            "ug1": 4.6, "ua": 150.0, "ia": 60.0,
            KEY_GRID_CATHODE: -3.0, KEY_SCREEN_CATHODE: 221.0})
        assert len(text.splitlines()) == 3

    def test_labels_name_the_electrode(self) -> None:
        assert format_label("stage_ugk", -3.04) == "gk -3.0V"
        assert format_label("stage_ug2k", 236.4) == "g2 236V"


class TestMarkersOnThePlot:
    """Call site: the labels the plot draws are the marker texts."""

    def test_labels_of_a_stage_with_windings(self, el84, qtbot) -> None:
        import pyqtgraph as pg
        model, points = el84
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                        series_models={0: model})
        params = AmpParams(
            ub=300.0, ug1_bias=-10.0, half_swing=20.0, circuit=CIRCUIT_PP,
            pp_raa=RAA_KOHM, ug2_filter=250.0, hd_method=HD_METHOD_DFT,
            series_id=0, sources=[SOURCE_MEASUREMENTS], ul_tap=0.43,
            cathode_winding=GAMMA)
        plot = pg.PlotWidget()
        qtbot.addWidget(plot)
        controller = WorkingLineController(plot, engine, lambda: params)
        controller.set_visible(True)
        qtbot.waitUntil(lambda: not controller._timer.isActive(),
                        timeout=2000)
        markers = engine.compute_working_line(params).intersections
        texts = [label.toPlainText() for label in controller._labels]
        assert len(texts) >= 3
        assert texts == [WorkingLineController._marker_text(p)
                         for p in markers]
        # the screen moves at every marker, the grid at all but the
        # one nearest to rest
        assert all(len(text.splitlines()) >= 2 for text in texts)
        assert any(len(text.splitlines()) == 3 for text in texts)


    def test_no_label_covers_another(self, qtbot) -> None:
        """Towards the cut-off the crossings of a follower stand ever closer,
        and the last five of its labels were one blot. The marks all stay, and
        a label comes back when the view goes nearer."""
        import pyqtgraph as pg
        engine = AmplifierEngine()
        engine.set_data(make_triode_points(series_id=0), series_labels={}, srk=None,
                        is_triode=True, series_models=None)
        params = AmpParams(circuit=CIRCUIT_CF, ub=250.0, ug1_bias=-4.0, half_swing=2.0,
                           cf_rk=10.0, cf_rl=22.0, series_id=0,
                           sources=[SOURCE_MEASUREMENTS])
        plot = pg.PlotWidget()
        qtbot.addWidget(plot)
        plot.resize(700, 450)
        plot.show()
        controller = WorkingLineController(plot, engine, lambda: params)
        controller.set_visible(True)
        qtbot.waitUntil(lambda: not controller._timer.isActive(), timeout=2000)
        labels = list(controller._crossing_labels)

        def shown() -> List[pg.TextItem]:
            return [label for label in labels if label.isVisible()]

        def covered() -> List[pg.TextItem]:
            QApplication.processEvents()
            places = [label.textItem.sceneBoundingRect() for label in shown()]
            return [a for i, a in enumerate(places) for b in places[i + 1:] if a.intersects(b)]

        plot.setRange(xRange=(0.0, 300.0), yRange=(0.0, 30.0), padding=0.0)
        assert covered() == [] and 3 <= len(shown()) < len(labels)
        assert len(controller._isect_item.getData()[0]) == len(labels)
        few = len(shown())
        low = min(labels, key=lambda label: label.pos().y()).pos()
        plot.setRange(xRange=(low.x() - 20.0, low.x() + 5.0),
                      yRange=(0.0, 3.0 * low.y() + 0.5), padding=0.0)
        assert covered() == [] and len(shown()) > few


class TestPlotInfoLine:
    """The line on the plot is drawn in the tube's own coordinates: with
    a cathode winding its load is not the one the transformer is
    specified with, and the info line has to name both."""

    @staticmethod
    def _text(view: WorkingLineView) -> str:
        controller = WorkingLineController.__new__(WorkingLineController)
        return controller._info_text(view)

    @staticmethod
    def _view(el84, **windings: object) -> WorkingLineView:
        model, points = el84
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                        series_models={0: model})
        return engine.compute_working_line(AmpParams(
            ub=300.0, ug1_bias=-10.0, half_swing=20.0, circuit=CIRCUIT_PP,
            pp_raa=RAA_KOHM, ug2_filter=250.0, hd_method=HD_METHOD_DFT,
            series_id=0, sources=[SOURCE_MEASUREMENTS], **windings))

    def test_cathode_winding_names_both_loads(self, el84) -> None:
        view = self._view(el84, cathode_winding=GAMMA)
        note = t("amp.windings_load_line", tube="9.68", anode="8.00")
        assert note in self._text(view)
        # the note is the view's summary, not a number of its own
        view.windings = None
        assert note not in self._text(view)

    def test_screen_tap_alone_leaves_the_load_as_specified(self, el84) -> None:
        view = self._view(el84, ul_tap=0.43)
        assert view.windings is not None
        with_summary = self._text(view)
        view.windings = None
        assert with_summary == self._text(view)

    def test_plain_stage_has_no_note(self, el84) -> None:
        view = self._view(el84)
        assert view.windings is None
        assert "9.68" not in self._text(view)


SUMMARY = {
    "screen_tap": 0.43, "cathode_winding": 0.1,
    "beta": 0.0909, "kappa": 0.4818,
    "load_anode_kohm": 8.0, "load_tube_kohm": 9.68,
    "half_swing": 22.0,
    "drive_neg_v": -32.0, "drive_rest_v": -10.0, "drive_pos_v": 12.0,
    "ugk_neg_v": -18.9, "ugk_rest_v": -10.4, "ugk_pos_v": -1.6,
    "cathode_neg_v": -13.1, "cathode_rest_v": 0.4, "cathode_pos_v": 13.6,
    "ug2k_neg_v": 366.0, "ug2k_rest_v": 298.0, "ug2k_pos_v": 228.0,
    "ug2k_min_v": 228.0, "ug2k_max_v": 366.0,
}


class TestResultLines:

    def test_plain_stage_has_none(self) -> None:
        assert windings_lines(None) == []
        assert windings_lines({}) == []

    def test_lines_of_a_stage_with_both_windings(self) -> None:
        lines = windings_lines(SUMMARY, {"ra": 0.71})
        assert lines == [
            t("amp.windings_line", tap="43", cathode="10.0", beta="0.091",
              kappa="0.482"),
            t("amp.windings_load_line", tube="9.68", anode="8.00")
            + "  " + t("amp.windings_ri", ri="0.71"),
            t("amp.windings_drive_line", lo="-32.0", hi="+12.0",
              gklo="-18.9", gkhi="-1.6"),
            t("amp.windings_cathode_line", lo="-13.1", hi="+13.6"),
            t("amp.windings_screen_line", lo="228", hi="366", rest="298"),
        ]

    def test_screen_tap_alone_has_no_cathode_line(self) -> None:
        summary = dict(SUMMARY, cathode_winding=0.0, beta=0.0, kappa=0.43)
        lines = windings_lines(summary)
        assert t("amp.windings_cathode_line", lo="-13.1",
                 hi="+13.6") not in lines
        assert len(lines) == 4

    def test_fixed_screen_has_no_screen_line(self) -> None:
        summary = dict(SUMMARY, screen_tap=-1.0, cathode_winding=1.0,
                       beta=0.5, kappa=0.0)
        lines = windings_lines(summary)
        assert len(lines) == 4
        assert lines[-1] == t("amp.windings_cathode_line", lo="-13.1",
                              hi="+13.6")

    def test_without_a_known_swing_only_the_static_lines(self) -> None:
        static = {key: SUMMARY[key] for key in (
            "screen_tap", "cathode_winding", "beta", "kappa",
            "load_anode_kohm", "load_tube_kohm")}
        assert len(windings_lines(static)) == 2

    def test_single_ended_panel_carries_the_lines(self) -> None:
        dist = {"hd2": 1.0, "hd3": 0.5, "thd": 1.12, "pout_mw": 2500.0,
                "ug1_0": -7.0, "ua_0": 245.0, "ia_0": 45.0,
                "half_swing": 14.0}
        html = format_source_results(
            SourceResult(dist=dist, windings=dict(SUMMARY)), 12.0)
        assert t("amp.windings_load_line", tube="9.68",
                 anode="8.00") in html
        plain = format_source_results(SourceResult(dist=dist), 12.0)
        assert t("amp.windings_load_line", tube="9.68",
                 anode="8.00") not in plain


class TestPushPullPanel:
    """End to end: the engine's summary reaches the result panel."""

    def _html(self, el84, **windings: object) -> str:
        from app.amplifier_tab import AmplifierTab
        model, points = el84
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                        series_models={0: model})
        result = engine.analyze(AmpParams(
            ub=300.0, ug1_bias=-10.0, half_swing=20.0, circuit=CIRCUIT_PP,
            pp_raa=RAA_KOHM, ug2_filter=250.0, hd_method=HD_METHOD_DFT,
            series_id=0, sources=[SOURCE_MEASUREMENTS], **windings))
        tab = AmplifierTab()
        try:
            return tab.format_results_html(result)
        finally:
            tab.close()

    def test_load_is_shown_as_specified_and_as_the_tube_sees_it(
        self, el84,
    ) -> None:
        html = self._html(el84, cathode_winding=GAMMA)
        # the heading keeps the load the transformer is specified with
        assert t("amp.pp_summary", ra_aa="8.0", ra_per_tube="2.00") in html
        assert t("amp.windings_load_line", tube="9.68", anode="8.00") in html
        assert t("amp.windings_line", tap="0", cathode="10.0",
                 beta="0.091", kappa="0.091") in html

    def test_plain_pair_has_no_windings_block(self, el84) -> None:
        html = self._html(el84)
        assert t("amp.pp_summary", ra_aa="8.0", ra_per_tube="2.00") in html
        assert "9.68" not in html


class TestToolsUseTheStage:
    """The buttons that sweep on their own must sweep THIS stage."""

    @staticmethod
    def _host(el84, circuit: str) -> AmplifierController:
        model, points = el84
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None,
                        is_triode=False, series_models={0: model})
        return window_of_tools(engine, AmpParams(
            ub=300.0, ra=SE_RA_KOHM, ug1_bias=-7.0, half_swing=6.0,
            circuit=circuit, pp_raa=RAA_KOHM, ug2_filter=250.0,
            series_id=0, sources=[MODEL_TYPE_KOREN], ul_tap=0.4,
            cathode_winding=GAMMA, ra_dc=WINDING_DC_KOHM), screen=250.0)

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_auto_bias_gets_the_stage_model(
        self, el84, monkeypatch, circuit: str,
    ) -> None:
        stages = stages_auto_q_weighs(monkeypatch, self._host(el84, circuit))
        assert stages
        for stage in stages:
            assert isinstance(stage, CoupledStageModel)
            assert stage.beta == pytest.approx(GAMMA / (1.0 + GAMMA))
            assert stage.ub == 300.0
            assert stage.ug2_supply == 250.0

    def test_load_sweep_of_a_transformer_stage(self, el84, monkeypatch) -> None:
        from lm19 import amp_engine
        host = self._host(el84, CIRCUIT_SE_XFMR)
        seen: Dict[str, object] = {}

        def fake(points, ub, **kwargs):
            seen.update(kwargs)
            return [{"ra": 4.4, "thd": 1.0}]

        # the button takes the load sweep of the engine
        monkeypatch.setattr(amp_engine, "sweep_ra", fake)
        host.optimize_ra()
        assert seen["transformer"] is True
        assert seen["ra_dc"] == WINDING_DC_KOHM
        assert isinstance(seen["model"], CoupledStageModel)
        assert seen["coupling"].cathode_winding == GAMMA
        assert seen["coupling"].screen_tap == 0.4
        host.panel.set_stage_load.assert_called_once_with(4.4)

    def test_load_sweep_of_a_resistive_stage_is_unchanged(
        self, el84, monkeypatch,
    ) -> None:
        from lm19 import amp_engine
        host = self._host(el84, CIRCUIT_SE)
        seen: Dict[str, object] = {}

        def fake(points, ub, **kwargs):
            seen.update(kwargs)
            return [{"ra": 4.4, "thd": 1.0}]

        monkeypatch.setattr(amp_engine, "sweep_ra", fake)
        host.optimize_ra()
        assert seen["transformer"] is False
        assert seen["coupling"].is_identity
        assert not isinstance(seen["model"], CoupledStageModel)
        host.panel.ra_spin.setValue.assert_called_once_with(4.4)


class TestLoadSweepDialogSaysWhatItLeavesOut:
    """The load sweep of the plot runs on the measured curves: it cannot
    see the windings, and its title has to say so."""

    # rows as the load sweeps give them: each carries its own THD
    _ROWS = [{"ra": 4.0, "hd2": 2.0, "hd3": 1.0, "thd": math.hypot(2.0, 1.0),
              "pout_mw": 3000.0, "half_swing": 4.0},
             {"ra": 8.0, "hd2": 1.0, "hd3": 1.5, "thd": math.hypot(1.0, 1.5),
              "pout_mw": 4000.0, "half_swing": 4.0}]

    def _title(self, monkeypatch, **params: object) -> str:
        from app import ra_sweep_dialog
        titles: List[str] = []

        class _Dialog(QDialog):
            def exec(self) -> int:
                titles.append(self.windowTitle())
                return 0

        monkeypatch.setattr(ra_sweep_dialog, "QDialog", _Dialog)
        for sweep in ("sweep_ra", "sweep_ra_pp", "sweep_follower_load"):
            monkeypatch.setattr(f"lm19.amplifier.{sweep}",
                                lambda *a, **k: list(self._ROWS))
        ra_sweep_dialog.show_ra_sweep(
            None, [{"ua": 100.0, "ug1": -5.0, "ia": 20.0}], AmpParams(**params))
        assert len(titles) == 1
        return titles[0]

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    @pytest.mark.parametrize("windings", (
        {"ul_tap": 0.43}, {"cathode_winding": GAMMA}))
    def test_windings_are_named_as_left_out(
        self, monkeypatch, circuit: str, windings: Dict[str, float],
    ) -> None:
        assert t("plot.Wl_no_windings") in self._title(
            monkeypatch, circuit=circuit, **windings)

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_plain_stage_has_nothing_left_out(
        self, monkeypatch, circuit: str,
    ) -> None:
        assert t("plot.Wl_no_windings") not in self._title(
            monkeypatch, circuit=circuit)

    @pytest.mark.parametrize(
        "circuit", sorted(CIRCUITS - TRANSFORMER_CIRCUITS))
    def test_a_stage_without_a_transformer_has_no_windings_to_leave_out(
        self, monkeypatch, circuit: str,
    ) -> None:
        assert t("plot.Wl_no_windings") not in self._title(
            monkeypatch, circuit=circuit, ul_tap=0.43, cathode_winding=GAMMA)
