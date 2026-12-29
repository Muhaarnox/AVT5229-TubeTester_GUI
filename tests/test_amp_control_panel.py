"""Tests for AmpControlPanel and bidirectional spin sync."""


import pytest


from i18n_setup import t
from app.amp_control_panel import AmpControlPanel
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CLASS_A_POWER_ABSOLUTE,
    CLASS_A_POWER_PERCENT,
    MIN_SWING_V,
    OPT_TARGET_BALANCED,
    OPT_TARGET_MAX_POUT,
    OPT_TARGET_MIN_THD,
    CLASS_A_POWER_OFF,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from lm19.constants import MODEL_TYPE_DEMPWOLF, MODEL_TYPE_KOREN

pytestmark = [pytest.mark.smoke_ui, pytest.mark.usefixtures("qapp")]


# ═══════════════════════════════════════════════════════════════════
# 1. params_snapshot
# ═══════════════════════════════════════════════════════════════════

class TestParamsSnapshot:
    def test_returns_amp_params(self):
        panel = AmpControlPanel()
        p = panel.params_snapshot()
        assert p.ub == panel.ub_spin.value()
        assert p.ra == panel.ra_spin.value()
        assert p.ug1_bias == panel.ug1_spin.value()
        panel.close()

    def test_reflects_changed_values(self):
        panel = AmpControlPanel()
        panel.ub_spin.setValue(300.0)
        panel.ra_spin.setValue(8.0)
        panel.ug1_spin.setValue(-10.0)
        panel.swing_spin.setValue(2.5)
        p = panel.params_snapshot()
        assert p.ub == 300.0
        assert p.ra == 8.0
        assert p.ug1_bias == -10.0
        assert p.half_swing == 2.5
        panel.close()

    def test_show_hd45_default_false(self):
        panel = AmpControlPanel()
        p = panel.params_snapshot()
        assert p.show_hd45 is False
        panel.close()

    def test_show_hd45_toggled(self):
        panel = AmpControlPanel()
        panel.show_hd45_cb.setChecked(True)
        p = panel.params_snapshot()
        assert p.show_hd45 is True
        panel.close()

    def test_show_gzp_default_false(self):
        panel = AmpControlPanel()
        p = panel.params_snapshot()
        assert p.show_gzp is False
        panel.close()

    def test_show_gzp_toggled(self):
        panel = AmpControlPanel()
        panel.show_gzp_cb.setChecked(True)
        p = panel.params_snapshot()
        assert p.show_gzp is True
        panel.close()


# ═══════════════════════════════════════════════════════════════════
# Optimizer section
# ═══════════════════════════════════════════════════════════════════

class TestOptimizerSection:

    def test_optimizer_constraints_default(self):
        panel = AmpControlPanel()
        c = panel.optimizer_constraints()
        assert c.target == OPT_TARGET_MIN_THD
        assert c.pout_min_w == 0.0
        assert c.pa_max_w == panel.pa_max_spin.value()
        panel.close()

    def test_optimizer_constraints_changed(self):
        panel = AmpControlPanel()
        panel.optimizer.opt_target_combo.setCurrentIndex(1)  # max_pout
        panel.optimizer.opt_pout_min_spin.setValue(1.0)
        panel.optimizer.opt_thd_max_spin.setValue(5.0)
        c = panel.optimizer_constraints()
        assert c.target == OPT_TARGET_MAX_POUT
        assert c.pout_min_w == 1.0
        assert c.thd_max_pct == 5.0
        panel.close()

    def test_the_ranges_of_a_run_change_with_their_fields_and_with_the_section(self):
        """Closed, the section has no ranges at all."""
        panel = AmpControlPanel()
        section, told = panel.optimizer, []
        section.optimizer_ranges_changed.connect(lambda: told.append(True))
        moves = [lambda: section.setChecked(True), *(field.stepDown for field in (
            *section.supply_fields(), *section.screen_fields())), lambda: section.setChecked(False)]
        for number, move in enumerate(moves, start=1):
            move()
            assert len(told) == number
        panel.close()

    # ── Class-A power threshold (PP filter) ─────────────────────

    def test_class_a_widgets_exist(self):
        panel = AmpControlPanel()
        # Default: off, spin disabled
        assert panel.optimizer.opt_class_a_mode_combo.currentData() == CLASS_A_POWER_OFF
        assert panel.optimizer.opt_class_a_value_spin.isEnabled() is False
        panel.close()

    def test_class_a_mode_off_disables_spin(self):
        panel = AmpControlPanel()
        panel.optimizer.opt_class_a_mode_combo.setCurrentIndex(1)  # absolute
        assert panel.optimizer.opt_class_a_value_spin.isEnabled() is True
        panel.optimizer.opt_class_a_mode_combo.setCurrentIndex(0)  # off
        assert panel.optimizer.opt_class_a_value_spin.isEnabled() is False
        panel.close()

    def test_class_a_mode_absolute_suffix(self):
        panel = AmpControlPanel()
        panel.optimizer.opt_class_a_mode_combo.setCurrentIndex(1)  # absolute
        assert panel.optimizer.opt_class_a_value_spin.suffix().strip() == "W"
        panel.close()

    def test_class_a_mode_percent_suffix(self):
        panel = AmpControlPanel()
        panel.optimizer.opt_class_a_mode_combo.setCurrentIndex(2)  # percent
        assert panel.optimizer.opt_class_a_value_spin.suffix().strip() == "%"
        panel.close()

    def test_class_a_constraints_propagate_off(self):
        panel = AmpControlPanel()
        # Default state
        c = panel.optimizer_constraints()
        assert c.class_a_power_mode == CLASS_A_POWER_OFF
        assert c.class_a_power_value == 0.0
        panel.close()

    @staticmethod
    def _pair(panel):
        """Where class A ends is a question of a pair alone."""
        combo = panel.circuit_combo
        combo.setCurrentIndex(combo.findData(CIRCUIT_PP))

    def test_class_a_constraint_does_not_act_without_a_pair(self):
        panel = AmpControlPanel()
        panel.optimizer.opt_class_a_mode_combo.setCurrentIndex(1)  # absolute
        panel.optimizer.opt_class_a_value_spin.setValue(3.5)
        # the row is not shown for a single tube: it must not act
        assert panel.optimizer_constraints().class_a_power_mode == CLASS_A_POWER_OFF
        self._pair(panel)
        assert panel.optimizer_constraints().class_a_power_mode == CLASS_A_POWER_ABSOLUTE
        panel.close()

    def test_class_a_constraints_propagate_absolute(self):
        panel = AmpControlPanel()
        self._pair(panel)
        panel.optimizer.opt_class_a_mode_combo.setCurrentIndex(1)  # absolute
        panel.optimizer.opt_class_a_value_spin.setValue(3.5)
        c = panel.optimizer_constraints()
        assert c.class_a_power_mode == CLASS_A_POWER_ABSOLUTE
        assert c.class_a_power_value == 3.5
        panel.close()

    def test_class_a_constraints_propagate_percent(self):
        panel = AmpControlPanel()
        self._pair(panel)
        panel.optimizer.opt_class_a_mode_combo.setCurrentIndex(2)  # percent
        panel.optimizer.opt_class_a_value_spin.setValue(20.0)
        c = panel.optimizer_constraints()
        assert c.class_a_power_mode == CLASS_A_POWER_PERCENT
        assert c.class_a_power_value == 20.0
        panel.close()

    def test_hd_method_propagates_to_optimizer_constraints(self):
        """UI hd_method_combo flows into OptimizerConstraints.hd_method."""
        panel = AmpControlPanel()
        # auto/chebyshev/dft/5point are the 4 options
        for idx, expected in enumerate([HD_METHOD_AUTO, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT, HD_METHOD_5POINT]):
            panel.hd_method_combo.setCurrentIndex(idx)
            c = panel.optimizer_constraints()
            assert c.hd_method == expected, f"index={idx}"
        panel.close()

    def test_apply_best_and_top_n_buttons_exist(self):
        """Post-run action buttons present and disabled by default."""
        panel = AmpControlPanel()
        assert panel.optimizer.opt_apply_btn.isEnabled() is False
        assert panel.optimizer.opt_top_n_btn.isEnabled() is False
        panel.close()

    def test_apply_best_button_emits_signal(self):
        panel = AmpControlPanel()
        panel.optimizer.set_result_available(True)
        captured = []
        panel.optimizer.optimizer_apply_best.connect(lambda: captured.append(True))
        panel.optimizer.opt_apply_btn.click()
        assert captured == [True]
        panel.close()

    def test_top_n_button_emits_signal(self):
        panel = AmpControlPanel()
        panel.optimizer.set_result_available(True)
        captured = []
        panel.optimizer.optimizer_show_top_n.connect(lambda: captured.append(True))
        panel.optimizer.opt_top_n_btn.click()
        assert captured == [True]
        panel.close()

    def test_post_run_buttons_disabled_during_run(self):
        """Starting a new run disables Apply/Top-N (prevents stale-result clicks)."""
        panel = AmpControlPanel()
        panel.optimizer.set_result_available(True)
        assert panel.optimizer.opt_apply_btn.isEnabled() is True
        panel.optimizer.set_running(True)
        assert panel.optimizer.opt_apply_btn.isEnabled() is False
        assert panel.optimizer.opt_top_n_btn.isEnabled() is False
        panel.close()

    def test_set_optimizer_result_available_toggles_both(self):
        panel = AmpControlPanel()
        panel.optimizer.set_result_available(True)
        assert panel.optimizer.opt_apply_btn.isEnabled() is True
        assert panel.optimizer.opt_top_n_btn.isEnabled() is True
        panel.optimizer.set_result_available(False)
        assert panel.optimizer.opt_apply_btn.isEnabled() is False
        assert panel.optimizer.opt_top_n_btn.isEnabled() is False
        panel.close()

    # ── Target tooltips + balanced_weight control ────────────────

    def test_target_combo_has_tooltip(self):
        panel = AmpControlPanel()
        tip = panel.optimizer.opt_target_combo.toolTip()
        assert t("amp.opt_balanced").lower() in tip.lower()
        panel.close()

    def test_target_combo_items_have_tooltips(self):
        from PySide6.QtCore import Qt
        panel = AmpControlPanel()
        # 3 items: min_thd / max_pout / balanced — each has its own tip
        for i in range(3):
            tip = panel.optimizer.opt_target_combo.itemData(i, Qt.ItemDataRole.ToolTipRole)
            assert tip, f"item {i} missing tooltip"
        panel.close()

    def test_balanced_weight_hidden_by_default(self):
        """min_thd is the default target → weight controls hidden."""
        panel = AmpControlPanel()
        assert panel.optimizer.opt_balanced_weight_label.isHidden()
        assert panel.optimizer.opt_balanced_weight_spin.isHidden()
        panel.close()

    def test_balanced_weight_visible_when_balanced_selected(self):
        panel = AmpControlPanel()
        # Find 'balanced' index
        for i in range(panel.optimizer.opt_target_combo.count()):
            if panel.optimizer.opt_target_combo.itemData(i) == OPT_TARGET_BALANCED:
                panel.optimizer.opt_target_combo.setCurrentIndex(i)
                break
        panel.show()  # required so isHidden reflects layout state
        assert not panel.optimizer.opt_balanced_weight_spin.isHidden()
        panel.close()

    def test_balanced_weight_hidden_again_when_other_target(self):
        panel = AmpControlPanel()
        panel.show()
        # Switch to balanced first
        for i in range(panel.optimizer.opt_target_combo.count()):
            if panel.optimizer.opt_target_combo.itemData(i) == OPT_TARGET_BALANCED:
                panel.optimizer.opt_target_combo.setCurrentIndex(i)
                break
        assert not panel.optimizer.opt_balanced_weight_spin.isHidden()
        # Switch back to min_thd
        for i in range(panel.optimizer.opt_target_combo.count()):
            if panel.optimizer.opt_target_combo.itemData(i) == OPT_TARGET_MIN_THD:
                panel.optimizer.opt_target_combo.setCurrentIndex(i)
                break
        assert panel.optimizer.opt_balanced_weight_spin.isHidden()
        panel.close()

    def test_balanced_weight_default_is_half(self):
        panel = AmpControlPanel()
        assert panel.optimizer.opt_balanced_weight_spin.value() == 0.5
        panel.close()

    def test_balanced_weight_propagates_to_constraints(self):
        panel = AmpControlPanel()
        panel.optimizer.opt_balanced_weight_spin.setValue(0.8)
        c = panel.optimizer_constraints()
        assert c.balanced_weight == 0.8
        panel.close()

    def test_balanced_weight_range(self):
        panel = AmpControlPanel()
        assert panel.optimizer.opt_balanced_weight_spin.minimum() == 0.0
        # Range goes up to 20 — typical Pout-priority needs w≥5 to flip
        # the "best" away from the lowest-THD point.
        assert panel.optimizer.opt_balanced_weight_spin.maximum() == 20.0
        panel.close()

    def test_balanced_weight_high_value_actually_changes_best(self):
        """Sanity: a high balanced_weight must shift optimizer's pick
        toward higher Pout. Default 0.5 is too small for visible flip."""
        from lm19.tube_sim import quick_triode
        from lm19.optimizer import OptimizerConstraints, optimize_measurements
        _, pts = quick_triode("12AU7")
        common = dict(
            target=OPT_TARGET_BALANCED,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=8, ra_steps=8, pa_max_w=2.75, pout_min_w=0.05,
        )
        r_low = optimize_measurements(
            pts, ub=250.0,
            constraints=OptimizerConstraints(balanced_weight=0.5, **common),
        )
        r_high = optimize_measurements(
            pts, ub=250.0,
            constraints=OptimizerConstraints(balanced_weight=15.0, **common),
        )
        assert r_low.best and r_high.best
        assert r_high.best.pout_mw > r_low.best.pout_mw, (
            f"high w={15} Pout={r_high.best.pout_mw} not > "
            f"low w=0.5 Pout={r_low.best.pout_mw}"
        )

    def test_append_optimizer_status_preserves_existing(self):
        """append_status keeps the prior text (e.g. HD method line)."""
        panel = AmpControlPanel()
        panel.optimizer.set_status("Grid: 100 pts\nHD method: dft")
        panel.optimizer.append_status("Applied: Ub=250V")
        assert "HD method: dft" in panel.optimizer.opt_status_label.text()
        assert "Applied: Ub=250V" in panel.optimizer.opt_status_label.text()
        panel.close()

    def test_append_optimizer_status_handles_empty(self):
        panel = AmpControlPanel()
        panel.optimizer.set_status("")
        panel.optimizer.append_status("Applied: foo")
        assert panel.optimizer.opt_status_label.text() == "Applied: foo"
        panel.close()

    def test_pp_ra_dc_spin_exists_with_default(self):
        """PP half-primary winding DC resistance — new field for full
        transformer modelling parity with SE Transformer mode."""
        panel = AmpControlPanel()
        assert panel.pp_ra_dc_spin.value() == 0.1
        assert panel.pp_ra_dc_spin.minimum() == 0.0
        assert panel.pp_ra_dc_spin.maximum() == 5.0
        panel.close()

    def test_pp_ra_dc_propagates_to_optimizer_constraints(self):
        panel = AmpControlPanel()
        panel.pp_ra_dc_spin.setValue(0.3)
        c = panel.optimizer_constraints()
        assert c.pp_ra_dc == 0.3
        panel.close()

    def test_pp_ra_dc_propagates_to_amp_params(self):
        panel = AmpControlPanel()
        panel.pp_ra_dc_spin.setValue(0.25)
        params = panel.params_snapshot()
        assert params.pp_ra_dc == 0.25
        panel.close()

    def test_optimizer_status_label_is_copyable(self):
        """Result field must allow text selection by mouse for copy/paste."""
        from PySide6.QtCore import Qt
        panel = AmpControlPanel()
        flags = panel.optimizer.opt_status_label.textInteractionFlags()
        assert flags & Qt.TextInteractionFlag.TextSelectableByMouse
        panel.close()

    def test_optimize_requested_signal(self):
        panel = AmpControlPanel()
        received = []
        panel.optimizer.optimize_requested.connect(lambda: received.append(True))
        # Emit clicked directly (button hidden in collapsed section in offscreen)
        panel.optimizer.opt_run_btn.clicked.emit()
        assert len(received) == 1
        panel.close()

    def test_set_optimizer_status(self):
        panel = AmpControlPanel()
        panel.optimizer.set_status("test status")
        assert panel.optimizer.opt_status_label.text() == "test status"
        panel.close()

    def test_optimizer_has_cancel_and_progress(self):
        panel = AmpControlPanel()
        # Initially hidden (offscreen: use isHidden, not isVisible)
        assert panel.optimizer.opt_cancel_btn.isHidden()
        assert panel.optimizer.opt_progress.isHidden()
        panel.close()

    def test_optimizer_running_state(self):
        panel = AmpControlPanel()
        panel.optimizer.set_running(True)
        assert not panel.optimizer.opt_cancel_btn.isHidden()
        assert not panel.optimizer.opt_progress.isHidden()
        assert panel.optimizer.opt_run_btn.isHidden()

        panel.optimizer.set_running(False)
        assert panel.optimizer.opt_cancel_btn.isHidden()
        assert panel.optimizer.opt_progress.isHidden()
        assert not panel.optimizer.opt_run_btn.isHidden()
        panel.close()

    def test_optimizer_progress_update(self):
        panel = AmpControlPanel()
        panel.optimizer.set_running(True)
        panel.optimizer.set_progress(42, "Grid sweep...")
        assert panel.optimizer.opt_progress.value() == 42
        panel.close()


# ═══════════════════════════════════════════════════════════════════
# 3. settings_changed signal
# ═══════════════════════════════════════════════════════════════════

class TestSettingsSignal:
    def test_settings_changed_emitted_on_ub_change(self):
        panel = AmpControlPanel()
        received = []
        panel.settings_changed.connect(lambda: received.append(True))
        panel.ub_spin.setValue(300.0)
        assert len(received) > 0
        panel.close()

    def test_settings_changed_emitted_on_circuit_change(self):
        panel = AmpControlPanel()
        received = []
        panel.settings_changed.connect(lambda: received.append(True))
        panel.circuit_combo.setCurrentIndex(1)
        assert len(received) > 0
        panel.close()

    def test_settings_changed_emitted_on_ra_change(self):
        panel = AmpControlPanel()
        received = []
        panel.settings_changed.connect(lambda: received.append(True))
        panel.ra_spin.setValue(10.0)
        assert len(received) > 0
        panel.close()

    def test_settings_changed_emitted_on_nfb_toggle(self):
        panel = AmpControlPanel()
        received = []
        panel.settings_changed.connect(lambda: received.append(True))
        panel.nfb_check.setChecked(True)
        assert len(received) > 0
        panel.close()

    def test_no_signal_during_set_series_items(self):
        panel = AmpControlPanel()
        received = []
        panel.settings_changed.connect(lambda: received.append(True))
        panel.set_series_items({1: "Scan 1", 2: "Scan 2"})
        assert len(received) == 0
        panel.close()


# ═══════════════════════════════════════════════════════════════════
# 4. params_snapshot per circuit type
# ═══════════════════════════════════════════════════════════════════

class TestParamsSnapshotCircuits:
    def test_se_circuit(self):
        panel = AmpControlPanel()
        panel.circuit_combo.setCurrentIndex(0)  # SE
        p = panel.params_snapshot()
        assert p.circuit == CIRCUIT_SE
        panel.close()

    def test_se_xfmr_circuit_includes_ra_dc(self):
        panel = AmpControlPanel()
        idx = panel.circuit_combo.findData(CIRCUIT_SE_XFMR)
        panel.circuit_combo.setCurrentIndex(idx)
        panel.xfmr_ra_dc_spin.setValue(0.1)
        p = panel.params_snapshot()
        assert p.circuit == CIRCUIT_SE_XFMR
        assert p.ra_dc == 0.1
        panel.close()

    def test_cf_circuit_includes_rk_rl(self):
        panel = AmpControlPanel()
        idx = panel.circuit_combo.findData(CIRCUIT_CF)
        panel.circuit_combo.setCurrentIndex(idx)
        panel.cf_rk_spin.setValue(15.0)
        panel.cf_rl_spin.setValue(20.0)
        p = panel.params_snapshot()
        assert p.circuit == CIRCUIT_CF
        assert p.cf_rk == 15.0
        assert p.cf_rl == 20.0
        panel.close()

    def test_pp_circuit_includes_raa(self):
        panel = AmpControlPanel()
        idx = panel.circuit_combo.findData(CIRCUIT_PP)
        panel.circuit_combo.setCurrentIndex(idx)
        panel.pp_raa_spin.setValue(10.0)
        p = panel.params_snapshot()
        assert p.circuit == CIRCUIT_PP
        assert p.pp_raa == 10.0
        panel.close()

    def test_pp_matched_by_default(self):
        panel = AmpControlPanel()
        p = panel.params_snapshot()
        assert p.pp_matched is True
        assert p.pp_tube_b_sid is None
        panel.close()

    def test_pp_unmatched_reads_tube_b(self):
        panel = AmpControlPanel()
        panel.pp_matched_check.setChecked(False)
        panel.pp_tube_b_combo.addItem("Other tube", 42)
        panel.pp_tube_b_combo.setCurrentIndex(0)
        p = panel.params_snapshot()
        assert p.pp_matched is False
        assert p.pp_tube_b_sid == 42
        panel.close()

    def test_swing_zero_becomes_none(self):
        panel = AmpControlPanel()
        panel.swing_spin.setValue(0.0)
        p = panel.params_snapshot()
        assert p.half_swing is None
        panel.close()

    @pytest.mark.parametrize("swing", [0.05, MIN_SWING_V])
    def test_a_swing_set_is_asked_however_small(self, swing):
        """Only 0 means none: a small swing goes to the engine as set, and
        the engine refuses it by name when it is too small to read."""
        panel = AmpControlPanel()
        panel.swing_spin.setValue(swing)
        assert panel.params_snapshot().half_swing == pytest.approx(swing)
        panel.close()

    def test_nfb_disabled_returns_none(self):
        panel = AmpControlPanel()
        panel.nfb_check.setChecked(False)
        p = panel.params_snapshot()
        assert p.nfb_db is None
        panel.close()

    def test_nfb_enabled_returns_value(self):
        panel = AmpControlPanel()
        panel.nfb_check.setChecked(True)
        panel.nfb_spin.setValue(6.0)
        p = panel.params_snapshot()
        assert p.nfb_db == 6.0
        panel.close()


# ═══════════════════════════════════════════════════════════════════
# 5. show_results
# ═══════════════════════════════════════════════════════════════════

class TestShowResults:
    def test_sets_label_text(self):
        panel = AmpControlPanel()
        panel.show_results("<b>THD=3.2%</b>")
        assert "THD=3.2%" in panel.results_label.text()
        panel.close()

    def test_html_preserved(self):
        panel = AmpControlPanel()
        panel.show_results("<table><tr><td>x</td></tr></table>")
        assert "<table>" in panel.results_label.text()
        panel.close()


# ═══════════════════════════════════════════════════════════════════
# 6. set_series_items
# ═══════════════════════════════════════════════════════════════════

class TestSetSeriesItems:
    def test_populates_combo(self):
        panel = AmpControlPanel()
        panel.set_series_items({1: "Scan 1", 2: "Scan 2"})
        assert panel.source_combo.count() == 2
        panel.close()

    def test_selects_current_sid(self):
        panel = AmpControlPanel()
        panel.set_series_items({10: "A", 20: "B"}, current_sid=20)
        assert panel.source_combo.currentData() == 20
        panel.close()

    def test_empty_dict(self):
        panel = AmpControlPanel()
        panel.set_series_items({})
        assert panel.source_combo.count() == 0
        panel.close()

    def test_replaces_existing(self):
        panel = AmpControlPanel()
        panel.set_series_items({1: "First"})
        panel.set_series_items({2: "Second", 3: "Third"})
        assert panel.source_combo.count() == 2
        panel.close()


# ═══════════════════════════════════════════════════════════════════
# 7. the second tubes of a pair
# ═══════════════════════════════════════════════════════════════════

class TestTheSecondTubesOfAPair:
    """Which tube stands in the pair, only the user says: the list never
    chooses, nor holds the analysed one."""

    SERIES = {1: "First", 2: "Second", 3: "Third"}

    @staticmethod
    def _listed(panel: AmpControlPanel) -> dict:
        combo = panel.pp_tube_b_combo
        return {combo.itemData(i): combo.itemText(i) for i in range(combo.count())}

    def _chosen(self, panel: AmpControlPanel):
        return panel.pp_tube_b_combo.currentData()

    def test_the_list_holds_the_others_and_none_is_chosen(self):
        panel = AmpControlPanel()
        panel.set_series_items(self.SERIES, current_sid=2)
        assert self._listed(panel) == {1: "First", 3: "Third"}
        assert self._chosen(panel) is None
        # ... and its place says what to do
        assert panel.pp_tube_b_combo.placeholderText() == t("amp.pp_tube_b_not_chosen")
        panel.close()

    def test_the_choice_stays_when_the_lists_are_filled_again(self):
        panel = AmpControlPanel()
        panel.set_series_items(self.SERIES, current_sid=1)
        panel.pp_tube_b_combo.setCurrentIndex(1)
        assert self._chosen(panel) == 3
        panel.set_series_items(self.SERIES, current_sid=1)
        assert self._chosen(panel) == 3
        panel.close()

    def test_another_source_leaves_the_choice_and_is_out_of_the_list(self):
        panel = AmpControlPanel()
        panel.set_series_items(self.SERIES, current_sid=1)
        panel.pp_tube_b_combo.setCurrentIndex(1)
        panel.source_combo.setCurrentIndex(panel.source_combo.findData(2))
        assert self._listed(panel) == {1: "First", 3: "Third"}
        assert self._chosen(panel) == 3
        panel.close()

    def test_the_second_tube_made_the_source_leaves_none_chosen(self):
        panel = AmpControlPanel()
        panel.pp_matched_check.setChecked(False)
        panel.set_series_items(self.SERIES, current_sid=1)
        panel.pp_tube_b_combo.setCurrentIndex(1)
        panel.source_combo.setCurrentIndex(panel.source_combo.findData(3))
        assert self._chosen(panel) is None
        assert panel.params_snapshot().pp_tube_b_sid is None
        assert self._listed(panel) == {1: "First", 2: "Second"}
        panel.close()

    def test_the_number_given_to_another_measurement_is_no_choice(self):
        """Shown from Compare, the measurements are numbered from one again:
        the tube chosen is found by what was measured, not by its number."""
        panel = AmpControlPanel()
        panel.set_series_items(self.SERIES, current_sid=1,
                               contents={1: "a", 2: "b", 3: "c"})
        panel.pp_tube_b_combo.setCurrentIndex(1)
        assert self._chosen(panel) == 3
        # the same measurement under another number
        panel.set_series_items({1: "First", 2: "Third"}, current_sid=1,
                               contents={1: "a", 2: "c"})
        assert self._chosen(panel) == 2
        # another measurement under the same number
        panel.set_series_items({1: "First", 2: "Other"}, current_sid=1,
                               contents={1: "a", 2: "x"})
        assert self._chosen(panel) is None
        panel.close()

    def test_a_model_of_the_tube_is_that_tube(self):
        """... on either side of the pair; a model of another is another."""
        panel = AmpControlPanel()
        panel.set_series_items(self.SERIES, current_sid=1, fitted_to={2: 1})
        assert self._listed(panel) == {3: "Third"}
        panel.source_combo.setCurrentIndex(panel.source_combo.findData(2))
        assert self._listed(panel) == {3: "Third"}
        panel.source_combo.setCurrentIndex(panel.source_combo.findData(3))
        assert self._listed(panel) == {1: "First", 2: "Second"}
        panel.close()

    def test_two_copies_of_one_measurement_are_told_by_their_numbers(self):
        panel = AmpControlPanel()
        copies = {1: "a", 2: "b", 3: "b"}
        panel.set_series_items(self.SERIES, current_sid=1, contents=copies)
        panel.pp_tube_b_combo.setCurrentIndex(1)
        panel.set_series_items(self.SERIES, current_sid=1, contents=copies)
        assert self._chosen(panel) == 3
        panel.close()

    def test_the_choice_of_another_source_is_told_once(self):
        """... and filling the lists is no choice of the user's."""
        panel = AmpControlPanel()
        told = []
        panel.source_chosen.connect(told.append)
        panel.set_series_items(self.SERIES, current_sid=1)
        assert told == []
        panel.source_combo.setCurrentIndex(panel.source_combo.findData(3))
        assert told == [3]
        panel.close()


# ═══════════════════════════════════════════════════════════════════
# 8. set_available_models
# ═══════════════════════════════════════════════════════════════════

class TestSetAvailableModels:
    def test_adds_models_to_data_source(self):
        panel = AmpControlPanel()
        panel.set_available_models({MODEL_TYPE_KOREN: "Koren fit"})
        keys = panel.data_source_combo.checked_keys()
        assert "measurements" in keys
        assert MODEL_TYPE_KOREN in keys
        panel.close()

    def test_no_models_only_measurements(self):
        panel = AmpControlPanel()
        panel.set_available_models({})
        keys = panel.data_source_combo.checked_keys()
        assert keys == ["measurements"]
        panel.close()

    def test_preserves_unchecked_state(self):
        """Previously unchecked sources stay unchecked after model update."""
        panel = AmpControlPanel()
        panel.set_available_models({MODEL_TYPE_KOREN: "Koren"})
        # Uncheck koren
        model = panel.data_source_combo._model
        for row in range(model.rowCount()):
            item = model.item(row)
            from PySide6.QtCore import Qt
            if item.data(Qt.ItemDataRole.UserRole) == MODEL_TYPE_KOREN:
                item.setCheckState(Qt.CheckState.Unchecked)
        # Re-populate with additional model
        panel.set_available_models({MODEL_TYPE_KOREN: "Koren", MODEL_TYPE_DEMPWOLF: "Dempwolf"})
        keys = panel.data_source_combo.checked_keys()
        assert "measurements" in keys
        assert MODEL_TYPE_DEMPWOLF in keys  # New model → checked
        assert MODEL_TYPE_KOREN not in keys  # Was unchecked → stays unchecked
        panel.close()


# ═══════════════════════════════════════════════════════════════════
# 9. Circuit widget visibility
# ═══════════════════════════════════════════════════════════════════

class TestCircuitWidgetVisibility:
    """Test circuit-specific widget show/hide.

    Note: In offscreen mode, isVisible() requires parent to be shown.
    We use isVisibleTo(panel) or check the internal visibility flag
    via !isHidden() after the widget has been explicitly set visible.
    """

    def test_se_hides_all_circuit_widgets(self):
        panel = AmpControlPanel()
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_SE))
        assert panel._xfmr_widget.isHidden()
        assert panel._cf_widget.isHidden()
        assert panel._pp_widget.isHidden()
        panel.close()

    def test_se_xfmr_shows_xfmr_widget(self):
        panel = AmpControlPanel()
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_SE_XFMR))
        assert not panel._xfmr_widget.isHidden()
        assert panel._cf_widget.isHidden()
        assert panel._pp_widget.isHidden()
        panel.close()

    def test_cf_shows_cf_widget(self):
        panel = AmpControlPanel()
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_CF))
        assert panel._xfmr_widget.isHidden()
        assert not panel._cf_widget.isHidden()
        assert panel._pp_widget.isHidden()
        panel.close()

    def test_pp_shows_pp_widget(self):
        panel = AmpControlPanel()
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_PP))
        assert panel._xfmr_widget.isHidden()
        assert panel._cf_widget.isHidden()
        assert not panel._pp_widget.isHidden()
        panel.close()

    def test_pp_matched_hides_tube_b(self):
        panel = AmpControlPanel()
        panel.pp_matched_check.setChecked(True)
        assert panel.pp_tube_b_combo.isHidden()
        panel.close()

    def test_pp_unmatched_shows_tube_b(self):
        panel = AmpControlPanel()
        panel.pp_matched_check.setChecked(False)
        assert not panel.pp_tube_b_combo.isHidden()
        panel.close()

    def test_nfb_spin_disabled_when_unchecked(self):
        panel = AmpControlPanel()
        panel.nfb_check.setChecked(False)
        assert not panel.nfb_spin.isEnabled()
        panel.close()

    def test_nfb_spin_enabled_when_checked(self):
        panel = AmpControlPanel()
        panel.nfb_check.setChecked(True)
        assert panel.nfb_spin.isEnabled()
        panel.close()


class TestOptimizerRangesGateOnCheckedState:
    """The Ub/Ug2 range gate must follow the collapsible's CHECKED
    state, not isVisible() — visibility is False for a hidden window or an
    offscreen run even when the user expanded the section and set ranges,
    silently dropping them."""

    @staticmethod
    def _panel():
        from app.amp_control_panel import AmpControlPanel
        return AmpControlPanel()

    def test_expanded_offscreen_panel_keeps_ranges(self):
        panel = self._panel()          # never .show()n — isVisible() False
        panel.optimizer.setChecked(True)
        panel.optimizer.opt_ub_min_spin.setValue(200.0)
        panel.optimizer.opt_ub_max_spin.setValue(350.0)
        c = panel.optimizer_constraints()
        assert c.ub_range == (200.0, 350.0),             "expanded section lost its Ub range on a hidden panel"
        assert c.ug2_range is not None

    def test_collapsed_section_drops_ranges(self):
        panel = self._panel()
        panel.optimizer.setChecked(False)
        c = panel.optimizer_constraints()
        assert c.ub_range is None
        assert c.ug2_range is None
