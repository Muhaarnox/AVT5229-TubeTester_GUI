"""The optimizer section of the amplifier panel: what a run is asked, its
buttons, and what it says of itself.

The stage a run is of is the panel's (``AmpControlPanel.optimizer_constraints``);
the section adds what is looked for and where, and knows of the stage only what
its own fields go by: the circuit, and whether the tube has a screen.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget,
)

from app.collapsible import CollapsibleGroup
from app.widget_factory import make_double_spinbox
from i18n_setup import t
from lm19.amplifier.constants import (
    CIRCUIT_PP, CIRCUIT_SE, CLASS_A_POWER_ABSOLUTE, CLASS_A_POWER_OFF, CLASS_A_POWER_PERCENT,
    OPT_TARGET_BALANCED, OPT_TARGET_MAX_POUT, OPT_TARGET_MIN_THD,
)
from lm19.config import LampConfig
from lm19.label_formats import clock_text

# ── module local constants ──
# The supply and the screen voltages the optimizer tries unless the tube
# allows less: then up to what it allows, from two thirds of that on.
_UB_V = (200.0, 350.0)
_UG2_V = (150.0, 300.0)
_LOW_SHARE = 2.0 / 3.0
# How much power is to stay in class A: the unit and the step of the field.
_CLASS_A_FIELD = {CLASS_A_POWER_ABSOLUTE: (" W", 0.5), CLASS_A_POWER_PERCENT: (" %", 5.0)}
_CLASS_A_MOST = 100.0


def _in_lines(text: str) -> str:
    """``text`` for a label of rich text, which draws the ends of its lines and
    the gaps between their parts as single spaces: a status of five lines was
    one paragraph."""
    return text.replace("\n", "<br>").replace("  ", "&nbsp; ")


class OptimizerSection(CollapsibleGroup):
    """Folded up at first; the ranges of Ub and Ug2 act while it is open."""

    optimize_requested = Signal()     # full multi-param optimization
    # the ranges of a run — whether there are any at all is the state of the
    # section — are not those of the run told before
    optimizer_ranges_changed = Signal()
    # the limits every point of a run is held to
    optimizer_limits_changed = Signal()
    optimizer_apply_best = Signal()   # apply the best point to the panel
    optimizer_show_top_n = Signal()   # open the list of the best points

    def __init__(self) -> None:
        super().__init__(t("amp.section_optimizer"), collapsed=True)
        self.setToolTip(t("amp.section_optimizer_tip"))
        self.toggled.connect(self.optimizer_ranges_changed)
        self._circuit = CIRCUIT_SE
        self._has_screen = True
        # why a run leaves the range of the screen alone; "" — it does not
        self._screen_range_off = ""
        # the status of the run itself, without the transient line
        self._status = ""
        layout = QFormLayout(self)
        layout.setSpacing(4)
        self._add_what_is_looked_for(layout)
        self._add_where(layout)
        layout.addRow(self._buttons())
        self._add_what_it_says(layout)
        self.is_filled()

    # ── its rows ──

    def _add_what_is_looked_for(self, layout: QFormLayout) -> None:
        self.opt_target_combo = QComboBox()
        self.opt_target_combo.addItem(t("amp.opt_min_thd"), OPT_TARGET_MIN_THD)
        self.opt_target_combo.addItem(t("amp.opt_max_pout"), OPT_TARGET_MAX_POUT)
        self.opt_target_combo.addItem(t("amp.opt_balanced"), OPT_TARGET_BALANCED)
        self.opt_target_combo.setToolTip(t("amp.opt_target_tip"))
        # Per-item tooltips so user gets explanation when hovering over
        # the dropdown items themselves, not just the closed combobox.
        for i, key in enumerate(("opt_min_thd_tip",
                                 "opt_max_pout_tip",
                                 "opt_balanced_tip")):
            self.opt_target_combo.setItemData(i, t(f"amp.{key}"), Qt.ItemDataRole.ToolTipRole)
        self.opt_target_combo.currentIndexChanged.connect(self._on_target_changed)
        layout.addRow(t("amp.opt_target") + ":", self.opt_target_combo)

        # Balanced weight — visible only when target=balanced. Controls
        # the trade-off in score = THD − w · log10(Pout_mW). Higher w =
        # prefer more output power; lower = prefer lower THD.
        self.opt_balanced_weight_label = QLabel(t("amp.opt_balanced_weight") + ":")
        # Range up to 20 — formula score = THD − w·log₁₀(Pout_mW). Since
        # log10 grows slowly (Pout 100 mW → log = 2; Pout 10 W → log = 4),
        # for typical distortion of a few %, w needs to reach ~5–10 before
        # the choice of "best" actually flips toward higher Pout. 0.5 is
        # only a mild Pout influence.
        self.opt_balanced_weight_spin = make_double_spinbox(
            min_val=0.0, max_val=20.0, value=0.5,
            step=0.5, decimals=2,
            tooltip_key="amp.opt_balanced_weight_tip",
        )
        layout.addRow(self.opt_balanced_weight_label, self.opt_balanced_weight_spin)
        # Hidden by default — initial target is min_thd
        self.opt_balanced_weight_label.setVisible(False)
        self.opt_balanced_weight_spin.setVisible(False)

        self.opt_pout_min_spin = make_double_spinbox(
            min_val=0.0, max_val=50.0, value=0.0,
            step=0.1, suffix=" W",
            tooltip_key="amp.opt_pout_min_tip",
        )
        layout.addRow(t("amp.opt_pout_min") + ":", self.opt_pout_min_spin)

        # THD cap: with target=max_pout this yields the datasheet-style
        # "Pout at X% THD" answer (swing sweep + refine push Pout up to
        # the cap boundary). 0 = off.
        self.opt_thd_max_spin = make_double_spinbox(
            min_val=0.0, max_val=100.0, value=0.0,
            step=0.5, decimals=1, suffix=" %",
            tooltip_key="amp.opt_thd_max_tip",
        )
        layout.addRow(t("amp.opt_thd_max") + ":", self.opt_thd_max_spin)

        # PP class-A power threshold (``optimizer.class_a_power_w``), PP only
        self.opt_class_a_mode_combo = QComboBox()
        self.opt_class_a_mode_combo.addItem(t("amp.class_a_off"), CLASS_A_POWER_OFF)
        self.opt_class_a_mode_combo.addItem(t("amp.class_a_absolute"), CLASS_A_POWER_ABSOLUTE)
        self.opt_class_a_mode_combo.addItem(t("amp.class_a_percent"), CLASS_A_POWER_PERCENT)
        self.opt_class_a_mode_combo.setToolTip(t("amp.class_a_mode_tip"))
        self.opt_class_a_mode_combo.currentIndexChanged.connect(self._on_class_a_mode_changed)
        self.opt_class_a_value_spin = make_double_spinbox(
            min_val=0.0, max_val=100.0, value=0.0,
            step=0.5, suffix=" W",
            tooltip_key="amp.class_a_value_tip",
        )
        self.opt_class_a_value_spin.setEnabled(False)
        class_a_row = QHBoxLayout()
        class_a_row.addWidget(self.opt_class_a_mode_combo)
        class_a_row.addWidget(self.opt_class_a_value_spin)
        self.opt_class_a_label = QLabel(t("amp.class_a_label") + ":")
        layout.addRow(self.opt_class_a_label, class_a_row)
        for changed in (self.opt_pout_min_spin.valueChanged, self.opt_thd_max_spin.valueChanged,
                        self.opt_class_a_mode_combo.currentIndexChanged, self.opt_class_a_value_spin.valueChanged):
            changed.connect(self.optimizer_limits_changed)

    def _add_where(self, layout: QFormLayout) -> None:
        self.opt_ub_min_spin = self._volts(_UB_V[0], "amp.opt_ub_range_tip")
        self.opt_ub_max_spin = self._volts(_UB_V[1], "amp.opt_ub_range_tip")
        ub_row = QHBoxLayout()
        ub_row.addWidget(self.opt_ub_min_spin)
        ub_row.addWidget(QLabel("–"))
        ub_row.addWidget(self.opt_ub_max_spin)
        self.opt_ub_label = QLabel(t("amp.opt_ub_range") + ":")
        layout.addRow(self.opt_ub_label, ub_row)

        self.opt_ug2_min_spin = self._volts(_UG2_V[0], "amp.opt_ug2_range_tip")
        self.opt_ug2_max_spin = self._volts(_UG2_V[1], "amp.opt_ug2_range_tip")
        # A widget of its own for the two fields: the checkable group
        # enables and disables its direct children, and the fields have
        # a state of their own on top of that (a triode has no screen
        # to sweep) — inside this widget the group does not touch it.
        ug2_fields = QWidget()
        ug2_row = QHBoxLayout(ug2_fields)
        ug2_row.setContentsMargins(0, 0, 0, 0)
        ug2_row.addWidget(self.opt_ug2_min_spin)
        ug2_row.addWidget(QLabel("–"))
        ug2_row.addWidget(self.opt_ug2_max_spin)
        self.opt_ug2_label = QLabel(t("amp.opt_ug2_range") + ":")
        layout.addRow(self.opt_ug2_label, ug2_fields)
        for spin in (*self.supply_fields(), *self.screen_fields()):
            spin.valueChanged.connect(self.optimizer_ranges_changed)

    @staticmethod
    def _volts(value: float, tooltip_key: str) -> QDoubleSpinBox:
        return make_double_spinbox(min_val=50.0, max_val=500.0, value=value,
                                   step=10.0, suffix=" V", tooltip_key=tooltip_key)

    def _buttons(self) -> QHBoxLayout:
        self.opt_run_btn = QPushButton(t("amp.opt_run"))
        self.opt_run_btn.setToolTip(t("amp.opt_run_tip"))
        self.opt_run_btn.clicked.connect(self.optimize_requested.emit)

        self.opt_cancel_btn = QPushButton(t("amp.opt_cancel"))
        self.opt_cancel_btn.setToolTip(t("amp.opt_cancel_tip"))
        self.opt_cancel_btn.setVisible(False)

        self.opt_pareto_btn = QPushButton(t("amp.opt_pareto"))
        self.opt_pareto_btn.setCheckable(True)
        self.opt_pareto_btn.setChecked(False)
        self.opt_pareto_btn.setToolTip(t("amp.opt_enable_tip"))

        # Post-run actions: enabled after optimize_measurements/_pp/_model
        # finishes. Disabled again at next Run.
        self.opt_apply_btn = QPushButton(t("amp.opt_apply_best"))
        self.opt_apply_btn.setToolTip(t("amp.opt_apply_best_tip"))
        self.opt_apply_btn.setEnabled(False)
        self.opt_apply_btn.clicked.connect(self.optimizer_apply_best.emit)

        self.opt_top_n_btn = QPushButton(t("amp.opt_top_n"))
        self.opt_top_n_btn.setToolTip(t("amp.opt_top_n_tip"))
        self.opt_top_n_btn.setEnabled(False)
        self.opt_top_n_btn.clicked.connect(self.optimizer_show_top_n.emit)

        # Span both columns of QFormLayout — no label space wasted on the
        # left, buttons get full width.
        row = QHBoxLayout()
        for button in (self.opt_run_btn, self.opt_cancel_btn, self.opt_pareto_btn,
                       self.opt_apply_btn, self.opt_top_n_btn):
            row.addWidget(button)
        row.addStretch(1)
        return row

    def _add_what_it_says(self, layout: QFormLayout) -> None:
        self.opt_progress = QProgressBar()
        self.opt_progress.setRange(0, 100)
        self.opt_progress.setVisible(False)
        self.opt_progress.setTextVisible(True)
        layout.addRow(self.opt_progress)

        self.opt_status_label = QLabel("")
        self.opt_status_label.setWordWrap(True)
        self.opt_status_label.setTextFormat(Qt.TextFormat.RichText)
        self.opt_status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addRow(self.opt_status_label)

    # ── the stage it is for ──

    def supply_fields(self) -> Tuple[QDoubleSpinBox, QDoubleSpinBox]:
        """The range of the supply."""
        return self.opt_ub_min_spin, self.opt_ub_max_spin

    def screen_fields(self) -> Tuple[QDoubleSpinBox, QDoubleSpinBox]:
        """The range of the screen."""
        return self.opt_ug2_min_spin, self.opt_ug2_max_spin

    def take_the_card(self, lamp: LampConfig) -> None:
        """The ranges within the limits of the card of the tube analysed: one
        of 130 V was swept up to 350. They are put in when another tube is
        analysed, and are the user's to change.

        The voltages the tube works at by its card are always in the range: a
        6S19P works at 90 V, and from the 130 V its limit alone gave on, none
        of the biases it is measured at keeps it within its Pa max."""
        works_at = [nominal.ua for nominal in (lamp, lamp.triode_connected)
                    if nominal is not None and nominal.ua > 0]
        top = min(_UB_V[1], lamp.ua_max_limit or _UB_V[1])
        low = min(_UB_V[0], round(top * _LOW_SHARE, -1))
        self.opt_ub_max_spin.setValue(max([top, *works_at]))
        self.opt_ub_min_spin.setValue(min([low, *works_at]))
        screen = lamp.ranges.get("ug2") if not lamp.is_triode else None
        low, high = (screen.min, screen.max) if screen else _UG2_V
        self.opt_ug2_max_spin.setValue(min(_UG2_V[1], high))
        self.opt_ug2_min_spin.setValue(min(_UG2_V[0], low))

    def set_circuit(self, circuit: str) -> None:
        """Another circuit is on the panel."""
        self._circuit = circuit
        # where class A ends is a question of a pair alone
        for widget in (self.opt_class_a_label, self.opt_class_a_mode_combo, self.opt_class_a_value_spin):
            self.show_inside(widget, circuit == CIRCUIT_PP)
        self._update_screen_range_fields()
        self.opt_run_btn.setEnabled(True)

    def set_has_screen(self, has_screen: bool) -> None:
        """Whether the tube analysed has a screen to sweep."""
        self._has_screen = has_screen
        self._update_screen_range_fields()

    def leave_the_screen_range(self, why: str) -> None:
        """A run started now would not sweep the range of the screen: ``why`` —
        the key of the tooltip its fields are greyed out with; "" — it would."""
        self._screen_range_off = why
        self._update_screen_range_fields()

    def _update_screen_range_fields(self) -> None:
        """The screen range of the optimizer acts for a tube with a
        screen in a stage whose run sweeps the screen. A pair is
        optimized at ONE screen voltage — the level the analysis stands
        on, a run on measured curves at those they were measured at: the
        fields are then greyed out and say so, like those of a
        triode. Fields that took a range and swept nothing read as a
        setting that acts."""
        if self._screen_range_off:
            tip, acts = self._screen_range_off, False
        elif not self._has_screen:
            tip, acts = "amp.no_screen_tip", False
        elif self._circuit == CIRCUIT_PP:
            tip, acts = "amp.opt_ug2_range_pair_tip", False
        else:
            tip, acts = "amp.opt_ug2_range_tip", True
        for spin in self.screen_fields():
            spin.setEnabled(acts)
            spin.setToolTip(t(tip))

    # ── what a run is asked ──

    def asked(self) -> Dict[str, Any]:
        """The fields of ``OptimizerConstraints`` the section sets."""
        is_pair = self._circuit == CIRCUIT_PP
        return dict(
            target=self.opt_target_combo.currentData() or OPT_TARGET_MIN_THD,
            pout_min_w=self.opt_pout_min_spin.value(),
            thd_max_pct=self.opt_thd_max_spin.value(),
            balanced_weight=self.opt_balanced_weight_spin.value(),
            # the row is shown for a pair alone; hidden, it does not act
            class_a_power_mode=((self.opt_class_a_mode_combo.currentData() or CLASS_A_POWER_OFF)
                                if is_pair else CLASS_A_POWER_OFF),
            class_a_power_value=self.opt_class_a_value_spin.value(),
            ub_range=self._range_of(self.supply_fields()),
            # a pair is optimized at one screen voltage: its range fields
            # are greyed out, and a field that does not act hands on nothing
            ug2_range=None if is_pair else self._range_of(self.screen_fields()))

    def _range_of(self, ends: Tuple[QDoubleSpinBox, QDoubleSpinBox]) -> Optional[Tuple[float, float]]:
        """What two fields hold (whichever of them the lower end), while the
        section is open. That is its checked STATE — the user's explicit
        expand — and not isVisible(): visibility is also False when the
        panel/window is hidden or offscreen, which silently dropped
        explicitly configured ranges."""
        if not self.isChecked():
            return None
        low, high = sorted(field.value() for field in ends)
        return low, high

    def _on_target_changed(self) -> None:
        """Show balanced_weight controls only when target=balanced."""
        is_balanced = self.opt_target_combo.currentData() == OPT_TARGET_BALANCED
        self.opt_balanced_weight_label.setVisible(is_balanced)
        self.opt_balanced_weight_spin.setVisible(is_balanced)

    def _on_class_a_mode_changed(self) -> None:
        """Update spinbox state/range/suffix based on class-A mode."""
        mode = self.opt_class_a_mode_combo.currentData() or CLASS_A_POWER_OFF
        field = self.opt_class_a_value_spin
        field.setEnabled(mode != CLASS_A_POWER_OFF)
        if mode == CLASS_A_POWER_OFF:
            return
        suffix, step = _CLASS_A_FIELD[mode]
        field.setRange(0.0, _CLASS_A_MOST)
        field.setSingleStep(step)
        field.setSuffix(suffix)

    # ── what it says of a run ──

    def set_status(self, text: str) -> None:
        self._status = text
        self.opt_status_label.setText(_in_lines(text))

    def append_status(self, line: str) -> None:
        """Show a transient line (e.g. 'Applied: ...') below the status
        without losing the optimization result info (HD method,
        warnings). One such line at a time: it tells what was applied
        last, and a line per click would bury the result under them."""
        self.opt_status_label.setText(_in_lines(
            "\n".join(part for part in (self._status, line) if part)))

    def set_running(self, running: bool) -> None:
        """Toggle UI between running/idle states."""
        self.opt_run_btn.setVisible(not running)
        self.opt_cancel_btn.setVisible(running)
        self.opt_progress.setVisible(running)
        if running:
            self.opt_progress.setValue(0)
            # not the last phase of the run before ("Done 0%")
            self.opt_progress.setFormat("%p%")
            self.set_status("")
            # Disable post-run actions while a new run is in progress
            self.set_result_available(False)

    def set_result_available(self, available: bool) -> None:
        """Toggle Apply best / Top-N buttons based on result availability."""
        self.opt_apply_btn.setEnabled(available)
        self.opt_top_n_btn.setEnabled(available)

    def set_progress(self, pct: int, phase: str, left: Optional[float] = None) -> None:
        """Update progress bar value and phase text; *left* - about how many
        seconds the run still takes, where that is known."""
        self.opt_progress.setValue(pct)
        self.opt_progress.setFormat("  ".join(
            [phase, "%p%", *([] if left is None else [t("amp.opt_left", left=clock_text(left))])]))
