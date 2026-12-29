"""Which windings of the output transformer a run of the optimizer tries for a
pair: the taps of the screen, of a list of known ones and over a range, and the
cathode winding over a range."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QWidget

from app.widget_factory import make_double_spinbox, make_int_spinbox
from i18n_setup import t
from lm19.amplifier.constants import (
    TAP_SWEEP_CUSTOM, TAP_SWEEP_OFF, TAP_SWEEP_PRESETS, TAP_SWEEP_PRESETS_CUSTOM,
)
from lm19.constants import PERCENT

# ── module local constants ──
# The known taps, of the turns of the anode winding, each with the key of the
# tooltip that says whose it is.
_KNOWN_TAPS: Tuple[Tuple[float, str], ...] = (
    (0.0, "amp.ul_pentode_tip"),
    (0.20, "amp.ul_acrosound_tip"),
    (0.35, "amp.ul_6l6_tip"),
    (0.43, "amp.ul_williamson_tip"),
    (0.50, "amp.ul_quad_tip"),
    (1.0, "amp.ul_triode_tip"),
)
# Widest cathode winding the sweep goes to, % of the anode turns: unity coupling.
_CATHODE_MOST_PCT = 100.0


class _RangeRow(QHBoxLayout):
    """From one value to another in so many steps."""

    def __init__(self, low: QWidget, high: QWidget, steps: QWidget) -> None:
        super().__init__()
        self.addWidget(low)
        self.addWidget(QLabel("–"))
        self.addWidget(high)
        self.addWidget(QLabel(t("amp.ul_sweep_steps") + ":"))
        self.addWidget(steps)
        self.addStretch(1)

    def set_visible(self, visible: bool) -> None:
        """The whole row: the fields and the labels between them."""
        for index in range(self.count()):
            widget = self.itemAt(index).widget()
            if widget is not None:
                widget.setVisible(visible)


class WindingSweeps(QFormLayout):
    """The rows of the two sweeps, in the circuit section of the panel."""

    def __init__(self, on_change: Callable[..., None]) -> None:
        """``on_change`` hears of every change of theirs."""
        super().__init__()
        self._on_change = on_change
        self.setContentsMargins(0, 0, 0, 0)
        self._add_the_taps()
        self._add_the_cathode_winding()
        # (both sweeps are off at first)
        self._show_the_rows_of_the_taps()
        self._show_the_row_of_the_cathode_winding()

    def _add_the_taps(self) -> None:
        self.ul_sweep_mode_combo = QComboBox()
        self.ul_sweep_mode_combo.addItem(t("amp.ul_sweep_off"), TAP_SWEEP_OFF)
        self.ul_sweep_mode_combo.addItem(t("amp.ul_sweep_presets"), TAP_SWEEP_PRESETS)
        self.ul_sweep_mode_combo.addItem(t("amp.ul_sweep_custom"), TAP_SWEEP_CUSTOM)
        self.ul_sweep_mode_combo.addItem(t("amp.ul_sweep_both"), TAP_SWEEP_PRESETS_CUSTOM)
        self.ul_sweep_mode_combo.setToolTip(t("amp.ul_sweep_mode_tip"))
        self.ul_sweep_mode_combo.currentIndexChanged.connect(self._on_ul_sweep_mode_changed)
        self.addRow(t("amp.ul_sweep") + ":", self.ul_sweep_mode_combo)

        self.ul_preset_cbs: Dict[float, QCheckBox] = {}
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        for tap, tip_key in _KNOWN_TAPS:
            cb = QCheckBox(f"{int(round(tap * 100))}%")
            cb.setChecked(True)
            cb.setToolTip(t(tip_key))
            cb.toggled.connect(self._on_change)
            self.ul_preset_cbs[tap] = cb
            preset_row.addWidget(cb)
        preset_row.addStretch(1)
        self._ul_presets_label = QLabel(t("amp.ul_sweep_presets_label") + ":")
        self.addRow(self._ul_presets_label, preset_row)

        self.ul_sweep_min_spin = make_double_spinbox(
            min_val=0, max_val=100, value=0, suffix=" %",
            tooltip_key="amp.ul_sweep_range_tip",
        )
        self.ul_sweep_max_spin = make_double_spinbox(
            min_val=0, max_val=100, value=100, suffix=" %",
            tooltip_key="amp.ul_sweep_range_tip",
        )
        self.ul_sweep_steps_spin = make_int_spinbox(
            min_val=2, max_val=21, value=11,
            tooltip_key="amp.ul_sweep_steps_tip",
        )
        self._ul_custom_row = _RangeRow(
            self.ul_sweep_min_spin, self.ul_sweep_max_spin, self.ul_sweep_steps_spin)
        self._ul_custom_label = QLabel(t("amp.ul_sweep_custom_label") + ":")
        self.addRow(self._ul_custom_label, self._ul_custom_row)
        for sp in (self.ul_sweep_min_spin, self.ul_sweep_max_spin, self.ul_sweep_steps_spin):
            sp.valueChanged.connect(self._on_change)

    def _add_the_cathode_winding(self) -> None:
        """The values are in % of the anode turns, the stage model's own form."""
        self.cathode_sweep_mode_combo = QComboBox()
        self.cathode_sweep_mode_combo.addItem(t("amp.ul_sweep_off"), False)
        self.cathode_sweep_mode_combo.addItem(t("amp.ul_sweep_custom"), True)
        self.cathode_sweep_mode_combo.setToolTip(t("amp.cathode_sweep_tip"))
        self.cathode_sweep_mode_combo.currentIndexChanged.connect(
            self._on_cathode_sweep_mode_changed)
        self.addRow(t("amp.cathode_sweep") + ":", self.cathode_sweep_mode_combo)

        self.cathode_sweep_min_spin = make_double_spinbox(
            min_val=0, max_val=_CATHODE_MOST_PCT, value=0, suffix=" %",
            tooltip_key="amp.cathode_sweep_tip",
            on_change=self._on_change,
        )
        self.cathode_sweep_max_spin = make_double_spinbox(
            min_val=0, max_val=_CATHODE_MOST_PCT, value=20, suffix=" %",
            tooltip_key="amp.cathode_sweep_tip",
            on_change=self._on_change,
        )
        self.cathode_sweep_steps_spin = make_int_spinbox(
            min_val=2, max_val=11, value=5,
            tooltip_key="amp.cathode_sweep_tip",
            on_change=self._on_change,
        )
        self._cathode_sweep_row = _RangeRow(
            self.cathode_sweep_min_spin, self.cathode_sweep_max_spin, self.cathode_sweep_steps_spin)
        self._cathode_sweep_label = QLabel(t("amp.cathode_sweep_range_label") + ":")
        self.addRow(self._cathode_sweep_label, self._cathode_sweep_row)

    # ── which rows act ──

    def _on_ul_sweep_mode_changed(self) -> None:
        self._show_the_rows_of_the_taps()
        self._on_change()

    def _show_the_rows_of_the_taps(self) -> None:
        """The checkboxes for the known taps, the range for one's own."""
        mode = self.ul_sweep_mode_combo.currentData() or TAP_SWEEP_OFF
        known = mode in (TAP_SWEEP_PRESETS, TAP_SWEEP_PRESETS_CUSTOM)
        self._ul_presets_label.setVisible(known)
        for cb in self.ul_preset_cbs.values():
            cb.setVisible(known)
        ranged = mode in (TAP_SWEEP_CUSTOM, TAP_SWEEP_PRESETS_CUSTOM)
        self._ul_custom_label.setVisible(ranged)
        self._ul_custom_row.set_visible(ranged)

    def _on_cathode_sweep_mode_changed(self) -> None:
        self._show_the_row_of_the_cathode_winding()
        self._on_change()

    def _show_the_row_of_the_cathode_winding(self) -> None:
        swept = bool(self.cathode_sweep_mode_combo.currentData())
        self._cathode_sweep_label.setVisible(swept)
        self._cathode_sweep_row.set_visible(swept)

    def fields_of_the_taps(self) -> List[QWidget]:
        """What sets a tap of the screen: of no use to a tube without one."""
        return [self.ul_sweep_mode_combo, self.ul_sweep_min_spin,
                self.ul_sweep_max_spin, self.ul_sweep_steps_spin,
                *self.ul_preset_cbs.values()]

    # ── what a run is asked ──

    def asked(self, *, is_pair: bool, has_screen: bool) -> Dict[str, Any]:
        """The fields of ``OptimizerConstraints`` the sweeps set. There are no
        sweeps but for a pair, nor of the tap of a screen the tube has not: a
        field that is not shown or greyed out must not act."""
        return dict(
            ul_tap_mode=((self.ul_sweep_mode_combo.currentData() or TAP_SWEEP_OFF)
                         if is_pair and has_screen else TAP_SWEEP_OFF),
            ul_tap_presets=tuple(self.ul_preset_cbs),
            ul_tap_presets_enabled=tuple(cb.isChecked() for cb in self.ul_preset_cbs.values()),
            ul_tap_range=(self.ul_sweep_min_spin.value() / PERCENT,
                          self.ul_sweep_max_spin.value() / PERCENT),
            ul_tap_steps=self.ul_sweep_steps_spin.value(),
            cathode_winding_range=(
                (self.cathode_sweep_min_spin.value() / PERCENT,
                 self.cathode_sweep_max_spin.value() / PERCENT)
                if is_pair and self.cathode_sweep_mode_combo.currentData() else None),
            cathode_winding_steps=self.cathode_sweep_steps_spin.value())
