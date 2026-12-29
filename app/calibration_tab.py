"""Calibration tab — per-channel gain/offset table, live readings, manual edit, wizard."""

from __future__ import annotations

import logging
import statistics
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.calibration_load import NOT_ENTERED, calibrated_by
from app.calibration_wire import DECODE, ENCODE, EXPECTED_RANGE, HEATER_COMPLEMENT, IA_RANGE_LABEL_KEYS, read_as
from app.export_manager import failure_text
from app.hw_ownership import may_command, port_is_open
from app.ui_theme import (
    COLOR_MUTED_TEXT,
    CAL_ROW_DEFAULT_BG, CAL_ROW_MANUAL_BG, CAL_ROW_OK_BG,
    STYLE_BOLD, STYLE_BOLD_LARGE, STYLE_ITALIC_PREVIEW, STYLE_MUTED_ITALIC,
    STYLE_WARNING_BOLD,
)
from app.trip_words import names_of_the_error, say_of_a_trip, why_nothing_is_read
from app.widget_factory import make_double_spinbox, make_int_spinbox
from lm19.calibration import (
    CHANNEL_IA,
    CHANNEL_IH,
    CHANNEL_UA,
    CHANNEL_UG1,
    CHANNEL_UG2,
    CHANNEL_UH,
    ALL_READ_CHANNELS,
    ALL_SET_CHANNELS,
    CHANNEL_UNITS,
    IA_RANGE_CHANNELS,
    coefficient_bounds,
    fit_within_bounds,
    CalibrationData,
    CalibrationState,
    CAL_READ,
    CAL_SET,
    CHANNEL_IA_HIGH,
    CHANNEL_IA_LOW,
)
from lm19.protocol import (
    PARAM_UA,
    PARAM_UG2,
    LM19Serial,
)
from lm19.app_config import AppConfig, calibration_path

from i18n_setup import t
from lm19.constants import EPS, GRID_STANDS_WITHIN_V, PERCENT
from lm19.safe_reset import (
    PORT_ERRORS,
    NotConfirmed,
    ProtectionStands,
    ResetOutcome,
    zero_outputs,
    OFF_READS_V,
    send_by_hand,
)
from lm19.scan.io import release_other_heater_channel
from lm19.label_formats import NO_VALUE, warned, when_text
from lm19.config import load_device_limits

log = logging.getLogger(__name__)

# Build channel rows for the coefficients table.
# Ia is split into ia_low/ia_high, each READ-only.
_CHANNEL_ROWS: List[Tuple[str, str]] = []
for _ch in ALL_READ_CHANNELS:
    if _ch == CHANNEL_IA:
        for _ia_ch in IA_RANGE_CHANNELS:
            _CHANNEL_ROWS.append((_ia_ch, CAL_READ))
    else:
        _CHANNEL_ROWS.append((_ch, CAL_READ))
        if _ch in ALL_SET_CHANNELS:
            _CHANNEL_ROWS.append((_ch, CAL_SET))


def _other_ia_range(channel: str) -> str:
    """The channel of the anode current on the other range."""
    return CHANNEL_IA_HIGH if channel == CHANNEL_IA_LOW else CHANNEL_IA_LOW


_PREVIEW_BUFFER_SIZE = 5
# How the figures of a channel are written; of the others, with two decimals.
_FORMAT = {CHANNEL_IH: ".3f", CHANNEL_UA: ".1f", CHANNEL_UG2: ".1f"}
_USUAL_FORMAT = ".2f"
# The tester takes a new reading every 0.1 s: asked more often it gives the
# same one again, and an output on its way would seem to stand.
_LEAST_INTERVAL_MS = 100


class CalibrationTab(QWidget):
    def __init__(
        self,
        get_client: Callable[[], Optional[LM19Serial]],
        get_calibration: Callable[[], CalibrationData],
        app_config: AppConfig,
        *,
        get_write_locked: Callable[[], bool],
        get_hw_busy: Callable[[], Optional[str]],
        parent: Optional[QWidget] = None,
        on_reset_outcome: Callable[[ResetOutcome], None] = (
            lambda outcome: None),
    ) -> None:
        super().__init__(parent)
        self.get_client = get_client
        self.get_calibration = get_calibration
        self.app_config = app_config
        # what the reset of the wizard on close came to: the window keeps
        # the outputs it did not reach named in its top row
        self.on_reset_outcome = on_reset_outcome
        # Hardware-write gates — calibration writes setpoints like every
        # other subsystem, so it must honour the emergency write-lock and
        # the hw-busy arbiter.
        self.get_write_locked = get_write_locked
        self.get_hw_busy = get_hw_busy
        # the calibration as it was before the first change not saved
        self._snapshot: Optional[CalibrationState] = None
        self._wizard_resistor_ohm: Optional[float] = None
        self._wizard_resistor_w: Optional[float] = None
        # the wizard is open: what it drives is a resistor, or nothing at all
        self.has_a_resistor_in_the_socket = False
        self._raw_buffers: Dict[str, Deque[float]] = {
            ch: deque(maxlen=_PREVIEW_BUFFER_SIZE) for ch in ALL_READ_CHANNELS
        }
        # What the last poll has read, raw. (Choosing a row of the table
        # empties its samples.)
        self._last_read: Dict[str, float] = {}
        # Range flag of every Ia sample in _raw_buffers["ia"], same order:
        # the preview of an ia_low / ia_high row must average only the
        # samples the firmware took on that row's range.
        self._ia_range_buffer: Deque[int] = deque(maxlen=_PREVIEW_BUFFER_SIZE)
        self._build_ui()
        self._refresh_table()

        # (until the window is connected and its poll reads)
        self.readings_are_old(t("live.Disconnected_tag"))

    # ── UI Build ─────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Horizontal splitter: Live readings (left) | Coefficients (right)
        table_splitter = QSplitter(Qt.Orientation.Horizontal)
        table_splitter.addWidget(self._build_live_table())
        table_splitter.addWidget(self._build_coefficients_table())
        table_splitter.setStretchFactor(0, 2)
        table_splitter.setStretchFactor(1, 3)
        root.addWidget(table_splitter, 1)

        # Bottom: actions + manual edit
        bottom = QHBoxLayout()
        bottom.addWidget(self._build_actions_group())
        bottom.addWidget(self._build_manual_edit_group())
        bottom.addStretch()
        root.addLayout(bottom)

    def _build_live_table(self) -> QGroupBox:
        self.live_group = QGroupBox(t("cal.Live_readings"))
        self._old_tag = ""
        live_layout = QVBoxLayout(self.live_group)
        self.live_table = QTableWidget(len(ALL_READ_CHANNELS), 4)
        self.live_table.setHorizontalHeaderLabels([
            t("cal.Channel"), t("cal.Raw"), t("cal.Calibrated"), t("cal.Delta"),
        ])
        self.live_table.verticalHeader().setVisible(False)
        self.live_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.live_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        hdr = self.live_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hdr.setStretchLastSection(True)
        for row, ch in enumerate(ALL_READ_CHANNELS):
            self.live_table.setItem(row, 0, QTableWidgetItem(f"{ch.upper()} ({CHANNEL_UNITS[ch]})"))
            for col in range(1, 4):
                self.live_table.setItem(row, col, QTableWidgetItem(NO_VALUE))
        live_layout.addWidget(self.live_table)
        self.trip_label = QLabel()
        self.trip_label.setWordWrap(True)
        self.trip_label.setStyleSheet(STYLE_WARNING_BOLD)
        self.trip_label.hide()
        live_layout.addWidget(self.trip_label)
        return self.live_group

    def _build_coefficients_table(self) -> QGroupBox:
        coeff_group = QGroupBox(t("cal.Coefficients"))
        coeff_layout = QVBoxLayout(coeff_group)
        self.coeff_table = QTableWidget(len(_CHANNEL_ROWS), 5)
        self.coeff_table.setHorizontalHeaderLabels([
            t("cal.Channel"), t("cal.Type"), t("cal.Gain"),
            t("cal.Offset"), t("cal.Calibrated_at"),
        ])
        self.coeff_table.verticalHeader().setVisible(False)
        self.coeff_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.coeff_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.coeff_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        hdr2 = self.coeff_table.horizontalHeader()
        hdr2.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.coeff_table.currentCellChanged.connect(self._on_coeff_selection)
        coeff_layout.addWidget(self.coeff_table)
        return coeff_group

    def _build_actions_group(self) -> QGroupBox:
        actions_group = QGroupBox(t("cal.Actions"))
        actions_group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        actions_layout = QVBoxLayout(actions_group)
        self.wizard_btn = QPushButton(t("cal.Wizard"))
        self.wizard_btn.setToolTip(t("tip.Cal_wizard"))
        self.wizard_btn.clicked.connect(self._start_wizard)
        self.reset_sel_btn = QPushButton(t("cal.Reset_selected"))
        self.reset_sel_btn.setToolTip(t("tip.Cal_reset_selected"))
        self.reset_sel_btn.clicked.connect(self._reset_one)
        self.reset_all_btn = QPushButton(t("cal.Reset_all"))
        self.reset_all_btn.setToolTip(t("tip.Cal_reset_all"))
        self.reset_all_btn.clicked.connect(self._reset_all)
        actions_layout.addWidget(self.wizard_btn)
        actions_layout.addWidget(self.reset_sel_btn)
        actions_layout.addWidget(self.reset_all_btn)
        actions_layout.addStretch()
        self.save_btn = QPushButton(t("cal.Save"))
        self.save_btn.setToolTip(t("tip.Cal_save"))
        self.save_btn.setStyleSheet(STYLE_BOLD)
        self.save_btn.clicked.connect(self._save)
        self.discard_btn = QPushButton(t("cal.Discard"))
        self.discard_btn.setToolTip(t("tip.Cal_discard"))
        self.discard_btn.clicked.connect(self._discard)
        self.status_label = QLabel("")
        actions_layout.addWidget(self.save_btn)
        actions_layout.addWidget(self.discard_btn)
        actions_layout.addWidget(self.status_label)
        return actions_group

    def _build_manual_edit_group(self) -> QGroupBox:
        edit_group = QGroupBox(t("cal.Manual_edit"))
        edit_outer = QVBoxLayout(edit_group)
        edit_outer.setSpacing(4)

        self.edit_channel_label = QLabel(NO_VALUE)
        self.edit_channel_label.setStyleSheet(STYLE_BOLD_LARGE)
        edit_outer.addWidget(self.edit_channel_label)

        columns = QHBoxLayout()
        columns.setSpacing(6)
        columns.addWidget(self._build_the_coefficients())
        columns.addWidget(self._build_the_test())
        edit_outer.addLayout(columns)

        self.gain_spin.valueChanged.connect(self._update_preview)
        self.offset_spin.valueChanged.connect(self._update_preview)

        self.both_ia_cb = QCheckBox(t("cal.Apply_both_ia"))
        self.both_ia_cb.setToolTip(t("tip.Cal_apply_both_ia"))
        self.both_ia_cb.setVisible(False)
        edit_outer.addWidget(self.both_ia_cb)

        btn_row = QHBoxLayout()
        self.apply_btn = QPushButton(t("cal.Apply"))
        self.apply_btn.setToolTip(t("tip.Cal_apply_manual"))
        self.apply_btn.clicked.connect(self._apply_manual)
        self.reset_one_btn = QPushButton(t("cal.Reset"))
        self.reset_one_btn.setToolTip(t("tip.Cal_reset_one"))
        self.reset_one_btn.clicked.connect(self._reset_one)
        btn_row.addWidget(self.apply_btn)
        btn_row.addWidget(self.reset_one_btn)
        btn_row.addStretch()
        edit_outer.addLayout(btn_row)
        edit_outer.addStretch()

        return edit_group

    def _build_the_coefficients(self) -> QGroupBox:
        coeff_box = QGroupBox(t("cal.Coefficients"))
        coeff_form = QFormLayout(coeff_box)
        coeff_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)

        self.gain_spin = make_double_spinbox(
            min_val=0.5, max_val=1.5, value=1.0,
            step=0.001, decimals=6,
            tooltip_key="tip.Cal_gain",
        )
        coeff_form.addRow(t("cal.Gain") + ":", self.gain_spin)

        self.offset_spin = make_double_spinbox(
            min_val=-50.0, max_val=50.0, value=0.0,
            step=0.01, decimals=4,
            tooltip_key="tip.Cal_offset",
        )
        self.offset_unit_label = QLabel("")
        offset_row = QHBoxLayout()
        offset_row.addWidget(self.offset_spin)
        offset_row.addWidget(self.offset_unit_label)
        coeff_form.addRow(t("cal.Offset") + ":", offset_row)

        self.meter_spin = make_double_spinbox(
            min_val=0.01, max_val=10.0, value=1.0,
            step=0.1, decimals=2, suffix=" %",
            tooltip_key="tip.Cal_meter_pct",
        )
        coeff_form.addRow(t("cal.Meter_pct") + ":", self.meter_spin)
        return coeff_box

    def _build_the_test(self) -> QGroupBox:
        """A value put on the output to be looked at with a meter, and what the
        coefficients in the fields make of the readings."""
        test_box = QGroupBox(t("cal.Test"))
        test_layout = QVBoxLayout(test_box)

        test_row = QHBoxLayout()
        test_row.addWidget(QLabel(t("cal.Test_value") + ":"))
        self.test_spin = make_double_spinbox(
            min_val=0, max_val=300, value=0,
            step=1.0, decimals=2,
            tooltip_key="tip.Cal_test_value",
        )
        self.test_spin.valueChanged.connect(self._update_preview)
        test_row.addWidget(self.test_spin)
        self.test_unit_label = QLabel("")
        test_row.addWidget(self.test_unit_label)
        self.test_set_btn = QPushButton(t("cal.Test_set"))
        self.test_set_btn.setToolTip(t("cal.Test_set_tip"))
        self.test_set_btn.clicked.connect(self._set_test_value)
        test_row.addWidget(self.test_set_btn)
        self.test_raw_btn = QPushButton(t("cal.Test_set_raw"))
        self.test_raw_btn.setToolTip(t("cal.Test_set_raw_tip"))
        self.test_raw_btn.clicked.connect(self._set_test_value_raw)
        test_row.addWidget(self.test_raw_btn)
        test_layout.addLayout(test_row)

        preview_hdr = QHBoxLayout()
        preview_hdr.addWidget(QLabel(t("cal.Preview_label") + ":"))
        preview_hdr.addStretch()
        preview_hdr.addWidget(QLabel(t("common.Label_colon", label=t("common.N"))))
        self.preview_n_spin = make_int_spinbox(
            min_val=1, max_val=20, value=_PREVIEW_BUFFER_SIZE,
            tooltip_key="cal.Preview_n_tip",
            on_change=self._on_preview_n_changed,
        )
        preview_hdr.addWidget(self.preview_n_spin)
        test_layout.addLayout(preview_hdr)

        self.preview_label = QLabel(NO_VALUE)
        self.preview_label.setWordWrap(True)
        self.preview_label.setStyleSheet(STYLE_ITALIC_PREVIEW)
        test_layout.addWidget(self.preview_label)
        test_layout.addStretch()
        return test_box

    # ── Table refresh ────────────────────────────────────────────────

    def _refresh_table(self) -> None:
        cal = self.get_calibration()
        for row, (ch, direction) in enumerate(_CHANNEL_ROWS):
            cc = cal.get_channel(ch, direction)
            if cc.is_default():
                bg = CAL_ROW_DEFAULT_BG
            elif cc.is_by_the_wizard():
                bg = CAL_ROW_OK_BG
            else:
                bg = CAL_ROW_MANUAL_BG
            for column, text in enumerate((
                    ch.upper(), direction.upper(), f"{cc.gain:.6f}",
                    f"{cc.offset:.4f} {CHANNEL_UNITS[ch]}",
                    when_text(cc.calibrated_at or "") or NO_VALUE)):
                item = QTableWidgetItem(text)
                item.setBackground(bg)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.coeff_table.setItem(row, column, item)
        self._show_selected_coefficients()
        self._update_status()

    def _show_selected_coefficients(self) -> None:
        """Put the coefficients the calibration holds for the selected
        channel into the edit fields. Whatever changes them behind the
        fields — the wizard, a reset, a discard — redraws the table, so
        this runs with the table: fields left at the old values look
        like the result and, applied, write the old values over it."""
        selected = self._selected_channel()
        if not selected:
            return
        channel, direction = selected
        calibration = self.get_calibration()
        coefficients = calibration.get_channel(channel, direction)
        self.gain_spin.setValue(coefficients.gain)
        self.offset_spin.setValue(coefficients.offset)
        self.meter_spin.setValue(
            calibration.meter_accuracy_pct.get(channel, 1.0))

    def _update_status(self) -> None:
        cal = self.get_calibration()
        n = cal.calibrated_channels_count()
        dirty = cal.dirty
        parts = []
        if n > 0:
            parts.append(t("cal.Status_calibrated", count=n))
        if dirty:
            parts.append(t("cal.Status_modified"))
        self.status_label.setText(" | ".join(parts) if parts else t("cal.Status_defaults"))

    # ── Selection ────────────────────────────────────────────────────

    def _selected_channel(self) -> Optional[Tuple[str, str]]:
        """The channel of the row, and whether it is its READ or its SET."""
        row = self.coeff_table.currentRow()
        if row < 0 or row >= len(_CHANNEL_ROWS):
            return None
        return _CHANNEL_ROWS[row]

    def _channel_of_the_button(self, title: str) -> Optional[Tuple[str, str]]:
        """The channel a button works on; pressed with none chosen, it says so."""
        chosen = self._selected_channel()
        if not chosen:
            QMessageBox.information(self, title, t("cal.Select_channel_first"))
        return chosen

    def _on_coeff_selection(self, row: int, col: int, prev_row: int, prev_col: int) -> None:
        sel = self._selected_channel()
        if not sel:
            self.edit_channel_label.setText(NO_VALUE)
            self.both_ia_cb.setVisible(False)
            self.preview_label.setText("")
            self._set_test_box_enabled(False)
            self.meter_spin.setEnabled(False)
            return
        ch, direction = sel
        base, unit = read_as(ch), CHANNEL_UNITS[ch]
        self.edit_channel_label.setText(f"{ch.upper()} {direction.upper()}")
        self._show_selected_coefficients()
        self.offset_unit_label.setText(unit)

        # Meter accuracy: editable for READ, disabled for SET
        is_read = direction == CAL_READ
        self.meter_spin.setEnabled(is_read)

        # SET rows are read-only:
        # the wizard derives SET from READ — a manual edit would
        # silently desync the pair.
        set_tip = t("cal.Set_auto_tooltip")
        self.gain_spin.setEnabled(is_read)
        self.gain_spin.setToolTip(t("tip.Cal_gain") if is_read else set_tip)
        self.offset_spin.setEnabled(is_read)
        self.offset_spin.setToolTip(t("tip.Cal_offset") if is_read else set_tip)
        self.apply_btn.setEnabled(is_read)
        self.apply_btn.setToolTip(
            t("tip.Cal_apply_manual") if is_read else set_tip)

        # Test value — visible only for settable channels
        has_set = base in ENCODE
        self._set_test_box_enabled(has_set)
        if has_set:
            self.test_spin.setRange(0.0, load_device_limits()[f"{base}_max"])
            self.test_unit_label.setText(unit)

        # Clear rolling buffer for the base channel
        buf = self._raw_buffers.get(base)
        if buf is not None:
            buf.clear()
        if base == CHANNEL_IA:
            self._ia_range_buffer.clear()
        self._update_preview()

        is_ia_range = ch in IA_RANGE_CHANNELS
        self.both_ia_cb.setVisible(is_ia_range)
        if is_ia_range:
            self.both_ia_cb.setChecked(False)

    # ── Manual edit ──────────────────────────────────────────────────

    def _calibration_to_change(self) -> CalibrationData:
        """The calibration, and a copy of it as it is, for "Discard" to go back
        to: of all changes since it was saved the first makes the copy."""
        calibration = self.get_calibration()
        if self._snapshot is None:
            self._snapshot = calibration.snapshot()
        return calibration

    def _say_what_is_stale(self, changed: Sequence[str], *, by_hand: bool) -> None:
        """READ of these channels was corrected anew, and what had been derived
        from the old one stays as it was: the SET of a channel, unless it is the
        wizard that has just made both, and the channels calibrated by it. The
        user is told of all of it in one box — the fix is to run the wizard."""
        calibration = self.get_calibration()
        told = []
        for channel in changed:
            of_set = calibration.channels.get(f"{channel}_{CAL_SET}")
            if by_hand and of_set is not None and not of_set.is_default():
                told.append(t("cal.Set_stale_warning", channel=channel.upper()))
            others = calibrated_by(calibration, channel)
            if others:
                told.append(t("cal.Others_stale", channel=channel.upper(),
                              others=", ".join(one.upper() for one in others)))
        if told:
            log.warning("To be calibrated again: %s", " ".join(told))
            QMessageBox.information(self, t("cal.Stale_title"), "\n\n".join(told))

    def _apply_manual(self) -> None:
        sel = self._channel_of_the_button(t("cal.Manual_edit"))
        if not sel:
            return
        ch, direction = sel
        if direction == CAL_SET:
            # SET coefficients are wizard-derived from READ —
            # guard against programmatic calls; the UI is disabled too.
            return
        cal = self._calibration_to_change()

        gain = self.gain_spin.value()
        offset = self.offset_spin.value()
        meant_for = [ch]
        if ch in IA_RANGE_CHANNELS and self.both_ia_cb.isChecked():
            meant_for.append(_other_ia_range(ch))
        # (the coefficients of the wizard, applied over themselves, got the
        # date of today and "SET is stale")
        to_change = [one for one in meant_for if not self._fields_say_what_stands(one, direction)]
        if to_change and not fit_within_bounds(ch, gain, offset):
            # Out-of-bounds coefficients almost always mean a unit
            # or sign error, and they drive REAL
            # commands. Confirm explicitly (expert override stays possible).
            (g_lo, g_hi), (o_lo, o_hi) = coefficient_bounds(ch)
            reply = QMessageBox.question(
                self, t("cal.Manual_edit"),
                t("cal.Manual_out_of_bounds",
                  gain=f"{gain:g}", offset=f"{offset:g}",
                  g_lo=f"{g_lo:g}", g_hi=f"{g_hi:g}",
                  o_lo=f"{o_lo:g}", o_hi=f"{o_hi:g}"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
            log.warning("Manual calibration outside sanity bounds applied "
                        "by user: %s %s gain=%g offset=%g",
                        ch, direction, gain, offset)
        for one in to_change:
            cal.set_channel(one, direction, gain, offset)
        meter_changed = [one for one in meant_for if cal.set_meter_accuracy(one, self.meter_spin.value())]
        self._say_what_is_stale(to_change, by_hand=True)
        if not to_change and not meter_changed:
            QMessageBox.information(self, t("cal.Manual_edit"), t(
                "cal.Nothing_to_apply", channel=", ".join(one.upper() for one in meant_for)))

        self._refresh_table()

    def _fields_say_what_stands(self, channel: str, direction: str) -> bool:
        """Whether the coefficients in the fields are those the channel has
        already, as far as the fields show them."""
        stands = self.get_calibration().get_channel(channel, direction)
        return all(spin.value() == round(value, spin.decimals()) for spin, value in (
            (self.gain_spin, stands.gain), (self.offset_spin, stands.offset)))

    def _reset_one(self) -> None:
        sel = self._channel_of_the_button(t("cal.Manual_edit"))
        if not sel:
            return
        ch, direction = sel
        cal = self._calibration_to_change()
        meant_for = [ch]
        if ch in IA_RANGE_CHANNELS and self.both_ia_cb.isChecked():
            meant_for.append(_other_ia_range(ch))
        changed = [one for one in meant_for if not cal.get_channel(one, direction).is_default()]
        for one in meant_for:
            cal.reset_channel(one, direction)
        if direction == CAL_READ:
            self._say_what_is_stale(changed, by_hand=True)

        self._refresh_table()
        self._on_coeff_selection(self.coeff_table.currentRow(), 0, -1, -1)

    # ── Test value / Preview ────────────────────────────────────────

    def _on_preview_n_changed(self, n: int) -> None:
        self._raw_buffers = {
            ch: deque(self._raw_buffers.get(ch, []), maxlen=n)
            for ch in ALL_READ_CHANNELS
        }
        self._ia_range_buffer = deque(self._ia_range_buffer, maxlen=n)
        self._update_preview()

    def _set_test_box_enabled(self, enabled: bool) -> None:
        self.test_spin.setEnabled(enabled)
        self.test_set_btn.setEnabled(enabled)
        self.test_raw_btn.setEnabled(enabled)

    def _can_write_or_warn(self) -> bool:
        return may_command(self, t('msg.Not_sent_title'), "Calibration write blocked",
                           locked=self.get_write_locked(), owner=self.get_hw_busy())

    def _may_move_the_grid(self) -> bool:
        """The bias of the grid is set here to be looked at with a meter, and
        0 V is a value like any other. Over an anode and a screen the Manual
        tab has left on it opens the tube: an EL84 stood at 25 W of 12."""
        volts = {t(f"common.{name}"): self._last_read.get(channel, 0.0)
                 for name, channel in ((PARAM_UA, CHANNEL_UA), (PARAM_UG2, CHANNEL_UG2))}
        live = {name: value for name, value in volts.items() if value > OFF_READS_V}
        # (it reads a little deeper than it was told: the bias that stands,
        # sent once more, does not open it)
        if not live or -self.test_spin.value() <= GRID_STANDS_WITHIN_V + self.get_calibration().apply_read(
                CHANNEL_UG1, self._last_read[CHANNEL_UG1]):
            return True
        stands = ", ".join(f"{name} {value:.0f} {t('common.V')}" for name, value in live.items())
        log.warning("The grid is to be opened over %s", stands)
        return QMessageBox.question(
            self, t("cal.Test_value"), t("cal.Grid_over_a_voltage", voltages=stands),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def _send_test_value(self, use_calibration: bool) -> None:
        sel = self._channel_of_the_button(t("cal.Test_value"))
        if not sel:
            return
        base = read_as(sel[0])
        if base not in ENCODE:
            return
        # Single choke point for both "Test set" and "Test set raw" buttons.
        if not self._can_write_or_warn():
            return
        client = self.get_client()
        if not port_is_open(self, client):
            return
        # (under its question an emergency stop may have been pressed)
        if base == CHANNEL_UG1 and not (self._may_move_the_grid() and self._can_write_or_warn()):
            return
        param_name = DECODE[base][0]
        value = self.test_spin.value()
        if base == CHANNEL_UG1:
            # The test spinbox holds the bias magnitude (0..24); the
            # canonical lm19/ domain — and the SET calibration with its
            # (-24, 0) clamp — is negative physical volts, so convert at
            # the UI boundary. encode_ug1 takes abs() for the wire.
            value = -value
        if use_calibration:
            value = self.get_calibration().command_for(base, value)
        raw_int = ENCODE[base](value)
        try:
            # (no button is heard until this returns, the emergency stop among
            # them: it waits for no reading of the poll)
            with client.goes_first():
                if base in HEATER_COMPLEMENT and raw_int > 0:
                    release_other_heater_channel(client, by_voltage=base == CHANNEL_UH)
                send_by_hand(client, param_name, raw_int)
        except ProtectionStands as trip:
            # sent over it, the voltage would stand on the short: the tester
            # obeys, and its anode trips no second time
            log.warning("Test value of %s refused: %s", param_name, trip)
            try:
                # (the second copy of the command may have come after the trip)
                with client.goes_first():
                    client.set_param(param_name, 0)
            except PORT_ERRORS as exc:
                log.warning("%s was not taken off after the trip: %s", param_name, exc)
            say_of_a_trip(self, trip.error)
        except PORT_ERRORS as exc:
            # The operator pressed Test-set and nothing happened —
            # a silent log line reads as "command accepted".
            log.warning("Failed to set test value: %s", exc)
            QMessageBox.warning(
                self, t("msg.Error"),
                # (hands may be on the leads: "failed" over 250 V is no answer)
                t("conn.Write_not_confirmed", channel=param_name)
                if isinstance(exc, NotConfirmed)
                else t("cal.Test_set_failed", param=param_name, error=why_nothing_is_read(exc)))

    def _set_test_value(self) -> None:
        self._send_test_value(use_calibration=True)

    def _set_test_value_raw(self) -> None:
        self._send_test_value(use_calibration=False)

    def _update_preview(self) -> None:
        sel = self._selected_channel()
        if not sel:
            self.preview_label.setText("")
            return
        ch, direction = sel
        base = read_as(ch)
        if direction == CAL_SET:
            self._preview_the_command(base)
            return
        buf = self._raw_buffers.get(base)
        if buf and ch in IA_RANGE_CHANNELS:
            # ia_low / ia_high: only the samples taken on this row's range
            # — coefficients of one range previewed on the other range's
            # samples would show a plausible but meaningless number.
            wanted = EXPECTED_RANGE[ch]
            buf = [v for v, rg in zip(buf, self._ia_range_buffer) if rg == wanted]
        if not buf:
            self.preview_label.setText("")
            return
        mean_raw = statistics.mean(buf)
        preview_val = mean_raw * self.gain_spin.value() + self.offset_spin.value()
        fmt = _FORMAT.get(base, _USUAL_FORMAT)
        self.preview_label.setText(
            t("cal.Preview_result",
              raw=f"{mean_raw:{fmt}}",
              result=f"{preview_val:{fmt}}",
              unit=CHANNEL_UNITS[ch],
              n=len(buf))
        )

    def _preview_the_command(self, channel: str) -> None:
        """What the tester would be sent for the value to be tested: that is
        what a SET correction works on. (Applied to a reading it made -0.5 V of
        an anode that was off.)"""
        asked = self.test_spin.value()
        if channel == CHANNEL_UG1:
            asked = -asked          # (see ``_send_test_value``)
        sent = self.get_calibration().command_for(channel, asked)
        fmt = _FORMAT.get(channel, _USUAL_FORMAT)
        self.preview_label.setText(t(
            "cal.Preview_command", asked=f"{asked:{fmt}}", sent=f"{sent:{fmt}}",
            unit=CHANNEL_UNITS[channel]))

    # ── Actions ──────────────────────────────────────────────────────

    def _reset_all(self) -> None:
        reply = QMessageBox.question(
            self, t("cal.Reset_all_title"),
            t("cal.Reset_all_confirm"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        cal = self._calibration_to_change()
        cal.reset_all()
        self._refresh_table()

    def _start_wizard(self) -> None:
        sel = self._channel_of_the_button(t("cal.Wizard"))
        if not sel:
            return
        ch, _direction = sel
        # The wizard commands setpoints from its first page — block the
        # launch under emergency-lock / hw-busy.
        if not self._can_write_or_warn():
            return
        from app.calibration_wizard import CalibrationWizard
        client = self.get_client()
        if not port_is_open(self, client):
            return
        # The first page asks for hands on the leads and for the tube to be
        # taken out, and the wizard then drives one output of the tester:
        # whatever Manual left on the others would stay beside it. The heater
        # is among them: a 6N6P forgotten in the socket on 6.3 V stood at 35 W
        # of 9.6 where the resistor alone was meant to be. And the first page
        # says what stands on them: the tester has to confirm it.
        with client.goes_first():
            outcome = zero_outputs(client, self.app_config.ug1_after_stop, confirm=True)
        self.on_reset_outcome(outcome)
        if not outcome.complete:
            QMessageBox.warning(self, t("msg.COM"), t(
                "cal.Wiz_reset_failed", channels=", ".join(outcome.failed)))
            return
        cal = self._calibration_to_change()
        stood = cal.get_channel(ch, CAL_READ)
        wizard = CalibrationWizard(
            client=client,
            calibration=cal,
            channel=ch,
            cal_samples=self.app_config.cal_measure_samples,
            cal_interval_ms=max(self.app_config.cal_measure_interval_ms,
                                _LEAST_INTERVAL_MS),
            cutoff_bias_v=self.app_config.ug1_after_stop,
            parent=self,
            # Defense-in-depth: re-check before each per-page set_param in
            # case lock/busy changes while the (modal) wizard is open.
            write_guard=lambda: (not self.get_write_locked()
                                 and self.get_hw_busy() is None),
            # One load resistor usually serves all three current channels
            # — the value and rating entered last are offered again in
            # this session. None before that: 10 kOhm and 10 W stood in the
            # fields, and whoever left them there had 8.2 in the socket and
            # was 18 % off, or a resistor for 2 W under 4.
            resistor_ohm=self._wizard_resistor_ohm or NOT_ENTERED,
            resistor_w=self._wizard_resistor_w or NOT_ENTERED,
            on_reset_outcome=self.on_reset_outcome,
        )
        self.has_a_resistor_in_the_socket = True
        try:
            accepted = wizard.exec()
        finally:
            self.has_a_resistor_in_the_socket = False
        if wizard.resistor_ohm():               # (neither absent nor empty)
            self._wizard_resistor_ohm = wizard.resistor_ohm()
            self._wizard_resistor_w = wizard.resistor_w()
        # (a child of the tab, it would stay with all its pages and timers)
        wizard.deleteLater()
        if accepted:
            self._refresh_table()
            made = cal.get_channel(ch, CAL_READ)
            if (made.gain, made.offset) != (stood.gain, stood.offset):
                self._say_what_is_stale([ch], by_hand=False)

    # ── Save / Discard ───────────────────────────────────────────────

    def _save(self) -> bool:
        """Save calibration; returns True on success: a failed save does
        not leave the changes safe."""
        cal = self.get_calibration()
        try:
            cal.save(calibration_path())
            self._snapshot = None
            self._update_status()
            log.info("Calibration saved: %s", cal.summary())
            return True
        except (OSError, ValueError, TypeError) as exc:
            log.exception("Calibration save failed")
            QMessageBox.warning(self, t("msg.Error"), failure_text(exc))
            return False

    def _discard(self) -> None:
        if self._snapshot is None:
            return
        cal = self.get_calibration()
        cal.restore(self._snapshot)
        self._snapshot = None
        self._refresh_table()
        sel = self._selected_channel()
        if sel:
            self._on_coeff_selection(self.coeff_table.currentRow(), 0, -1, -1)

    # ── Live readings ────────────────────────────────────────────────

    def update_live_params(self, data: Dict) -> None:
        """The readings of the tester as the window polls them, raw: every
        value of one frame, with the range its anode current was taken on and
        the error that stands.

        The tab read the tester itself, on the thread of the window: with the
        answers lost each reading held it for two seconds, and the emergency
        stop waited as long."""
        cal = self.get_calibration()
        try:
            raw_data = {}
            for ch in ALL_READ_CHANNELS:
                decoded = DECODE[ch][1](data[ch])
                if ch == CHANNEL_IA:
                    # The two Ia ranges have separate READ fits — the
                    # reading is calibrated with the range the firmware
                    # reports for it, and the row shows which one.
                    ia_range = data["ia_range"]
                    calibrated = cal.apply_read(ch, decoded, ia_range=ia_range)
                    range_text = t(IA_RANGE_LABEL_KEYS[ia_range])
                else:
                    calibrated = cal.apply_read(ch, decoded)
                    range_text = ""
                raw_data[ch] = (decoded, calibrated, range_text)
                self._raw_buffers[ch].append(decoded)
                if ch == CHANNEL_IA:
                    self._ia_range_buffer.append(ia_range)
        except Exception:
            # a mistake of the program: the figures are old all the same
            log.exception("The live table of the calibration was not read")
            self.readings_are_old(t("msg.Error"))
            raise
        self._show_the_trip(data["er"])

        self._last_read = {ch: decoded for ch, (decoded, _calibrated, _range) in raw_data.items()}
        self.readings_are_old("")
        for row, ch in enumerate(ALL_READ_CHANNELS):
            decoded, calibrated, range_text = raw_data[ch]
            unit, fmt = CHANNEL_UNITS[ch], _FORMAT.get(ch, _USUAL_FORMAT)
            raw_text = f"{decoded:{fmt}} {unit}"
            if range_text:
                raw_text = t("cal.Live_raw_with_range", raw=raw_text, range=range_text)
            self.live_table.item(row, 1).setText(raw_text)
            self.live_table.item(row, 2).setText(f"{calibrated:{fmt}} {unit}")

            delta = calibrated - decoded
            if abs(decoded) > EPS:
                pct = delta / decoded * PERCENT
                self.live_table.item(row, 3).setText(f"{delta:+{fmt}} ({pct:+.1f}%)")
            else:
                self.live_table.item(row, 3).setText(f"{delta:+{fmt}}")

        self._update_preview()

    def _show_the_trip(self, error: int) -> None:
        """The protection of the tester has tripped: the tab that puts test
        voltages on says so, and what to do. (With an error nobody has heard
        of since, it stays said.)"""
        self.trip_label.setText(
            warned(t("cal.Trip_stands", error=names_of_the_error(error)) + "\n"
                   + t("cal.Wiz_clear_the_error")) if error else "")
        self.trip_label.setVisible(bool(error))

    def readings_are_old(self, tag: str) -> None:
        """The figures of the table are the last that were read: grey, and
        the title says why (``tag``); empty - read just now."""
        if tag == self._old_tag:
            return
        self._old_tag = tag
        self.live_group.setTitle(
            " ".join(filter(None, (t("cal.Live_readings"), tag))))
        grey = QBrush(QColor(COLOR_MUTED_TEXT)) if tag else None
        for row in range(self.live_table.rowCount()):
            for column in range(1, self.live_table.columnCount()):
                self.live_table.item(row, column).setData(
                    Qt.ItemDataRole.ForegroundRole, grey)
        # worked out from the last of the same readings
        self.preview_label.setStyleSheet(
            STYLE_MUTED_ITALIC if tag else STYLE_ITALIC_PREVIEW)

    # ── Unsaved changes guard ────────────────────────────────────────

    def has_unsaved_changes(self) -> bool:
        return self._snapshot is not None and self.get_calibration().dirty

    def prompt_save_if_dirty(self) -> bool:
        """Prompt user to save unsaved changes. Returns True if OK to proceed."""
        if not self.has_unsaved_changes():
            return True
        box = QMessageBox(
            QMessageBox.Icon.Question, t("cal.Unsaved_title"), t("cal.Unsaved_msg"),
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel, self)
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        # (in some languages Qt calls it "Reject", and "Cancel" stands beside)
        box.button(QMessageBox.StandardButton.Discard).setText(t("msg.Do_not_save"))
        reply = box.exec()
        if reply == QMessageBox.StandardButton.Save:
            # A failed save must keep the user here — returning
            # True would let the caller discard the unsaved calibration.
            return self._save()
        if reply == QMessageBox.StandardButton.Discard:
            self._discard()
            return True
        return False
