"""The Manual tab: the outputs of the tester set by hand, points read one at a
time, and the currents as they go."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


from lm19.config import LampConfig, load_device_limits
from lm19.protocol import (
    PARAM_AN,
    PARAM_IH,
    PARAM_UA,
    PARAM_UG1,
    PARAM_UG2,
    PARAM_UH,
    LM19Serial,
    WireTaken,
    decode_ia,
    decode_ig2,
    decode_ih,
    decode_ug1,
    decode_uh,
    encode_ih,
    encode_uh,
    encode_ug1,
    same_setpoint,
)
from app.hw_ownership import HW_BUSY_PREHEAT, HW_BUSY_RESET, may_command, port_is_open
from app.lamp_panel import heater_is_on, read_heater_level
from app.live_panel import HEATER_NOMINAL_TOLERANCE_PCT, LIVE_GROUPED, LivePanel
from app.manual_chart import CurrentsChart
from app.trip_words import say_of_a_trip, why_nothing_is_read
from app.ui_theme import (
    COLOR_ORANGE, MANUAL_WARN_COL_WIDTH, text_color_style,
)
from app.widget_factory import make_double_spinbox
from i18n_setup import t
from lm19.label_formats import WARNING_MARK
from lm19.scan.io import everything_read
from lm19.safe_reset import (
    HEATER_OUTPUTS,
    held,
    OUTPUT_ANODE,
    OUTPUT_SCREEN,
    PORT_ERRORS,
    ProtectionStands,
    ResetOutcome,
    nothing_reset,
    put_on_anode,
    zero_outputs,
    send_by_hand,
)
from lm19.calibration import (
    CHANNEL_IA,
    CHANNEL_IG2,
    CHANNEL_IH,
    CHANNEL_UA,
    CHANNEL_UG1,
    CHANNEL_UG2,
    CHANNEL_UH,
)
from lm19.constants import MS_PER_S

if TYPE_CHECKING:
    from lm19.app_config import AppConfig
    from lm19.calibration import CalibrationData

log = logging.getLogger(__name__)


# ── module local constants ──
# The columns of the points taken: the key of a point, the words over it, how
# its figures are written.
_POINT_COLUMNS = (("ua", 'common.Ua', ".1f"), ("ug1", 'common.Ug1', ".2f"), ("ug2", 'common.Ug2', ".1f"),
                  ("ig2", 'common.Ig2', ".2f"), ("ia", 'common.Ia', ".2f"))
_POINTS_TABLE_H = 150
# A field with "Auto" ticked sends its value this long after the last change:
# the arrows held down send where they stopped, not every step on the way.
_AUTO_APPLY_DELAY_MS = 300


class ManualTab(QWidget):
    """Manual control tab for setting parameters and taking single point measurements."""

    def __init__(
        self,
        get_client: Callable[[], Optional[LM19Serial]],
        get_app_config: Callable[[], AppConfig],
        get_calibration: Callable[[], CalibrationData],
        get_write_locked: Callable[[], bool],
        get_hw_busy: Callable[[], Optional[str]],
        on_add_to_main_plot: Callable[[List[Dict]], None],
        on_save: Callable[[List[Dict]], None] = lambda pts: None,
        get_current_lamp: Callable[[], Optional[LampConfig]] = lambda: None,
        on_reset_outcome: Callable[[ResetOutcome], None] = lambda outcome: None,
        on_written: Callable[[str, int], None] = lambda channel, value: None,
        on_write_failed: Callable[[str, Exception], None] = lambda channel, why: None,
        on_switched_off: Callable[[int], None] = lambda anode: None,
        on_stop_the_run: Callable[[bool], None] = lambda heater_goes_off: None,
        a_test_follows: Callable[[], bool] = lambda: False,
        get_lamp_id: Callable[[], str] = lambda: "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.get_client = get_client
        self.get_calibration = get_calibration
        self.get_write_locked = get_write_locked
        self.get_hw_busy = get_hw_busy
        self.get_app_config = get_app_config
        self.on_add_to_main_plot = on_add_to_main_plot
        self.on_save = on_save
        self.get_current_lamp = get_current_lamp
        self.on_reset_outcome = on_reset_outcome
        self.on_written = on_written
        self.on_write_failed = on_write_failed
        self.on_switched_off = on_switched_off
        self.on_stop_the_run = on_stop_the_run
        self.a_test_follows = a_test_follows
        self.get_lamp_id = get_lamp_id
        self.manual_points: List[Dict] = []
        # the lamp, its type and ID, each of them was taken on: a point goes
        # to a file and carries its readings alone
        self._lamps_of_points: List[Tuple[str, str]] = []
        # ... and the anode of the tester each was taken on
        self._anodes_of_points: List[int] = []
        self._auto_debounce: Dict[str, QTimer] = {}
        # the tube and the anode, not its own, it was told to be fed on
        self._fed_off_its_anode: Optional[Tuple[str, int]] = None
        self._build_ui()
        self._setup_auto_debounce()
        self.uh_spin.valueChanged.connect(
            lambda _v: self.refresh_heater_setpoint_warnings())
        self.ih_spin.valueChanged.connect(
            lambda _v: self.refresh_heater_setpoint_warnings())
        self.refresh_heater_setpoint_warnings()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        right = QVBoxLayout()

        left.addWidget(self._build_set_values_group())
        self.live_panel = LivePanel(
            title=t('manual.Live_Readings'), sep=": ", bold_ia=True, layout_mode=LIVE_GROUPED
        )
        left.addWidget(self.live_panel)
        left.addWidget(self._build_point_collection_group())
        self.chart = CurrentsChart()
        left.addWidget(self.chart.controls)
        left.addStretch(1)
        right.addWidget(self.chart.plot)

        layout.addLayout(left, 0)
        layout.addLayout(right, 1)

    def _build_set_values_group(self) -> QGroupBox:
        """(The fields stop where the tester stops (device.json): a value
        past it was cut back to the tester's limit on its way, with a line
        in the log alone -- a grid set to -40 V stood at -24 V, the tube
        more open than the field said.)"""
        box = QGroupBox(t('manual.Set_Values'))
        form = QFormLayout(box)
        device = load_device_limits()
        self._add_the_voltages(form, device)
        self._add_the_heater(form, device)
        self._add_the_anode(form)
        form.addRow(self._build_the_buttons())
        return box

    def _setpoint_row(self, field: QDoubleSpinBox, mark: QLabel,
                      send: Callable[[], None]) -> Tuple[QHBoxLayout, QCheckBox, QPushButton]:
        """A field, its mark, "Auto" and "Set"; the last two are returned with
        the row."""
        auto = QCheckBox(t('manual.Auto'))
        auto.setToolTip(t("tip.Manual_auto_apply",
                          delay=f"{_AUTO_APPLY_DELAY_MS / MS_PER_S:g}",
                          from_lamp=t('manual.From_Lamp'),
                          read_all=t('manual.Read_All'),
                          health=t('tab.Health'),
                          apply_all=t('manual.Apply_All')))
        button = QPushButton(t('manual.Set'))
        button.setToolTip(t("tip.Manual_set_single"))
        button.clicked.connect(send)
        row = QHBoxLayout()
        for widget in (field, mark, auto, button):
            row.addWidget(widget)
        return row, auto, button

    def _add_the_voltages(self, form: QFormLayout, device: Dict[str, float]) -> None:
        # keyboard_tracking=False: with "Auto" a field commands the tester, and
        # "-12" typed with a pause put -1 V on the grid on its way — a tube
        # with its anode fed all but fully open
        self.ua_spin = make_double_spinbox(
            min_val=0, max_val=device["ua_max"], value=100,
            decimals=1, tooltip_key="tip.Manual_ua_target",
            keyboard_tracking=False,
        )
        self.ug1_spin = make_double_spinbox(
            min_val=-device["ug1_max"], max_val=0, value=-5,
            step=0.1, decimals=2,
            tooltip_key="tip.Manual_ug1_target",
            keyboard_tracking=False,
        )
        self.ug2_spin = make_double_spinbox(
            min_val=0, max_val=device["ug2_max"], value=100,
            decimals=1, tooltip_key="tip.Manual_ug2_target",
            keyboard_tracking=False,
        )
        self.ua_warn_slot, self.ug1_warn_slot, self.ug2_warn_slot = (self._make_warn_slot() for _ in range(3))
        ua_row, self.ua_auto_cb, self.ua_btn = self._setpoint_row(self.ua_spin, self.ua_warn_slot, self._set_ua)
        ug1_row, self.ug1_auto_cb, self.ug1_btn = self._setpoint_row(self.ug1_spin, self.ug1_warn_slot, self._set_ug1)
        ug2_row, self.ug2_auto_cb, self.ug2_btn = self._setpoint_row(self.ug2_spin, self.ug2_warn_slot, self._set_ug2)
        for name, row in (('common.Ua', ua_row), ('common.Ug1', ug1_row), ('common.Ug2', ug2_row)):
            form.addRow(t('common.Label_unit_colon', label=t(name), unit=t('common.V')), row)

    def _add_the_heater(self, form: QFormLayout, device: Dict[str, float]) -> None:
        """Heater mode radio: Uh (voltage) vs Ih (current) — mutually exclusive
        in firmware.

        The fields here stand within the limits of the TESTER, not of the
        tube: by hand the user does what he wants (a cathode is
        rejuvenated above its card), and a run holds the card by itself."""
        self.heater_mode_group = QButtonGroup(self)
        self.heater_uh_radio = QRadioButton(
            t('common.Label_unit_colon', label=t('common.Uh'), unit=t('common.V'))
        )
        self.heater_ih_radio = QRadioButton(
            t('common.Label_unit_colon', label=t('common.Ih'), unit=t('common.A'))
        )
        self.heater_uh_radio.setToolTip(t("tip.Heater_mode_uh"))
        self.heater_ih_radio.setToolTip(t("tip.Heater_mode_ih"))
        self.heater_uh_radio.setChecked(True)
        self.heater_mode_group.addButton(self.heater_uh_radio, 0)
        self.heater_mode_group.addButton(self.heater_ih_radio, 1)
        self.heater_mode_group.idToggled.connect(self._on_heater_mode_changed)
        self.uh_spin = make_double_spinbox(
            min_val=0, max_val=device["uh_max"], value=6.3,
            step=0.1, decimals=2,
            tooltip_key="tip.Manual_uh_target",
            keyboard_tracking=False,
        )
        self.ih_spin = make_double_spinbox(
            min_val=0, max_val=device["ih_max"], value=0,
            # (Qt steps by one: with "Auto" a notch of the wheel put 1.3 A
            # through a heater of 0.3)
            step=0.01, decimals=3, tooltip_key="tip.Manual_ih_target",
            keyboard_tracking=False,
        )
        # off-nominal markers
        self.uh_warn_lbl, self.ih_warn_lbl = (self._make_warn_slot(WARNING_MARK) for _ in range(2))
        uh_row, self.uh_auto_cb, self.uh_btn = self._setpoint_row(self.uh_spin, self.uh_warn_lbl, self._set_uh)
        ih_row, self.ih_auto_cb, self.ih_btn = self._setpoint_row(self.ih_spin, self.ih_warn_lbl, self._set_ih)
        form.addRow(self.heater_uh_radio, uh_row)
        form.addRow(self.heater_ih_radio, ih_row)
        self._set_heater_controls_enabled(ih_mode=False)

    def _add_the_anode(self, form: QFormLayout) -> None:
        self.anode_group = QButtonGroup(self)
        self.anode_1, self.anode_2 = QRadioButton("1"), QRadioButton("2")
        self.anode_1.setChecked(True)
        row = QHBoxLayout()
        for number, button in enumerate((self.anode_1, self.anode_2), start=1):
            self.anode_group.addButton(button, number)
            button.setToolTip(t("tip.Anode_select"))
            row.addWidget(button)
        self.an_set_btn = QPushButton(t('manual.Set'))
        self.an_set_btn.setToolTip(t("tip.Manual_set_an"))
        self.an_set_btn.clicked.connect(self._set_an)
        row.addWidget(self.an_set_btn)
        row.addStretch(1)
        form.addRow(t("lamp.Anode"), row)

    def _build_the_buttons(self) -> QHBoxLayout:
        self.apply_all_btn = QPushButton(t('manual.Apply_All'))
        self.apply_all_btn.setToolTip(t("tip.Manual_apply_all"))
        self.apply_all_btn.clicked.connect(self._apply_all)
        self.read_all_btn = QPushButton(t('manual.Read_All'))
        self.read_all_btn.setToolTip(
            t('tip.Read_all', apply_all=t('manual.Apply_All')))
        self.read_all_btn.clicked.connect(self._read_all)
        self.load_lamp_btn = QPushButton(t('manual.From_Lamp'))
        self.load_lamp_btn.setToolTip(
            t('tip.From_lamp', apply_all=t('manual.Apply_All')))
        self.load_lamp_btn.clicked.connect(self._load_from_lamp)
        self.reset_hv_btn = QPushButton(t('manual.Reset_HV'))
        self.reset_hv_btn.setToolTip(t('tip.Reset_HV'))
        self.reset_hv_btn.clicked.connect(self._reset_hv)
        self.reset_all_btn = QPushButton(t('manual.Reset_All'))
        self.reset_all_btn.setToolTip(t("tip.Manual_reset_all"))
        self.reset_all_btn.clicked.connect(self._reset_all)
        row = QHBoxLayout()
        for button in (self.apply_all_btn, self.read_all_btn, self.load_lamp_btn,
                       self.reset_hv_btn, self.reset_all_btn):
            row.addWidget(button)
        return row

    def _build_point_collection_group(self) -> QGroupBox:
        point_box = QGroupBox(t('manual.Single_Point'))
        point_layout = QVBoxLayout(point_box)

        point_btn_row = QHBoxLayout()
        self.take_point_btn = QPushButton(t('manual.Take_Point'))
        self.take_point_btn.setToolTip(t("tip.Manual_take_point"))
        self.take_point_btn.clicked.connect(self._take_point)
        self.add_to_plot_btn = QPushButton(t('manual.Add_to_Main_Plot'))
        self.add_to_plot_btn.setToolTip(t("tip.Manual_add_to_plot"))
        self.add_to_plot_btn.clicked.connect(self._add_to_main_plot)
        self.clear_points_btn = QPushButton(t('manual.Clear_Points'))
        self.clear_points_btn.setToolTip(t("tip.Manual_clear_points"))
        self.clear_points_btn.clicked.connect(self._clear_points)
        point_btn_row.addWidget(self.take_point_btn)
        point_btn_row.addWidget(self.add_to_plot_btn)
        point_btn_row.addWidget(self.clear_points_btn)
        point_layout.addLayout(point_btn_row)

        save_row = QHBoxLayout()
        self.copy_points_btn = QPushButton(t('manual.Copy'))
        self.copy_points_btn.setToolTip(t('tip.Copy_points'))
        self.copy_points_btn.clicked.connect(self._copy_points_to_clipboard)
        self.save_btn = QPushButton(t('manual.Save'))
        self.save_btn.setToolTip(t('tip.Save_manual'))
        self.save_btn.clicked.connect(self._save)
        self.include_points_cb = QCheckBox(t('manual.Include_points'))
        self.include_points_cb.setChecked(True)
        self.include_points_cb.setToolTip(t('tip.Include_points'))
        save_row.addWidget(self.copy_points_btn)
        save_row.addWidget(self.save_btn)
        save_row.addWidget(self.include_points_cb)
        save_row.addStretch(1)
        point_layout.addLayout(save_row)

        self.points_label = QLabel(t('manual.Points_taken', count=0))
        point_layout.addWidget(self.points_label)

        # Table for taken points
        self.points_table = QTableWidget(0, len(_POINT_COLUMNS))
        self.points_table.setHorizontalHeaderLabels([t(name) for _key, name, _written in _POINT_COLUMNS])
        self.points_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        # (it shows them: a figure typed into it went nowhere)
        self.points_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.points_table.setMaximumHeight(_POINTS_TABLE_H)
        point_layout.addWidget(self.points_table)

        return point_box

    def _get_client_or_warn(self) -> Optional[LM19Serial]:
        client = self.get_client()
        return client if port_is_open(self, client) else None

    def _client_to_write(self) -> Optional[LM19Serial]:
        """The tester, while it may be commanded from here; else why not is
        told."""
        return self._get_client_or_warn() if self._can_write_or_warn() else None

    def _can_write_or_warn(self) -> bool:
        return may_command(self, t('msg.Not_sent_title'), "Manual write blocked",
                           locked=self.get_write_locked(), owner=self.get_hw_busy())

    def _write(self, client: LM19Serial, channel: str, value: int, *,
               anode: Optional[int] = None) -> bool:
        """One setpoint to the tester. A port in trouble is told to the
        owner of the window and answered with False — never raised out of
        a button's slot, where nobody would hear it.

        What feeds the tube does not go out over an error of the tester: it
        obeys after a trip, its anode trips no second time, and the voltage
        stands on the short. A voltage for the tube goes to its *anode*;
        the tube is moved there with its voltages off. Whatever goes out is
        confirmed by the tester (``send_by_hand``).

        No button is heard until this returns, the emergency stop among
        them: it waits for no reading of the poll."""
        try:
            with client.goes_first():
                if channel == PARAM_AN:
                    self._move_to_anode(client, value)
                else:
                    if anode is not None and value:
                        self._move_to_anode(client, anode)
                    send_by_hand(client, channel, value)
        except ProtectionStands as trip:
            log.warning("Manual write of %s=%s refused: %s", channel, value, trip)
            # (the second copy of the command may have come after the trip)
            self._write_all(client, [(OUTPUT_SCREEN, 0), (OUTPUT_ANODE, 0)])
            say_of_a_trip(self, trip.error)
            return False
        except PORT_ERRORS as exc:
            log.warning("Manual write of %s failed: %s", channel, exc)
            self.on_write_failed(channel, exc)
            return False
        self.on_written(channel, value)
        return True

    def _write_all(self, client: LM19Serial,
                   steps: Sequence[Tuple[str, int]]) -> bool:
        """Setpoints one after another, stopping at the first that does
        not get through: what follows it was planned on top of it."""
        return all(self._write(client, channel, value)
                   for channel, value in steps)

    def _move_to_anode(self, client: LM19Serial, anode: int) -> None:
        if put_on_anode(client, anode):
            self.on_switched_off(anode)

    def _feed(self, client: LM19Serial, channel: str, value: int) -> None:
        """A voltage for the anode or the screen goes to the anode of the
        switch beside it. The tester stands on the one its last run put it
        on: a pentode fed there has its screen on and no anode beside it."""
        # (under the question an emergency stop may have been pressed)
        if not value or (self._on_its_anode_or_confirmed() and self._can_write_or_warn()):
            self._write(client, channel, value,
                        anode=int(self.anode_group.checkedId()))

    def _set_an(self) -> None:
        client = self._client_to_write()
        if client:
            self._write(client, PARAM_AN, int(self.anode_group.checkedId()))

    def _set_ua(self) -> None:
        client = self._client_to_write()
        if client:
            # Working-point command → SET feedforward.
            self._feed(client, PARAM_UA, int(round(self.get_calibration().command_for(
                CHANNEL_UA, self.ua_spin.value()))))

    def _set_ug1(self) -> None:
        client = self._client_to_write()
        if client:
            # Spinbox holds negative volts — same canonical domain as
            # apply_set("ug1", …), so the value passes through unchanged.
            self._write(client, PARAM_UG1, encode_ug1(self.get_calibration().apply_set(
                CHANNEL_UG1, self.ug1_spin.value())))

    def _set_ug2(self) -> None:
        client = self._client_to_write()
        if client:
            self._feed(client, PARAM_UG2, int(round(self.get_calibration().command_for(
                CHANNEL_UG2, self.ug2_spin.value()))))

    def _set_uh(self) -> None:
        client = self._client_to_write()
        if not client:
            return
        # Zeroing the inactive heater channel stays raw:
        # apply_set(0) == offset could command a non-zero value.
        if self.uh_spin.value() <= 0:
            self._switch_the_heater_off(client)
            return
        self._write_all(client, [
            (PARAM_UH, encode_uh(self.get_calibration().apply_set(
                CHANNEL_UH, self.uh_spin.value()))),
            (PARAM_IH, 0),
        ])

    def _set_ih(self) -> None:
        client = self._client_to_write()
        if not client:
            return
        if self.ih_spin.value() <= 0:
            self._switch_the_heater_off(client)
            return
        self._write_all(client, [
            (PARAM_IH, encode_ih(self.get_calibration().apply_set(
                CHANNEL_IH, self.ih_spin.value()))),
            (PARAM_UH, 0),  # raw zero — see _set_uh
        ])

    def _switch_the_heater_off(self, client: LM19Serial) -> None:
        """A heater set to zero: both channels, raw, and the window hears of
        it as of any reset - a line elsewhere may call the heater on."""
        if self._write_all(client, [(channel, 0) for channel in HEATER_OUTPUTS]):
            self.on_reset_outcome(ResetOutcome(zeroed=HEATER_OUTPUTS))

    @staticmethod
    def _make_warn_slot(glyph: str = "") -> QLabel:
        """Fixed-width slot right of a setpoint spinbox.

        Every Set-values row gets one, and the heater ones keep their size
        while hidden: a marker that appeared or cleared would otherwise
        re-flow its row and break the column alignment of the controls
        next to it.
        """
        lbl = QLabel(glyph)
        lbl.setFixedWidth(MANUAL_WARN_COL_WIDTH)
        policy = lbl.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        lbl.setSizePolicy(policy)
        if glyph:
            lbl.setStyleSheet(text_color_style(COLOR_ORANGE))
            lbl.setVisible(False)
        return lbl

    def refresh_heater_setpoint_warnings(self) -> None:
        """Flag heater setpoints that are off the selected lamp's rating.

        Advisory only, and deliberately tighter than the Apply All gate
        (``HEATER_NOMINAL_TOLERANCE_PCT`` — the same band that drives the
        live-panel badge — against the configurable
        ``manual_heater_tolerance_pct`` that blocks): the marker appears
        while the value is still merely questionable, the dialog only when
        it is far enough out to be worth interrupting for.
        """
        lamp = self.get_current_lamp()
        for spin, label, nominal, other_nominal, unit in (
            (self.uh_spin, self.uh_warn_lbl,
             lamp.uh if lamp else 0.0, lamp.ih if lamp else 0.0,
             t("common.V")),
            (self.ih_spin, self.ih_warn_lbl,
             lamp.ih if lamp else 0.0, lamp.uh if lamp else 0.0,
             t("common.A")),
        ):
            value = spin.value()
            if lamp is None:
                label.setVisible(False)
                continue
            if nominal <= 0:
                # No rating on this channel: only flag a value the user
                # actually dialled in, and only when the lamp is heated
                # through the other channel.
                off = value > 0 and other_nominal > 0
                tip = t("manual.Heater_warn_channel_tip", tube=lamp.tube_type)
            else:
                off = self._off_by_more_than_tolerance(
                    value, nominal, HEATER_NOMINAL_TOLERANCE_PCT)
                tip = t("manual.Heater_warn_tip",
                        nominal=f"{nominal:g}", unit=unit,
                        tube=lamp.tube_type,
                        pct=str(int(HEATER_NOMINAL_TOLERANCE_PCT)))
            label.setToolTip(tip if off else "")
            label.setVisible(off)

    def _on_heater_mode_changed(self, id_: int, checked: bool) -> None:
        if not checked:
            return
        self.forget_what_waits()
        self._set_heater_controls_enabled(ih_mode=(id_ == 1))

    def _set_heater_controls_enabled(self, ih_mode: bool) -> None:
        for w in (self.uh_spin, self.uh_auto_cb):
            w.setEnabled(not ih_mode)
        for w in (self.ih_spin, self.ih_auto_cb):
            w.setEnabled(ih_mode)
        self._offer_the_heater_buttons()

    def _offer_the_heater_buttons(self) -> None:
        """"Set" of the heater, by its voltage or by its current: of the one
        that is chosen. The field of the other shows what is not in force,
        and "Set" beside it took a heater off, or put 12.6 V on a tube heated
        by 0.3 A."""
        by_current = self.heater_ih_radio.isChecked()
        self.uh_btn.setEnabled(not by_current and not self.get_write_locked())
        self.ih_btn.setEnabled(by_current and not self.get_write_locked())

    def set_write_controls_locked(self, locked: bool) -> None:
        """The buttons here that feed the tube, for an emergency stop and for a
        port opened or closed. (The resets are at hand like any Stop.)"""
        self.forget_what_waits()
        for button in (self.ua_btn, self.ug1_btn, self.ug2_btn, self.an_set_btn, self.apply_all_btn):
            button.setEnabled(not locked)
        self._offer_the_heater_buttons()

    def _read_all(self) -> None:
        """The setpoints the tester holds into the fields, as they were asked
        for: "Apply All" puts back what stands. What it READS stands a little
        off them, and three rounds of the two buttons took an anode from 250
        to 235 V; and of a heater set by its voltage it reads a current too,
        which nobody set."""
        client = self._get_client_or_warn()
        if not client:
            return
        try:
            cal = self.get_calibration()
            with self._fields_filled_by_a_button(), client.reads_first():
                for spin, name, channel, decode in (
                        (self.ua_spin, PARAM_UA, CHANNEL_UA, float),
                        (self.ug1_spin, PARAM_UG1, CHANNEL_UG1, decode_ug1),
                        (self.ug2_spin, PARAM_UG2, CHANNEL_UG2, float),
                        (self.uh_spin, PARAM_UH, CHANNEL_UH, decode_uh),
                        (self.ih_spin, PARAM_IH, CHANNEL_IH, decode_ih)):
                    spin.setValue(cal.asked_by(channel, decode(held(client, name))))
                # ... and the anode they stand on: left on the first,
                # "Apply All" moved a pentode of the second off its own
                anode = self.anode_group.button(held(client, PARAM_AN))
            if anode is not None:
                anode.setChecked(True)
            uh, ih = self.uh_spin.value(), self.ih_spin.value()
            if uh > 0.0 or ih > 0.0:
                (self.heater_uh_radio if uh > 0.0 else self.heater_ih_radio).setChecked(True)
        except PORT_ERRORS as exc:
            log.warning("Failed to read params from device: %s", exc)
            QMessageBox.warning(self, t('msg.Error'), t('msg.Failed_to_read_params', error=why_nothing_is_read(exc)))

    def _load_from_lamp(self) -> None:
        """Load nominal parameters from the currently selected lamp into spin boxes."""
        lamp = self.get_current_lamp()
        if not lamp:
            QMessageBox.warning(self, t('msg.Lamp'), t('msg.No_lamp_selected'))
            return
        given = ((PARAM_UA, self.ua_spin, lamp.ua), (PARAM_UG1, self.ug1_spin, lamp.ug1),
                 (PARAM_UG2, self.ug2_spin, lamp.ug2), (PARAM_UH, self.uh_spin, lamp.uh),
                 (PARAM_IH, self.ih_spin, lamp.ih))
        with self._fields_filled_by_a_button():
            for _name, spin, value in given:
                spin.setValue(value)
        # Auto-select heater mode based on lamp config
        if lamp.ih > 0:
            self.heater_ih_radio.setChecked(True)
        else:
            self.heater_uh_radio.setChecked(True)
        # These voltages are of the system the card measures: on the other
        # anode they would go to another one, and a pentode's screen would
        # stand fed with its own anode left without a supply.
        (self.anode_2 if lamp.measuring_anode == 2 else self.anode_1).setChecked(True)
        # the 350 V of a 6L6G stood in the field as 300 without a word
        beyond = [(name, value, spin.value()) for name, spin, value in given
                  if not same_setpoint(name, value, spin.value())]
        if beyond:
            asked, stands = (", ".join(f"{one[0]} = {one[which]:g}" for one in beyond) for which in (1, 2))
            QMessageBox.information(self, t('msg.Lamp'), t(
                'msg.Card_beyond_the_tester', tube=lamp.tube_type, asked=asked, stands=stands))

    def load_from_conditions(self, conditions: Dict) -> None:
        """Load spinbox values from a measurement conditions dict."""
        with self._fields_filled_by_a_button():
            if "ua" in conditions:
                self.ua_spin.setValue(float(conditions["ua"]))
            if "ug1" in conditions:
                self.ug1_spin.setValue(float(conditions["ug1"]))
            if "ug2" in conditions:
                self.ug2_spin.setValue(float(conditions["ug2"]))
            uh, ih = (float(conditions.get(key) or 0.0) for key in ("uh", "ih"))
            self.uh_spin.setValue(uh)
            self.ih_spin.setValue(ih)
        # heated as the record says: with the switch left as it stood, 250 V
        # went to an EL84 on the 0.3 A of the tube before
        (self.heater_ih_radio if ih > 0.0 >= uh else self.heater_uh_radio).setChecked(True)
        an = conditions.get("an")
        if an is not None:
            btn = self.anode_group.button(int(an))
            if btn:
                btn.setChecked(True)

    def _setup_auto_debounce(self) -> None:
        """Create debounce timers and connect spinbox valueChanged to auto-apply."""
        params = {
            "ua":  (self.ua_spin,  self.ua_auto_cb,  self._set_ua),
            "ug1": (self.ug1_spin, self.ug1_auto_cb, self._set_ug1),
            "ug2": (self.ug2_spin, self.ug2_auto_cb, self._set_ug2),
            "uh":  (self.uh_spin,  self.uh_auto_cb,  self._set_uh),
            "ih":  (self.ih_spin,  self.ih_auto_cb,  self._set_ih),
        }
        for key, (spin, cb, setter) in params.items():
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(_AUTO_APPLY_DELAY_MS)
            timer.timeout.connect(setter)
            self._auto_debounce[key] = timer
            spin.valueChanged.connect(
                lambda _v, k=key, s=spin, c=cb: self._auto_send(k, s, c))
            # Enter, also on a figure that was left in the field before
            spin.entered.connect(
                lambda k=key, s=spin, c=cb: self._auto_send(k, s, c))
            cb.toggled.connect(lambda _on: self.forget_what_waits())

    def _auto_send(self, key: str, spin: QDoubleSpinBox, cb: QCheckBox) -> None:
        """With "Auto" ticked a figure goes to the tester by itself while
        its field is in the user's hands: an arrow, the wheel, Enter.

        A figure left behind — by a click elsewhere, for another window,
        for a menu — stays in the field. It may be half typed, and the
        click may be one on "Reset": sent on leaving, the voltage came
        back on the tube right after the outputs were zeroed. (A menu and
        another page of the window leave the focus where it is, and the
        field ends the typing all the same.)"""
        if (cb.isChecked() and spin.hasFocus() and spin.isVisible()
                and QApplication.activePopupWidget() is None):
            self._auto_debounce[key].start()

    def forget_what_waits(self) -> None:
        """Nothing "Auto" was about to send goes any more: the outputs
        are being reset or set all together, the tick or the heater mode
        was changed, the port opened or closed."""
        for timer in self._auto_debounce.values():
            timer.stop()

    @contextmanager
    def _fields_filled_by_a_button(self) -> Iterator[None]:
        """Fields filled from a card, a record or a reading wait for
        "Apply All", which asks about the heater, commands the anode and
        feeds the screen last. "Auto" sends what the USER changes, a
        field at a time: sent by it, a card fed the screen before the
        anode — and, of a tube measured on the other anode, left it fed
        with no anode at all."""
        try:
            yield
        finally:
            # the wait of a change just made by the user goes too: at its
            # end it would send the figure the button has put there
            self.forget_what_waits()

    @staticmethod
    def _off_by_more_than_tolerance(value: float, reference: float,
                                    tolerance_pct: float) -> bool:
        """True when *value* deviates from *reference* beyond the band.

        Both directions count: an over-driven heater is no more "ready"
        than a cold one.
        """
        if reference <= 0:
            return True
        return abs(value - reference) / reference * 100.0 > tolerance_pct

    def _heater_setpoint_reasons(self, use_uh: bool, target: float,
                                 unit: str, fmt: str,
                                 tolerance_pct: float) -> List[str]:
        """Reasons why the heater SETPOINT itself is not a normal operating
        point for the selected lamp.

        Checking the live reading against the setpoint alone cannot catch
        this: a 1 V setpoint reached exactly is "on target" and still
        starves a 6.3 V cathode. Without a selected lamp there is no
        nominal to compare against, so this contributes nothing.
        """
        lamp = self.get_current_lamp()
        if lamp is None:
            return []
        nominal = lamp.uh if use_uh else lamp.ih
        other_nominal = lamp.ih if use_uh else lamp.uh
        if nominal <= 0:
            if other_nominal > 0:
                # Voltage-driving a current-heated lamp (or vice versa):
                # the card gives no nominal for the selected channel.
                return [t("manual.Heater_reason_channel_mismatch",
                          tube=lamp.tube_type,
                          channel=t("common.Uh") if use_uh else t("common.Ih"),
                          nominal=t("common.Ih") if use_uh else t("common.Uh"))]
            return []
        if target > 0 and not self._off_by_more_than_tolerance(
                target, nominal, tolerance_pct):
            return []
        return [t("manual.Heater_reason_setpoint_off_lamp",
                  target=fmt % target, nominal=fmt % nominal, unit=unit,
                  tube=lamp.tube_type,
                  pct=str(max(0, round(target / nominal * 100.0))))]

    def _heater_ready_or_confirmed(self, client: LM19Serial) -> bool:
        """Gate Apply All on the heater being at a sane operating point.

        Apply All commands the heater and the HV in one shot, so on a cold
        tube the anode voltage lands on an unemissive cathode: readings are
        meaningless and the cathode takes ion bombardment. Two independent
        things must hold, and each is reported on its own line:

        * the SETPOINT is a normal point for the selected lamp — a 1 V
          setpoint held perfectly still starves a 6.3 V cathode;
        * the tube is actually AT that setpoint — a deliberate reduced-
          heater experiment is legitimate, but only once it has settled.

        Returns True when Apply All may proceed.
        """
        use_uh = not self.heater_ih_radio.isChecked()
        target = self.uh_spin.value() if use_uh else self.ih_spin.value()
        unit = t("common.V") if use_uh else t("common.A")
        fmt = "%.2f" if use_uh else "%.3f"
        try:
            now = read_heater_level(client, use_uh, self.get_calibration())
        except PORT_ERRORS as exc:
            # Cannot confirm the heater state → apply nothing. Silently
            # commanding HV on an unknown heater is the failure this gate
            # exists to prevent.
            log.warning("Apply All blocked — heater read failed: %s", exc)
            QMessageBox.warning(self, t("msg.Heater_warning"),
                                t("manual.Heater_read_failed", error=why_nothing_is_read(exc)))
            return False

        tolerance_pct = float(
            self.get_app_config().manual_heater_tolerance_pct)
        reasons = self._heater_setpoint_reasons(
            use_uh, target, unit, fmt, tolerance_pct)
        if target <= 0:
            reasons.append(t("manual.Heater_reason_setpoint_zero",
                             now=fmt % now, unit=unit))
        elif not heater_is_on(now, by_voltage=use_uh):
            reasons.append(t("manual.Heater_reason_off",
                             now=fmt % now, target=fmt % target, unit=unit))
        elif self._off_by_more_than_tolerance(now, target, tolerance_pct):
            reasons.append(t("manual.Heater_reason_off_setpoint",
                             now=fmt % now, target=fmt % target, unit=unit,
                             pct=str(max(0, round(now / target * 100.0)))))
        if not reasons:
            return True

        log.warning("Apply All on off-nominal heater: now=%.3f %s, "
                    "setpoint=%.3f %s — asking for confirmation (%d reason(s))",
                    now, unit, target, unit, len(reasons))
        question = "\n\n".join(reasons + [t("manual.Heater_apply_anyway")])
        reply = QMessageBox.question(
            self, t("msg.Heater_warning"), question,
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        return reply == QMessageBox.Yes

    def _on_its_anode_or_confirmed(self) -> bool:
        """A pentode on the anode of the other system has none beside its
        screen, and no protection of a run stands by here: the whole cathode
        current goes to the screen until somebody looks. Who said yes is not
        asked again of that tube on that anode: "Auto" sends every step."""
        lamp, chosen = self.get_current_lamp(), int(self.anode_group.checkedId())
        if (lamp is None or self.ug2_spin.value() <= 0
                or lamp.only_anode in (None, chosen)
                or self._fed_off_its_anode == (lamp.tube_type, chosen)):
            return True
        log.warning("Manual: %s has its anode on %s, anode %s is chosen",
                    lamp.tube_type, lamp.only_anode, chosen)
        if QMessageBox.question(
                self, t("msg.Other_anode_title"),
                t("manual.Not_on_its_anode", tube=lamp.tube_type,
                  own=lamp.only_anode, chosen=chosen),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return False
        self._fed_off_its_anode = (lamp.tube_type, chosen)
        return True

    def _apply_all(self) -> None:
        # whatever the answer to its question is, nothing goes beside it
        self.forget_what_waits()
        client = self._client_to_write()
        # (under the questions an emergency stop may have been pressed)
        if (not client or not self._on_its_anode_or_confirmed() or not self._heater_ready_or_confirmed(client)
                or not self._can_write_or_warn()):
            return
        # Safe order: the HV off before anything else - the relay of the
        # anode is not switched under it, and a less negative Ug1 would make
        # Ia surge - then An, the heater (active first, then zero inactive to
        # avoid PWM dropout), Ug1, and Ua/Ug2 again.
        # Working points get SET feedforward; zeros, those of the fields as
        # well, and the An selector stay raw (``command_for``).
        cal = self.get_calibration()
        if self.heater_ih_radio.isChecked():
            heater = [(PARAM_IH, encode_ih(cal.command_for(CHANNEL_IH, self.ih_spin.value()))),
                      (PARAM_UH, 0)]
        else:
            heater = [(PARAM_UH, encode_uh(cal.command_for(CHANNEL_UH, self.uh_spin.value()))),
                      (PARAM_IH, 0)]
        self._write_all(client, [
            (PARAM_UG2, 0),
            (PARAM_UA, 0),
            (PARAM_AN, int(self.anode_group.checkedId())),
            *heater,
            (PARAM_UG1, encode_ug1(cal.apply_set(CHANNEL_UG1, self.ug1_spin.value()))),
            (PARAM_UA, int(round(cal.command_for(CHANNEL_UA, self.ua_spin.value())))),
            (PARAM_UG2, int(round(cal.command_for(CHANNEL_UG2, self.ug2_spin.value())))),
        ])

    def _reset_hv(self) -> None:
        """Reset only Ua, Ug1, Ug2 (keep heater running)."""
        self._reset(reset_heater=False)

    def _reset_all(self) -> None:
        """Reset all parameters including heater."""
        self._reset(reset_heater=True)

    def _reset(self, *, reset_heater: bool) -> None:
        """Every output attempted whatever happened to the ones before;
        what was and was not reached goes to the owner of the window.

        Never refused: "another measurement is running, wait" was the answer
        to it with 250 V on the tube. Over a run it is the Stop of that run,
        which would put its next setpoint after these zeros - and of a test that
        only waits for its preheat: it began ten seconds after the button, with
        its 250 V."""
        client = self._get_client_or_warn()
        if not client:
            return
        self.forget_what_waits()
        drives = self.get_hw_busy()
        only_warms = drives == HW_BUSY_PREHEAT and not reset_heater and not self.a_test_follows()
        if drives not in (None, HW_BUSY_RESET) and not only_warms:
            self.on_stop_the_run(reset_heater)
            return
        if only_warms:
            # (it goes on, and takes a wire taken from it for a lost one)
            with client.reads_first():
                outcome = self._zeroed(client, reset_heater)
        else:
            # (the poll of a silent tester holds the wire for seconds)
            with client.goes_first():
                outcome = self._zeroed(client, reset_heater)
        self.on_reset_outcome(outcome)

    def _zeroed(self, client: LM19Serial, reset_heater: bool) -> ResetOutcome:
        try:
            return zero_outputs(client, self.get_app_config().ug1_after_stop,
                                reset_heater=reset_heater, confirm=True)
        except WireTaken:
            # (a thread of Windows takes everything off this moment)
            return nothing_reset(reset_heater)

    def _take_point(self) -> None:
        client = self._get_client_or_warn()
        if not client:
            return
        try:
            with client.reads_first():
                point = everything_read(client, self.get_calibration())
                anode = client.get_param(PARAM_AN)
            error = int(point.pop("er"))
            if error:
                # (its protection has taken everything off: a point of nothing)
                raise ProtectionStands(error)
            self.manual_points.append(point)
            lamp = self.get_current_lamp()
            self._lamps_of_points.append(
                (lamp.tube_type if lamp else "", self.get_lamp_id()))
            self._anodes_of_points.append(anode)
            self._update_points_table()
            self.points_label.setText(t('manual.Points_taken', count=len(self.manual_points)))
        except PORT_ERRORS as exc:
            log.warning("Failed to take manual measurement point: %s", exc)
            QMessageBox.warning(self, t('msg.Error'), t('msg.Failed_to_take_point', error=why_nothing_is_read(exc)))

    def lamps_of_points(self) -> Set[Tuple[str, str]]:
        """The lamps, type and ID, that stood on the Measure tab while the
        points were taken."""
        return {(tube, lamp_id) for tube, lamp_id in self._lamps_of_points if tube}

    def anode_of(self, point: Dict) -> int:
        """The anode of the tester a point of the table was taken on (0: it is
        none of them): a double triode has a tube on each."""
        return next((anode for taken, anode in zip(self.manual_points, self._anodes_of_points)
                     if taken is point), 0)

    def _update_points_table(self) -> None:
        self.points_table.setRowCount(len(self.manual_points))
        for row, point in enumerate(self.manual_points):
            for column, (key, _name, written) in enumerate(_POINT_COLUMNS):
                self.points_table.setItem(row, column, QTableWidgetItem(format(point[key], written)))

    def _add_to_main_plot(self) -> None:
        if not self.manual_points:
            QMessageBox.warning(self, t('msg.Plot'), t('msg.No_points_to_add'))
            return
        self.on_add_to_main_plot(list(self.manual_points))
        QMessageBox.information(self, t('msg.Plot'), t('msg.Added_points', count=len(self.manual_points)))

    def _copy_points_to_clipboard(self) -> None:
        if not self.manual_points:
            return
        lines = ["\t".join(t(name) for _key, name, _written in _POINT_COLUMNS)]
        lines += ["\t".join(format(point[key], written) for key, _name, written in _POINT_COLUMNS)
                  for point in self.manual_points]
        QGuiApplication.clipboard().setText("\n".join(lines))

    def _save(self) -> None:
        """Save what was measured by hand: the S/R/K, and the points taken where
        their box is ticked."""
        include = self.include_points_cb.isChecked()
        points = list(self.manual_points) if include else []
        self.on_save(points)

    def _clear_points(self) -> None:
        self.manual_points = []
        self._lamps_of_points = []
        self._anodes_of_points = []
        self.points_table.setRowCount(0)
        self.points_label.setText(t('manual.Points_taken', count=0))

    def update_live_params(self, data: Dict) -> None:
        """Update live readings and real-time Ia chart."""
        calibration = self.get_calibration()
        self.live_panel.update_values(data, calibration)
        self.chart.add(
            calibration.apply_read(CHANNEL_IA, decode_ia(data["ia"]), ia_range=data["ia_range"]),
            calibration.apply_read(CHANNEL_IG2, decode_ig2(data["ig2"])))
