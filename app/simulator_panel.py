"""Control panel of the built-in simulated instrument.

Four things the panel is for, in the order they matter:

* **what is in the socket** — a tube of any catalogued type, as a specimen
  with its own identity and its own wear, or the resistor the calibration
  wizard is built around;
* **what the instrument is doing** — commanded, physically present and
  reported side by side, plus the last exchanges on the wire, because a
  protocol problem is unreadable without them;
* **where its limits are** — so a protection trip takes one click instead
  of a hunt for a tube that will exceed forty milliamps;
* **what it gets wrong** — a silent port, a bad checksum, a heater that has
  gone, a short circuit in the tube, an outlier, a protection flag. The
  application has a great deal of machinery for a bad day, and this is how
  that machinery is walked.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtGui import QHideEvent, QShowEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.tube_picker import TubeSelectorCombo, record_key
from app.ui_theme import app_font
from app.widget_factory import make_double_spinbox, make_int_spinbox
from i18n_setup import t
from lm19.calibration import (
    CAL_RESISTOR_ONE_FOR_ALL_OHM,
    CAL_RESISTOR_ONE_FOR_ALL_W,
    CHANNEL_UNITS,
    coefficient_bounds,
)
from lm19.constants import SIMULATED_PORT
from lm19.protocol import ERR_FLAGS
from lm19.simulator.device import (
    MEASURED_CHANNELS,
    READ_ERROR_SLOTS,
    DeviceLimits,
    DeviceState,
    ReadError,
)
from lm19.simulator.faults import (
    COMM_FAULT_CRC,
    COMM_FAULT_LOST_COMMAND,
    COMM_FAULT_NONE,
    COMM_FAULT_PORT_ERROR,
    COMM_FAULT_SILENCE,
    COMM_FAULT_TRUNCATE,
    DEFAULT_OUTLIER_FACTOR,
    HEATER_HEALTHY,
    UNTIL_CLEARED,
    FaultInjection,
)
from lm19.simulator.session import SimulatorSession, session as default_session
from lm19.simulator.tube import SPECIMEN_NOMINAL, SpecimenSpec
from lm19.label_formats import NO_VALUE

# ── module local constants ──

# What the socket is told to hold. Contract vocabulary of this panel.
OCCUPANT_EMPTY = "empty"
OCCUPANT_TUBE = "tube"
OCCUPANT_RESISTOR = "resistor"
OCCUPANT_KINDS = (OCCUPANT_EMPTY, OCCUPANT_TUBE, OCCUPANT_RESISTOR)
OCCUPANT_LABEL_KEYS = {
    OCCUPANT_EMPTY: "sim.Occupant_empty",
    OCCUPANT_TUBE: "sim.Occupant_tube",
    OCCUPANT_RESISTOR: "sim.Occupant_resistor",
}

# Communication faults in the order they are offered.
COMM_FAULT_ORDER = (COMM_FAULT_NONE, COMM_FAULT_SILENCE, COMM_FAULT_TRUNCATE,
                    COMM_FAULT_CRC, COMM_FAULT_LOST_COMMAND, COMM_FAULT_PORT_ERROR)
COMM_FAULT_LABEL_KEYS = {
    COMM_FAULT_NONE: "sim.Fault_none",
    COMM_FAULT_SILENCE: "sim.Fault_silence",
    COMM_FAULT_TRUNCATE: "sim.Fault_truncate",
    COMM_FAULT_CRC: "sim.Fault_crc",
    COMM_FAULT_PORT_ERROR: "sim.Fault_port_error",
    COMM_FAULT_LOST_COMMAND: "sim.Fault_lost_command",
}

# Simulated time runs this much faster for the instrument's own dynamics
# when instant settle is on, so the hardware is at its setpoint as soon as
# it is commanded. It does not shorten the waits the application performs —
# those are what ``lm19/simulator/timebase.py`` is for.
INSTANT_SETTLE_SCALE = 0.01
TIME_SCALE_MIN = 0.1
TIME_SCALE_MAX = 50.0
TIME_SCALE_STEP = 0.5

# Specimen spread. A population of tubes differs by a few per cent, which is
# what a pair or a quad is selected out of.
GM_SCALE_MIN = 0.30
GM_SCALE_MAX = 1.50
GM_SCALE_STEP = 0.01
WEAR_STEP = 0.05
ANODE_BALANCE_MIN = 0.50
ANODE_BALANCE_MAX = 1.50

# Resistor for the current pages, with the wizard's own window as the range.
RESISTOR_OHM_MIN = 500.0
RESISTOR_OHM_MAX = 100_000.0
RESISTOR_OHM_STEP = 100.0
RESISTOR_W_MIN = 1.0
RESISTOR_W_MAX = 300.0
RESISTOR_W_STEP = 5.0

# Trip levels. Wide enough to be set below any tube's working point, which
# is the point of being able to set them at all.
LIMIT_CURRENT_MIN = 0.1
LIMIT_CURRENT_MAX = 500.0
LIMIT_CURRENT_STEP = 1.0
LIMIT_IH_MIN = 0.1
LIMIT_IH_MAX = 5.0
LIMIT_IH_STEP = 0.1

# Faults.
# A grid that touches the cathode stands at its voltage.
GRID_SHORTED_V = 0.0
HEATER_SAG_STEP = 0.05
OUTLIER_PERIOD_MAX = 100
OUTLIER_FACTOR_MIN = 1.1
OUTLIER_FACTOR_MAX = 20.0
OUTLIER_FACTOR_STEP = 0.5
COMM_BUDGET_MAX = 100

# How often the state view catches up with the instrument. Fast enough to
# watch a sweep walk, slow enough to cost nothing.
STATE_REFRESH_MS = 300
WIRE_LOG_MIN_HEIGHT_PX = 160

_COL_SETPOINT = 0
_COL_TRUE = 1
_COL_REPORTED = 2
_COL_UNIT = 3
_STATE_COLUMNS = 4

_GAIN_COLUMN = 0
_OFFSET_COLUMN = 1

_DECIMALS_COEFF = 4
_DECIMALS_OFFSET = 3
_DECIMALS_VALUE = 2


class SimulatorPanel(QDialog):
    """Dialog that drives one :class:`SimulatorSession`.

    Not modal on purpose: a tube is changed while a scan is running, which
    is exactly the case worth being able to reproduce.
    """

    def __init__(self, parent: Optional[QWidget] = None,
                 sim_session: Optional[SimulatorSession] = None) -> None:
        super().__init__(parent)
        self._session = sim_session or default_session
        self.setWindowTitle(t("sim.Title"))
        self.setFont(app_font())
        self.setModal(False)

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_socket_tab(), t("sim.Tab_socket"))
        self.tabs.addTab(self._build_device_tab(), t("sim.Tab_device"))
        self.tabs.addTab(self._build_faults_tab(), t("sim.Tab_faults"))
        self.tabs.addTab(self._build_state_tab(), t("sim.Tab_state"))
        layout.addWidget(self.tabs)

        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._timer = QTimer(self)
        self._timer.setInterval(STATE_REFRESH_MS)
        self._timer.timeout.connect(self._refresh_state)

        self._loading = True
        self._load_from_session()
        self._loading = False

    # ── socket ───────────────────────────────────────────────────────────

    def _build_socket_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        self.occupant_combo = QComboBox()
        self.occupant_combo.setToolTip(t("tip.Sim_occupant"))
        for kind in OCCUPANT_KINDS:
            self.occupant_combo.addItem(t(OCCUPANT_LABEL_KEYS[kind]), kind)
        self.occupant_combo.currentIndexChanged.connect(self._on_occupant_kind)
        kind_row = QFormLayout()
        kind_row.addRow(t("sim.Occupant"), self.occupant_combo)
        layout.addLayout(kind_row)

        layout.addWidget(self._build_tube_group())
        layout.addWidget(self._build_resistor_group())

        self.insert_btn = QPushButton(t("sim.Insert"))
        self.insert_btn.setToolTip(t("tip.Sim_insert"))
        self.insert_btn.clicked.connect(self._on_insert)

        self.noise_checkbox = QCheckBox(t("sim.Noise"))
        self.noise_checkbox.setToolTip(t("tip.Sim_noise"))
        self.noise_checkbox.toggled.connect(self._session.set_noise)

        self.ideal_checkbox = QCheckBox(t("sim.Ideal"))
        self.ideal_checkbox.setToolTip(t("tip.Sim_ideal"))
        self.ideal_checkbox.toggled.connect(self._session.set_ideal)

        row = QHBoxLayout()
        row.addWidget(self.insert_btn)
        row.addWidget(self.noise_checkbox)
        row.addWidget(self.ideal_checkbox)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        return page

    def _build_tube_group(self) -> QGroupBox:
        self.tube_group = QGroupBox(t("sim.Tube"))
        form = QFormLayout(self.tube_group)

        # the tube reference as the list, the rows with a model: the socket
        # takes the tube itself, for its card tells how it is heated
        self.tube_combo = TubeSelectorCombo(value_of=record_key, only_choosable=True)
        self.tube_combo.setToolTip(t("tip.Sim_tube"))
        for tube_type in self._session.available_types():
            self.tube_combo.addItem(tube_type, tube_type)
        self.tube_combo.currentIndexChanged.connect(self._refresh_models)

        self.model_combo = QComboBox()
        self.model_combo.setToolTip(t("tip.Sim_model"))

        self.preset_combo = QComboBox()
        self.preset_combo.setToolTip(t("tip.Sim_preset"))
        for spec in self._session.available_specimens():
            self.preset_combo.addItem(spec.specimen_id, spec)
        self.preset_combo.currentIndexChanged.connect(self._on_preset)

        self.lamp_id_edit = QLineEdit()
        self.lamp_id_edit.setToolTip(t("tip.Sim_lamp_id"))

        self.gm_spin = make_double_spinbox(
            min_val=GM_SCALE_MIN, max_val=GM_SCALE_MAX, value=1.0,
            step=GM_SCALE_STEP, decimals=_DECIMALS_VALUE,
            tooltip_key="tip.Sim_gm_scale")
        self.wear_spin = make_double_spinbox(
            min_val=0.0, max_val=1.0, value=0.0,
            step=WEAR_STEP, decimals=_DECIMALS_VALUE,
            tooltip_key="tip.Sim_wear")
        self.anode_balance_spin = make_double_spinbox(
            min_val=ANODE_BALANCE_MIN, max_val=ANODE_BALANCE_MAX, value=1.0,
            step=GM_SCALE_STEP, decimals=_DECIMALS_VALUE,
            tooltip_key="tip.Sim_anode_balance")

        form.addRow(t("sim.Tube_type"), self.tube_combo)
        form.addRow(t("sim.Model"), self.model_combo)
        form.addRow(t("sim.Preset"), self.preset_combo)
        form.addRow(t("sim.Lamp_id"), self.lamp_id_edit)
        form.addRow(t("sim.Gm_scale"), self.gm_spin)
        form.addRow(t("sim.Wear"), self.wear_spin)
        form.addRow(t("sim.Anode_balance"), self.anode_balance_spin)
        form.addRow("", QLabel(t("sim.Specimen_hint")))
        return self.tube_group

    def _build_resistor_group(self) -> QGroupBox:
        self.resistor_group = QGroupBox(t("sim.Resistor"))
        form = QFormLayout(self.resistor_group)

        # The wizard's own "one resistor for all three channels" window is
        # the sensible default: it is the value a user following the
        # instructions would have on the bench.
        default_ohm = sum(CAL_RESISTOR_ONE_FOR_ALL_OHM) / 2.0
        self.resistor_ohm_spin = make_double_spinbox(
            min_val=RESISTOR_OHM_MIN, max_val=RESISTOR_OHM_MAX,
            value=default_ohm, step=RESISTOR_OHM_STEP, decimals=0,
            tooltip_key="tip.Sim_resistor_ohm")
        self.resistor_w_spin = make_double_spinbox(
            min_val=RESISTOR_W_MIN, max_val=RESISTOR_W_MAX,
            value=CAL_RESISTOR_ONE_FOR_ALL_W, step=RESISTOR_W_STEP,
            decimals=0, tooltip_key="tip.Sim_resistor_w")
        self.resistor_drift_checkbox = QCheckBox(t("sim.Resistor_drift"))
        self.resistor_drift_checkbox.setToolTip(t("tip.Sim_resistor_drift"))

        form.addRow(t("sim.Resistor_ohm"), self.resistor_ohm_spin)
        form.addRow(t("sim.Resistor_w"), self.resistor_w_spin)
        form.addRow("", self.resistor_drift_checkbox)
        form.addRow("", QLabel(t("sim.Resistor_hint")))
        return self.resistor_group

    # ── device ───────────────────────────────────────────────────────────

    def _build_device_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self._build_timing_group())
        layout.addWidget(self._build_limits_group())

        self.knob_btn = QPushButton(t("sim.Knob"))
        self.knob_btn.setToolTip(t("tip.Sim_knob"))
        self.knob_btn.clicked.connect(self._on_knob)
        self.restart_btn = QPushButton(t("sim.Restart"))
        self.restart_btn.setToolTip(t("tip.Sim_restart"))
        self.restart_btn.clicked.connect(self._on_restart)
        row = QHBoxLayout()
        row.addWidget(self.knob_btn)
        row.addWidget(self.restart_btn)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        return page

    def _build_timing_group(self) -> QGroupBox:
        box = QGroupBox(t("sim.Timing"))
        form = QFormLayout(box)

        self.instant_checkbox = QCheckBox(t("sim.Instant_settle"))
        self.instant_checkbox.setToolTip(t("tip.Sim_instant"))
        self.instant_checkbox.toggled.connect(self._on_timing_changed)

        self.virtual_clock_checkbox = QCheckBox(t("sim.Virtual_clock"))
        self.virtual_clock_checkbox.setToolTip(t("tip.Sim_virtual_clock"))
        self.virtual_clock_checkbox.toggled.connect(self._on_timing_changed)

        self.time_scale_spin = make_double_spinbox(
            min_val=TIME_SCALE_MIN, max_val=TIME_SCALE_MAX, value=1.0,
            step=TIME_SCALE_STEP, decimals=1,
            tooltip_key="tip.Sim_time_scale",
            on_change=self._on_timing_changed)

        form.addRow("", self.instant_checkbox)
        form.addRow("", self.virtual_clock_checkbox)
        form.addRow(t("sim.Time_scale"), self.time_scale_spin)
        form.addRow("", QLabel(t("sim.Timing_hint")))
        return box

    def _build_limits_group(self) -> QGroupBox:
        box = QGroupBox(t("sim.Limits"))
        form = QFormLayout(box)
        configured = self._session.limits

        self.ia_max_spin = make_double_spinbox(
            min_val=LIMIT_CURRENT_MIN, max_val=LIMIT_CURRENT_MAX,
            value=configured.ia_max_ma, step=LIMIT_CURRENT_STEP,
            decimals=1, tooltip_key="tip.Sim_ia_max",
            on_change=self._on_limits_changed)
        self.ig2_max_spin = make_double_spinbox(
            min_val=LIMIT_CURRENT_MIN, max_val=LIMIT_CURRENT_MAX,
            value=configured.ig2_max_ma, step=LIMIT_CURRENT_STEP,
            decimals=1, tooltip_key="tip.Sim_ig2_max",
            on_change=self._on_limits_changed)
        self.ih_max_spin = make_double_spinbox(
            min_val=LIMIT_IH_MIN, max_val=LIMIT_IH_MAX,
            value=configured.ih_max_a, step=LIMIT_IH_STEP,
            decimals=2, tooltip_key="tip.Sim_ih_max",
            on_change=self._on_limits_changed)

        self.limits_reset_btn = QPushButton(t("sim.Limits_reset"))
        self.limits_reset_btn.setToolTip(t("tip.Sim_limits_reset"))
        self.limits_reset_btn.clicked.connect(self._on_limits_reset)

        form.addRow(t("sim.Ia_max"), self.ia_max_spin)
        form.addRow(t("sim.Ig2_max"), self.ig2_max_spin)
        form.addRow(t("sim.Ih_max"), self.ih_max_spin)
        form.addRow("", self.limits_reset_btn)
        form.addRow("", QLabel(t("sim.Limits_hint")))
        return box

    # ── faults ───────────────────────────────────────────────────────────

    def _build_faults_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self._build_comm_group())
        layout.addWidget(self._build_reading_faults_group())
        layout.addWidget(self._build_error_register_group())
        layout.addWidget(self._build_read_error_group())
        layout.addStretch(1)
        return page

    def _build_comm_group(self) -> QGroupBox:
        box = QGroupBox(t("sim.Comm_fault"))
        form = QFormLayout(box)

        self.comm_fault_combo = QComboBox()
        self.comm_fault_combo.setToolTip(t("tip.Sim_comm_fault"))
        for fault in COMM_FAULT_ORDER:
            self.comm_fault_combo.addItem(t(COMM_FAULT_LABEL_KEYS[fault]), fault)
        self.comm_fault_combo.currentIndexChanged.connect(self._on_faults_changed)

        self.comm_budget_spin = make_int_spinbox(
            min_val=UNTIL_CLEARED, max_val=COMM_BUDGET_MAX,
            value=1, tooltip_key="tip.Sim_comm_budget",
            on_change=self._on_faults_changed)

        form.addRow(t("sim.Comm_fault_kind"), self.comm_fault_combo)
        form.addRow(t("sim.Comm_budget"), self.comm_budget_spin)
        form.addRow("", QLabel(t("sim.Comm_hint")))
        return box

    def _build_reading_faults_group(self) -> QGroupBox:
        box = QGroupBox(t("sim.Reading_faults"))
        form = QFormLayout(box)

        self.heater_sag_spin = make_double_spinbox(
            min_val=0.0, max_val=HEATER_HEALTHY, value=HEATER_HEALTHY,
            step=HEATER_SAG_STEP, decimals=_DECIMALS_VALUE,
            tooltip_key="tip.Sim_heater_sag",
            on_change=self._on_faults_changed)
        self.outlier_period_spin = make_int_spinbox(
            min_val=0, max_val=OUTLIER_PERIOD_MAX, value=0,
            tooltip_key="tip.Sim_outlier_period",
            on_change=self._on_faults_changed)
        self.outlier_factor_spin = make_double_spinbox(
            min_val=OUTLIER_FACTOR_MIN, max_val=OUTLIER_FACTOR_MAX,
            value=DEFAULT_OUTLIER_FACTOR, step=OUTLIER_FACTOR_STEP,
            decimals=1, tooltip_key="tip.Sim_outlier_factor",
            on_change=self._on_faults_changed)

        self.heater_open_checkbox = self._fault_checkbox(
            "sim.Heater_open", "tip.Sim_heater_open")
        self.anode_short_checkbox = self._fault_checkbox(
            "sim.Anode_short", "tip.Sim_anode_short")
        self.grid_short_checkbox = self._fault_checkbox(
            "sim.Grid_short", "tip.Sim_grid_short")

        form.addRow(t("sim.Heater_sag"), self.heater_sag_spin)
        form.addRow("", self.heater_open_checkbox)
        form.addRow("", self.anode_short_checkbox)
        form.addRow("", self.grid_short_checkbox)
        form.addRow(t("sim.Outlier_period"), self.outlier_period_spin)
        form.addRow(t("sim.Outlier_factor"), self.outlier_factor_spin)
        form.addRow("", QLabel(t("sim.Heater_hint")))
        return box

    def _fault_checkbox(self, text_key: str, tooltip_key: str) -> QCheckBox:
        box = QCheckBox(t(text_key))
        box.setToolTip(t(tooltip_key))
        box.toggled.connect(self._on_faults_changed)
        return box

    def _build_error_register_group(self) -> QGroupBox:
        box = QGroupBox(t("sim.Error_register"))
        row = QHBoxLayout(box)
        self.error_buttons: Dict[int, QPushButton] = {}
        # One button per flag, from the protocol's own table: a register
        # listed by hand here would miss a flag added there.
        for mask, _abbr, key in ERR_FLAGS:
            button = QPushButton(t(key))
            button.setToolTip(t("tip.Sim_raise_error"))
            button.clicked.connect(
                lambda _checked=False, flag=mask: self._on_raise_error(flag))
            self.error_buttons[mask] = button
            row.addWidget(button)
        row.addStretch(1)
        return box

    def _build_read_error_group(self) -> QGroupBox:
        box = QGroupBox(t("sim.Read_error"))
        layout = QVBoxLayout(box)
        layout.addWidget(QLabel(t("sim.Read_error_hint")))

        self.error_table = QTableWidget(len(READ_ERROR_SLOTS), 2, self)
        self.error_table.setHorizontalHeaderLabels([t("sim.Gain"),
                                                    t("sim.Offset")])
        self.error_table.setVerticalHeaderLabels(list(READ_ERROR_SLOTS))
        self._gain_spins: Dict[str, QDoubleSpinBox] = {}
        self._offset_spins: Dict[str, QDoubleSpinBox] = {}

        for row, slot in enumerate(READ_ERROR_SLOTS):
            (gain_lo, gain_hi), (off_lo, off_hi) = coefficient_bounds(slot)
            gain = make_double_spinbox(
                min_val=gain_lo, max_val=gain_hi, value=1.0,
                step=0.01, decimals=_DECIMALS_COEFF,
                tooltip_key="tip.Sim_gain", on_change=self._on_error_changed)
            offset = make_double_spinbox(
                min_val=off_lo, max_val=off_hi, value=0.0,
                step=0.1, decimals=_DECIMALS_OFFSET,
                suffix=f" {CHANNEL_UNITS.get(slot, '')}",
                tooltip_key="tip.Sim_offset", on_change=self._on_error_changed)
            self._gain_spins[slot] = gain
            self._offset_spins[slot] = offset
            self.error_table.setCellWidget(row, _GAIN_COLUMN, gain)
            self.error_table.setCellWidget(row, _OFFSET_COLUMN, offset)

        self.error_table.resizeColumnsToContents()
        self.error_table.resizeRowsToContents()
        layout.addWidget(self.error_table)
        return box

    # ── state ────────────────────────────────────────────────────────────

    def _build_state_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        # Rows come from the device's own channel list, so a channel added
        # there appears here without an edit.
        self.state_table = QTableWidget(len(MEASURED_CHANNELS),
                                        _STATE_COLUMNS, self)
        self.state_table.setHorizontalHeaderLabels([
            t("sim.Col_setpoint"), t("sim.Col_true"),
            t("sim.Col_reported"), t("sim.Col_unit")])
        self.state_table.setVerticalHeaderLabels(list(MEASURED_CHANNELS))
        self.state_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers)
        for row in range(len(MEASURED_CHANNELS)):
            for column in range(_STATE_COLUMNS):
                self.state_table.setItem(row, column, QTableWidgetItem(""))
        self.state_table.resizeColumnsToContents()
        layout.addWidget(QLabel(t("sim.State_hint")))
        layout.addWidget(self.state_table)

        self.state_summary_label = QLabel("")
        layout.addWidget(self.state_summary_label)

        self.wire_log_view = QPlainTextEdit()
        self.wire_log_view.setReadOnly(True)
        self.wire_log_view.setMinimumHeight(WIRE_LOG_MIN_HEIGHT_PX)
        layout.addWidget(QLabel(t("sim.Wire_log")))
        layout.addWidget(self.wire_log_view)

        self.wire_clear_btn = QPushButton(t("sim.Wire_clear"))
        self.wire_clear_btn.setToolTip(t("tip.Sim_wire_clear"))
        self.wire_clear_btn.clicked.connect(self._on_wire_clear)
        row = QHBoxLayout()
        row.addWidget(self.wire_clear_btn)
        row.addStretch(1)
        layout.addLayout(row)
        return page

    # ── lifecycle ────────────────────────────────────────────────────────

    def showEvent(self, event: QShowEvent) -> None:          # noqa: N802 (Qt override)
        super().showEvent(event)
        self._refresh_state()
        self._timer.start()

    def hideEvent(self, event: QHideEvent) -> None:          # noqa: N802 (Qt override)
        self._timer.stop()
        super().hideEvent(event)

    # ── state transfer ───────────────────────────────────────────────────

    def _load_from_session(self) -> None:
        tube_type = self._session.tube_type
        if tube_type:
            if self.tube_combo.findData(tube_type) < 0:
                # put in by a script under the name of a reference set
                self.tube_combo.addItem(tube_type, tube_type)
            self.tube_combo.setCurrentIndex(self.tube_combo.findData(tube_type))
        self._refresh_models()
        model_index = self.model_combo.findData(self._session.model_type)
        self.model_combo.setCurrentIndex(max(model_index, 0))

        specimen = self._session.specimen
        self.lamp_id_edit.setText(specimen.specimen_id)
        self.gm_spin.setValue(specimen.gm_scale)
        self.wear_spin.setValue(specimen.emission_wear)
        self.anode_balance_spin.setValue(specimen.anode_balance)

        resistor = self._session.resistor
        if resistor is not None:
            self.resistor_ohm_spin.setValue(resistor.ohms)
            self.resistor_w_spin.setValue(resistor.watts)
            self.resistor_drift_checkbox.setChecked(resistor.drift_per_w != 0.0)
            kind = OCCUPANT_RESISTOR
        else:
            kind = OCCUPANT_TUBE if tube_type else OCCUPANT_EMPTY
        self.occupant_combo.setCurrentIndex(
            max(self.occupant_combo.findData(kind), 0))
        self._on_occupant_kind()

        self.noise_checkbox.setChecked(self._session.noise)
        self.ideal_checkbox.setChecked(self._session.ideal)
        self.instant_checkbox.setChecked(self._session.settle_scale < 1.0)
        self.virtual_clock_checkbox.setChecked(self._session.virtual_clock)
        self.time_scale_spin.setValue(self._session.time_scale)

        faults = self._session.faults
        self._show_the_comm_fault()
        self.comm_budget_spin.setValue(faults.comm_remaining)
        self.heater_sag_spin.setValue(faults.heater_sag)
        self.heater_open_checkbox.setChecked(faults.heater_open)
        self.anode_short_checkbox.setChecked(faults.anode_shorted)
        self.grid_short_checkbox.setChecked(faults.grid_held_at_v is not None)
        self.outlier_period_spin.setValue(faults.ia_outlier_period)
        self.outlier_factor_spin.setValue(faults.ia_outlier_factor)

        error = self._session.read_error
        for slot in READ_ERROR_SLOTS:
            self._gain_spins[slot].setValue(error.gain.get(slot, 1.0))
            self._offset_spins[slot].setValue(error.offset.get(slot, 0.0))
        self._refresh_status()

    def _show_the_comm_fault(self) -> None:
        """The fault in force: one that has spent its exchanges is none."""
        index = max(self.comm_fault_combo.findData(self._session.faults.comm_fault), 0)
        if index != self.comm_fault_combo.currentIndex():
            with QSignalBlocker(self.comm_fault_combo):
                self.comm_fault_combo.setCurrentIndex(index)

    def _refresh_status(self) -> None:
        # (another clock is another instrument: ticked under a program that was
        # connected, it left the window beside a tester nobody spoke with)
        self.virtual_clock_checkbox.setEnabled(not self._session.port_is_open)
        if self._session.device is None:
            self.status_label.setText(t("sim.Status_idle", port=SIMULATED_PORT))
            return
        label = self._session.socket_label
        if not label:
            self.status_label.setText(t("sim.Status_empty"))
            return
        self.status_label.setText(t("sim.Status_running", socket=label))

    def _refresh_state(self) -> None:
        self._refresh_status()
        self._show_the_comm_fault()
        device = self._session.device
        self.knob_btn.setEnabled(device is not None and device.waits_for_the_knob)
        state = self._session.state()
        if state is None:
            self.state_summary_label.setText(t("sim.Status_idle",
                                               port=SIMULATED_PORT))
            return
        self._fill_state_table(state)
        self.state_summary_label.setText(t(
            "sim.State_summary",
            range=state.ia_range,
            err=state.err,
            time=f"{state.time_s:.1f}",
            exchanges=self._session.exchanges))
        log_text = "\n".join(self._session.wire_log())
        if log_text != self.wire_log_view.toPlainText():
            self.wire_log_view.setPlainText(log_text)
            bar = self.wire_log_view.verticalScrollBar()
            bar.setValue(bar.maximum())

    def _fill_state_table(self, state: DeviceState) -> None:
        for row, channel in enumerate(MEASURED_CHANNELS):
            values = (state.setpoint.get(channel), state.true.get(channel),
                      state.reported.get(channel))
            for column, value in zip((_COL_SETPOINT, _COL_TRUE,
                                      _COL_REPORTED), values):
                text = NO_VALUE if value is None else f"{value:.2f}"
                self.state_table.item(row, column).setText(text)
            self.state_table.item(row, _COL_UNIT).setText(
                CHANNEL_UNITS.get(channel.lower(), ""))

    # ── slots ────────────────────────────────────────────────────────────

    def _on_occupant_kind(self, *_args: object) -> None:
        kind = self.occupant_combo.currentData()
        self.tube_group.setEnabled(kind == OCCUPANT_TUBE)
        self.resistor_group.setEnabled(kind == OCCUPANT_RESISTOR)

    def _on_preset(self, *_args: object) -> None:
        """A preset loads its values into the fields; the fields are inserted.

        Loading rather than selecting, so a specimen of one's own is made by
        taking the nearest preset and editing it.
        """
        spec = self.preset_combo.currentData()
        if spec is None:
            return
        self.lamp_id_edit.setText(spec.specimen_id)
        self.gm_spin.setValue(spec.gm_scale)
        self.wear_spin.setValue(spec.emission_wear)
        self.anode_balance_spin.setValue(spec.anode_balance)

    def _on_insert(self) -> None:
        kind = self.occupant_combo.currentData()
        if kind == OCCUPANT_EMPTY:
            self._session.empty_socket()
        elif kind == OCCUPANT_RESISTOR:
            from lm19.simulator import constants as sim

            drift = (sim.RESISTOR_DRIFT_PER_W
                     if self.resistor_drift_checkbox.isChecked() else 0.0)
            self._session.insert_resistor(self.resistor_ohm_spin.value(),
                                          self.resistor_w_spin.value(),
                                          drift_per_w=drift)
        else:
            self._session.insert(self.tube_combo.currentData(),
                                 self._specimen_from_fields(),
                                 self.model_combo.currentData())
        self._refresh_state()

    def _specimen_from_fields(self) -> SpecimenSpec:
        identity = self.lamp_id_edit.text().strip() or SPECIMEN_NOMINAL
        return SpecimenSpec(identity,
                            gm_scale=self.gm_spin.value(),
                            emission_wear=self.wear_spin.value(),
                            anode_balance=self.anode_balance_spin.value())

    def _refresh_models(self, *_args: object) -> None:
        """Offer only the models this type has published parameters for."""
        tube_type = self.tube_combo.currentData()
        previous = self.model_combo.currentData()
        self.model_combo.clear()
        self.model_combo.addItem(t("sim.Model_auto"), None)
        if tube_type:
            for model_type in self._session.models_for(tube_type):
                self.model_combo.addItem(model_type, model_type)
        index = self.model_combo.findData(previous)
        self.model_combo.setCurrentIndex(max(index, 0))

    def _on_timing_changed(self, *_args: object) -> None:
        """At once, but for the clock: that changes with the next connection."""
        if self._loading:
            return
        settle = (INSTANT_SETTLE_SCALE if self.instant_checkbox.isChecked()
                  else 1.0)
        self._session.configure(
            settle_scale=settle,
            time_scale=self.time_scale_spin.value(),
            virtual_clock=self.virtual_clock_checkbox.isChecked())
        self._refresh_status()

    def _on_limits_changed(self, *_args: object) -> None:
        if self._loading:
            return
        self._session.set_limits(DeviceLimits(
            ia_max_ma=self.ia_max_spin.value(),
            ig2_max_ma=self.ig2_max_spin.value(),
            ih_max_a=self.ih_max_spin.value()))

    def _on_limits_reset(self) -> None:
        """Back to the levels the instrument trips at."""
        self._session.set_limits(None)
        configured = self._session.limits
        self._loading = True
        self.ia_max_spin.setValue(configured.ia_max_ma)
        self.ig2_max_spin.setValue(configured.ig2_max_ma)
        self.ih_max_spin.setValue(configured.ih_max_a)
        self._loading = False

    def _on_faults_changed(self, *_args: object) -> None:
        if self._loading:
            return
        self._session.set_faults(FaultInjection(
            comm_fault=self.comm_fault_combo.currentData(),
            comm_remaining=self.comm_budget_spin.value(),
            heater_sag=self.heater_sag_spin.value(),
            heater_open=self.heater_open_checkbox.isChecked(),
            anode_shorted=self.anode_short_checkbox.isChecked(),
            grid_held_at_v=(GRID_SHORTED_V if self.grid_short_checkbox.isChecked()
                            else None),
            ia_outlier_period=self.outlier_period_spin.value(),
            ia_outlier_factor=self.outlier_factor_spin.value()))

    def _on_error_changed(self, *_args: object) -> None:
        if self._loading:
            return
        gain = {slot: self._gain_spins[slot].value()
                for slot in READ_ERROR_SLOTS}
        offset = {slot: self._offset_spins[slot].value()
                  for slot in READ_ERROR_SLOTS}
        self._session.set_read_error(ReadError(gain=gain, offset=offset))

    def _on_raise_error(self, flag: int) -> None:
        self._session.raise_error(flag)
        self._refresh_state()

    def _on_knob(self) -> None:
        self._session.turn_the_knob()
        self._refresh_state()

    def _on_restart(self) -> None:
        self._session.restart_device()
        self._refresh_state()

    def _on_wire_clear(self) -> None:
        self._session.clear_wire_log()
        self.wire_log_view.clear()

    # ── for tests ────────────────────────────────────────────────────────

    def state_rows(self) -> List[str]:
        """Channel names the state view shows, in order."""
        return [self.state_table.verticalHeaderItem(row).text()
                for row in range(self.state_table.rowCount())]
