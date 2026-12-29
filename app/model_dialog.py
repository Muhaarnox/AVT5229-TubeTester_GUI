"""ModelDialog — add a model curve to the plot.

Supports two modes:
  - Reference: load a model from tube_params.json by name
  - Fit: fit a model to the current measured data

Grid settings control the Ua/Ug1/Ug2 ranges for the generated scan.
Grid source: "From data" derives ranges from series points,
"From scan settings" uses current scan panel values.
Spinboxes are always editable for manual correction.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QBrush, QKeyEvent
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.model_words import fit_error_text, fit_warning_lines
from app.ui_theme import (
    COLOR_GREEN, COLOR_ORANGE, COLOR_RED, MARGIN, MODEL_COMPARE_BEST_BG,
    text_color_style,
)
from app.tube_picker import TubeSelectorCombo, record_model
from app.widget_factory import NumberField, make_double_spinbox
from app.workers import BaseWorker
from i18n_setup import t
from lm19.constants import (
    DEFAULT_UG2_V,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    QUALITY_FAIR,
    QUALITY_GOOD,
    QUALITY_POOR,
    QUALITY_UNKNOWN,
)
from lm19.analysis import grid_level_step, grid_levels
from lm19.label_formats import NO_VALUE, warned
from lm19.model_compare import (
    FIT_FAILED,
    FIT_NOT_FOR_THE_TUBE,
    FIT_OK,
    FIT_WARNED,
    CompareRow,
)
from lm19.plotting.grids import screen_levels
from lm19.quality import detect_dead_data, clean_dead_points
from lm19.tube_model_base import (
    MODEL_REGISTRY,
    TubeModelProtocol,
    list_all_tubes,
)
from lm19.tube_params import lookup_tube
from lm19.tube_sim import ScanGrid
import lm19.dempwolf  # noqa: F401 — register Dempwolf in MODEL_REGISTRY
import lm19.reefman   # noqa: F401 — register Reefman (Derk/DerkE) in MODEL_REGISTRY

if TYPE_CHECKING:
    from lm19.quality import DeadDataReport
    from lm19.tube_model_base import ModelFitResult, ModelRegistryEntry

log = logging.getLogger(__name__)

# A stepped range of volts: from, to, the step.
Span = Tuple[float, float, float]
_GRID_FROM_DATA = "data"
_GRID_FROM_SCAN = "scan"
# The screen step of a grid that has no second level to take one from.
_LONE_SCREEN_STEP_V = 50.0
# The ranges offered where the settings of the scan name none.
_UA_SPAN_V: Span = (0, 300, 10)
_UG1_SPAN_V: Span = (-20, 0, 2)
_UG2_SPAN_V: Span = (DEFAULT_UG2_V, DEFAULT_UG2_V, _LONE_SCREEN_STEP_V)

# Fit-quality verdict → label color (matches lm19.tube_model_base thresholds)
_QUALITY_COLORS = {
    QUALITY_GOOD: COLOR_GREEN,
    QUALITY_FAIR: COLOR_ORANGE,
    QUALITY_POOR: COLOR_RED,
    QUALITY_UNKNOWN: COLOR_ORANGE,
}

# How the fit of a model ended, in the words of the comparison table.
_OUTCOME_KEYS = {
    FIT_OK: "model.outcome_ok",
    FIT_WARNED: "model.outcome_warned",
    FIT_FAILED: "model.outcome_failed",
    FIT_NOT_FOR_THE_TUBE: "model.outcome_not_for_the_tube",
}


def _wrong_with(row: CompareRow) -> List[str]:
    """What the comparison has to say of a model besides its figures: what is
    wrong with its fit, or why there is none."""
    if row.failure is not None:
        return [warned(fit_error_text(row.failure))]
    return fit_warning_lines(row.fit_result.warnings) if row.fitted else []


def _outcome(row: CompareRow) -> str:
    outcome = t(_OUTCOME_KEYS[row.status])
    return warned(outcome) if _wrong_with(row) else outcome


@dataclass(frozen=True)
class _Column:
    """A column of the table of the comparison: its heading (the key of a text)
    and what it says of a model. ``figure`` — the figure of ``CompareRow`` it
    shows, the least of which is the best; ``of_the_screen`` — there is none for
    a tube measured without screen levels."""

    heading_key: str
    text: Callable[[CompareRow], str]
    figure: str = ""
    of_the_screen: bool = False

    @classmethod
    def of_a_figure(cls, figure: str, heading_key: str, of_the_screen: bool = False) -> _Column:
        def text(row: CompareRow) -> str:
            value = getattr(row, figure)
            return NO_VALUE if value is None else f"{value:.2f}"

        return cls(heading_key, text, figure, of_the_screen)

    def best_of(self, rows: Sequence[CompareRow]) -> Optional[int]:
        """The row with the least figure among the models that were fitted."""
        told = [(value, r) for r, row in enumerate(rows) if self.figure and row.fitted
                and (value := getattr(row, self.figure)) is not None and value < math.inf]
        return min(told)[1] if told else None


# (before them stands the box to tick a model by)
_COLUMNS = (
    _Column("model.col_Model", lambda row: row.label),
    _Column("model.col_Params", lambda row: str(row.n_params) if row.n_params else NO_VALUE),
    _Column.of_a_figure("rms_ia", "model.col_RMS_Ia"),
    _Column.of_a_figure("max_ia", "model.col_Max_Ia"),
    _Column.of_a_figure("rms_ig2", "model.col_RMS_Ig2", of_the_screen=True),
    _Column.of_a_figure("max_ig2", "model.col_Max_Ig2", of_the_screen=True),
    _Column.of_a_figure("rms_gm", "model.col_RMS_gm"),
    _Column("model.col_SPICE", lambda row: "✓" if row.spice_support else ""),
    _Column("model.col_Status", _outcome),
)


def _span_fields(ends: Tuple[float, float], step: Tuple[float, float], decimals: int,
                 tip_key: str) -> Tuple[Tuple[NumberField, NumberField, NumberField], QHBoxLayout]:
    """The fields of a stepped range — from, to, the step — and the row they stand
    in. ``ends``, ``step`` — the least and the most each may hold, volts."""
    fields = []
    for least, most in (ends, ends, step):
        field = NumberField()
        field.setToolTip(t(tip_key))
        field.setRange(least, most)
        field.setDecimals(decimals)
        field.setSuffix(" V")
        fields.append(field)
    start, stop, by = fields
    row = QHBoxLayout()
    for widget in (start, QLabel("–"), stop, QLabel(t("scan.Step")), by):
        row.addWidget(widget)
    return (start, stop, by), row


class _CompareWorker(BaseWorker):
    """Run all fitters in a background thread.

    Inherits :class:`BaseWorker` for unified ``stop()`` /
    ``_stop_requested`` semantics, the ``cleanup()`` helper, and the
    standard error-emit pattern.
    """

    progress = Signal(int, int, str)   # current, total, model_label
    finished_ok = Signal(list)         # List[CompareRow]

    def __init__(self, points: List[Dict], topology: str,
                 parent: Optional[QObject] = None) -> None:
        # client=None — fitters operate on already-collected points.
        super().__init__(client=None, parent=parent)
        self._points = points
        self._topology = topology

    def run(self) -> None:
        try:
            self._execute()
        except Exception as exc:
            log.exception("CompareWorker failed")
            if not self._stop_requested:
                # No dedicated error signal here — surface via BaseWorker.failed
                self.failed.emit(str(exc))

    def _execute(self) -> None:
        from lm19.model_compare import compare_all_models

        rows = compare_all_models(
            self._points,
            self._topology,
            cancelled=lambda: self._stop_requested,
            on_progress=lambda cur, tot, lbl: self.progress.emit(cur, tot, lbl),
        )
        if not self._stop_requested:
            self.finished_ok.emit(rows)


class _FitWorker(BaseWorker):
    """Fit one model on a thread of its own: to a scan of a score of points it
    takes up to half a minute, and a window that fits hears no emergency stop."""

    fitted = Signal(object)            # a ModelFitResult

    def __init__(self, entry: ModelRegistryEntry, points: List[Dict], topology: str,
                 parent: Optional[QObject] = None) -> None:
        super().__init__(client=None, parent=parent)
        self.entry = entry
        self._points = points
        self._topology = topology

    def _execute(self) -> None:
        self.fitted.emit(self.entry.fitter(self._points, self._topology))


class ModelDialog(QDialog):
    """Dialog for adding a model curve to the plot."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        points: Optional[List[Dict]] = None,
        scan_settings: Optional[Dict] = None,
        is_triode: bool = False,
        series_name: str = "",
        tube: str = "",
        ia_dead_thr: float = 0.30,
    ) -> None:
        """``tube`` - whose reference model is offered first."""
        super().__init__(parent)
        self._tube = tube           # (then the one the user has chosen)
        self._points = points or []
        self._scan_settings = scan_settings or {}
        self._is_triode = is_triode
        self._ia_dead_thr = ia_dead_thr
        self._ug2_track = (
            not is_triode and bool(self._scan_settings.get("ug2_track_ua", False))
        )
        self._series_name = series_name
        self._result_model: Optional[TubeModelProtocol] = None
        self._result_grid: Optional[ScanGrid] = None
        self._result_label: str = ""
        self._fit_worker: Optional[_FitWorker] = None
        self._compare_worker: Optional[_CompareWorker] = None
        self._compare_rows: List[CompareRow] = []
        self._compared_without = 0          # points of a protection left out
        self._compare_checkboxes: List[QCheckBox] = []
        self._multi_result: List[Tuple[TubeModelProtocol, ScanGrid, str]] = []

        self.setWindowTitle(t("model.Title"))
        # (the height is left to the layout: held at a figure of its own, the
        # dialog took the room of a comparison from its fields)
        self.setMinimumWidth(620)
        self.resize(620, 520)

        layout = QVBoxLayout(self)
        layout.addLayout(self._build_model_type_row())
        layout.addWidget(self._build_mode_group())
        layout.addWidget(self._build_grid_group())
        self._build_compare_section(layout)
        self._build_dialog_buttons(layout)
        self._connect_and_init()

    def _build_model_type_row(self) -> QHBoxLayout:
        """Build the model type combo row."""
        type_row = QHBoxLayout()
        type_row.addWidget(QLabel(t("model.Model_type")))
        self.model_type_combo = QComboBox()
        self.model_type_combo.setToolTip(t("model.Model_type_tip"))
        for key, entry in MODEL_REGISTRY.items():
            self.model_type_combo.addItem(entry.label, userData=key)
        type_row.addWidget(self.model_type_combo)
        return type_row

    def _build_mode_group(self) -> QGroupBox:
        """Build the Reference/Fit radio group with tube combo."""
        mode_group = QGroupBox()
        mode_layout = QVBoxLayout(mode_group)
        self.ref_radio = QRadioButton(t("model.Reference"))
        self.ref_radio.setToolTip(t("model.Reference_tip"))
        self.fit_radio = QRadioButton(t("model.Fit"))
        self.fit_radio.setToolTip(t("model.Fit_tip"))
        self.fit_radio.setChecked(True)
        btn_group = QButtonGroup(self)
        btn_group.addButton(self.ref_radio)
        btn_group.addButton(self.fit_radio)
        mode_layout.addWidget(self.ref_radio)

        # Reference tube combo
        ref_row = QHBoxLayout()
        # the tube reference as the list: any name of a tube finds its model
        self.tube_combo = TubeSelectorCombo(value_of=record_model, only_choosable=True)
        self.tube_combo.setToolTip(t("model.Ref_tube_tip"))
        self.tube_combo.setMinimumWidth(200)
        ref_row.addWidget(self.tube_combo)
        mode_layout.addLayout(ref_row)

        mode_layout.addWidget(self.fit_radio)

        # Fit info label
        self.fit_info = QLabel("")
        self.fit_info.setWordWrap(True)
        mode_layout.addWidget(self.fit_info)

        return mode_group

    def _build_grid_group(self) -> QGroupBox:
        """Build the grid settings group with all spinboxes."""
        grid_group = QGroupBox(t("model.Grid"))
        grid_layout = QFormLayout(grid_group)

        # Grid source selector
        self.grid_source_combo = QComboBox()
        self.grid_source_combo.setToolTip(t("model.Grid_source_tip"))
        if self._points:
            self.grid_source_combo.addItem(
                t("model.Grid_from_data"), userData=_GRID_FROM_DATA,
            )
        self.grid_source_combo.addItem(
            t("model.Grid_from_scan"), userData=_GRID_FROM_SCAN,
        )
        grid_layout.addRow(self.grid_source_combo)

        self._ua, row = _span_fields((0, 1000), (1, 100), 0, "model.Ua_grid_tip")
        self.ua_start, self.ua_stop, self.ua_step = self._ua
        grid_layout.addRow("Ua:", row)
        self._ug1, row = _span_fields((-200, 0), (0.1, 50), 1, "model.Ug1_grid_tip")
        self.ug1_start, self.ug1_stop, self.ug1_step = self._ug1
        grid_layout.addRow("Ug1:", row)

        # Ug2 row (pentodes/tetrodes only)
        if self._ug2_track:
            # Triode-connected: single offset spinbox
            self.ug2_offset_spin = make_double_spinbox(
                min_val=-100, max_val=100,
                value=self._scan_settings.get("ug2_offset", 0.0),
                decimals=1, suffix=" V",
                tooltip_key="model.Ug2_offset_tip",
            )
            self._ug2_label = QLabel("Ug2 = Ua +")
            grid_layout.addRow(self._ug2_label, self.ug2_offset_spin)
        else:
            self._ug2, row = _span_fields((0, 500), (1, 200), 0, "model.Ug2_grid_tip")
            self.ug2_start_spin, self.ug2_stop_spin, self.ug2_step_spin = self._ug2
            self._ug2_label = QLabel("Ug2:")
            grid_layout.addRow(self._ug2_label, row)
        # Hide for true triodes, the words between the fields with them
        grid_layout.setRowVisible(self._ug2_label, not self._is_triode)

        return grid_group

    def _build_compare_section(self, layout: QVBoxLayout) -> None:
        """Build the compare button row and results table."""
        compare_row = QHBoxLayout()
        self._compare_btn = QPushButton(t("model.Compare_all"))
        self._compare_btn.setToolTip(t("model.Compare_all_tip"))
        self._cancel_btn = QPushButton(t("model.Compare_cancel"))
        self._cancel_btn.setToolTip(t("model.Compare_cancel_tip"))
        self._cancel_btn.setVisible(False)
        self._compare_status = QLabel("")
        compare_row.addWidget(self._compare_btn)
        compare_row.addWidget(self._cancel_btn)
        compare_row.addWidget(self._compare_status)
        compare_row.addStretch()
        layout.addLayout(compare_row)

        self._compare_table = QTableWidget()
        self._compare_table.setVisible(False)
        self._compare_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers)
        self._compare_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        self._compare_table.verticalHeader().setVisible(False)
        layout.addWidget(self._compare_table)

        # what the figures of the table are worth
        self._compare_notes = QLabel("")
        self._compare_notes.setWordWrap(True)
        self._compare_notes_area = QScrollArea()
        self._compare_notes_area.setWidgetResizable(True)
        self._compare_notes_area.setFrameShape(QScrollArea.Shape.NoFrame)
        self._compare_notes_area.setWidget(self._compare_notes)
        self._compare_notes_area.setVisible(False)
        layout.addWidget(self._compare_notes_area)

        self._add_selected_btn = QPushButton(t("model.Add_selected"))
        self._add_selected_btn.setToolTip(t("model.Add_selected_tip"))
        self._add_selected_btn.setVisible(False)
        self._add_selected_btn.clicked.connect(self._on_add_selected)
        layout.addWidget(self._add_selected_btn)

    def _build_dialog_buttons(self, layout: QVBoxLayout) -> None:
        """Build the OK/Cancel button box."""
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        self._add_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._add_btn.setText(t("model.Add"))
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Enter ends the entry of a figure and no more: a field hands it on
        to the dialog, where it made a fit, added it and closed the window."""
        if (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and isinstance(self.focusWidget(), QAbstractSpinBox)):
            event.accept()
            return
        super().keyPressEvent(event)

    def _connect_and_init(self) -> None:
        """Connect signals and set initial state."""
        self.model_type_combo.currentIndexChanged.connect(self._on_model_type_changed)
        self.ref_radio.toggled.connect(self._on_mode_changed)
        self.tube_combo.currentTextChanged.connect(self._want)
        self.grid_source_combo.currentIndexChanged.connect(self._fill_grid_from_source)
        self._compare_btn.clicked.connect(self._on_compare_all)
        self._cancel_btn.clicked.connect(self._on_compare_cancel)

        self._populate_tubes()
        self._fill_grid_from_source()
        self._on_mode_changed()
        self._offer_what_can_be_asked()

    # ------------------------------------------------------------------
    # Grid helpers
    # ------------------------------------------------------------------

    def _grid_of_the_data(self) -> ScanGrid:
        """The ranges the series was measured over."""
        uas = [p["ua"] for p in self._points]
        ug1s = [p["ug1"] for p in self._points]
        ug2, offset = None, 0.0
        if self._ug2_track:
            offsets = [p["ug2"] - p["ua"] for p in self._points if "ug2" in p]
            offset = float(np.median(offsets)) if offsets else 0.0
        else:
            # the voltages the screen was set to: the readings of one level
            # wander by a volt, and what lies between them is no step
            levels = screen_levels(self._points) or [DEFAULT_UG2_V]
            ug2 = (levels[0], levels[-1], grid_level_step(levels) or _LONE_SCREEN_STEP_V)
        return ScanGrid(ua=(min(uas), max(uas), max(1.0, (max(uas) - min(uas)) / 30)),
                        ug1=(min(ug1s), max(ug1s), self._measured_level_step()),
                        ug2=ug2, ug2_track_ua=self._ug2_track, ug2_offset=offset)

    def _grid_of_the_scan(self) -> ScanGrid:
        """The ranges set for the scan."""
        s = self._scan_settings

        def span(name: str, unset: Span) -> Span:
            start, stop, step = unset
            return (s.get(f"{name}_start", start), s.get(f"{name}_stop", stop),
                    s.get(f"{name}_step", step))

        return ScanGrid(ua=span("ua", _UA_SPAN_V), ug1=span("ug1", _UG1_SPAN_V),
                        ug2=None if self._ug2_track else span("ug2", _UG2_SPAN_V),
                        ug2_track_ua=self._ug2_track, ug2_offset=s.get("ug2_offset", 0.0))

    def _measured_level_step(self) -> float:
        """Spacing of the grid levels the series was measured at: the
        model curves of a grid "from data" then lie over the measured
        ones and can be compared curve to curve. A tenth of the range
        put them between the measured levels. A series of one level has
        no spacing: the smallest step of the field."""
        return max(self.ug1_step.minimum(),
                   grid_level_step(grid_levels(self._points)) or 0.0)

    def _fill_grid_from_source(self) -> None:
        """Fill spinboxes from selected grid source."""
        grid = (self._grid_of_the_data()
                if self.grid_source_combo.currentData() == _GRID_FROM_DATA
                else self._grid_of_the_scan())
        spans = [(self._ua, grid.ua), (self._ug1, grid.ug1)]
        if self._ug2_track:
            self.ug2_offset_spin.setValue(grid.ug2_offset)
        elif not self._is_triode:
            spans.append((self._ug2, grid.ug2))
        for fields, span in spans:
            for field, value in zip(fields, span):
                field.setValue(value)

    def _build_grid(self) -> ScanGrid:
        """Build ScanGrid from current spinbox values."""
        def span_of(fields: Tuple[NumberField, NumberField, NumberField]) -> Span:
            start, stop, step = (field.value() for field in fields)
            # (typed the other way round it was a grid of no point: the window
            # closed, and nothing was drawn)
            return min(start, stop), max(start, stop), step

        s = self._scan_settings
        return ScanGrid(
            ua=span_of(self._ua), ug1=span_of(self._ug1),
            ug2=None if self._is_triode or self._ug2_track else span_of(self._ug2),
            ug2_track_ua=self._ug2_track,
            ug2_offset=self.ug2_offset_spin.value() if self._ug2_track else 0.0,
            uh=s.get("uh", 6.3), ih=s.get("ih", 0.3),
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _populate_tubes(self) -> None:
        """Fill tube_combo from current model_type registry, on the tube wanted
        where that has a model of it."""
        model_type = self.model_type_combo.currentData()
        if model_type is None:
            return
        wanted = self._tube
        self.tube_combo.clear()
        try:
            tubes = list_all_tubes(model_type)
            for name in sorted(tubes):
                self.tube_combo.addItem(name)
        except KeyError:
            pass
        # (its model may go by another name: that of an ECC83 is the 12AX7's)
        reference = lookup_tube(wanted)
        rows = [self.tube_combo.findText(name) for name in (wanted, reference.name if reference else "") if name]
        self.tube_combo.setCurrentIndex(next((row for row in rows if row >= 0), 0))
        self._tube = wanted         # (whatever the list stood on while it was filled)

    def _want(self, tube: str) -> None:
        self._tube = tube

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_model_type_changed(self) -> None:
        self._populate_tubes()

    def _on_mode_changed(self) -> None:
        is_ref = self.ref_radio.isChecked()
        self.tube_combo.setEnabled(is_ref)
        self.fit_info.setVisible(not is_ref)
        if not is_ref:
            if not self._points:
                self.fit_info.setText(t("model.No_data"))
            elif self._series_name:
                self.fit_info.setText(
                    t("model.Fit_source", name=self._series_name)
                )
            else:
                self.fit_info.setText("")

    def _on_accept(self) -> None:
        """Validate and build result on OK."""
        entry = MODEL_REGISTRY.get(self.model_type_combo.currentData())
        if entry is None:
            self.reject()
        elif self.ref_radio.isChecked():
            self._take_a_reference(entry)
        else:
            self._take_a_fit(entry)

    def _accept_the_model(self, model: TubeModelProtocol, label: str) -> None:
        self._result_model = model
        self._result_grid = self._build_grid()
        self._result_label = label
        self.accept()

    def _take_a_reference(self, entry: ModelRegistryEntry) -> None:
        """The model of the tube chosen in the list."""
        name = self.tube_combo.currentText()
        if not name:
            self.reject()
            return
        model = entry.loader(name)
        if model is None:
            self.fit_info.setVisible(True)
            self.fit_info.setText(t("model.Not_found", name=name))
            return
        self._accept_the_model(model, t("model.Label_ref", name=name))

    def _take_a_fit(self, entry: ModelRegistryEntry) -> None:
        """A model is fitted to the points of the series; the dialog closes
        when there is one."""
        topology = self._get_topology()
        points = self._points_to_fit(topology) if self._points else []
        if points is None:
            return
        if not points:
            self.fit_info.setText(t("model.No_data"))
            return
        self.fit_info.setText(t("model.Fitting"))
        self._fit_worker = _FitWorker(entry, points, topology, self)
        self._fit_worker.fitted.connect(self._on_fitted)
        self._fit_worker.failed.connect(self.fit_info.setText)
        self._fit_worker.finished.connect(self._on_fit_thread_done)
        self._on_compare_cancel()       # (the dialog closes on this one)
        self._offer_what_can_be_asked()
        self._fit_worker.start()

    def _offer_what_can_be_asked(self) -> None:
        """While a model is fitted no other can be asked for; the ranges it is
        drawn over are taken as they stand in the end."""
        for widget in (self.model_type_combo, self.ref_radio, self.fit_radio, self._add_selected_btn, self._add_btn):
            widget.setEnabled(self._fit_worker is None)
        self._compare_btn.setEnabled(bool(self._points) and self._fit_worker is None and self._compare_worker is None)

    def _on_fitted(self, fitted: ModelFitResult) -> None:
        worker = self._fit_worker
        if worker is None or worker.told_to_stop:
            return
        self._say_how_it_fits(fitted)
        self._accept_the_model(fitted.model, self._label_of_a_fit(worker.entry.label, fitted.rms_error))

    def _on_fit_thread_done(self) -> None:
        if self._fit_worker is not None:
            self._fit_worker.cleanup()
        self._fit_worker = None
        self._offer_what_can_be_asked()

    def _label_of_a_fit(self, kind: str, rms_ma: Optional[float]) -> str:
        """What a model fitted here is called on the plots, the lamp it was
        fitted to first: of two of them nobody could tell whose each was."""
        return t("model.Label_fit", type=f"{self._series_name}, {kind}" if self._series_name else kind,
                 rms="?" if rms_ma is None else f"{rms_ma:.2f}")

    def _points_to_fit(self, topology: str) -> Optional[List[Dict]]:
        """The points a fit is made to: the user is asked about those a
        protection has left dead. ``None`` — the fit was given up over them."""
        report = detect_dead_data(self._points, ia_thr=self._ia_dead_thr, topology=topology)
        if not report.has_dead_data:
            return self._points
        reply = QMessageBox.warning(
            self,
            t("dead_data.Title"),
            self._format_dead_data_msg(report) + "\n\n" + t("dead_data.Clean_before_fit"),
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No
            | QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Cancel:
            return None
        if reply == QMessageBox.StandardButton.Yes:
            return clean_dead_points(self._points, report=report)
        return self._points

    def _say_how_it_fits(self, fitted: ModelFitResult) -> None:
        """The verdict in its colour (compute_fit_quality: good < 2%, fair
        < 10%, poor above), and under it all that is wrong with the fit.
        accept() closes the dialog the same instant this label is set:
        what is wrong outlives it with the model."""
        self.fit_info.setText("\n".join([
            f"{t('model.Fit_done')}: "
            f"{t('model.RMS')} = {fitted.rms_error:.2f} mA "
            f"({fitted.rms_pct:.1f}% {t('model.of_mean_Ia')}) — "
            f"{t(f'model.Quality_{fitted.quality}')}",
            *fit_warning_lines(fitted.warnings)]))
        self.fit_info.setStyleSheet(text_color_style(
            _QUALITY_COLORS.get(fitted.quality, COLOR_ORANGE)))

    @staticmethod
    def _format_dead_data_msg(report: DeadDataReport) -> str:
        """Build a human-readable dead-data warning message."""
        lines = [
            t("dead_data.Summary",
              dead=str(report.dead_points),
              total=str(report.total_points),
              pct=f"{report.dead_pct:.0f}"),
        ]
        if report.dead_ug2_levels:
            levels_str = ", ".join(f"{v:.0f} V" for v in report.dead_ug2_levels)
            lines.append(t("dead_data.Dead_levels", levels=levels_str))
        if report.partial_ug2_levels:
            parts = []
            for ug2, ug1 in report.partial_ug2_levels:
                parts.append(f"Ug2={ug2:.0f} V (Ug1>={ug1:.1f} V)")
            lines.append(t("dead_data.Partial_levels", levels=", ".join(parts)))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Compare All
    # ------------------------------------------------------------------

    def _get_topology(self) -> str:
        if self._is_triode:
            return TOPOLOGY_TRIODE
        elif self._ug2_track:
            return TOPOLOGY_TRIODE_CONNECTED
        return TOPOLOGY_PENTODE

    def _on_compare_all(self) -> None:
        """Start comparing all models in a background thread."""
        if not self._points:
            return

        topology = self._get_topology()

        # Dead data cleanup (auto-clean for compare)
        fit_points = self._points
        report = detect_dead_data(
            fit_points, ia_thr=self._ia_dead_thr, topology=topology)
        if report.has_dead_data:
            fit_points = clean_dead_points(fit_points, report=report)
        self._compared_without = len(self._points) - len(fit_points)
        if not fit_points:
            self._compare_status.setText(t("model.No_data"))
            return

        self._cancel_btn.setEnabled(True)
        self._cancel_btn.setVisible(True)
        self._compare_status.setText("")
        self._compare_table.setVisible(False)
        self._compare_notes_area.setVisible(False)

        self._compare_worker = _CompareWorker(fit_points, topology, self)
        self._compare_worker.progress.connect(self._on_compare_progress)
        self._compare_worker.finished_ok.connect(self._on_compare_done)
        # (without it an error leaves the status at "Fitting X" for ever)
        self._compare_worker.failed.connect(self._on_compare_failed)
        self._compare_worker.finished.connect(self._on_compare_thread_done)
        self._offer_what_can_be_asked()
        self._compare_worker.start()

    def _on_compare_cancel(self) -> None:
        if self._compare_worker:
            self._compare_worker.stop()
            # the stop is taken between two models: the one being fitted is
            # fitted to its end
            self._cancel_btn.setEnabled(False)
            self._compare_status.setText(t("model.Compare_cancelling"))

    def _compare_told_to_stop(self) -> bool:
        """The comparison was cancelled: what still arrives from it is of a
        run that is over for the dialog."""
        return (self._compare_worker is not None
                and self._compare_worker.told_to_stop)

    def _on_compare_progress(self, current: int, total: int, label: str) -> None:
        if label and not self._compare_told_to_stop():
            self._compare_status.setText(
                t("model.Compare_fitting",
                  name=label, n=str(current + 1), total=str(total)))

    def _on_compare_done(self, rows: List[CompareRow]) -> None:
        if self._compare_told_to_stop():
            return
        self._compare_rows = rows
        self._fill_compare_table(rows)
        self._compare_table.setVisible(True)
        self._add_selected_btn.setVisible(True)
        # (nobody was asked about the points of a protection, as before a fit)
        self._compare_status.setText(
            t("model.Compare_done_without", dead=self._compared_without, total=len(self._points))
            if self._compared_without else t("model.Compare_done"))

    def _on_compare_failed(self, message: str) -> None:
        self._compare_status.setText(
            t("model.Compare_failed", error=message))
        log.warning("Model compare failed: %s", message)

    def _on_compare_thread_done(self) -> None:
        self._cancel_btn.setVisible(False)
        if self._compare_told_to_stop():
            self._compare_status.setText(t("model.Compare_cancelled"))
        # Disconnect signals via cleanup() so receivers aren't held
        # alive across repeated compares.
        if self._compare_worker is not None:
            self._compare_worker.cleanup()
        self._compare_worker = None
        self._offer_what_can_be_asked()

    def _stop_the_workers(self) -> None:
        """Stop what is running before the dialog closes.

        Without this, closing the dialog mid-compare (Esc / window ✕ / a
        button that accepts) leaves a live ``QThread`` child that calls
        ``qFatal`` when freed by GC. ``cleanup()`` stops it and disconnects
        signals; keep the reference if it did not drain.
        """
        if self._compare_worker is not None and self._compare_worker.cleanup():
            self._compare_worker = None
        if self._fit_worker is not None and self._fit_worker.cleanup():
            self._fit_worker = None

    def done(self, result: int) -> None:
        """QDialog routes accept()/reject()/close through done() — stop the
        workers here so every close path drains them."""
        self._stop_the_workers()
        super().done(result)

    def _fill_compare_table(self, rows: List[CompareRow]) -> None:
        """Populate the QTableWidget with CompareRow data."""
        at_levels = not self._is_triode and not self._ug2_track
        columns = [column for column in _COLUMNS if at_levels or not column.of_the_screen]
        table = self._compare_table
        table.setColumnCount(1 + len(columns))
        table.setRowCount(len(rows))
        table.setHorizontalHeaderLabels(["", *(t(column.heading_key) for column in columns)])
        self._compare_checkboxes = []
        for r, row in enumerate(rows):
            box = QCheckBox()
            box.setToolTip(t("model.Compare_check_tip"))
            box.setEnabled(row.fitted and row.fit_result is not None)
            self._compare_checkboxes.append(box)
            cell = QWidget()
            layout = QHBoxLayout(cell)
            layout.addWidget(box)
            layout.setContentsMargins(MARGIN, 0, 0, 0)
            table.setCellWidget(r, 0, cell)
        for c, column in enumerate(columns, start=1):
            for r, row in enumerate(rows):
                table.setItem(r, c, QTableWidgetItem(column.text(row)))
            best = column.best_of(rows)
            if best is not None:
                table.item(best, c).setBackground(QBrush(MODEL_COMPARE_BEST_BG))
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        self._say_what_is_wrong(rows)

    def _say_what_is_wrong(self, rows: List[CompareRow]) -> None:
        """Under the table: each thing said once, before it the models it is
        true of."""
        said_of: Dict[str, List[str]] = {}
        for row in rows:
            for line in _wrong_with(row):
                said_of.setdefault(line, []).append(row.label)
        self._compare_notes.setText("\n".join(
            f"{', '.join(models)}: {line}" for line, models in said_of.items()))
        self._compare_notes_area.setVisible(bool(said_of))

    # ------------------------------------------------------------------
    # Public result
    # ------------------------------------------------------------------

    def _on_add_selected(self) -> None:
        """Add all checked models from the compare table."""
        grid = self._build_grid()
        selected: List[Tuple[TubeModelProtocol, ScanGrid, str]] = []
        for i, cb in enumerate(self._compare_checkboxes):
            if not cb.isChecked():
                continue
            row = self._compare_rows[i]
            if row.fit_result is None or row.fit_result.model is None:
                continue
            selected.append((row.fit_result.model, grid, self._label_of_a_fit(row.label, row.rms_ia)))
        if not selected:
            return
        self._multi_result = selected
        self.accept()

    def result(self) -> Optional[Tuple[TubeModelProtocol, ScanGrid, str]]:
        """Return (model, grid, label) or None if cancelled."""
        if self._multi_result:
            return self._multi_result[0]
        if self._result_model is None:
            return None
        return (self._result_model, self._result_grid, self._result_label)

    def results_multi(self) -> List[Tuple[TubeModelProtocol, ScanGrid, str]]:
        """Return list of (model, grid, label) for multi-select from compare."""
        if self._multi_result:
            return self._multi_result
        single = self.result()
        return [single] if single else []
