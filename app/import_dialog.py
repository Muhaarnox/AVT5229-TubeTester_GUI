"""Import dialogs for external tube tester data.

ImportMetaDialog  -- fill missing metadata (tube type, Vs, Vh, lamp ID).
CsvImportDialog   -- CSV preview, separator, column mapping.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.tube_card_builder import kind_label
from app.ui_theme import IMPORT_PREVIEW_HEADER_BG, STYLE_MUTED_SMALL, STYLE_STATUS_WARN
from app.widget_factory import make_double_spinbox, ok_and_cancel
from lm19.csv_import import (
    VALID_KEYS,
    detect_columns,
    detect_separator,
    detect_units,
    names_the_columns,
    skip_comment_lines,
    split_fields,
    units_for,
    units_not_known,
)
from i18n_setup import t
from lm19.constants import (
    IMPORT_SCREEN_MAX_V, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED)

from lm19.import_helpers import (
    NAMELESS_TUBE,
    OfTheScreen,
    Taken,
)
from lm19.label_formats import NO_VALUE, warned, when_text
from lm19.measurements import TIMESTAMP_OF_THE_FILE, TIMESTAMP_OF_THE_MEASUREMENT
from lm19.tube_reference import TubeRecord, is_a_triode

# ── module local constants ──
_PREVIEW_LINES = 11     # of a file, in the preview: its header and ten rows
# what a column may hold, as the plots call it
_QUANTITY_KEYS = {"ua": "common.Ua", "ug1": "common.Ug1", "ug2": "common.Ug2", "ia": "common.Ia",
                  "ig2": "common.Ig2", "uh": "common.Uh", "ih": "common.Ih"}
# who says when the measurement was taken, in words
_TAKEN_KEYS = {TIMESTAMP_OF_THE_MEASUREMENT: "import.Taken_named",
               TIMESTAMP_OF_THE_FILE: "import.Taken_of_the_file"}


def _note(style: str, text: str = "") -> QLabel:
    """A line under a field, of as many lines as it takes."""
    note = QLabel(text)
    note.setWordWrap(True)
    note.setStyleSheet(style)
    return note


# ======================================================================
# ImportMetaDialog -- shared dialog for missing parameters
# ======================================================================

class ImportMetaDialog(QDialog):
    """Dialog to fill metadata not present in the imported file.

    Shows fields for tube_type, lamp_id, name, description, topology mode,
    Ug2 (Vs), and Uh (Vh).
    Fields are pre-filled from *defaults* (e.g. guessed from filename), the
    mode from what the file says of the screen (*screen*) or from the tube.
    The type is looked up as it is typed (*tubes_called*): a tube goes into
    the store under the type its card has, whatever name of it was typed, or
    neither the reference nor a match would find it there; the mode and the
    heater follow it, unless the user has set them.
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        defaults: Optional[Dict] = None,
        point_count: int = 0,
        taken: Optional[Taken] = None,
        screen: OfTheScreen = OfTheScreen(),
        tubes_called: Callable[[str], Sequence[TubeRecord]] = lambda _name: (),
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("import.Meta_title"))
        self.setMinimumWidth(320)
        self._defaults = defaults or {}
        self._screen = screen
        self._tubes_called = tubes_called
        self._tube: Optional[TubeRecord] = None     # the one tube the typed name is of

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(t("msg.Import_success", count=point_count)))
        form = QFormLayout()
        self._add_what_was_measured(form, taken)
        self._add_how_it_was_fed(form)
        layout.addLayout(form)
        # what the program has put into the fields that follow the tube
        self._put_mode = self.ug2_mode
        self._put_uh = self.uh_spin.value()
        self._say_the_tube()
        self._offer_the_mode()
        self.tube_type_edit.textChanged.connect(self._follow_the_tube)
        self.topology_combo.currentIndexChanged.connect(self._follow_the_mode)
        self.ug2_spin.valueChanged.connect(self._follow_the_mode)
        self._follow_the_mode()
        layout.addWidget(ok_and_cancel(self))

    def _add_what_was_measured(self, form: QFormLayout, taken: Optional[Taken]) -> None:
        """When it was measured and on what: the tube, the lamp, the name of the
        measurement, what else is to be said of it."""
        # when it was measured, and who says so: an old file dated by the day
        # it was brought in would pass for the latest of its lamp
        self.taken_label = QLabel(
            t(_TAKEN_KEYS[taken.source], when=when_text(taken.timestamp)) if taken else NO_VALUE)
        self.taken_label.setToolTip(t("tip.Import_taken"))
        self.taken_label.setWordWrap(True)
        form.addRow(t("import.Taken"), self.taken_label)

        self.tube_type_edit = self._line("tube_type", "tip.Import_tube_type")
        form.addRow(t("import.Tube_type"), self.tube_type_edit)
        # the tube the type is of, as the reference has it
        self.tube_note = _note(STYLE_MUTED_SMALL)
        form.addRow("", self.tube_note)
        self.lamp_id_edit = self._line("lamp_id", "tip.Import_lamp_id")
        form.addRow(t("import.Lamp_id"), self.lamp_id_edit)
        self.name_edit = self._line("name", "tip.Import_name")
        form.addRow(t("import.Name"), self.name_edit)

        self.description_edit = QTextEdit()
        self.description_edit.setPlainText(str(self._defaults.get("description", "")))
        self.description_edit.setMinimumHeight(90)
        self.description_edit.setToolTip(t("tip.Import_description"))
        form.addRow(t("import.Description"), self.description_edit)

    def _line(self, key: str, tip_key: str) -> QLineEdit:
        edit = QLineEdit(str(self._defaults.get(key, "")))
        edit.setToolTip(t(tip_key))
        return edit

    def _add_how_it_was_fed(self, form: QFormLayout) -> None:
        """The connection of the tube, the voltages of its screen and heater."""
        self.topology_combo = QComboBox()
        for text_key, topology in (("import.Mode_triode", TOPOLOGY_TRIODE),
                                   ("import.Mode_triode_connected", TOPOLOGY_TRIODE_CONNECTED),
                                   ("import.Mode_pentode", TOPOLOGY_PENTODE)):
            self.topology_combo.addItem(t(text_key), topology)
        self.topology_combo.setToolTip(t("tip.Import_topology"))
        form.addRow(t("import.Topology"), self.topology_combo)

        self.ug2_spin = make_double_spinbox(
            min_val=0, max_val=IMPORT_SCREEN_MAX_V, value=float(self._defaults.get("vs", 0.0)),
            decimals=1, suffix=" V", tooltip_key="tip.Import_ug2")
        form.addRow(t("import.Ug2"), self.ug2_spin)
        self.ug2_note = _note(STYLE_STATUS_WARN, warned(t("import.Ug2_is_not_in_the_file")))
        form.addRow("", self.ug2_note)
        self.uh_spin = make_double_spinbox(
            min_val=0, max_val=20, value=float(self._defaults.get("vh", 0.0)),
            decimals=1, suffix=" V", tooltip_key="tip.Import_uh")
        form.addRow(t("import.Uh"), self.uh_spin)

    # ── what follows the type of the tube ──

    def _rows_typed(self) -> Sequence[TubeRecord]:
        return self._tubes_called(self.tube_type_edit.text())

    def _say_the_tube(self) -> None:
        rows = self._rows_typed()
        self._tube = rows[0] if len(rows) == 1 else None
        if self._tube is not None:
            text = t("import.Tube_known", tube=self._tube.key,
                     kind=kind_label(self._tube.kind, full=True))
        elif rows:
            text = t("import.Tube_several", tubes=", ".join(row.key for row in rows))
        else:
            text = t("import.Tube_unknown")
        self.tube_note.setText(text)

    def _offer_the_mode(self) -> None:
        """The mode of the file, else of the tube, in the place of the one the
        program has put there before."""
        screens = {is_a_triode(row) for row in self._rows_typed()}
        offered = self._screen.connection_to_offer(screens.pop() if len(screens) == 1 else None)
        if self.ug2_mode == self._put_mode:
            self.topology_combo.setCurrentIndex(self.topology_combo.findData(offered))
            self._put_mode = offered

    def _follow_the_tube(self) -> None:
        self._say_the_tube()
        self._offer_the_mode()
        if self._tube is not None and self.uh_spin.value() == self._put_uh:
            heater = (self._tube.lamp.uh if self._tube.lamp is not None
                      else self._tube.heater[0]) or 0.0
            self.uh_spin.setValue(heater)
            self._put_uh = self.uh_spin.value()

    def _follow_the_mode(self) -> None:
        """Only a pentode with a supply for its screen has a voltage to set;
        one whose file reads none is asked for it."""
        pentode = self.ug2_mode == TOPOLOGY_PENTODE
        self.ug2_spin.setEnabled(pentode)
        self.ug2_note.setHidden(not pentode or self._screen.voltage or self.ug2_spin.value() > 0)

    @property
    def tube_type(self) -> str:
        if self._tube is not None:
            return self._tube.key
        return self.tube_type_edit.text().strip() or NAMELESS_TUBE

    @property
    def lamp_id(self) -> str:
        return self.lamp_id_edit.text().strip() or str(self._defaults.get("lamp_id") or "")

    @property
    def name(self) -> str:
        return self.name_edit.text().strip() or str(self._defaults.get("name") or "")

    @property
    def description(self) -> str:
        return self.description_edit.toPlainText().strip()

    @property
    def ug2_mode(self) -> str:
        return str(self.topology_combo.currentData())

    @property
    def ug2(self) -> float:
        """The screen voltage given; 0 where the mode has none to give."""
        return self.ug2_spin.value() if self.ug2_spin.isEnabled() else 0.0

    @property
    def uh(self) -> float:
        return self.uh_spin.value()


# ======================================================================
# CsvImportDialog -- CSV preview + column mapping
# ======================================================================

class CsvImportDialog(QDialog):
    """Dialog for CSV import: preview, separator, column mapping."""

    _SKIP_TOKEN = "__skip__"

    def __init__(self, parent: Optional[QWidget] = None, *, text: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle(t("import.Csv_title"))
        self.setMinimumWidth(600)
        self.setMinimumHeight(450)
        self._text = text

        layout = QVBoxLayout(self)

        # --- Separator ---
        sep_group = QGroupBox(t("import.Separator"))
        sep_layout = QHBoxLayout(sep_group)
        self.rb_auto = QRadioButton(t("import.Auto"))
        self.rb_semi = QRadioButton(";")
        self.rb_comma = QRadioButton(",")
        self.rb_tab = QRadioButton(t("csv.Tab"))
        self.rb_auto.setChecked(True)
        for rb in (self.rb_auto, self.rb_semi, self.rb_comma, self.rb_tab):
            rb.setToolTip(t("tip.Csv_separator"))
            sep_layout.addWidget(rb)
            rb.toggled.connect(self._on_separator_changed)
        layout.addWidget(sep_group)

        # --- Preview ---
        preview_label = QLabel(t("import.Preview"))
        layout.addWidget(preview_label)
        self.preview_table = QTableWidget()
        self.preview_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.preview_table.verticalHeader().setVisible(False)
        layout.addWidget(self.preview_table)

        # --- Column mapping ---
        mapping_label = QLabel(t("import.Column_mapping"))
        layout.addWidget(mapping_label)
        self.mapping_layout = QHBoxLayout()
        layout.addLayout(self.mapping_layout)
        self._mapping_combos: List[QComboBox] = []
        # the unit each column is written in, under its mapping
        self.units_layout = QHBoxLayout()
        layout.addLayout(self.units_layout)
        self._unit_combos: List[QComboBox] = []
        self._header_units: Dict[int, str] = {}
        # what the headers have in the place of a unit, and it is none
        self._no_units: Dict[int, str] = {}
        self.unit_note = _note(STYLE_STATUS_WARN)
        self.unit_note.setHidden(True)
        layout.addWidget(self.unit_note)

        layout.addWidget(ok_and_cancel(self))

        # Initial render
        self._refresh()

    # ------------------------------------------------------------------

    @property
    def separator(self) -> str:
        if self.rb_semi.isChecked():
            return ";"
        if self.rb_comma.isChecked():
            return ","
        if self.rb_tab.isChecked():
            return "\t"
        # auto
        return detect_separator(self._text)

    @property
    def column_mapping(self) -> Dict[int, str]:
        """Return the current column mapping (col_index -> LM19 key)."""
        mapping: Dict[int, str] = {}
        for idx, combo in enumerate(self._mapping_combos):
            val = combo.currentData()
            if val != self._SKIP_TOKEN:
                mapping[idx] = str(val)
        return mapping

    @property
    def column_units(self) -> Dict[int, str]:
        """The unit of every mapped column (col_index -> unit)."""
        return {idx: str(self._unit_combos[idx].currentData())
                for idx in self.column_mapping}

    def _offer_units(self, column: int) -> None:
        """Fill the unit list of a column with the units its quantity
        can be read in. The unit the header names is chosen where the
        quantity has it; else the unit a point is kept in — the first."""
        combo = self._unit_combos[column]
        key = self._mapping_combos[column].currentData()
        with QSignalBlocker(combo):
            combo.clear()
            if key != self._SKIP_TOKEN:
                for unit in units_for(str(key)):
                    combo.addItem(unit, unit)
                named = combo.findData(self._header_units.get(column))
                combo.setCurrentIndex(max(named, 0))
            combo.setEnabled(combo.count() > 0)
        self._say_what_is_amiss()

    def _say_what_is_amiss(self) -> None:
        """Name the columns whose header has a unit the program does not know:
        read in the usual one, a current in amps comes in a thousand times too
        small. And the quantity given to several columns: one of them is read."""
        mapping = self.column_mapping
        lines = [t("import.Unit_not_known", column=t(_QUANTITY_KEYS[key]), text=self._no_units[column],
                   unit=self._unit_combos[column].currentText())
                 for column, key in mapping.items()
                 if column in self._no_units and column < len(self._unit_combos)]
        for key in dict.fromkeys(mapping.values()):
            of_it = [column for column, given in mapping.items() if given == key]
            if len(of_it) > 1:
                lines.append(t("import.Columns_of_one_quantity", quantity=t(_QUANTITY_KEYS[key]),
                               columns=", ".join(t("import.Col_n", index=column) for column in of_it)))
        self.unit_note.setText(warned("\n".join(lines)) if lines else "")
        self.unit_note.setHidden(not lines)

    # ------------------------------------------------------------------

    def _on_separator_changed(self, checked: bool = False) -> None:
        if checked:
            self._refresh()

    def _refresh(self) -> None:
        """Re-parse and refresh preview + mapping combos."""
        sep = self.separator
        lines = skip_comment_lines(self._text.splitlines())
        if not lines:
            return
        # The first line is shown as the header where it is one, a file may
        # come without
        header = split_fields(lines[0], sep)
        named = names_the_columns(header)
        self._show_the_preview([split_fields(line, sep) for line in lines[:_PREVIEW_LINES]],
                               len(header), named)
        self._header_units = detect_units(header)
        self._no_units = units_not_known(header) if named else {}
        self._make_the_lists(len(header), detect_columns(header))

    def _show_the_preview(self, rows: List[List[str]], n_cols: int, named: bool) -> None:
        """The first ``rows`` of the file; ``named`` — the first of them names
        the columns."""
        self.preview_table.setColumnCount(n_cols)
        self.preview_table.setRowCount(len(rows))
        self.preview_table.setHorizontalHeaderLabels(
            [t("import.Col_n", index=i) for i in range(n_cols)])
        for r, cells in enumerate(rows):
            for c in range(n_cols):
                item = QTableWidgetItem(cells[c].strip() if c < len(cells) else "")
                if named and r == 0:
                    item.setBackground(IMPORT_PREVIEW_HEADER_BG)
                self.preview_table.setItem(r, c, item)
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    def _make_the_lists(self, n_cols: int, detected: Dict[int, str]) -> None:
        """A list of quantities and a list of units for every column, on what the
        header says of it."""
        for combo in self._mapping_combos + self._unit_combos:
            combo.setParent(None)
            combo.deleteLater()
        self._mapping_combos.clear()
        self._unit_combos.clear()

        for column in range(n_cols):
            combo = QComboBox()
            combo.setToolTip(t("tip.Csv_column"))
            combo.addItem(t("import.Skip"), self._SKIP_TOKEN)
            for key in VALID_KEYS:
                combo.addItem(t(_QUANTITY_KEYS[key]), key)
            if column in detected:
                combo.setCurrentIndex(max(combo.findData(detected[column]), 0))
            self._mapping_combos.append(combo)
            self.mapping_layout.addWidget(combo)

            unit_combo = QComboBox()
            unit_combo.setToolTip(t("tip.Csv_unit"))
            self._unit_combos.append(unit_combo)
            self.units_layout.addWidget(unit_combo)
            self._offer_units(column)
            unit_combo.currentIndexChanged.connect(self._say_what_is_amiss)
            combo.currentIndexChanged.connect(
                lambda _index, column=column: self._offer_units(column))
