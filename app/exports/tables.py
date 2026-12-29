"""Tables as files: those the program shows, and measured points — of one
measurement or of several, in one file or in a file each."""
from __future__ import annotations

import csv
import logging
import re
from pathlib import Path
from typing import Collection, Dict, List, Optional, Sequence

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QLabel,
    QMessageBox,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from app.exports.names import UNNAMED_TUBE, named_apart, safe_stem, section_part
from app.exports.words import EXPORT_ERRORS, failure_text, tell_what_was_written
from app.widget_factory import make_radio_box, ok_and_cancel
from i18n_setup import t
from lm19.constants import TOPOLOGY_TRIODE
from lm19.csv_export import (
    MATRIX_QUANTITIES,
    format_csv,
    format_matrix,
    format_multi_csv,
    mfg_date_of,
    mode_of_an_entry,
    write_csv,
)
from lm19.io_utils import make_unique_path
from lm19.label_formats import MINUS_SIGN, NO_VALUE
from lm19.measurements import dated_by_its_file
from lm19.plotting.grids import grid_steps_of

log = logging.getLogger(__name__)

# ── module local constants ──
# A cell of a table that is a figure and nothing else.
_A_FIGURE = re.compile(r"[-+\N{MINUS SIGN}]?\d+(\.\d+)?")


def save_table_csv(parent: QWidget, title: str, suggested: str, rows: Sequence[Sequence[str]],
                   words: Collection[str] = ()) -> None:
    """Save a table, its header the first of the *rows*, where the user says,
    and tell how it went. The file is for a table processor of any system: by
    semicolons, marked as UTF-8, a cell without a figure empty, and a figure
    with the decimal comma that goes with the semicolon - a point made the tenth
    of May of 5.10. ``words`` - the headings of the columns of words: an ID
    "1.2" is no figure."""
    path, _ = QFileDialog.getSaveFileName(parent, title, suggested, t("csv.CSV_filter"))
    if not path:
        return
    as_written = {column for column, heading in enumerate(rows[0]) if heading in words}

    def cell(column: int, text: str) -> str:
        if text == NO_VALUE:
            return ""
        if column in as_written or not _A_FIGURE.fullmatch(text):
            return text
        return text.replace(".", ",").replace(MINUS_SIGN, "-")

    try:
        with open(path, "w", encoding="utf-8-sig", newline="") as file:
            csv.writer(file, delimiter=";").writerows(
                [cell(*one) for one in enumerate(row)] for row in rows)
    except OSError as exc:
        log.exception("Export of a table failed")
        QMessageBox.critical(parent, title, t("csv.CSV_error", error=failure_text(exc)))
    else:
        QMessageBox.information(
            parent, title, t("csv.CSV_rows_saved", count=len(rows) - 1, path=path))


# ── measured points ──

class CsvOptionsDialog(QDialog):
    """What is asked before measured points are written: how the table is laid
    out, what parts its columns and, for several measurements (``multi``),
    whether they share a file."""

    def __init__(self, parent: Optional[QWidget] = None, *, multi: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("csv.Export_CSV"))
        self.setMinimumWidth(340)

        layout = QVBoxLayout(self)
        layout.addWidget(self._build_format_box())

        separators, (self.rb_semi, self.rb_comma, self.rb_tab) = make_radio_box(
            t("csv.Separator"),
            (t("csv.Semicolon"), t("tip.CSV_semicolon")),
            (t("csv.Comma"), t("tip.CSV_comma")),
            (t("csv.Tab"), t("tip.CSV_tab")))
        layout.addWidget(separators)

        self.cb_computed = QCheckBox(t("csv.Include_computed"))
        self.cb_computed.setChecked(True)
        self.cb_computed.setToolTip(t("tip.CSV_computed"))
        layout.addWidget(self.cb_computed)
        # Computed columns are only for flat format
        self.rb_matrix.toggled.connect(
            lambda checked: self.cb_computed.setEnabled(not checked)
        )

        self.rb_single_file: Optional[QRadioButton] = None
        self.rb_separate: Optional[QRadioButton] = None
        if multi:
            files, (self.rb_single_file, self.rb_separate) = make_radio_box(
                t("csv.Multi_mode"),
                (t("csv.All_in_one"), t("tip.CSV_one_file")),
                (t("csv.Separate_files"), t("tip.CSV_separate_files")))
            layout.addWidget(files)

        layout.addWidget(ok_and_cancel(self))

    def _build_format_box(self) -> QGroupBox:
        """A flat table or a matrix, and what a matrix holds: asked for a
        matrix only."""
        box, (self.rb_flat, self.rb_matrix) = make_radio_box(
            t("csv.Format"),
            (t("csv.Flat_table"), t("tip.CSV_flat")),
            (t("csv.Matrix"), t("tip.CSV_matrix")))
        self.matrix_param_label = QLabel(t("csv.Matrix_param"))
        self.matrix_param_combo = QComboBox()
        self.matrix_param_combo.addItems(MATRIX_QUANTITIES)
        self.matrix_param_combo.setToolTip(t("tip.CSV_matrix_param"))
        self._on_format_changed(False)
        self.rb_matrix.toggled.connect(self._on_format_changed)
        box.layout().addWidget(self.matrix_param_label)
        box.layout().addWidget(self.matrix_param_combo)
        return box

    def _on_format_changed(self, matrix_checked: bool) -> None:
        self.matrix_param_label.setVisible(matrix_checked)
        self.matrix_param_combo.setVisible(matrix_checked)

    @property
    def separator(self) -> str:
        if self.rb_comma.isChecked():
            return ","
        if self.rb_tab.isChecked():
            return "\t"
        return ";"

    @property
    def is_matrix(self) -> bool:
        return self.rb_matrix.isChecked()

    @property
    def matrix_parameter(self) -> str:
        return self.matrix_param_combo.currentText()

    @property
    def include_computed(self) -> bool:
        return self.cb_computed.isChecked()

    @property
    def separate_files(self) -> bool:
        return self.rb_separate is not None and self.rb_separate.isChecked()


def _extension(separator: str) -> str:
    return ".tsv" if separator == "\t" else ".csv"


def _ask_where_to(parent: Optional[QWidget], separator: str) -> str:
    """The file the user names, with the extension of its separator; "" — none."""
    path, _ = QFileDialog.getSaveFileName(
        parent, t("csv.Export_CSV"), "",
        t("csv.TSV_filter") if separator == "\t" else t("csv.CSV_filter"))
    extension = _extension(separator)
    if path and not path.lower().endswith(extension):
        path += extension
    return path


def _as_text(entry: Dict, dlg: CsvOptionsDialog, is_triode: bool, *, tube_type: str,
             srk: Optional[Dict] = None) -> str:
    """The points of one measurement the way the dialog asks for them. A
    matrix has no place for the parameters of the tube and the scan."""
    said = {
        "tube_type": tube_type,
        "lamp_id": entry.get("lamp_id", ""),
        "section": entry.get("section"),
        "name": entry.get("name", ""),
        "timestamp": entry.get("timestamp", ""),
        "of_a_file": dated_by_its_file(entry.get("data")),
        "mfg_date": mfg_date_of(entry),
        "mode": mode_of_an_entry(entry, is_triode),
        "separator": dlg.separator,
    }
    if dlg.is_matrix:
        return format_matrix(entry["points"], parameter=dlg.matrix_parameter, **said)
    return format_csv(entry["points"], srk=srk, run=grid_steps_of(entry.get("data")),
                      include_computed=dlg.include_computed,
                      is_triode=said["mode"] == TOPOLOGY_TRIODE, **said)


def export_csv(
    parent: Optional[QWidget],
    points: List[Dict],
    tube_type: str,
    lamp_id: str = "",
    section: Optional[int] = None,
    name: str = "",
    timestamp: str = "",
    mfg_date: str = "",
    srk: Optional[Dict] = None,
    is_triode: bool = False,
    mode: Optional[str] = None,
    data: Optional[Dict] = None,
) -> None:
    """Show CSV options dialog and export single measurement. ``mode`` — the
    mode it was taken in (``None``: its points say); a true triode has no
    columns of a screen. ``data`` — the record of the measurement."""
    if not points:
        QMessageBox.warning(parent, t("csv.Export_CSV"), t("msg.Op_no_data"))
        return

    dlg = CsvOptionsDialog(parent, multi=False)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return
    path = _ask_where_to(parent, dlg.separator)
    if not path:
        return

    entry = {"points": points, "lamp_id": lamp_id, "section": section, "name": name,
             "timestamp": timestamp, "mfg_date": mfg_date, "mode": mode, "data": data}
    try:
        write_csv(path, _as_text(entry, dlg, is_triode, tube_type=tube_type, srk=srk), dlg.separator)
        QMessageBox.information(
            parent, t("csv.Export_CSV"), t("csv.CSV_saved", path=path),
        )
    except EXPORT_ERRORS as exc:
        log.exception("CSV export failed")
        QMessageBox.critical(
            parent, t("csv.Export_CSV"), t("csv.CSV_error", error=failure_text(exc)),
        )


def export_csv_multi(
    parent: Optional[QWidget],
    entries: List[Dict],
    is_triode: bool = False,
) -> None:
    """Show CSV options dialog and export multiple measurements.

    Args:
        parent: parent widget.
        entries: list of dicts with lamp_type, lamp_id, name, timestamp, points;
            ``mode`` — the mode it was taken in, where the record in ``data``
            does not say it; ``section`` — which one of a double tube.
        is_triode: omit Ug2/Ig2 columns for true triodes.
    """
    if not entries:
        QMessageBox.warning(parent, t("csv.Export_CSV"), t("msg.Op_no_data"))
        return

    dlg = CsvOptionsDialog(parent, multi=True)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return
    entries = named_apart(entries, a_file_each=dlg.separate_files)
    write = _write_a_file_each if dlg.separate_files else _write_one_file
    try:
        write(parent, entries, dlg, is_triode)
    except EXPORT_ERRORS as exc:
        log.exception("CSV multi-export failed")
        QMessageBox.critical(
            parent, t("csv.Export_CSV"), t("csv.CSV_error", error=failure_text(exc)),
        )


def _write_a_file_each(parent: Optional[QWidget], entries: List[Dict],
                       dlg: CsvOptionsDialog, is_triode: bool) -> None:
    """Each measurement that has points as a file of its own in the folder the
    user picks; one the disk refuses does not keep the others."""
    folder = QFileDialog.getExistingDirectory(parent, t("csv.Select_folder"))
    if not folder:
        return
    count = 0
    errors: List[str] = []
    for entry in entries:
        if not entry.get("points"):
            continue
        tube_type = entry.get("lamp_type", "")
        stem = safe_stem(tube_type or UNNAMED_TUBE, entry.get("lamp_id", ""),
                         section_part(entry.get("section")), entry.get("name", ""))
        path = str(make_unique_path(Path(folder) / (stem + _extension(dlg.separator))))
        data = entry.get("data")
        content = _as_text(entry, dlg, is_triode, tube_type=tube_type,
                           srk=data.get("srk") if isinstance(data, dict) else None)
        try:
            write_csv(path, content, dlg.separator)
        except OSError as exc:
            log.exception("CSV export failed for %s", path)
            errors.append(failure_text(exc))
        else:
            count += 1
    tell_what_was_written(
        parent, t("csv.Export_CSV"),
        t("csv.CSV_multi_saved", count=count, path=folder), count, errors)


def _write_one_file(parent: Optional[QWidget], entries: List[Dict],
                    dlg: CsvOptionsDialog, is_triode: bool) -> None:
    """All of them in the file the user names: a table with a column that says
    whose a row is, or their matrices one under another."""
    path = _ask_where_to(parent, dlg.separator)
    if not path:
        return
    if dlg.is_matrix:
        content = "\n".join(
            _as_text(entry, dlg, is_triode, tube_type=entry.get("lamp_type", ""))
            for entry in entries if entry.get("points"))
    else:
        content = format_multi_csv(
            entries, separator=dlg.separator,
            include_computed=dlg.include_computed,
            is_triode=is_triode,
        )
    write_csv(path, content, dlg.separator)
    QMessageBox.information(
        parent, t("csv.Export_CSV"), t("csv.CSV_saved", path=path),
    )
