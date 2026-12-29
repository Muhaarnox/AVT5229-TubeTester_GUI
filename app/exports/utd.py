"""Measured points as files of the uTracer (``.utd``): one tube at one screen
voltage in each."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from app.exports.words import failure_text
from app.ui_theme import STYLE_MUTED_SMALL
from app.widget_factory import make_radio_box, ok_and_cancel
from i18n_setup import t
from lm19.constants import SCREEN_ON_ANODE_TOLERANCE_V
from lm19.io_utils import make_unique_path
from lm19.label_formats import tracked_screen_text, warned
from lm19.plotting.grids import tracking_offset
from lm19.utracer_export import (
    STAT_POINTS_LEFT_OUT,
    UTD_OUTPUT,
    UTD_TRANSFER,
    UtdFile,
    format_utd,
    utd_filename,
    utd_files,
    utd_matrix_shape,
)

log = logging.getLogger(__name__)

# ── module local constants ──
_EXTENSION = ".utd"
# What a file may not be written for: the disk, or points that make no matrix.
_UTD_ERRORS = (OSError, ValueError)


class UtdExportDialog(QDialog):
    """Dialog for uTracer .utd export options."""

    def __init__(self, parent: Optional[QWidget] = None, *, n_ua: int = 0, n_ug1: int = 0,
                 note: str = "") -> None:
        """``note``: what an export of more than one file is going to
        write — said before the export is confirmed."""
        super().__init__(parent)
        self.setWindowTitle(t("utd.Export_title"))
        self.setMinimumWidth(360)

        layout = QVBoxLayout(self)
        curves, (self.rb_output, self.rb_transfer) = make_radio_box(
            t("utd.Format"),
            (t("utd.Output_curves"), t("tip.UTD_output")),
            (t("utd.Transfer_curves"), t("tip.UTD_transfer")))
        self.matrix_info = QLabel()
        self._n_ua = n_ua
        self._n_ug1 = n_ug1
        self._update_matrix_info()
        curves.layout().addWidget(self.matrix_info)
        self.rb_output.toggled.connect(lambda _: self._update_matrix_info())
        layout.addWidget(curves)

        self.files_note = QLabel(note)
        self.files_note.setWordWrap(True)
        self.files_note.setVisible(bool(note))
        layout.addWidget(self.files_note)

        warn = QLabel(t("utd.Vs_Vh_warning"))
        warn.setWordWrap(True)
        warn.setStyleSheet(STYLE_MUTED_SMALL)
        layout.addWidget(warn)

        layout.addWidget(ok_and_cancel(self))

    def _update_matrix_info(self) -> None:
        if self.rb_output.isChecked():
            rows, cols = self._n_ua, self._n_ug1
            self.matrix_info.setText(
                t("utd.Matrix_info", rows=rows, cols=cols,
                  x="Va", step="Vg"))
        else:
            rows, cols = self._n_ug1, self._n_ua
            self.matrix_info.setText(
                t("utd.Matrix_info", rows=rows, cols=cols,
                  x="Vg", step="Va"))

    @property
    def fmt(self) -> str:
        return UTD_OUTPUT if self.rb_output.isChecked() else UTD_TRANSFER


@dataclass
class UtdWritten:
    """What an export of .utd files wrote: the files, how many of
    their cells hold no reading (the format writes those as zero), and
    how many measured points their matrices do not hold (a point at an
    anode voltage of a single curve has no row of its own)."""

    paths: List[str] = field(default_factory=list)
    holes: int = 0
    cells: int = 0
    left_out: int = 0

    def holes_text(self) -> str:
        """The lines about cells without a reading and about points
        that are not in the files; empty with neither."""
        text = ""
        if self.holes:
            # a zero written where nothing was measured must be visible
            text += "\n" + warned(t("utd.Export_holes", count=str(self.holes),
                                    total=str(self.cells)))
        if self.left_out:
            # and so must a measured point the file does not carry
            text += "\n" + warned(t("utd.Export_left_out",
                                    count=str(self.left_out)))
        return text


@dataclass(frozen=True)
class UtdSource:
    """One measurement of a .utd export: its points, what the names of
    its files start with, and the mode its run recorded (``None`` — the
    points say)."""

    stem: str
    points: List[Dict]
    recorded_mode: Optional[str] = None


def _utd_files_note(per_source: Sequence[Sequence[UtdFile]]) -> str:
    """What an export of more than one file writes; empty for one."""
    count = sum(len(files) for files in per_source)
    if count <= 1:
        return ""
    if len(per_source) > 1:
        return t("utd.Per_measurement_files", count=count)
    return t("utd.Per_screen_files", count=count,
             levels=", ".join(f"{item.screen_v:.0f}"
                              for item in per_source[0]))


def utd_dialog_for(
    parent: Optional[QWidget], per_source: Sequence[Sequence[UtdFile]],
) -> UtdExportDialog:
    """The options dialog of an export — ``per_source`` holds the files
    of each measurement: the size of the largest matrix, and the note
    when there is more than one file."""
    shapes = [utd_matrix_shape(item.points)
              for files in per_source for item in files]
    return UtdExportDialog(
        parent,
        n_ua=max((shape[0] for shape in shapes), default=0),
        n_ug1=max((shape[1] for shape in shapes), default=0),
        note=_utd_files_note(per_source))


def write_utd(path: Path, points: List[Dict], fmt: str,
              written: UtdWritten) -> None:
    """Write one .utd file and note it in ``written``."""
    stats: Dict[str, int] = {}
    content = format_utd(points, fmt=fmt, stats=stats)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    written.paths.append(str(path))
    written.holes += stats.get("utd_matrix_holes", 0)
    written.cells += stats.get("utd_matrix_cells", 0)
    written.left_out += stats.get(STAT_POINTS_LEFT_OUT, 0)


def write_utd_files(folder: Path, stem: str, files: Sequence[UtdFile],
                    fmt: str, written: UtdWritten) -> None:
    """Write the files of one measurement into ``folder``, each named
    by its screen voltage; a file already there is not overwritten."""
    for item in files:
        path = make_unique_path(folder / utd_filename(stem, item.screen_v))
        write_utd(path, item.points, fmt, written)


_Files = Sequence[Tuple[UtdSource, List[UtdFile]]]      # those of each measurement


def export_utd_measurements(
    parent: Optional[QWidget], sources: Sequence[UtdSource],
) -> None:
    """Show UTD options dialog and export measurements, each on its
    own: a .utd file holds one tube at one screen voltage, so nothing
    is merged. One file in all goes where the user names it; more go
    into a folder, named by measurement and screen voltage."""
    title = t("utd.Export_title")
    per_source = [(source, utd_files(source.points, source.recorded_mode))
                  for source in sources]
    per_source = [(source, files) for source, files in per_source if files]
    if not per_source:
        QMessageBox.warning(parent, title, t("msg.Op_no_data"))
        return

    dlg = utd_dialog_for(parent, [files for _, files in per_source])
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return

    written = UtdWritten()
    errors: List[str] = []
    alone = sum(len(files) for _, files in per_source) == 1
    write = _write_the_one_file if alone else _write_into_a_folder
    said = write(parent, per_source, dlg.fmt, written, errors)
    if not said:
        return
    if not written.paths:
        QMessageBox.critical(
            parent, title, t("utd.Export_error", error="\n".join(errors)))
        return
    said += written.holes_text() + _screens_not_told_of(per_source)
    if errors:
        # some files were written and some were not: say both
        said += "\n\n" + warned(t("utd.Export_error", error="\n".join(errors)))
    QMessageBox.information(parent, title, said)


def _screens_not_told_of(per_source: _Files) -> str:
    """The line about screens that went along with the anode at a distance: the
    format has no place for it, and read back, the scan is one of a tube with
    its screen at the anode or at one voltage. Empty with none such."""
    offsets = [tracking_offset(files[0].points) for _source, files in per_source if files[0].screen_v is None]
    apart = sorted({tracked_screen_text(offset) for offset in offsets
                    if offset is not None and abs(offset) > SCREEN_ON_ANODE_TOLERANCE_V})
    return "\n" + warned(t("utd.Export_screen_by_the_anode", screen=", ".join(apart))) if apart else ""


def _write_the_one_file(parent: Optional[QWidget], per_source: _Files, fmt: str,
                        written: UtdWritten, errors: List[str]) -> str:
    """The one file of an export, where the user names it; what is said of it
    — "" where the user named none."""
    source, files = per_source[0]
    path, _ = QFileDialog.getSaveFileName(
        parent, t("utd.Export_title"), utd_filename(source.stem, files[0].screen_v),
        t("msg.UTD_filter"),
    )
    if not path:
        return ""
    if not path.lower().endswith(_EXTENSION):
        path += _EXTENSION
    try:
        write_utd(Path(path), files[0].points, fmt, written)
    except _UTD_ERRORS as exc:
        log.exception("UTD export failed")
        errors.append(failure_text(exc))
    return t("utd.Export_saved", path=path)


def _write_into_a_folder(parent: Optional[QWidget], per_source: _Files, fmt: str,
                         written: UtdWritten, errors: List[str]) -> str:
    """The files of an export of more than one, in the folder the user picks;
    what is said of them — "" where the user picked none."""
    folder = QFileDialog.getExistingDirectory(parent, t("utd.Export_title"))
    if not folder:
        return ""
    for source, files in per_source:
        try:
            write_utd_files(Path(folder), source.stem, files, fmt, written)
        except _UTD_ERRORS as exc:
            log.exception("UTD export failed for %s", source.stem)
            errors.append(f"{source.stem}: {failure_text(exc)}")
    said = t("utd.Export_multi_saved", count=len(written.paths), path=folder)
    return said + "\n" + "\n".join(Path(p).name for p in written.paths)
