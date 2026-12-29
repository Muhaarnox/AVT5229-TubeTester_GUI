"""Files the measurements of the Compare tab come from and go to: the store of the
program, files from elsewhere, a folder of the user."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PySide6.QtWidgets import QFileDialog, QMessageBox, QPushButton

from app.compare_table import CompareTable
from app.config_text import mark_what_was_not_read, not_read_text, tell_of_the_folders
from app.export_manager import failure_text, refusal_text, tell_what_was_written
from i18n_setup import t
from lm19.data_paths import MEASUREMENTS_KEY
from lm19.io_utils import (
    FILE_ITEM_NOT_A_RECORD, FILE_NOT_A_RECORD, FileNotTaken, make_unique_path, read_json, write_json,
)
from lm19.measurements import (
    list_measurement_entries, measurement_filename, measurement_files_not_read, measurement_folder, take_the_file,
)

log = logging.getLogger(__name__)

# What stood in a row, and what does.
Replaced = List[Tuple[Dict, Dict]]


def external_entries(data: object, path: str) -> List[Dict]:
    """Table entries of an external JSON file — one measurement or a
    list of them. Anything else raises ``FileNotTaken``, and so does a
    measurement whose points cannot be read: a file is not taken in
    part."""
    if isinstance(data, dict):
        return [_entry_of(data, path)]
    if not isinstance(data, list) or not data:
        raise FileNotTaken(f"it holds no measurement: {type(data).__name__}", FILE_NOT_A_RECORD)
    for number, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise FileNotTaken(f"item {number} of the list is no measurement",
                               FILE_ITEM_NOT_A_RECORD, item=number)
    return [_entry_of(item, path, index) for index, item in enumerate(data)]


def _entry_of(data: Dict, path: str, index: Optional[int] = None) -> Dict:
    file_stem = Path(path).stem
    name = str(data.get("name") or file_stem)
    if index is not None:
        name = f"{name} #{index + 1}"
    # the entry and the file data it keeps show the same points
    take_the_file(data)
    return {
        # a label the file leaves empty is as good as none
        "lamp_type": str(data.get("tube_type")
                         or t("import.Default_tube_type")),
        "lamp_id": str(data.get("lamp_id") or file_stem),
        "timestamp": str(data.get("timestamp") or ""),
        "name": name,
        "points": data["points"],
        "data": data,
        # where the entry came from: a file loaded again replaces it
        "source": (str(Path(path).resolve()), index or 0),
        # a file that names no tube type may be paired with any
        "type_unknown": not data.get("tube_type"),
    }


class CompareFiles:
    """What is read becomes rows of the table, and is shown there: what a filter
    would hide of it reads as a file that did not load."""

    def __init__(self, rows: CompareTable) -> None:
        self._rows = rows
        self.reload_btn = QPushButton(t('compare.Reload_measurements'))
        self.reload_btn.setToolTip(t('tip.Compare_reload'))
        self.reload_btn.clicked.connect(self._on_reload_clicked)

    # ── the store of the program ──

    def _on_reload_clicked(self) -> None:
        self.reload()
        left_out = measurement_files_not_read(self._rows.entries)
        if left_out:
            QMessageBox.warning(self._rows.table, t('msg.Load'), not_read_text(left_out))

    def reload(self) -> None:
        """The store read again. What is no part of it stays, with its ticks and
        its match: rows of external files were gone with this button, and a scan
        the disk had refused, which was nowhere else."""
        before = {str(entry["path"]): entry for entry in self._rows.entries if entry.get("path")}
        store = measurement_folder()
        self._rows.entries = [
            *list_measurement_entries(),
            *(entry for entry in self._rows.entries
              if not entry.get("path") or not Path(entry["path"]).is_relative_to(store))]
        mark_what_was_not_read(self.reload_btn, t('compare.Reload_measurements'), t('tip.Compare_reload'),
                               measurement_files_not_read(self._rows.entries))
        self._rows.render([(before[str(entry.get("path"))], entry) for entry in self._rows.entries
                           if str(entry.get("path")) in before])
        tell_of_the_folders(self._rows.table, MEASUREMENTS_KEY)

    # ── files from elsewhere ──

    def load_a_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self._rows.table,
            t('compare.Open_measurement_JSON'),
            "",
            t('msg.JSON_filter'),
        )
        if not path:
            return
        try:
            entries = external_entries(read_json(Path(path)), path)
        except Exception as exc:
            # (a file of anybody's may hold what no reader of it foresaw)
            log.exception("Failed to load compare file %s", path)
            QMessageBox.warning(self._rows.table, t('msg.Load'),
                                t('msg.Failed_to_load', error=refusal_text(exc)))
            return
        standing = {id(entry) for entry in self._rows.entries}
        replaced = self._take(entries)
        standing |= {id(now) for _before, now in replaced}
        self._show(entries, replaced)
        # (a file loaded again keeps the ticks its rows had)
        self._rows.tick([entry for entry in self._rows.entries if id(entry) not in standing])

    def load_a_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self._rows.table, t('compare.Open_measurements_folder'), "")
        if not folder:
            return
        entries: List[Dict] = []
        not_read: List[str] = []
        for path in sorted(Path(folder).glob("*.json")):
            try:
                entries.extend(external_entries(read_json(path), str(path)))
            except Exception:
                # (whatever one of them holds, the others are taken)
                log.warning("Failed to load %s", path, exc_info=True)
                not_read.append(path.name)
        if not_read:
            QMessageBox.warning(self._rows.table, t('msg.Load'), not_read_text(not_read))
        if entries:
            self._show(entries, self._take(entries))
        elif not not_read:
            QMessageBox.warning(self._rows.table, t('msg.Load'), t('msg.No_JSON_in_folder'))

    def _take(self, entries: Sequence[Dict]) -> Replaced:
        """Put the entries of external files into the table.

        A file loaded again replaces what it gave before — each of its
        measurements keeps its row, and a measurement the file no longer
        holds leaves — instead of adding a second row for the same
        measurement. One that reads as it did stays the one it was, with
        its place in a match."""
        loaded = {entry["source"] for entry in entries}
        files = {path for path, _index in loaded}
        rows = self._rows.entries = [
            old for old in self._rows.entries
            if old.get("source") is None or old["source"][0] not in files
            or old["source"] in loaded]
        place = {old["source"]: at for at, old in enumerate(rows) if old.get("source") is not None}
        replaced: Replaced = []
        for entry in entries:
            at = place.get(entry["source"])
            if at is None:
                rows.append(entry)
            elif rows[at] != entry:
                replaced.append((rows[at], entry))
                rows[at] = entry
        return replaced

    def add_imported(self, entries: List[Dict]) -> None:
        """Add pre-built entries (from Import menu), ticked and drawn: what has
        just been brought in is what is to be looked at. One written into the
        file of an earlier import takes its row."""
        rows = {str(old["path"]): at for at, old in enumerate(self._rows.entries) if old.get("path")}
        replaced: Replaced = []
        for entry in entries:
            at = rows.get(str(entry.get("path")))
            if at is None:
                self._rows.entries.append(entry)
            else:
                replaced.append((self._rows.entries[at], entry))
                self._rows.entries[at] = entry
        self._show(entries, replaced)
        self._rows.tick(entries)

    def _show(self, entries: Sequence[Dict], replaced: Replaced) -> None:
        """Draw the table with the rows the user has just brought in, in
        sight. ``replaced`` — the rows that are now another measurement: such a
        one keeps its tick and its colour (and the plot hears of the table that
        has been drawn: it shows none that is not there any more)."""
        self._rows.render(replaced)
        self._rows.bring_into_sight(entries)

    # ── a folder of the user ──

    def save_the_ticked(self) -> None:
        parent, title = self._rows.table, t('compare.Save_selected')
        records = [entry["data"] for entry in self._rows.ticked() if isinstance(entry.get("data"), dict)]
        if not records:
            QMessageBox.warning(parent, title, t('compare.Nothing_checked'))
            return
        target = QFileDialog.getExistingDirectory(parent, t('compare.Select_export_folder'), "")
        if not target:
            return
        saved = 0
        errors: List[str] = []
        for data in records:
            path = make_unique_path(Path(target) / measurement_filename(data))
            try:
                write_json(path, data)
                saved += 1
            except OSError as exc:
                log.exception("A checked measurement was not saved into %s", target)
                errors.append(failure_text(exc))
        tell_what_was_written(parent, t('msg.Export'), t('msg.Saved_measurements', count=saved), saved, errors)
