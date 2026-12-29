"""Import controller — handles uTracer, CSV, CurveTraceData, and eTracer import workflows."""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Protocol, Sequence

from PySide6.QtWidgets import QFileDialog, QMessageBox, QTabWidget, QWidget

from app.config_text import first_lines
from app.exports.words import failure_text, refusal_text
from app.import_dialog import ImportMetaDialog, CsvImportDialog
from i18n_setup import t
from lm19.config import LampConfig
from lm19.io_utils import text_of_file
from lm19.label_formats import PARTS_SEPARATOR, when_text
from lm19.measurements import TIMESTAMP_SOURCE_KEY, earlier_imports, save_imported_measurement
from lm19.utracer_import import (
    UtdKindError, parse_utd, utd_to_lm19_points, guess_meta_from_filename,
)
from lm19.csv_import import (
    OwnMeasurement, comments_as_written, is_a_matrix_of_the_program, own_measurements, parse_csv)
from lm19.curvetracedata_import import (
    parse_curvetracedata_dat,
    dat_to_lm19_points,
    guess_meta_from_dat_filename,
)
from lm19.etracer_import import (
    parse_etracer_csv,
    etracer_to_lm19_points,
    guess_meta_from_etracer,
    extract_heater_from_etd,
)
from lm19.import_helpers import (
    IMPORTED_AT_KEY,
    NAMELESS_TUBE,
    OfTheScreen,
    Taken,
    date_in_columns,
    date_in_comments,
    import_topology_payload,
    moment_of,
    of_the_screen,
    screen_on_the_anode,
    taken_line,
    when_taken,
    build_utd_description,
    build_csv_description,
    build_ctd_description,
    build_etracer_description,
    grid_lacks_its_minus,
)
from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
from lm19.schema import SCHEMA_VERSION_KEY
from lm19.tube_catalog import catalogue
from lm19.tube_reference import TubeRecord, build_records, is_a_triode, tubes_called

if TYPE_CHECKING:
    from app.compare_tab import CompareTab

log = logging.getLogger(__name__)

# ── module local constants ──
_PARTS_OF_A_NAME = "_"          # what parts the name of a file


@dataclass(frozen=True)
class _Format:
    """A format of files: the title and the filter of the dialog that asks for
    one (keys of texts), what a measurement out of it says it came from, and how
    the name of its file in the store tells it."""

    title_key: str
    filter_key: str
    source: str
    source_key: str


_UTRACER = _Format('menu.Import_uTracer', 'msg.UTD_filter', "uTracer", "utd")
_CSV = _Format('menu.Import_CSV', 'msg.CSV_import_filter', "CSV", "csv")
_CURVETRACEDATA = _Format('menu.Import_CurveTraceData', 'msg.CTD_filter',
                          "CurveTraceData", "curvetracedata")
_ETRACER = _Format('menu.Import_eTracer', 'msg.eTracer_filter', "eTracer", "etracer")


@dataclass(frozen=True)
class _Read:
    """A file read: what the parser of its format gave (``parsed``), and when it
    was ``taken``."""

    path: str
    parsed: Any
    taken: Taken

    @property
    def stem(self) -> str:
        return Path(self.path).stem


class _Labels(Protocol):
    """What an imported measurement is called: as the dialog was answered, or
    as the file itself says."""

    tube_type: str
    lamp_id: str
    name: str
    description: str
    ug2_mode: str


@dataclass(frozen=True)
class _LabelsOfTheFile:
    """The labels of a measurement of a file of the program's own."""

    tube_type: str
    lamp_id: str
    name: str
    description: str
    ug2_mode: str


class ImportController:
    """Handles all measurement import workflows.

    Receives references to shared UI objects it needs; does NOT
    inherit from QObject — it's a plain helper.
    """

    def __init__(
        self,
        parent_widget: QWidget,
        compare_tab: CompareTab,
        tabs: QTabWidget,
        get_lamps: Callable[[], List[LampConfig]],
    ) -> None:
        self._parent = parent_widget
        self._compare_tab = compare_tab
        self._tabs = tabs
        self._get_lamps = get_lamps

    def _warn_skipped(self, count: int) -> None:
        """Surface parser data-loss counters to the user (failure-visibility rule:
        the parser's log WARNING alone is not a user-facing channel)."""
        if count > 0:
            QMessageBox.warning(
                self._parent, t('menu.Import'),
                t('msg.Import_rows_skipped', count=count))

    def _warn_cells_without_reading(self, count: int) -> None:
        """Say that cells of a matrix file were not taken for readings:
        the points imported are fewer than the cells of the file."""
        if count > 0:
            QMessageBox.warning(
                self._parent, t('menu.Import'),
                t('msg.Import_cells_no_reading', count=count))

    def _say_no_points(self) -> None:
        QMessageBox.warning(self._parent, t('menu.Import'), t('msg.Import_no_points'))

    def _read_chosen(self, of: _Format, parse: Callable[..., Any],
                     when: Callable[[Any], Optional[dt.datetime]]) -> Optional[_Read]:
        """The file the user chooses, as ``parse`` reads it; ``when`` — the moment
        it names itself. ``None`` — none was chosen, or it cannot be read and the
        user is told why."""
        path, _filter = QFileDialog.getOpenFileName(
            self._parent, t(of.title_key), "", t(of.filter_key))
        if not path:
            return None
        stats: Dict = {}
        try:
            parsed = parse(path, stats=stats)
            taken = when_taken(path, when(parsed))
        except UtdKindError as exc:
            log.warning("uTracer file %s not imported: %s", path, exc)
            QMessageBox.warning(self._parent, t('menu.Import'), t(
                'msg.Import_utd_other_kind', running=exc.running, stepped=exc.stepped))
            return None
        except Exception as exc:
            log.exception("Failed to import %s", path)
            QMessageBox.warning(self._parent, t('menu.Import'),
                                t('msg.Failed_to_load', error=refusal_text(exc)))
            return None
        if "skipped_rows" in stats:
            self._warn_skipped(stats["skipped_rows"])
        return _Read(path, parsed, taken)

    # ------------------------------------------------------------------
    # Public import actions (connect to menu triggers)
    # ------------------------------------------------------------------

    def import_utracer(self) -> None:
        """Import uTracer .utd measurement file."""
        # (the format has no place for a date)
        file = self._read_chosen(_UTRACER, parse_utd, lambda _parsed: None)
        if file is None:
            return
        guessed = guess_meta_from_filename(file.path)
        guessed_vs = float(guessed.get("vs", 0.0))
        cells: Dict = {}
        points = utd_to_lm19_points(file.parsed, stats=cells)
        if not points:
            self._say_no_points()
            return
        self._warn_cells_without_reading(int(cells.get("cells_without_reading", 0)))

        dlg = self._ask_what_the_file_lacks(
            self._known_of(file, guessed, build_utd_description(
                file.path, file.parsed, guessed_vs, t)),
            len(points), file.taken,
            OfTheScreen(TOPOLOGY_TRIODE_CONNECTED, voltage=True) if file.parsed["tied"]
            else of_the_screen(points, guessed_v=guessed_vs))
        if dlg is not None:
            self._finalize_import(dlg, utd_to_lm19_points(file.parsed, vs=dlg.ug2, vh=dlg.uh),
                                  _UTRACER, file.path, file.taken)

    def import_csv(self) -> None:
        """Import CSV/TSV measurement file."""
        file = self._read_chosen(
            _CSV, lambda path, stats: comments_as_written(text_of_file(Path(path))),
            lambda text: date_in_comments(text) or date_in_columns(text))
        if file is None:
            return
        text = file.parsed
        if is_a_matrix_of_the_program(text):
            QMessageBox.warning(self._parent, t('menu.Import'), t('msg.Import_is_a_matrix'))
            return
        csv_dlg = CsvImportDialog(self._parent, text=text)
        if csv_dlg.exec() != CsvImportDialog.DialogCode.Accepted:
            return
        own = own_measurements(text, csv_dlg.separator)
        if len(own) > 1:
            self._take_all_of(file.path, own, csv_dlg)
            return

        stats: Dict = {}
        points = parse_csv(text, csv_dlg.column_mapping, csv_dlg.separator,
                           stats=stats, units=csv_dlg.column_units)
        if not points:
            self._say_no_points()
            return
        self._warn_skipped(int(stats.get("skipped_rows", 0)))
        description = build_csv_description(file.path, text, t)
        if grid_lacks_its_minus(points) and self._grid_is_below_zero(points):
            for point in points:
                point["ug1"] = 0.0 - point["ug1"]       # (of a zero no "-0.0")
            description = "\n".join((description, t('import.Desc_grid_below_zero')))

        said = own[0] if own else OwnMeasurement()
        taken = when_taken(file.path, moment_of(said.taken), said.of_a_file) if said.taken else file.taken
        guessed = {key: value for key, value in (
            ("tube_type", said.tube_type), ("lamp_id", said.lamp_id), ("name", said.name)) if value}
        dlg = self._ask_what_the_file_lacks(
            self._known_of(file, guessed, description),
            len(points), taken, of_the_screen(points, said.mode or None))
        if dlg is None:
            return
        # the voltages of the dialog stand in for a reading the file does
        # not hold, and only there
        for key, value in (("ug2", dlg.ug2), ("uh", dlg.uh)):
            if value > 0:
                for p in points:
                    p.setdefault(key, value)
        self._finalize_import(dlg, points, _CSV, file.path, taken, said)

    def _grid_is_below_zero(self, points: List[Dict]) -> bool:
        """Ask it of a file whose curves say so and whose numbers do not: taken as
        written, they lie on the plots in the order the other way round."""
        written = [point["ug1"] for point in points]
        return QMessageBox.question(
            self._parent, t(_CSV.title_key),
            t('msg.Import_grid_without_minus', low=f"{min(written):g}", high=f"{max(written):g}"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes) == QMessageBox.StandardButton.Yes

    def _take_all_of(self, path: str, own: Sequence[OwnMeasurement],
                     columns: CsvImportDialog) -> None:
        """Take the measurements of a file the program has written of several:
        each under what the file says of it, on one question about them all."""
        stem = Path(path).stem
        called = self._lookup()
        entries: List[Dict] = []
        told: List[str] = []
        skipped = 0
        for said in own:
            stats: Dict = {}
            points = parse_csv("\n".join(said.lines), columns.column_mapping, columns.separator,
                               stats=stats, units=columns.column_units)
            skipped += int(stats.get("skipped_rows", 0))
            if not points:
                continue
            tubes = called(said.tube_type)
            tube_type = tubes[0].key if len(tubes) == 1 else said.tube_type
            taken = when_taken(path, moment_of(said.taken), said.of_a_file)
            screen = of_the_screen(points, said.mode or None)
            labels = _LabelsOfTheFile(
                tube_type or NAMELESS_TUBE, said.lamp_id or stem, said.name or stem,
                "\n".join((build_csv_description(path, "", t), taken_line(taken, t))),
                screen.connection_to_offer(is_a_triode(tubes[0]) if len(tubes) == 1 else None))
            entries.append(dict(labels=labels, points=points, taken=taken, said=said))
            told.append(PARTS_SEPARATOR.join(filter(None, (
                labels.tube_type, labels.lamp_id, labels.name, when_text(taken.timestamp)))))
        if not entries:
            self._say_no_points()
            return
        self._warn_skipped(skipped)
        if QMessageBox.question(
                self._parent, t(_CSV.title_key),
                t('msg.Import_several', count=len(entries), names="\n".join(first_lines(told))),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes) != QMessageBox.StandardButton.Yes:
            return
        self._show([self._saved_entry(entry["labels"], entry["points"], _CSV, path,
                                      entry["taken"], entry["said"]) for entry in entries])

    def import_curvetracedata(self) -> None:
        """Import CurveTraceData .dat measurement file."""
        file = self._read_chosen(_CURVETRACEDATA, parse_curvetracedata_dat,
                                 lambda parsed: moment_of(parsed["date_str"]))
        if file is None:
            return
        points = dat_to_lm19_points(file.parsed)
        if not points:
            self._say_no_points()
            return
        guessed = guess_meta_from_dat_filename(
            file.path, sample_name=str(file.parsed.get("sample_name", "")))
        dlg = self._ask_what_the_file_lacks(
            self._known_of(file, guessed, build_ctd_description(file.path, file.parsed, t)),
            len(points), file.taken, of_the_screen(points))
        if dlg is not None:
            self._finalize_import(dlg, dat_to_lm19_points(file.parsed, vs=dlg.ug2, vh=dlg.uh),
                                  _CURVETRACEDATA, file.path, file.taken)

    def import_etracer(self) -> None:
        """Import eTracer CSV measurement file."""
        file = self._read_chosen(_ETRACER, parse_etracer_csv, lambda parsed: parsed["taken"])
        if file is None:
            return
        points = etracer_to_lm19_points(file.parsed)
        if not points:
            self._say_no_points()
            return
        guessed = guess_meta_from_etracer(file.path, file.parsed)
        known = self._known_of(file, guessed, build_etracer_description(file.path, file.parsed, t))
        if known["vh"] == 0.0:
            # the .etd file beside it names the heater of a tube that has no card
            known["vh"] = extract_heater_from_etd(file.path, file.parsed.get("etd_file", "")) or 0.0
        # (the header of the file says how its screen was fed)
        dlg = self._ask_what_the_file_lacks(known, len(points), file.taken,
                                            of_the_screen(points, str(guessed["topology"])))
        if dlg is None:
            return
        # Re-convert with user-supplied heater voltage
        points = etracer_to_lm19_points(file.parsed, vh=dlg.uh)
        # A file of a triode holds no screen: a voltage set in the dialog
        # is the one the user says the screen stood at
        if dlg.ug2 > 0:
            for p in points:
                p.setdefault("ug2", dlg.ug2)
        self._finalize_import(dlg, points, _ETRACER, file.path, file.taken)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _lookup(self) -> Callable[[str], List[TubeRecord]]:
        """What a name of a tube stands for among the cards of the tester and
        the tubes of the reference."""
        records = build_records(self._get_lamps(), catalogue())
        return lambda name: tubes_called(name, records, catalogue().search)

    def _ask_what_the_file_lacks(self, defaults: Dict, point_count: int, taken: Taken,
                                 screen: OfTheScreen) -> Optional[ImportMetaDialog]:
        """The dialog of what the file does not say, filled with what is
        known; ``None`` — the import was given up in it."""
        dlg = ImportMetaDialog(
            self._parent, point_count=point_count, taken=taken, screen=screen,
            tubes_called=self._lookup(),
            defaults={**defaults, "description": "\n".join(
                (str(defaults["description"]), taken_line(taken, t)))})
        return dlg if dlg.exec() == ImportMetaDialog.DialogCode.Accepted else None

    def _known_of(self, file: _Read, guessed: Dict, description: str) -> Dict:
        """What the dialog opens with: what the name of the file and the file
        itself say (``guessed``), else its name."""
        known = self._import_defaults_from_stem(
            file.stem, guessed_type=guessed.get("tube_type"),
            guessed_vs=guessed.get("vs", 0.0))
        return {**known, "description": description,
                **{key: str(guessed[key]) for key in ("lamp_id", "name") if key in guessed}}

    def _import_defaults_from_stem(
        self,
        stem: str,
        *,
        guessed_type: Optional[str] = None,
        guessed_vs: float = 0.0,
    ) -> Dict:
        """What the dialog opens with. The type is the tube the guess begins
        with, where it is one of the reference: ``EL84_L1`` is of an EL84."""
        guess = (guessed_type or stem).strip()
        called = self._lookup()
        parts = guess.split(_PARTS_OF_A_NAME)
        beginnings = (_PARTS_OF_A_NAME.join(parts[:count]) for count in range(len(parts), 0, -1))
        tube_type, tubes = next(((name, rows) for name in beginnings if (rows := called(name))),
                                (guess, []))
        lamp = tubes[0].lamp if len(tubes) == 1 else None
        return {
            "tube_type": tubes[0].key if len(tubes) == 1 else tube_type or NAMELESS_TUBE,
            "lamp_id": stem,
            "name": stem,
            "vs": float(guessed_vs or 0.0),
            "vh": float(lamp.uh) if lamp is not None else 0.0,
        }

    def _finalize_import(self, labels: _Labels, points: List[Dict], of: _Format, path: str,
                         taken: Taken, said: OwnMeasurement = OwnMeasurement()) -> None:
        """Common tail for all import workflows: save and display."""
        self._show([self._saved_entry(labels, points, of, path, taken, said)])

    def _show(self, entries: List[Dict]) -> None:
        self._compare_tab.add_imported_entries(entries)
        self._tabs.setCurrentWidget(self._compare_tab)

    def _saved_entry(self, labels: _Labels, points: List[Dict], of: _Format, path: str,
                     taken: Taken, said: OwnMeasurement) -> Dict:
        """An imported measurement as Compare takes it, saved into the store.
        ``said`` — what a file of the program's own says of it besides."""
        if labels.ug2_mode == TOPOLOGY_TRIODE_CONNECTED:
            screen_on_the_anode(points)
        imported_measurement = {
            "tube_type": labels.tube_type,
            "lamp_id": labels.lamp_id,
            "timestamp": taken.timestamp,
            TIMESTAMP_SOURCE_KEY: taken.source,
            IMPORTED_AT_KEY: dt.datetime.now().isoformat(timespec="seconds"),
            "name": labels.name,
            "description": labels.description,
            "points": points,
            "source": of.source,
            "source_file": path,
        }
        imported_measurement.update(import_topology_payload(labels.ug2_mode))
        if said.section is not None:
            imported_measurement["scan"]["an"] = said.section
        if said.run is not None:
            imported_measurement["scan"]["ug1"] = said.run.range_of(p["ug1"] for p in points)
        if said.mfg_date:
            imported_measurement["mfg_date"] = said.mfg_date
        entry = {
            "lamp_type": labels.tube_type,
            "lamp_id": labels.lamp_id,
            "timestamp": imported_measurement["timestamp"],
            "name": labels.name,
            "mfg_date": said.mfg_date,
            "points": points,
            "data": imported_measurement,
        }
        try:
            # (what is done to the measurement in Compare goes into its file)
            entry["path"] = str(save_imported_measurement(
                labels.tube_type, labels.lamp_id, imported_measurement,
                source=of.source_key, source_stem=Path(path).stem,
                in_place_of=self._to_be_replaced(imported_measurement),
            ))
        except (OSError, ValueError) as exc:
            log.exception("Failed to auto-save imported %s measurement", of.source)
            QMessageBox.warning(
                self._parent, t('menu.Import'),
                t('msg.Import_autosave_failed', error=failure_text(exc)),
            )
        return entry

    def _to_be_replaced(self, measurement: Dict) -> Optional[Path]:
        """The file of an earlier import this one takes the place of; ``None``
        where there is none, or the user keeps both. One that differs is asked
        about: points may have been cleaned out of it in Compare, and the file
        may hold another run by now. (Of several, kept side by side, the one that
        is the same: asked about the first of them and told "yes", it was written
        over by the second copy of another.)"""
        found = earlier_imports(measurement)
        if not found:
            return None
        changing = {IMPORTED_AT_KEY, SCHEMA_VERSION_KEY}       # they say nothing of the tube

        def of_the_tube(record: Dict) -> Dict:
            return {key: value for key, value in record.items() if key not in changing}

        for path, before in found:
            if of_the_tube(before) == of_the_tube(measurement):
                return path
        # Else the one with the same readings - a file copied has a date of its
        # own - or the last one that came.
        alike = [one for one in found if one[1].get("points") == measurement["points"]]
        path, _before = max(alike or found, key=lambda one: (str(one[1].get(IMPORTED_AT_KEY, "")), one[0].name))
        keep_both = QMessageBox.question(
            self._parent, t('menu.Import'),
            t('msg.Import_again', name=PARTS_SEPARATOR.join(filter(None, (
                measurement["tube_type"], measurement["lamp_id"], measurement["name"]))),
              file=path.name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes
        return None if keep_both else path
