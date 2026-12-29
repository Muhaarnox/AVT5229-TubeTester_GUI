"""The files and the documents the Compare tab makes of the measurements ticked
in it: tables, uTracer and SPICE files, reports."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QLabel, QMessageBox, QRadioButton, QVBoxLayout, QWidget,
)

from app.export_manager import (
    EXPORT_ERRORS,
    UtdSource,
    export_csv_multi,
    export_pdf,
    export_spice,
    export_utd_measurements,
    failure_text,
    measurement_stems,
    tell_what_was_written,
    utd_stems,
)
from app.health_history import connection_word
from app.report_sections import (
    SECTION_CMP_PLOT,
    SECTION_DISTORTION,
    SECTION_NOMINAL,
    SECTION_PLOT_CURVES,
    SECTION_PLOT_TRANSFER,
    SECTION_QUALITY,
    SECTION_SCAN_SETTINGS,
    SECTION_SRK,
)
from i18n_setup import t
from lm19.constants import TOPOLOGY_PENTODE
from lm19.csv_export import mfg_date_of
from lm19.io_utils import make_unique_path
from lm19.measurements import get_ug2_mode, is_entry_triode, section_of_two
from lm19.plotting.grids import grid_steps_of

if TYPE_CHECKING:
    from app.compare_table import CompareTable
    from lm19.app_config import AppConfig
    from lm19.config import LampConfig
    from lm19.plot_look import ViewDefaults

log = logging.getLogger(__name__)

# ── module local constants ──
# Why a report of here has no distortion: there is no stage, nor a working line
# to switch on for one.
_NO_STAGE_HERE = "report.Na_stage_elsewhere"
# What is made of several measurements: one file of them all, or one of each.
MULTI_COMBINED = "combined"
MULTI_SEPARATE = "separate"
_UNKNOWN_TUBE = "unknown"
_DIALOG_WIDTH = 320


def _data_of(entry: Dict) -> Optional[Dict]:
    data = entry.get("data")
    return data if isinstance(data, dict) else None


def _tube_of(entry: Dict) -> str:
    return entry.get("lamp_type", _UNKNOWN_TUBE)


class CompareExports:
    """An export of each kind, of whatever is ticked at that moment: of one
    measurement, of several in one file, or of each into a folder."""

    def __init__(self, parent: QWidget, rows: CompareTable, lamp_of: Callable[[Dict], Optional[LampConfig]],
                 get_app_config: Callable[[], AppConfig], get_view: Callable[[], ViewDefaults]) -> None:
        """*lamp_of* - the card of the tube of a measurement; *get_view* - what
        the user chose in the "View" window, which the pictures drawn for the
        documents follow."""
        self._parent = parent
        self._rows = rows
        self._lamp_of = lamp_of
        self._get_app_config = get_app_config
        self._get_view = get_view

    def _ticked(self, title: str) -> List[Dict]:
        """The measurements to write; none are told of."""
        entries = self._rows.ticked()
        if not entries:
            QMessageBox.warning(self._parent, title, t('compare.Nothing_checked'))
        return entries

    # ── one file of them all, or one of each ──

    def _ask_multi_mode(self, title: str, combined_label: Optional[str] = None,
                        combined_tip: Optional[str] = None) -> Optional[str]:
        """Ask user: combined or separate export; None - neither.
        ``combined_label`` — what one file of all
        the measurements is for this kind of export, when it is not a
        merge of their data, and ``combined_tip`` — what it is for."""
        dlg = QDialog(self._parent)
        dlg.setWindowTitle(title)
        dlg.setMinimumWidth(_DIALOG_WIDTH)
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel(t('compare.Multi_export_prompt')))
        rb_combined = QRadioButton(
            combined_label or t('compare.Multi_combined'))
        rb_combined.setToolTip(combined_tip or t('tip.Multi_combined'))
        rb_separate = QRadioButton(t('compare.Multi_separate'))
        rb_separate.setToolTip(t('tip.Multi_separate'))
        rb_combined.setChecked(True)
        layout.addWidget(rb_combined)
        layout.addWidget(rb_separate)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return MULTI_SEPARATE if rb_separate.isChecked() else MULTI_COMBINED

    def _dispatch(
        self,
        title: str,
        on_single: Callable[[Dict], None],
        on_combined: Callable[[List[Dict]], None],
        on_separate: Callable[[List[Dict]], None],
        *,
        combined_label: Optional[str] = None,
        combined_tip: Optional[str] = None,
        combined_merges: bool = True,
    ) -> None:
        """What is ticked, asked of how to write several. ``combined_merges`` —
        one file of all the measurements
        merges their data into one tube (the default): measurements of
        different modes cannot be merged and those of different types
        are asked about. An export that keeps every measurement apart
        in its one file says False and names that file itself
        (``combined_label``, ``combined_tip``)."""
        entries = self._ticked(title)
        if len(entries) == 1:
            on_single(entries[0])
        if len(entries) < 2:
            return
        mode = self._ask_multi_mode(title, combined_label, combined_tip)
        if mode == MULTI_SEPARATE:
            on_separate(entries)
        elif mode == MULTI_COMBINED and (not combined_merges or self._may_be_merged(entries, title)):
            on_combined(entries)

    def _may_be_merged(self, entries: List[Dict], title: str) -> bool:
        """A combined export
        blindly concatenates points and labels them with entries[0]'s
        type/mode. Mixed ug2_mode → BLOCK (physically incompatible
        surfaces, no valid merge exists); mixed lamp_type → warn with the
        breakdown + Yes/No (deliberate analog merges like 6P14P ~ EL84
        stay possible). Returns True to proceed."""
        def told(counter: Counter) -> str:
            return ", ".join(f"{name} ({n})" for name, n in counter.most_common())

        modes = Counter(map(get_ug2_mode, entries))
        if len(modes) > 1:
            log.warning("Combined export blocked — mixed Ug2 modes: %s", told(modes))
            in_words: Counter = Counter()
            for mode, count in modes.items():
                in_words[connection_word(mode)] += count
            QMessageBox.warning(self._parent, title, t('msg.Combined_mixed_modes', modes=told(in_words)))
            return False
        types = Counter(str(_tube_of(entry)) for entry in entries)
        if len(types) == 1:
            return True
        log.warning("Combined export mixes lamp types: %s", told(types))
        return QMessageBox.question(
            self._parent, title,
            t('msg.Combined_mixed_types', types=told(types), name=str(_tube_of(entries[0]))),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes

    def _each_into_a_folder(
        self,
        entries: List[Dict],
        title: str,
        ext: str,
        export_fn: Callable[[Dict, List[Dict], str], Optional[str]],
    ) -> None:
        """Pick a folder, export each entry, report.
        What *export_fn* returns is what the user is told of that file."""
        folder = QFileDialog.getExistingDirectory(self._parent, title)
        if not folder:
            return
        count = 0
        errors: List[str] = []
        notes: List[str] = []
        for entry, stem in zip(entries, measurement_stems(entries, self._lamp_of)):
            points = entry.get("points", [])
            if not points:
                continue
            path = str(make_unique_path(Path(folder) / (stem + ext)))
            try:
                told = export_fn(entry, points, path)
                count += 1
                if told:
                    notes.append(f"{Path(path).name}: {told}")
            except EXPORT_ERRORS as exc:
                log.exception("Batch export failed for %s", stem + ext)
                errors.append(f"{stem + ext}: {failure_text(exc)}")
        msg = t('compare.Export_batch_done', count=count, path=folder)
        if notes:
            msg += "\n\n" + "\n".join(notes)
        tell_what_was_written(self._parent, title, msg, count, errors)

    # ── tables and uTracer files ──

    def csv(self) -> None:
        """Export checked measurements as CSV via options dialog."""
        entries = self._ticked(t('csv.Export_CSV'))
        if entries:
            export_csv_multi(parent=self._parent, is_triode=all(map(is_entry_triode, entries)), entries=[
                {**entry, "section": section_of_two(entry, getattr(self._lamp_of(entry), "anodes", 1))}
                for entry in entries])

    def utd(self) -> None:
        """Export checked measurements as uTracer .utd files. A file
        holds one tube at one screen voltage: several measurements are
        written each on its own, never merged into one matrix."""
        entries = self._ticked(t('utd.Export_title'))
        if entries:
            export_utd_measurements(self._parent, [
                UtdSource(stem=stem, points=entry.get("points", []), recorded_mode=get_ug2_mode(entry))
                for stem, entry in zip(utd_stems(entries, self._lamp_of), entries)])

    # ── SPICE models ──

    def spice(self) -> None:
        """Export SPICE model from checked measurements."""
        self._dispatch(t('msg.Spice_export'), self._spice_of_one, self._spice_of_all, self._spice_of_each)

    def _spice_of_one(self, entry: Dict) -> None:
        export_spice(parent=self._parent, points=entry.get("points", []), tube_type=_tube_of(entry),
                     topology=get_ug2_mode(entry), mfg_date=mfg_date_of(entry))

    def _spice_of_all(self, entries: List[Dict]) -> None:
        points = [point for entry in entries for point in entry.get("points", [])]
        if not points:
            QMessageBox.warning(self._parent, t('msg.Spice_export'), t('msg.Spice_no_data'))
            return
        # entries[0] is the representative for the type and the mode;
        # a date is of one lamp: the file has it where all share it
        dates = set(map(mfg_date_of, entries))
        export_spice(parent=self._parent, points=points, tube_type=_tube_of(entries[0]),
                     topology=get_ug2_mode(entries[0]), mfg_date=dates.pop() if len(dates) == 1 else "")

    def _spice_of_each(self, entries: List[Dict]) -> None:
        """Fit and save a separate .sub for each entry into a folder."""
        from lm19.spice_export import fit_and_export_spice
        from app.export_manager import ask_spice_model, spice_file_notes

        model_type = ask_spice_model(self._parent, own_screen=any(
            get_ug2_mode(entry) == TOPOLOGY_PENTODE for entry in entries))
        if model_type is None:
            return

        def write(entry: Dict, points: List[Dict], path: str) -> str:
            tube = _tube_of(entry)
            # the subcircuit is called after its file: two lamps of one type
            # in one schematic may not have one name
            result = fit_and_export_spice(path, Path(path).stem, points,
                                          topology=get_ug2_mode(entry),
                                          model_type=model_type, mfg_date=mfg_date_of(entry),
                                          reference=tube)
            return "\n".join(spice_file_notes(result, tube, own_capacitances=False))

        self._each_into_a_folder(entries, t('msg.Spice_export'), ".sub", write)

    # ── reports ──

    def pdf(self) -> None:
        """Export PDF report for checked measurements. Several
        in one document are compared, not
        merged: tubes of different types and modes may stand together."""
        self._dispatch(
            t('msg.Export_PDF'), self._report_of_one, self._report_of_all, self._report_of_each,
            combined_label=t('compare.Multi_comparative'),
            combined_tip=t('tip.Multi_comparative'),
            combined_merges=False)

    def _curves_pictured(self, entry: Dict, points: List[Dict], mode: str) -> QPixmap:
        """The curves of one measurement, drawn for its report: of the mode it
        was taken in, and none of another lamp."""
        from app.export_manager import render_points_pixmap

        return render_points_pixmap(
            points, title=str(entry.get("lamp_id", "")), view=self._get_view(),
            own_screen=mode == TOPOLOGY_PENTODE, run=grid_steps_of(_data_of(entry)))

    def _report_of_one(self, entry: Dict) -> None:
        data, points, mode = _data_of(entry), entry.get("points", []), get_ug2_mode(entry)
        export_pdf(
            parent=self._parent, points=points,
            tube_type=_tube_of(entry),
            lamp_id=entry.get("lamp_id", ""),
            lamp=self._lamp_of(entry), srk_results=[data["srk"]] if data and data.get("srk") else [],
            # (the plot of the tab is drawn for the window)
            plot_widget=None,
            draw_curves=lambda: self._curves_pictured(entry, points, mode),
            mfg_date=mfg_date_of(entry),
            config=self._get_app_config(),
            scan_meta=data,
            mode=mode,
            why_no_stage=_NO_STAGE_HERE,
        )

    def _report_of_all(self, entries: List[Dict]) -> None:
        """Several measurements as ONE comparative report: a row of its
        table per measurement, each scored against the catalogue values
        of its own tube in its own mode, and the curves of all of them
        on one plot."""
        from app.compare_report import (
            build_comparison_fragments,
            compared_measurement,
            generate_comparison_pdf,
            overlay_members,
        )
        from app.report_sections import COMPARISON_SECTIONS
        from app.export_manager import render_group_overlay_pixmap
        from app.report_options_dialog import ask_report_options
        from i18n_setup import translator_for

        title = t('msg.Export_PDF')
        opts = ask_report_options(
            self._parent, {section.sid: "" for section in COMPARISON_SECTIONS},
            self._get_app_config(), specs=COMPARISON_SECTIONS,
            session_key="compare")
        if opts is None:
            return
        path, _ = QFileDialog.getSaveFileName(self._parent, title, "", t("msg.PDF_filter"))
        if not path:
            return
        tr = translator_for(opts.language)
        measurements = [compared_measurement(entry, self._lamp_of(entry), get_ug2_mode(entry))
                        for entry in entries]
        try:
            # the plot shows ONLY these measurements, each under the
            # name its row of the table goes by
            members = overlay_members(measurements, tr)
            generate_comparison_pdf(
                path,
                fragments=build_comparison_fragments(
                    measurements, sections=opts.sections, tr=tr),
                image=(render_group_overlay_pixmap(
                           members, view=self._get_view())
                       if SECTION_CMP_PLOT in opts.sections else None),
                image_caption=tr("report.Cmp_caption"),
                tr=tr)
            QMessageBox.information(self._parent, title, t("msg.PDF_saved", path=path))
        except EXPORT_ERRORS as exc:
            log.exception("Comparative report export failed")
            QMessageBox.critical(self._parent, title, t("msg.PDF_error", error=failure_text(exc)))

    def _report_of_each(self, entries: List[Dict]) -> None:
        """Generate a separate PDF report for each entry into a folder."""
        from app.report import generate_pdf_report
        from app.report_options_dialog import ask_report_options
        from lm19.quality import compute_quality

        has_srk = any((_data_of(entry) or {}).get("srk") for entry in entries)
        # a section is offered when at least one of the measurements can
        # fill it; a report of a tube the program does not know prints
        # the rest
        known = any(self._lamp_of(entry) is not None for entry in entries)
        opts = ask_report_options(self._parent, {
            SECTION_NOMINAL: "" if known else "report.Na_no_lamp",
            SECTION_SCAN_SETTINGS: "",
            SECTION_SRK: "" if has_srk else "report.Na_no_srk",
            SECTION_QUALITY: "" if known else "report.Na_no_quality",
            SECTION_DISTORTION: _NO_STAGE_HERE,
            SECTION_PLOT_CURVES: "",
            SECTION_PLOT_TRANSFER: "report.Na_no_image",
        }, self._get_app_config())
        if opts is None:
            return

        def write(entry: Dict, points: List[Dict], path: str) -> None:
            data, lamp, mode = _data_of(entry), self._lamp_of(entry), get_ug2_mode(entry)
            srk = data.get("srk") if data else None
            generate_pdf_report(
                path=path,
                tube_type=_tube_of(entry),
                lamp_id=entry.get("lamp_id", ""),
                lamp_config=lamp,
                points=points,
                srk=srk,
                quality=(compute_quality(points, lamp, srk, mode=mode, srk_points=(data or {}).get("srk_points") or ())
                         if lamp else None),
                plot_image=(self._curves_pictured(entry, points, mode)
                            if SECTION_PLOT_CURVES in opts.sections else None),
                mfg_date=mfg_date_of(entry),
                sections=opts.sections,
                language=opts.language,
                scan_meta=data,
                mode=mode,
            )

        self._each_into_a_folder(entries, t('msg.Export_PDF'), ".pdf", write)
