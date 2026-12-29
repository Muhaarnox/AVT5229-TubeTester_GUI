"""File → Export of the main window: what stands on the plots, into a file.

Each series goes under its own tube, lamp, date, S/R/K and mode
(``app.plot_records``): the lamp selector and the lamp panel describe the next
run, and a triode chosen for it took the screen columns out of the file of a
pentode.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Tuple

import pyqtgraph as pg
from PySide6.QtWidgets import QWidget

from app.export_manager import (
    UtdSource, amp_schematic_params, export_csv, export_csv_multi, export_pdf, export_spice,
    export_utd_measurements, utd_stems,
)
from app.report import ReportStage
from lm19.analysis import average_srk
from lm19.config import LampConfig, find_lamp
from lm19.constants import TOPOLOGY_TRIODE
from lm19.measurements import section_of_two

if TYPE_CHECKING:
    from app.plot_manager import PlotManager
    from app.plot_records import RecordsOfThePlots
    from app.stage_of_the_panel import StageOfThePanel
    from app.working_line import WorkingLineController
    from lm19.app_config import AppConfig


class ExportOfThePlots:
    """Writes the series on the plots: a report, a model, tables."""

    def __init__(self, window: QWidget, plots: "PlotManager", records: "RecordsOfThePlots",
                 stage: "StageOfThePanel", line: "WorkingLineController", config: "AppConfig", *,
                 pictures: Tuple[pg.PlotWidget, pg.PlotWidget], lamps: Callable[[], List[LampConfig]],
                 chosen_tube: Callable[[], str], mode_of_the_next_run: Callable[[], str],
                 name_of_the_run: Callable[[], str]) -> None:
        """``pictures`` — the 2D plot and the one of the transfer curves;
        ``chosen_tube`` — the tube of a series that does not tell its own;
        ``name_of_the_run`` — what a scan that has no record yet is called."""
        self._window = window
        self._plots = plots
        self._records = records
        self._stage = stage
        self._line = line
        self._config = config
        self._pictures = pictures
        self._lamps = lamps
        self._chosen_tube = chosen_tube
        self._mode_of_the_next_run = mode_of_the_next_run
        self._name_of_the_run = name_of_the_run

    def measured_points(self) -> List[Dict]:
        """The MEASURED points an export is made from: those of the scan
        or, without one, of every measured series on the plot (shown
        from Compare). The curves a fitted model put on the plot are not
        measurements: a file of them would pass for one."""
        models = self._plots.series_models
        measured = [p for p in self._plots.points
                    if p.get("series_id", 0) not in models]
        scan_pts = [p for p in measured if p.get("series_id") == 0]
        return scan_pts or measured

    def _tube_of(self, sid: int) -> str:
        return self._plots.series_tube_type(sid) or self._chosen_tube()

    # ── the report ──

    def pdf(self) -> None:
        """Export the measurement report of ONE series as PDF — the
        series of calculation (``PlotManager.report_series``). Its tube,
        lamp, mode, record, S/R/K and points are its own: the other
        series on the plot are other tubes."""
        plots = self._plots
        # nothing measured on the plots: the scan stands for "no series"
        # and the exporter says there is nothing to report
        sid = plots.report_series() or 0
        tube = self._tube_of(sid)
        srk_results, srk_basis = self._records.srk_of(sid)
        plot, transfer_plot = self._pictures
        export_pdf(
            parent=self._window,
            points=[p for p in plots.points
                    if p.get("series_id", 0) == sid
                    and sid not in plots.series_models],
            tube_type=tube,
            lamp_id=self._records.lamp_id_of(sid),
            lamp=find_lamp(self._lamps(), tube),
            srk_results=srk_results,
            plot_widget=plot,
            transfer_widget=transfer_plot,
            mfg_date=self._records.mfg_date_of(sid),
            config=self._config,
            scan_meta=self._records.record_of(sid),
            print_look=plots.print_look,
            one_series=lambda: plots.only_series(sid),
            mode=plots.series_topology(sid),
            stage=self.stage_of(sid),
            srk_basis=srk_basis,
            without_stage=self.without_the_line,
        )

    def stage_of(self, sid: int) -> Optional[ReportStage]:
        """The stage a report of series ``sid`` describes — the one the
        working line on the plot belongs to — or None: no line is
        drawn, or it is the line of a stage computed on another series
        (another tube, as far as the report goes)."""
        view = self._line.view
        if not self._line.shown or view is None or view.error is not None:
            return None
        params = self._stage.as_analysed()
        if self._stage.analysed_series(params) != sid:
            return None
        return ReportStage(
            params=params,
            figures=self._plots.renderer._load_line_analysis,
            failure=view.hd_error if view.hd is None else None,
            tube_b=self._stage.name_of_tube_b(params),
        )

    @contextmanager
    def without_the_line(self) -> Iterator[None]:
        """The plots without the working line while a report that does
        not describe its stage takes their pictures, and as they were
        after — also when the taking fails."""
        shown = self._line.shown
        if shown:
            self._line.set_visible(False)
        try:
            yield
        finally:
            if shown:
                self._line.set_visible(True)

    # ── the model ──

    def spice(self) -> None:
        """Export SPICE model fitted to measured data."""
        plots, stage = self._plots, self._stage
        # the schematic is of the stage the analysis computes
        params = stage.as_analysed()
        export_spice(
            parent=self._window,
            points=self.measured_points(),
            tube_type=self._chosen_tube(),
            topology=self._mode_of_the_next_run(),
            topology_of=plots.series_topology,
            tube_of=plots.series_tube_type,
            amp_params=amp_schematic_params(
                params, stage.half_swing(params),
                stage.engine.self_bias_ohm(params)),
            all_points=list(plots.points),
            series_labels=plots.series_list(),
            mfg_date_of=self._records.mfg_date_of,
            series_models=plots.series_models,
            series_model_parents=plots.series_model_parents,
            # the series the schematic is of — the one the panel analyses,
            # and the second tube of its pair
            source_sid=params.series_id or 0,
            tube_b_sid=params.pp_tube_b_sid if params.two_tubes else None,
        )

    # ── the tables ──

    def csv(self) -> None:
        """Export the measured points of the plots as CSV: the scan or,
        without one, the measurements shown from Compare."""
        points = self.measured_points()
        sids = sorted({p.get("series_id", 0) for p in points}) or [0]
        entries = [self._csv_entry(
            sid, [p for p in points if p.get("series_id", 0) == sid]) for sid in sids]
        triodes = all(self._plots.series_topology(sid) == TOPOLOGY_TRIODE
                      for sid in sids)
        if len(entries) > 1:
            export_csv_multi(parent=self._window, entries=entries, is_triode=triodes)
            return
        entry = entries[0]
        export_csv(
            parent=self._window, points=entry["points"], tube_type=entry["lamp_type"],
            lamp_id=entry["lamp_id"], section=entry["section"], name=entry["name"],
            timestamp=entry["timestamp"], mfg_date=entry["mfg_date"],
            srk=entry["data"]["srk"], is_triode=triodes, mode=entry["mode"], data=entry["data"])

    def _csv_entry(self, sid: int, points: List[Dict]) -> Dict:
        """A series on the plots as the CSV export takes a measurement."""
        record = self._records.record_of(sid) or {}
        srk_results, _basis = self._records.srk_of(sid)
        tube = self._tube_of(sid)
        return {
            "lamp_type": tube,
            "lamp_id": self._records.lamp_id_of(sid),
            "section": section_of_two({"data": record}, getattr(
                find_lamp(self._lamps(), tube), "anodes", 1)),
            "name": str(record.get("name") or (
                self._name_of_the_run() if sid == 0
                else self._plots.series_labels.get(sid, ""))),
            "timestamp": str(record.get("timestamp") or ""),
            "mfg_date": self._records.mfg_date_of(sid),
            "mode": self._plots.series_topology(sid),
            "points": points,
            "data": {**record, "srk": average_srk(srk_results)},
        }

    def utd(self) -> None:
        """Export the plot data as uTracer .utd — the scan or, without
        one, every series on the plot, each on its own."""
        export_utd_measurements(self._window, self.utd_sources())

    def utd_sources(self) -> List[UtdSource]:
        """The series to export as .utd, each with the tube and the
        mode of ITS data."""
        points = self.measured_points()
        sids = sorted({p.get("series_id", 0) for p in points})
        entries = []
        for sid in sids:
            record = self._records.record_of(sid) or {}
            entries.append({
                "lamp_type": self._tube_of(sid),
                "lamp_id": self._plots.series_lamp_id(sid),
                "name": record.get("name"), "timestamp": record.get("timestamp"),
                "data": record})

        lamps = self._lamps()
        stems = utd_stems(entries, lambda entry: find_lamp(lamps, entry["lamp_type"]))
        return [UtdSource(stem, [p for p in points if p.get("series_id", 0) == sid],
                          self._plots.series_topology(sid))
                for stem, sid in zip(stems, sids)]
