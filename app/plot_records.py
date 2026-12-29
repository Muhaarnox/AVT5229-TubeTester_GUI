"""Whose the series on the plots of the Measure tab are: their records.

The lamp selector and the lamp panel describe the NEXT run. A series on the
plots is of the lamp it was measured on: the current scan by its own record, a
measurement shown from Compare by the one it was shown with. A report, a file
and the analysis of a series ask for its record, its lamp and its S/R/K here.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

from app.report import SrkBasis, measured_srk, srk_basis_of
from lm19.analysis import average_srk
from lm19.constants import SRK_METHOD_MEASURED
from lm19.measurements import get_section

if TYPE_CHECKING:
    from app.plot_manager import PlotManager
    from app.srk_widget import MeasuredOn, SrkController
    from lm19.analysis import MeasuredSrk

# ── module local constants ──
_CURRENT_SCAN = 0           # its number among the series of the plots


class RecordsOfThePlots:
    """The record of every series, and whose the S/R/K that stand are."""

    def __init__(self, plots: "PlotManager", srk: "SrkController", *,
                 labels_of_the_run: Callable[[], Dict], labels_of_the_next: Callable[[], Dict]) -> None:
        """``labels_of_the_run`` — what the lamp of a run that goes on is
        called; ``labels_of_the_next`` — ... and the one on the panel."""
        self._plots = plots
        self._srk = srk
        self._labels_of_the_run = labels_of_the_run
        self._labels_of_the_next = labels_of_the_next
        # the record of the current scan; None — it goes on, or there is none
        self.scan: Optional[Dict] = None
        # the S/R/K results that stood when that record was made: the others
        # come from a measurement of their own
        self.srk_of_the_scan: Optional[List[Dict]] = None
        # the lamp such a measurement was made on last
        self.srk_measured_on: Optional["MeasuredOn"] = None

    def record_of(self, sid: int) -> Optional[Dict]:
        """The record of a measurement on the plots: of the current scan or
        of one shown from Compare; None when there is none (a run that goes
        on, points added by hand)."""
        return self.scan if sid == _CURRENT_SCAN else self._plots.series_meta.get(sid)

    def lamp_of_the_scan(self) -> Tuple[str, str]:
        """Lamp ID and manufacturing date of the current scan, as its record
        has them: the next tube of the type gets its ID on the lamp panel
        before its own scan. A run that goes on has no record yet, and the
        panel is of its lamp — until another tube is chosen there."""
        record = (self.scan or self._labels_of_the_run()
                  if self._plots.scan_tube_type else self._labels_of_the_next())
        return str(record.get("lamp_id") or ""), str(record.get("mfg_date") or "")

    def lamp_id_of(self, sid: int) -> str:
        """The ID of the lamp a series was measured on."""
        return self.lamp_of_the_scan()[0] if sid == _CURRENT_SCAN else self._plots.series_lamp_id(sid)

    def mfg_date_of(self, sid: int) -> str:
        """When the lamp a series was measured on was made; "" when the
        measurement does not say."""
        sid = self._plots.series_model_parents.get(sid, sid)
        if sid == _CURRENT_SCAN:
            return self.lamp_of_the_scan()[1]
        return str((self.record_of(sid) or {}).get("mfg_date") or "")

    # ── S/R/K ──

    def srk_of(self, sid: int) -> Tuple[List[Dict], Optional[SrkBasis]]:
        """``(S/R/K results, where they come from)`` for a report of a
        series: the ones of its own record. The current scan is the one
        series whose S/R/K can also be measured by a run of their own
        AFTER the scan was recorded — such results are newer than the
        record and are printed with the zone and the count of that run.
        Results standing in the controller since before the record
        belong to whatever was measured then, not to this scan — and so do
        those of the next lamp, measured with this scan still on the plots.
        """
        record = self.record_of(sid)
        later = self._srk.srk_results
        if (sid == _CURRENT_SCAN and later and later is not self.srk_of_the_scan
                and self._srk_are_of_the_lamp_of(record)
                and any(r.get("s") is not None for r in later)):
            return later, SrkBasis(method=SRK_METHOD_MEASURED,
                                   zone=self._srk.results_zone, runs=len(later))
        recorded = (record or {}).get("srk")
        return ([recorded] if recorded else []), None

    def _srk_are_of_the_lamp_of(self, record: Optional[Dict]) -> bool:
        """Whether the S/R/K results that stand were measured on the lamp of
        ``record``: its type, its ID and its section, as far as both say (a lamp
        nobody had named then has none to say)."""
        record = record or {}
        of_record = (record.get("tube_type"), record.get("lamp_id"),
                     get_section({"data": record}))
        return all(said is None or measured in (said, "") for said, measured
                   in zip(of_record, self.srk_measured_on or of_record))

    def srk_measured_on_the_tube_of(self, sid: int) -> List["MeasuredSrk"]:
        """The S/R/K a measurement of their own gave of the tube of series
        ``sid``, in the connection its curves were taken in: those a report
        of the series prints (``srk_of``), the latest first. The ones
        computed from its scan are the slopes of the very curves a stage is
        computed on, and no check of it."""
        record = self.record_of(sid)
        mode = self._plots.series_topology(sid)
        found = [((record or {}).get("srk"), srk_basis_of(record))]
        later, basis = self.srk_of(sid)
        if record and basis is not None and self._srk.mode_of_run == mode:
            found.insert(0, (average_srk(later), basis))
        return [srk for srk in (measured_srk(figures, basis, mode)
                                for figures, basis in found) if srk is not None]
