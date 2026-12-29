"""S, R and K measured on the tube: the measurement on its thread, the window of
its results, and who keeps them for the main window."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from PySide6.QtCore import QCoreApplication, QEvent, QObject, Signal
from PySide6.QtGui import QBrush, QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lm19.analysis import (
    SRK_UNCERTAINTY_KEYS,
    Zone,
    average_srk,
    average_uncertainty,
    compute_k,
    count_in_zone,
    relative_uncertainty,
    srk_of_a_record,
    with_room,
)
from lm19.amplifier import slopes_at_zone_centre, uncertainty_at_zone_centre
from lm19.config import LampConfig
from lm19.constants import (
    PERCENT,
    SRK_APPROXIMATE,
    SRK_METHOD_COMPUTED,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.label_formats import NO_VALUE, PARTS_SEPARATOR
from lm19.quality import nominal_of
from lm19.protocol import LM19Serial
from lm19.safe_reset import begin_on_anode
from lm19.scan.settings import (
    DEFAULT_SCAN_UA_TOLERANCE,
    DEFAULT_SCAN_UG1_TOLERANCE,
)
from lm19.scan.forecast import (
    CROSSES_IA,
    CROSSES_IG2,
    CROSSES_PA,
    CROSSES_PG2,
    Limits,
)
from lm19.srk import (
    SRK_MIN_UA_SPAN_V,
    SRK_MIN_UG1_SPAN_V,
    SrkLimitError,
    SrkSettings,
    _srk_ug1_values,
    fit_zone_to_limits,
    measure_srk,
    zone_too_narrow,
)
from lm19.scan.protection import (
    end_unless_the_tester_heats, wait_for_the_heater, with_the_heater_it_finds,
)
from app.hw_ownership import port_is_open
from app.ui_theme import SRK_AVG_ROW_BG
from app.workers import BaseWorker, told_to_the_user
from i18n_setup import t

if TYPE_CHECKING:
    from lm19.app_config import AppConfig
    from lm19.calibration import CalibrationData

log = logging.getLogger(__name__)


# The limit named in a message, by the symbol it carries on the panel.
_LIMIT_NAME_KEYS = {
    CROSSES_PA: "common.Pa",
    CROSSES_PG2: "common.Pg2",
    CROSSES_IG2: "common.Ig2",
    CROSSES_IA: "common.Ia",
}


# a lamp: its type and its ID
Lamp = Tuple[str, str]
# No S/R/K has been measured on any.
NOTHING_SAID: Tuple[Lamp, str] = (("", ""), "")


class MeasuredOn(NamedTuple):
    """The lamp an S/R/K measurement was made on, as it was called when the
    measurement began: the panel goes on to the next one."""
    tube: str
    lamp_id: str
    an: int
    name: str


def limit_name(limit: Optional[str]) -> str:
    """The symbol of a limit of the run, for a message about it."""
    return t(_LIMIT_NAME_KEYS.get(limit or "", "common.Pa"))


# ── module local constants ──
_MEASURED_DIGITS = 2      # decimals of a measured S, R, K on the label
_CATALOGUE_DIGITS = 1     # decimals of a catalogue one
_FIGURES = ("s", "r", "k")
_RESULTS_SIZE = (500, 350)
# The readings under the results: the key of a point, the words over it in the
# table and in a copy, how its figures are written.
_POINT_COLUMNS = (
    ("ua", "srk.col_ua_v", 'common.Ua', ".1f"), ("ug1", "srk.col_ug1_v", 'common.Ug1', ".2f"),
    ("ug2", "srk.col_ug2_v", 'common.Ug2', ".1f"), ("ia", "srk.col_ia_ma", 'common.Ia', ".3f"))


def _known(value: Optional[float]) -> bool:
    """A catalogue value the line can show: zero means "not given"."""
    return value is not None and value > 0


def _catalogue(value: Optional[float]) -> str:
    return f"{value:.{_CATALOGUE_DIGITS}f}" if _known(value) else NO_VALUE


def _measured(value: Optional[float]) -> str:
    # (the noise of a tube that draws nothing makes no "-0.00")
    return NO_VALUE if value is None else f"{round(value, _MEASURED_DIGITS) + 0.0:.{_MEASURED_DIGITS}f}"


def run_connection(is_triode: bool, ug2_track: bool) -> str:
    """The connection a run took the tube in: what chooses the catalogue
    values its S/R/K stands next to."""
    if is_triode:
        return TOPOLOGY_TRIODE
    return TOPOLOGY_TRIODE_CONNECTED if ug2_track else TOPOLOGY_PENTODE


def screen_of_its_own(lamp: Optional[LampConfig], mode: Optional[str]) -> bool:
    """A pentode taken with a screen supply of its own: the K its card
    gives is the amplification factor of the first grid to the screen
    (µg1g2), not the S × R of the anode the line measures — the two are
    not the same quantity (EL84: 19 against 11 × 40). Without a known
    connection, the card of a pentode is the one of that connection."""
    if mode is None:
        return lamp is not None and not lamp.is_triode
    return mode == TOPOLOGY_PENTODE


class _ZoneRefused(Exception):
    """No S/R/K was measured, for a limit of the run: why, for the user."""


class SrkWorker(BaseWorker):
    """Run SRK (S, R, K) corner-method measurement.

    Inherits :class:`BaseWorker` for unified ``stop()`` /
    ``_stop_requested`` semantics, the ``cleanup()`` helper, and the
    standard ``failed(str)`` signal.

    The zone is fitted under the limits of the run once, before the first
    repeat; every repeat measures the fitted zone, and every result says
    which zone that was.
    """

    progress = Signal(int, int)       # (done, total) across all repeats
    # list of {"s", "r", "k", "points", "zone", "narrowed_by"} per repeat
    finished_result = Signal(object)
    # the measurement was told to stop: it has no result
    stopped = Signal()
    # ``failed = Signal(str)`` is inherited from BaseWorker.

    def __init__(self, client: LM19Serial, settings: SrkSettings, repeats: int = 1, *,
                 tester_heats: bool = False) -> None:
        """*tester_heats* - it did so in the scan this comes right after."""
        super().__init__(client=client)
        self._tester_heats = tester_heats
        self.settings = replace(settings, calibration=settings.calibration.for_a_run())
        self.repeats = repeats

    def run(self) -> None:
        """A failure under a stop is the stop: the outputs switched off
        under a reading or a setpoint is no fault of the measurement to
        report. (Any other is told, a mistake of the program too: out of a
        thread nobody else would tell of it.)"""
        try:
            self._execute()
        except Exception as exc:
            if self._stop_requested:
                log.info("The S/R/K told to stop has ended: %s: %s", type(exc).__name__, exc)
                self.stopped.emit()
                return
            log.exception("SrkWorker failed")
            self.failed.emit(told_to_the_user(exc))

    def _execute(self) -> None:
        if zone_too_narrow(self.settings):
            # said before a command is sent: walked into, such a zone ended as
            # if a limit of the run had closed it
            self.failed.emit(t('srk.Zone_too_narrow', ua=f"{SRK_MIN_UA_SPAN_V:g}",
                               ug1=f"{SRK_MIN_UG1_SPAN_V:g}"))
            return
        results: Optional[List[Dict]] = None
        refused = ""
        try:
            results = self._measured()
        except _ZoneRefused as exc:
            refused = str(exc)
        finally:
            self._leave_the_tube_unfed()
        if refused:
            self.failed.emit(refused)
        elif results is None:
            # A measurement told to stop has no result: an emergency stop
            # switches the outputs off under its corners, and the corners
            # it did take are not the zone it was asked for — three of
            # four read like a measurement and are none.
            log.info("SRK measurement stopped — its readings are dropped")
            self.stopped.emit()
        elif all(r["s"] is None for r in results):
            self.failed.emit(t('srk.Not_enough_data'))
        else:
            self.finished_result.emit(results)

    def _measured(self) -> Optional[List[Dict]]:
        """A result for every repeat; None - it was told to stop."""
        results: List[Dict] = []
        # The selector stands where the last run left it, and choosing a tube
        # moves only the control: on the anode of another system the supply
        # reaches nothing of the one measured, while its screen is fed and
        # takes the whole of its cathode current.
        begin_on_anode(self.client, self.settings.an, stop=self._stopped)
        # The heater is the one the tube stands on, not what a field says: a
        # tube warmed by hand to 5.7 V is measured at 5.7 V.
        warmed = with_the_heater_it_finds(self.client, self.settings)
        if self._tester_heats:
            end_unless_the_tester_heats(self.client, warmed)
        wait_for_the_heater(self.client, warmed, None, self._stopped)
        try:
            fit = fit_zone_to_limits(self.client, warmed, stop=self._stopped)
        except SrkLimitError as exc:
            # No zone under the limits: nothing is measured, and the
            # user is told which limit and where — not a bare traceback.
            log.warning("SRK zone refused: %s", exc)
            raise _ZoneRefused(t(
                'srk.Zone_over_limit', limit=limit_name(exc.limit), ua=f"{exc.ua:.0f}", ug1=f"{exc.ug1:.1f}",
                went=t('srk.Zone_was_not_over') if exc.read_over is None
                else t('srk.Zone_was_over', pct=f"{exc.read_over * PERCENT:.0f}"))) from exc
        settings = fit.settings
        pts_per_repeat = len(_srk_ug1_values(settings)) * 2  # 2 Ua values
        total_points = pts_per_repeat * self.repeats
        done_points = 0
        for i in range(self.repeats):
            if self._stop_requested or fit.interrupted:
                break
            try:
                s, r, k, points, uncertainty = measure_srk(
                    self.client,
                    settings,
                    progress=lambda done, total, base=done_points: self.progress.emit(base + done, total_points),
                    stop=lambda: self._stop_requested,
                )
            except SrkLimitError as exc:
                log.warning("SRK corner over a limit: %s", exc)
                raise _ZoneRefused(t('srk.Zone_corner_over_limit', limit=limit_name(exc.limit),
                                     ua=f"{exc.ua:.0f}", ug1=f"{exc.ug1:.1f}")) from exc
            done_points += pts_per_repeat
            # (S stands by itself: the anode of an EF86 moves its current by
            # less than the tester tells apart in a third of the repeats, and
            # its S was thrown away with the R that could not be read)
            results.append({"s": s, "r": r, "k": k, "points": points, "uncertainty": uncertainty,
                            "zone": fit.zone(), "narrowed_by": fit.narrowed_by})
        return None if self._stop_requested or fit.interrupted else results


def _figures_with_uncertainty(figures: Dict, uncertainty: Dict) -> List[str]:
    """S, R and K of a row of the results for the clipboard, each followed
    by its ± in percent (empty where the estimate gives none)."""
    cells: List[str] = []
    for key in _FIGURES:
        rel = relative_uncertainty(uncertainty, key)
        cells += [_measured(figures[key]), "" if rel is None else f"{rel * PERCENT:.0f}"]
    return cells


def _figure_and_uncertainty(value: Optional[float], rel: Optional[float]) -> str:
    """The measured uncertainty must reach the user —
    a shaky measurement is indistinguishable from a solid one
    without it."""
    if value is None or rel is None:
        return _measured(value)
    return f"{value:.{_MEASURED_DIGITS}f} ±{rel * PERCENT:.0f}%"


def how_sure(uncertainty: Dict) -> str:
    """How far S, R and K may be off, as a line."""
    told = {key: f"{share * PERCENT:.0f}" for key in SRK_UNCERTAINTY_KEYS
            if (share := relative_uncertainty(uncertainty, key)) is not None}
    return (t("srk.label_uncertainty", **told) if len(told) == len(SRK_UNCERTAINTY_KEYS)
            else t("srk.label_uncertainty_of_s", s=told.get("s", NO_VALUE)))


class SrkResultsDialog(QDialog):
    """Every repeat of a measurement with the average of them, and the readings
    they were made of."""

    def __init__(self, results: List[Dict], parent: Optional[QWidget] = None,
                 is_triode: bool = False, whose: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle(PARTS_SEPARATOR.join(filter(None, (t('srk.SRK_Results'), whose))))
        self.resize(*_RESULTS_SIZE)
        self._results = results
        # the average, and how sure it is: of one repeat there is none
        valid = [result for result in results if result["s"] is not None]
        self._average: Optional[Tuple[Dict, Dict]] = (
            (average_srk(valid), average_uncertainty(valid)) if len(valid) > 1 else None)
        self._points = [point for result in results for point in result.get("points", [])]
        self._columns = [column for column in _POINT_COLUMNS if not (is_triode and column[0] == "ug2")]
        layout = QVBoxLayout(self)
        layout.addWidget(self._results_table())
        if self._points:
            layout.addWidget(self._points_table())
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        copy_btn = buttons.addButton(t('srk.Copy'), QDialogButtonBox.ButtonRole.ActionRole)
        copy_btn.clicked.connect(self._copy)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

    @staticmethod
    def _table(rows: int, heads: Sequence[str]) -> QTableWidget:
        table = QTableWidget(rows, len(heads))
        table.setHorizontalHeaderLabels(list(heads))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        return table

    def _results_table(self) -> QTableWidget:
        rows = [(str(number), result, result.get("uncertainty") or {})
                for number, result in enumerate(self._results, start=1)]
        if self._average is not None:
            rows.append((t("srk.avg"), *self._average))
        table = self._table(len(rows), [t(key) for key in ("srk.col_index", "srk.col_s", "srk.col_r", "srk.col_k")])
        for row, (name, figures, uncertainty) in enumerate(rows):
            # (a repeat without S has none of them)
            cells = [NO_VALUE] * len(_FIGURES) if figures["s"] is None else [
                _figure_and_uncertainty(figures[key], relative_uncertainty(uncertainty, key)) for key in _FIGURES]
            for column, text in enumerate([name, *cells]):
                item = QTableWidgetItem(text)
                if row == len(self._results):
                    item.setBackground(QBrush(SRK_AVG_ROW_BG))
                table.setItem(row, column, item)
        return table

    def _points_table(self) -> QTableWidget:
        table = self._table(len(self._points), [t(head) for _key, head, _copied, _written in self._columns])
        for row, point in enumerate(self._points):
            for column, (key, _head, _copied, written) in enumerate(self._columns):
                table.setItem(row, column, QTableWidgetItem(format(point[key], written)))
        return table

    def _copy(self) -> None:
        """Every figure with its ± in a column of its own: the table
        shows it, a figure pasted without it reads as an exact one,
        and the figures stay numbers a spreadsheet takes."""
        head = [t('srk.col_index')]
        for name in (t('common.S'), t('common.R'), t('common.K')):
            head += [name, f"±{name}, %"]
        rows = [head]
        for number, result in enumerate(self._results, start=1):
            rows.append([str(number)] + (
                [NO_VALUE] * (len(head) - 1) if result["s"] is None
                else _figures_with_uncertainty(result, result.get("uncertainty") or {})))
        if self._average is not None:
            rows.append([t('srk.avg')] + _figures_with_uncertainty(*self._average))
        rows.append([""])
        rows.append([t(copied) for _key, _head, copied, _written in self._columns])
        rows += [[format(point[key], written) for key, _head, _copied, written in self._columns]
                 for point in self._points]
        QGuiApplication.clipboard().setText("\n".join(map("\t".join, rows)))


class SrkController(QObject):
    """Manages SRK measurement lifecycle and state.

    Communicates with the host (MainWindow) via signals to keep UI concerns separated.
    """

    # UI update signals
    label_changed = Signal(str)
    measure_btn_enabled = Signal(bool)
    show_points_btn_enabled = Signal(bool)
    # Request output reset: (reset_heater); the outputs go in the one
    # order of the reset (lm19.safe_reset)
    reset_requested = Signal(bool)
    # Measurement is ready to save: (measurement_dict, points_list)
    measurement_ready = Signal(object, object)
    # Request poller active state change
    poller_active = Signal(bool)
    # Other results stand (``srk_results``), or none do any more
    results_changed = Signal()

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.worker: Optional[SrkWorker] = None
        # from the start of a measurement until its end has been heard here
        self._goes_on = False
        self.srk_points: List[Dict] = []
        self.srk_results: List[Dict] = []
        # the zone the results standing in ``srk_results`` were taken in
        self.results_zone: Optional[Dict] = None
        # the scan the measurement under way is a part of, not kept yet
        self._pending_points: Optional[List[Dict]] = None
        self._pending_meta: Optional[Dict] = None
        # the tube and the connection of the measurement under way: the
        # catalogue values its line stands next to
        self._lamp_of_run: Optional[LampConfig] = None
        self._lamp_id_of_run = ""
        self._mode_of_run: Optional[str] = None
        # ... and the zone it was asked for
        self._zone_of_run: Dict = {}

    @property
    def drives_the_tester(self) -> bool:
        """Whether a measurement has the tester to itself: while its thread
        lives, and until its end has been heard here. That is a moment later: a
        scan begun in it was switched off by the reset this end asks for."""
        return self.worker is not None and (self._goes_on or self.worker.isRunning())

    @property
    def lamp_of_run(self) -> Optional[LampConfig]:
        """The tube of the measurement the line speaks of."""
        return self._lamp_of_run

    @property
    def lamp_id_of_run(self) -> str:
        """... and which one of them it is."""
        return self._lamp_id_of_run

    @property
    def mode_of_run(self) -> Optional[str]:
        """The connection that measurement took the tube in."""
        return self._mode_of_run

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def build_settings(zone: Dict, app_config: AppConfig, calibration: CalibrationData,
                       ug2_track: bool, ug2_offset: float,
                       is_triode: bool = False,
                       ug1_sweep: bool = False,
                       limits: Optional[Limits] = None,
                       an: int = 0) -> SrkSettings:
        """Build SrkSettings from zone values and app config.

        *ug1_sweep*: when True and ``app_config.srk_ug1_step > 0``,
        enables Ug1 mini-scan for higher S precision.

        *an*: the tester's anode to measure with (0: as it stands).

        *limits*: the limits of the run the measurement belongs to; the
        zone is fitted under them and every corner checked against them.
        """
        limits = limits or Limits()
        return SrkSettings(
            pa_limit_w=limits.pa_w,
            pg2_limit_w=limits.pg2_w,
            ig2_limit_ma=limits.ig2_ma,
            ia_limit_ma=limits.ia_ma,
            ua_min=zone["ua_min"],
            ua_max=zone["ua_max"],
            ug1_min=zone["ug1_min"],
            ug1_max=zone["ug1_max"],
            ug2=zone["ug2"],
            samples=app_config.srk_samples,
            settle_s=app_config.srk_settle_s,
            calibration=calibration,
            ug1_verify_tolerance=app_config.ug1_verify_tolerance,
            verify_retries=app_config.srk_verify_retries,
            ua_tolerance=app_config.srk_ua_tolerance,
            ug2_tolerance=app_config.srk_ug2_tolerance,
            settle_per_volt_s=app_config.srk_settle_per_volt_s,
            settle_base_s=app_config.srk_settle_base_s,
            is_triode=is_triode,
            ug2_track_ua=ug2_track,
            ug2_offset=ug2_offset,
            ug1_step=app_config.srk_ug1_step if ug1_sweep else 0.0,
            an=an,
        )

    @staticmethod
    def format_srk(s: Optional[float], r: Optional[float],
                   k: Optional[float], suffix: str = "",
                   lamp: Optional[LampConfig] = None,
                   mode: Optional[str] = None,
                   points: Optional[List[Dict]] = None) -> str:
        """The S/R/K line: each value that is known by its figure, a dash
        only for one that is not; in brackets the catalogue values of
        ``lamp`` in the connection the values were taken in (``mode``;
        ``points`` tell a screen that followed the anode at a distance)
        — no brackets where the catalogue has none for that connection
        (``quality.nominal_of``)."""
        if s is None and r is None and k is None:
            text = t("srk.label_srk_none")
        else:
            text = t("srk.label_srk", s=_measured(s), r=_measured(r),
                     k=_measured(k))
        nominal = nominal_of(lamp, mode, points)
        values = ([getattr(nominal, key, None) for key in ("s", "r", "k")]
                  if nominal is not None else [])
        if values and screen_of_its_own(lamp, mode):
            # no catalogue figure of the kind of the K on the line
            values[-1] = None
        if any(_known(value) for value in values):
            ns, nr, nk = (_catalogue(value) for value in values)
            text += t("srk.label_srk_delta", s=ns, r=nr, k=nk)
        if suffix:
            text += f"\n{suffix}"
        return text

    def _label(self, s: Optional[float], r: Optional[float],
               k: Optional[float], suffix: str = "",
               points: Optional[List[Dict]] = None) -> str:
        """The S/R/K line of the measurement under way: the lamp and the
        connection are those of its run."""
        return self.format_srk(s, r, k, suffix, lamp=self._lamp_of_run,
                               mode=self._mode_of_run, points=points)

    # ------------------------------------------------------------------
    # Manual SRK measurement
    # ------------------------------------------------------------------

    def _release_worker(self) -> bool:
        """Detach the previous worker before starting a new one.

        Returns ``True`` when starting is safe: the old thread is stopped
        and its signals disconnected (``BaseWorker.cleanup()`` canon).
        Returns ``False`` when the previous worker is still running, has
        ended unheard or would not stop — the reference is RETAINED (a live
        ``QThread`` freed by GC aborts the process) and no new measurement
        must start: two SrkWorkers would double-command the hardware.
        """
        if self.worker is None:
            return True
        if self.drives_the_tester:
            return False
        if not self.worker.cleanup():
            # stopped→running race or a stuck thread: keep the reference.
            log.warning("SRK worker did not stop — keeping the reference")
            return False
        self.worker = None
        return True

    def measure(self, client: LM19Serial, zone: Dict, app_config: AppConfig, calibration: CalibrationData,
                ug2_track: bool, ug2_offset: float, repeats: int,
                is_triode: bool = False,
                ug1_sweep: bool = False,
                limits: Optional[Limits] = None,
                lamp: Optional[LampConfig] = None, lamp_id: str = "",
                an: int = 0) -> bool:
        """Start a manual (standalone) SRK measurement; ``lamp`` — the
        tube measured, whose catalogue values the result stands next
        to, ``lamp_id`` — which one of them; ``an`` — the tester's anode it
        is measured with. False — none was started, and the results of the
        one before stand."""
        if not port_is_open(None, client):
            return False
        if not self._release_worker():
            return False

        self._pending_points = self._pending_meta = None      # (of no scan)
        self._run_is_of(zone, lamp, lamp_id, run_connection(is_triode, ug2_track))
        settings = self.build_settings(zone, app_config, calibration,
                                       ug2_track, ug2_offset,
                                       is_triode, ug1_sweep=ug1_sweep,
                                       limits=limits, an=an)
        worker = SrkWorker(client, settings, repeats=repeats)
        worker.progress.connect(self._on_progress)
        self._begin(worker, t('srk.Measuring'), self._on_failed, self._on_stopped)
        return True

    def _run_is_of(self, zone: Dict, lamp: Optional[LampConfig], lamp_id: str, mode: str) -> None:
        self._zone_of_run = dict(zone)
        self._lamp_of_run, self._lamp_id_of_run = lamp, lamp_id
        self._mode_of_run = mode

    def _begin(self, worker: SrkWorker, said: str, on_failed: Callable[[str], None],
               on_stopped: Callable[[], None]) -> None:
        """*said* - on the line, while it is measured."""
        self.forget_the_results()
        self.measure_btn_enabled.emit(False)
        self.label_changed.emit(said)
        self.worker = worker
        self._goes_on = True
        worker.finished_result.connect(self._on_finished)
        worker.failed.connect(on_failed)
        worker.stopped.connect(on_stopped)
        worker.start()

    def shutdown(self) -> None:
        """End the measurement for a window that closes or lets the port go.
        What it said last has been heard by the time this returns: the scan
        before it is kept, and no reset is asked for on a port closed since."""
        if self.worker is not None:
            self.worker.cleanup()
            QCoreApplication.sendPostedEvents(self, QEvent.Type.MetaCall)

    def forget_the_results(self) -> None:
        """No result of an earlier measurement stands for the one under
        way: a measurement that ends without one leaves none. Nor does one
        stand behind a line that no longer shows it."""
        had = bool(self.srk_results)
        self.srk_results = []
        self.srk_points = []
        self.results_zone = None
        self.show_points_btn_enabled.emit(False)
        if had:
            self.results_changed.emit()

    # ------------------------------------------------------------------
    # SRK measurement after scan
    # ------------------------------------------------------------------

    def measure_after_scan(self, client: LM19Serial, zone: Dict, app_config: AppConfig,
                           calibration: CalibrationData,
                           ug2_track: bool, ug2_offset: float, repeats: int,
                           pending_points: List[Dict], pending_meta: Dict,
                           is_triode: bool = False,
                           ug1_sweep: bool = False,
                           limits: Optional[Limits] = None,
                           lamp: Optional[LampConfig] = None,
                           an: int = 0,
                           tester_heats: bool = False) -> None:
        """Start SRK measurement as part of a scan workflow; ``lamp`` —
        the tube of the scan, ``an`` — the anode the scan ran on,
        ``tester_heats`` — its heater was that of the tester."""
        self._pending_points = pending_points
        self._pending_meta = pending_meta
        self._run_is_of(zone, lamp, pending_meta.get("lamp_id", ""), run_connection(is_triode, ug2_track))
        settings = self.build_settings(zone, app_config, calibration,
                                       ug2_track, ug2_offset,
                                       is_triode, ug1_sweep=ug1_sweep,
                                       limits=limits, an=an)

        if not self._release_worker():
            # Previous SRK still owns the hardware (arbiter makes this
            # rare, not impossible). Don't race it — take the same
            # graceful path a failed measurement takes: SRK computed
            # from the scan data, pending points still delivered.
            log.warning("SRK after scan skipped — previous worker busy; "
                        "falling back to scan-data SRK")
            self._on_after_scan_failed("previous SRK worker still running")
            return
        self._begin(SrkWorker(client, settings, repeats=repeats, tester_heats=tester_heats),
                    t('srk.Measuring_SRK'), self._on_after_scan_failed, self._on_after_scan_stopped)

    def compute_from_scan(self, points: List[Dict], zone: Dict,
                          scan_meta: Dict, lamp: Optional[LampConfig] = None,
                          is_triode: bool = False, note: str = "",
                          outputs_off: bool = False) -> None:
        """Compute SRK from scan data (no separate measurement); ``note``
        — a line the S/R/K line ends with (why the figures are the scan's);
        ``outputs_off`` — the caller has asked for their reset: on a closed
        port each request is a dialog of its own."""
        if not outputs_off:
            self.reset_requested.emit(False)
        self._lamp_of_run, self._lamp_id_of_run = lamp, scan_meta.get("lamp_id", "")
        self._mode_of_run = run_connection(
            is_triode, bool(zone.get("ug2_track_ua", False)))
        try:
            z = Zone(
                ua_min=zone["ua_min"],
                ua_max=zone["ua_max"],
                ug1_min=zone["ug1_min"],
                ug1_max=zone["ug1_max"],
                ug2=zone["ug2"],
                is_triode=is_triode,
                ug2_track_ua=zone.get("ug2_track_ua", False),
                ug2_offset=zone.get("ug2_offset", 0),
            )
            # S and R are the slopes of the scan's curves at the centre
            # of the zone. A zone that holds no reading of the scan, or
            # whose centre lies on the outermost level, is read from the
            # curves around it (the "~" mark); a centre the curves do not
            # reach gives no figures, and the line says so.
            # (a level asked for on a bound is read a little off it)
            n_in_zone = count_in_zone(points, with_room(
                z, ua=DEFAULT_SCAN_UA_TOLERANCE, ug1=DEFAULT_SCAN_UG1_TOLERANCE))
            slopes = slopes_at_zone_centre(points, z)
            s, r = slopes.s, slopes.r
            k = compute_k(s, r)
            approximate = (n_in_zone == 0 or slopes.one_sided) and not (s is None and r is None)
            uncertainty = uncertainty_at_zone_centre(points, z, slopes)
            told = (t('srk.Centre_outside_scan') if s is None and r is None
                    else t("srk.pt_suffix", count=n_in_zone) + (" ~" if approximate else ""))
            if uncertainty:
                told = PARTS_SEPARATOR.join((told, how_sure(uncertainty)))
            self.label_changed.emit(self._label(s, r, k, "\n".join(filter(None, (told, note))), points))

            measurement = dict(scan_meta)
            measurement["zone"] = {
                "ua_min": z.ua_min,
                "ua_max": z.ua_max,
                "ug1_min": z.ug1_min,
                "ug1_max": z.ug1_max,
            }
            measurement["srk"] = {"s": s, "r": r, "k": k, **({"uncertainty": uncertainty} if uncertainty else {}),
                                  **({SRK_APPROXIMATE: True} if approximate else {})}
            measurement["srk_method"] = SRK_METHOD_COMPUTED
            measurement["points"] = points
            self.measurement_ready.emit(measurement, points)
        finally:
            self.poller_active.emit(True)

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_progress(self, done: int, total: int) -> None:
        self.label_changed.emit(t('srk.Measuring_progress', done=done, total=total))

    def _measured_zone(self, result: Dict) -> Dict:
        """The zone a result was taken in: the zone of the run, with the
        bounds the measurement reports it actually used."""
        return {**self._zone_of_run, **(result.get("zone") or {})}

    @contextmanager
    def _the_tube_let_go(self) -> Iterator[None]:
        """Around what follows a measurement, however it ended. Any of that
        may fail: so first of all nothing of the measurement stays on the tube
        and the next one can be started, and the scan it was a part of is kept
        in the end, be it without an S/R/K."""
        self._goes_on = False
        self.measure_btn_enabled.emit(True)
        self.reset_requested.emit(False)
        self.poller_active.emit(True)
        try:
            yield
        except Exception:
            # (the line said that it was being measured)
            self.label_changed.emit(t("srk.label_srk_none"))
            raise
        finally:
            if self._pending_points:
                self._hand_the_scan_over(self._pending_meta or {})

    def _hand_the_scan_over(self, record: Dict) -> None:
        points, self._pending_points, self._pending_meta = self._pending_points, None, None
        self.measurement_ready.emit({**record, "points": points}, points)

    def _on_finished(self, results: List[Dict]) -> None:
        with self._the_tube_let_go():
            self._take_the_results(results)

    def _take_the_results(self, results: List[Dict]) -> None:
        valid = [r for r in results if r["s"] is not None]
        measured_points = [point for r in results
                           for point in r.get("points", [])]
        if not valid:
            self.label_changed.emit(
                self._label(None, None, None, points=measured_points))
            self.srk_results = results
            self.show_points_btn_enabled.emit(False)
            return
        average, uncertainty = average_srk(valid), average_uncertainty(valid)
        # The zone the results were taken in: the one asked for, or what
        # the limits of the run left of it.
        zone, narrowed_by = self._measured_zone(valid[0]), valid[0].get("narrowed_by")
        self.label_changed.emit(self._label(
            *(average[key] for key in _FIGURES), points=measured_points,
            suffix="\n".join(self._notes_on(valid, uncertainty, zone, narrowed_by))))
        self.srk_results = results
        self.results_zone = zone or None
        self.srk_points = list(measured_points)
        self.show_points_btn_enabled.emit(True)
        if not self._pending_points:
            # (a scan that takes them along is shown with them)
            self.results_changed.emit()
            return
        # the record of the scan keeps the zone that was measured, and
        # says so when the limits made it narrower
        self._hand_the_scan_over({
            **(self._pending_meta or {}),
            "_zone": zone,
            **({"srk_zone_narrowed_by": narrowed_by} if narrowed_by else {}),
            **srk_of_a_record(results),
            "srk_points": self.srk_points,
        })

    @staticmethod
    def _notes_on(valid: List[Dict], uncertainty: Dict, zone: Dict, narrowed_by: Optional[str]) -> List[str]:
        """What stands next to the figures: how sure they are, which of them are
        of fewer repeats, and a zone the limits have made narrower, which
        changes them."""
        notes = []
        if uncertainty:
            notes.append(how_sure(uncertainty))
        with_r = sum(1 for r in valid if r["r"] is not None)
        if with_r < len(valid):
            notes.append(t("srk.No_r") if not with_r else
                         t("srk.R_of_some_repeats", count=with_r, total=len(valid)))
        if narrowed_by:
            notes.append(t(
                "srk.Zone_narrowed", limit=limit_name(narrowed_by),
                ua_min=f"{zone['ua_min']:.0f}",
                ua_max=f"{zone['ua_max']:.0f}",
                ug1_min=f"{zone['ug1_min']:.1f}",
                ug1_max=f"{zone['ug1_max']:.1f}"))
        return notes

    def _on_failed(self, msg: str) -> None:
        with self._the_tube_let_go():
            self.label_changed.emit(self._label(None, None, None))
            QMessageBox.warning(None, t('msg.Measure_SRK'), msg)

    def _on_stopped(self) -> None:
        """A measurement told to stop: no result, and the line says why —
        no dialog, the stop was the user's."""
        with self._the_tube_let_go():
            self.label_changed.emit(
                self._label(None, None, None, t('srk.Stopped')))

    def _on_after_scan_failed(self, msg: str) -> None:
        try:
            self._take_the_scan_instead()
        finally:
            QMessageBox.warning(None, t('msg.Measure_SRK'),
                                t('srk.SRK_failed', message=msg))

    def _on_after_scan_stopped(self) -> None:
        """The measurement after a scan told to stop: the scan is kept
        with S/R/K computed from it, and the line says the measurement
        was stopped — not that it had too little data."""
        self._take_the_scan_instead(t('srk.Stopped_from_scan'))

    def _take_the_scan_instead(self, note: str = "") -> None:
        """The measurement after a scan gave no result: the scan is
        delivered with S/R/K computed from its own points."""
        with self._the_tube_let_go():
            if self._pending_points:
                meta = self._pending_meta or {}
                zone = meta.get("_zone", {})
                self.compute_from_scan(self._pending_points, zone, meta,
                                       lamp=self._lamp_of_run,
                                       is_triode=zone.get("is_triode", False),
                                       note=note, outputs_off=True)
                self._pending_points = None
                self._pending_meta = None

    def show_results_dialog(self, parent: Optional[QWidget] = None, whose: str = "") -> None:
        """The results, if there are any, as those of the tube they were
        measured on (*whose*): the tube chosen may be the next one."""
        if not self.srk_results:
            return
        dialog = SrkResultsDialog(self.srk_results, parent=parent, whose=whose,
                                  is_triode=self.mode_of_run == TOPOLOGY_TRIODE)
        dialog.exec()
