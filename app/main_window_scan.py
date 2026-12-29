"""Scan-controller integration mixin for MainWindow.

Owns scan/measurement orchestration so the host class stays focused
on lifecycle and the scan flow lives in one place.

Method groups:
  - run/stop: ``_run_scan``, ``_stop_scan``, ``_on_scan_started``
  - per-point: ``_on_point``, ``_update_scan_time_format``
  - completion: ``_on_scan_finished``, ``_save_and_display_measurement``,
    ``_show_scan_summary_dialog``, ``_update_quality_label``
  - error paths: ``_on_scan_failed``, ``_on_scan_comm_error``

Host class (MainWindow) provides via __init__:
  - self.scan_ctrl (ScanController), self.conn_mgr (ConnectionManager),
    self.plot_mgr (PlotManager), self.live_panel (LivePanel),
    self.srk (SrkController), self.compare_tab (CompareTab)
  - self.client (property → conn_mgr.client)
  - self.app_config, self.calibration, self.lamps, self._device_limits
  - widget refs from MainWindowBuilders mixin: run_btn, stop_btn,
    scan_progress_bar, ua/ug1/ug2 spinboxes, anode_group, ug2_track_radio,
    pa_over_pct/pig2_over_pct, srk_repeats/srk_sweep_cb/
    srk_measure_separately, refine_cb, ia_samples_spin, plot, quality_label,
    uh_input/ih_input, preheat_enabled, ug2_offset
  - state: _emergency_lock, _is_triode, _pig2_max_val, _scan_summary,
    scan_total_points, scan_in_progress (property), preheat_done (property)
  - helpers: _auto_ug1_step, _update_live_from_point, _reset_outputs_after_scan,
    _zone_dict, _start_preheat
  - self.run_labels (LabelsOfTheRun): the record of the run, and its labels
"""

from __future__ import annotations

import logging
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from statistics import median
from typing import Dict, Iterator, List, Optional, Tuple

from PySide6.QtWidgets import QMessageBox

from app.health_columns import health_verdict_text
from app.ui_theme import (
    COLOR_MID_GRAY, QUALITY_COLORS, STYLE_BOLD, text_color_style,
)
from app.save_recovery import save_with_recovery, suggested_filename
from app.hw_ownership import HW_BUSY_HEALTH, HW_BUSY_PREHEAT, HW_BUSY_SCAN, HW_BUSY_SRK
from app.main_window_settings import DEFAULT_PA_MAX_W
from app.scan_words import ended_early, summary_text, what_broke_it_off
from app.srk_widget import NOTHING_SAID, Lamp, MeasuredOn
from i18n_setup import t
from lm19.scan.events import (
    ASKS_ABOUT_THE_LINK,
    COMM_ABORT,
    COMM_RETRY,
    CURVE_OUTCOMES_KEY,
    ScanQuestion,
    curve_outcomes,
    SCAN_EVENT_CURVE_DONE,
    SCAN_EVENT_HEATER_RESTORING,
    SCAN_EVENT_HW_PROTECTION,
    SCAN_EVENT_HW_PROTECTION_CLEARED,
    SCAN_EVENT_PROTECTION,
    SCAN_EVENT_REFINE_COUNT,
    SCAN_EVENT_SUMMARY,
)
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, find_lamp
from lm19.label_formats import NO_VALUE, PARTS_SEPARATOR, clock_text, of_slopes, tracked_screen_text, warned
from lm19.measurements import get_ug2_mode, save_measurement
from lm19.quality import VERDICT_NA, compute_quality
from lm19.scan import ScanRange, ScanSettings, scan_point_count, scan_takes_s
from lm19.scan.protection import heater_is_dead
from lm19.scan.forecast import Limits, run_limits
from lm19.constants import PERCENT, S_PER_MIN
from app.card_questions import may_run_by_its_card
from app.report import verdict_scale
from app.unexpected import whatever_fails

log = logging.getLogger(__name__)

# ── module local constants ──
# A heater told through a correction comes back from it as 6.2999999.
_HEATER_DIGITS = 3


@dataclass(frozen=True)
class _ScanRunContext:
    """Hardware-relevant settings of the RUNNING scan, frozen at start.

    The finish path (after-scan SRK corner measurement, SRK computed
    from scan data) must see what THIS run commanded — the scan controls
    stay live and the user routinely arms the next run mid-scan.  A live
    read at finish would make the SRK command the screen in the wrong
    mode and file S/R/K measured at a different operating condition into
    this measurement.
    """
    is_triode: bool
    ug2_track: bool
    ug2_offset: float
    # What its readings were corrected by: its S/R/K are too.
    calibration: CalibrationData
    # The limits the run was held to. The S/R/K measured after it is
    # held to the same: a limit lowered or raised on the panel while the
    # scan ran belongs to the next run.
    limits: Limits = Limits()
    # The tester's anode the run was taken on (0 = not said): the tube
    # chosen for the next run may be measured with the other one.
    an: int = 0
    # The highest anode voltage that was asked about before the run: the
    # S/R/K after it goes no higher by itself.
    ua_top: float = math.inf


class MainWindowScan:
    """Mixin: scan controller integration + measurement save/display."""

    # What the scan that runs, or the last one, was started with (none has
    # been), and what it has told of itself at its end.
    _scan_run_ctx: Optional[_ScanRunContext] = None
    _scan_summary: Optional[Dict] = None

    def _instrument_ia_limit_ma(self) -> float:
        """The anode current a run keeps the tube under: a share of what
        the instrument measures up to. At the top of that range the
        instrument trips and the run is over, whatever the tube."""
        return (self._device_limits.get("ia_max", 0.0)
                * (self.app_config.ia_hw_margin_pct / PERCENT))

    @staticmethod
    def _pa_max_of(lamp: Optional[LampConfig]) -> float:
        """The anode power a run of this tube is held to, before its allowance:
        the one of its card. The field of the plot options draws a hyperbola
        and nothing else - set to 25 W for a picture, it led an EL84 of 12 W
        to 21."""
        return lamp.pa_max if lamp is not None and lamp.pa_max else DEFAULT_PA_MAX_W

    def _pa_max_of_the_tube(self) -> float:
        """... of the tube chosen: of a run started now."""
        return self._pa_max_of(find_lamp(self.lamps, self.lamp_combo.currentText()))

    def _what_a_run_is_held_to(self) -> Dict[str, float]:
        """... as the scan controls stand: the anode power and the screen
        power with their allowances, and the shares of the screen current and
        of the anode current the instrument measures up to. A triode has no
        screen to limit."""
        screen = not self._is_triode
        return {
            "pa_max_w": self._pa_max_of_the_tube(),
            "pa_over_pct": self.pa_over_pct.value(),
            "pig2_max_w": (self._pig2_max_val or 0.0) if screen else 0.0,
            "pig2_over_pct": self.pig2_over_pct.value(),
            "ig2_max_ma": (self._device_limits.get("ig2_max", 0.0) * self.app_config.ig2_hw_margin_pct / PERCENT
                           if screen else 0.0),
            "ia_max_ma": self._instrument_ia_limit_ma()}

    def _run_limits(self) -> Limits:
        """The limits a run started now is held to."""
        return run_limits(**self._what_a_run_is_held_to())

    def _run_scan(self) -> None:
        if ((self.scan_worker and self.scan_worker.isRunning())
                or not self._may_drive_the_tester(HW_BUSY_SCAN)
                or not self._may_be_filed()):
            return
        if self._a_range_is_refused():
            return
        lamp = find_lamp(self.lamps, self.lamp_combo.currentText())
        # one question for the scan and the S/R/K measured by itself after it
        ua_top = max(self.ua_start.value(), self.ua_stop.value(),
                     self.zone_ua_max.value() if self.srk_measure_separately.isChecked() else 0.0)
        if not may_run_by_its_card(self, lamp, ua_top, self.anode_group.checkedId()):
            return

        # Warn on the values that will actually be COMMANDED: with
        # 'Enable preheat' unchecked the scan runs at uh=ih=0 regardless of
        # the spinboxes, and reading the raw spinboxes here skipped the
        # cold-scan warning in exactly the case it exists for.
        preheat_on = self.preheat_enabled.isChecked()
        uh_val = self.uh_input.value() if preheat_on else 0.0
        ih_val = self.ih_input.value() if preheat_on else 0.0
        not_heated_here = (
            uh_val < self.app_config.heater_zero_warn_uh_v
            and ih_val < self.app_config.heater_zero_warn_ih_a
        )
        may = self._may_run_on_the_heater_as_it_is if not_heated_here else self._knows_the_tube_it_finds_heated
        if not may() or not self._may_drive_the_tester(HW_BUSY_SCAN):
            return

        try:
            self._begin_the_scan(lamp, uh_val, ih_val, ua_top)
        except Exception:
            # The scan was called under way while its plots were drawn, and
            # nothing else could be started until the next one.
            self.scan_in_progress = self.scan_worker is not None and self.scan_worker.isRunning()
            self.conn_mgr.set_poller_active(not self.scan_in_progress)
            raise

    def _begin_the_scan(self, lamp: Optional[LampConfig], uh_val: float, ih_val: float, ua_top: float) -> None:
        """The plots, the record and the settings of a run, and its thread:
        everything it asks has been answered."""
        self.conn_mgr.set_poller_active(False)
        # Keep imported points (series_id != 0), clear only scan points —
        # and the models fitted to the scan that is being replaced: left
        # behind they would be taken for models of the new one.
        self.plot_mgr.drop_models_of([0])
        self.plot_mgr.points = [p for p in self.plot_mgr.points if p.get("series_id", 0) != 0]
        self.plot_mgr.refresh_lamp_combos()
        self.plot_mgr.refresh_ug2_combos(self.plot_mgr.points)
        self.working_line.invalidate()
        self.plot_mgr.current_curve_points = []
        self.plot_mgr.labeled_ug1 = set()
        self.scan_in_progress = True
        ug2_track = self.ug2_track_radio.isChecked()
        self._stamp_the_scan(self.lamp_combo.currentText(), self._current_ug2_mode(),
                             follows=self._is_triode or ug2_track)
        self.plot_mgr.invalidate_cache()
        # Every tab is drawn from what is left on the plot, and the
        # analysis is fed the same: the Transfer, Curves and map tabs
        # must not show the replaced scan through the whole new run.
        self.plot_mgr.render_all()
        self._forget_the_last_run()

        ug1_step = self.ug1_step.value()
        if ug1_step <= 0:
            ug1_step = self._auto_ug1_step(self.ug1_start.value(), self.ug1_stop.value())
            self.ug1_step.setValue(ug1_step)
        # Freeze the settings this run is made with — AFTER the auto Ug1
        # step above lands in its spinbox, so the saved measurement
        # records the step actually swept and not the "0 = auto" input.
        self.run_labels.freeze()
        self.plot_mgr.take_the_run(self.run_labels.record)
        an_value = self.anode_group.checkedId()
        self._scan_run_ctx = _ScanRunContext(
            is_triode=self._is_triode,
            ug2_track=ug2_track,
            ug2_offset=self.ug2_offset.value(),
            calibration=self.calibration.for_a_run(),
            limits=self._run_limits(),
            an=an_value,
            ua_top=max(ua_top, lamp.ua_reach if lamp is not None else 0.0),
        )
        self.live_panel.set_an(an_value, of_the_run=True)
        if not self._is_triode and not self._pig2_max_val:
            log.warning(
                "Pg2 protection disabled — Pig2_max not set for this pentode; "
                "set it in lamps.json to enable screen-grid protection"
            )
        # (on the heater the warning above was based on)
        settings = self._scan_settings(uh_val, ih_val)
        self.scan_progress_bar.setValue(0)
        self.scan_progress_bar.setFormat("%p%")
        self.live_panel.clear_protection()
        # the range about to be scanned, whatever the catalogue range
        # the axes were set from
        self.plot_renderer.widen_axes(
            ua=(settings.ua.start, settings.ua.stop),
            ug1=(settings.ug1.start, settings.ug1.stop))
        log.info("Starting scan: lamp=%s id=%s",
                 self._app_ctx.get_current_tube_type(),
                 self._app_ctx.get_current_lamp_id())
        self.scan_ctrl.start_scan(self.client, settings)

    def _a_range_is_refused(self) -> bool:
        """Say what is wrong with a range that is not to be scanned: it goes down
        (``check_that_the_ranges_rise``: a maximum typed below the minimum of
        the card), or lies between two voltages and has no step - it gave
        curves of a single point without a word. (The step of the grid is
        found by itself where none is set.) Or a screen that follows the anode
        would have to go past its supply: it stayed at its 300 V, and the points
        were filed as those of a screen 50 V above the anode."""
        ranges = [("common.Ua", self.ua_start, self.ua_stop, self.ua_step),
                  ("common.Ug1", self.ug1_start, self.ug1_stop, None)]
        if not self._is_triode and not self.ug2_track_radio.isChecked():
            ranges.append(("common.Ug2", self.ug2_start, self.ug2_stop, self.ug2_step))
        for name, start, stop, step in ranges:
            wrong = ("msg.Scan_range_goes_down" if start.value() > stop.value()
                     else "msg.Scan_without_a_step"
                     if step is not None and step.value() == 0.0 and start.value() != stop.value() else "")
            if wrong:
                QMessageBox.warning(self, t("scan.Scan_ranges"), t(
                    wrong, name=t(name), start=f"{start.value():g}", stop=f"{stop.value():g}"))
                return True
        most, offset = self.ug2_stop.maximum(), self.ug2_offset.value()
        if not self._is_triode and self.ug2_track_radio.isChecked() and self.ua_stop.value() + offset > most:
            QMessageBox.warning(self, t("scan.Scan_ranges"), t(
                "msg.Scan_screen_past_its_supply", ua=f"{self.ua_stop.value():g}", offset=f"{offset:g}",
                ug2=f"{self.ua_stop.value() + offset:g}", most=f"{most:g}", reach=f"{most - offset:g}"))
            return True
        return False

    def _scan_settings(self, uh: float = 0.0, ih: float = 0.0) -> ScanSettings:
        """The scan the fields describe, on a heater of its own (V or A;
        neither - on the one that stands)."""
        ug1_step = (self.ug1_step.value()
                    or self._auto_ug1_step(self.ug1_start.value(), self.ug1_stop.value()))
        return ScanSettings(
            ua=ScanRange(self.ua_start.value(), self.ua_stop.value(), self.ua_step.value()),
            ug1=ScanRange(self.ug1_start.value(), self.ug1_stop.value(), ug1_step),
            ug2=ScanRange(self.ug2_start.value(), self.ug2_stop.value(), self.ug2_step.value()),
            uh=uh,
            ih=ih,
            an=self.anode_group.checkedId(),
            is_triode=self._is_triode,
            ug2_track_ua=self.ug2_track_radio.isChecked(),
            ug2_offset=self.ug2_offset.value(),
            calibration=self.calibration,
            **self._what_a_run_is_held_to(),
            ua_settle_per_volt_s=self.app_config.scan_ua_settle_per_volt_s,
            ua_settle_base_s=self.app_config.scan_ua_settle_base_s,
            ua_tolerance=self.app_config.scan_ua_tolerance,
            ua_retries=self.app_config.scan_ua_retries,
            ug1_settle_per_volt_s=self.app_config.scan_ug1_settle_per_volt_s,
            ug1_settle_base_s=self.app_config.scan_ug1_settle_base_s,
            ug1_tolerance=self.app_config.scan_ug1_tolerance,
            ug1_retries=self.app_config.scan_ug1_retries,
            ug2_settle_per_volt_s=self.app_config.scan_ug2_settle_per_volt_s,
            ug2_settle_base_s=self.app_config.scan_ug2_settle_base_s,
            ug2_tolerance=self.app_config.scan_ug2_tolerance,
            ug2_retries=self.app_config.scan_ug2_retries,
            ia_samples=self.ia_samples_spin.value(),
            ia_outlier_ratio=self.app_config.scan_ia_outlier_ratio,
            ia_outlier_reread_samples=(
                self.app_config.scan_ia_outlier_reread_samples),
            refine_enabled=self.refine_cb.isChecked(),
            refine_max_depth=self.app_config.scan_refine_max_depth,
            refine_min_step_ua=self.app_config.scan_refine_min_step_ua,
            refine_onset_ma=self.app_config.scan_refine_onset_ma,
            refine_curvature_thr=self.app_config.scan_refine_curvature_thr,
            refine_gradient_ratio=self.app_config.scan_refine_gradient_ratio,
            refine_ig2_delta_min=self.app_config.scan_refine_ig2_delta_min,
            refine_delta_ia_thr=self.app_config.scan_refine_delta_ia_thr,
            down_max_step_v=self.app_config.scan_down_max_step_v,
            comm_retries=self.app_config.scan_comm_retries,
            warmup_s=float(self.preheat_seconds.value()),
            # (of a scan without a heater of its own the user is asked instead)
            warm_up_left_s=self._warm_up_before_a_scan_s() if uh > 0 or ih > 0 else 0.0,
        )

    def _show_the_size_of_the_scan(self) -> None:
        """How large the scan of the fields is, where its progress is shown
        once it runs: the ones a tube is chosen with came to 1331 points, and
        half an hour under them was a surprise. What a scan just ended has
        taken stays there until something is changed."""
        if self.scan_in_progress:
            return
        settings = self._scan_settings()
        self.scan_progress_bar.setValue(0)
        self.scan_progress_bar.setFormat(t(
            "action.Scan_size_refined" if settings.refine_enabled else "action.Scan_size",
            points=scan_point_count(settings),
            minutes=max(1, round(scan_takes_s(settings) / S_PER_MIN))))

    def _stamp_the_scan(self, tube_type: str, mode: str, *,
                        follows: bool) -> None:
        """Say of the points of the current scan on the plots what they are:
        the tube — the limits and the analysis of the scan stay those of it
        when another is picked for the next run; the mode — a triode has no
        screen whatever its screen channel reads; whether the screen
        *follows* the anode, so that the curves keep their grouping when the
        next run is armed in the other mode (see
        ``PlotManager.set_scan_ug2_track``)."""
        self.plot_mgr.set_scan_ug2_track(follows)
        self.plot_mgr.scan_tube_type = tube_type
        self.plot_mgr.scan_mode = mode

    def _stamp_the_finished_scan(self, record: Dict, ctx: _ScanRunContext) -> None:
        """The same when its points come whole at the end: the plots may have
        been cleared while it ran, and what they knew of it with them. The
        Health tab hears which lamp a test may be made of next."""
        self._stamp_the_scan(record["tube_type"], record["scan"]["ug2_mode"],
                             follows=ctx.is_triode or ctx.ug2_track)
        self.plot_mgr.take_the_run(record)
        self.health_tab.note_the_scan(record)

    def _forget_the_scan_cleared(self) -> None:
        """The scan was taken off the plots: its record and its verdict go
        with it. Left behind, the verdict came back beside empty plots when
        a tube of its type was chosen — under the ID of another one."""
        if self.scan_in_progress or self.plot_mgr.scan_points():
            return
        self.records.scan = None
        self._say_the_verdict("")
        if self._srk_said is self._srk_line_of_the_scan:
            # (an S/R/K measured by its button since is not of the scan)
            self._srk_said = NOTHING_SAID
            self.srk.forget_the_results()
            lamp = find_lamp(self.lamps, self.lamp_combo.currentText())
            if lamp is not None:
                self._show_the_srk_line_of(lamp)

    def _forget_the_last_run(self) -> None:
        """Take off the screen the S/R/K and the quality verdict of the
        scan being replaced: its points are gone, and they describe
        nothing on the plot. Its record goes with them — a report or a
        file made while the run goes on would name the lamp before — and
        the S/R/K measured before the run are not of it."""
        self.records.scan = None
        self._srk_said = NOTHING_SAID
        self.srk.forget_the_results()
        self.records.srk_of_the_scan = self.srk.srk_results
        lamp = find_lamp(self.lamps, self.lamp_combo.currentText())
        # the catalogue values of the connection the run about to start
        # takes the tube in
        self._show_srk_line(self.srk.format_srk(
            None, None, None, lamp=lamp, mode=self._current_ug2_mode()))
        self.quality_label.setText("")

    def _zone_of_run(self, ctx: _ScanRunContext) -> Dict:
        """The S/R/K zone for the points of a finished run.

        Its bounds are read from the controls as they stand while the tube
        of the run stands there (the zone is tuned while the scan runs) and
        as they stood for it once another is chosen; how the screen was
        driven comes from the RUN. The controls may already describe the run
        armed next, and a zone that takes a triode-connected scan for a
        screen sweep finds none of its points.
        """
        zone = {
            **self.run_labels.of_the_run()["_zone"],
            "is_triode": ctx.is_triode,
            "ug2_track_ua": ctx.ug2_track and not ctx.is_triode,
        }
        # the offset belongs to a screen that follows the anode; a run
        # without one had no offset, and its record carries none
        if zone["ug2_track_ua"]:
            zone["ug2_offset"] = ctx.ug2_offset
        else:
            zone.pop("ug2_offset", None)
        return zone

    def _meta_and_zone_of_run(self, ctx: _ScanRunContext) -> Tuple[Dict, Dict]:
        """Metadata of the finished run and the zone its S/R/K is
        computed in; the file records that same zone."""
        zone = self._zone_of_run(ctx)
        scan_meta = self.run_labels.record_for_the_file()
        self.records.scan = scan_meta  # what a report of the scan reads
        # (the complete measurement replaces it once its S/R/K are in)
        scan_meta["_zone"] = zone
        # how the curves of the run ended, where the run said so (a run
        # that failed gives no summary): a report of the measurement
        # must tell a curve stopped by a limit from the end of the tube
        summary = self._scan_summary
        if summary is not None:
            scan_meta[CURVE_OUTCOMES_KEY] = curve_outcomes(
                summary.get("curves", []))
            # The heater it was on: the field said 6.3 V of a tube measured
            # cold, and the report of it "replace, 0 %".
            scan_meta["scan"].update({key: round(summary[key], _HEATER_DIGITS)
                                      for key in ("uh", "ih") if key in summary})
        elif not (scan_meta["scan"].get("uh") or scan_meta["scan"].get("ih")):
            scan_meta["scan"].update(self._heater_by_the_points(scan_meta["tube_type"]))
        return scan_meta, zone

    def _heater_by_the_points(self, tube_type: str) -> Dict[str, float]:
        """The heater a run that failed has found - it did not heat the tube
        itself, and gave no summary to say so: as its points read it, V, or A
        of a tube heated by its current."""
        lamp = find_lamp(self.lamps, tube_type)
        key = "ih" if lamp is not None and lamp.uh <= 0.0 < lamp.ih else "uh"
        read = [float(point.get(key) or 0.0) for point in self.scan_ctrl.points_of_the_run]
        return {key: round(median(read), _HEATER_DIGITS)} if read else {}

    def _run_ctx_for_finish(self) -> _ScanRunContext:
        """Run context of the scan being finished (see _ScanRunContext).

        Defensive twin of ``LabelsOfTheRun.record_for_the_file``: without a recorded
        context (never the case for a scan started by ``_run_scan``) the
        current UI state is used — loudly, since it may describe the run
        armed next rather than the one that produced the points.
        """
        if self._scan_run_ctx is not None:
            return self._scan_run_ctx
        log.warning(
            "No scan-start run context — using the CURRENT UI state for "
            "the after-scan SRK; it may not match the finished run")
        return _ScanRunContext(
            is_triode=self._is_triode,
            ug2_track=self.ug2_track_radio.isChecked(),
            ug2_offset=self.ug2_offset.value(),
            calibration=self.calibration.for_a_run(),
            limits=self._run_limits(),
            an=self.anode_group.checkedId(),
        )

    def _on_scan_started(self) -> None:
        self.run_btn.setEnabled(False)
        self._scan_summary = None  # reset — will be set by progress event

    def _stop_scan(self) -> None:
        """The Stop button: of the scan, of an S/R/K measured by itself or
        after one — with many repeats those are minutes under voltage — and of
        a test started on the Health tab: whoever presses it wants the voltage
        off, and it did nothing there."""
        if self.srk.drives_the_tester:
            # (it says so itself when it has stopped, and asks for its reset)
            self.srk.worker.stop()
            return
        if (self._hw_busy_reason() == HW_BUSY_HEALTH
                or self.health_tab.waits_for_its_preheat):
            # (one that waits for its preheat begins by itself after it)
            self.health_tab._stop_keep_heater()
            return
        drives = self._hw_busy_reason()
        if drives in (None, HW_BUSY_PREHEAT):
            self._answer(
                t('conn.Nothing_to_stop', button=t('conn.Reset_all')) if drives is None
                else t('conn.Only_a_preheat_runs', stop=t('heat.Stop'), button=t('conn.Reset_all')))
            return
        # Defer the output reset to _on_scan_finished. stop_scan() only flags
        # the worker, which keeps running (settle / verify-retry) for up to one
        # point. Resetting outputs now would race the still-live worker, whose
        # verify-retry could re-assert Ua/Ug2 *after* the reset and leave the
        # lamp energized. The reset is asked for once the worker has actually
        # finished.
        self.scan_ctrl.stop_scan()

    def _on_point(self, point: Dict) -> None:
        """What a scan tells as it runs: a point it has taken, or an event of
        its course, which holds no readings to be drawn."""
        if point.get("event"):
            self._hear_an_event_of_the_scan(point)
        else:
            self._take_a_point_of_the_scan(point)

    def _hear_an_event_of_the_scan(self, told: Dict) -> None:
        event = told["event"]
        if event == SCAN_EVENT_CURVE_DONE:
            self._show_the_curve_done(told)
        elif event == SCAN_EVENT_REFINE_COUNT:
            pass    # (scan_ctrl has counted them into scan_total_points)
        elif event == SCAN_EVENT_PROTECTION:
            self._update_live_from_point(told)
            self.live_panel.show_protection()
        elif event == SCAN_EVENT_HW_PROTECTION:
            self.live_panel.show_protection()
            self.scan_progress_bar.setFormat(t("msg.Hw_error_reset"))
        elif event == SCAN_EVENT_HEATER_RESTORING:
            self._hear_of_the_heater(told)
        elif event == SCAN_EVENT_HW_PROTECTION_CLEARED:
            self.live_panel.clear_protection()
            self._update_scan_time_format()
        elif event == SCAN_EVENT_SUMMARY:
            self._scan_summary = told

    def _hear_of_the_heater(self, told: Dict) -> None:
        """The heater of the run comes up and the tube warms up on it: before
        the first curve, and after a trip that took the heater off."""
        left = told.get("remaining_s")
        if not self.scan_ctrl.points_of_the_run:
            self.scan_ctrl.count_from_now()
        if left == 0:
            # (the way to the next point takes its time as well)
            self._update_scan_time_format()
            return
        self.scan_progress_bar.setFormat(
            t("msg.Heater_restoring") if left is None
            else t("msg.Heater_warms_the_tube", remaining=math.ceil(left)))
        if left is None:
            return
        if "uh" in told:
            # (stopped now, the tube has only the rest of its warm-up before it at
            # the next start: the window may not look itself meanwhile)
            self._watch_the_heater(told["uh"], told["ih"])
            self._update_live_from_point(told)
        else:
            self._say_the_readings_are_old('live.No_answer_tag')

    def _show_the_curve_done(self, told: Dict) -> None:
        plots = self.plot_mgr
        plots.refresh_ug2_combos(plots.points, keep_choice=True)
        plots.refresh_lamp_combos(keep_choice=True)
        if self.scan_in_progress:
            plots.render_curve_incremental(told)
            plots.current_curve_points = []
            plots.update_scan_marker()
            plots.give_the_stage_back_to_the_scan()
        else:
            plots.invalidate_cache()
            plots.render_all()

    def _take_a_point_of_the_scan(self, point: Dict) -> None:
        point.setdefault("series_id", 0)
        self.plot_mgr.points.append(point)
        self.plot_mgr.current_curve_points.append(point)
        if self.scan_total_points > 0:
            # (of the run, and not what is left of it on the plots)
            taken = len(self.scan_ctrl.points_of_the_run)
            percent = min(100, int(taken * 100 / self.scan_total_points))
            self.scan_progress_bar.setValue(percent)
            self._update_scan_time_format()
        if "uh" in point and "ih" in point:
            self._watch_the_heater(point["uh"], point["ih"])
        self._raise_ia_axis(point["ia"])
        self.plot.plot([point["ua"]], [point["ia"]], pen=None, symbol="o", symbolSize=5)
        self._update_live_from_point(point)
        self.conn_mgr.update_io_stats()

    def _update_scan_time_format(self) -> None:
        """Update progress bar format with elapsed / ETA times."""
        if self.scan_ctrl.scan_start_time is None:
            self.scan_progress_bar.setFormat("%p%")
            return
        elapsed = time.monotonic() - self.scan_ctrl.scan_start_time
        percent = self.scan_progress_bar.value()
        left = (f" / ~{clock_text(elapsed * (100 - percent) / percent)}"
                if percent > 0 else "")
        self.scan_progress_bar.setFormat(f"%p% — {clock_text(elapsed)}{left}")

    def _on_scan_failed(self, message: str) -> None:
        self.run_btn.setEnabled(not self._emergency_lock)
        self.scan_in_progress = False
        self.scan_progress_bar.setValue(0)
        self.scan_progress_bar.setFormat("%p%")
        log.warning("Scan failed: %s", message)
        # Off before anything is asked: the tube stood at the point where
        # the scan broke off for as long as the question waited.
        self._reset_outputs_after_scan(reset_heater=False)
        self.conn_mgr.set_poller_active(True)

        # (what the run has given, and not what is left of it on the plots:
        # they may have been cleared since)
        partial_points = self.scan_ctrl.points_of_the_run

        if partial_points:
            with self._the_scan_kept(partial_points, outputs_off=True):
                self._put_the_scan_on_the_plots(partial_points)
                self._keep_what_was_measured(partial_points, message)
        else:
            QMessageBox.critical(self, t('msg.Scan'), message)

    def _keep_what_was_measured(self, partial_points: List[Dict], message: str) -> None:
        # saved or not they stay on the plot, with the record of their run
        ctx = self._run_ctx_for_finish()
        scan_meta, zone = self._meta_and_zone_of_run(ctx)
        self._stamp_the_finished_scan(scan_meta, ctx)
        # (a window that closes asks nobody: what was measured is kept)
        keep = self._lets_the_tester_be or QMessageBox.question(
            self,
            t('msg.Scan_error'),
            t('msg.Scan_failed_partial', message=message, count=len(partial_points)),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        ) == QMessageBox.Yes
        if keep:
            lamp = find_lamp(self.lamps, scan_meta["tube_type"])
            self.srk.compute_from_scan(
                partial_points, zone, scan_meta, lamp=lamp,
                is_triode=ctx.is_triode, outputs_off=True)
        else:
            self.plot_mgr.invalidate_cache()
            self.plot_mgr.render_all()

    def _put_the_scan_on_the_plots(self, points: List[Dict]) -> None:
        """All that a run has given, beside what is shown from Compare: some of
        it may have been cleared off as it ran."""
        for p in points:
            p.setdefault("series_id", 0)
        compare_overlay = [p for p in self.plot_mgr.points if p.get("series_id", 0) != 0]
        self.plot_mgr.points = list(points) + compare_overlay
        self._widen_axes_to(points)
        self.working_line.invalidate()

    @contextmanager
    def _the_scan_kept(self, points: List[Dict], *, outputs_off: bool) -> Iterator[None]:
        """Around what is made of a scan at its end. Any of it may fail: then
        the voltages of the run go off before anything else (*outputs_off* -
        the caller has asked for that), and what was measured is saved with
        the record of its run, be it without an S/R/K. An S/R/K that has begun
        by then sees to both itself."""
        try:
            yield
        except Exception:
            if self._hw_busy_reason() != HW_BUSY_SRK:
                if not outputs_off:
                    self._reset_outputs_after_scan(reset_heater=False)
                self.srk.measure_btn_enabled.emit(True)
                self.conn_mgr.set_poller_active(True)
                if points:
                    record = self.run_labels.record or {}
                    with whatever_fails():
                        record = self.run_labels.record_for_the_file()
                    with whatever_fails():
                        self._on_scan_measurement({**record, "points": points}, points)
            raise

    def _on_scan_comm_error(self, question: ScanQuestion) -> None:
        """The run cannot go on by itself: what happened, what stands on the
        tube while this waits, and what comes of either answer. Closed
        without a button it ends the run."""
        lost = question.about == ASKS_ABOUT_THE_LINK
        if lost:
            # it may stand for long: what the panels show is what the tester
            # gave before it
            self._say_the_readings_are_old('live.No_answer_tag')
        collected = len(self.scan_ctrl.points_of_the_run)
        happened = what_broke_it_off(question.failure)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(t('msg.Scan_link_lost_title' if lost
                             else 'msg.Scan_trip_title'))
        box.setText("\n".join((
            happened,
            t('msg.Scan_tube_is_off') if question.outputs_off
            else warned(t('msg.Scan_tube_may_be_on')))))
        box.setInformativeText("\n\n".join((
            t('msg.Scan_look_at_the_cable' if lost else 'cal.Wiz_clear_the_error'),
            t('msg.Scan_goes_on_from_the_next', count=collected) if collected or not lost
            else t('msg.Scan_goes_on_without_points'))))
        go_on = box.addButton(t('msg.Scan_go_on'), QMessageBox.ButtonRole.AcceptRole)
        end_it = box.addButton(t('msg.Scan_end_here'), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(go_on)
        box.setEscapeButton(end_it)
        box.exec()
        self.scan_ctrl.respond_comm_error(
            COMM_RETRY if box.clickedButton() is go_on else COMM_ABORT)

    def _on_scan_finished(self, points: List[Dict]) -> None:
        self.run_btn.setEnabled(not self._emergency_lock)
        self.scan_in_progress = False
        with self._the_scan_kept(points, outputs_off=False):
            self._take_the_scan(points)

    def _show_how_far_it_came(self) -> None:
        """The bar of a scan that is over: full with what it has taken - or
        where a scan that was stopped, or broken off, came to. Full and green
        over 7 points of 20 it told of a scan that was done. (No summary comes
        of one whose wire an emergency stop took before its first reading.)"""
        if self._scan_summary is None or ended_early(self._scan_summary):
            self.scan_progress_bar.setFormat(t("action.Scan_cut_short"))
            return
        self.scan_progress_bar.setValue(100)
        if self.scan_ctrl.scan_start_time is not None:
            took = time.monotonic() - self.scan_ctrl.scan_start_time
            self.scan_progress_bar.setFormat(f"100% — {clock_text(took)}")
        else:
            self.scan_progress_bar.setFormat("%p%")

    def _take_the_scan(self, points: List[Dict]) -> None:
        self._show_how_far_it_came()

        # Zero outputs now that the worker has actually finished, when the
        # user stopped the scan (reset deferred from _stop_scan) or there is
        # no data. Doing it here — not in _stop_scan — prevents a live
        # verify-retry from re-asserting HV after the reset.
        cut_short = (self.scan_ctrl.scan_was_stopped or self._emergency_lock
                     or (self._scan_summary or {}).get("ended_by") is not None)
        if cut_short or not points:
            self._reset_outputs_after_scan(reset_heater=False)
            self.conn_mgr.set_poller_active(True)
        if not points:
            self._tell_how_the_scan_went()
            return

        self._put_the_scan_on_the_plots(points)

        # Everything describing the finished RUN comes from the frozen
        # context — the widgets may already be armed for the next one.
        # SRK's own options (repeats, Ug1 sweep) stay live: they describe
        # the SRK measurement about to happen, not the finished scan.
        ctx = self._run_ctx_for_finish()
        scan_meta, zone = self._meta_and_zone_of_run(ctx)
        self._stamp_the_finished_scan(scan_meta, ctx)
        above = zone["ua_max"] > ctx.ua_top     # (the zone was raised as the scan ran)
        of_its_own = (self.srk_measure_separately.isChecked()
                      and self.conn_mgr.is_connected)
        if of_its_own and not cut_short and not above:
            # Measure SRK at corner points after scan. Never after a stop,
            # the emergency one least of all, over a short, nor without a
            # heater: the measurement put 240 V on the anode and 250 V on the
            # screen again, of itself.
            self.records.srk_measured_on = MeasuredOn(
                scan_meta["tube_type"], scan_meta["lamp_id"], ctx.an, scan_meta["name"])
            self.srk.measure_after_scan(
                self.client, zone, self.app_config, ctx.calibration,
                ctx.ug2_track, ctx.ug2_offset,
                self.srk_repeats.value(),
                pending_points=points, pending_meta=scan_meta,
                is_triode=ctx.is_triode,
                ug1_sweep=self.srk_sweep_cb.isChecked(),
                limits=ctx.limits,
                lamp=find_lamp(self.lamps, scan_meta["tube_type"]),
                an=ctx.an,
                tester_heats=not heater_is_dead(points[-1].get("uh", 0.0), points[-1].get("ih", 0.0),
                                                by_voltage=False),
            )
        else:
            # Compute SRK from scan data — the lamp comes from the frozen
            # metadata, so re-selecting the combo mid-scan cannot compare
            # these points against another tube's reference.
            lamp = find_lamp(self.lamps, scan_meta["tube_type"])
            self.srk.compute_from_scan(
                points, zone, scan_meta, lamp=lamp, is_triode=ctx.is_triode,
                note=("" if not of_its_own
                      else t('srk.Not_measured_after_a_stop') if cut_short
                      else t('srk.Not_measured_above_the_card')),
                outputs_off=cut_short)

    def _on_scan_measurement(self, measurement: Dict,
                             points: List[Dict]) -> None:
        """The measurement of the scan on the plot is complete: keep its
        record — what a report of the scan describes (the settings of
        the run, the S/R/K with how they were obtained, how the curves
        ended) — and save it. The S/R/K results standing in the
        controller at this moment are the ones of the record: results
        that appear later come from a measurement of their own."""
        self.records.scan = measurement
        self.records.srk_of_the_scan = self.srk.srk_results
        self._srk_line_of_the_scan = self._srk_said
        self._save_and_display_measurement(measurement, points)
        # (cleared off the plots while its S/R/K was being measured)
        self._forget_the_scan_cleared()

    def _save_and_display_measurement(self, measurement: Dict, points: List[Dict]) -> bool:
        """Save measurement and update UI. Whether there is a file of it: one
        the disk has refused stays on the plots and in the comparison till the
        program is closed."""
        tube_type = measurement["tube_type"]
        lamp_id = measurement["lamp_id"]
        # A save failure is recoverable: Retry / Save As / keep
        # in-memory. The in-memory compare entry + plot + summary below run
        # either way. (Serialization bugs raise TypeError — a programming
        # error left to propagate, per the failure-visibility policy.)
        path = save_with_recovery(
            self,
            lambda: save_measurement(tube_type, lamp_id, measurement),
            measurement,
            suggested_filename(tube_type, lamp_id,
                               str(measurement.get("timestamp", ""))),
        )
        entry = {
            "lamp_type": tube_type,
            "lamp_id": lamp_id,
            "timestamp": measurement["timestamp"],
            "name": measurement.get("name", ""),
            "mfg_date": measurement.get("mfg_date", ""),
            "points": measurement.get("points", []),
            "data": measurement,
        }
        if path is not None:
            # (what is done to the measurement in Compare goes into its file)
            entry["path"] = str(path)
        self.compare_tab.add_entry(entry)

        if points:
            # (one without points has no verdict, and takes none away)
            self._show_the_verdict_of(measurement)

        # the measurement is kept, and its summary has to be shown
        with whatever_fails():
            self.plot_mgr.refresh_lamp_combos(keep_choice=True)
            self.plot_mgr.refresh_ug2_combos(self.plot_mgr.points, keep_choice=True)
            self.plot_mgr.invalidate_cache()
            self.plot_mgr.render_all()

        self._tell_how_the_scan_went(saved=path is not None)
        return path is not None

    def _tell_how_the_scan_went(self, *, saved: bool = True) -> None:
        """The summary of a scan that has ended, once - and of one that has
        ended before its first point as well."""
        summary, self._scan_summary = self._scan_summary, None
        # (nobody reads it of a scan ended by closing the window)
        if summary is not None and not self._lets_the_tester_be:
            ctx = self._run_ctx_for_finish()
            self._show_scan_summary_dialog(
                summary, screen_levels=not (ctx.is_triode or ctx.ug2_track), saved=saved)

    def _show_the_verdict_of(self, measurement: Optional[Dict]) -> None:
        """The verdict of a scan. It stands beside the zone and the card
        values of the tube chosen: shown while that is the tube of the
        scan, it goes with another one and comes back with its own. Under the
        ID of the next lamp of the type it says whose it is."""
        points = (measurement or {}).get("points") or []
        if not points or measurement["tube_type"] != self.lamp_combo.currentText():
            self._say_the_verdict("")
            return
        self._update_quality_label(
            points, find_lamp(self.lamps, measurement["tube_type"]),
            measurement.get("srk"),
            mode=get_ug2_mode({"data": measurement, "points": points}),
            measured_on=(measurement["tube_type"], measurement["lamp_id"]))

    def _show_scan_summary_dialog(self, summary: Dict, screen_levels: bool = True,
                                  saved: bool = True) -> None:
        """(what is in it: ``scan_words.summary_text``)"""
        QMessageBox.information(
            self, t("msg.Scan_cut_short_title" if ended_early(summary) else "msg.Scan_summary_title"),
            summary_text(summary, screen_levels=screen_levels, saved=saved))

    def _update_quality_label(self, points: List[Dict], lamp: Optional[LampConfig],
                              srk: Optional[Dict] = None,
                              mode: Optional[str] = None,
                              measured_on: Optional[Lamp] = None) -> None:
        """Update quality verdict label from measurement data. ``mode``
        — the mode the points were taken in: a pentode measured
        triode-connected is not read against its pentode values;
        ``measured_on`` — the lamp, named where it is not the one on the
        panel."""
        def said(text: str) -> str:
            return text if measured_on is None else self._with_its_lamp(measured_on, text)

        if not lamp or not points:
            self._say_the_verdict("")
            return
        report = compute_quality(points, lamp, srk, mode=mode)
        # a scan that does not reach around the catalogue point has no
        # current to compare: the label says so, whatever else it says
        not_measured = (t('msg.Quality_point_not_measured')
                        if report.point_not_measured else "")
        if report.verdict == VERDICT_NA:
            self.quality_label.setStyleSheet(
                f"{STYLE_BOLD} {text_color_style(COLOR_MID_GRAY)}")
            # no verdict for a screen that followed the anode at a
            # distance: the catalogue gives the connection with the
            # screen on it — and the label says that is why
            self._say_the_verdict(said(
                t('msg.Quality_screen_off',
                  screen=tracked_screen_text(report.screen_offset_v))
                if report.screen_offset_v is not None
                else t('msg.Quality_cold') if report.cold else not_measured))
            return
        ia_str = f"{report.ia_pct:.0f}" if report.ia_pct is not None else NO_VALUE
        s_str = of_slopes(f"{report.s_pct:.0f}" if report.s_pct is not None else NO_VALUE, srk or {})
        text = t('msg.Quality_verdict', verdict=health_verdict_text(report.verdict), ia=ia_str, s=s_str)
        if not_measured:
            text += PARTS_SEPARATOR + not_measured
        color = QUALITY_COLORS.get(report.verdict, COLOR_MID_GRAY)
        self.quality_label.setStyleSheet(f"{STYLE_BOLD} {text_color_style(color)}")
        self._say_the_verdict(said(text))

    def _say_the_verdict(self, text: str) -> None:
        """The verdict beside the zone; whole in the tooltip, with what it goes
        by: the row it stands in is narrower than some of them."""
        self.quality_label.setText(text)
        self.quality_label.setToolTip(
            f"{text}\n\n{verdict_scale('tip.Quality_verdict', t)}" if text else "")
