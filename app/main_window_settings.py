"""Settings & lamp-application mixin for MainWindow.

Owns the zone and the record of a run as the controls have them, and
what the card of a tube fills.

Methods:
  - ``_zone_dict`` — collect zone spinbox values into a dict for
    ``SrkController``
  - ``_build_scan_metadata`` — full measurement metadata for
    ``save_measurement``
  - ``_apply_lamp`` — push ``LampConfig`` (Ua/Ug1/Ug2 ranges, limits)
    into the controls of the next run, and hand it to the amplifier tab
  - ``_apply_plot_ranges`` — push ``lamp.ranges`` to
    ``PlotRenderer.apply_ranges``
  - ``_controls_of_the_settings`` — where the values of the settings
    file stand in the window (``ScanSettingsFile`` saves and loads them)

Host class (MainWindow) provides via __init__:
  - self.lamps, self.app_config, self.lamp_panel (LampPanel),
    self.plot_renderer (PlotRenderer), self.plot_mgr (PlotManager),
    self.live_panel, self.amp_control_panel, self.compare_tab
  - state: _is_triode, _topology, _pig2_max_val
  - widget refs from MainWindowBuilders mixin (zone_*, ua/ug1/ug2 spinboxes,
    measurement_name_edit, lamp_combo, srk_label, preheat_*, pa_max_input,
    pg2_max_input, ua_max_input, ia_max_input, ia_max_limit_input,
    load_line_*, ug2_track_radio, ug2_offset, ug2_mode_*, ia_samples_spin,
    ug2_calc_combo, plot_line_width, anode_group)
  - helpers: _set_ug2_visibility, _tube_of_this_tab_changed
  - _filled_by_the_card (FilledFields of the Measure tab)
  - self.amplifier (AmplifierController): takes the tube chosen
  - self.run_labels (LabelsOfTheRun): whose the labels on the panel are
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Dict, Tuple

from PySide6.QtCore import QSignalBlocker

from app.run_labels import UNNAMED_SCAN
from lm19.config import LampConfig, find_lamp
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.scan_settings import Place

log = logging.getLogger(__name__)

# ── module local constants ──
# Fallback Pa_max (W) applied when the selected lamp has no configured
# value: the limit a run is held to, and what the fields of the plots and of
# the amplifier show, so a previously selected (possibly higher-power)
# lamp's limit is never silently reused.
DEFAULT_PA_MAX_W = 12.5

# The S/R/K zone a lamp is selected with: this far either side of the anode
# voltage of its card, and this wide in grid bias, with the bias of the card in
# the middle. (Up from it, S was read 0.2 V nearer to zero: 115 % for a 6N3P of
# 104; and a scan up to the bias of the card did not reach the middle at all.)
_ZONE_UA_MARGIN_V = 10.0
_ZONE_UG1_SPAN_V = 0.4


class MainWindowSettings:
    """Mixin: what the controls of the next run say, and what a card fills them with."""

    def _zone_dict(self) -> Dict:
        """The zone of the fields for SrkController: it lies between its bounds
        whichever of them was typed into which field - walked from the wrong
        one it stood an EL84 at 128 % of its power, or had no S."""
        ua_min, ua_max = sorted((self.zone_ua_min.value(), self.zone_ua_max.value()))
        ug1_min, ug1_max = sorted((self.zone_ug1_min.value(), self.zone_ug1_max.value()))
        return {
            "ua_min": ua_min,
            "ua_max": ua_max,
            "ug1_min": ug1_min,
            "ug1_max": ug1_max,
            "ug2": self.zone_ug2.value(),
            "is_triode": self._is_triode,
            "ug2_track_ua": self.ug2_track_radio.isChecked(),
            "ug2_offset": self.ug2_offset.value(),
        }

    def _scan_meta_live_fields(self) -> Dict:
        """Fields that label the MEASUREMENT rather than describe the run.

        The user routinely types the name / lamp id and tunes the SRK
        zone while the scan is running, so these are read again at save
        time (``LabelsOfTheRun.record_for_the_file``) instead of being frozen at
        start — while the tube of the run stands on the panel
        (``LabelsOfTheRun.of_the_run``). Of the zone only the bounds are the
        user's to tune: how the screen was driven belongs to the run, and the scan flow
        writes the zone it computes the SRK in over this one.
        """
        out: Dict = {
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "lamp_id": self.lamp_panel.lamp_id(),
            "name": self.measurement_name_edit.text().strip(),
            "_zone": self._zone_dict(),
        }
        mfg_date = self.lamp_panel.mfg_date()
        if mfg_date:
            out["mfg_date"] = mfg_date
        return out

    def _build_scan_metadata(self) -> Dict:
        """Build measurement metadata dict from current UI state.

        The record carries the controls the run is made with and only
        those: the screen levels of a screen on its own supply, the
        offset of one that follows the anode — a true triode has
        neither — and whether the curves were refined, with how many
        current samples a point was read."""
        live = self._scan_meta_live_fields()
        mode = self._current_ug2_mode()
        # (without a preheat the run sets no heater: it takes the tube on the
        # one it finds, and its summary says which that was)
        own_heater = self.preheat_enabled.isChecked()
        scan: Dict = {
            "ua": {"start": self.ua_start.value(), "stop": self.ua_stop.value(), "step": self.ua_step.value()},
            "ug1": {"start": self.ug1_start.value(), "stop": self.ug1_stop.value(), "step": self.ug1_step.value()},
            "uh": self.uh_input.value() if own_heater else 0.0,
            "ih": self.ih_input.value() if own_heater else 0.0,
            "an": self.anode_group.checkedId(),
            "ug2_track_ua": mode == TOPOLOGY_TRIODE_CONNECTED,
            "ug2_mode": mode,
            # the protection limits the run is made with: a curve
            # cut short by one of them is read against it
            "pa_max_w": self._pa_max_of_the_tube(),
            "pa_over_pct": self.pa_over_pct.value(),
            "pig2_max_w": self._pig2_max_val or 0.0,
            "pig2_over_pct": self.pig2_over_pct.value(),
            "refine": self.refine_cb.isChecked(),
            "ia_samples": self.ia_samples_spin.value(),
        }
        if mode == TOPOLOGY_PENTODE:
            scan["ug2"] = {"start": self.ug2_start.value(),
                           "stop": self.ug2_stop.value(),
                           "step": self.ug2_step.value()}
        elif mode == TOPOLOGY_TRIODE_CONNECTED:
            scan["ug2_offset"] = self.ug2_offset.value()
        meta: Dict = {
            "timestamp": live["timestamp"],
            "tube_type": self.lamp_combo.currentText(),
            "lamp_id": live["lamp_id"],
            "name": live["name"] or UNNAMED_SCAN,
            "topology": self._topology,
            "scan": scan,
            "_zone": live["_zone"],
        }
        if "mfg_date" in live:
            meta["mfg_date"] = live["mfg_date"]
        return meta

    def _apply_lamp(self, tube_type: str) -> None:
        """Another tube is chosen, or its card reads otherwise: it fills the
        controls of the next run, and everything that shows a tube is told."""
        lamp = find_lamp(self.lamps, tube_type)
        if not lamp:
            return
        self.run_labels.leave_for(lamp.tube_type)
        self._is_triode = lamp.is_triode
        self._topology = lamp.topology
        self._give_the_card_to_the_plots(lamp)
        self._set_ug2_visibility(not lamp.is_triode)
        self.lamp_panel.apply_lamp(lamp)
        self._fill_the_ranges(lamp)
        self._fill_the_heater(lamp)
        self._fill_the_zone(lamp)

        self._show_the_srk_line_of(lamp)
        self._show_the_verdict_of(self.records.scan)
        self._judge_the_readings()
        # The new lamp changes what counts as an off-nominal heater
        # setpoint, so the inline markers must be re-judged.
        self.manual_tab.refresh_heater_setpoint_warnings()
        self._tell_the_row_of_the_preheat(lamp)
        self._tube_of_this_tab_changed(lamp.tube_type)

        self._fill_the_limits(lamp)
        self._apply_plot_ranges(lamp)

        self._filled_by_the_card.note(but=self.amp_control_panel.card_fields())
        self.amplifier.take_the_tube_chosen(lamp)
        self.run_labels.stands_there(lamp.tube_type)
        # (a triode has no levels of the screen, whatever its fields hold)
        self._show_the_size_of_the_scan()

    def _give_the_card_to_the_plots(self, lamp: LampConfig) -> None:
        """Before any field is filled: each of them draws the plots anew, and what is
        of the tube chosen there - whose the limits without a name are, the slope of a
        card - would be of the one before, until the next redraw."""
        self.plot_mgr.w["pig2_max_val"] = lamp.pig2_max
        self.plot_mgr.w["nominal_s"] = lamp.s if lamp.s > 0 else None
        # the card itself: the slope drawn is the one of the
        # connection the shown data were taken in
        self.plot_mgr.w["nominal_lamp"] = lamp
        self.plot_mgr.set_triode(lamp.is_triode)
        # (the series it stands over are those of this tube, with the same fields too)
        self.plot_mgr.show_the_zone()

    # ── what the card of a tube fills ──

    def _fill_the_ranges(self, lamp: LampConfig) -> None:
        self.ua_start.setValue(lamp.ranges["ua"].min)
        self.ua_stop.setValue(lamp.ranges["ua"].max)
        # Per-lamp screen cap BEFORE the values: Qt clamps the
        # current value on setMaximum, so the order matters when switching
        # from a lower-cap lamp to a higher-cap one.
        self.ug2_start.setMaximum(lamp.limits["ug2_max"])
        self.ug2_stop.setMaximum(lamp.limits["ug2_max"])
        self.ug2_start.setValue(lamp.ranges["ug2"].min)
        self.ug2_stop.setValue(lamp.ranges["ug2"].max)
        ug1_min, ug1_max = self._grid_range_of(lamp)
        self.ug1_start.setValue(ug1_min)
        self.ug1_stop.setValue(ug1_max)
        self.ug1_step.setValue(lamp.scan_ug1_step)

    @staticmethod
    def _grid_range_of(lamp: LampConfig) -> Tuple[float, float]:
        """The range of the grid as it is commanded, below zero: a card may
        give it without its sign."""
        ug1_min, ug1_max = lamp.ranges["ug1"].min, lamp.ranges["ug1"].max
        if ug1_min >= 0 and ug1_max >= 0:
            return -ug1_max, -ug1_min
        return ug1_min, ug1_max

    def _fill_the_heater(self, lamp: LampConfig) -> None:
        """Switching the lamp selection must not push heater commands to the
        device; block signals so _on_uh_changed/_on_ih_changed don't fire.
        Per-lamp heater caps applied BEFORE the values and inside
        the signal block: setMaximum may clamp the current value, and that
        clamp must neither command the heater nor clip the new nominal."""
        with QSignalBlocker(self.uh_input), QSignalBlocker(self.ih_input):
            self.uh_input.setMaximum(lamp.limits["uh_max"])
            self.ih_input.setMaximum(lamp.limits["ih_max"])
            self.uh_input.setValue(lamp.uh)
            self.ih_input.setValue(lamp.ih)

    def _fill_the_zone(self, lamp: LampConfig) -> None:
        """The zone keeps its size where the instrument does not reach around
        the point of the card, or the card does not (a tube may be specified
        at its limit): a 6L6G is specified at 350 V, the triode of an
        ECL82 at 0 V on the grid, and a zone of 300..300 V or of 0.0..0.0 V
        has no slope to measure."""
        ua_top = min(lamp.ua + _ZONE_UA_MARGIN_V, lamp.ua_reach)
        self.zone_ua_min.setValue(ua_top - 2.0 * _ZONE_UA_MARGIN_V)
        self.zone_ua_max.setValue(ua_top)
        ug1_top = min(lamp.ug1 + _ZONE_UG1_SPAN_V / 2.0, 0.0)
        self.zone_ug1_min.setValue(ug1_top - _ZONE_UG1_SPAN_V)
        self.zone_ug1_max.setValue(ug1_top)
        self.zone_ug2.setValue(lamp.ug2)

    def _tell_the_row_of_the_preheat(self, lamp: LampConfig) -> None:
        heater_mode = "Uh" if lamp.uh > 0 else "Ih"
        target = lamp.uh if lamp.uh > 0 else lamp.ih
        unit = "V" if lamp.uh > 0 else "A"
        self.preheat_target.setText(f"{heater_mode} {target:.2f} {unit}")
        self.preheat_seconds.setValue(max(0, int(lamp.warmup_s)))

    def _fill_the_limits(self, lamp: LampConfig) -> None:
        if lamp.pa_max is not None:
            self.pa_max_input.setValue(lamp.pa_max)
        else:
            # No lamp-specific Pa_max: reset to a defined default instead of
            # leaving the previous lamp's value, and make the gap visible.
            log.warning(
                "Pa_max not set for lamp '%s' — using default %.1f W; set it "
                "in lamps.json before scanning a power tube",
                lamp.tube_type, DEFAULT_PA_MAX_W,
            )
            self.pa_max_input.setValue(DEFAULT_PA_MAX_W)
        self._pig2_max_val = lamp.pig2_max
        if lamp.pig2_max is not None:
            self.pg2_max_input.setValue(lamp.pig2_max)
        if lamp.ua_max_limit is not None:
            self.ua_max_input.setValue(lamp.ua_max_limit)
        # A card has no current limit where no data sheet prints one: the
        # instrument's own range then, not the limit of the lamp before.
        self.ia_max_limit_input.setValue(lamp.ia_max_limit or lamp.limits["ia_max"])
        # (a triode has no screen grid to be limited)
        self.pg2_max_cb.setVisible(not lamp.is_triode)
        self.pg2_max_input.setVisible(not lamp.is_triode)

    def _apply_plot_ranges(self, lamp: LampConfig) -> None:
        ua_max = lamp.ranges["ua"].max
        self.plot_renderer.apply_ranges(
            0.0, ua_max, self.ia_max_input.value(), *self._grid_range_of(lamp))
        # the catalogue range of the tube picked for the next run must
        # not cut off the data that stay on the plots
        self._widen_axes_to(self.plot_mgr.points)

    def _controls_of_the_settings(self) -> Dict[Place, Tuple]:
        """The controls the values of the settings file stand in, by the
        places of the values in the file
        (``lm19.scan_settings.SETTINGS_SHAPE``), with the keys of the words
        the window has for them."""
        return {
            ("lamp_type",): (self.lamp_combo, 'lamp.Lamp'),
            ("scan", "ua", "start"): (self.ua_start, 'common.Ua', 'scan.Min'),
            ("scan", "ua", "stop"): (self.ua_stop, 'common.Ua', 'scan.Max'),
            ("scan", "ua", "step"): (self.ua_step, 'common.Ua', 'scan.Step'),
            ("scan", "ug1", "start"): (self.ug1_start, 'common.Ug1', 'scan.Min'),
            ("scan", "ug1", "stop"): (self.ug1_stop, 'common.Ug1', 'scan.Max'),
            ("scan", "ug1", "step"): (self.ug1_step, 'common.Ug1', 'scan.Step'),
            ("scan", "ug2", "start"): (self.ug2_start, 'common.Ug2', 'scan.Min'),
            ("scan", "ug2", "stop"): (self.ug2_stop, 'common.Ug2', 'scan.Max'),
            ("scan", "ug2", "step"): (self.ug2_step, 'common.Ug2', 'scan.Step'),
            ("scan", "uh"): (self.uh_input, 'common.Uh'),
            ("scan", "ih"): (self.ih_input, 'common.Ih'),
            ("scan", "pa_over_pct"): (self.pa_over_pct, 'scan.Pa_over'),
            ("scan", "pig2_over_pct"): (self.pig2_over_pct, 'scan.Pg2_over'),
            ("scan", "ia_samples"): (self.ia_samples_spin, 'action.Samples'),
            ("scan", "refine"): (self.refine_cb, 'action.Refine'),
            ("scan", "ug2_scan_mode"): (
                {"sweep": self.ug2_sweep_radio, "track": self.ug2_track_radio}, 'scan.Ug2_mode'),
            ("scan", "ug2_offset"): (self.ug2_offset, 'scan.Track_Ua'),
            ("srk", "zone", "ua_min"): (self.zone_ua_min, 'zone.SRK_zone', 'common.Ua', 'scan.Min'),
            ("srk", "zone", "ua_max"): (self.zone_ua_max, 'zone.SRK_zone', 'common.Ua', 'scan.Max'),
            ("srk", "zone", "ug1_min"): (self.zone_ug1_min, 'zone.SRK_zone', 'common.Ug1', 'scan.Min'),
            ("srk", "zone", "ug1_max"): (self.zone_ug1_max, 'zone.SRK_zone', 'common.Ug1', 'scan.Max'),
            ("srk", "zone", "ug2"): (self.zone_ug2, 'zone.SRK_zone', 'common.Ug2'),
            ("srk", "repeats"): (self.srk_repeats, 'zone.SRK_zone', 'common.N'),
            ("srk", "measure_separately"): (self.srk_measure_separately, 'zone.SRK_zone', 'zone.Measure'),
            ("srk", "sweep"): (self.srk_sweep_cb, 'zone.SRK_zone', 'zone.Sweep'),
            ("preheat", "enabled"): (self.preheat_enabled, 'heat.Enable_preheat'),
            ("preheat", "warmup_s"): (self.preheat_seconds, 'heat.Warmup_s'),
            ("plot", "ia_max"): (self.ia_max_input, 'plot.Ia_max'),
            ("plot", "ug2_mode"): (
                {"series": self.ug2_mode_series, "color": self.ug2_mode_color},
                'plot.Plot_options', 'plot.Ug2_mode'),
            ("plot", "ug2_calc"): (self.ug2_calc_combo, 'common.Ug2', 'plot.Ug2_calc'),
        }
