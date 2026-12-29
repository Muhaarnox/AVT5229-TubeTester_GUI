"""The last pages of the calibration wizard: the correction its two points give,
what speaks against it, and what of it is kept."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtWidgets import QCheckBox, QLabel, QMessageBox, QVBoxLayout

from app.calibration_measure_pages import CurrentMeasurePage, MeasurePage, VoltageMeasurePage
from app.calibration_pages import Paragraph, RestPage
from app.calibration_stitch_page import RangeStitchPage
from app.calibration_wire import step_of
from app.ui_theme import STYLE_SECONDARY_SMALL, STYLE_WARNING_BOLD
from i18n_setup import t
from lm19.calibration import (
    CAL_LARGE_CORRECTION,
    CAL_MIN_FIT_SPAN_MA,
    CAL_READ,
    CAL_SET,
    CAL_TAKEN_SPAN_SHARE,
    CHANNEL_IA,
    CHANNEL_UG1,
    CHANNEL_UNITS,
    DEFAULT_METER_ACCURACY_PCT,
    CalibrationData,
    PointsAlike,
    correction_share,
    fit_within_bounds,
    stitched_high_offset,
)
from lm19.constants import EPS_COARSE, IA_RANGE_20MA
from lm19.label_formats import as_set, warned

log = logging.getLogger(__name__)


# ── a correction: may it go live, and what speaks against it ──

def _within_bounds(channel: str, unit: str, gain: float, offset: float) -> Tuple[float, float]:
    """The correction, if it is one that may go live. An implausible one is
    refused before it does: with feedforward a stored bad fit (meter unit/sign
    error) drives every actuator command — and an internally consistent ×10
    scale error has near-zero residuals, so quality display alone cannot
    catch it."""
    if not fit_within_bounds(channel, gain, offset):
        raise ValueError(t("cal.Wiz_fit_out_of_bounds", gain=f"{gain:.4f}", offset=f"{offset:+.3f}", unit=unit))
    return gain, offset


def _why_no_fit(exc: ValueError) -> str:
    """Why two points give no correction, for the user."""
    return t("cal.Wiz_points_alike") if isinstance(exc, PointsAlike) else str(exc)


def _refuse(label: QLabel, text: str, apply_cb: QCheckBox) -> None:
    """There is no correction to keep: why, and its tick goes."""
    label.setText(text)
    label.setStyleSheet(STYLE_WARNING_BOLD)
    apply_cb.setEnabled(False)
    apply_cb.setChecked(False)


def _large(gain: float, offset: float, channel: str,
           *values: float) -> List[str]:
    """A correction within the bounds, and still so large at one of the
    values it was made at that a figure it rests on may be wrong: a resistor
    of 8.2 kOhm calibrated as 10 made the tester 18 % off, and 1.2 typed for
    the -2 V of a grid is an offset that the slope does not show."""
    share, at = max((correction_share(gain, offset, value, step_of(channel)),
                     value) for value in values)
    if share <= CAL_LARGE_CORRECTION:
        return []
    return [t("cal.Wiz_large_correction", pct=f"{share * 100.0:.0f}",
              value=as_set(round(at, 2)),
              unit=CHANNEL_UNITS[channel])]


def _taken_moving(*pages: MeasurePage) -> List[str]:
    """The points that were taken while their reading still moved: it was
    said on their pages, and the fit is made of them."""
    return [t("cal.Wiz_point_moving", point=page.title()) for page in pages
            if not page.dev_stats.get("still", True)]


def _show_fit(label: QLabel, text: str, doubts: List[str]) -> None:
    """A fit on its result page, with what speaks against it."""
    label.setText("\n".join((text, *map(warned, doubts))))
    label.setStyleSheet(STYLE_WARNING_BOLD if doubts else "")


# ── how good its points were ──

def _meter_pct(calibration: CalibrationData, channel: str) -> float:
    """How good the meter of a channel is, ±%."""
    return calibration.meter_accuracy_pct.get(channel, DEFAULT_METER_ACCURACY_PCT[channel])


def _build_quality_dict(
    ref_low: float, ref_high: float,
    stats_low: Dict, stats_high: Dict,
    gain: float, offset: float,
    meter_accuracy_pct: float,
) -> Dict[str, Any]:
    cal_dev_low = stats_low["mean"] * gain + offset
    cal_dev_high = stats_high["mean"] * gain + offset
    return {
        "low_point": {
            "ref": ref_low,
            "dev_mean": stats_low["mean"],
            "dev_sigma": stats_low["sigma"],
            "n": stats_low["n"],
        },
        "high_point": {
            "ref": ref_high,
            "dev_mean": stats_high["mean"],
            "dev_sigma": stats_high["sigma"],
            "n": stats_high["n"],
        },
        "point_spread": abs(ref_high - ref_low),
        "residual_low": abs(cal_dev_low - ref_low),
        "residual_high": abs(cal_dev_high - ref_high),
        "meter_accuracy_pct": meter_accuracy_pct,
    }


def _stats_through_read(
    stats: Dict[str, float], read_gain: float, read_offset: float,
) -> Dict[str, float]:
    """Map device-reading statistics into the physical domain via the READ fit.

    The derived SET quality compares commanded values against physical
    actuals, but measurement statistics are collected in the device-reading
    domain — the affine READ fit moves mean/min/max, |gain| scales sigma.
    """
    lo_v = stats["min"] * read_gain + read_offset
    hi_v = stats["max"] * read_gain + read_offset
    return {
        "mean": stats["mean"] * read_gain + read_offset,
        "sigma": stats["sigma"] * abs(read_gain),
        "min": min(lo_v, hi_v),
        "max": max(lo_v, hi_v),
        "n": stats["n"],
    }


def _format_quality(q: Dict[str, Any], unit: str) -> str:
    """Format quality dict as human-readable text for the result page."""
    lines = []
    lo = q.get("low_point", {})
    hi = q.get("high_point", {})
    if lo:
        lines.append(t("cal.Wiz_quality_point",
                        label=t("cal.Wiz_low_point"),
                        sigma=f"{lo.get('dev_sigma', 0):.4f}",
                        n=lo.get("n", 0), unit=unit))
    if hi:
        lines.append(t("cal.Wiz_quality_point",
                        label=t("cal.Wiz_high_point"),
                        sigma=f"{hi.get('dev_sigma', 0):.4f}",
                        n=hi.get("n", 0), unit=unit))
    spread = q.get("point_spread", 0)
    lines.append(t("cal.Wiz_quality_spread",
                    spread=f"{spread:.3f}", unit=unit))
    res_lo = q.get("residual_low", 0)
    res_hi = q.get("residual_high", 0)
    if max(res_lo, res_hi) > EPS_COARSE:
        # (a line through two points leaves none, and "0.0000" read as "no
        # error": only a level taken from the other range does)
        lines.append(t("cal.Wiz_quality_residual",
                        low=f"{res_lo:.4f}", high=f"{res_hi:.4f}", unit=unit))
    pct = q.get("meter_accuracy_pct", 0)
    lines.append(t("cal.Wiz_quality_meter", pct=f"{pct:.1f}"))
    return "\n".join(lines)


# ── the pages ──

class VoltageResultPage(RestPage):
    """Result page: fits READ from the multimeter, derives SET from it.

    The multimeter feeds the READ
    fit only; SET is the inverse of the DAC transfer observed through the
    freshly fitted READ — (commanded, device reading) pairs via
    ``CalibrationData.derive_set_two_point``.
    """

    def __init__(
        self,
        calibration: CalibrationData,
        channel: str,
        low_page: VoltageMeasurePage,
        high_page: VoltageMeasurePage,
        unit: str,
        has_set: bool,
        at_rest: str = "",
    ) -> None:
        super().__init__(at_rest)
        self.calibration = calibration
        self.channel = channel
        self.low_page = low_page
        self.high_page = high_page
        self.unit = unit
        self.has_set = has_set
        self.setTitle(t("cal.Wiz_results"))

        self.read_gain = 1.0
        self.read_offset = 0.0
        self.set_gain = 1.0
        self.set_offset = 0.0
        self._read_ok = False
        self._set_ok = False
        self._read_quality: Optional[Dict] = None
        self._set_quality: Optional[Dict] = None

        lay = QVBoxLayout(self)
        lay.addWidget(self.outputs_note)

        self.read_label = Paragraph("")
        lay.addWidget(self.read_label)
        self.read_quality_label = Paragraph("")
        self.read_quality_label.setStyleSheet(STYLE_SECONDARY_SMALL)
        lay.addWidget(self.read_quality_label)
        self.apply_read_cb = QCheckBox(t("cal.Wiz_apply_read"))
        self.apply_read_cb.setChecked(True)
        self.apply_read_cb.setToolTip(t("cal.Wiz_apply_read_tip"))
        lay.addWidget(self.apply_read_cb)

        if has_set:
            lay.addSpacing(10)
            # SET is derived and not measured — said, so that the user
            # does not look for a SET procedure.
            self.set_auto_label = Paragraph(t("cal.Wiz_set_auto"))
            self.set_auto_label.setStyleSheet(STYLE_SECONDARY_SMALL)
            lay.addWidget(self.set_auto_label)
            self.set_label = Paragraph("")
            lay.addWidget(self.set_label)
            self.set_quality_label = Paragraph("")
            self.set_quality_label.setStyleSheet(STYLE_SECONDARY_SMALL)
            lay.addWidget(self.set_quality_label)
            self.apply_set_cb = QCheckBox(t("cal.Wiz_apply_set"))
            self.apply_set_cb.setChecked(True)
            self.apply_set_cb.setToolTip(t("cal.Wiz_apply_set_tip"))
            lay.addWidget(self.apply_set_cb)
            # SET has no basis without READ — couple the checkboxes.
            self.apply_read_cb.toggled.connect(self._on_read_toggled)

    def _on_read_toggled(self, checked: bool) -> None:
        """SET is derived from READ: refusing READ removes the basis for
        SET, so the SET checkbox must follow (a disabled-but-checked box
        would still be written by validatePage)."""
        if checked:
            self.apply_set_cb.setEnabled(self._set_ok)
            self.apply_set_cb.setChecked(self._set_ok)
        else:
            self.apply_set_cb.setChecked(False)
            self.apply_set_cb.setEnabled(False)

    def initializePage(self) -> None:
        # Re-entry (Back → re-measure → Next) must re-evaluate from
        # scratch — stale _set_ok/_read_ok from a previous visit would
        # otherwise let validatePage write outdated coefficients.
        self._read_ok = False
        self._set_ok = False
        self._read_quality = None
        self._set_quality = None
        self.read_quality_label.setText("")
        self.apply_read_cb.setEnabled(True)
        self.apply_read_cb.setChecked(True)
        if self.has_set:
            self.set_label.setText("")
            self.set_quality_label.setText("")

        read_error = self._fit_the_read()
        if not self.has_set:
            return
        if read_error is None:
            self._derive_the_set()
        else:
            # No READ fit — no basis for the derivation.
            self._refuse_the_set(read_error)

    def _as_the_tester_reads(self, low: float, high: float) -> Tuple[float, float]:
        """Two values of the meter, or two commanded, with the sign of the
        reading: the canonical ug1 domain in lm19/ is negative physical volts,
        while the wizard commands a positive magnitude and DMMs are commonly
        hooked up to show the bias magnitude (+). Aligned with the (always
        negative) device reading both fits stay in the canonical domain — a
        positive meter entry must never produce a negative READ gain. -abs()
        is idempotent for correctly signed (already negative) entries."""
        return (-abs(low), -abs(high)) if self.channel == CHANNEL_UG1 else (low, high)

    def _fit_the_read(self) -> Optional[str]:
        """READ: multimeter (ref) vs device reading (dev). Returned is why
        there is none; ``None`` — there is one."""
        lo, hi = self.low_page, self.high_page
        ref_lo, ref_hi = self._as_the_tester_reads(lo.meter_reading, hi.meter_reading)
        try:
            self.read_gain, self.read_offset = _within_bounds(
                self.channel, self.unit, *CalibrationData.compute_two_point(
                    ref_lo, ref_hi, lo.dev_reading, hi.dev_reading))
        except ValueError as exc:
            # Expected data error (degenerate points, out-of-bounds fit);
            # programming errors propagate.
            log.warning("READ fit for %s refused: %s", self.channel, exc)
            why = _why_no_fit(exc)
            _refuse(self.read_label, t("cal.Wiz_read_error", error=why), self.apply_read_cb)
            return why
        self._read_ok = True
        _show_fit(self.read_label, t(
            "cal.Wiz_read_result",
            gain=f"{self.read_gain:.6f}",
            offset=f"{self.read_offset:+.4f}",
            unit=self.unit), _taken_moving(lo, hi) + _large(
                self.read_gain, self.read_offset, self.channel,
                lo.dev_reading, hi.dev_reading))
        if lo.dev_stats and hi.dev_stats:
            self._read_quality = _build_quality_dict(
                ref_lo, ref_hi, lo.dev_stats, hi.dev_stats,
                self.read_gain, self.read_offset, _meter_pct(self.calibration, self.channel))
            self.read_quality_label.setText(_format_quality(self._read_quality, self.unit))
        return None

    def _derive_the_set(self) -> None:
        """SET: derived from the FRESHLY fitted READ — the multimeter feeds
        READ only. Deriving through self.calibration would silently use a
        stale stored READ and shift the result by exactly the stale/fresh
        mismatch, so a throwaway CalibrationData carries the fresh fit."""
        lo, hi = self.low_page, self.high_page
        cmd_lo, cmd_hi = self._as_the_tester_reads(lo.commanded, hi.commanded)
        fresh = CalibrationData()
        fresh.set_channel(self.channel, CAL_READ, self.read_gain, self.read_offset)
        try:
            self.set_gain, self.set_offset = _within_bounds(
                self.channel, self.unit, *fresh.derive_set_two_point(
                    self.channel, cmd_lo, lo.dev_reading, cmd_hi, hi.dev_reading))
        except ValueError as exc:
            log.warning("SET derivation for %s refused: %s", self.channel, exc)
            self._refuse_the_set(_why_no_fit(exc))
            return
        self._set_ok = True
        # Re-entry reset leaves the SET checkbox following _set_ok
        # (via _on_read_toggled) — re-enable it on a fresh success.
        self.apply_set_cb.setEnabled(True)
        self.apply_set_cb.setChecked(True)
        _show_fit(self.set_label, t(
            "cal.Wiz_set_result",
            gain=f"{self.set_gain:.6f}",
            offset=f"{self.set_offset:+.4f}",
            unit=self.unit), _large(
                self.set_gain, self.set_offset, self.channel, cmd_lo, cmd_hi))
        if lo.dev_stats and hi.dev_stats:
            # Quality in the SET model domain: ref = commanded,
            # "device" = physical actual through the fresh READ fit.
            self._set_quality = _build_quality_dict(
                cmd_lo, cmd_hi,
                _stats_through_read(lo.dev_stats, self.read_gain, self.read_offset),
                _stats_through_read(hi.dev_stats, self.read_gain, self.read_offset),
                self.set_gain, self.set_offset, _meter_pct(self.calibration, self.channel))
            self.set_quality_label.setText(_format_quality(self._set_quality, self.unit))

    def _refuse_the_set(self, why: str) -> None:
        _refuse(self.set_label, t("cal.Wiz_set_error", error=why), self.apply_set_cb)

    def validatePage(self) -> bool:
        read_applied = self._read_ok and self.apply_read_cb.isChecked()
        if read_applied:
            self.calibration.set_channel(
                self.channel, CAL_READ, self.read_gain, self.read_offset,
                quality=self._read_quality)
        # SET is only meaningful together with the READ it was derived
        # from — never write it when READ was not applied.
        set_written = (self.has_set and self._set_ok and read_applied
                       and self.apply_set_cb.isChecked())
        if set_written:
            self.calibration.set_channel(
                self.channel, CAL_SET, self.set_gain, self.set_offset,
                quality=self._set_quality)
        elif read_applied and self.has_set:
            # READ replaced but SET not rewritten (derivation refused or
            # user opt-out): a previously stored SET was derived from the
            # just-replaced READ — stale feedforward, reset it loudly.
            stored = self.calibration.channels.get(f"{self.channel}_set")
            if stored is not None and not stored.is_default():
                log.warning(
                    "READ for %s rewritten but SET was not — stored SET "
                    "is stale, reset to default; re-run the wizard to "
                    "derive a fresh SET", self.channel)
                self.calibration.reset_channel(self.channel, CAL_SET)
                QMessageBox.information(self, t("cal.Stale_title"), t(
                    "cal.Wiz_set_was_reset", channel=self.channel.upper()))
        return True


class ReadResultPage(RestPage):
    """Result page for READ-only calibration (current channels) with quality.

    The reference of each point is the current through the load resistor:
    voltmeter reading (``meter_reading``, volts) over *get_resistor()* —
    ``CalibrationData.reference_current_ma``, the one place the formula lives.
    """

    def __init__(self, calibration: CalibrationData, channel: str,
                 low_page: CurrentMeasurePage, high_page: CurrentMeasurePage, unit: str,
                 get_resistor: Callable[[], float],
                 get_power: Callable[[], float] = lambda: 0.0,
                 stitch_page: Optional[RangeStitchPage] = None,
                 at_rest: str = "") -> None:
        super().__init__(at_rest)
        self.calibration = calibration
        self.channel = channel
        self.low_page = low_page
        self.high_page = high_page
        self.unit = unit
        self._get_resistor = get_resistor
        self._get_power = get_power
        self._stitch_page = stitch_page
        self.setTitle(t("cal.Wiz_results"))
        self.gain = 1.0
        self.offset = 0.0
        self._ok = False
        self._quality: Optional[Dict] = None

        lay = QVBoxLayout(self)
        lay.addWidget(self.outputs_note)
        self.result_label = Paragraph("")
        lay.addWidget(self.result_label)
        self.quality_label = Paragraph("")
        self.quality_label.setStyleSheet(STYLE_SECONDARY_SMALL)
        lay.addWidget(self.quality_label)
        self.apply_cb = QCheckBox(t("cal.Wiz_apply_read"))
        self.apply_cb.setChecked(True)
        self.apply_cb.setToolTip(t("cal.Wiz_apply_read_tip"))
        lay.addWidget(self.apply_cb)

    def initializePage(self) -> None:
        # Re-entry must re-evaluate from scratch (see VoltageResultPage).
        self._ok = False
        self._quality = None
        self.quality_label.setText("")
        self.apply_cb.setEnabled(True)
        self.apply_cb.setChecked(True)

        lo, hi = self.low_page, self.high_page
        stitch = self._stitch_page.result() if self._stitch_page is not None else None
        try:
            ref_lo, ref_hi = self._references()
            self.gain, self.offset, step_removed = self._fit(ref_lo, ref_hi, stitch)
        except ValueError as exc:
            # Expected data error (degenerate points, out-of-bounds fit);
            # programming errors propagate.
            log.warning("READ fit for %s refused: %s", self.channel, exc)
            _refuse(self.result_label, t("cal.Wiz_read_error", error=_why_no_fit(exc)), self.apply_cb)
            return
        self._ok = True
        figures = {"gain": f"{self.gain:.6f}",
                   "offset": f"{self.offset:+.4f}", "unit": self.unit}
        _show_fit(
            self.result_label,
            t("cal.Wiz_read_result", **figures) if stitch is None else
            t("cal.Wiz_read_result_stitched", step=f"{step_removed:+.3f}",
              **figures),
            _taken_moving(lo, hi) + _large(
                self.gain, self.offset, self.channel,
                lo.dev_reading, hi.dev_reading))
        if lo.dev_stats and hi.dev_stats:
            self._quality = self._quality_of(ref_lo, ref_hi, stitch, step_removed)
            self.quality_label.setText(_format_quality(self._quality, self.unit))

    def _references(self) -> Tuple[float, float]:
        """The currents of the two points, by the resistor."""
        resistor = self._get_resistor()
        low, high = (CalibrationData.reference_current_ma(resistor, page.meter_reading)
                     for page in (self.low_page, self.high_page))
        least = CAL_MIN_FIT_SPAN_MA * CAL_TAKEN_SPAN_SHARE
        if abs(high - low) < least:
            # the rule keeps its points apart, voltages of one's own may
            # not: an error of a reading would be an error of the slope
            raise ValueError(t("cal.Wiz_points_too_close", got=f"{abs(high - low):.1f}", span=f"{least:.0f}"))
        return low, high

    def _fit(self, ref_lo: float, ref_hi: float,
             stitch: Optional[Dict[str, float]]) -> Tuple[float, float, float]:
        """The gain, the offset, and the step at the seam that the stitch has
        removed: the gain stays the slope of the two resistor points, the
        level is tied to the 20 mA range at the stitch current, and what the
        two-point fit alone would have shown at the seam is that step."""
        gain, offset = CalibrationData.compute_two_point(
            ref_lo, ref_hi, self.low_page.dev_reading, self.high_page.dev_reading)
        step_removed = 0.0
        if stitch is not None:
            two_point_at_seam = gain * stitch["dev_high_ma"] + offset
            offset = stitched_high_offset(
                self.calibration, stitch["dev_low_ma"], stitch["dev_high_ma"], gain)
            step_removed = two_point_at_seam - (gain * stitch["dev_high_ma"] + offset)
        return (*_within_bounds(self.channel, self.unit, gain, offset), step_removed)

    def _quality_of(self, ref_lo: float, ref_hi: float, stitch: Optional[Dict[str, float]],
                    step_removed: float) -> Dict[str, Any]:
        """What the record of the calibration keeps of how it was made."""
        lo, hi = self.low_page, self.high_page
        quality = _build_quality_dict(
            ref_lo, ref_hi, lo.dev_stats, hi.dev_stats,
            self.gain, self.offset, _meter_pct(self.calibration, self.channel))
        quality["load_resistor_ohm"] = self._get_resistor()
        quality["load_resistor_w"] = self._get_power()
        quality["low_point"]["reference"] = lo.reference_source()
        quality["high_point"]["reference"] = hi.reference_source()
        if stitch is not None:
            quality["stitch"] = {
                **stitch,
                "on_low_range_ma": self.calibration.apply_read(
                    CHANNEL_IA, stitch["dev_low_ma"], ia_range=IA_RANGE_20MA),
                "step_removed_ma": step_removed,
            }
        return quality

    def validatePage(self) -> bool:
        if self._ok and self.apply_cb.isChecked():
            self.calibration.set_channel(
                self.channel, CAL_READ, self.gain, self.offset,
                quality=self._quality)
        return True
