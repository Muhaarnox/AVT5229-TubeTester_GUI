"""The readings of the tester as they are now, on the tabs that show them."""

from __future__ import annotations

import math
from typing import Dict, Optional

from PySide6.QtWidgets import QGroupBox, QGridLayout, QLabel, QWidget

from lm19.calibration import (
    CHANNEL_IA,
    CHANNEL_IG2,
    CHANNEL_IH,
    CHANNEL_UA,
    CHANNEL_UG1,
    CHANNEL_UG2,
    CHANNEL_UH,
    CalibrationData,
)
from lm19.label_formats import format_label, NO_VALUE, no_reading, power_against_limit
from lm19.protocol import decode_ia, decode_ig2, decode_ih, decode_ug1, decode_uh, decode_err
from lm19.constants import MW_PER_W, PERCENT
from app.ui_theme import (
    COLOR_GREEN, COLOR_MUTED_TEXT, COLOR_ORANGE, COLOR_RED, LIVE_EMPHASIS_FONT_DELTA_PT,
    STYLE_BOLD_LARGE, text_color_style,
)
from i18n_setup import t

# Pa label colours
_PA_NORMAL = ""
_PA_WARN = f"color: {COLOR_ORANGE}"       # orange — approaching limit
_PA_OVER = f"color: {COLOR_RED}"          # red — over limit

# A reading the tester no longer answers for
OLD_READING_STYLE = text_color_style(COLOR_MUTED_TEXT)

# Error label styles
_ERR_OK_STYLE = f"color: {COLOR_GREEN}; font-weight: bold;"
_ERR_FAULT_STYLE = f"color: {COLOR_RED}; {STYLE_BOLD_LARGE}"

# ── module local constants ──
# The heater readout flags as "off-nominal" when |actual - nominal| / nominal
# exceeds this. Loose enough to ignore verify-tolerance jitter (~1-2 %), tight
# enough to catch a stuck reduced level (e.g. 80 % left after an interrupted
# emission Uh80 phase — where the auto-preheat 75 % gate would silently pass
# and the next test would measure a cold cathode).
HEATER_NOMINAL_TOLERANCE_PCT = 5.0
# The red frame of a panel under protection, and where along it the title
# stands, pixels.
_FRAME_PX = 2
_TITLE_INDENT_PX = 8


# How the readings are laid out: in two rows, or in rows by what they are of.
LIVE_COMPACT = "compact"
LIVE_GROUPED = "grouped"
LIVE_LAYOUTS = frozenset({LIVE_COMPACT, LIVE_GROUPED})


class LivePanel(QGroupBox):
    """Reusable live-parameters display panel.

    Parameters
    ----------
    title : str
        Group box title.
    sep : str
        Separator between parameter name and value, default ``": "``.
    bold_ia : bool
        If True, Ia label is bold and larger (used on Manual tab).
    layout_mode : str
        ``LIVE_COMPACT`` — 2-row layout (Measure and Health tabs).
        ``LIVE_GROUPED`` — 4-row layout grouped by domain (Manual tab).
    """

    def __init__(
        self,
        title: str = "",
        sep: str = ": ",
        bold_ia: bool = False,
        layout_mode: str = LIVE_COMPACT,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(title or t("live.Live_parameters"), parent)
        self._sep = sep
        self._pa_max: float = 0.0
        self._pa_over_pct: float = 0.0
        self._pg2_max: float = 0.0
        self._pg2_over_pct: float = 0.0
        # Lamp nominal heater (0 = no reference → no off-nominal badge).
        self._nominal_uh: float = 0.0
        self._nominal_ih: float = 0.0

        # --- labels ---
        self.lbl_ua = self._label('common.Ua', no_reading('ua_unit'))
        self.lbl_ug1 = self._label('common.Ug1', no_reading('ug1_unit'))
        self.lbl_ug2 = self._label('common.Ug2', no_reading('ug2_unit'))
        self.lbl_uh = self._label('common.Uh', no_reading('uh_unit'), emphasized=True)
        self.lbl_ia = self._label('common.Ia', no_reading('ia_unit'), emphasized=bold_ia)
        self.lbl_ig2 = self._label('common.Ig2', no_reading('ig2_unit'))
        self.lbl_ih = self._label('common.Ih', no_reading('ih_unit'))
        self.lbl_an = self._label('common.An', NO_VALUE)
        self.lbl_pa = self._label('common.Pa', no_reading('pa_unit'))
        self.lbl_pg2 = self._label('common.Pg2', no_reading('pg2_unit'))

        # Error status label — green "OK" or red abbreviation; a dash until
        # the tester was asked
        self.lbl_err = QLabel()
        self._say_no_word_of_errors()
        self._has_hw_error = False
        self._has_protection = False

        # what is read off the tester (``readings_are_old``)
        self._readings = (
            self.lbl_ua, self.lbl_ug1, self.lbl_ug2, self.lbl_uh, self.lbl_ia,
            self.lbl_ig2, self.lbl_ih, self.lbl_an, self.lbl_pa, self.lbl_pg2)
        self._own_title = self.title()
        self._old_tag = ""
        self._lay_out(layout_mode)

    def _label(self, name: str, reading: str, *, emphasized: bool = False) -> QLabel:
        label = QLabel()
        self._show(label, name, reading)
        if emphasized:
            font = label.font()
            font.setBold(True)
            font.setPointSize(font.pointSize() + LIVE_EMPHASIS_FONT_DELTA_PT)
            label.setFont(font)
        return label

    def _show(self, label: QLabel, name: str, reading: str) -> None:
        """*name* - the key of the name the reading goes by."""
        label.setText(f"{t(name)}{self._sep}{reading}")

    def _lay_out(self, layout_mode: str) -> None:
        grid = QGridLayout(self)
        grid.setContentsMargins(6, 6, 6, 6)
        if layout_mode == LIVE_COMPACT:
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(2)
            rows = ((self.lbl_ua, self.lbl_ug1, self.lbl_ug2, self.lbl_uh, self.lbl_pa),
                    (self.lbl_ia, self.lbl_an, self.lbl_ig2, self.lbl_ih, self.lbl_pg2, self.lbl_err))
        else:  # LIVE_GROUPED
            grid.setHorizontalSpacing(12)
            grid.setVerticalSpacing(4)
            rows = ((self.lbl_ua, self.lbl_ia, self.lbl_pa, self.lbl_err),
                    (self.lbl_ug1, self.lbl_an),
                    (self.lbl_ug2, self.lbl_ig2, self.lbl_pg2),
                    (self.lbl_uh, self.lbl_ih))
        for row, labels in enumerate(rows):
            for column, label in enumerate(labels):
                grid.addWidget(label, row, column)

    # ------------------------------------------------------------------
    # Pa limits
    # ------------------------------------------------------------------

    def set_pa_limits(self, pa_max: float, pa_over_pct: float) -> None:
        """Store Pa limits so every subsequent update uses them."""
        self._pa_max = pa_max
        self._pa_over_pct = pa_over_pct

    def set_pg2_limits(self, pg2_max: float, pg2_over_pct: float) -> None:
        """Store Pg2 limits so every subsequent update uses them."""
        self._pg2_max = pg2_max
        self._pg2_over_pct = pg2_over_pct

    # ------------------------------------------------------------------
    # Heater nominal (off-nominal indicator)
    # ------------------------------------------------------------------

    def set_nominal_heater(self, uh: float, ih: float) -> None:
        """Store the lamp's nominal heater so the live readout flags when the
        actual Uh/Ih differs from standard. A stuck reduced heater (e.g. 80 %
        after an interrupted emission test) otherwise makes every subsequent
        measurement silently low; the badge makes that visible."""
        self._nominal_uh = float(uh)
        self._nominal_ih = float(ih)

    def _heater_off_pct(self, actual: float, nominal: float) -> Optional[int]:
        """Integer percent of nominal when *actual* is off-nominal — i.e. a
        finite reading, with a reference (``nominal > 0``), deviating beyond the
        tolerance. ``None`` otherwise.

        Non-finite (NaN / ±inf) readings yield ``None`` so they never reach the
        ``round()`` below — which would raise (ValueError / OverflowError)
        inside the Qt live-update slot. The percent is clamped to ``>= 0`` so a
        (glitch) negative reading reads as "0 %", not a confusing "-8 %"."""
        if nominal <= 0.0 or not math.isfinite(actual):
            return None
        if abs(actual - nominal) / nominal * PERCENT <= HEATER_NOMINAL_TOLERANCE_PCT:
            return None
        return max(0, round(actual / nominal * PERCENT))

    def _update_uh_label(self, uh_cal: float) -> None:
        self._show_the_heater(self.lbl_uh, 'common.Uh', format_label('uh_unit', uh_cal), uh_cal, self._nominal_uh,
                              "live.Uh_off_nominal_tooltip", ".2f")

    def _update_ih_label(self, ih_cal: float) -> None:
        self._show_the_heater(self.lbl_ih, 'common.Ih', format_label('ih_unit', ih_cal), ih_cal, self._nominal_ih,
                              "live.Ih_off_nominal_tooltip", ".3f")

    def _show_the_heater(self, label: QLabel, name: str, reading: str, value: float, nominal: float,
                         tip: str, written: str) -> None:
        """A reading of the heater, with an off-nominal badge + tooltip when it
        differs from the lamp nominal."""
        pct = self._heater_off_pct(value, nominal)
        if pct is None:
            self._show(label, name, reading)
            label.setToolTip("")
            return
        self._show(label, name, reading + t("live.Heater_off_badge", pct=pct))
        label.setToolTip(t(tip, actual=format(value, written), nominal=format(nominal, written), pct=pct))

    def _update_pa_label(self, pa_w: float) -> None:
        self._show_the_power(self.lbl_pa, 'common.Pa', 'pa_unit', pa_w, self._pa_max, self._pa_over_pct)

    def _update_pg2_label(self, pg2_w: float) -> None:
        self._show_the_power(self.lbl_pg2, 'common.Pg2', 'pg2_unit', pg2_w, self._pg2_max, self._pg2_over_pct)

    def _show_the_power(self, label: QLabel, name: str, unit: str, power_w: float,
                        most_w: float, over_pct: float) -> None:
        """A power beside its limit, in the colour of how near to it it is."""
        # Gate on the limit existing, NOT on over_pct>0 — 0 means an
        # exact limit (no tolerance band), not "protection off" (matches the
        # scan layer, which gates only on pa_max_w>0). The limit is the
        # maximum itself then.
        if most_w <= 0:
            self._show(label, name, format_label(unit, power_w))
            label.setToolTip("")
            label.setStyleSheet(_PA_NORMAL)
            return
        limit_w = most_w * (1.0 + over_pct / PERCENT)
        self._show(label, name, power_against_limit(power_w, limit_w))
        label.setToolTip(t("live.Power_limit_tooltip", card=f"{most_w:g}", over=f"{over_pct:g}"))
        label.setStyleSheet(_PA_OVER if power_w > limit_w else _PA_WARN if power_w > most_w else _PA_NORMAL)

    # ------------------------------------------------------------------
    # Hardware error indicator
    # ------------------------------------------------------------------

    def _update_err_label(self, er_raw: int) -> None:
        """Update error label + panel border from raw Er bitmask."""
        errors = decode_err(er_raw)
        if not errors:
            if self._has_hw_error:
                self._has_hw_error = False
                self._say_no_error()
                self._clear_err_border()
            return
        abbrs = ", ".join(abbr for abbr, _ in errors)
        tooltip = "\n".join(t(key) for _, key in errors)
        self.lbl_err.setText(abbrs)
        self.lbl_err.setStyleSheet(_ERR_FAULT_STYLE)
        self.lbl_err.setToolTip(tooltip)
        if not self._has_hw_error:
            self._has_hw_error = True
            self._apply_err_border()

    def _apply_err_border(self) -> None:
        self.setStyleSheet(self._protection_style())

    def _clear_err_border(self) -> None:
        if not self._has_protection:
            self.setStyleSheet("")

    # ------------------------------------------------------------------
    # Public update helpers
    # ------------------------------------------------------------------

    def _show_the_point(self, ua: float, ug1: float, ug2: float, ia: float, ig2: float) -> float:
        """The electrodes, and the powers they come to; returned is Pa, W."""
        self._show(self.lbl_ua, 'common.Ua', format_label('ua_unit', ua))
        self._show(self.lbl_ug1, 'common.Ug1', format_label('ug1_unit', ug1))
        self._show(self.lbl_ug2, 'common.Ug2', format_label('ug2_unit', ug2))
        self._show(self.lbl_ia, 'common.Ia', format_label('ia_unit', ia))
        self._show(self.lbl_ig2, 'common.Ig2', format_label('ig2_unit', ig2))
        pa_w = ua * ia / MW_PER_W
        self._update_pa_label(pa_w)
        self._update_pg2_label(ug2 * ig2 / MW_PER_W)
        return pa_w

    def update_values(self, data: Dict, calibration: CalibrationData) -> float:
        """Update labels from raw poller *data*.  Returns Pa (watts).

        Poller data contains raw protocol integers — decode + calibrate here;
        ``ia_range`` is the firmware range flag of the ``ia`` reading.
        """
        ua_cal = calibration.apply_read(CHANNEL_UA, float(data["ua"]))
        ug1_cal = calibration.apply_read(CHANNEL_UG1, decode_ug1(data["ug1"]))
        ug2_cal = calibration.apply_read(CHANNEL_UG2, float(data["ug2"]))
        uh_cal = calibration.apply_read(CHANNEL_UH, decode_uh(data["uh"]))
        ih_cal = calibration.apply_read(CHANNEL_IH, decode_ih(data["ih"]))
        ia_cal = calibration.apply_read(CHANNEL_IA, decode_ia(data["ia"]),
                                        ia_range=data["ia_range"])
        ig2_cal = calibration.apply_read(CHANNEL_IG2, decode_ig2(data["ig2"]))

        self._read_now(*self._readings)
        self._update_uh_label(uh_cal)
        self._update_ih_label(ih_cal)
        self._show(self.lbl_an, 'common.An', str(data['an']))
        self._update_err_label(data.get("er", 0))
        return self._show_the_point(ua_cal, ug1_cal, ug2_cal, ia_cal, ig2_cal)

    def update_from_point(self, point: Dict) -> float:
        """Update labels from already-decoded and calibrated *point* dict.  Returns Pa.

        Heater keys are optional. A partial point carries no uh/ih, and
        defaulting them to 0.0 would render a false "heater off" reading
        indistinguishable from a real one — an absent key leaves the
        heater labels at their last known value instead.
        """
        self._read_now(self.lbl_ua, self.lbl_ug1, self.lbl_ug2, self.lbl_ia,
                       self.lbl_ig2, self.lbl_pa, self.lbl_pg2)
        self.update_some({key: point.get(key) for key in ("uh", "ih")})
        return self._show_the_point(*(point.get(key, 0.0) for key in ("ua", "ug1", "ug2", "ia", "ig2")))

    def update_some(self, values: Dict) -> None:
        """Update from a progress event that carries some of the readings
        (``ua``, ``ia``, ``ig2``, ``uh``, ``ih``, decoded and calibrated):
        what it does not carry stays as it is."""
        have = {key: float(value) for key, value in values.items()
                if isinstance(value, (int, float))}
        if "ia" in have:
            self._read_now(self.lbl_ia)
            self._show(self.lbl_ia, 'common.Ia', format_label('ia_unit', have['ia']))
        if "ig2" in have:
            self._read_now(self.lbl_ig2)
            self._show(self.lbl_ig2, 'common.Ig2', format_label('ig2_unit', have['ig2']))
        if "uh" in have:
            self._read_now(self.lbl_uh)
            self._update_uh_label(have["uh"])
        if "ih" in have:
            self._read_now(self.lbl_ih)
            self._update_ih_label(have["ih"])
        if "ia" in have and "ua" in have:
            self._update_pa_label(have["ua"] * have["ia"] / MW_PER_W)

    def set_an(self, an_value: object, *, of_the_run: bool = False) -> None:
        """Update only the An label. ``of_the_run`` - the run that reads
        the tester has put it on this anode: its points renew the panel of
        a paused poller, and do not carry the anode."""
        if of_the_run:
            self.lbl_an.setStyleSheet("")
        self._show(self.lbl_an, 'common.An', str(an_value))

    # ------------------------------------------------------------------
    # Protection indicator
    # ------------------------------------------------------------------

    def _protection_style(self) -> str:
        """A red frame and title. A frame of a style sheet takes the room the
        title has from the frame of the system: the title would lie on the
        readings, and the panel would grow lower by a line."""
        title = self.fontMetrics().height()
        return (
            f"QGroupBox {{ border: {_FRAME_PX}px solid {COLOR_RED};"
            f" margin-top: {title // 2}px; padding-top: {title - title // 2 - _FRAME_PX}px; }}"
            f"QGroupBox::title {{ color: {COLOR_RED}; subcontrol-origin: margin;"
            f" left: {_TITLE_INDENT_PX}px; background: palette(window); }}"
        )

    def show_protection(self) -> None:
        """Activate red protection indicator on the panel."""
        self._has_protection = True
        self._retitle()
        self.setStyleSheet(self._protection_style())

    def clear_protection(self) -> None:
        """Remove protection indicator."""
        self._has_protection = False
        self._retitle()
        if not self._has_hw_error:
            self.setStyleSheet("")

    def _retitle(self) -> None:
        """The name of the panel and what there is to say of its readings."""
        tags = [t("live.Protection_tag")] if self._has_protection else []
        if self._old_tag:
            tags.append(self._old_tag)
        self.setTitle(" ".join([self._own_title, *tags]))

    # ------------------------------------------------------------------
    # Readings of this moment and the last ones there were
    # ------------------------------------------------------------------

    def readings_are_old(self, tag: str) -> None:
        """The tester does not answer, or the port is closed: what stands on
        the panel is the last that was read, and the voltages may be others
        by now. The figures go grey, the title says why (``tag``), and no
        "OK" stands beside them. An error that was read stays: nobody has
        said it is over."""
        self._old_tag = tag
        self._retitle()
        self.setToolTip(t("live.old_readings_tooltip"))
        for label in self._readings:
            label.setStyleSheet(OLD_READING_STYLE)
        if not self._has_hw_error:
            self._say_no_word_of_errors()

    def _read_now(self, *labels: QLabel) -> None:
        """The tester answered with these readings."""
        for label in labels:
            label.setStyleSheet("")
        if self._old_tag:
            self._old_tag = ""
            self._retitle()
            self.setToolTip("")
        if not self._has_hw_error:
            self._say_no_error()

    def _say_no_word_of_errors(self) -> None:
        self.lbl_err.setText(NO_VALUE)
        self.lbl_err.setStyleSheet("")
        self.lbl_err.setToolTip(t("live.err_unknown_tooltip"))

    def _say_no_error(self) -> None:
        self.lbl_err.setText(t("live.err_ok"))
        self.lbl_err.setStyleSheet(_ERR_OK_STYLE)
        self.lbl_err.setToolTip(t("live.err_ok_tooltip"))
