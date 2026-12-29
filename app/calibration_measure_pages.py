"""The pages of the calibration wizard that measure its two points - of a voltage
with a multimeter on the output, of a current with a resistor in the place of
the tube - and the page before each, on which the leads are connected."""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QPushButton, QRadioButton, QVBoxLayout, QWidget

from app.calibration_load import (
    GRID_OPEN_RAW, NOT_ENTERED, load_recommendation, points_preview, resistor_problem, source_voltage_for,
)
from app.calibration_pages import (
    LeftThePage, NotAsPut, OutputPage, Paragraph, RestPage, TesterTaken, deviation, samples_field, stands_at,
)
from app.calibration_wire import (
    DECODE, ENCODE, EXPECTED_RANGE, HEATER_COMPLEMENT, IA_RANGE_LABEL_KEYS, read_as, step_of,
)
from app.trip_words import why_nothing_is_read
from app.ui_theme import (
    COLOR_MID_GRAY, STYLE_BOLD, STYLE_SECONDARY_SMALL, STYLE_WARNING_BOLD, text_color_style,
)
from app.widget_factory import NumberField, make_double_spinbox
from i18n_setup import t
from lm19.calibration import (
    CAL_READ,
    CAL_SOURCE_MIN_V,
    CHANNEL_IA,
    CHANNEL_UA,
    CHANNEL_UG1,
    CHANNEL_UG2,
    IA_RANGE_CHANNELS,
    REFERENCE_DEVICE,
    REFERENCE_VOLTMETER,
    STILL_JUDGED_BY,
    CalibrationData,
    resistor_too_small,
    resting,
)
from lm19.config import DEFAULT_LIMITS
from lm19.constants import MA_PER_A, PERCENT
from lm19.label_formats import NO_VALUE, as_set, warned
from lm19.protocol import LM19Serial
from lm19.safe_reset import PORT_ERRORS, NotTaken, bring

log = logging.getLogger(__name__)

# ── module local constants ──
_RESISTOR_MAX_OHM = 10_000_000.0
_RESISTOR_MAX_W = 1_000.0
# The least source voltage the field takes. (The rule keeps its own points
# above ``CAL_SOURCE_MIN_V``.)
_LEAST_TYPED_V = 10
# What a meter may show: more than the tester is told to set, by the error
# that is to be found.
_METER_MAX_V = 500.0
# What the tester itself gives from each source before its protection trips.
_SOURCE_MAX_MA = {CHANNEL_UA: DEFAULT_LIMITS["ia_max"], CHANNEL_UG2: DEFAULT_LIMITS["ig2_max"]}
# The voltage of a page that the tester did not take, or was not given yet.
_NOTHING_SET = -1
# How often the page reads its channel while nothing is measured.
_POLL_MS = 1000


class VoltagePrepPage(RestPage):
    """Voltage calibration prep: the multimeter on the output, and the tube
    out of the socket."""

    def __init__(self, channel: str, high: float, at_rest: str) -> None:
        super().__init__(at_rest)
        self.setTitle(t("cal.Wiz_prep_title"))
        lay = QVBoxLayout(self)
        lay.addWidget(Paragraph(t("cal.Wiz_connect_multimeter_combined",
                                   channel=channel.upper())))
        no_tube = Paragraph(t("cal.Wiz_no_tube", high=stands_at(channel, high)))
        no_tube.setStyleSheet(STYLE_WARNING_BOLD)
        lay.addWidget(no_tube)
        lay.addWidget(self.outputs_note)


class CurrentPrepPage(RestPage):
    """Current calibration prep: the recommended load for the channel, the
    resistor value and power rating the user actually connected, and the
    two points the wizard will set for them (recomputed as they are
    edited)."""

    def __init__(self, channel: str, default_resistor_ohm: float,
                 default_power_w: float, at_rest: str) -> None:
        super().__init__(at_rest)
        self.channel = channel
        self.setTitle(t("cal.Wiz_prep_title"))
        lay = QVBoxLayout(self)

        connect_label = Paragraph(t("cal.Wiz_connect_resistor",
                                     channel=channel.upper()))
        lay.addWidget(connect_label)
        lay.addSpacing(10)

        self.rec_label = Paragraph(load_recommendation(channel))
        lay.addWidget(self.rec_label)
        lay.addSpacing(10)

        res_row = QHBoxLayout()
        res_row.addWidget(QLabel(t("cal.Wiz_resistor_value")))
        self.resistor_spin = make_double_spinbox(
            min_val=NOT_ENTERED, max_val=_RESISTOR_MAX_OHM,
            value=default_resistor_ohm, decimals=1, step=100,
            tooltip_key="tip.Cal_wiz_resistor",
            on_change=self._update_preview,
        )
        self.resistor_spin.setSpecialValueText(NO_VALUE)
        res_row.addWidget(self.resistor_spin)
        res_row.addWidget(QLabel(t("common.Ohm")))
        res_row.addSpacing(12)
        res_row.addWidget(QLabel(t("cal.Wiz_resistor_power")))
        self.power_spin = make_double_spinbox(
            min_val=NOT_ENTERED, max_val=_RESISTOR_MAX_W,
            value=default_power_w, decimals=1, step=5,
            tooltip_key="tip.Cal_wiz_resistor_power",
            on_change=self._update_preview,
        )
        self.power_spin.setSpecialValueText(NO_VALUE)
        res_row.addWidget(self.power_spin)
        res_row.addWidget(QLabel(t("common.W")))
        res_row.addStretch()
        lay.addLayout(res_row)

        self.preview_label = Paragraph("")
        lay.addWidget(self.preview_label)
        self.problem_label = Paragraph("")
        self.problem_label.setStyleSheet(STYLE_WARNING_BOLD)
        lay.addWidget(self.problem_label)
        lay.addSpacing(10)

        grid_note = Paragraph(t("cal.Wiz_grid_note"))
        grid_note.setStyleSheet(STYLE_BOLD)
        lay.addWidget(grid_note)
        lay.addWidget(self.outputs_note)
        self._update_preview(default_resistor_ohm)

    def resistor_ohm(self) -> float:
        return float(self.resistor_spin.value())

    def resistor_w(self) -> float:
        return float(self.power_spin.value())

    def _update_preview(self, _value: float) -> None:
        r, w = self.resistor_ohm(), self.resistor_w()
        self.preview_label.setText(
            "" if r == NOT_ENTERED or resistor_too_small(self.channel, r)
            else points_preview(self.channel, r, w))
        self.problem_label.setText(resistor_problem(self.channel, r, w) or "")

    def validatePage(self) -> bool:
        # A load whose two points sit too close for a fit would only show
        # as a poor fit at the end — refuse here, where the fix (another
        # resistor, or the real rating) is obvious.
        return resistor_problem(self.channel, self.resistor_ohm(), self.resistor_w()) is None


class MeasurePage(OutputPage):
    """Shared measurement logic for the voltage and current measure pages.

    Carries the N-point averaged read with a reentrancy guard, the live-poll
    teardown, and a ``validatePage`` that refuses to advance past a missing or
    failed measurement. The two pages were byte-for-byte duplicates; a single
    base keeps the safety guards from drifting between them.

    Subclasses lay out the readings (``_lay_the_readings_out``) and MUST set
    ``meter_spin`` and ``meter_note`` (beside the reading of the meter); they
    put their outputs on with ``_put_on``, and keep in ``_set_v`` the voltage
    that then stands for the point.
    """

    # None: the page was never entered; _NOTHING_SET: its voltage did not
    # get to the output, and what stands there is another one's
    _set_v: Optional[float] = None
    # what the page put on the outputs, in the names and values of the wire
    _put: Tuple[Tuple[str, int], ...] = ()
    # the places of the readings taken last that went into their mean,
    # counted from the end
    _kept: Sequence[int] = ()
    meter_spin: NumberField
    meter_note: QLabel

    def __init__(self, client: LM19Serial, channel: str, title: str, unit: str,
                 cal_samples: int, cal_interval_ms: int, write_guard: Callable[[], bool]) -> None:
        super().__init__(client, cal_interval_ms, write_guard)
        self.channel = channel
        self._read_ch = read_as(channel)
        self.unit = unit
        self.cal_samples = cal_samples
        self.setTitle(title)
        self.dev_reading = 0.0
        self.dev_sigma = 0.0
        self.dev_stats: Dict[str, float] = {}
        self.meter_reading = 0.0
        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_live)
        self._poll_timer.setInterval(_POLL_MS)

    def _lay_the_readings_out(self, lay: QVBoxLayout) -> None:
        """What stands on the output, what is read of it, "Measure" and how
        far it is."""
        self.info_label = Paragraph("")
        lay.addWidget(self.info_label)
        self.live_label = QLabel("")
        self.live_label.setStyleSheet(text_color_style(COLOR_MID_GRAY))
        lay.addWidget(self.live_label)
        self.dev_label = Paragraph("")
        self.dev_label.setStyleSheet(STYLE_BOLD)
        lay.addWidget(self.dev_label)
        lay.addLayout(self._measure_row(self.cal_samples))
        lay.addWidget(self.progress)

    def initializePage(self) -> None:
        super().initializePage()
        # whatever page was on the screen has left its own voltage behind,
        # and this one its last figure
        self._put, self._set_v = (), _NOTHING_SET
        self.live_label.setText("")

    def _put_on(self, *commands: Tuple[str, int]) -> bool:
        """Command the outputs of the point, and make sure of each: the
        tester says nothing of a command it did not take. Where one did not
        get there the point is closed."""
        self._put = ()
        try:
            with self.client.goes_first():
                for name, value in commands:
                    bring(self.client, name, value)
        except PORT_ERRORS as exc:
            if not isinstance(exc, NotTaken):
                # (no command is to blame: the page is about this one, not
                # about the one it takes off beside it)
                name = next(name for name, value in commands if value)
            log.warning("%s was not set: %s", name, exc)
            self._close_the_point(self._put_to_rest(
                t("cal.Wiz_error_setting", channel=name.upper(),
                  error=why_nothing_is_read(exc)), exc))
            return False
        self._put = commands
        return True

    def _close_the_point(self, words: str) -> None:
        self._put, self._set_v = (), _NOTHING_SET
        self.info_label.setText(words)
        self._open_or_close_the_point()

    def isComplete(self) -> bool:
        """The voltage of the point is on the output. Measured without it,
        the point was one of the voltage before: two readings of 50 V made
        a fit within the bounds, and 20 V out at 250."""
        return self._set_v != _NOTHING_SET

    def _open_or_close_the_point(self) -> None:
        """Measured it can be while its own voltage is on the output: the
        buttons, and the look of the words about that voltage."""
        is_set = self.isComplete()
        self.info_label.setStyleSheet("" if is_set else STYLE_WARNING_BOLD)
        self.measure_btn.setEnabled(is_set and not self._measuring)
        self.completeChanged.emit()

    def _keys_go_to(self) -> QWidget:
        """The figure wanted next is the one of the meter."""
        return self.meter_spin if self.meter_spin.isEnabled() else self

    def cleanupPage(self) -> None:
        super().cleanupPage()
        self._poll_timer.stop()

    def _measure_row(self, samples: int) -> QHBoxLayout:
        """"Measure" and how many readings it averages."""
        row = QHBoxLayout()
        self.measure_btn = QPushButton(t("cal.Wiz_measure"))
        self.measure_btn.setToolTip(t("tip.Cal_wiz_measure"))
        self.measure_btn.clicked.connect(self._do_measure)
        row.addWidget(self.measure_btn)
        row.addWidget(QLabel(t("common.Label_colon", label=t("common.N"))))
        self.n_spin = samples_field(samples)
        row.addWidget(self.n_spin)
        return row

    def _not_while_measuring(self) -> List[QWidget]:
        return [self.measure_btn]

    def _read_sample(self) -> Tuple[float, Optional[int]]:
        """One decoded device reading of ``_read_ch`` and, for Ia, the range
        flag the firmware reports for it (``None`` for other channels)."""
        param_name, decode_fn = DECODE[self._read_ch]
        with self.client.reads_first():
            if self._read_ch == CHANNEL_IA:
                raw, ia_range = self.client.get_ia_real()
                return decode_fn(raw), ia_range
            return decode_fn(self.client.get_param(param_name, real=True)), None

    def _check_sample_ranges(self, ranges: List[Optional[int]]) -> Optional[str]:
        """Message refusing the measurement when its samples do not belong to
        the channel being calibrated; ``None`` accepts them (base: always)."""
        return None

    def _poll_live(self) -> None:
        # Periodic live-value polling — best-effort. Narrow except to
        # transient comm errors (serial timeout, malformed response,
        # OS-level I/O); programming errors propagate.
        if self.isComplete() and not self._write_guard():
            self._close_the_point(self._why_nothing_is_set())
        try:
            val, ia_range = self._read_sample()
            gone = self._gone_of(self._put)
        except PORT_ERRORS:
            # the figure read last is none of this moment
            self.live_label.setText(t("live.No_answer_tag"))
            return
        self._show_live(val, ia_range)
        if gone is not None:
            self._close_the_point(self._it_went(gone))

    def _show_live(self, value: float, ia_range: Optional[int]) -> None:
        if ia_range is None:
            text = t("cal.Wiz_live_value", value=f"{value:.3f}", unit=self.unit)
        else:
            text = t("cal.Wiz_live_value_range", value=f"{value:.3f}",
                     unit=self.unit, range=t(IA_RANGE_LABEL_KEYS[ia_range]))
        self.live_label.setText(text)

    def _say_of_the_measurement(self, text: str, wrong: bool = False) -> None:
        self.dev_label.setText(text)
        self.dev_label.setStyleSheet(STYLE_WARNING_BOLD if wrong else STYLE_BOLD)

    def _take(self, n: int) -> Tuple[List[float], List[Optional[int]], bool]:
        """The first *n* readings that stand still, without the wild ones
        among them; the ranges they came from; and whether they do: the last
        ones as they are, when none did in time."""
        self._show_progress(max(n, STILL_JUDGED_BY))
        readings: List[float] = []
        ranges: List[Optional[int]] = []

        def read() -> None:
            value, ia_range = self._read_sample()
            readings.append(value)
            ranges.append(ia_range)
            self._show_live(value, ia_range)

        places = self._until_still(
            n, read, lambda last: self._good(readings[-last:]), self._put)
        self._kept = places or list(range(-n, 0))
        return ([readings[at] for at in self._kept],
                [ranges[at] for at in self._kept], bool(places))

    def _good(self, readings: List[float]) -> List[int]:
        """The places of the last readings the point may be taken of."""
        return resting(readings, step_of(self._read_ch))

    def _do_measure(self) -> None:
        if self._measuring:
            return
        self._measuring = True
        self._poll_timer.stop()
        held = self._hold_while_measuring()
        # A failed re-measure must not leave the previous statistics behind
        # — validatePage would advance on them.
        self.dev_stats = {}
        self._say_of_the_measurement(t("cal.Wiz_waits"))
        try:
            readings, ranges, still = self._take(self.n_spin.value())
            refusal = self._check_sample_ranges(ranges)
            if refusal is not None:
                self._say_of_the_measurement(refusal, wrong=True)
                return
            mean, sigma = sum(readings) / len(readings), deviation(readings)
            self.dev_reading = mean
            self.dev_sigma = sigma
            self.dev_stats = {
                "mean": mean, "sigma": sigma,
                "min": min(readings), "max": max(readings), "n": len(readings),
                "still": still,
            }
            result = t("cal.Wiz_measure_result",
                       value=f"{mean:.3f}", sigma=f"{sigma:.4f}",
                       n=len(readings), unit=self.unit)
            if not still:
                log.warning("%s was still moving when it was measured",
                            self._read_ch)
                result += "\n" + warned(t("cal.Wiz_still_moving"))
            self._say_of_the_measurement(result, wrong=not still)
        except PORT_ERRORS as exc:
            # Comm/data error during the averaged read: leave dev_stats
            # empty so validatePage refuses to advance. Programming errors
            # propagate.
            log.warning("%s was not measured: %s", self._read_ch, exc)
            self._say_of_the_measurement(
                t("cal.Wiz_no_good_answer", error=why_nothing_is_read(exc)), wrong=True)
        except NotAsPut as gone:
            self._say_of_the_measurement("")
            self._close_the_point(self._it_went(str(gone)))
        except TesterTaken:
            self._say_of_the_measurement("")
            self._close_the_point(self._why_nothing_is_set())
        except LeftThePage:
            log.info("The wizard was closed while %s was being measured",
                     self._read_ch)
        finally:
            self.progress.setVisible(False)
            self._measuring = False
            for widget, was in held:
                widget.setEnabled(was)
            if not self._left:
                # (the voltage may have gone meanwhile)
                self._open_or_close_the_point()
                self._poll_timer.start()

    def _refuse_the_zero(self) -> None:
        """Nobody has entered what the meter shows, or the tester, where it
        is the reference itself, read nothing on the load: zero volts would
        go into the fit, and the refusal come two pages later, in other
        words."""
        asked = self.meter_spin.isEnabled()
        self.meter_note.setStyleSheet(STYLE_WARNING_BOLD)
        self.meter_note.setText(t("cal.Wiz_no_meter_reading") if asked
                                else t("cal.Wiz_nothing_on_the_load"))
        self.meter_spin.setFocus()
        self.meter_spin.selectAll()

    def validatePage(self) -> bool:
        if self._measuring or not self.isComplete():
            # A Next dispatched mid-measure (via processEvents) must not
            # advance or kick off a nested measurement.
            return False
        if self.meter_spin.isEnabled() and not self.meter_spin.value():
            self._refuse_the_zero()
            return False
        if not self.dev_stats:
            self._do_measure()       # one auto-attempt, as before
        # Read the meter entry AFTER the auto-measure: a current page on the
        # device reference fills it from the measurement just taken.
        self.meter_reading = self.meter_spin.value()
        if not self.dev_stats:
            # Still nothing valid (never measured, or the read failed):
            # block Next and say why instead of advancing with a fabricated
            # 0.0 reading. Keep an existing comm-error
            # message if _do_measure just set one.
            if not self.dev_label.text() and self.isComplete():
                self._say_of_the_measurement(t("cal.Wiz_measure_required"),
                                             wrong=True)
            return False
        if not self.meter_reading:
            self._refuse_the_zero()
            return False
        # Advancing forward: QWizard does NOT call cleanupPage on Next, so
        # stop polling here or this hidden page keeps hitting get_param.
        self._poll_timer.stop()
        return True


class VoltageMeasurePage(MeasurePage):
    """Unified voltage measurement page with live polling and N-point averaging."""

    def __init__(self, client: LM19Serial, channel: str, target_value: float, title: str, unit: str,
                 cal_samples: int, cal_interval_ms: int, write_guard: Callable[[], bool]) -> None:
        super().__init__(client, channel, title, unit, cal_samples, cal_interval_ms, write_guard)
        self.target = target_value
        self.commanded = float(target_value)
        lay = QVBoxLayout(self)
        self._lay_the_readings_out(lay)
        meter_row = QHBoxLayout()
        meter_row.addWidget(QLabel(t("cal.Wiz_multimeter_reading")))
        self.meter_spin = make_double_spinbox(
            min_val=-_METER_MAX_V, max_val=_METER_MAX_V, value=0.0,
            decimals=3, step=0.1,
            tooltip_key="tip.Cal_wiz_meter",
            on_change=lambda _value: self.meter_note.clear(),
        )
        meter_row.addWidget(self.meter_spin)
        meter_row.addWidget(QLabel(unit))
        self.meter_note = QLabel("")
        meter_row.addWidget(self.meter_note)
        lay.addLayout(meter_row)

    def initializePage(self) -> None:
        super().initializePage()
        self.commanded = float(self.target)
        if not self._write_guard():
            # Emergency-lock / hw-busy changed while the wizard is open — do
            # not command the channel.
            self.info_label.setText(self._why_nothing_is_set())
        else:
            commands = [(DECODE[self.channel][0],
                         ENCODE[self.channel](self.target))]
            complement = HEATER_COMPLEMENT.get(self.channel)
            if complement is not None:
                # Raw zero (corrected, a zero would be the offset and heat
                # the tube) — see HEATER_COMPLEMENT for the firmware
                # PWM-fight rationale.
                commands.insert(0, (DECODE[complement][0], 0))
            if self._put_on(*commands):
                self._set_v = self.commanded
                # (a grid is commanded by a magnitude)
                value = -self.target if self.channel == CHANNEL_UG1 else self.target
                self.info_label.setText(t(
                    "cal.Wiz_setting_channel", channel=self.channel.upper(),
                    value=as_set(value), unit=self.unit))
        self._open_or_close_the_point()
        self._poll_timer.start()


class CurrentMeasurePage(MeasurePage):
    """Current channel measurement page with editable source voltage,
    live polling, and N-point averaging.

    ``meter_reading`` is the voltage across the load resistor (volts);
    ``ref_current_ma()`` turns it into the reference current with the
    resistor value from the prep page (*get_resistor*). The voltage comes
    from one of two references (``reference_source()``): the tester's own
    *calibrated* reading of the source channel, averaged over the same
    samples as the current (default once that channel has been calibrated
    with a voltmeter — the two readings share the ADC reference, so a
    common drift cancels), or an external voltmeter typed in by the user.
    An uncalibrated source channel is never used silently: the device
    option is disabled with a hint and the voltmeter is the only choice.

    The voltage typed and the voltage set are two things: a typed one goes
    to the load with the button or Enter in its field, and until then the
    page cannot measure or be left forward (``isComplete``) — the point
    would be taken at another voltage than the one on the screen.
    """

    def __init__(self, client: LM19Serial, channel: str, source_ch: str, point: int, title: str, unit: str,
                 cal_samples: int, cal_interval_ms: int,
                 get_resistor: Callable[[], float],
                 calibration: CalibrationData,
                 write_guard: Callable[[], bool],
                 get_power: Callable[[], float] = lambda: 0.0) -> None:
        super().__init__(client, channel, title, unit, cal_samples, cal_interval_ms, write_guard)
        self.source_ch = source_ch
        self.point = point          # 0 = low, 1 = high (calibration_points)
        self._get_resistor = get_resistor
        self._get_power = get_power
        self.calibration = calibration
        self._ref_volts: List[float] = []   # device source readings of the last measurement
        self._forced_voltmeter = False      # voltmeter selected because the source was uncalibrated
        # the voltage of this point: the rule's for the load it was worked
        # out for, until the user sets another
        self._point_v: float = 0.0
        self._load_of_point: Optional[Tuple[float, float]] = None
        # voltage and resistor the readings on the page belong to
        self._taken_at: Optional[Tuple[int, float]] = None

        lay = QVBoxLayout(self)
        lay.addLayout(self._source_row())
        self._lay_the_readings_out(lay)
        lay.addLayout(self._reference_row())
        self.ref_hint_label = Paragraph("")
        self.ref_hint_label.setStyleSheet(STYLE_SECONDARY_SMALL)
        lay.addWidget(self.ref_hint_label)
        lay.addLayout(self._meter_row())
        # Wire after both widgets exist: the toggle greys the entry out.
        self.ref_device_radio.toggled.connect(self._on_reference_toggled)
        self._apply_reference_availability()

    def _source_row(self) -> QHBoxLayout:
        """The voltage of the point, what it means for the load, and the
        button that puts it on."""
        row = QHBoxLayout()
        row.addWidget(QLabel(t("cal.Wiz_source_voltage")))
        resistor = self._get_resistor()
        self.src_spin = make_double_spinbox(
            min_val=_LEAST_TYPED_V, max_val=DEFAULT_LIMITS[f"{self.source_ch}_max"],
            # (worked out anew when the page is entered)
            value=(CAL_SOURCE_MIN_V if resistor == NOT_ENTERED else
                   source_voltage_for(self.channel, self.point, resistor, self._get_power())),
            decimals=0, step=10,        # the protocol carries whole volts
            on_change=self._on_source_typed,
        )
        self.src_spin.setToolTip(t("tip.Cal_wiz_source_voltage",
                                   apply=t("cal.Wiz_apply_voltage")))
        self.src_spin.entered.connect(self._apply_voltage)
        row.addWidget(self.src_spin)
        row.addWidget(QLabel(t("common.V")))
        self.source_preview = QLabel("")
        self.source_preview.setStyleSheet(text_color_style(COLOR_MID_GRAY))
        row.addWidget(self.source_preview)
        self.apply_v_btn = QPushButton(t("cal.Wiz_apply_voltage"))
        self.apply_v_btn.setToolTip(t("tip.Cal_wiz_apply_voltage"))
        self.apply_v_btn.clicked.connect(self._apply_voltage)
        row.addWidget(self.apply_v_btn)
        return row

    def _reference_row(self) -> QHBoxLayout:
        """Whose reading of the voltage on the load is taken."""
        row = QHBoxLayout()
        row.addWidget(QLabel(t("cal.Wiz_ref_source")))
        self.ref_device_radio = QRadioButton(
            t("cal.Wiz_ref_device", source=self.source_ch.upper()))
        self.ref_device_radio.setToolTip(t("tip.Cal_wiz_ref_device"))
        self.ref_voltmeter_radio = QRadioButton(t("cal.Wiz_ref_voltmeter"))
        self.ref_voltmeter_radio.setToolTip(t("tip.Cal_wiz_ref_voltmeter"))
        self._ref_group = QButtonGroup(self)
        for radio in (self.ref_device_radio, self.ref_voltmeter_radio):
            self._ref_group.addButton(radio)
            row.addWidget(radio)
        row.addStretch()
        return row

    def _meter_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(QLabel(t("cal.Wiz_resistor_voltage")))
        self.meter_spin = make_double_spinbox(
            min_val=0, max_val=_METER_MAX_V, value=0.0,
            decimals=2, step=1.0,
            tooltip_key="tip.Cal_wiz_resistor_voltage",
            on_change=self._update_ref_label,
        )
        row.addWidget(self.meter_spin)
        row.addWidget(QLabel(t("common.V")))
        self.ref_label = self.meter_note = QLabel("")
        row.addWidget(self.ref_label)
        return row

    # ── reference voltage source ─────────────────────────────────────

    def _source_calibrated(self) -> bool:
        """The READ of the source channel has been corrected, by the wizard or
        by hand — an identity fit that was never calibrated does not count."""
        return self.calibration.get_channel(
            self.source_ch, CAL_READ).calibrated_at is not None

    def _apply_reference_availability(self) -> None:
        available = self._source_calibrated()
        self.ref_device_radio.setEnabled(available)
        self.ref_hint_label.setText(
            "" if available else
            t("cal.Wiz_ref_device_unavailable", source=self.source_ch.upper()))
        if available:
            # The voltmeter stays only when the user picked it; a voltmeter
            # forced by an uncalibrated source gives way to the device as
            # soon as the source has been calibrated.
            if self._forced_voltmeter or not self.ref_voltmeter_radio.isChecked():
                self.ref_device_radio.setChecked(True)
                self._forced_voltmeter = False
        else:
            self.ref_voltmeter_radio.setChecked(True)
            self._forced_voltmeter = True
        self._lock_the_meter()

    def reference_source(self) -> str:
        return REFERENCE_DEVICE if self.ref_device_radio.isChecked() else REFERENCE_VOLTMETER

    def _lock_the_meter(self) -> None:
        # Device reference: the field shows what was measured and cannot be
        # edited; voltmeter: the user types the reading.
        self.meter_spin.setEnabled(self.reference_source() == REFERENCE_VOLTMETER)

    def _on_reference_toggled(self, device: bool) -> None:
        """The figure in the field is the one of the reference chosen: the
        record of the calibration names whose reading it is."""
        self._lock_the_meter()
        if device and self._ref_volts:
            self.meter_spin.setValue(sum(self._ref_volts) / len(self._ref_volts))
        elif device and self.dev_stats:
            # measured without a look at the source
            self._forget_the_readings()
        elif self._ref_volts:
            # the tester's own, and the user has read no meter yet
            self.meter_spin.setValue(0.0)
        # (what was asked for under the other reference is not any more)
        self._update_ref_label(self.meter_spin.value())

    def _read_source_voltage(self) -> float:
        """Calibrated reading of the source channel (physical volts)."""
        param_name, decode_fn = DECODE[self.source_ch]
        with self.client.reads_first():
            raw = self.client.get_param(param_name, real=True)
        return self.calibration.apply_read(self.source_ch, decode_fn(raw))

    def _read_sample(self) -> Tuple[float, Optional[int]]:
        # Device reference: the source voltage is read right next to every
        # current sample, so both averages describe the same seconds. Only
        # during a measurement — the live poll uses the same read, and its
        # readings must not dilute the measured mean.
        sample = super()._read_sample()
        if self._measuring and self.reference_source() == REFERENCE_DEVICE:
            self._ref_volts.append(self._read_source_voltage())
        return sample

    def _good(self, readings: List[float]) -> List[int]:
        # (a wild reading of the reference is an error of the whole point,
        # and both means are to be of the same moments)
        places = super()._good(readings)
        if self._ref_volts:
            own = resting(self._ref_volts[-len(readings):],
                          step_of(self.source_ch))
            places = [at for at in places if at in own]
        return places

    def _how_to_go_on(self) -> str:
        return t("cal.Wiz_apply_again", apply=t("cal.Wiz_apply_voltage"))

    def _not_while_measuring(self) -> List[QWidget]:
        # (half way through, another voltage would be averaged with this one,
        # and another reference have some of its readings or none)
        return [*super()._not_while_measuring(), self.src_spin,
                self.apply_v_btn, self.ref_device_radio,
                self.ref_voltmeter_radio]

    def _do_measure(self) -> None:
        if self._measuring:
            return          # reentrant call: leave the running measurement's readings alone
        self._ref_volts = []
        super()._do_measure()
        if not self.dev_stats:
            self._ref_volts = []
        elif self._ref_volts:
            self._ref_volts = [self._ref_volts[at] for at in self._kept]
            self.meter_spin.setValue(sum(self._ref_volts) / len(self._ref_volts))

    def ref_current_ma(self) -> float:
        """Reference current of this point: voltmeter reading / load resistor."""
        return CalibrationData.reference_current_ma(
            self._get_resistor(), self.meter_spin.value())

    def _typed_v(self) -> int:
        """What the field asks for, as the tester would be told it."""
        return ENCODE[self.source_ch](self.src_spin.value())

    def isComplete(self) -> bool:
        """The voltage in the field is the one on the load (a page that was
        never entered has nothing on the load to compare with)."""
        return self._set_v is None or self._typed_v() == self._set_v

    def _on_source_typed(self, _value: float) -> None:
        """Expected current and resistor power for the voltage in the field,
        and whether that voltage is on the load. (The rule keeps its points
        within the resistor and the tester; a voltage of one's own is held
        by nothing, so what is too much for either is marked before it is
        set.)"""
        r, v = self._get_resistor(), self.src_spin.value()
        too_much = False
        shown = []
        for figure, limit in ((v / r * MA_PER_A, _SOURCE_MAX_MA[self.source_ch]),
                              (v * v / r, self._get_power())):
            text = f"{figure:.1f}"
            if 0.0 < limit < figure:            # (0: the rating is not known)
                too_much = True
                text += f" (> {as_set(limit)})"
            shown.append(text)
        preview = t("cal.Wiz_source_preview", i=shown[0], p=shown[1])
        self.source_preview.setText(warned(preview) if too_much else preview)
        self.source_preview.setStyleSheet(
            STYLE_WARNING_BOLD if too_much else text_color_style(COLOR_MID_GRAY))
        self._show_what_is_set()

    def _show_what_is_set(self) -> None:
        if self._set_v not in (None, _NOTHING_SET):
            # (otherwise the label says why nothing is)
            text = t("cal.Wiz_setting_source_voltage",
                     source=self.source_ch.upper(), value=self._set_v)
            if not self.isComplete():
                text += " " + t("cal.Wiz_typed_not_set", value=self._typed_v(),
                                apply=t("cal.Wiz_apply_voltage"))
            self.info_label.setText(text)
        self._open_or_close_the_point()

    def _forget_the_readings(self) -> None:
        """They were taken at another voltage or on another resistor: a
        current of 42 V against a meter that shows 45 made a fit within the
        bounds, and wrong by the difference."""
        self.dev_reading = self.dev_sigma = self.meter_reading = 0.0
        self.dev_stats = {}
        self._ref_volts = []
        self._say_of_the_measurement("")
        self.meter_spin.setValue(0.0)

    def _update_ref_label(self, _value: float) -> None:
        if self._get_resistor() == NOT_ENTERED:
            return                  # (the pages are built before it is)
        self.ref_label.setStyleSheet(text_color_style(COLOR_MID_GRAY))
        volts = self.meter_spin.value()
        value = f"{self.ref_current_ma():.3f}"
        # the tester reads its source in whole volts: of the 34 of the lower
        # point one is 3 %, and the current is calibrated no better
        self.ref_label.setText(
            t("cal.Wiz_ref_current_coarse", value=value, unit=self.unit,
              pct=f"{step_of(self.source_ch) / volts * PERCENT:.1f}")
            if self.ref_device_radio.isChecked() and volts > 0
            else t("cal.Wiz_ref_current", value=value, unit=self.unit))

    def initializePage(self) -> None:
        super().initializePage()
        # The source voltage follows the resistor and rating on the prep
        # page (which may have been edited since the last visit):
        # U = I_target · R. It stays editable afterwards, and what the user
        # has set stays the voltage of the point for that load.
        load = (self._get_resistor(), self._get_power())
        if load != self._load_of_point:
            self._load_of_point = load
            self._point_v = source_voltage_for(self.channel, self.point, *load)
        self.src_spin.setValue(self._point_v)
        self._on_source_typed(self._point_v)
        self._update_ref_label(self.meter_spin.value())
        self._apply_reference_availability()
        self._apply_voltage()
        self._poll_timer.start()

    def _apply_voltage(self) -> None:
        """Put the voltage in the field on the load, with the grid open for
        the measurement (see ``GRID_OPEN_RAW``): when the page is entered,
        with the button, with Enter in the field."""
        if self._measuring:
            return
        if not self._write_guard():
            # Emergency-lock / hw-busy changed while the wizard is open —
            # do not command the source.
            self.info_label.setText(self._why_nothing_is_set())
            return
        self.src_spin.interpretText()       # (a button does not end the typing)
        volts = self._typed_v()
        at = (volts, self._get_resistor())
        if self._taken_at not in (None, at):
            self._forget_the_readings()
        self._taken_at = at
        if self._put_on((DECODE[self.source_ch][0], volts),
                        (DECODE[CHANNEL_UG1][0], GRID_OPEN_RAW)):
            self._set_v, self._point_v = volts, float(volts)
            self._show_what_is_set()

    def _check_sample_ranges(self, ranges: List[Optional[int]]) -> Optional[str]:
        # apply_read picks ia_low/ia_high by the range flag the firmware
        # reports for each reading — a calibration point whose samples came
        # from the other range would be stored for a range it was never
        # measured on (wrong load resistor / source voltage). The firmware
        # switches with hysteresis, so the value alone cannot tell.
        if self.channel not in IA_RANGE_CHANNELS:
            return None
        expected = EXPECTED_RANGE[self.channel]
        wrong = sum(1 for r in ranges if r != expected)
        if not wrong:
            return None
        return t("cal.Wiz_current_wrong_range",
                 channel=self.channel, wrong=wrong, n=len(ranges),
                 range=t(IA_RANGE_LABEL_KEYS[expected]))
