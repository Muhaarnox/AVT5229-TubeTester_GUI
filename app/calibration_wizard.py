"""Step-by-step calibration wizard dialog for a single channel.

Voltage channels: one wizard collects commanded, device reading and
multimeter at two points. The multimeter feeds the READ fit only; the
SET correction is auto-derived from the fresh READ + the observed DAC
transfer (``derive_set_two_point``).
Fits outside sanity bounds (``fit_within_bounds``) are refused.

Current channels (Ia low/high, Ig2): load-resistor method — the user
connects a resistor and a voltmeter across it, the device sets a voltage,
the user enters the voltmeter reading and the reference current is U / R.
Two points → READ correction. Same structure as voltage. The current pages
run with Ug1 = 0 (see ``GRID_OPEN_RAW``); their points are chosen in
current for the resistor and power rating entered on the prep page
(``lm19.calibration.calibration_points``), the source voltages are U = I·R
(``calibration_load.source_voltage_for``), and every Ia sample must come
from the range being calibrated (firmware ``?Rg;`` flag). Ia high ends with
the range stitch (``RangeStitchPage``): one current inside the hysteresis
band read on both ranges, the 200 mA offset tied to the 20 mA calibration
there.

All measure pages feature:
- Live polling (QTimer, ~1s) showing instantaneous device reading
- N-point averaged "Measure" button with sigma/stats
- Quality metadata stored per-channel

An output is live on the page that measures it and on no other
(``OutputPage``), and what stands on it is what the page says: the pages
that ask for hands on the leads, and the result, are entered with the
outputs reset (``RestPage``); a page come back to sets its own voltage
again; a voltage typed and not set, or not taken by the tester, is measured
by nobody; a measurement belongs to the voltage and the resistor it was
taken at; and the voltages of the range stitch stand while it runs.

The tester acknowledges nothing, so every command is followed by the
question what it holds (``lm19.safe_reset.bring``), and the question is
asked again while a point is watched and measured: the protection takes a
voltage off by itself. Where the answer is not what the page put there, or
none comes, the outputs go to rest first and the page speaks then
(``_put_to_rest``); and nothing is put on again over the error of a trip,
which stands until somebody turns the knob of the tester. A measurement
begins when the reading stands still (``lm19.calibration.resting``): an
output is on its way for seconds.

The pages: what they have in common (``calibration_pages``), the two points
(``calibration_measure_pages``, their load - ``calibration_load``), the stitch
(``calibration_stitch_page``), the results (``calibration_result_pages``).
"""

from __future__ import annotations

from typing import Callable, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QMessageBox, QWidget, QWizard

from app.calibration_load import CURRENT_SOURCE
from app.calibration_measure_pages import CurrentMeasurePage, CurrentPrepPage, VoltageMeasurePage, VoltagePrepPage
from app.calibration_pages import OutputPage, RestPage, not_reset, stands_at
from app.calibration_result_pages import ReadResultPage, VoltageResultPage
from app.calibration_stitch_page import RangeStitchPage
from app.calibration_wire import DECODE, HEATER_COMPLEMENT
from i18n_setup import t
from lm19.calibration import (
    ALL_SET_CHANNELS,
    CHANNEL_IA_HIGH,
    CHANNEL_IH,
    CHANNEL_UA,
    CHANNEL_UG1,
    CHANNEL_UG2,
    CHANNEL_UH,
    CHANNEL_UNITS,
    CalibrationData,
)
from lm19.config import DEFAULT_LIMITS
from lm19.protocol import LM19Serial
from lm19.safe_reset import ResetOutcome, in_reset_order, nothing_reset, zero_outputs

# ── module local constants ──
_L = DEFAULT_LIMITS
_VOLTAGE_LOW = {
    CHANNEL_UA:  round(_L["ua_max"] / 6, -1),       # 50
    CHANNEL_UG2: round(_L["ug2_max"] / 6, -1),      # 50
    CHANNEL_UG1: round(_L["ug1_max"] / 12),          # 2
    CHANNEL_UH:  round(_L["uh_max"] / 5),            # 3
    CHANNEL_IH:  round(_L["ih_max"] / 5, 1),         # 0.5
}
_VOLTAGE_HIGH = {
    CHANNEL_UA:  round(_L["ua_max"] * 5 / 6, -1),   # 250
    CHANNEL_UG2: round(_L["ug2_max"] * 5 / 6, -1),  # 250
    CHANNEL_UG1: round(_L["ug1_max"] * 5 / 6),      # 20
    CHANNEL_UH:  round(_L["uh_max"] * 4 / 5),       # 12
    CHANNEL_IH:  round(_L["ih_max"] * 4 / 5, 1),    # 2.0
}
# (where whoever opens the wizard names no resistor)
_DEFAULT_RESISTOR_OHM = 10_000.0
_DEFAULT_RESISTOR_W = 10.0


def outputs_driven_for(channel: str) -> List[str]:
    """The outputs the wizard of *channel* commands: what it resets, and
    what its first page tells the state of."""
    if channel in CURRENT_SOURCE:
        # the measure pages open the grid to 0 V: it goes back to the safe
        # lock together with the source
        return [CURRENT_SOURCE[channel], CHANNEL_UG1]
    # the measure pages of a heater channel take the other setpoint off
    complement = HEATER_COMPLEMENT.get(channel)
    return [channel] if complement is None else [channel, complement]


class CalibrationWizard(QWizard):
    """Two-point calibration wizard for a single channel.

    For voltage channels: collects commanded, device reading, and
    multimeter at two points — fits READ from the multimeter and
    auto-derives SET from that fresh READ.

    For current channels (ia_low, ia_high, ig2): load-resistor method — sets
    source voltage to produce two different currents through a known
    resistor; the reference current is the voltmeter reading across the
    resistor divided by its value.
    """

    def __init__(
        self,
        client: LM19Serial,
        calibration: CalibrationData,
        channel: str,
        cal_samples: int = 10,
        cal_interval_ms: int = 200,
        parent: Optional[QWidget] = None,
        *,
        write_guard: Callable[[], bool],
        resistor_ohm: Optional[float] = None,
        resistor_w: Optional[float] = None,
        on_reset_outcome: Callable[[ResetOutcome], None] = (
            lambda outcome: None),
        cutoff_bias_v: float = -_L["ug1_max"],
    ) -> None:
        super().__init__(parent)
        self.client = client
        self.calibration = calibration
        self.channel = channel
        self.cal_samples = cal_samples
        self.cal_interval_ms = cal_interval_ms
        # What the reset on close came to goes where every reset of the
        # window goes: an output it did not reach stays named in the top
        # row, the dialog alone is gone with a click.
        self._on_reset_outcome = on_reset_outcome
        self._cutoff_bias_v = cutoff_bias_v
        # The launch path (_start_wizard) already refuses to open under
        # emergency-lock / hw-busy; this guards per-page set_param if state
        # changes while the wizard is open.
        self._write_guard = write_guard
        # Current channels only: initial load-resistor value and rating
        # (None → the defaults); ``resistor_ohm()`` / ``resistor_w()``
        # return what was entered.
        self._initial_resistor_ohm = resistor_ohm
        self._initial_resistor_w = resistor_w
        self._prep_page: Optional[CurrentPrepPage] = None

        self.unit = CHANNEL_UNITS[channel]

        self.setWindowTitle(t("cal.Wizard_title", channel=channel.upper()))
        self.setMinimumWidth(560)
        self._touched_channels = outputs_driven_for(channel)

        if channel in CURRENT_SOURCE:
            self._build_current_wizard()
        else:
            self._build_voltage_wizard()

        self._outputs_used = False      # by any page so far
        self._entered_forward: Optional[int] = None
        self.currentIdChanged.connect(self._on_page_shown)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Enter presses the button it is on (a button takes it itself) and
        no other. A dialog hands it on to its default button, and here that
        is "Next": a meter reading typed for 50 V put 250 V on the leads in
        the user's hands."""
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)

    def initializePage(self, page_id: int) -> None:
        self._entered_forward = page_id
        super().initializePage(page_id)

    def _on_page_shown(self, page_id: int) -> None:
        """The outputs follow the page on the screen. Qt prepares a page on
        the way forward alone: come back to, the low point stood under the
        voltage of the high one, and so did the preparation, which asks for
        hands on the leads."""
        for which, tip in (
                (QWizard.WizardButton.NextButton, t("tip.Cal_wiz_next")),
                (QWizard.WizardButton.BackButton, t("tip.Cal_wiz_back")),
                (QWizard.WizardButton.CancelButton, t("tip.Cal_wiz_cancel")),
                (QWizard.WizardButton.FinishButton, t("tip.Cal_wiz_finish"))):
            # (here: "Back" is the arrow of the title bar once the window
            # has its style, and before that another button)
            self.button(which).setToolTip(tip)
        page = self.page(page_id)           # none once the wizard is closed
        forward = self._entered_forward == page_id
        self._entered_forward = None
        if isinstance(page, OutputPage):
            self._outputs_used = True
            if not forward:
                page.initializePage()
        elif isinstance(page, RestPage) and self._outputs_used:
            outcome = self.reset_outputs()
            page.say_of_the_outputs(outcome)    # (before the dialog stands over it)
            self._warn_of(outcome)
        if page is not None:
            # Nothing is under the keys of a new page: Qt offers its first
            # field or button, and an Enter that is held would have gone
            # through the whole wizard, or a figure for the meter been typed
            # as the voltage of the load.
            page.setFocus()

    def resistor_ohm(self) -> Optional[float]:
        """Load resistor entered on the prep page; ``None`` for voltage wizards."""
        return self._prep_page.resistor_ohm() if self._prep_page is not None else None

    def resistor_w(self) -> Optional[float]:
        """Power rating of the load resistor entered on the prep page; ``None`` for voltage wizards."""
        return self._prep_page.resistor_w() if self._prep_page is not None else None

    def _build_voltage_wizard(self) -> None:
        ch = self.channel

        def point(title: str, volts: float) -> VoltageMeasurePage:
            page = VoltageMeasurePage(self.client, ch, volts, title, self.unit,
                                      self.cal_samples, self.cal_interval_ms, self._write_guard)
            self.addPage(page)
            return page
        self.addPage(VoltagePrepPage(ch, _VOLTAGE_HIGH[ch], self._hands_may_go_on()))
        low = point(t("cal.Wiz_low_point"), _VOLTAGE_LOW[ch])
        high = point(t("cal.Wiz_high_point"), _VOLTAGE_HIGH[ch])
        self.addPage(VoltageResultPage(self.calibration, ch, low, high, self.unit,
                                       ch in ALL_SET_CHANNELS, self.at_rest()))

    def _build_current_wizard(self) -> None:
        ch = self.channel
        self._prep_page = prep = CurrentPrepPage(
            ch, _DEFAULT_RESISTOR_OHM if self._initial_resistor_ohm is None else self._initial_resistor_ohm,
            _DEFAULT_RESISTOR_W if self._initial_resistor_w is None else self._initial_resistor_w,
            self._hands_may_go_on())

        def point(number: int, title: str) -> CurrentMeasurePage:
            page = CurrentMeasurePage(self.client, ch, CURRENT_SOURCE[ch], number, title, self.unit,
                                      self.cal_samples, self.cal_interval_ms, prep.resistor_ohm,
                                      self.calibration, self._write_guard, get_power=prep.resistor_w)
            self.addPage(page)
            return page
        self.addPage(prep)
        low, high = point(0, t("cal.Wiz_low_point")), point(1, t("cal.Wiz_high_point"))
        stitch = None
        if ch == CHANNEL_IA_HIGH:
            # The 200 mA range is tied to the 20 mA range inside the
            # hysteresis band — the step at the switch-over is removed by
            # construction (see lm19.calibration.stitched_high_offset).
            stitch = RangeStitchPage(self.client, prep.resistor_ohm, self.calibration,
                                     self.cal_samples, self.cal_interval_ms, self._write_guard)
            self.addPage(stitch)
        self.addPage(ReadResultPage(self.calibration, ch, low, high, self.unit, prep.resistor_ohm, prep.resistor_w,
                                    stitch_page=stitch, at_rest=self.at_rest()))

    def done(self, result: int) -> None:
        self._warn_of(self.reset_outputs())
        super().done(result)

    def _rest_values(self) -> str:
        """What a reset leaves on every output of this wizard (the grid is
        not off then: it stands at its lock)."""
        return ", ".join(
            stands_at(output, abs(self._cutoff_bias_v) if output == CHANNEL_UG1 else 0)
            for output in self._touched_channels)

    def at_rest(self) -> str:
        """What a page says once the tester has confirmed a reset."""
        return t("cal.Wiz_outputs_were_reset", outputs=self._rest_values())

    def _hands_may_go_on(self) -> str:
        """... and the one that asks to connect the leads."""
        return t("cal.Wiz_outputs_off", outputs=self._rest_values())

    def reset_outputs(self, silent: bool = False) -> ResetOutcome:
        """Every output this wizard drives, to its safe state, as the tester
        confirms it. NOT write-guarded: driving outputs to the safe state
        must always be attempted, even under emergency-lock / busy (like
        _emergency_zero_outputs). One that has just been *silent* gets the
        commands and is not waited for once more: the window would stand
        for seconds, and nobody answer."""
        order = in_reset_order(DECODE[ch][0] for ch in self._touched_channels)
        with self.client.goes_first():
            outcome = zero_outputs(self.client, self._cutoff_bias_v,
                                   confirm=not silent, order=order)
        if silent:
            outcome = nothing_reset(True, order)
        self._on_reset_outcome(outcome)
        return outcome

    def _warn_of(self, outcome: ResetOutcome) -> None:
        """The operator must not believe the tester is de-energized when it
        is not."""
        if not outcome.complete:
            QMessageBox.warning(self, t("msg.COM"), not_reset(outcome))
