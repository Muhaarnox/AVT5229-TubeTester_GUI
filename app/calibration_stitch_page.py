"""The page of the calibration wizard that ties the two ranges of the anode
current together: one current read on both."""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional

from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from app.calibration_load import GRID_OPEN_RAW
from app.calibration_pages import (
    LeftThePage, NotAsPut, OutputPage, Paragraph, TesterTaken, deviation, samples_field,
    stands_at,
)
from app.calibration_wire import DECODE, IA_RANGE_LABEL_KEYS, step_of
from app.trip_words import why_nothing_is_read
from app.ui_theme import COLOR_MID_GRAY, STYLE_BOLD, STYLE_WARNING_BOLD, text_color_style
from i18n_setup import t
from lm19.calibration import (
    CAL_READ,
    CAL_STITCH_MA,
    CHANNEL_IA,
    CHANNEL_IA_LOW,
    CHANNEL_UA,
    STILL_JUDGED_BY,
    CalibrationData,
    resting,
    stitch_voltages,
)
from lm19.constants import IA_RANGE_200MA, IA_RANGE_20MA
from lm19.protocol import PARAM_UA, PARAM_UG1, LM19Serial
from lm19.safe_reset import PORT_ERRORS, bring, take_off

log = logging.getLogger(__name__)

# ── module local constants ──
# Range stitch pacing: each approach step waits for the firmware ramp and a
# frame, each burst starts after the read-back has had frames to settle.
_STITCH_STEP_SETTLE_S = 0.5
_STITCH_READ_SETTLE_S = 1.0


class _StillMoving(Exception):
    """A reading that did not come to rest, where none may be taken."""


class RangeStitchPage(OutputPage):
    """Ia high only: reads one current on both ranges (see
    ``lm19.calibration.stitch_voltages``). Approached from below in small
    steps the tester stays on the 20 mA range, approached so from above it
    stays on the 200 mA range; the result page turns the pair into the
    200 mA READ offset (``stitched_high_offset``). The sequence commands
    the source itself; the user only starts it, and the load is under
    voltage while it runs and at no other time. A measurement whose
    samples did not hold their range is refused, not averaged.
    """

    def __init__(self, client: LM19Serial, get_resistor: Callable[[], float],
                 calibration: CalibrationData, cal_samples: int,
                 cal_interval_ms: int, write_guard: Callable[[], bool]) -> None:
        super().__init__(client, cal_interval_ms, write_guard)
        self._get_resistor = get_resistor
        self.calibration = calibration
        self._result: Optional[Dict[str, float]] = None
        self._taken_with: Optional[float] = None    # ... the resistor it was
        self.setTitle(t("cal.Wiz_stitch_title"))

        lay = QVBoxLayout(self)
        self.intro_label = Paragraph("")
        lay.addWidget(self.intro_label)
        self.hint_label = Paragraph("")
        self.hint_label.setStyleSheet(STYLE_WARNING_BOLD)
        lay.addWidget(self.hint_label)
        lay.addSpacing(8)

        run_row = QHBoxLayout()
        self.run_btn = QPushButton(t("cal.Wiz_stitch_run"))
        self.run_btn.setToolTip(t("tip.Cal_wiz_stitch_run"))
        self.run_btn.clicked.connect(self._run)
        run_row.addWidget(self.run_btn)
        run_row.addWidget(QLabel(t("common.Label_colon", label=t("common.N"))))
        self.n_spin = samples_field(cal_samples)
        run_row.addWidget(self.n_spin)
        run_row.addStretch()
        lay.addLayout(run_row)

        lay.addWidget(self.progress)
        self.status_label = Paragraph("")
        lay.addWidget(self.status_label)
        self.result_label = Paragraph("")
        self.result_label.setStyleSheet(STYLE_BOLD)
        lay.addWidget(self.result_label)

        self.skip_cb = QCheckBox(t("cal.Wiz_stitch_skip"))
        self.skip_cb.setToolTip(t("tip.Cal_wiz_stitch_skip"))
        lay.addWidget(self.skip_cb)

    # ── results ──────────────────────────────────────────────────────

    def result(self) -> Optional[Dict[str, float]]:
        """``{"dev_low_ma", "dev_high_ma", "sigma_low", "sigma_high", "n",
        "source_v"}`` of a taken stitch; ``None`` when skipped or not taken."""
        return None if self.skip_cb.isChecked() else self._result

    def _not_while_measuring(self) -> List[QWidget]:
        return [self.run_btn]

    def initializePage(self) -> None:
        super().initializePage()
        _approach, v_stitch, _ = stitch_voltages(self._get_resistor())
        self.intro_label.setText(t("cal.Wiz_stitch_intro",
                                   i=f"{CAL_STITCH_MA:.1f}", v=f"{v_stitch}"))
        low_calibrated = self.calibration.get_channel(CHANNEL_IA_LOW, CAL_READ).calibrated_at is not None
        self.hint_label.setText("" if low_calibrated else t("cal.Wiz_stitch_low_uncalibrated"))
        if self._taken_with != self._get_resistor():
            # (it is of other voltages than the ones named above it)
            self._result = None
            self.result_label.setText("")
        self._source_off()

    def _source_off(self) -> None:
        """The voltage of the point before stood on the load under a page
        that did not name it, and the last one of the stitch after its end.
        (Not guarded, like every zeroing.)"""
        try:
            with self.client.goes_first():
                take_off(self.client, PARAM_UA)
        except PORT_ERRORS as exc:
            log.warning("Ua was not taken off the load: %s", exc)
            self.status_label.setText(t("cal.Wiz_reset_failed", channels="UA"))
            self.status_label.setStyleSheet(STYLE_WARNING_BOLD)
        else:
            self._say_calmly(t("cal.Wiz_outputs_were_reset",
                               outputs=stands_at(CHANNEL_UA, 0)))

    def _say_calmly(self, text: str) -> None:
        self.status_label.setText(text)
        self.status_label.setStyleSheet(text_color_style(COLOR_MID_GRAY))

    def _give_up(self, words: str) -> None:
        """The stitch is not taken, and *words* say why, and that the
        outputs are at rest."""
        self.result_label.setText(words)
        self._say_calmly("")

    def _how_to_go_on(self) -> str:
        return t("cal.Wiz_stitch_again")

    def _set_source(self, volts: int) -> None:
        """The next voltage of the stitch: not over the error of a trip. (A
        short at one step had the next ones put on it all the same, 197 V
        and 8 s long, with no protection left to trip.)"""
        with self.client.goes_first():
            bring(self.client, PARAM_UA, volts)
        self._wait(_STITCH_STEP_SETTLE_S)

    def _read_burst(self, n: int, expected_range: int, volts: int) -> Optional[List[float]]:
        """*n* Ia samples at *volts* that stand still; ``None`` where some of
        them came from the other range, and the page says so."""
        values: List[float] = []
        ranges: List[int] = []

        def read() -> None:
            with self.client.reads_first():
                raw, ia_range = self.client.get_ia_real()
            values.append(DECODE[CHANNEL_IA][1](raw))
            ranges.append(ia_range)

        places = self._until_still(
            n, read, lambda last: resting(values[-last:], step_of(CHANNEL_IA)),
            ((PARAM_UA, volts),))
        if not places:
            raise _StillMoving
        wrong = sum(1 for at in places if ranges[at] != expected_range)
        if wrong:
            self.result_label.setText(t("cal.Wiz_stitch_wrong_range",
                                        range=t(IA_RANGE_LABEL_KEYS[expected_range]),
                                        n=wrong, total=len(places)))
            return None
        return [values[at] for at in places]

    def _run(self) -> None:
        if self._measuring:
            return
        if not self._write_guard():
            self.status_label.setText(self._why_nothing_is_set())
            return
        self._measuring = True
        held = self._hold_while_measuring()
        self._result, self._taken_with = None, self._get_resistor()
        self.result_label.setText("")
        n = self.n_spin.value()
        self._show_progress(2 * max(n, STILL_JUDGED_BY))
        at_rest = False
        try:
            self._stitch(n)
        except PORT_ERRORS as exc:
            # Comm/data error mid-sequence: no result, say why; programming
            # errors propagate.
            log.warning("The ranges were not stitched: %s", exc)
            self._give_up(self._put_to_rest(
                t("cal.Wiz_not_stitched", error=why_nothing_is_read(exc)), exc))
            at_rest = True
        except _StillMoving:
            self._give_up(self._put_to_rest(t("cal.Wiz_still_moving")))
            at_rest = True
        except NotAsPut as gone:
            self._give_up(self._it_went(str(gone)))
            at_rest = True
        except TesterTaken:
            # (whoever took it has reset the outputs)
            self._give_up(self._why_nothing_is_set())
            at_rest = True
        except LeftThePage:
            log.info("The wizard was closed while the ranges were being "
                     "stitched")
        finally:
            self.progress.setVisible(False)
            self._measuring = False
            for widget, was in held:
                widget.setEnabled(was)
            if not self._left and not at_rest:
                self._source_off()

    def _stitch(self, n: int) -> None:
        """One current on the 20 mA range, and on the 200 mA range."""
        from_below, v_stitch, from_above = stitch_voltages(self._taken_with)
        # 20 mA range: from below, in steps the frame mean cannot mistake
        self._say_calmly(t("cal.Wiz_stitch_status_approach", v=f"{v_stitch}"))
        with self.client.goes_first():
            bring(self.client, PARAM_UG1, GRID_OPEN_RAW)
        for v in from_below:
            self._set_source(v)
        self._wait(_STITCH_READ_SETTLE_S)
        low_vals = self._read_burst(n, IA_RANGE_20MA, v_stitch)
        if low_vals is None:
            return
        # 200 mA range: over the band and back to the same voltage
        self.status_label.setText(t("cal.Wiz_stitch_status_above", v=f"{from_above[0]}"))
        for v in from_above:
            self._set_source(v)
        self._wait(_STITCH_READ_SETTLE_S)
        high_vals = self._read_burst(n, IA_RANGE_200MA, v_stitch)
        if high_vals is None:
            return
        low = sum(low_vals) / len(low_vals)
        high = sum(high_vals) / len(high_vals)
        self._result = {
            "dev_low_ma": low, "dev_high_ma": high,
            "sigma_low": deviation(low_vals), "sigma_high": deviation(high_vals),
            "n": min(len(low_vals), len(high_vals)), "source_v": v_stitch,
        }
        self.result_label.setText(t("cal.Wiz_stitch_result",
                                    low=f"{low:.3f}", high=f"{high:.3f}",
                                    delta=f"{high - low:+.3f}",
                                    n=self._result["n"]))

    def validatePage(self) -> bool:
        if self._measuring:
            return False
        if self.skip_cb.isChecked() or self._result is not None:
            return True
        self.result_label.setText(t("cal.Wiz_stitch_required"))
        return False
