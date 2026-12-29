"""What the pages of the calibration wizard have in common: room for their texts,
the words for what stands on the outputs, and the two kinds of them - a page
that drives nothing (``RestPage``) and one that drives the outputs it measures
(``OutputPage``)."""

from __future__ import annotations

import math
import time
from typing import Callable, List, Optional, Sequence, Tuple

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QApplication, QLabel, QProgressBar, QWidget, QWizard, QWizardPage

from app.trip_words import names_of_the_error
from app.ui_theme import STYLE_BOLD, STYLE_WARNING_BOLD
from app.widget_factory import WholeNumberField, make_int_spinbox
from i18n_setup import t
from lm19.calibration import CHANNEL_IH, CHANNEL_UG1, STILL_JUDGED_BY
from lm19.constants import MS_PER_S
from lm19.label_formats import as_set
from lm19.protocol import LM19Serial
from lm19.safe_reset import PORT_ERRORS, NoAnswer, ProtectionStands, ResetOutcome, lost, standing_error

# How long a page waits for its output to stand still; the slowest of them,
# a heater, needs half of it. And how often it looks meanwhile whether what
# it put on the outputs is there.
_STILL_WITHIN_S = 30.0
_LOOK_EVERY_S = 1.0
# (what an interval of none is taken for where readings are counted)
_USUAL_INTERVAL_MS = 200
# The window grows, its texts learn their width and want another line: so
# many times a page asks for room. Twice is enough for every one there is.
_ROOM_ROUNDS = 4
# How long "Cancel" may wait for an ear while an output settles.
_HEARING_S = 0.1


def stands_at(output: str, commanded: float) -> str:
    """An output and what is on it, as a person would say it: a grid is
    commanded by a magnitude."""
    value = -commanded if output == CHANNEL_UG1 else commanded
    unit = t("common.A") if output == CHANNEL_IH else t("common.V")
    return f"{output.upper()} = {as_set(value)} {unit}"


def not_reset(outcome: ResetOutcome) -> str:
    """The words for the outputs a reset did not reach."""
    return t("cal.Wiz_reset_failed", channels=", ".join(outcome.failed).upper())


def samples_field(samples: int) -> WholeNumberField:
    """How many readings are averaged."""
    field = make_int_spinbox(min_val=1, max_val=100, value=samples)
    field.setToolTip(t("tip.Cal_wiz_samples", least=STILL_JUDGED_BY))
    return field


def deviation(values: Sequence[float]) -> float:
    """The standard deviation of readings; none of a single one."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1))


class Paragraph(QLabel):
    """A text of several lines that gets the height it needs. A window asks
    a wrapped label for its least size before it knows the width, and gave
    it half of its lines: the advice on the resistor ended in the middle
    of a word."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setWordWrap(True)

    def setText(self, text: str) -> None:
        super().setText(text)
        self._take_the_height()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._take_the_height()

    def _take_the_height(self) -> None:
        self.setMinimumHeight(self.heightForWidth(self.width())
                              if self.text() else 0)


class _Page(QWizardPage):
    """A page that gets the height its texts need. Qt works the size of a
    wizard out when the page changes, and a text that grew a line later —
    the load is too small, the rating holds the point back — was squeezed
    into what there was."""

    def event(self, event: QEvent) -> bool:
        taken = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest:
            self._ask_for_room()
        return taken

    def _ask_for_room(self) -> None:
        wizard, layout = self.wizard(), self.layout()
        if wizard is None or layout is None or not self.isVisible():
            return
        for _ in range(_ROOM_ROUNDS):
            layout.activate()
            short = layout.totalMinimumSize().height() - self.height()
            if short <= 0:
                return
            wizard.setMinimumHeight(wizard.height() + short)


class RestPage(_Page):
    """A page that drives nothing: hands go on the leads there, or the work
    is done. What it says of the outputs is what the tester has confirmed."""

    def __init__(self, at_rest: str = "") -> None:
        super().__init__()
        self._at_rest = at_rest
        self.outputs_note = Paragraph("")
        self.say_of_the_outputs(ResetOutcome())

    def say_of_the_outputs(self, outcome: ResetOutcome) -> None:
        self.outputs_note.setText(self._at_rest if outcome.complete
                                  else not_reset(outcome))
        self.outputs_note.setStyleSheet(STYLE_BOLD if outcome.complete
                                        else STYLE_WARNING_BOLD)


class LeftThePage(Exception):
    """The wizard was closed while one of its pages was measuring."""


class TesterTaken(Exception):
    """The tester was taken from a page that measures: by the emergency stop,
    whose button stands over the wizard."""


class NotAsPut(Exception):
    """An output no longer holds what the page put on it (its name): the
    protection of the tester takes a voltage off by itself."""


class OutputPage(_Page):
    """A page that drives the outputs it measures. They are live while it is
    on the screen: the wizard prepares it whichever way it is entered
    (``initializePage``), and resets them on the pages of another kind.

    A measurement lets events through (``processEvents``): a queued Next or
    Measure would start a second one inside it (``_measuring``), and Cancel
    or Escape closes the wizard and resets the outputs under it. What is
    still running then must command nothing more: the stitch used to put
    129 V back on the leads of a wizard that was closed (``_left``). The
    emergency stop is heard the same way, and is as final (``_write_guard``):
    168 V were back on a load a second after it.
    """

    def __init__(self, client: LM19Serial, cal_interval_ms: int, write_guard: Callable[[], bool]) -> None:
        super().__init__()
        self.client = client
        self.cal_interval_ms = cal_interval_ms
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self._write_guard = write_guard
        self._measuring = False
        self._left = False

    def initializePage(self) -> None:
        self._left = False

    def cleanupPage(self) -> None:
        self._left = True

    def _stop_if_over(self) -> None:
        if self._left:
            raise LeftThePage
        if not self._write_guard():
            raise TesterTaken

    def _why_nothing_is_set(self) -> str:
        """... while the guard is down."""
        return t("msg.Emergency_write_block" if self.client.is_kept_at_rest else "msg.Hw_busy")

    def _wait(self, seconds: float) -> None:
        """Time for an output, or between two readings; Cancel is heard
        meanwhile."""
        pieces = math.ceil(seconds / _HEARING_S)
        for _ in range(pieces):
            time.sleep(seconds / pieces)
            QApplication.processEvents()
            self._stop_if_over()

    def _readings_in(self, seconds: float) -> int:
        """How many readings are taken in so long."""
        return math.ceil(seconds * MS_PER_S
                         / (self.cal_interval_ms or _USUAL_INTERVAL_MS))

    def _gone_of(self, put: Tuple[Tuple[str, int], ...]) -> Optional[str]:
        """The first of the outputs that does not hold any more what was
        *put* on it. (Cancel is not heard until the tester has said: the
        question waits for no reading of the poll.)"""
        with self.client.goes_first():
            return lost(self.client, put)

    def _until_still(self, n: int, read: Callable[[], None],
                     good: Callable[[int], List[int]],
                     put: Tuple[Tuple[str, int], ...]) -> List[int]:
        """``read`` until the last readings stand still, *n* of them at
        least. The places of the ``good`` ones among the last *n*, counted
        from the end (-1 is the last); none if they never came to rest. What
        was *put* on the outputs is looked after meanwhile: nothing reads
        steadier than a dead one."""
        window = max(n, STILL_JUDGED_BY)
        look = self._readings_in(_LOOK_EVERY_S)
        for taken in range(1, window + self._readings_in(_STILL_WITHIN_S) + 1):
            if taken > 1:
                self._wait(self.cal_interval_ms / MS_PER_S)
            read()
            self.progress.setValue(
                self.progress.value() + int(taken <= window))
            QApplication.processEvents()
            self._stop_if_over()
            places = [at - window for at
                      in (good(window) if taken >= window else ())
                      if at >= window - n]
            if places or taken % look == 0:
                gone = self._gone_of(put)
                if gone is not None:
                    raise NotAsPut(gone)
            if places:
                return places
        return []

    def _put_to_rest(self, words: str, why: Optional[Exception] = None) -> str:
        """What stands on the outputs is not what the page put there, or
        nobody can say. They go to rest, and this is what the page says then:
        what happened (*words*), how they stand now, what is in the way, how
        to go on. ("It is off" was said of 290 V, for one digit lost in an
        answer.)"""
        said = [words]
        wizard = self.wizard()
        if wizard is not None:
            outcome = wizard.reset_outputs(silent=isinstance(why, NoAnswer))
            said.append(wizard.at_rest() if outcome.complete
                        else not_reset(outcome))
        if isinstance(why, ProtectionStands):
            said.append(t("cal.Wiz_clear_the_error"))
        said.append(self._how_to_go_on())
        return "\n".join(said)

    def _it_went(self, name: str) -> str:
        """... of an output that does not hold any more what the page put on
        it: its protection took it off, and has left its error, or it was
        changed at the tester."""
        try:
            with self.client.goes_first():
                error = standing_error(self.client)
        except PORT_ERRORS:
            error = 0
        if not error:
            return self._put_to_rest(
                t("cal.Wiz_voltage_gone", channel=name.upper()))
        return self._put_to_rest(
            t("cal.Wiz_voltage_tripped", channel=name.upper(),
              error=names_of_the_error(error)), ProtectionStands(error))

    def _how_to_go_on(self) -> str:
        return t("cal.Wiz_go_back_and_on")

    def _show_progress(self, readings: int) -> None:
        self.progress.setRange(0, readings)
        self.progress.setValue(0)
        self.progress.setVisible(True)

    def _keys_go_to(self) -> QWidget:
        """Who takes the keys while the page measures, and after it."""
        return self

    def _nav_buttons(self) -> List[QWidget]:
        """The buttons of the wizard that leave the page, greyed out while it
        measures (on top of the ``_measuring`` flag: a disabled button
        cannot even queue a click). Not Cancel: whoever wants the voltage
        off must not have to wait for the measurement."""
        wizard = self.wizard()
        if wizard is None:
            return []
        return [wizard.button(which) for which in (
            QWizard.WizardButton.NextButton, QWizard.WizardButton.BackButton,
            QWizard.WizardButton.FinishButton)]

    def _hold_while_measuring(self) -> List[Tuple[QWidget, bool]]:
        """Grey out what must not be touched under a measurement; returns
        what is to be given back to each."""
        # A button greyed out hands the focus to the next widget: "Next" to
        # "Cancel", where a second Enter would close the wizard, "Measure"
        # to the number of readings, where the figure of the meter would be
        # typed.
        self._keys_go_to().setFocus(Qt.FocusReason.TabFocusReason)
        held = [(widget, widget.isEnabled()) for widget in (
            *self._nav_buttons(), *self._not_while_measuring())]
        for widget, _was in held:
            widget.setEnabled(False)
        return held

    def _not_while_measuring(self) -> List[QWidget]:
        """The page's own controls a measurement takes out of use."""
        return []
