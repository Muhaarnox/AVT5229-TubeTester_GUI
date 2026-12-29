"""What a stop has left of the outputs: the line it is told on."""

from __future__ import annotations

import time
from typing import Callable, Optional, Tuple

from app.connection_manager import READING_ON_ITS_WAY_S
from i18n_setup import t
from lm19.safe_reset import HEATER_OUTPUTS, ResetOutcome, combined, in_reset_order


def _what_the_stop_left(heard: ResetOutcome) -> str:
    """The outputs no reset has reached, else
    whether the heater went off with the rest — it is said off only when
    both of its channels were zeroed (the firmware drives it through
    either)."""
    if heard.failed:
        return t("health.Stopped_not_reset", channels=", ".join(heard.failed))
    if all(name in heard.zeroed for name in HEATER_OUTPUTS):
        return t("health.Stopped_heater_off")
    return t("health.Stopped_keep_heater")


class StopLine:
    """After a stop the line under the progress bar says where the resets
    since then left the outputs, until a test takes it over."""

    def __init__(self, say: Callable[[str], None]) -> None:
        self._say = say
        # None — the line says something else
        self._heard: Optional[ResetOutcome] = None
        # The outputs the stop asked to reset and no reset has
        # answered for yet keep it waiting.
        self._asked: Tuple[str, ...] = ()
        # ... and when (``time.monotonic``) it had its answer
        self._answered_s = 0.0
        # the line says already what there is to say of what was left
        self._is_told = False

    def forget(self) -> None:
        """A test starts: the line no longer says what a stop left, and a
        reset a stop asked for says nothing of this test."""
        self._heard = None
        self._asked = ()
        self._is_told = False

    def wait_for(self, outputs: Tuple[str, ...]) -> None:
        """The outputs are said to be reset once a reset has said so: on a
        port that fails the reset does not reach them, and the line read
        "outputs reset" over a tube at its operating point."""
        if self._heard is not None and self._asked:
            # the reset of the stop before has not answered yet: the line
            # waits for the outputs of both
            self._asked = in_reset_order(self._asked + outputs)
        else:
            self._heard = ResetOutcome()
            self._asked = outputs
        self._say(t("health.Stopped_resetting"))

    def abandoned(self, left: ResetOutcome, *, is_told: bool) -> None:
        """The window disconnected leaving the tester as it stands, with
        these outputs live, as it names them in its top row; the
        first reset that reaches any of it rewrites the line. ``is_told`` - the
        line says so by now, and what to do about it."""
        self._heard = left
        self._asked = ()
        self._is_told = is_told

    def tell(self) -> None:
        """What the stop has left, on a line that has said something else since:
        that the thread of the test had not ended."""
        if self._heard is not None and not self._is_told:
            self._say(t("health.Stopped_resetting") if self._asked else _what_the_stop_left(self._heard))

    def on_reset_outcome(self, outcome: ResetOutcome) -> None:
        """What a reset came to; every outcome is handed here.

        After a stop the line waits until every output the stop asked for
        has been answered — by one reset or by several — and then says what
        they did. A later reset only takes off the line what it reached:
        an output the line names as not reset, the heater it turned off.
        Its failures are not the stop's: the top row of the window names
        them."""
        if self._heard is None:
            return
        if self._asked:
            self._heard = combined(self._heard, outcome)
            if not set(self._asked) <= set(self._heard.zeroed) | set(self._heard.failed):
                return
            self._asked = ()
        else:
            later = combined(self._heard, ResetOutcome(zeroed=outcome.zeroed))
            if later == self._heard:
                return
            self._heard = later
        self._answered_s = time.monotonic()
        self._say(_what_the_stop_left(self._heard))

    def on_heater_seen_off(self) -> None:
        """The readings say the heater is off, whoever did it (the tester
        was restarted): the line after a stop does not go on calling it on.
        An output the line names as not reset stays named, as in the top
        row of the window, until a reset reaches it."""
        if self._heard is None or self._asked or self._heard.failed:
            return
        self.on_reset_outcome(ResetOutcome(zeroed=HEATER_OUTPUTS))

    def on_voltages_seen(self) -> None:
        """The readings say that a voltage stands on the tube: "all outputs
        reset" is of a stop long over, whoever put it on since."""
        if (self._heard is None or self._asked or self._heard.failed
                or time.monotonic() - self._answered_s < READING_ON_ITS_WAY_S):
            return
        self.forget()
        self._say("")

    def on_heater_seen_on(self) -> None:
        """... and so is "heater off", once somebody heats the tube again."""
        if self._heard is not None and set(HEATER_OUTPUTS) <= set(self._heard.zeroed):
            self.on_voltages_seen()
