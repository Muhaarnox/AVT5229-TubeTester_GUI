"""A test may not open a real serial port.

A tester under high voltage, or another instrument of the bench, may stand
behind any port of this machine; a test that presses "Connect" on whatever
the port list happens to offer would drive it. Every test talks to the
simulated port or to a fake: in a test process, opening a port through
pyserial is refused.

The refusal alone is not enough. The program catches port errors where it
opens a port and shows them in a dialog, and the dialogs of the tests are
stubs, so a refused open could pass unnoticed. Every attempt is therefore
also recorded, and the test configuration fails the test that made one
(``raise_if_asked``, called after every test).
"""

from __future__ import annotations

from typing import Any, List, Optional

import serial

REFUSAL = ("a test may not open a real serial port ({port!r}): a tester under "
           "high voltage may stand behind it; use the simulated port or a fake")

#: the ports the tests asked for since the last check
attempts: List[Optional[str]] = []


class RealPortRefused(RuntimeError):
    """A test asked pyserial to open a real port."""


def _refuse(self: Any, *args: Any, **kwargs: Any) -> None:
    port = getattr(self, "port", None)
    attempts.append(port)
    raise RealPortRefused(REFUSAL.format(port=port))


def install() -> None:
    """Refuse every open of a real port in this process."""
    serial.Serial.open = _refuse  # type: ignore[method-assign]


def installed() -> bool:
    """Whether opening a port is refused in this process."""
    return serial.Serial.open is _refuse


def raise_if_asked() -> None:
    """Fail when a port was asked for since the last check; forget it."""
    asked = list(attempts)
    attempts.clear()
    if asked:
        raise AssertionError(
            f"the test tried to open a real serial port {asked}: "
            + REFUSAL.format(port=asked[0]))
