"""Why the tester does not do what it is asked, in the words of the user: its
own protection has tripped, it is being switched off just now, or its answer
has not come."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox, QWidget

from i18n_setup import t
from lm19.protocol import BadReply, KeptAtRest, PortClosed, WireTaken, decode_err
from lm19.safe_reset import NoAnswer, NotTaken, ProtectionStands
from lm19.scan.exceptions import LinkSilentError


def why_nothing_is_read(exc: Exception) -> str:
    """What an exchange with the tester ended with: in words where the program
    knows it, in its own where it does not - those of the port, or of a mistake
    of the program: told as an answer that came spoiled, it sent the user to
    look at the cable. ("Invalid snapshot: ''", it said in every language.) A
    reset goes before every reading: asked for right after a stop, one is given
    up for the outputs."""
    if isinstance(exc, WireTaken):
        return t("msg.Tester_switches_off")
    if isinstance(exc, KeptAtRest):
        return t("conn.Emergency_stop")
    if isinstance(exc, ProtectionStands):
        return t("cal.Wiz_protection_stands", error=names_of_the_error(exc.error))
    if isinstance(exc, NotTaken):
        return t("cal.Wiz_not_taken")
    if isinstance(exc, (NoAnswer, LinkSilentError)) or (isinstance(exc, BadReply) and exc.silent):
        return t("cal.Wiz_no_answer")
    if isinstance(exc, PortClosed):
        return t("conn.Port_is_closed")
    if isinstance(exc, BadReply):
        return t("cal.Wiz_bad_answer")
    return str(exc)


def names_of_the_error(error: int) -> str:
    """What the error register of the tester holds, in words."""
    return ", ".join(t(key) for _short, key in decode_err(error))


def why_nothing_is_put_on(error: int) -> str:
    """What stands in the way of a voltage, and what to do about it."""
    return "\n".join((t("cal.Trip_stands", error=names_of_the_error(error)),
                      t("cal.Wiz_clear_the_error")))


def say_of_a_trip(parent: QWidget, error: int) -> None:
    """... in a dialog, to whoever pressed a button for that voltage."""
    QMessageBox.warning(parent, t("msg.Scan_trip_title"),
                        why_nothing_is_put_on(error))
