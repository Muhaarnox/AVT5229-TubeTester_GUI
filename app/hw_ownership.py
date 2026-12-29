"""Who drives the tester, and who may command it.

``MainWindow._hw_busy_reason`` names the subsystem currently driving the
tester with one of these tokens; start paths pass their own token as
``exclude`` and the disconnect path decides by it what can be stopped.
Whether anything else may command it is asked here too, by the window and by
every tab that writes: an emergency stop holds, a run has the tester, the port
is closed. Kept in a leaf module so they share one vocabulary and one rule.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from PySide6.QtWidgets import QMessageBox, QWidget

from i18n_setup import t

if TYPE_CHECKING:
    from lm19.protocol import LM19Serial

log = logging.getLogger(__name__)

HW_BUSY_SCAN = "scan"
HW_BUSY_PREHEAT = "preheat"
HW_BUSY_RESET = "reset"
HW_BUSY_SRK = "SRK"
HW_BUSY_HEALTH = "health"
HW_BUSY_TOKENS = frozenset({
    HW_BUSY_SCAN, HW_BUSY_PREHEAT, HW_BUSY_RESET, HW_BUSY_SRK, HW_BUSY_HEALTH,
})

# The runs that hold the heater at its level and measure by it.
RUNS_AT_A_HEATER = frozenset({HW_BUSY_SCAN, HW_BUSY_SRK, HW_BUSY_HEALTH})

# Token → i18n key of the user-facing name (dialogs that name the owner)
HW_BUSY_LABEL_KEYS = {
    HW_BUSY_SCAN: "conn.Busy_scan",
    HW_BUSY_PREHEAT: "conn.Busy_preheat",
    HW_BUSY_RESET: "conn.Busy_reset",
    HW_BUSY_SRK: "conn.Busy_srk",
    HW_BUSY_HEALTH: "conn.Busy_health",
}

# Token → i18n key of the button that ends the run (a reset ends by itself)
HW_BUSY_STOP_KEYS = {
    HW_BUSY_SCAN: "action.Stop",
    HW_BUSY_PREHEAT: "heat.Stop",
    HW_BUSY_SRK: "action.Stop",
    HW_BUSY_HEALTH: "health.Stop",
}


# ── who may command it: a refusal is told in a box, under the *title* of what
# was asked for ──

def no_stop_holds(parent: QWidget, title: str, locked: bool) -> bool:
    """Nothing is commanded after an emergency stop (*locked*) until the port
    is opened anew."""
    if locked:
        QMessageBox.warning(parent, title, t("msg.Emergency_write_block"))
    return not locked


def nobody_else_drives(parent: QWidget, title: str, what: str, owner: Optional[str]) -> bool:
    """... nor beside a run: two that write at once spoil each other's
    measurements and protection. *owner* - the token of the one that drives
    the tester now, *what* - what the log says was refused."""
    if owner:
        log.warning("%s — hardware busy: %s", what, owner)
        QMessageBox.warning(parent, title, t("msg.Hw_busy"))
    return not owner


def may_command(parent: QWidget, title: str, what: str, *, locked: bool, owner: Optional[str]) -> bool:
    """Whether a tab may command the tester now. Asked again after a question
    of its own: under one that waits a stop is pressed, or a run begins."""
    return no_stop_holds(parent, title, locked) and nobody_else_drives(parent, title, what, owner)


def port_is_open(parent: Optional[QWidget], client: Optional[LM19Serial]) -> bool:
    if client and client.is_open():
        return True
    QMessageBox.warning(parent, t("msg.COM"), t("msg.Connect_first"))
    return False
