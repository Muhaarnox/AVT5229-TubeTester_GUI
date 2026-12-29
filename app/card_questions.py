"""What is asked before a run that goes past the card of its tube: a voltage above
the one it allows, a pentode without its own anode, a card that gives no limit to
stop at. The answer is the user's: a card may be wrong, and a tube may be
somebody's to spend."""
from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtWidgets import QMessageBox, QWidget

from i18n_setup import t
from lm19.config import LampConfig

log = logging.getLogger(__name__)


def _goes_on(parent: QWidget, title: str, text: str) -> bool:
    return QMessageBox.question(
        parent, title, text, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes


def may_run_by_its_card(parent: QWidget, lamp: Optional[LampConfig], top_v: float, anode: int) -> bool:
    """Whether a run of *lamp* may begin that takes *anode* of the tester to
    *top_v*, as far as its card has a say."""
    return (may_run_without_a_limit(parent, lamp) and may_go_above_the_card(parent, lamp, top_v)
            and may_leave_its_anode(parent, lamp, anode))


def may_run_without_a_limit(parent: QWidget, lamp: Optional[LampConfig]) -> bool:
    """Whether a run may begin of a tube whose card does not say what its
    anode or its screen bears. Of a field with a slip in its name the sign of
    the warnings told, and the run was held to the 12.5 W the program has for
    a tube without a card: 6N3P, of 1.5 W, went to 8.4."""
    if lamp is None or not lamp.limits_missing:
        return True
    missing = ", ".join(lamp.limits_missing)
    if not _goes_on(parent, t("msg.No_limit_title"), t(
            "msg.No_limit_in_the_card", tube=lamp.tube_type, limits=missing, menu=t("menu.Reload_lamp_config"))):
        return False
    log.warning("The card of %s gives no %s: started at the user's word", lamp.tube_type, missing)
    return True


def may_go_above_the_card(parent: QWidget, lamp: Optional[LampConfig], top_v: float) -> bool:
    """Whether a run may begin that takes the anode to *top_v*. The fields go to
    what the instrument gives, 300 V for a tube of 130 too, and nothing in a
    run holds a voltage: its protections watch powers and currents."""
    if lamp is None or not lamp.ua_max_limit or top_v <= lamp.ua_max_limit:
        return True
    if not _goes_on(parent, t("msg.Above_the_card_title"), t(
            "msg.Ua_above_the_card", tube=lamp.tube_type, top=f"{top_v:g}",
            limit=f"{lamp.ua_max_limit:g}")):
        return False
    log.warning("The anode of %s goes to %g V, its card allows %g V: started at the user's word",
                lamp.tube_type, top_v, lamp.ua_max_limit)
    return True


def may_leave_its_anode(parent: QWidget, lamp: Optional[LampConfig], anode: int) -> bool:
    """Whether a run may begin on *anode* of the tester. A pentode on that of
    the other system has none beside its screen: the screen takes the whole
    cathode current, and the curves come out complete, of 0 mA each."""
    if lamp is None or lamp.only_anode in (None, anode):
        return True
    if not _goes_on(parent, t("msg.Other_anode_title"), t(
            "msg.Run_not_on_its_anode", tube=lamp.tube_type, own=lamp.only_anode, chosen=anode)):
        return False
    log.warning("%s has its anode on %s and is measured on %s, at the user's word",
                lamp.tube_type, lamp.only_anode, anode)
    return True
