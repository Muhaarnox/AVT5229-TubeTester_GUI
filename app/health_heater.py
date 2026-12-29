"""Whether a Health test may begin on the heater as it stands: what is read of
it, and what is asked of the user where that does not say."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Optional, Tuple

from PySide6.QtWidgets import QMessageBox

from app.lamp_panel import (
    check_heater_level,
    heater_is_on,
    heater_is_told,
    heater_of_another_tube,
    heater_of_another_tube_text,
    nothing_flows_text,
    unfinished_warm_up_text,
)
from i18n_setup import t
from lm19.constants import PERCENT

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

    from app.app_context import AppContext
    from lm19.config import LampConfig
    from lm19.protocol import LM19Serial

log = logging.getLogger(__name__)


class HeaterAnswer(Enum):
    """What is done of a test over its heater."""
    MEASURE = auto()
    MEASURE_UNWARMED = auto()    # at the word of the user, and its record says so
    HEAT = auto()                # the test waits for a preheat
    GIVE_UP = auto()


@dataclass(frozen=True)
class HeaterStands:
    """The heater against the tube to be tested."""
    now: float                              # V or A, of the channel of the tube
    required: float
    unit: str
    left_on: Optional[Tuple[float, float]]  # Uh and Ih not of this tube
    nothing_flows: str                      # what is asked of a voltage nothing draws from; "" - no such thing
    is_told: bool                           # the tester was told at least what is required


def read_the_heater(ctx: AppContext, client: LM19Serial, lamp: LampConfig) -> HeaterStands:
    """Raises ``PORT_ERRORS`` of a tester that does not answer."""
    calibration = ctx.get_calibration()
    now, required, unit = check_heater_level(
        client, lamp, float(ctx.get_app_config().health_preheat_required_ratio), calibration=calibration)
    return HeaterStands(
        now=now, required=required, unit=unit,
        left_on=heater_of_another_tube(client, lamp, calibration),
        nothing_flows=nothing_flows_text(client, calibration),
        is_told=heater_is_told(client, lamp.uh > 0, required, calibration),
    )


def _yes(parent: QWidget, question: str) -> bool:
    return QMessageBox.question(parent, t("msg.Preheat"), question,
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes


def answer_of_the_heater(parent: QWidget, ctx: AppContext, client: LM19Serial, lamp: LampConfig,
                         stands: HeaterStands, *, auto_preheat: bool, preheated: bool,
                         emission: bool = False) -> HeaterAnswer:
    """Whether it is the heater of the tube, and hot enough to start a test.

    *auto_preheat* — the tube is heated without a question; *preheated* — a
    preheat has just run for this test: another is not started without asking;
    *emission* — the test has its emission step, which drives the heater.
    Raises ``PORT_ERRORS``: the question of a tube not warm yet says how the
    heater stands by then."""
    auto_preheat = auto_preheat and not preheated
    if stands.nothing_flows:
        log.warning("Health: a voltage stands on the heater, and it draws nothing")
        question = stands.nothing_flows + (" " + t("health.Heated_elsewhere_no_emission") if emission else "")
        return HeaterAnswer.MEASURE if _yes(parent, question) else HeaterAnswer.GIVE_UP
    if stands.left_on is not None:
        log.warning("Health: the heater stands at Uh %.2f V, Ih %.3f A, which is "
                    "not that of %s — it is heated anew", *stands.left_on, lamp.tube_type)
        heat = auto_preheat or _yes(parent, heater_of_another_tube_text(lamp, stands.left_on)
                                    + "\n\n" + t("health.Heat_anew"))
        return HeaterAnswer.HEAT if heat else HeaterAnswer.GIVE_UP
    now, required, unit = stands.now, stands.required, stands.unit
    if not heater_is_on(now, by_voltage=lamp.uh > 0):
        heat = auto_preheat or _yes(parent, t("health.Heater_off_start_preheat", now=f"{now:.2f}", unit=unit))
        return HeaterAnswer.HEAT if heat else HeaterAnswer.GIVE_UP
    # hot enough by its level, it is not warm before it has stood there
    unfinished = ctx.warm_up_is_unfinished(lamp) and not preheated
    if stands.is_told and not unfinished:
        # (on its way back up from the emission step of the test before:
        # the test waits for it, and nobody has to warm the tube anew)
        return HeaterAnswer.MEASURE
    # a heater set low by hand no preheat brings up
    helps = ctx.get_preheat_target(lamp) >= required
    if auto_preheat and helps and (now < required or unfinished):
        return HeaterAnswer.HEAT
    if now < required:
        nominal = lamp.uh if lamp.uh > 0 else lamp.ih
        low = t("health.Heater_low_confirm", now=f"{now:.2f}", required=f"{required:.2f}", unit=unit,
                pct=f"{int(now / nominal * PERCENT) if nominal > 0 else 0}")
        if emission:
            low += "\n\n" + t("health.Heater_low_emission", whole=f"{nominal:g}", unit=unit)
        return HeaterAnswer.MEASURE if _yes(parent, low) else HeaterAnswer.GIVE_UP
    if unfinished:
        anyway = _yes(parent, unfinished_warm_up_text(client, lamp, ctx.get_calibration())
                      + "\n\n" + t("msg.Measure_on_it_anyway"))
        return HeaterAnswer.MEASURE_UNWARMED if anyway else HeaterAnswer.GIVE_UP
    return HeaterAnswer.MEASURE
