""""Reset plan" sets the catalogue point of the connection the plan is set
to.

In the triode connection the button put the pentode point and the
pentode radio button back: the catalogue point of the connection (EL84:
Ug1 −9.2 V) had to be typed by hand, while the plan itself warned that
the reference stands at it. Now a tied plan is reset to the point the
card gives for that connection, with the screen on the anode; a card
that gives no such point leaves the point of the tube. Choosing another
tube still starts it as a pentode.
"""
from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from app.health_tab import HealthTab
from i18n_setup import t
from tests._health_rig import TIED, health_lamp, tab_of_the_card

# a point of the connection apart from the pentode point in every voltage
TIED_APART = dataclasses.replace(TIED, ua=230.0)
SET_OFF_V = 20.0


@pytest.fixture
def carded(qapp: QApplication) -> Any:
    built = tab_of_the_card(health_lamp(tied=TIED_APART))
    yield built
    built.close()


@pytest.fixture
def bare(qapp: QApplication) -> Any:
    built = tab_of_the_card(health_lamp())
    yield built
    built.close()


def _plan_point(tab: HealthTab) -> tuple:
    return (tab.plan.ua_target.value(), tab.plan.ug1_target.value(),
            tab.plan.ug2_target.value())


def _move_away(tab: HealthTab) -> None:
    """A plan somebody changed: another point, the screen set off."""
    tab.plan.ua_target.setValue(180.0)
    tab.plan.ug1_target.setValue(-4.0)
    tab.plan.ug2_target.setValue(160.0)


class TestResetInTheTriodeConnection:

    def test_the_point_of_the_connection(self, carded: HealthTab) -> None:
        carded.plan.ug2_track_radio.setChecked(True)
        carded.plan.ug2_offset.setValue(SET_OFF_V)
        _move_away(carded)
        carded.plan.reset_btn.click()
        assert _plan_point(carded) == pytest.approx(
            (TIED_APART.ua, TIED_APART.ug1, TIED_APART.ua))
        assert carded.plan.ug2_track_radio.isChecked()
        assert carded.plan.ug2_offset.value() == 0.0

    def test_the_plan_stands_at_its_reference_then(
            self, carded: HealthTab) -> None:
        carded.plan.ug2_track_radio.setChecked(True)
        _move_away(carded)
        carded.plan.reset_btn.click()
        assert t("health.Plan_warn_off_reference", point="")[:20] not in (
            carded.plan.validation_label.text())

    def test_a_card_without_the_point_leaves_the_point_of_the_tube(
            self, bare: HealthTab) -> None:
        lamp = bare.ctx.get_lamps()[0]
        bare.plan.ug2_track_radio.setChecked(True)
        _move_away(bare)
        bare.plan.reset_btn.click()
        assert _plan_point(bare)[:2] == pytest.approx((lamp.ua, lamp.ug1))
        assert bare.plan.ug2_track_radio.isChecked()


class TestResetAsAPentode:

    def test_the_pentode_point(self, carded: HealthTab) -> None:
        lamp = carded.ctx.get_lamps()[0]
        carded.plan.ug2_independent_radio.setChecked(True)
        _move_away(carded)
        carded.plan.reset_btn.click()
        assert _plan_point(carded) == pytest.approx(
            (lamp.ua, lamp.ug1, lamp.ug2))
        assert carded.plan.ug2_independent_radio.isChecked()

    def test_choosing_the_tube_starts_it_as_a_pentode(
            self, carded: HealthTab) -> None:
        lamp = carded.ctx.get_lamps()[0]
        carded.plan.ug2_track_radio.setChecked(True)
        carded._on_tube_changed(lamp.tube_type)
        assert carded.plan.ug2_independent_radio.isChecked()
        assert _plan_point(carded) == pytest.approx(
            (lamp.ua, lamp.ug1, lamp.ug2))
