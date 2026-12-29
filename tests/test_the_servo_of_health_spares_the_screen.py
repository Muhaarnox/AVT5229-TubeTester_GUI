"""The servo of a Health test opens the grid until the current is that of the
card, and it watches the power of the screen on the way as that of the anode.

It watched the anode alone. A tube with a high screen current was walked into
the trip of its screen, and the test was lost - where without the servo the same
tube is measured to the end.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple

import pytest

from lm19.app_config import AppConfig
from lm19.constants import MW_PER_W, PERCENT
from lm19.health import (
    BIAS_SERVO_OK,
    BIAS_SERVO_UNREACHABLE,
    STEP_BIAS_SERVO,
)
from lm19.scan.exceptions import HealthProtectionError, ProtectionError
from tests._card_tube import CardTube, Connected, every_card, health_test_of

CFG = AppConfig()
# A tube without a power of its screen on its card has nothing to be watched.
PENTODES = [of for of in every_card() if not of.card.is_triode and of.card.pig2_max and of.card.ug1 < -1.0]
# How weak a tube is that the servo has to help, and how close its screen
# stands to its trip at the point of the plan.
WEAK, CLOSE = 0.80, 0.80


class _ThirstyScreen(CardTube):
    """A weak tube whose screen draws more than the card says."""

    def __init__(self, of: Connected) -> None:
        super().__init__(of.card, emission=WEAK)
        self.trips_at_w = of.card.pig2_max * CFG.health_pig2_safety_pct / PERCENT
        on_the_card_w = of.card.ug2 * of.card.ig2 * WEAK / MW_PER_W
        self.more = CLOSE * self.trips_at_w / on_the_card_w

    def currents(self, *, ug2: float, **stands: float) -> Tuple[float, float]:
        ia, ig2 = super().currents(ug2=ug2, **stands)
        return ia, ig2 * self.more


def _tested(of: Connected, *, servo: bool) -> Tuple[Dict, _ThirstyScreen]:
    """What the test came to, and the tube."""
    tube = _ThirstyScreen(of)
    return health_test_of(of, tube, cfg=CFG, servo=servo), tube


@lru_cache(maxsize=None)
def _is_measured_without_it(name: str) -> bool:
    try:
        _tested(next(of for of in PENTODES if of.card.tube_type == name), servo=False)
    except (HealthProtectionError, ProtectionError):
        return False
    return True


@pytest.mark.parametrize("of", PENTODES, ids=str)
def test_a_tube_that_is_measured_without_it_is_measured_with_it(of: Connected) -> None:
    if not _is_measured_without_it(of.card.tube_type):
        pytest.skip("its screen trips in a step of the test itself")
    result, tube = _tested(of, servo=True)
    assert result["health"]["bias_servo"]["status"] in (BIAS_SERVO_OK, BIAS_SERVO_UNREACHABLE)
    by_the_servo = [point for point in result["measurement_points"] if point["step"].startswith(STEP_BIAS_SERVO)]
    assert all(point["ug2"] * point["ig2"] / MW_PER_W < tube.trips_at_w for point in by_the_servo)


def test_most_of_them_are() -> None:
    """(what is skipped above is not the rule)"""
    assert len([of for of in PENTODES if _is_measured_without_it(of.card.tube_type)]) >= len(PENTODES) / 2
