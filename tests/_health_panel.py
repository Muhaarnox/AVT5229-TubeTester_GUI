"""The parts of the Health tab for tests that build no tab. What they know is
the settings as shipped, and no cards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

from lm19.app_config import AppConfig

if TYPE_CHECKING:
    from app.health_plan import PlanBox
    from app.health_result import ResultBox

_CTX = SimpleNamespace(get_app_config=AppConfig, get_lamps=lambda: [])


def result_panel() -> ResultBox:
    """(... and no other test.)"""
    from app.health_result import ResultBox

    return ResultBox(_CTX, lambda: [])


def plan_box() -> PlanBox:
    from app.health_plan import PlanBox

    return PlanBox(_CTX)
