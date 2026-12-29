"""The grid of a sweep, and a reading against the limits of the run."""
from __future__ import annotations

from typing import List

import pytest

from lm19.scan.protection import _exceeds_ig2, _exceeds_pa, _exceeds_pg2
from lm19.scan.settings import _frange


@pytest.mark.parametrize("start, stop, step, grid", [
    (0, 30, 10, [0, 10, 20, 30]),
    (0, 25, 10, [0, 10, 20]),
    (30, 0, 10, [30, 20, 10, 0]),
    (30, 0, -10, [30, 20, 10, 0]),
    (-20, -10, 2, [-20, -18, -16, -14, -12, -10]),
    (0, 1.0, 0.5, [0.0, 0.5, 1.0]),
    (50, 50, 10, [50]),
    (42, 100, 0, [42]),
], ids=["up", "a stop between two steps", "down", "down by a step below zero", "below zero",
        "a step of a fraction", "one point", "no step"])
def test_the_grid_of_a_sweep(start: float, stop: float, step: float,
                             grid: List[float]) -> None:
    assert _frange(start, stop, step) == pytest.approx(grid)


@pytest.mark.parametrize("start, stop", [(0, 30), (-20, -10), (50, 50)])
def test_a_step_that_leads_away_from_the_end_is_refused(start: float, stop: float) -> None:
    with pytest.raises(ValueError, match="step of -10"):
        _frange(start, stop, -10)


@pytest.mark.parametrize("limit, over", [(0.0, False), (2.0, False),
                                         (1.0, False), (0.9, True)],
                         ids=["no limit", "under it", "at it", "past it"])
class TestAReadingAgainstItsLimit:
    """A limit is passed by more than it, not by as much; zero is no limit."""

    def test_the_power_of_the_anode(self, limit: float, over: bool) -> None:
        one_watt = {"ua": 100.0, "ia": 10.0}
        assert _exceeds_pa(one_watt, limit) is over

    def test_the_power_of_the_screen(self, limit: float, over: bool) -> None:
        one_watt = {"ug2": 200.0, "ig2": 5.0}
        assert _exceeds_pg2(one_watt, limit, 200.0) is over

    def test_the_current_of_the_screen(self, limit: float, over: bool) -> None:
        assert _exceeds_ig2({"ig2": 1.0}, limit) is over


def test_a_run_without_a_screen_has_no_power_of_it() -> None:
    """The screen of a triode is set to nothing: what its channel reads is
    no power of a screen."""
    assert _exceeds_pg2({"ug2": 200.0, "ig2": 10.0}, 1.0, 0.0) is False
