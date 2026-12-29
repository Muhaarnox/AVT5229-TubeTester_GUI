"""A list of the series that stood on the scan stands on it again.

A new scan takes the points of the last one off the plots, and until it has
some of its own a measurement shown beside it takes the place in the list. The
place is given back with the first curve, once, and only if the user has chosen
nothing meanwhile.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

from app.main_window import MainWindow
from app.series_choice import SCAN_SERIES, StandsOnTheScan
from lm19.scan.events import SCAN_EVENT_CURVE_DONE

BESIDE, ANOTHER = 3, 4


def _walk(steps: List[Tuple[Optional[int], Tuple[int, ...]]]) -> List[Optional[int]]:
    """Where the list stands after each filling: what stood in it - ``None``:
    what the last filling left - and what it is filled with."""
    choice, stands, seen = StandsOnTheScan(), SCAN_SERIES, []
    for stood_on, listed in steps:
        at = stands if stood_on is None else stood_on
        stands = choice.series_of(at, listed)
        if stands not in listed:        # (the list then stands on its first)
            stands = listed[0] if listed else None
        seen.append(stands)
    return seen


def test_it_goes_back_with_the_first_curve() -> None:
    both, alone = (SCAN_SERIES, BESIDE), (BESIDE,)
    assert _walk([(None, both), (None, alone), (None, alone), (None, both), (None, both)]) == [
        SCAN_SERIES, BESIDE, BESIDE, SCAN_SERIES, SCAN_SERIES]


def test_a_list_that_stood_elsewhere_stays() -> None:
    both, alone = (SCAN_SERIES, BESIDE), (BESIDE,)
    assert _walk([(BESIDE, both), (None, alone), (None, both)]) == [BESIDE, BESIDE, BESIDE]


@pytest.mark.parametrize("said", [True, False])
def test_a_choice_of_the_user_meanwhile_stands(said: bool) -> None:
    choice = StandsOnTheScan()
    choice.series_of(SCAN_SERIES, (BESIDE,))
    if said:
        choice.chosen()
    assert choice.series_of(BESIDE, (SCAN_SERIES, BESIDE)) == (BESIDE if said else SCAN_SERIES)


def test_it_goes_back_once() -> None:
    """The list is filled at every curve: the user who left the scan since is
    not taken back to it."""
    choice = StandsOnTheScan()
    choice.series_of(SCAN_SERIES, (BESIDE,))
    assert choice.series_of(BESIDE, (SCAN_SERIES, BESIDE)) == SCAN_SERIES
    assert choice.series_of(BESIDE, (SCAN_SERIES, BESIDE)) == BESIDE


def test_an_empty_plot_takes_no_place() -> None:
    choice = StandsOnTheScan()
    choice.series_of(SCAN_SERIES, (BESIDE,))
    choice.series_of(None, ())
    assert choice.series_of(BESIDE, (SCAN_SERIES, BESIDE)) == BESIDE


# ── the stage of the amplifier, during a scan ─────────────────────────

def _curve(level: float, series: int = SCAN_SERIES) -> List[Dict]:
    return [{"ua": ua, "ug1": level, "ug2": 0.0, "ia": max(0.0, 2.0 * (level + ua / 20.0)), "series_id": series}
            for ua in (50.0, 100.0, 150.0, 200.0, 250.0)]


def _measured_at(level: float, window: MainWindow) -> None:
    """A curve of the scan under way comes in, point by point."""
    for point in _curve(level):
        window._on_point(point)
    window._on_point({"event": SCAN_EVENT_CURVE_DONE, "ug1": level, "ug2": 0.0})


@pytest.fixture
def under_way(window: MainWindow) -> MainWindow:
    """A new scan has been started over the last one, with two measurements
    beside it: the stage stood on the scan, and stands on one of them now."""
    plots, beside = window.plot_mgr, [
        point for series in (BESIDE, ANOTHER) for level in (-6.0, -4.0, -2.0) for point in _curve(level, series)]
    window.conn_mgr.update_io_stats = MagicMock()
    plots.series_labels.update({BESIDE: "one tube", ANOTHER: "another tube"})
    for points in (beside + [point for level in (-6.0, -4.0, -2.0) for point in _curve(level)], beside):
        plots.points = list(points)
        plots.refresh_lamp_combos()
        plots.invalidate_cache()
        plots.render_all()
        if len(points) > len(beside):
            panel = window.amp_control_panel
            panel.source_combo.setCurrentIndex(panel.source_combo.findData(SCAN_SERIES))
    assert window.amp_control_panel.selected_series_id() == BESIDE
    window.scan_in_progress = True
    return window


class TestTheStageDuringAScan:

    def test_is_of_the_scan_from_its_first_curve(self, under_way: MainWindow) -> None:
        """It was so at the end of the scan alone: for half a minute the stage
        was computed on the other tube, by the limits of the new one."""
        for point in _curve(-6.0):
            under_way._on_point(point)
        assert under_way.amp_control_panel.selected_series_id() == BESIDE
        _measured_at(-4.0, under_way)
        assert under_way.amp_control_panel.selected_series_id() == SCAN_SERIES
        assert under_way.amplifier.result.params.series_id == SCAN_SERIES

    def test_is_not_computed_anew_at_every_curve_after_it(
            self, under_way: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        analysed: List[object] = []
        real = under_way.amp_engine.analyze
        monkeypatch.setattr(under_way.amp_engine, "analyze", lambda params: analysed.append(params) or real(params))
        for level in (-6.0, -4.0, -2.0):
            _measured_at(level, under_way)
        assert len(analysed) == 1 and analysed[0].series_id == SCAN_SERIES

    def test_stays_where_the_user_has_put_it(self, under_way: MainWindow) -> None:
        panel = under_way.amp_control_panel
        panel.source_combo.setCurrentIndex(panel.source_combo.findData(ANOTHER))
        _measured_at(-6.0, under_way)
        assert panel.selected_series_id() == ANOTHER


class TestTheMapsDuringAScan:

    @pytest.mark.parametrize("chosen, then", [(None, SCAN_SERIES), (ANOTHER, ANOTHER)])
    def test_are_of_the_scan_again_unless_the_user_has_chosen(
            self, under_way: MainWindow, chosen: Optional[int], then: int) -> None:
        calc = under_way.lamp_calc_combo
        assert calc.currentData() == BESIDE
        if chosen is not None:
            calc.setCurrentIndex(calc.findData(chosen))
        _measured_at(-6.0, under_way)
        assert calc.currentData() == then
