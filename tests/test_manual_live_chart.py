"""The chart of the Manual tab begins when its first reading comes."""
from __future__ import annotations

from typing import Any, Dict

import pytest

from app.main_window import MainWindow

READING: Dict[str, Any] = {"ua": 250, "ug1": 730, "ug2": 250, "uh": 63, "ih": 76, "ia": 4800, "ia_range": 1,
                           "ig2": 550, "an": 1, "er": 0}


def test_its_axis_counts_from_the_first_reading(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [5000.0]
    monkeypatch.setattr("app.manual_chart.time.monotonic", lambda: clock[0])
    for _ in range(3):
        window.manual_tab.update_live_params(READING)
        clock[0] += 0.5
    seconds, current = window.manual_tab.chart.ia.curve.getData()
    assert list(seconds) == pytest.approx([0.0, 0.5, 1.0])
    assert list(current) == pytest.approx([48.0] * 3, abs=0.1)


@pytest.mark.parametrize("current, axis", [("ia", "left"), ("ig2", "right")])
def test_a_hidden_line_stays_hidden_whatever_is_set_of_it(window: MainWindow, current: str, axis: str) -> None:
    """Another width brought its axis back, over no curve."""
    chart = window.manual_tab.chart
    line, its_axis = getattr(chart, current), chart.plot.getAxis(axis)
    assert its_axis.isVisible()
    line.visible_cb.setChecked(False)
    line.width_spin.setValue(line.width_spin.value() + 1)
    assert not its_axis.isVisible() and not line.curve.isVisible()
    line.visible_cb.setChecked(True)
    assert its_axis.isVisible() and line.curve.isVisible()
