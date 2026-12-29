"""What the window asks to clear off the plots, and what stays on the empty ones.

Two tubes of one type stood in the question as two equal lines; with everything
removed the limits went off the plot and the scale of the screen voltages beside
"Transfer" and "Curves" stayed; and a scan cleared half way went back to 0 %.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

import pyqtgraph as pg
import pytest
from PySide6.QtWidgets import QCheckBox, QDialog, QMessageBox, QPushButton

from app.clear_dialog import ClearSeriesDialog
from app.main_window import MainWindow
from app.plot_series import SeriesOnThePlots
from i18n_setup import available_locales, locale_override, t
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import start_a_scan
from tests._sim_rig import wait_for

pytestmark = [pytest.mark.smoke_ui, pytest.mark.timeout(40)]


def _curves(sid: int, lamp_id: str) -> List[Dict]:
    """An EL84 at two screen voltages."""
    return [{"ua": ua, "ug1": ug1, "ug2": ug2, "ig2": 3.0, "ia": 0.1 * ua + ug2 / 10.0 + 3.0 * ug1,
             "series_id": sid, "lamp_type": "EL84", "lamp_id": lamp_id}
            for ug2 in (200.0, 250.0) for ug1 in (-7.0, -5.0) for ua in (100.0, 150.0, 200.0, 250.0)]


@pytest.fixture
def two_of_a_type(window: MainWindow) -> MainWindow:
    """Two tubes shown from Compare, measured under one name."""
    window._on_compare_show_main_plot(
        _curves(1, "L1") + _curves(2, "L2"), {1: "SOVTEK 1-11", 2: "SOVTEK 1-11"}, {}, {1: False, 2: False})
    return window


def _press_clear(window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                 answer: Callable[[ClearSeriesDialog], None]) -> List[str]:
    """The button of the plots; the lines of the dialog it opens."""
    lines: List[str] = []

    def shown(dialog: ClearSeriesDialog) -> int:
        lines.extend(box.text() for box in dialog.findChildren(QCheckBox))
        answer(dialog)
        return dialog.result()

    monkeypatch.setattr(ClearSeriesDialog, "exec", shown)
    window.clear_plot_btn.click()
    return lines


def _button(dialog: QDialog, text: str) -> QPushButton:
    button, = [one for one in dialog.findChildren(QPushButton) if one.text() == text]
    return button


class TestTheQuestion:

    def test_two_tubes_of_one_type_are_two_lines(
            self, two_of_a_type: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        window = two_of_a_type

        def the_second(dialog: ClearSeriesDialog) -> None:
            dialog.findChildren(QCheckBox)[1].click()
            _button(dialog, t("clear_dlg.Remove_selected")).click()

        lines = _press_clear(window, monkeypatch, the_second)
        assert ["L1" in line for line in lines] == [True, False]
        assert ["L2" in line for line in lines] == [False, True]
        # (what the lists of the plots call them)
        listed = [window.lamp_calc_combo.itemText(row) for row in range(window.lamp_calc_combo.count())]
        assert listed == [line.partition("  (")[0] for line in lines[:1]]
        assert {point["lamp_id"] for point in window.plot_mgr.points} == {"L1"}

    @pytest.mark.parametrize("locale", sorted(available_locales()))
    def test_a_scan_without_a_name_is_called_so_in_every_language(self, window: MainWindow, locale: str) -> None:
        plots = window.plot_mgr
        plots.points = _curves(0, "")
        with locale_override(locale):
            plots.refresh_lamp_combos()
            assert plots.series_list() == {0: t("plot.Current_scan")}
            assert window.lamp_calc_combo.itemText(0) == t("plot.Current_scan")
            # ... and beside the pointer
            plots.render_all()
            assert {curve.label for curve in plots.renderer.on_2d.curves} == {t("plot.Current_scan")}


def _scales(window: MainWindow) -> List[Any]:
    """The scales of the screen voltage that are seen."""
    bars = [shown.scale for shown in window.plot_mgr.renderer.lines()]
    return [bar for bar in bars if bar is not None and bar.isVisible()]


def test_with_everything_removed_the_limits_stay_and_no_scale(
        two_of_a_type: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window = two_of_a_type
    window.pa_max_cb.setChecked(True)
    window.ug2_mode_color.setChecked(True)
    window.plot_mgr.clear_series([2])           # one tube is coloured by its screen
    window.plot_mgr.render_all()
    before = _scales(window)
    assert len(before) >= 2, "Transfer and Curves have a scale of their own"
    _press_clear(window, monkeypatch, lambda dialog: _button(dialog, t("clear_dlg.Remove_all")).click())
    assert window.plot_mgr.points == [] and _scales(window) == []
    drawn = [item for item in window.plot.getPlotItem().listDataItems()
             if isinstance(item, pg.PlotDataItem) and item.xData is not None and len(item.xData)]
    assert drawn, "the limit of the anode power is on the empty plot"


def test_a_scan_cleared_half_way_does_not_begin_again(
        window: MainWindow, tester: SimulatorSession, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *_args: None))
    start_a_scan(window, points=8)
    stood = window.scan_progress_bar.value()
    window.plot_mgr.clear_all()
    taken = len(window.scan_ctrl.points_of_the_run)
    wait_for(lambda: len(window.scan_ctrl.points_of_the_run) > taken, 8.0)
    assert window.scan_progress_bar.value() >= stood > 0
    window.stop_btn.click()
    wait_for(lambda: window._hw_busy_reason() is None, 20.0)


class TestWhatIsKnownOfASeriesGoesWithIt:
    """Whatever the plots keep by the number of a series: a new thing of the
    kind is held from its first line, for the list is that of the class."""

    KEPT = tuple(name for name, value in vars(SeriesOnThePlots(lambda: False)).items()
                 if isinstance(value, dict))

    def _two(self) -> SeriesOnThePlots:
        series = SeriesOnThePlots(lambda: False)
        series.points = _curves(1, "L1") + _curves(2, "L2")
        for name in self.KEPT:
            getattr(series, name).update({1: object(), 2: object()})
        return series

    def test_when_it_is_taken_off(self) -> None:
        series = self._two()
        series.drop([1])
        assert {p["series_id"] for p in series.points} == {2}
        assert self.KEPT
        assert {name: set(getattr(series, name)) for name in self.KEPT} == dict.fromkeys(self.KEPT, {2})

    def test_when_everything_is(self) -> None:
        series = self._two()
        series.clear()
        assert series.points == [] and not any(getattr(series, name) for name in self.KEPT)
