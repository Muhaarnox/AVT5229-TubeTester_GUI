"""The plots out of sight are drawn in turn, and the window hears its buttons.

Two scans put on the plots kept the window deaf for five seconds, four for ten:
all six plots were drawn before it heard anything, "Reset all" over 250 V among
the rest.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Set, Tuple

import pyqtgraph as pg
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from app import plot_manager
from app.main_window import MainWindow
from app.plot_manager import PlotTab
from app.plotting.in_turn import DrawingsInTurn
from tests._plots import lines_of
from tests._sim_rig import time_passes, wait_for
from tests._tubes_to_match import scan

pytestmark = pytest.mark.smoke_ui

# ── module local constants ──
A, B, C = "one", "another", "the third"
# Where each plot is drawn.
DRAWN_BY = {
    PlotTab.ON_2D: "_render_2d", PlotTab.TRANSFER: "_render_transfer", PlotTab.CONTOUR: "_render_contour",
    PlotTab.GM_RP: "_render_gm_rp", PlotTab.PA_MAP: "_render_pa_map", PlotTab.CURVES: "_render_curves"}
WAIT_S = 5.0


class _Drawings:
    """Three plots, of which somebody looks at *sight*, and what was done."""

    def __init__(self, sight: Any) -> None:
        self.sight = sight
        self.done: List[str] = []
        self.turn = DrawingsInTurn(lambda: self.sight, lambda: self.done.append("the rest"))

    def ask(self, *names: str) -> None:
        self.turn.draw({name: self._drawing(name) for name in names}, window=None)

    def _drawing(self, name: str) -> Callable[[], None]:
        return lambda: self.done.append(name)


class TestDrawingsInTurn:

    def test_with_nobody_at_the_window_all_are_drawn_at_once(self) -> None:
        plots = _Drawings(None)
        plots.ask(A, B, C)
        assert plots.done == [A, B, C, "the rest"]

    def test_the_one_in_sight_is_drawn_at_once_and_the_others_after_what_has_come(self) -> None:
        plots = _Drawings(B)
        QTimer.singleShot(0, lambda: plots.done.append("a button"))
        plots.ask(A, B, C)
        assert plots.done == [B, "the rest"] and plots.turn.waits(A) and not plots.turn.waits(B)
        wait_for(lambda: not plots.turn.waits(C), WAIT_S)
        assert plots.done == [B, "the rest", "a button", A, "the rest", C, "the rest"]

    def test_one_that_is_turned_to_waits_no_longer(self) -> None:
        plots = _Drawings(A)
        plots.ask(A, B, C)
        plots.turn.look_at(C)
        assert plots.done == [A, "the rest", C, "the rest"]
        plots.turn.look_at(C)
        plots.turn.look_at(None)
        wait_for(lambda: not plots.turn.waits(B), WAIT_S)
        assert plots.done.count(C) == 1

    def test_one_drawn_by_somebody_else_is_not_drawn_again(self) -> None:
        plots = _Drawings(A)
        plots.ask(A, B, C)
        plots.turn.forget(B)
        wait_for(lambda: not plots.turn.waits(C), WAIT_S)
        assert B not in plots.done

    def test_what_waited_before_is_drawn_too_and_once_as_it_was_asked_for_last(self) -> None:
        plots = _Drawings(A)
        plots.ask(A, B)
        plots.turn.draw({B: lambda: plots.done.append("the other B"), C: plots._drawing(C)}, window=None)
        wait_for(lambda: not plots.turn.waits(C), WAIT_S)
        assert plots.done == [A, "the rest", "the rest", "the other B", "the rest", C, "the rest"]

    def test_nor_does_the_one_in_sight_when_it_fails(self) -> None:
        """The others waited for the next drawing, or for their tab."""
        plots = _Drawings(A)

        def fails() -> None:
            raise ValueError("a point without a current")

        with pytest.raises(ValueError):
            plots.turn.draw({A: fails, B: plots._drawing(B)}, window=None)
        wait_for(lambda: not plots.turn.waits(B), WAIT_S)
        assert plots.done == [B, "the rest"]

    def test_one_that_fails_does_not_keep_the_others(self, monkeypatch: pytest.MonkeyPatch) -> None:
        told: List[type] = []
        monkeypatch.setattr("sys.excepthook", lambda kind, *_more: told.append(kind))
        plots = _Drawings(A)

        def fails() -> None:
            raise ValueError("a point without a current")

        plots.turn.draw({A: plots._drawing(A), B: fails, C: plots._drawing(C)}, window=None)
        wait_for(lambda: not plots.turn.waits(C), WAIT_S)
        assert told == [ValueError] and C in plots.done


def _two_scans() -> List[Dict]:
    return [dict(p, series_id=sid, lamp_type="EL84", lamp_id=f"L{sid}")
            for sid in (1, 2) for p in scan((-11.0, -9.0, -7.0, -5.0), strength=0.8 + 0.1 * sid)]


def _show(window: MainWindow) -> None:
    window._on_compare_show_main_plot(_two_scans(), {1: "L1", 2: "L2"}, {}, {1: False, 2: False}, {})


def _on_the_plots(window: MainWindow) -> List[int]:
    """How much is drawn on each: the lines, and the maps with a picture."""
    renderer = window.plot_renderer
    lines = [len(lines_of(renderer, plot).curves) for plot in (
        window.plot, window.transfer_plot, window.curves_plot)]
    return lines + [int(heat_map.frame is not None) for heat_map in renderer.maps.values()]


class TestTheWindow:

    @pytest.fixture
    def drawn(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> List[Any]:
        """The plots as they are drawn, by their tabs, in a window that is on
        the screen."""
        order: List[Any] = []
        for name, method in DRAWN_BY.items():
            was = getattr(plot_manager.PlotManager, method)
            monkeypatch.setattr(plot_manager.PlotManager, method, lambda manager, points, _was=was, _name=name: (
                order.append(_name), _was(manager, points))[1])
        window.show()
        QApplication.processEvents()
        order.clear()
        return order

    def test_the_tabs_stand_in_the_order_of_their_names(self, window: MainWindow) -> None:
        plots = {PlotTab.ON_2D: window.plot, PlotTab.TRANSFER: window.transfer_plot,
                 PlotTab.CONTOUR: window.contour_plot, PlotTab.GM_RP: window.gm_plot,
                 PlotTab.PA_MAP: window.pa_map_plot, PlotTab.CURVES: window.curves_plot}
        assert set(plots) == set(PlotTab)
        for tab, plot in plots.items():
            page = window.plot_tabs.widget(tab)
            assert page is plot or plot in page.findChildren(pg.PlotWidget), tab

    def test_hears_its_buttons_between_the_plots(self, window: MainWindow, drawn: List[Any]) -> None:
        window.reset_all_btn.clicked.disconnect()
        window.reset_all_btn.clicked.connect(lambda: drawn.append("stop"))
        _show(window)
        assert drawn == [PlotTab.ON_2D]
        QTimer.singleShot(0, window.reset_all_btn.click)
        wait_for(lambda: len(drawn) == len(PlotTab) + 1, WAIT_S)
        assert drawn[1] == "stop" and sorted(drawn[2:]) == sorted(PlotTab)[1:]

    def test_ends_with_the_same_on_them(self, window: MainWindow) -> None:
        _show(window)                           # (at once: the window is not on the screen)
        at_once = _on_the_plots(window)
        assert all(at_once)
        window.plot_mgr.clear_all()
        window.show()
        _show(window)
        assert _on_the_plots(window) != at_once
        wait_for(lambda: _on_the_plots(window) == at_once, WAIT_S)

    def test_a_plot_is_there_when_its_tab_is_opened(self, window: MainWindow, drawn: List[Any]) -> None:
        _show(window)
        window.plot_tabs.setCurrentIndex(PlotTab.CURVES)
        assert drawn[-1] == PlotTab.CURVES and lines_of(window.plot_renderer, window.curves_plot).curves
        wait_for(lambda: len(drawn) == len(PlotTab), WAIT_S)
        assert drawn.count(PlotTab.CURVES) == 1

    LINES = (PlotTab.ON_2D, PlotTab.TRANSFER, PlotTab.CURVES)

    @pytest.mark.parametrize("asked, plots", [
        ("render_line_plots", LINES), ("apply_look", LINES), ("render_2d_and_pa", (PlotTab.ON_2D, PlotTab.PA_MAP)),
        ("render_slice_plots", (PlotTab.CONTOUR, PlotTab.GM_RP, PlotTab.PA_MAP, PlotTab.CURVES)),
        ("on_calc_series_changed", tuple(set(PlotTab) - {PlotTab.TRANSFER})), ("render_curves_only", (PlotTab.CURVES,))])
    def test_a_change_of_the_look_or_of_a_list_is_drawn_in_turn(
            self, window: MainWindow, drawn: List[Any], asked: str, plots: Tuple[PlotTab, ...]) -> None:
        """The width of the lines, over four scans, held it for four seconds."""
        _show(window)
        wait_for(lambda: len(drawn) == len(PlotTab), WAIT_S)
        drawn.clear()
        getattr(window.plot_mgr, asked)()
        assert drawn == [PlotTab.ON_2D] * (PlotTab.ON_2D in plots)
        wait_for(lambda: not any(map(window.plot_mgr._in_turn.waits, PlotTab)), WAIT_S)
        assert sorted(drawn) == sorted(plots)

    def test_but_for_the_pictures_of_a_report(self, window: MainWindow, drawn: List[Any]) -> None:
        _show(window)
        for taken in (window.plot_mgr.print_look(), window.plot_mgr.only_series(1)):
            drawn.clear()
            with taken:
                assert drawn == [PlotTab.ON_2D, PlotTab.TRANSFER, PlotTab.CURVES]

    @pytest.mark.parametrize("again, sight, twice", [
        ("render_line_plots", PlotTab.ON_2D, [PlotTab.ON_2D]), ("render_line_plots", PlotTab.GM_RP, []),
        ("render_slice_plots", PlotTab.ON_2D, []), ("render_slice_plots", PlotTab.GM_RP, [PlotTab.GM_RP])])
    def test_one_drawn_anew_meanwhile_waits_no_longer(
            self, window: MainWindow, drawn: List[Any], again: str, sight: PlotTab, twice: List[PlotTab]) -> None:
        """A list over the plots was changed, or the look of the lines."""
        window.plot_tabs.setCurrentIndex(sight)
        _show(window)
        getattr(window.plot_mgr, again)()
        wait_for(lambda: not any(map(window.plot_mgr._in_turn.waits, PlotTab)), WAIT_S)
        assert sorted(drawn) == sorted([*PlotTab, *twice])

    def test_the_slices_of_other_scans_wait_as_well(self, window: MainWindow, drawn: List[Any]) -> None:
        """The Transfer plot stands as it was drawn, and what is ticked now is
        not on it: it was drawn at once for that, before its turn."""
        short = [dict(p, series_id=1, lamp_type="EL84", lamp_id="L1")
                 for p in scan((-9.0, -7.0, -5.0), range(20, 91, 10))]
        window._on_compare_show_main_plot(short, {1: "L1"}, {}, {1: False}, {})
        wait_for(lambda: len(drawn) == len(PlotTab), WAIT_S)
        drawn.clear()
        _show(window)
        assert drawn == [PlotTab.ON_2D]
        wait_for(lambda: len(drawn) == len(PlotTab), WAIT_S)

    def test_a_lamp_unticked_while_they_wait_comes_back_to_each(self, window: MainWindow) -> None:
        """Drawn without it, two plots stayed without it when it was ticked."""
        lines = (window.plot, window.transfer_plot, window.curves_plot)

        def lamps_seen() -> List[Set[int]]:
            """Those with a curve in sight on each of the plots of lines."""
            return [{sid for sid, items in lines_of(window.plot_renderer, plot).by_series.items()
                     if any(item.isVisible() for item in items)} for plot in lines]

        window.show()
        _show(window)
        window.lamp_display_combo.set_checked_values([1])
        window.plot_mgr.on_display_filter_changed()
        assert window.plot_mgr._in_turn.waits(PlotTab.CURVES)
        wait_for(lambda: not any(map(window.plot_mgr._in_turn.waits, PlotTab)), WAIT_S)
        assert lamps_seen() == [{1}] * 3
        window.lamp_display_combo.set_checked_values([1, 2])
        window.plot_mgr.on_display_filter_changed()
        # (one drawn without it since then, for a supply that has settled, say,
        # is drawn with it in its turn)
        wait_for(lambda: lamps_seen() == [{1, 2}] * 3, WAIT_S)

    def test_the_one_that_is_open_comes_first(self, window: MainWindow, drawn: List[Any]) -> None:
        window.plot_tabs.setCurrentIndex(PlotTab.PA_MAP)
        _show(window)
        assert drawn == [PlotTab.PA_MAP]

    def test_nothing_is_drawn_of_what_has_been_cleared(self, window: MainWindow, drawn: List[Any]) -> None:
        _show(window)
        window.plot_mgr.clear_all()
        drawn.clear()
        time_passes(0.3)            # (ten turns of the queue)
        assert drawn == [] and not any(window.plot_mgr._in_turn.waits(name) for name in PlotTab)
        assert not lines_of(window.plot_renderer, window.curves_plot).curves
