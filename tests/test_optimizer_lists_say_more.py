"""The list of candidates and the Pareto plot say what their points are.

The list offered its first row (the least distortion) whatever the
target of the run was, called the load "Ra" for a pair and a follower,
showed neither the dissipation nor the class of a point and named
methods by their codes. The Pareto plot was scaled by the points that
failed the constraints and did not show the THD limit its front was cut
by. The errors of a run advised to widen ranges that are not there.
"""

from __future__ import annotations

from typing import Dict, List
from unittest.mock import MagicMock

import pyqtgraph as pg
import pytest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog

import app.optimize_worker as optimize_worker
import app.optimizer_top_n_dialog as top_n_module
from app.amplifier_report import method_label
from app.amplifier_tab import AmplifierTab
from app.main_window import MainWindow
from app.optimizer_top_n_dialog import OptimizerTopNDialog
from i18n_setup import t
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    HD_METHOD_DFT,
)
from lm19.label_formats import NO_VALUE
from lm19.optimizer import (
    OPT_ERR_NO_VALID_POINTS,
    OptimizerResult,
    OptPoint,
)
from tests._idle_workers import idle

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
LOAD_COLUMN = 4
PA_COLUMN = 12
SCREEN_COLUMN, CLASS_COLUMN = 13, 14
STAR = chr(0x2605)
THD_CAP_PCT = 5.0


def _point(thd: float, pout_w: float, *, pa_w: float = 9.4,
           amp_class: str = "AB", valid: bool = True) -> OptPoint:
    return OptPoint(ub=300.0, ug2=250.0, ug1=-9.0, ra=8.0, thd=thd, hd2=thd,
                    hd3=0.1, pout_mw=pout_w * 1000.0, pa_mw=pa_w * 1000.0,
                    ia_0=31.0, ua_0=300.0, amp_class=amp_class,
                    max_swing=9.0, half_swing=8.0, hd_method=HD_METHOD_DFT,
                    valid=valid)


def _front() -> List[OptPoint]:
    return [_point(1.0, 2.0, pa_w=6.1, amp_class="A"),
            _point(2.5, 6.0, pa_w=9.4),
            _point(4.0, 11.0, pa_w=11.8, amp_class="B")]


def _header(dialog: OptimizerTopNDialog, column: int) -> str:
    return dialog.table.horizontalHeaderItem(column).text()


def _selected_row(dialog: OptimizerTopNDialog) -> int:
    return dialog.table.selectionModel().selectedRows()[0].row()


# ── the list of candidates ────────────────────────────────────────────

class TestTheRowOfferedIsThePointOfTheRun:

    def test_it_is_selected_and_marked(self, qapp: QApplication) -> None:
        front = _front()
        dialog = OptimizerTopNDialog(front, best=front[2])
        assert _selected_row(dialog) == 2
        marks = [STAR in dialog.table.item(row, 0).text()
                 for row in range(len(front))]
        assert marks == [False, False, True]

    def test_accepting_it_gives_that_point(self, qapp: QApplication) -> None:
        front = _front()
        dialog = OptimizerTopNDialog(front, best=front[1])
        dialog._accept_selection()
        assert dialog.selected_point is front[1]

    def test_without_one_the_first_row_and_no_mark(
            self, qapp: QApplication) -> None:
        front = _front()
        for best in (None, _point(2.5, 6.0)):     # none, or not of the list
            dialog = OptimizerTopNDialog(front, best=best)
            assert _selected_row(dialog) == 0
            assert not any(STAR in dialog.table.item(row, 0).text()
                           for row in range(len(front)))

    def test_the_mark_does_not_break_the_order_of_the_ranks(
            self, qapp: QApplication) -> None:
        front = [_point(1.0 + n, 2.0 + n) for n in range(12)]
        dialog = OptimizerTopNDialog(front, best=front[9])
        for order, expected in (
                (Qt.SortOrder.DescendingOrder, range(12, 0, -1)),
                (Qt.SortOrder.AscendingOrder, range(1, 13))):
            dialog.table.sortByColumn(0, order)
            ranks = [
                dialog.table.item(row, 0).text().replace(STAR, "").strip()
                for row in range(len(front))]
            assert ranks == [str(n) for n in expected]


class TestTheColumnsOfAPoint:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_the_load_is_named_as_the_circuit_has_it(
            self, qapp: QApplication, circuit: str) -> None:
        named = {CIRCUIT_PP: "amp.opt_col_raa", CIRCUIT_CF: "amp.opt_col_rl",
                 CIRCUIT_SE: "amp.opt_col_ra",
                 CIRCUIT_SE_XFMR: "amp.opt_col_ra"}
        assert set(named) == set(CIRCUITS)
        dialog = OptimizerTopNDialog(_front(), circuit=circuit)
        assert _header(dialog, LOAD_COLUMN) == t(named[circuit])

    def test_the_three_names_of_a_load_differ(self) -> None:
        assert len({t("amp.opt_col_ra"), t("amp.opt_col_raa"),
                    t("amp.opt_col_rl")}) == 3

    def test_the_dissipation_and_the_class(self, qapp: QApplication) -> None:
        front = _front()
        dialog = OptimizerTopNDialog(front)
        assert _header(dialog, PA_COLUMN) == t("amp.opt_col_pa_rest")
        assert _header(dialog, CLASS_COLUMN) == t("amp.opt_col_class")
        assert [dialog.table.item(row, PA_COLUMN).text()
                for row in range(3)] == ["6.10 W", "9.40 W", "11.80 W"]
        assert [dialog.table.item(row, CLASS_COLUMN).text()
                for row in range(3)] == ["A", "AB", "B"]
        assert not dialog.table.isColumnHidden(PA_COLUMN)
        assert not dialog.table.isColumnHidden(CLASS_COLUMN)

    def test_the_dissipation_of_the_screen_where_there_is_one(
            self, qapp: QApplication) -> None:
        front = _front()
        assert OptimizerTopNDialog(front).table.isColumnHidden(SCREEN_COLUMN)
        front[1].pg2_mw = 1820.0
        dialog = OptimizerTopNDialog(front)
        assert _header(dialog, SCREEN_COLUMN) == t("amp.opt_col_pg2_rest")
        assert not dialog.table.isColumnHidden(SCREEN_COLUMN)
        assert [dialog.table.item(row, SCREEN_COLUMN).text()
                for row in range(3)] == [NO_VALUE, "1.82 W", NO_VALUE]

    def test_the_dissipation_sorts_as_a_number(
            self, qapp: QApplication) -> None:
        dialog = OptimizerTopNDialog(_front())
        dialog.table.sortByColumn(PA_COLUMN, Qt.SortOrder.DescendingOrder)
        assert [dialog.table.item(row, PA_COLUMN).text()
                for row in range(3)] == ["11.80 W", "9.40 W", "6.10 W"]

    def test_two_columns_are_not_both_called_pa(self) -> None:
        """One is the dissipation of the tube, the other the power up
        to which a pair stays in class A."""
        assert t("amp.opt_col_pa") != t("amp.opt_col_pa_rest")


# ── the Pareto plot ───────────────────────────────────────────────────

def _result(*extra: OptPoint) -> OptimizerResult:
    front = _front()
    result = OptimizerResult()
    result.grid_points = front + list(extra)
    result.pareto_front = list(front)
    result.best = front[1]
    return result


def _cap_lines(tab: AmplifierTab) -> List[pg.InfiniteLine]:
    return [item for item in tab.pareto_plot.getPlotItem().items
            if isinstance(item, pg.InfiniteLine) and item.angle == 0
            and item not in (tab.pareto_plot._hline, tab.pareto_plot._vline)]


def _legend(tab: AmplifierTab) -> List[str]:
    return [label.text for _sample, label in tab.pareto_plot.getPlotItem().legend.items]


class TestTheParetoPlot:

    def test_points_that_fail_do_not_set_the_scale(
            self, qapp: QApplication) -> None:
        tab = AmplifierTab()
        tab.render_pareto(_result(_point(92.0, 55.0, valid=False)))
        bounds = tab.pareto_plot.getViewBox().childrenBounds()
        assert bounds[0][1] < 20.0          # watts: the front ends at 11
        assert bounds[1][1] < 10.0          # percent: the front ends at 4
        failed = [item for item in tab.pareto_plot.listDataItems()
                  if 92.0 in list(item.yData)]
        assert len(failed) == 1             # shown, where the view reaches

    def test_the_points_one_can_pick_do(self, qapp: QApplication) -> None:
        tab = AmplifierTab()
        tab.render_pareto(_result())
        bounds = tab.pareto_plot.getViewBox().childrenBounds()
        assert bounds[0][1] >= 11.0 and bounds[1][1] >= 4.0

    def test_the_limit_of_the_run_is_a_line(self, qapp: QApplication) -> None:
        tab = AmplifierTab()
        tab.render_pareto(_result(), thd_cap=THD_CAP_PCT)
        lines = _cap_lines(tab)
        assert len(lines) == 1
        assert lines[0].value() == THD_CAP_PCT
        # named where nothing covers the name: the legend stands at the top of
        # the plot, and so does the limit
        assert t("amp.pareto_thd_cap", cap=f"{THD_CAP_PCT:g}") in _legend(tab)

    def test_a_run_without_a_limit_has_no_line(
            self, qapp: QApplication) -> None:
        tab = AmplifierTab()
        tab.render_pareto(_result(), thd_cap=THD_CAP_PCT)
        named = _legend(tab)
        tab.render_pareto(_result())
        assert _cap_lines(tab) == []
        assert len(_legend(tab)) == len(named) - 1

    def test_the_line_does_not_set_the_scale(
            self, qapp: QApplication) -> None:
        tab = AmplifierTab()
        tab.render_pareto(_result(), thd_cap=60.0)
        assert tab.pareto_plot.getViewBox().childrenBounds()[1][1] < 10.0


# ── the window ────────────────────────────────────────────────────────

def _scan() -> List[Dict]:
    return [{"ua": float(ua), "ug1": ug1, "series_id": 0,
             "ia": max(0.0, 0.04 * (ua / 12.0 + ug1 + 14.0) ** 2)}
            for ug1 in (-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0)
            for ua in range(0, 301, 10)]


# A worker that never runs; it keeps what it was started with.
_Worker = idle(optimize_worker.OptimizeWorker)


class TestTheWindowPassesItOn:

    def _shown(self, window: MainWindow) -> None:
        window.plot_mgr.points = _scan()
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.render_all()

    def test_the_list_gets_the_point_of_the_run_and_the_circuit(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._shown(window)
        combo = window.amp_control_panel.circuit_combo
        combo.setCurrentIndex(combo.findData(CIRCUIT_PP))
        result = _result()
        result.refined = result.pareto_front[2]
        window.amplifier.optimizer.result = result
        opened: Dict[str, object] = {}

        class Dialog:
            DialogCode = QDialog.DialogCode
            selected_point = None

            def __init__(self, candidates: List[OptPoint],
                         parent: object = None, **kwargs: object) -> None:
                opened.update(kwargs, candidates=candidates)

            def exec(self) -> object:
                return QDialog.DialogCode.Rejected

        monkeypatch.setattr(top_n_module, "OptimizerTopNDialog", Dialog)
        window.amplifier.optimizer.show_top_n()
        assert opened["best"] is result.refined
        assert opened["circuit"] == CIRCUIT_PP
        result.refined = None
        window.amplifier.optimizer.show_top_n()
        assert opened["best"] is result.best

    def test_the_plot_gets_the_limit_the_run_was_started_with(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._shown(window)
        panel = window.amp_control_panel
        panel.optimizer.opt_thd_max_spin.setValue(THD_CAP_PCT)
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        window.amplifier.optimizer.run()
        drawn = MagicMock()
        window.amplifier_tab.render_pareto = drawn
        result = _result()
        window.amplifier.optimizer._on_finished(result)
        drawn.assert_called_once_with(result, thd_cap=THD_CAP_PCT)

    def test_a_run_whose_limit_was_changed_meanwhile_is_stopped(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._shown(window)
        panel = window.amp_control_panel
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        optimizer = window.amplifier.optimizer
        optimizer.run()
        optimizer.worker.isRunning, optimizer.worker.cancel = (lambda: True), MagicMock()
        panel.optimizer.opt_thd_max_spin.setValue(THD_CAP_PCT)
        optimizer.worker.cancel.assert_called_once_with()
        drawn = MagicMock()
        window.amplifier_tab.render_pareto = drawn
        optimizer._on_finished(_result())
        drawn.assert_not_called()

    def test_a_failed_run_names_what_it_searched(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._shown(window)
        panel = window.amp_control_panel
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        window.amplifier.optimizer.run()
        ra_min, ra_max = panel.optimizer_constraints().ra_range
        load = panel.windings.load_field
        load.setValue(load.maximum())                   # while the run goes on
        window.amplifier.optimizer._on_error(OPT_ERR_NO_VALID_POINTS)
        said = panel.optimizer.opt_status_label.text()
        assert ra_min < ra_max != panel.optimizer_constraints().ra_range[1]
        assert said == t(f"amp.opt_err_{OPT_ERR_NO_VALID_POINTS}",
                         ra_min=f"{ra_min:g}", ra_max=f"{ra_max:g}",
                         ub=f"{panel.ub_spin.value():g}")
        assert f"{ra_min:g}" in said and f"{ra_max:g}" in said
        assert "%{" not in said and "amp." not in said

    def test_the_methods_in_the_list_go_by_their_names(
            self, qapp: QApplication) -> None:
        dialog = OptimizerTopNDialog(_front())
        assert dialog.table.item(0, 9).text() == method_label(HD_METHOD_DFT)
