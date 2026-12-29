"""An optimizer result belongs to what its run was asked: the stage, the
data, what it is computed on, the limits.

The Pareto plot stayed clickable after the circuit was changed, after
other data were put on the plots and after a new run was cancelled: a
click then wrote the load and the bias of a point of one stage into the
fields of another. A front of the model stood under "mode: measurements" too,
every point of it over the limit of the anode set since. The result is dropped
when the circuit, the series, the source, the method, a limit
or the data change and when a new run starts; changing the operating
point keeps it — applying a point of the result does just that. A run whose
stage has left the panel has nobody to give its result to, and is stopped.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Callable, Dict, List
from unittest.mock import MagicMock

import pytest


import app.optimize_worker as optimize_worker
from app.main_window import MainWindow
from app.optimize_controller import _NOT_OF_THE_REQUEST
from i18n_setup import t
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CLASS_A_POWER_ABSOLUTE,
    HD_METHOD_5POINT,
    OPT_TARGET_BALANCED,
    OPT_TARGET_MAX_POUT,
)
from lm19.constants import TOPOLOGY_PENTODE
from lm19.optimizer import (
    OPT_ERR_NO_VALID_POINTS,
    OptimizerConstraints,
    OptimizerResult,
    OptPoint,
)
from tests._idle_workers import idle

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
OVERLAY_SID = 1
THIRD_SID = 2
# a status written after the one under test: it must stay as it is
SAID_SINCE = "said since"


def _points(sid: int = 0, scale: float = 1.0) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": 250.0, "ig2": 1.0,
             "ia": scale * max(0.1, 0.12 * ua + 5.0 * (ug1 + 10.0)),
             "series_id": sid}
            for ug1 in (-10.0, -8.0, -6.0, -4.0, -2.0)
            for ua in (50.0, 100.0, 150.0, 200.0, 250.0, 300.0)]


def _point(ra: float, thd: float, pout_w: float) -> OptPoint:
    return OptPoint(ub=250.0, ug2=250.0, ug1=-6.0, ra=ra, thd=thd, hd2=thd,
                    hd3=0.1, pout_mw=pout_w * 1000.0, pa_mw=5000.0,
                    ia_0=30.0, ua_0=200.0, amp_class="A", max_swing=4.0,
                    half_swing=3.0)


def _result() -> OptimizerResult:
    front = [_point(4.0, 2.0, 1.0), _point(6.0, 3.0, 1.5),
             _point(8.0, 5.0, 2.0)]
    result = OptimizerResult()
    result.grid_points = list(front)
    result.pareto_front = list(front)
    result.best = front[1]
    return result


def _set_circuit(window: MainWindow, circuit: str) -> None:
    combo = window.amp_control_panel.circuit_combo
    index = combo.findData(circuit)
    assert index >= 0
    combo.setCurrentIndex(index)


def _with_a_result(window: MainWindow,
                   circuit: str = CIRCUIT_SE) -> OptimizerResult:
    """The window as it stands after an optimizer run on its data."""
    window.plot_mgr.points = _points()
    window.plot_mgr.invalidate_cache()
    window.plot_mgr.render_all()
    _set_circuit(window, circuit)
    window.amplifier.optimizer.worker = None
    window.amplifier.optimizer.request = window.amplifier.optimizer.request_key()
    window.amplifier.optimizer.asked_now = OptimizerConstraints()
    result = _result()
    window.amplifier.optimizer._on_finished(result)
    assert window.amplifier.optimizer.result is result
    assert len(window.amplifier_tab.pareto_plot.points) == len(result.pareto_front)
    assert window.amp_control_panel.optimizer.opt_apply_btn.isEnabled()
    return result


def _two_series(window: MainWindow, more: tuple = ()) -> None:
    """The scan and other tubes beside it on the plots."""
    points = _points()
    labels = {}
    for number, sid in enumerate((OVERLAY_SID,) + more):
        points += _points(sid, 0.8 - 0.1 * number)
        labels[sid] = f"tube {sid}"
    window.plot_mgr.points = points
    window.plot_mgr.series_labels = labels
    window.plot_mgr.invalidate_cache()
    window.plot_mgr.render_all()


def _result_for_the_panel(window: MainWindow) -> OptimizerResult:
    """A result of a run for the stage and the data now on the panel."""
    window.amplifier.optimizer.worker = None
    window.amplifier.optimizer.request = window.amplifier.optimizer.request_key()
    window.amplifier.optimizer.asked_now = OptimizerConstraints()
    result = _result()
    window.amplifier.optimizer._on_finished(result)
    assert window.amplifier.optimizer.result is result
    return result


def _dropped(window: MainWindow) -> bool:
    """The result is gone from everywhere it could be applied from."""
    panel = window.amp_control_panel
    gone = (window.amplifier.optimizer.result is None,
            window.amplifier_tab.pareto_plot.points == [],
            not panel.optimizer.opt_apply_btn.isEnabled(),
            not panel.optimizer.opt_top_n_btn.isEnabled(),
            not panel.optimizer.opt_pareto_btn.isChecked(),
            window.amplifier_tab._left_stack.currentWidget() is window.amplifier_tab.thd_pout_plot)
    assert all(gone) or not any(gone), gone
    return all(gone)


class TestWhatDropsTheResult:

    @pytest.mark.parametrize("other", [CIRCUIT_SE_XFMR, CIRCUIT_PP])
    def test_another_circuit(self, window: MainWindow, other: str) -> None:
        _with_a_result(window, CIRCUIT_SE)
        _set_circuit(window, other)
        assert _dropped(window)
        assert window.amp_control_panel.optimizer.opt_status_label.text() == t(
            "amp.opt_result_dropped")

    def test_other_data_on_the_plots(self, window: MainWindow) -> None:
        _with_a_result(window)
        window.plot_mgr.points = _points(scale=1.3)       # a new scan
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.render_all()
        assert _dropped(window)

    def test_a_series_added_to_the_plots(self, window: MainWindow) -> None:
        _with_a_result(window)
        window._on_compare_show_main_plot(
            _points(OVERLAY_SID, 0.8), {OVERLAY_SID: "another tube"}, {})
        assert _dropped(window)

    def test_no_data_at_all(self, window: MainWindow) -> None:
        _with_a_result(window)
        window.plot_mgr.clear_all()
        assert _dropped(window)

    def test_another_series_of_the_same_plots(
            self, window: MainWindow) -> None:
        _two_series(window)
        _result_for_the_panel(window)
        combo = window.amp_control_panel.source_combo
        other = combo.findData(OVERLAY_SID)
        assert other >= 0 and other != combo.currentIndex()
        combo.setCurrentIndex(other)
        assert _dropped(window)

    def test_another_second_tube_of_the_pair(
            self, window: MainWindow) -> None:
        _two_series(window, more=(THIRD_SID,))
        _set_circuit(window, CIRCUIT_PP)
        panel = window.amp_control_panel
        panel.pp_matched_check.setChecked(False)
        combo = panel.pp_tube_b_combo
        combo.setCurrentIndex(0)
        _result_for_the_panel(window)
        assert combo.count() == 2
        combo.setCurrentIndex(1 - combo.currentIndex())
        assert _dropped(window)

    def test_the_plot_is_left_with_no_point_of_the_result(
            self, window: MainWindow) -> None:
        _with_a_result(window)
        tab = window.amplifier_tab
        assert tab.pareto_plot.listDataItems()
        window.plot_mgr.clear_all()
        assert tab.pareto_plot.listDataItems() == []
        on_the_plot = tab.pareto_plot.getPlotItem().items
        assert tab.pareto_plot._vline in on_the_plot
        assert tab.pareto_plot._hline in on_the_plot

    def test_the_drop_is_said_once(self, window: MainWindow) -> None:
        _with_a_result(window)
        window.plot_mgr.clear_all()
        panel = window.amp_control_panel
        panel.optimizer.set_status(SAID_SINCE)
        window.amplifier.update()
        assert panel.optimizer.opt_status_label.text() == SAID_SINCE

    def test_with_no_result_there_is_nothing_to_say(
            self, window: MainWindow) -> None:
        window.plot_mgr.points = _points()
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.render_all()
        panel = window.amp_control_panel
        panel.optimizer.set_status(SAID_SINCE)
        _set_circuit(window, CIRCUIT_PP)
        assert panel.optimizer.opt_status_label.text() == SAID_SINCE

    def test_a_click_after_the_drop_applies_nothing(
            self, window: MainWindow) -> None:
        _with_a_result(window, CIRCUIT_SE)
        _set_circuit(window, CIRCUIT_PP)
        applied = MagicMock()
        window.amplifier.optimizer.apply = applied
        window.amplifier_tab.pareto_clicked.connect(applied)
        assert window.amplifier_tab.pareto_plot.nearest_to(1.5, 3.0) is None
        window.amplifier.optimizer.apply_best()
        applied.assert_not_called()


def _chosen(combo_of: Callable[[MainWindow], object], value: str) -> Callable[[MainWindow], None]:
    def choose(window: MainWindow) -> None:
        combo = combo_of(window)
        assert combo.currentData() != value and combo.findData(value) >= 0
        combo.setCurrentIndex(combo.findData(value))
    return choose


def _moved(spin_of: Callable[[MainWindow], object], by: float = 1.0) -> Callable[[MainWindow], None]:
    def move(window: MainWindow) -> None:
        spin = spin_of(window)
        before = spin.value()
        spin.setValue(before + by)
        assert spin.value() != before
    return move


def _hand_over_a_model(window: MainWindow) -> None:
    """(as ticking one of the sources of the panel does)"""
    model = MagicMock(topology=TOPOLOGY_PENTODE)
    window.amplifier.stage.model = lambda _params: model
    window.amplifier.update()


class TestAnotherRequestDropsIt:
    """... at once, by the field alone: nobody has to analyse the stage first."""

    CHANGES = {
        "the source": _hand_over_a_model,
        "the method": _chosen(lambda window: window.amp_control_panel.hd_method_combo, HD_METHOD_5POINT),
        "the limit of the anode": _moved(lambda window: window.amp_control_panel.pa_max_spin),
        "the limit of the distortion": _moved(lambda window: window.amp_control_panel.optimizer.opt_thd_max_spin),
        "the least power": _moved(lambda window: window.amp_control_panel.optimizer.opt_pout_min_spin),
        "the class": _chosen(lambda window: window.amp_control_panel.optimizer.opt_class_a_mode_combo,
                             CLASS_A_POWER_ABSOLUTE),
        "the level of its screen": lambda window: window.ug2_calc_combo.setCurrentIndex(
            1 - window.ug2_calc_combo.currentIndex()),
    }

    @pytest.fixture()
    def of_two_levels(self, window: MainWindow) -> MainWindow:
        points = _points() + [dict(p, ug2=200.0, ia=0.7 * p["ia"]) for p in _points()]
        window._on_compare_show_main_plot(points, {0: "a tube"}, {})
        assert window.ug2_calc_combo.count() == 2
        return window

    @pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
    def test_of_a_pair(self, of_two_levels: MainWindow, change: Callable[[MainWindow], None]) -> None:
        window = of_two_levels
        _set_circuit(window, CIRCUIT_PP)
        _result_for_the_panel(window)
        assert not _dropped(window)
        change(window)
        assert _dropped(window)
        assert t("amp.opt_result_dropped") in window.amp_control_panel.optimizer.opt_status_label.text()

    def test_a_run_of_one_tube_goes_over_the_levels_of_its_screen(self, of_two_levels: MainWindow) -> None:
        """... and a point of it puts its own on the panel."""
        window = of_two_levels
        _set_circuit(window, CIRCUIT_SE)
        _result_for_the_panel(window)
        self.CHANGES["the level of its screen"](window)
        assert not _dropped(window)

    def test_the_value_of_the_class_counts_as_well(self, of_two_levels: MainWindow) -> None:
        window = of_two_levels
        _set_circuit(window, CIRCUIT_PP)
        self.CHANGES["the class"](window)
        _result_for_the_panel(window)
        window.amp_control_panel.optimizer.opt_class_a_value_spin.setValue(2.5)
        assert _dropped(window)

    def test_all_a_run_is_asked_is_in_the_request_or_said_not_to_be(self) -> None:
        """(a field new to the run is in it by itself)"""
        asked = {item.name for item in fields(OptimizerConstraints)}
        assert _NOT_OF_THE_REQUEST < asked
        assert asked - _NOT_OF_THE_REQUEST == {
            "pa_max_w", "pg2_max_w", "ua_max_v", "pa_max_b_w", "pg2_max_b_w", "pout_min_w", "thd_max_pct",
            "hd_method", "class_a_power_mode", "class_a_power_value", "circuit"}


class TestWhatKeepsTheResult:

    @pytest.mark.parametrize("change", [
        _chosen(lambda window: window.amp_control_panel.optimizer.opt_target_combo, OPT_TARGET_MAX_POUT),
        _chosen(lambda window: window.amp_control_panel.optimizer.opt_target_combo, OPT_TARGET_BALANCED),
        _moved(lambda window: window.amp_control_panel.optimizer.opt_balanced_weight_spin),
        _moved(lambda window: window.amp_control_panel.optimizer.opt_ub_max_spin, -20.0),
        lambda window: window.amp_control_panel.optimizer.setChecked(
            not window.amp_control_panel.optimizer.isChecked()),
        lambda window: window.amp_control_panel.show_hd45_cb.toggle(),
    ], ids=["the most power", "a balance", "its weight", "the range of the supply", "the section folded or opened",
            "HD4 and HD5"])
    def test_where_to_look_and_what_to_call_the_best(self, window: MainWindow, change: Callable[[MainWindow], None],
                                                     ) -> None:
        """The front is the same trade of distortion for power; the next run has
        another range to go over."""
        result = _with_a_result(window)
        change(window)
        window.amplifier.update()
        assert window.amplifier.optimizer.result is result
        assert len(window.amplifier_tab.pareto_plot.points) == len(result.pareto_front)

    def test_the_operating_point(self, window: MainWindow) -> None:
        _with_a_result(window)
        panel = window.amp_control_panel
        panel.ra_spin.setValue(panel.ra_spin.value() + 1.5)
        panel.ub_spin.setValue(panel.ub_spin.value() + 20.0)
        panel.ug1_spin.setValue(panel.ug1_spin.value() - 1.0)
        window.amplifier.update()
        assert not _dropped(window)

    def test_applying_a_point_of_it(self, window: MainWindow) -> None:
        result = _with_a_result(window)
        window.amplifier.optimizer.apply(result.pareto_front[2])
        window.amplifier.update()
        assert not _dropped(window)
        assert window.amp_control_panel.ra_spin.value() == pytest.approx(8.0)

    def test_the_button_of_the_front_turns_the_plot_and_drops_nothing(self, window: MainWindow) -> None:
        _with_a_result(window)
        tab, button = window.amplifier_tab, window.amp_control_panel.optimizer.opt_pareto_btn
        for pressed, plot in ((False, tab.thd_pout_plot), (True, tab.pareto_plot)):
            button.setChecked(pressed)
            assert tab._left_stack.currentWidget() is plot
        assert not _dropped(window)

    def test_a_redraw_of_the_same_data(self, window: MainWindow) -> None:
        _with_a_result(window)
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.render_all()
        assert not _dropped(window)


# A worker that never runs.
_Worker = idle(optimize_worker.OptimizeWorker)


class TestANewRun:

    def test_its_start_takes_the_last_result_off(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _with_a_result(window)
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        window.amplifier.optimizer.run()
        assert isinstance(window.amplifier.optimizer.worker, _Worker)
        window.amplifier.optimizer.worker.start.assert_called_once()
        assert _dropped(window)
        assert window.amplifier.optimizer.request == window.amplifier.optimizer.request_key()

    def test_a_cancel_leaves_nothing_to_click_and_says_so(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _with_a_result(window)
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        window.amplifier.optimizer.run()
        window.amplifier.optimizer._on_cancelled()
        assert _dropped(window)
        assert window.amplifier.optimizer.request is None
        status = window.amp_control_panel.optimizer.opt_status_label
        assert status.text() == t("amp.opt_cancelled")
        # nothing came of the run: a change of the stage drops nothing
        _set_circuit(window, CIRCUIT_PP)
        assert status.text() == t("amp.opt_cancelled")

    def test_a_result_for_a_stage_changed_meanwhile_is_not_shown(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _with_a_result(window, CIRCUIT_SE)
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        window.amplifier.optimizer.run()
        _set_circuit(window, CIRCUIT_PP)          # while the run goes on
        window.amplifier.optimizer._on_finished(_result())
        assert _dropped(window)
        assert window.amp_control_panel.optimizer.opt_status_label.text() == t(
            "amp.opt_result_dropped")

    def test_a_run_whose_stage_has_left_the_panel_is_stopped(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """It went on to the end, a minute and a half, for a result that was
        dropped whatever was put on the panel next."""
        real = optimize_worker.OptimizeWorker
        _with_a_result(window, CIRCUIT_SE)
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        window.amplifier.optimizer.run()
        worker, panel = window.amplifier.optimizer.worker, window.amp_control_panel
        worker.isRunning = lambda: True
        worker.cancel = MagicMock(spec=real.cancel)
        # another point of the same stage is no other stage
        panel.ug1_spin.setValue(panel.ug1_spin.value() - 1.0)
        worker.cancel.assert_not_called()
        _set_circuit(window, CIRCUIT_PP)
        worker.cancel.assert_called_once()
        window.amplifier.optimizer._on_cancelled()                # as the thread then answers
        assert window.amplifier.optimizer.worker is None and not panel.optimizer.opt_run_btn.isHidden()
        assert panel.optimizer.opt_status_label.text() == t("amp.opt_run_left")
        # the next one is stopped by the user, and is not said to have been left
        window.amplifier.optimizer.run()
        window.amplifier.optimizer._on_cancelled()
        assert panel.optimizer.opt_status_label.text() == t("amp.opt_cancelled")

    def test_a_failed_run_leaves_nothing_to_drop_later(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _with_a_result(window, CIRCUIT_SE)
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        window.amplifier.optimizer.run()
        window.amplifier.optimizer._on_error(OPT_ERR_NO_VALID_POINTS)
        said = window.amp_control_panel.optimizer.opt_status_label.text()
        ra_min, ra_max = (
            window.amp_control_panel.optimizer_constraints().ra_range)
        assert said == t(f"amp.opt_err_{OPT_ERR_NO_VALID_POINTS}",
                         ra_min=f"{ra_min:g}", ra_max=f"{ra_max:g}",
                         ub=f"{window.amp_control_panel.ub_spin.value():g}")
        assert "%{" not in said
        _set_circuit(window, CIRCUIT_PP)
        assert _dropped(window)
        # the reason of the failure is still what the status says
        assert window.amp_control_panel.optimizer.opt_status_label.text() == said

    def test_a_result_for_the_stage_on_the_panel_is_shown(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _with_a_result(window)
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        window.amplifier.optimizer.run()
        result = _result()
        window.amplifier.optimizer._on_finished(result)
        assert window.amplifier.optimizer.result is result
        assert not _dropped(window)


class TestTheRequestOfAResult:

    def test_it_names_the_circuit(self, window: MainWindow) -> None:
        _with_a_result(window, CIRCUIT_SE)
        assert window.amplifier.optimizer.request_key()[0] == CIRCUIT_SE

    @pytest.mark.parametrize(
        "key", ["series_id", "ua", "ug1", "ug2", "ia", "ig2"])
    def test_the_data_are_told_by_what_they_hold(
            self, window: MainWindow, key: str) -> None:
        """The same objects, the same number of them — one reading of
        one point is another."""
        _with_a_result(window)
        before = window.amplifier.optimizer.request_key()
        point = window.plot_mgr.points[len(window.plot_mgr.points) // 2]
        point[key] = point[key] + 1
        assert window.amplifier.optimizer.request_key() != before

    def test_the_same_readings_in_other_objects_are_the_same_data(
            self, window: MainWindow) -> None:
        _with_a_result(window)
        window.plot_mgr.points = [dict(p) for p in window.plot_mgr.points]
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.render_all()
        assert not _dropped(window)

    def test_a_series_taken_off_the_plots_is_other_data(
            self, window: MainWindow) -> None:
        _with_a_result(window)
        window._on_compare_show_main_plot(
            _points(OVERLAY_SID, 0.8), {OVERLAY_SID: "another tube"}, {})
        with_two = window.amplifier.optimizer.request_key()
        window.plot_mgr.points = [
            p for p in window.plot_mgr.points
            if p.get("series_id", 0) != OVERLAY_SID]
        assert window.amplifier.optimizer.request_key() != with_two

    def test_the_second_tube_of_a_pair_is_part_of_it(
            self, window: MainWindow) -> None:
        _with_a_result(window, CIRCUIT_PP)
        before = window.amplifier.optimizer.request_key()
        button = window.amp_control_panel.pp_matched_check
        button.setChecked(not button.isChecked())
        assert window.amplifier.optimizer.request_key() != before
