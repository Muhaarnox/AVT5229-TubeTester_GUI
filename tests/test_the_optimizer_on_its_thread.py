"""The optimizer from its button to the front that is drawn.

It was tried as a function, and everything round it by itself. No test let its
thread come to an answer; none saw the refined front on the plot, or the second
tube of a pair on its way from the list of the panel into the run - lost there,
it would stand at 13 W of its 12.
"""
from __future__ import annotations

import itertools
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

import app.optimize_worker as worker_module
from app.main_window import MainWindow
from app.optimize_worker import OptimizeWorker
from i18n_setup import t
from lm19 import optimizer
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR
from lm19.label_formats import warned
from lm19.optimizer import (
    OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS, OPT_ERR_NO_VALID_POINTS, OPT_WARN_SE_XFMR_NO_MODEL, OptimizerConstraints,
    OptimizerResult,
)
from lm19.optimizer_refine import REFINE_STAGES_PER_POINT
from lm19.optimizer_point import TubeOnCurves
from lm19.tube_sim import quick_pentode, quick_triode
from tests._sim_rig import wait_for

# (a run and its refinement are seconds, several times that beside the other
# workers of a parallel run)
A_RUN_MAY_TAKE_S = 50.0
pytestmark = pytest.mark.timeout(A_RUN_MAY_TAKE_S + 10.0)

UB_V, SCREEN_V = 250.0, 250.0
SE = OptimizerConstraints(circuit=CIRCUIT_SE, ug1_steps=5, ra_steps=4, ug1_range=(-10.0, -3.0),
                          ra_range=(5.0, 40.0), pa_max_w=2.75, swing_steps=3)
PP = OptimizerConstraints(circuit=CIRCUIT_PP, ug1_steps=3, ra_steps=2, ug1_range=(-12.0, -7.0),
                          ra_range=(5.0, 12.0), pa_max_w=12.0, swing_steps=3)
# A second tube of a pair that gives less than the first.
WEAKER = 0.85


def _weaker(points: List[Dict]) -> List[Dict]:
    return [dict(point, ia=point["ia"] * WEAKER, ig2=point.get("ig2", 0.0) * WEAKER) for point in points]


class _Heard:
    """Everything a run of the worker says."""

    def __init__(self, **asked: Any) -> None:
        self.steps: List[tuple] = []
        self.result: Optional[OptimizerResult] = None
        self.error: Optional[str] = None
        self.of_the_error: Optional[OptimizerResult] = None
        worker = OptimizeWorker(**asked)
        worker.progress.connect(lambda percent, phase, _left: self.steps.append((percent, phase)))
        worker.finished_ok.connect(lambda result: setattr(self, "result", result))
        worker.finished_err.connect(self._ended)
        worker.run()

    def _ended(self, error: str, result: Optional[OptimizerResult]) -> None:
        self.error, self.of_the_error = error, result


def _asked(name: str) -> Dict[str, Any]:
    if name.startswith("a triode"):
        model, points = quick_triode("12AU7")
        return dict(points=points, constraints=SE, ub=UB_V, model=model if "model" in name else None,
                    use_model_path="model" in name, ug1_values=sorted({point["ug1"] for point in points}))
    _model, points = quick_pentode("EL84")
    return dict(points=points, constraints=PP, ub=UB_V, ug2_filter=SCREEN_V,
                ug1_values=sorted({point["ug1"] for point in points}),
                points_b=_weaker(points) if "two" in name else None)


class TestARunThatHasEnded:
    """Whoever hears the end of a run lets its worker go, and that asks it to stop: the
    thread still ran then, and said it was cancelled. The result stood on the panel, and
    nothing dropped it any more."""

    ENDS = ("finished_ok", "finished_err", "finished_cancelled")

    @pytest.mark.parametrize("limit_w, ends", [(12.0, "finished_ok"), (0.01, "finished_err")], ids=["with a stage", "without one"])
    def test_is_not_cancelled(self, limit_w: float, ends: str) -> None:
        asked = _asked("a pair of one tube")
        worker, heard = OptimizeWorker(**{**asked, "constraints": replace(PP, pa_max_w=limit_w)}), []
        for name in self.ENDS:
            getattr(worker, name).connect(lambda *_said, _name=name: (heard.append(_name), worker.stop()))
        worker.run()
        assert heard == [ends]

    def test_but_one_stopped_on_its_way_is(self) -> None:
        worker, heard = OptimizeWorker(**_asked("a pair of one tube")), []
        worker.progress.connect(lambda percent, *_more: percent >= 70 and worker.stop())
        for name in self.ENDS:
            getattr(worker, name).connect(lambda *_said, _name=name: heard.append(_name))
        worker.run()
        assert heard == ["finished_cancelled"]


class TestTheWorkerComesToAnAnswer:

    @pytest.mark.parametrize("name", ["a triode by its curves", "a triode by its model", "a pair of one tube"])
    def test_with_the_front_refined_and_the_best_of_it(self, name: str) -> None:
        asked = _asked(name)
        heard = _Heard(**asked)
        result = heard.result
        assert heard.error is None and result is not None
        assert result.pareto_front and result.refined_pareto and result.best is not None
        # the refined best is one of the refined front, and none scores better
        scores = [optimizer._score(point, asked["constraints"]) for point in result.refined_pareto]
        assert optimizer._score(result.refined, asked["constraints"]) == min(scores)
        percents = [percent for percent, _phase in heard.steps]
        assert percents == sorted(percents) and percents[-1] == 100
        assert {phase.split("|")[0] for _percent, phase in heard.steps} >= {
            "opt_phase_grid", "opt_phase_refine", "opt_phase_done"}

    def test_both_tubes_of_a_pair_go_through_both_phases(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The refinement ran on two of the first tube."""
        asked = _asked("a pair of two tubes")
        handed: List[Any] = []
        for phase in ("optimize_pp", "refine_pareto_front"):
            real = getattr(optimizer, phase)
            monkeypatch.setattr(optimizer, phase, lambda *args, _real=real, points_b=None, **more: (
                handed.append(points_b), _real(*args, points_b=points_b, **more))[1])
        assert _Heard(**asked).result is not None
        assert len(handed) == 2 and all(tube is asked["points_b"] for tube in handed)

    def test_what_cannot_be_had_ends_with_its_reason(self) -> None:
        asked = _asked("a triode by its curves")
        heard = _Heard(**dict(asked, constraints=replace(SE, pa_max_w=0.001)))
        assert heard.result is None and heard.error == OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS
        assert heard.of_the_error.error == heard.error

    def test_one_that_breaks_off_has_no_run_to_tell_of(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken(*_args: Any, **_more: Any) -> None:
            raise ValueError("a curve of one point")

        monkeypatch.setattr(optimizer, "optimize_measurements", broken)
        heard = _Heard(**_asked("a triode by its curves"))
        assert (heard.error, heard.of_the_error, heard.result) == ("a curve of one point", None, None)


class TestTheTimeItStillTakes:
    """A pair whose taps and cathode windings are swept went on for five minutes
    over a bar that said how far it was, and not how long it was to be."""

    REFINED = 8 * REFINE_STAGES_PER_POINT

    @pytest.fixture
    def told(self, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        """A worker beside a clock that is set by hand, and what it tells."""
        said = SimpleNamespace(now=100.0, left=[])
        monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: said.now))
        said.worker = OptimizeWorker(points=[], constraints=PP, ub=UB_V)
        said.worker.progress.connect(lambda percent, phase, left: said.left.append(left))
        return said

    def test_goes_by_the_pace_of_the_grid(self, told: SimpleNamespace) -> None:
        """... for its own stages and for those of the refinement after it."""
        told.worker._phase_began = told.now
        told.now += 1.0
        told.worker._on_grid_progress(20, 7200)     # (too short a time to tell a pace by)
        told.now += 9.0
        told.worker._on_grid_progress(200, 7200)
        assert told.left == [None, pytest.approx(0.05 * (7000 + self.REFINED))]

    def test_is_told_every_second_and_no_oftener(self, told: SimpleNamespace) -> None:
        told.worker._phase_began = told.now
        told.now += 10.0
        for stage in range(200, 240):
            told.now += 0.1
            told.worker._on_grid_progress(stage, 720_000)
        assert 4 <= len(told.left) <= 5

    def test_of_the_refinement_counts_those_that_go_side_by_side(self, told: SimpleNamespace) -> None:
        """Four at a time: with the first of eight done the other three of its
        round are, too. Taken for one of eight in a row it made of 5 s 35."""
        told.worker._phase_began = told.now
        told.now += 5.0
        told.worker._on_refine_progress(1, 8)
        told.now += 4.0
        told.worker._on_refine_progress(5, 8)
        assert told.left == [pytest.approx(5.0), None]

    def test_through_a_whole_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Every phase counts from its own beginning, and the end says nothing of
        it. (The clock of a computer counts from its start, not from that of a
        run.)"""
        ticks = itertools.count(1_000_000.0, 3.0)
        monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
        said = []
        worker = OptimizeWorker(**{**_asked("a triode by its curves"), "constraints": replace(SE, ub_range=None)})
        worker.progress.connect(lambda percent, phase, left: said.append((phase.split("|")[0], left)))
        worker.run()
        left = {phase: [value for told, value in said if told == phase] for phase, _value in said}
        # (a stage of this run takes a second or two by that clock)
        assert all(0.0 < value < 10_000.0 for value in left["opt_phase_grid"][1:] + left["opt_phase_refine"])
        # (the first four of the front came at the first look at the clock)
        assert left["opt_phase_refine_n"][0] == pytest.approx(3.0)
        assert left["opt_phase_swing"] == left["opt_phase_done"] == [None]

    def test_is_on_the_bar(self, window: MainWindow) -> None:
        run = window.amplifier.optimizer
        run._on_progress(27, "opt_phase_grid", 220.0)
        bar = window.amp_control_panel.optimizer.opt_progress
        assert bar.format() == f"{t('amp.opt_phase_grid')}  %p%  {t('amp.opt_left', left='3:40')}"
        run._on_progress(70, "opt_phase_swing", None)
        assert bar.format() == f"{t('amp.opt_phase_swing')}  %p%"

    def test_a_point_is_refined_in_about_so_many_stages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The time told while the grid goes on stands on that number."""
        computed, stage = [], TubeOnCurves.point
        monkeypatch.setattr(TubeOnCurves, "point", lambda self, setting: computed.append(setting) or stage(self, setting))
        _model, points = quick_triode("12AU7")
        asked = replace(SE, ug1_steps=8, ra_steps=6)
        result = optimizer.optimize_measurements(points, ub=UB_V, constraints=asked)
        computed.clear()
        optimizer.refine_pareto_front(result.pareto_front, points=points, model=None, constraints=asked)
        count = min(len(result.pareto_front), 8)
        assert 0.5 < len(computed) / (count * REFINE_STAGES_PER_POINT) < 2.0


class TestFromTheButtonToThePlot:

    @pytest.fixture
    def two_tubes(self, window: MainWindow) -> MainWindow:
        """The window with two EL84 on its plots, the second one weaker, put
        into a pair."""
        _model, points = quick_pentode("EL84")
        shown = [dict(point, series_id=sid) for sid, tube in ((1, points), (2, _weaker(points))) for point in tube]
        window.lamp_combo.setCurrentText("EL84")
        window._on_compare_show_main_plot(shown, {1: "first", 2: "second"}, {}, {1: False, 2: False}, None)
        panel = window.amp_control_panel
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_PP))
        panel.ub_spin.setValue(UB_V)
        panel.pp_matched_check.setChecked(False)
        panel.pp_tube_b_combo.setCurrentIndex(panel.pp_tube_b_combo.findData(2))
        assert panel.selected_series_id() == 1 and panel.params_snapshot().pp_tube_b_sid == 2
        return window

    @staticmethod
    def _ask_little(window: MainWindow, monkeypatch: pytest.MonkeyPatch, **more: Any) -> None:
        """A grid of a second, and the section of the optimizer open."""
        panel = window.amp_control_panel
        little = replace(panel.optimizer_constraints(), ug1_steps=3, ra_steps=2, swing_steps=3,
                         ra_range=(5.0, 12.0), ub_range=None, ug2_range=None, **more)
        monkeypatch.setattr(panel, "optimizer_constraints", lambda: little)
        panel.optimizer.opt_run_btn.parentWidget().setChecked(True)

    def test_a_run_that_finds_nothing_says_why(
            self, two_tubes: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        window, panel = two_tubes, two_tubes.amp_control_panel
        self._ask_little(window, monkeypatch, pa_max_w=0.001)
        panel.optimizer.opt_run_btn.click()
        wait_for(lambda: window.amplifier.optimizer.worker is None, A_RUN_MAY_TAKE_S)
        words = t(f"amp.opt_err_{OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS}",
                  ub=f"{panel.ub_spin.value():g}")
        assert panel.optimizer.opt_status_label.text() == words != f"amp.opt_err_{OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS}"
        assert not panel.optimizer.opt_run_btn.isHidden() and panel.optimizer.opt_cancel_btn.isHidden()

    def test_the_bar_tells_how_far_it_came_in_words(
            self, two_tubes: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        window, section = two_tubes, two_tubes.amp_control_panel.optimizer
        self._ask_little(window, monkeypatch, pa_max_w=0.001)       # (it ends with the sweeps)
        section.opt_run_btn.click()
        wait_for(lambda: window.amplifier.optimizer.worker is None, A_RUN_MAY_TAKE_S)
        assert section.opt_progress.value() > 0
        assert section.opt_progress.format().startswith(t("amp.opt_phase_swing"))

    def test_and_what_hindered_it(self, two_tubes: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """The anode of a transformer stage swings above its supply, where these
        curves end. The reason alone sent the user to look at the load line."""
        window, panel = two_tubes, two_tubes.amp_control_panel
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_SE_XFMR))
        panel.ub_spin.setValue(300.0)
        self._ask_little(window, monkeypatch)
        panel.optimizer.opt_run_btn.click()
        wait_for(lambda: window.amplifier.optimizer.worker is None, A_RUN_MAY_TAKE_S)
        said = panel.optimizer.opt_status_label.text().split("<br>")
        assert said[0] == t(f"amp.opt_err_{OPT_ERR_NO_VALID_POINTS}", ra_min="5", ra_max="12", ub="300")
        assert warned(t(f"amp.opt_warn_{OPT_WARN_SE_XFMR_NO_MODEL}")) in said[1:]

    def test_cancelled_it_ends_without_an_answer(
            self, two_tubes: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        window, panel = two_tubes, two_tubes.amp_control_panel
        self._ask_little(window, monkeypatch)
        panel.optimizer.opt_run_btn.click()
        panel.optimizer.opt_cancel_btn.click()
        wait_for(lambda: window.amplifier.optimizer.worker is None, A_RUN_MAY_TAKE_S)
        assert panel.optimizer.opt_status_label.text() == t("amp.opt_cancelled")
        assert not panel.optimizer.opt_run_btn.isHidden() and not window.amplifier_tab.pareto_plot.points

    def test_a_pair_of_two_tubes(self, two_tubes: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        window, panel = two_tubes, two_tubes.amp_control_panel
        self._ask_little(window, monkeypatch)
        handed: Dict[str, Any] = {}
        monkeypatch.setattr(worker_module, "OptimizeWorker",
                            lambda **asked: handed.update(asked) or OptimizeWorker(**asked))
        panel.optimizer.opt_run_btn.click()
        assert window.amplifier.optimizer.worker.isRunning()
        assert panel.optimizer.opt_cancel_btn.isEnabled() and not panel.optimizer.opt_cancel_btn.isHidden()
        wait_for(lambda: window.amplifier.optimizer.worker is None, A_RUN_MAY_TAKE_S)
        # each of the two its own points
        assert {point["series_id"] for point in handed["points"]} == {1}
        assert {point["series_id"] for point in handed["points_b"]} == {2}
        drawn = window.amplifier_tab.pareto_plot.points
        assert drawn and panel.optimizer.opt_cancel_btn.isHidden()
        names = {item.name() for item in window.amplifier_tab.pareto_plot.listDataItems()}
        assert {t("amp.legend_refined_pareto"), t("amp.legend_refined")} <= names
