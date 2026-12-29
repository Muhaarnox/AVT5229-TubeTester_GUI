"""The screen of the model path of the optimizer.

A run that does not sweep the screen voltage keeps the screen where the
analysis has it. Evaluated at 0 V of screen a pentode is cut off: every
point of such a run is a stage that does not exist.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import pytest

from lm19 import optimizer, optimizer_refine
from lm19.amplifier.constants import CIRCUIT_SE, HD_METHOD_5POINT
from lm19.constants import UG2_CLUSTER_THR, UG2_ZONE_TOLERANCE
from lm19.plotting.grids import clustered_levels, screen_levels
from lm19.optimizer import (
    OptimizerConstraints,
    fixed_screen_voltage,
    optimize_model,
)
from lm19.tube_model_base import ScreenOnAnodeModel
from lm19.tube_sim import quick_pentode, quick_triode
from tests._main_window import idle_renderer, window_of_tools

pytestmark = [pytest.mark.smoke_analysis, pytest.mark.usefixtures("qapp")]

SCREEN_V = 250.0


def _constraints(**overrides: object) -> OptimizerConstraints:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_SE, hd_method=HD_METHOD_5POINT, pa_max_w=100.0,
        ub_range=(280.0, 300.0), ub_steps=2, ug2_range=None,
        ug1_range=(-12.0, -3.0), ra_range=(3.0, 7.0), ra_steps=3)
    fields.update(overrides)
    return OptimizerConstraints(**fields)


class TestTheVoltage:

    def test_the_level_the_analysis_is_asked_with(self, el84) -> None:
        _model, points = el84
        assert fixed_screen_voltage(200.0, points) == 200.0

    def test_unset_it_is_the_median_of_the_scan(self, el84) -> None:
        _model, points = el84
        assert fixed_screen_voltage(None, points) == SCREEN_V

    def test_a_scan_without_a_screen_gives_none(self) -> None:
        _model, points = quick_triode("12AU7")
        assert fixed_screen_voltage(None, points) == 0.0


class TestARunThatDoesNotSweepTheScreen:

    def test_it_stands_where_it_is_told(self, el84) -> None:
        model, points = el84
        levels = sorted({p["ug1"] for p in points})
        result = optimize_model(
            model, _constraints(), ug1_values=levels, ug2=SCREEN_V)
        assert result.grid_points
        assert {p.ug2 for p in result.grid_points} == {SCREEN_V}
        # a working pentode, not one with its screen at 0 V
        assert result.best is not None
        assert result.best.pout_mw > 100.0
        assert 0.0 < result.best.thd < 70.0

    def test_a_swept_screen_ignores_the_fixed_one(self, el84) -> None:
        model, points = el84
        levels = sorted({p["ug1"] for p in points})
        result = optimize_model(
            model, _constraints(ug2_range=(200.0, 250.0), ug2_steps=2),
            ug1_values=levels, ug2=123.0)
        assert {p.ug2 for p in result.grid_points} == {200.0, 250.0}

    def test_the_worker_hands_the_screen_of_the_analysis(
        self, el84, monkeypatch,
    ) -> None:

        from app.optimize_worker import OptimizeWorker

        model, points = el84
        seen: List[float] = []

        def spy(*args: object,
                **kwargs: object) -> optimizer.OptimizerResult:
            # What the worker hands over is the question here; the run
            # itself is pinned above. An empty result ends the worker
            # before its refinement, which this test does not ask about.
            seen.append(kwargs["ug2"])
            assert kwargs["points"] is points, \
                "the measured curves say how far the model may be asked"
            return optimizer.OptimizerResult()

        monkeypatch.setattr(optimizer, "optimize_model", spy)
        for ug2_filter, expected in ((200.0, 200.0), (None, SCREEN_V)):
            worker = OptimizeWorker(
                points=points, constraints=_constraints(), ub=300.0,
                model=model, ug2_filter=ug2_filter,
                ug1_values=sorted({p["ug1"] for p in points}),
                use_model_path=True)
            worker._execute()
            assert seen[-1] == expected
        # a model that has no screen to set is run at none: labelled with the
        # median of readings that went along with the anode, a point told of
        # a screen at half its voltage
        worker = OptimizeWorker(
            points=points, constraints=_constraints(), ub=300.0,
            model=ScreenOnAnodeModel(model, 0.0), ug2_filter=None,
            ug1_values=sorted({p["ug1"] for p in points}), use_model_path=True)
        worker._execute()
        assert seen[-1] == 0.0
        assert len(seen) == 3


class TestATriodeHasNoScreenToSweep:
    """The panel offers a screen range whatever tube is loaded; a run
    on a triode model must not sweep it — four times the grid, and
    points labelled with a screen voltage the tube does not have."""

    @staticmethod
    def _started_with(
            monkeypatch, model: object, points: List[Dict],
            cluster_v: float = UG2_CLUSTER_THR) -> OptimizerConstraints:
        from unittest.mock import MagicMock


        import app.optimize_worker as worker_module
        from lm19.amp_engine import AmplifierEngine, AmpParams

        host = window_of_tools(
            AmplifierEngine(), AmpParams(circuit=CIRCUIT_SE, ub=300.0, series_id=0),
            plots=SimpleNamespace(renderer=idle_renderer(cluster_v), points=points))
        host.stage.engine.set_data(points, series_labels={}, srk=None,
                                   is_triode=False, series_models={0: model})
        host.panel.optimizer_constraints.return_value = (
            _constraints(ug2_range=(150.0, 300.0)))
        worker = MagicMock()
        monkeypatch.setattr(worker_module, "OptimizeWorker", worker)
        host.optimizer.run()
        assert worker.call_count == 1
        assert worker.call_args.kwargs["use_model_path"]
        started = worker.call_args.kwargs["constraints"]
        # the run is told the screen levels of the scan — the same list
        # by both of its routes
        assert started.ug2_levels == worker.call_args.kwargs["ug2_values"]
        return started

    def test_a_screen_that_went_with_the_anode_has_no_levels(self, el84, monkeypatch) -> None:
        """Every reading of it was a "level", and at one voltage of it a curve
        is a point: a run on the curves of a triode-connected scan always
        ended with "no valid points"."""
        tied = [dict(p, ug2=p["ua"]) for p in el84[1]]
        started = self._started_with(monkeypatch, ScreenOnAnodeModel(el84[0], 0.0), tied)
        assert started.ug2_levels is None and started.ug2_range is None
        assert started.tube_has_screen is False

    def test_its_screen_range_is_dropped(self, monkeypatch) -> None:
        model, points = quick_triode("12AU7")
        started = self._started_with(monkeypatch, model, points)
        assert started.ug2_range is None

    def test_a_pentode_keeps_its_range(self, el84, monkeypatch) -> None:
        model, points = el84
        started = self._started_with(monkeypatch, model, points)
        assert started.ug2_range == (150.0, 300.0)
        assert started.ug2_levels == screen_levels(points)
        assert started.ug2_levels

    def test_a_triode_has_no_levels_to_tell(self, monkeypatch) -> None:
        model, points = quick_triode("12AU7")
        started = self._started_with(monkeypatch, model, points)
        assert started.ug2_levels is None

    def test_the_run_is_told_whether_the_tube_has_a_screen(
            self, el84, monkeypatch) -> None:
        """By the analysis, which knows the record of the run — not by
        the readings alone."""
        model, points = el84
        assert self._started_with(
            monkeypatch, model, points).tube_has_screen is True
        triode_model, triode_points = quick_triode("12AU7")
        assert self._started_with(
            monkeypatch, triode_model, triode_points
        ).tube_has_screen is False

    def test_the_levels_are_those_the_panel_offers(self, monkeypatch) -> None:
        """A real scan reads one screen level as 174 V at some points
        and 175 V at others: it is one level, not two runs."""
        points = [dict(p, series_id=0) for p in json.loads(
            REAL_SCAN.read_text(encoding="utf-8"))["points"]]
        rounded = {round(p["ug2"], 0) for p in points if p.get("ug2", 0) > 0}
        assert {174.0, 175.0} <= rounded
        started = self._started_with(
            monkeypatch, quick_pentode("EL84")[0], points)
        levels = started.ug2_levels
        assert len(levels) == len(rounded) - 1
        assert all(b - a > UG2_CLUSTER_THR
                   for a, b in zip(levels, levels[1:]))
        # ... gathered as the plots gather them: told to keep readings
        # half a volt apart as levels of their own, the window does
        apart = self._started_with(
            monkeypatch, quick_pentode("EL84")[0], points, cluster_v=0.5)
        assert len(apart.ug2_levels) == len(rounded)


REAL_SCAN = (Path(__file__).resolve().parent / "spice_test_data"
             / "converted" / "pentode_EL84_ER_L1_real.json")


class TestTheLevelsOfReadings:

    def test_readings_of_one_level_are_one_level(self) -> None:
        assert clustered_levels([174.0, 175.0, 174.0, 200.0], 2.0) == [
            174.5, 200.0]

    def test_levels_a_step_apart_stay_apart(self) -> None:
        assert clustered_levels([150.0, 152.1], 2.0) == [150.0, 152.1]
        assert clustered_levels([150.0, 152.0], 2.0) == [151.0]
        assert clustered_levels([], 2.0) == []

    def test_the_screen_levels_of_a_scan(self) -> None:
        points = [{"ug2": 249.6}, {"ug2": 250.4}, {"ug2": 200.0},
                  {"ug2": 0.0}, {"ua": 5.0}]
        assert screen_levels(points) == [200.0, 250.0]
        assert screen_levels([{"ua": 5.0}]) == []


LEVELS = [100.0, 200.0, 250.0, 350.0]


class TestTheScreenIsSweptOverMeasuredLevels:
    """A model can be asked at any screen voltage; the panel shows the
    tube at the levels it was measured at. A point found between two of
    them could not be reproduced there."""

    def test_the_levels_inside_the_range(self) -> None:
        swept = optimizer._swept_screens(_constraints(
            ug2_range=(150.0, 300.0), ug2_steps=4, ug2_levels=LEVELS), 250.0)
        assert swept == [200.0, 250.0]

    def test_a_level_is_taken_with_the_tolerance_of_the_analysis(
            self) -> None:
        near = [150.0 - UG2_ZONE_TOLERANCE, 300.0 + UG2_ZONE_TOLERANCE]
        far = [150.0 - UG2_ZONE_TOLERANCE - 0.5,
               300.0 + UG2_ZONE_TOLERANCE + 0.5]
        swept = optimizer._swept_screens(_constraints(
            ug2_range=(150.0, 300.0), ug2_levels=sorted(near + far)), 250.0)
        assert swept == near

    @pytest.mark.parametrize("levels", [None, []])
    def test_without_levels_it_is_a_grid_of_the_range(
            self, levels: Optional[List[float]]) -> None:
        constraints = _constraints(
            ug2_range=(150.0, 300.0), ug2_steps=4, ug2_levels=levels)
        assert optimizer._swept_screens(constraints, 250.0) == (
            pytest.approx([150.0, 200.0, 250.0, 300.0]))
        assert not optimizer.screen_off_measured_levels(constraints)

    def test_no_range_no_sweep(self) -> None:
        constraints = _constraints(ug2_range=None, ug2_levels=LEVELS)
        assert optimizer._swept_screens(constraints, 250.0) == [250.0]
        assert not optimizer.screen_off_measured_levels(constraints)

    def test_a_range_without_a_level_is_a_grid_and_says_so(self) -> None:
        constraints = _constraints(
            ug2_range=(260.0, 320.0), ug2_steps=3, ug2_levels=LEVELS)
        assert optimizer._swept_screens(constraints, 250.0) == (
            pytest.approx([260.0, 290.0, 320.0]))
        assert optimizer.screen_off_measured_levels(constraints)

    def test_a_run_stands_on_the_levels(self, el84) -> None:
        model, points = el84
        result = optimizer.optimize_model(
            model, _constraints(ug2_range=(150.0, 300.0), ug2_steps=4,
                                ug2_levels=LEVELS),
            ug1_values=sorted({p["ug1"] for p in points}))
        assert {p.ug2 for p in result.grid_points} == {200.0, 250.0}
        assert optimizer.OPT_WARN_SCREEN_OFF_MEASURED_LEVELS not in (
            result.warnings)

    def test_a_run_off_the_levels_says_so(self, el84) -> None:
        model, points = el84
        result = optimizer.optimize_model(
            model, _constraints(ug2_range=(260.0, 320.0), ug2_steps=3,
                                ug2_levels=LEVELS),
            ug1_values=sorted({p["ug1"] for p in points}))
        assert {p.ug2 for p in result.grid_points} == {260.0, 290.0, 320.0}
        assert optimizer.OPT_WARN_SCREEN_OFF_MEASURED_LEVELS in (
            result.warnings)

    @pytest.mark.parametrize("levels, varied", [(LEVELS, False),
                                                (None, True)])
    def test_the_refinement_leaves_the_screen_on_its_level(
            self, el84, monkeypatch, levels, varied: bool) -> None:
        model, points = el84
        seen: List[bool] = []
        real = optimizer_refine._setup_refine_xbounds

        def spy(best, constraints, **kwargs):
            seen.append(kwargs["vary_ug2"])
            return real(best, constraints, **kwargs)

        monkeypatch.setattr(optimizer_refine, "_setup_refine_xbounds", spy)
        constraints = _constraints(
            ug2_range=(150.0, 300.0), ug2_steps=4, ug2_levels=levels)
        grid = optimizer.optimize_model(
            model, constraints,
            ug1_values=sorted({p["ug1"] for p in points}))
        refined = optimizer.refine_optimum(
            grid.best, points, model, constraints,
            ug1_values=sorted({p["ug1"] for p in points}))
        assert seen == [varied]
        assert refined is not None
        assert varied or refined.ug2 == grid.best.ug2
