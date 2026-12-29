"""One answer to "was this series taken with a screen grid".

A freshly scanned triode carried one screen reading of a third of a
volt among sixty-three: five places compared a reading with zero and
took the tube for a pentode in triode connection (the model dialog, the
optimizer, the screen-dissipation zone, the Curves tab), while the
analysis, with a threshold of its own, went on seeing a triode.

Now the mode its run recorded comes first, the readings decide only
where there is no record — by one threshold and by most of the points
— and every reader asks :func:`lm19.plotting.grids.has_screen`.
"""

from __future__ import annotations

from typing import Dict, List, Optional
from unittest.mock import MagicMock

import pytest

from PySide6.QtWidgets import QApplication

from app.plot_manager import PlotManager
from app.plotting import PlotRenderer
from lm19 import optimizer
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
)
from lm19.constants import (
    MIN_VALID_UG2_V,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    UG2_MODES,
)
from lm19.optimizer import OptimizerConstraints
from lm19.plotting.grids import (
    RUN_MODE_KEY,
    has_screen,
    is_screen_voltage,
    reads_a_screen,
    recorded_mode_of,
    screen_levels,
)
from tests._plots import line_renderer, plot_manager

# ── module local constants ──
STRAY_READING_V = 0.333          # one quantum of the screen channel
SCREEN_V = 250.0
UG1_LEVELS_V = (-10.0, -8.0, -6.0, -4.0, -2.0)
UA_STEPS_V = (50.0, 100.0, 150.0, 200.0, 250.0)
OVERLAY_SID = 3
NO_PA_LIMIT_W = 1000.0
SCREEN_PARAM = "Ig2"


def _scan(screen_of_point, *, sid: int = 0,
          mode: Optional[str] = None) -> List[Dict]:
    """A scan over the grid levels and anode steps; ``screen_of_point``
    (index -> screen reading) fills the screen channel."""
    points: List[Dict] = []
    for ug1 in UG1_LEVELS_V:
        for ua in UA_STEPS_V:
            reading = float(screen_of_point(len(points)))
            point = {"ua": ua, "ug1": ug1, "ia": 4.0 + ua / 25.0 + ug1,
                     "ug2": reading, "ig2": reading / 100.0,
                     "series_id": sid}
            if mode is not None:
                point[RUN_MODE_KEY] = mode
            points.append(point)
    return points


def _triode_with_a_stray_reading(**kwargs: object) -> List[Dict]:
    """The scan of the finding: one reading of a quantum, the rest zero."""
    return _scan(lambda i: STRAY_READING_V if i == 7 else 0.0, **kwargs)


def _pentode(**kwargs: object) -> List[Dict]:
    return _scan(lambda _i: SCREEN_V, **kwargs)


# ── the rule ──────────────────────────────────────────────────────────

class TestTheRule:

    def test_a_stray_reading_does_not_make_a_screen(self) -> None:
        assert not has_screen(_triode_with_a_stray_reading())

    def test_a_screen_at_a_voltage_is_one(self) -> None:
        assert has_screen(_pentode())

    def test_the_threshold_is_not_a_screen_and_just_above_it_is(self) -> None:
        assert not is_screen_voltage(MIN_VALID_UG2_V)
        assert is_screen_voltage(MIN_VALID_UG2_V + 0.01)
        assert not reads_a_screen({"ug2": MIN_VALID_UG2_V})
        assert reads_a_screen({"ug2": MIN_VALID_UG2_V + 0.01})
        assert not reads_a_screen({})

    def test_most_of_the_readings_decide_not_one(self) -> None:
        count = len(_pentode())
        assert count % 2 == 1, "an odd number of points has no tie"
        half = count // 2
        # one short of most, and most
        assert not has_screen(_scan(lambda i: SCREEN_V if i < half else 0.0))
        assert has_screen(_scan(lambda i: SCREEN_V if i <= half else 0.0))

    def test_an_even_split_is_no_screen(self) -> None:
        points = _pentode()[:-1]
        half = len(points) // 2
        for index, point in enumerate(points):
            point["ug2"] = SCREEN_V if index < half else 0.0
        assert not has_screen(points)

    def test_nothing_measured_has_no_screen(self) -> None:
        assert not has_screen([])

    def test_a_run_recorded_as_a_triode_has_none_whatever_it_reads(
            self) -> None:
        assert not has_screen(_pentode(), TOPOLOGY_TRIODE)

    @pytest.mark.parametrize(
        "mode", sorted(UG2_MODES - {TOPOLOGY_TRIODE}))
    def test_the_other_records_leave_it_to_the_readings(
            self, mode: str) -> None:
        assert has_screen(_pentode(), mode)
        assert not has_screen(_triode_with_a_stray_reading(), mode)

    def test_the_record_travels_with_the_points(self) -> None:
        carried = _pentode(mode=TOPOLOGY_TRIODE)
        assert recorded_mode_of(carried) == TOPOLOGY_TRIODE
        assert recorded_mode_of(_pentode()) is None
        assert not has_screen(carried)
        # the record handed in is asked before the one in the points
        assert not has_screen(_pentode(mode=TOPOLOGY_PENTODE),
                              TOPOLOGY_TRIODE)

    def test_a_stray_reading_is_not_a_screen_level(self) -> None:
        assert screen_levels(_triode_with_a_stray_reading()) == []
        mixed = _scan(lambda i: STRAY_READING_V if i == 7 else SCREEN_V)
        assert screen_levels(mixed) == [SCREEN_V]


# ── the plots ─────────────────────────────────────────────────────────

def _manager(points: List[Dict], *, scan_mode: str = "",
             track: Optional[Dict[int, bool]] = None) -> PlotManager:
    return plot_manager(points=points, scan_mode=scan_mode, series_ug2_track=dict(track or {}))


class TestTheModeOfASeriesOnThePlots:

    def test_a_scanned_triode_stays_a_triode(self) -> None:
        """The finding: tracking stamped (a triode), one stray reading."""
        manager = _manager(_triode_with_a_stray_reading(),
                           scan_mode=TOPOLOGY_TRIODE, track={0: True})
        assert manager.series_topology(0) == TOPOLOGY_TRIODE
        assert not manager.series.has_screen(0)

    def test_it_stays_one_without_a_record_too(self) -> None:
        manager = _manager(_triode_with_a_stray_reading(), track={0: True})
        assert manager.series_topology(0) == TOPOLOGY_TRIODE

    @pytest.mark.parametrize("track, topology", [
        (True, TOPOLOGY_TRIODE_CONNECTED), (False, TOPOLOGY_PENTODE)])
    def test_a_screen_at_a_voltage_is_told_by_its_tracking(
            self, track: bool, topology: str) -> None:
        manager = _manager(_pentode(), scan_mode=topology,
                           track={0: track})
        assert manager.series_topology(0) == topology

    def test_the_record_of_the_scan_wins_over_its_readings(self) -> None:
        manager = _manager(_pentode(), scan_mode=TOPOLOGY_TRIODE,
                           track={0: True})
        assert manager.series_topology(0) == TOPOLOGY_TRIODE

    def test_the_record_of_the_scan_is_not_that_of_another_series(
            self) -> None:
        points = (_triode_with_a_stray_reading()
                  + _pentode(sid=OVERLAY_SID))
        manager = _manager(points, scan_mode=TOPOLOGY_TRIODE,
                           track={0: True, OVERLAY_SID: False})
        assert manager.series.recorded_mode(0) == TOPOLOGY_TRIODE
        assert manager.series.recorded_mode(OVERLAY_SID) is None
        assert manager.series_topology(OVERLAY_SID) == TOPOLOGY_PENTODE

    def test_a_shown_series_carries_its_record(self) -> None:
        points = _pentode(sid=OVERLAY_SID, mode=TOPOLOGY_TRIODE)
        manager = _manager(points, track={OVERLAY_SID: True})
        assert manager.series.recorded_mode(OVERLAY_SID) == TOPOLOGY_TRIODE
        assert manager.series_topology(OVERLAY_SID) == TOPOLOGY_TRIODE

    def test_no_scan_yet_is_no_record(self) -> None:
        assert _manager([]).series.recorded_mode(0) is None

    def test_clearing_the_plots_forgets_the_record(self) -> None:
        """The next data on series 0 are not of that run."""
        manager = _manager(_pentode(), scan_mode=TOPOLOGY_TRIODE,
                           track={0: True})
        manager.renderer = MagicMock()
        manager.clear_all()
        assert manager.scan_mode == ""
        manager.points = _pentode()
        assert manager.series.has_screen(0)

    def test_the_series_without_a_screen_are_named_to_the_curves(
            self) -> None:
        points = (_pentode(mode=None)
                  + _pentode(sid=OVERLAY_SID, mode=TOPOLOGY_TRIODE))
        manager = _manager(points, track={0: False, OVERLAY_SID: True})
        assert manager.series.screenless(points) == {OVERLAY_SID}
        manager.renderer = MagicMock()
        manager.w = {"plot_line_width": MagicMock(
            value=MagicMock(return_value=2.0))}
        manager.series_labels = {}
        manager._nominal_slopes = lambda: []
        manager.lists.supply = lambda: SCREEN_V
        manager._render_curves(points)
        sent = manager.renderer.render_curves.call_args.kwargs
        assert sent["screenless"] == {OVERLAY_SID}


def _polylines(renderer: PlotRenderer) -> int:
    return sum(1 for item in renderer.curves_plot.listDataItems()
               if item.getData()[0] is not None
               and len(item.getData()[0]) >= 2)


class TestTheCurvesOfAScreen:

    def test_a_triode_with_a_stray_reading_draws_none(
            self, qapp: QApplication) -> None:
        renderer = line_renderer()
        renderer.render_curves(_triode_with_a_stray_reading(),
                               y_param=SCREEN_PARAM, x_param="Ua")
        assert _polylines(renderer) == 0

    def test_a_pentode_draws_them(self, qapp: QApplication) -> None:
        renderer = line_renderer()
        renderer.render_curves(_pentode(), y_param=SCREEN_PARAM,
                               x_param="Ua")
        assert _polylines(renderer) > 0

    def test_a_series_named_as_having_no_screen_draws_none(
            self, qapp: QApplication) -> None:
        """The record of the run, as the plot manager hands it over."""
        renderer = line_renderer()
        renderer.render_curves(_pentode(), y_param=SCREEN_PARAM, x_param="Ua", screenless={0})
        assert _polylines(renderer) == 0

    def test_readings_of_a_screen_without_its_current_draw_none(
            self, qapp: QApplication) -> None:
        points = [{key: value for key, value in point.items()
                   if key != "ig2"} for point in _pentode()]
        renderer = line_renderer()
        renderer.render_curves(points, y_param=SCREEN_PARAM, x_param="Ua")
        assert _polylines(renderer) == 0


# ── the analysis ──────────────────────────────────────────────────────

def _engine(points: List[Dict], **fed: object) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(points, is_triode=False, **fed)
    return engine


class TestTheAnalysis:

    def test_a_stray_reading_above_the_threshold_is_still_a_triode(
            self) -> None:
        """One reading, however high, is not most of them."""
        points = _scan(lambda i: SCREEN_V if i == 7 else 0.0)
        assert not _engine(points).has_screen(AmpParams())

    def test_a_pentode_has_a_screen(self) -> None:
        assert _engine(_pentode()).has_screen(AmpParams())

    @pytest.mark.parametrize("series_id", [None, 0])
    def test_the_record_of_the_scan_wins_over_its_readings(
            self, series_id: Optional[int]) -> None:
        engine = _engine(_pentode(), scan_mode=TOPOLOGY_TRIODE)
        assert not engine.has_screen(AmpParams(series_id=series_id))

    def test_the_record_of_the_scan_is_not_that_of_another_series(
            self) -> None:
        points = _triode_with_a_stray_reading() + _pentode(sid=OVERLAY_SID)
        engine = _engine(points, scan_mode=TOPOLOGY_TRIODE)
        assert engine.has_screen(AmpParams(series_id=OVERLAY_SID))
        assert not engine.has_screen(AmpParams(series_id=0))

    def test_a_shown_series_carries_its_record_into_the_analysis(
            self) -> None:
        points = _pentode(sid=OVERLAY_SID, mode=TOPOLOGY_TRIODE)
        assert not _engine(points).has_screen(
            AmpParams(series_id=OVERLAY_SID))

    def test_a_new_feed_forgets_the_record_of_the_last(self) -> None:
        engine = _engine(_pentode(), scan_mode=TOPOLOGY_TRIODE)
        engine.set_data(_pentode(), is_triode=False)
        assert engine.has_screen(AmpParams())

    def test_the_plot_manager_feeds_the_record_of_the_scan(self) -> None:
        manager = _manager(_pentode(), scan_mode=TOPOLOGY_TRIODE_CONNECTED,
                           track={0: True})
        engine = MagicMock()
        manager.series_labels = {}
        manager.series_models = {}
        manager.w = {"amp_engine": engine}
        manager._update_amplifier_tab()
        assert (engine.set_data.call_args.kwargs["scan_mode"]
                == TOPOLOGY_TRIODE_CONNECTED)

    def test_no_scan_yet_is_fed_as_no_record(self) -> None:
        manager = _manager([])
        engine = MagicMock()
        manager.series_labels = {}
        manager.series_models = {}
        manager.w = {"amp_engine": engine}
        manager._update_amplifier_tab()
        assert engine.set_data.call_args.kwargs["scan_mode"] is None


# ── the optimizer ─────────────────────────────────────────────────────

class TestTheOptimizer:

    def test_a_model_answers_first(self) -> None:
        triode_model = MagicMock(topology=TOPOLOGY_TRIODE)
        pentode_model = MagicMock(topology=TOPOLOGY_PENTODE)
        assert optimizer._is_triode_stage(_pentode(), triode_model, True)
        assert not optimizer._is_triode_stage(
            _triode_with_a_stray_reading(), pentode_model, False)

    @pytest.mark.parametrize("known", [True, False])
    def test_what_the_caller_knows_comes_before_the_readings(
            self, known: bool) -> None:
        for points in (_pentode(), _triode_with_a_stray_reading()):
            assert optimizer._is_triode_stage(points, None, known) is (
                not known)

    def test_the_readings_answer_when_nobody_knows(self) -> None:
        assert optimizer._is_triode_stage(
            _triode_with_a_stray_reading(), None)
        assert not optimizer._is_triode_stage(_pentode(), None)
        assert optimizer._is_triode_stage(None, None)

    def _spied(self, monkeypatch: pytest.MonkeyPatch) -> List[tuple]:
        asked: List[tuple] = []
        real = optimizer._is_triode_stage

        def spy(points, model, tube_has_screen=None):
            asked.append((model, tube_has_screen))
            return real(points, model, tube_has_screen)

        monkeypatch.setattr(optimizer, "_is_triode_stage", spy)
        return asked

    @pytest.mark.parametrize("known", [True, False])
    def test_a_single_tube_run_hands_over_what_it_was_told(
            self, el84: tuple, monkeypatch: pytest.MonkeyPatch,
            known: bool) -> None:
        asked = self._spied(monkeypatch)
        _model, points = el84
        optimizer.optimize_measurements(
            points, ub=250.0, ug2_filter=SCREEN_V,
            constraints=OptimizerConstraints(
                circuit=CIRCUIT_SE_XFMR, pa_max_w=NO_PA_LIMIT_W,
                hd_method=HD_METHOD_5POINT, cathode_winding=0.1,
                ug1_range=(-9.0, -6.0), ug1_steps=2,
                ra_range=(5.0, 5.0), ra_steps=1, swing_steps=1,
                tube_has_screen=known))
        assert asked and all(told is known for _model, told in asked)

    @pytest.mark.parametrize("known", [True, False])
    def test_a_pair_run_hands_over_what_it_was_told(
            self, el84: tuple, monkeypatch: pytest.MonkeyPatch,
            known: bool) -> None:
        asked = self._spied(monkeypatch)
        _model, points = el84
        optimizer.optimize_pp(
            points, ub=250.0, ug2_filter=SCREEN_V,
            constraints=OptimizerConstraints(
                circuit=CIRCUIT_PP, pp_raa=8.0, pa_max_w=NO_PA_LIMIT_W,
                hd_method=HD_METHOD_5POINT, cathode_winding=0.1,
                ug1_range=(-9.0, -6.0), ug1_steps=2,
                ra_range=(8.0, 8.0), ra_steps=1, swing_steps=1,
                tube_has_screen=known))
        assert asked and all(told is known for _model, told in asked)
