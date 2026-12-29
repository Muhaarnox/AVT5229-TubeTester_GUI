"""WorkingLineController — the live working-line layer.

Perf pins are designed WITHOUT wall-clock (no flakes): they
discriminate incrementality (items are reused, no full re-render),
debounce (N ticks -> 1 recompute), cache (same params -> 0
recomputes), last-write-wins, and method visibility (the label
equals the method actually used; a fallback changes the label).
"""

from __future__ import annotations

import logging

import pytest


from i18n_setup import t
from lm19.amp_engine import (
    ANALYSIS_ERRORS,
    ENGINE_ERR_PP_NO_TUBE_B,
    ENGINE_ERR_PP_SCREENS_APART,
    VIEW_ERR_NEEDS_UG2,
    VIEW_ERR_NO_DATA,
    VIEW_NOTE_FIXED_UG2,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)


def _triode_points():
    # Koren synthetic data (hand-made linear curves used to yield
    # hd=None — sparse/degenerate for 5-point — and the label pins
    # passed through the error branch, weaker than intended).
    from lm19.tube_sim import quick_triode
    _, pts = quick_triode("12AU7")
    return pts


@pytest.fixture()
def rig(qapp, qtbot):
    """Engine + plot + controller + controllable params getter."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QLabel
    from lm19.amp_engine import AmplifierEngine, AmpParams
    from app.working_line import WorkingLineController

    engine = AmplifierEngine()
    engine.set_data(_triode_points(), series_labels={}, srk=None,
                    is_triode=True)
    plot = pg.PlotWidget()
    qtbot.addWidget(plot)
    info = QLabel()
    state = {"params": AmpParams(ub=300.0, ra=10.0, ug1_bias=-6.0,
                                 half_swing=3.0, hd_method=HD_METHOD_5POINT)}
    ctrl = WorkingLineController(
        plot, engine, lambda: state["params"], info_label=info)
    return ctrl, state, plot, info, engine


def _wait_idle(qtbot, ctrl):
    qtbot.waitUntil(lambda: not ctrl._timer.isActive(), timeout=2000)


class TestDebounceCacheLww:

    def test_n_ticks_one_recompute(self, rig, qtbot, monkeypatch):
        ctrl, state, *_ = rig
        calls = []
        orig = ctrl._engine.compute_working_line
        monkeypatch.setattr(ctrl._engine, "compute_working_line",
                            lambda p: calls.append(1) or orig(p))
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        calls.clear()
        # DIFFERENT params each tick: the cache cannot mask a missing
        # debounce (identical ticks would be eaten by the cache).
        for ra in (11.0, 12.0, 13.0, 14.0, 15.0):
            state["params"].ra = ra
            ctrl.schedule()
        _wait_idle(qtbot, ctrl)
        assert len(calls) == 1

    def test_cache_repeat_zero_recompute(self, rig, qtbot, monkeypatch):
        ctrl, state, *_ = rig
        calls = []
        orig = ctrl._engine.compute_working_line
        monkeypatch.setattr(ctrl._engine, "compute_working_line",
                            lambda p: calls.append(1) or orig(p))
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        assert len(calls) == 1
        ctrl.schedule()                     # same params
        _wait_idle(qtbot, ctrl)
        assert len(calls) == 1              # cache: 0 new recomputes
        state["params"].ra = 12.0           # change -> recompute
        ctrl.schedule()
        _wait_idle(qtbot, ctrl)
        assert len(calls) == 2

    def test_last_write_wins(self, rig, qtbot, monkeypatch):
        """Params are read when the timer fires — the LAST value is
        computed, intermediate ones are never computed at all."""
        ctrl, state, *_ = rig
        seen = []
        orig = ctrl._engine.compute_working_line
        monkeypatch.setattr(ctrl._engine, "compute_working_line",
                            lambda p: seen.append(p.ra) or orig(p))
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        seen.clear()
        for ra in (11.0, 13.0, 17.0):
            state["params"].ra = ra
            ctrl.schedule()
        _wait_idle(qtbot, ctrl)
        assert seen == [17.0]

    def test_a_tick_that_waits_does_not_bring_back_a_line_taken_off(
            self, rig, qtbot, monkeypatch):
        """The timer goes on when the line is hidden."""
        ctrl, state, _plot, info, _engine = rig
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        assert info.text()
        calls = []
        monkeypatch.setattr(ctrl._engine, "compute_working_line",
                            lambda p: calls.append(p))
        state["params"].ra = 12.0
        ctrl.schedule()
        ctrl.set_visible(False)
        assert ctrl._timer.isActive()
        _wait_idle(qtbot, ctrl)
        assert calls == [] and info.text() == ""

    def test_invalidate_recomputes_same_params(self, rig, qtbot,
                                               monkeypatch):
        ctrl, state, *_ = rig
        calls = []
        orig = ctrl._engine.compute_working_line
        monkeypatch.setattr(ctrl._engine, "compute_working_line",
                            lambda p: calls.append(1) or orig(p))
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        ctrl.invalidate()                   # data changed
        _wait_idle(qtbot, ctrl)
        assert len(calls) == 2


class TestTheControllerGoesWithItsPlot:

    def test_a_pending_recompute_goes_with_the_plot(self, qapp, qtbot):
        """A recompute still pending when the plot is deleted (the window
        closed) must never run: it would read the controls of a window
        already gone."""
        import pyqtgraph as pg
        import shiboken6
        from unittest.mock import MagicMock
        from PySide6.QtCore import QCoreApplication, QEvent
        from app.working_line import (
            WORKING_LINE_DEBOUNCE_MS, WorkingLineController)

        reads = []
        plot = pg.PlotWidget()
        ctrl = WorkingLineController(
            plot, MagicMock(), lambda: reads.append(1))
        ctrl.set_visible(True)
        assert ctrl._timer.isActive()
        plot.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert not shiboken6.isValid(ctrl), "the controller outlives its plot"
        qtbot.wait(2 * WORKING_LINE_DEBOUNCE_MS)
        assert reads == []


class TestIncrementalItems:

    @staticmethod
    def _points_of(item) -> list:
        """The points an item of the plot holds, [] for an empty one."""
        if item.xData is None:
            return []
        return [(float(x), float(y)) for x, y in zip(item.xData, item.yData)]

    def test_items_reused_across_ticks(self, rig, qtbot):
        """Incrementality: the same PlotDataItems updated via setData,
        not recreated (the main anti-regression of the 446 ms tick) —
        and holding the line of the new load: from Ub/Ra at Ua = 0."""
        ctrl, state, plot, *_ = rig
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        line_id = id(ctrl._line_item)
        assert self._points_of(ctrl._line_item) == [(0.0, 30.0), (300.0, 0.0)]
        state["params"].ra = 20.0
        ctrl.schedule()
        _wait_idle(qtbot, ctrl)
        assert id(ctrl._line_item) == line_id
        assert self._points_of(ctrl._line_item) == [(0.0, 15.0), (300.0, 0.0)]
        assert ctrl._line_item in plot.listDataItems()

    def test_reattach_after_full_render_clear(self, rig, qtbot):
        ctrl, state, plot, *_ = rig
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        assert ctrl._line_item in plot.listDataItems()
        plot.clear()                        # full scene re-render
        assert ctrl._line_item not in plot.listDataItems()
        ctrl.reattach()
        assert ctrl._line_item in plot.listDataItems()
        xd3 = ctrl._line_item.xData
        assert xd3 is not None and len(xd3)   # data restored
        # Intersection labels are recreated IN THE SCENE (a
        # PlotDataItem remembers data even without re-adding —
        # the discriminator is the TextItems).
        assert ctrl._labels
        assert all(lbl.scene() is not None for lbl in ctrl._labels)

    def test_hidden_no_compute_and_empty_items(self, rig, qtbot,
                                               monkeypatch):
        """A line taken off takes its points, its labels and the text
        beside the plot with it."""
        ctrl, state, plot, info, _ = rig
        calls = []
        orig = ctrl._engine.compute_working_line
        monkeypatch.setattr(ctrl._engine, "compute_working_line",
                            lambda p: calls.append(1) or orig(p))
        ctrl.schedule()                     # invisible — silence
        qtbot.wait(300)
        assert calls == []
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        assert len(calls) == 1 and info.text() and ctrl._labels
        for item in (ctrl._line_item, ctrl._isect_item, ctrl._q_item,
                     ctrl._swing_item):
            assert self._points_of(item)
        ctrl.set_visible(False)
        assert info.text() == ""
        assert ctrl._labels == []
        assert [self._points_of(item) for item in ctrl._items] == \
            [[]] * len(ctrl._items)
        ctrl.schedule()                     # hidden again — silence
        qtbot.wait(300)
        assert len(calls) == 1


class TestEngineViewAudit:
    """What the view asks of the engine."""

    def test_needs_ug2_returns_code_not_raise(self):
        """Live opens NO dialogs and does not kill the tick: a pentode
        model without a valid Ug2 -> view.error='needs_ug2'."""
        from lm19.amp_engine import AmplifierEngine, AmpParams
        from lm19.tube_sim import quick_pentode
        model, pts = quick_pentode("EL84")
        broken = [{**p, "ug2": 0.0} for p in pts]     # dead sensor
        eng = AmplifierEngine()
        eng.set_data(broken, series_labels={}, srk=None, is_triode=False,
                     series_models={0: model})
        p = AmpParams(ub=300.0, ug1_bias=-7.0, series_id=0)
        v = eng.compute_working_line(p)
        assert v.error == VIEW_ERR_NEEDS_UG2
        assert v.polyline == []

    # what the info line says for each error a view can carry
    _ERROR_TEXTS = {
        VIEW_ERR_NO_DATA: "plot.Wl_no_data",
        VIEW_ERR_NEEDS_UG2: "plot.Wl_needs_ug2",
        ENGINE_ERR_PP_NO_TUBE_B: "plot.Wl_no_tube_b",
        ENGINE_ERR_PP_SCREENS_APART: "plot.Wl_screens_apart",
    }
    _FIGURES = {ENGINE_ERR_PP_SCREENS_APART: {"screen_a": "250 V", "screen_b": "200 V"}}

    def test_every_error_of_a_view_has_its_text(self):
        assert set(self._ERROR_TEXTS) == set(ANALYSIS_ERRORS)

    @pytest.mark.parametrize("error", sorted(_ERROR_TEXTS))
    def test_the_info_line_says_the_error(self, rig, qtbot, monkeypatch,
                                          error):
        from lm19.amp_engine import WorkingLineView
        ctrl, state, plot, info, _ = rig
        monkeypatch.setattr(
            ctrl._engine, "compute_working_line",
            lambda p: WorkingLineView(circuit=p.circuit, error=error,
                                      error_params=self._FIGURES.get(error, {})))
        ctrl.set_visible(True)
        qtbot.waitUntil(lambda: not ctrl._timer.isActive(), timeout=2000)
        assert info.text() == t(self._ERROR_TEXTS[error], **self._FIGURES.get(error, {}))
        assert "%{" not in info.text()

    def test_dc_polyline_formulas_xfmr_and_pp(self):
        """DC dash: xfmr — endpoints_dc; PP — (Ub, pp_ra_dc), NOT
        ra_per_tube (mutant discriminator)."""
        from lm19.amp_engine import AmplifierEngine, AmpParams
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        eng = AmplifierEngine()
        eng.set_data(pts, series_labels={}, srk=None, is_triode=False)
        vx = eng.compute_working_line(AmpParams(
            ub=300.0, ra=5.0, ra_dc=0.2, ug1_bias=-7.0,
            circuit=CIRCUIT_SE_XFMR, ug2_filter=250.0))
        assert vx.dc_polyline == [(0.0, 300.0 / 0.2), (300.0, 0.0)]
        vp = eng.compute_working_line(AmpParams(
            ub=300.0, ug1_bias=-7.0, circuit=CIRCUIT_PP, pp_raa=8.0,
            pp_ra_dc=0.1, ug2_filter=250.0))
        assert vp.dc_polyline == [(0.0, 300.0 / 0.1), (300.0, 0.0)]

    def test_the_rest_point_of_a_series_with_a_model_is_the_models(self):
        """The readings are of a tube that draws a fifth less."""
        from lm19.amp_engine import AmplifierEngine, AmpParams
        from lm19.amplifier.rest_point import _find_model_dc_q_point
        from lm19.tube_sim import quick_pentode
        model, pts = quick_pentode("EL84")
        weaker = [dict(point, ia=0.8 * point["ia"]) for point in pts]
        eng, by_its_readings = AmplifierEngine(), AmplifierEngine()
        eng.set_data(weaker, series_labels={}, srk=None, is_triode=False,
                     series_models={0: model})
        by_its_readings.set_data(weaker, series_labels={}, srk=None, is_triode=False)
        p = AmpParams(ub=300.0, ug1_bias=-7.0, circuit=CIRCUIT_PP, pp_raa=8.0,
                      ug2_filter=250.0, series_id=0)
        v = eng.compute_working_line(p)
        assert v.q_ua is not None and v.q_ia is not None
        assert v.polyline
        assert by_its_readings.compute_working_line(p).q_ia < 0.9 * v.q_ia
        exp = _find_model_dc_q_point(
            eng._series_models[0], 300.0, 0.1, -7.0, 250.0)
        assert exp is not None
        assert v.q_ua != 0 and abs(v.q_ua - exp[0]) < 1e-6
        assert abs(v.q_ia - exp[1]) < 1e-6

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR])
    @pytest.mark.parametrize("on_the_model", [True, False])
    def test_a_swing_past_the_scan_has_its_ends_on_the_model(self, circuit, on_the_model):
        """The scan ends at -1 V and the drive goes to 0: the figures of the
        model were there, and the swing had left every plot without a word."""
        from lm19.amp_engine import AmplifierEngine, AmpParams
        from lm19.tube_sim import quick_pentode
        model, points = quick_pentode("EL84")
        engine = AmplifierEngine()
        engine.set_data([p for p in points if p["ug1"] <= -1.0], series_labels={}, srk=None, is_triode=False,
                        series_models={1: model}, series_model_parents={1: 0})
        view = engine.compute_working_line(AmpParams(
            circuit=circuit, ub=250.0, ra=5.2, ra_dc=0.1, ug1_bias=-7.3, half_swing=7.3, ug2_filter=250.0,
            series_id=0, sources=[MODEL_TYPE_KOREN if on_the_model else SOURCE_MEASUREMENTS]))
        ends = {key: view.swing_geometry[key] for key in ("pt_neg", "pt_low_half", "pt_high_half", "pt_pos")
                if key in view.swing_geometry}
        assert view.swing_geometry["ug1_0"] == -7.3
        if not on_the_model:
            # (the swing the curves hold, or none)
            assert all(point["ug1"] <= -1.0 for point in ends.values())
            return
        assert [point["ug1"] for point in ends.values()] == pytest.approx([-14.6, -10.95, -3.65, 0.0])
        for point in ends.values():
            assert point["ia"] == pytest.approx(model.ia(point["ua"], point["ug1"], 250.0), abs=0.05)
            if circuit == CIRCUIT_SE:
                assert point["ua"] == pytest.approx(250.0 - 5.2 * point["ia"], abs=0.5)

    def test_se_model_source_live_parity(self):
        """SE model source (dense-Chebyshev branch): live == analyze."""
        from lm19.amp_engine import AmplifierEngine, AmpParams
        from lm19.tube_sim import quick_pentode
        model, pts = quick_pentode("EL84")
        eng = AmplifierEngine()
        eng.set_data(pts, series_labels={}, srk=None, is_triode=False,
                     series_models={0: model})
        src = model.model_type
        p = AmpParams(ub=300.0, ra=5.0, ug1_bias=-7.0, half_swing=3.0,
                      ug2_filter=250.0, hd_method=HD_METHOD_CHEBYSHEV,
                      sources=[src], series_id=0)
        live = eng.compute_working_line(p)
        full = eng.analyze(p).working_line
        assert live.hd is not None and full.hd is not None
        assert live.hd["thd"] == full.hd["thd"]


class TestFeedLegacyConsumers:
    """The curves tab and Q markers read renderer._load_line_* — the
    controller must feed them (mutant: dropped _feed_legacy)."""

    class _R:
        """Stub renderer mirrors the contract the controller consumes
        (mock rule). draw_qpoint_all: the feed itself redraws the
        Q/swing markers."""

        _load_line_intersections: list = []
        _load_line_analysis = None
        _pp_composite: list = []
        _pp_bias: float = 0.0

        def __init__(self) -> None:
            self.qpoint_redraws = 0

        def draw_qpoint_all(self) -> None:
            self.qpoint_redraws += 1

        def name_on_2d(self, _sid: int, _volts: float) -> None:
            """Nothing is drawn on it."""

    def test_renderer_attrs_fed_and_cleared(self, qapp, qtbot):
        import pyqtgraph as pg
        from lm19.amp_engine import AmplifierEngine, AmpParams
        from app.working_line import WorkingLineController
        eng = AmplifierEngine()
        eng.set_data(_triode_points(), series_labels={}, srk=None,
                     is_triode=True)
        plot = pg.PlotWidget()
        qtbot.addWidget(plot)
        renderer = self._R()
        p = AmpParams(ub=300.0, ra=10.0, ug1_bias=-6.0, half_swing=3.0,
                      hd_method=HD_METHOD_5POINT)
        ctrl = WorkingLineController(plot, eng, lambda: p,
                                     renderer=renderer)
        ctrl.set_visible(True)
        qtbot.waitUntil(lambda: not ctrl._timer.isActive(), timeout=2000)
        assert renderer._load_line_intersections
        assert renderer._load_line_analysis is not None
        assert renderer._load_line_analysis.get("ua_0") is not None
        # Geometry arrives with non-5point methods too; the feed
        # itself redraws the markers (they used to go stale).
        assert renderer._load_line_analysis.get("pt_neg") is not None
        assert renderer.qpoint_redraws >= 1
        redraws_before_off = renderer.qpoint_redraws
        ctrl.set_visible(False)
        assert renderer._load_line_intersections == []
        assert renderer._load_line_analysis is None
        assert renderer.qpoint_redraws > redraws_before_off


class TestUlModelFamily:
    """Dashed model UL family — the curves the tube actually follows
    at tap>0; computed by the SAME wrapped object as intersections."""

    def _engine_pp(self, tap):
        from lm19.amp_engine import AmplifierEngine, AmpParams
        from lm19.tube_sim import quick_pentode
        model, pts = quick_pentode("EL84")
        eng = AmplifierEngine()
        eng.set_data(pts, series_labels={}, srk=None, is_triode=False,
                     series_models={0: model})
        p = AmpParams(ub=300.0, ug1_bias=-7.0, half_swing=3.0,
                      circuit=CIRCUIT_PP, pp_raa=8.0, ug2_filter=250.0,
                      hd_method=HD_METHOD_CHEBYSHEV, ul_tap=tap, series_id=0)
        return eng, p, model

    def test_family_matches_wrapped_model_not_raw_ug2(self):
        """Discriminator: curves == the model with the screen following
        the anode, NOT the raw fixed-Ug2 one (the difference is
        material). The screen rests at its own supply (250 V) and swings
        with the winding voltage, which is zero at the supply voltage
        of the stage (300 V): Ug2k = 250 + tap * (Ua - 300)."""
        import numpy as np
        from lm19.tube_model_base import model_ia_array
        eng, p, model = self._engine_pp(0.35)
        v = eng.compute_working_line(p)
        assert v.model_family
        g, ua, ia = v.model_family[len(v.model_family) // 2]
        exp = np.asarray(model_ia_array(
            model, ua, np.full_like(ua, g), 250.0 + 0.35 * (ua - 300.0)),
            dtype=float)
        assert np.allclose(ia, exp, rtol=1e-9, atol=1e-9)
        raw = np.asarray(model_ia_array(
            model, ua, np.full_like(ua, g), 250.0), dtype=float)
        assert float(np.max(np.abs(exp - raw))) > 0.5   # raw Ug2 != UL
        # and not the law pivoted on the screen supply instead of the
        # stage supply (the two differ because 250 V != 300 V here)
        wrong_pivot = np.asarray(model_ia_array(
            model, ua, np.full_like(ua, g), 250.0 + 0.35 * (ua - 250.0)),
            dtype=float)
        assert float(np.max(np.abs(exp - wrong_pivot))) > 0.5

    def test_family_curves_match_intersection_ug1s(self):
        eng, p, _ = self._engine_pp(0.35)
        v = eng.compute_working_line(p)
        fam_ug1 = [g for g, _ua, _ia in v.model_family]
        assert fam_ug1 == sorted({round(i["ug1"], 2)
                                  for i in v.intersections})

    def test_tap_zero_and_no_model_negative_space(self):
        eng, p, _ = self._engine_pp(0.0)
        assert eng.compute_working_line(p).model_family == []
        # no model: family empty + honest fixed_ug2 note
        from lm19.amp_engine import AmplifierEngine, AmpParams
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        eng2 = AmplifierEngine()
        eng2.set_data(pts, series_labels={}, srk=None, is_triode=False)
        p2 = AmpParams(ub=300.0, ug1_bias=-7.0, circuit=CIRCUIT_PP, pp_raa=8.0,
                       ug2_filter=250.0, ul_tap=0.35)
        v2 = eng2.compute_working_line(p2)
        assert v2.model_family == []
        assert v2.note == VIEW_NOTE_FIXED_UG2

    def test_controller_draws_and_redraws_family(self, qapp, qtbot):
        """Live: family items in the scene; a tap change redraws (the
        cache key includes ul_tap); tap->0 clears."""
        import numpy as np
        import pyqtgraph as pg
        from app.working_line import WorkingLineController
        eng, p, _ = self._engine_pp(0.35)
        plot = pg.PlotWidget()
        qtbot.addWidget(plot)
        state = {"p": p}
        ctrl = WorkingLineController(plot, eng, lambda: state["p"])
        ctrl.set_visible(True)
        qtbot.waitUntil(lambda: not ctrl._timer.isActive(), timeout=3000)
        drawn = [it for it in ctrl._family_items
                 if it.xData is not None and len(it.xData)]
        assert drawn
        assert all(it.scene() is not None for it in drawn)
        first = np.array(drawn[0].yData)
        # tap change -> curve values change
        from lm19.amp_engine import AmpParams
        state["p"] = AmpParams(**{**p.__dict__, "ul_tap": 0.8})
        ctrl.schedule()
        qtbot.waitUntil(lambda: not ctrl._timer.isActive(), timeout=3000)
        second = np.array(ctrl._family_items[0].yData)
        assert not np.array_equal(first, second)
        # tap -> 0: family cleared
        state["p"] = AmpParams(**{**p.__dict__, "ul_tap": 0.0})
        ctrl.schedule()
        qtbot.waitUntil(lambda: not ctrl._timer.isActive(), timeout=3000)
        assert all(it.xData is None or not len(it.xData)
                   for it in ctrl._family_items)

    def test_reattach_restores_family(self, qapp, qtbot):
        import pyqtgraph as pg
        from app.working_line import WorkingLineController
        eng, p, _ = self._engine_pp(0.35)
        plot = pg.PlotWidget()
        qtbot.addWidget(plot)
        ctrl = WorkingLineController(plot, eng, lambda: p)
        ctrl.set_visible(True)
        qtbot.waitUntil(lambda: not ctrl._timer.isActive(), timeout=3000)
        assert any(it.scene() is not None for it in ctrl._family_items)
        plot.clear()
        ctrl.reattach()
        drawn = [it for it in ctrl._family_items
                 if it.xData is not None and len(it.xData)]
        assert drawn
        assert all(it.scene() is not None for it in drawn)


# Swings for the method-label pins on this 2 V grid: Chebyshev accepts
# the wider window and refuses the narrower one, where the 5-point
# fallback takes over and relabels the result.
_CHEBYSHEV_SWING_V = 4.0
_CHEBYSHEV_REFUSED_SWING_V = 2.0


class TestMethodVisibilityRule:
    """Method label on every displayed number."""

    def test_info_carries_method_label(self, rig, qtbot):
        ctrl, state, plot, info, _ = rig
        state["params"].hd_method = HD_METHOD_CHEBYSHEV
        # Wide enough that Chebyshev accepts the window: on this 2 V grid
        # a swing that ends on the levels leaves it three crossings and no
        # level beyond an edge, and the result would legitimately be
        # relabelled by the 5-point fallback (see test_hd_fallback.py) --
        # which would pin the fallback, not the label of the method that
        # was asked for.
        state["params"].half_swing = _CHEBYSHEV_SWING_V
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        assert t("plot.Wl_method_chebyshev") in info.text()

    def test_refused_method_label_shows_5point(self, rig, qtbot):
        """Fallback changes the LABEL: a refused window -> 5-point."""
        ctrl, state, plot, info, _ = rig
        state["params"].hd_method = HD_METHOD_CHEBYSHEV
        state["params"].half_swing = _CHEBYSHEV_REFUSED_SWING_V
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        assert t("plot.Wl_method_5point") in info.text()
        assert t("plot.Wl_method_chebyshev") not in info.text()

    def test_dft_without_model_label_shows_5point(self, rig, qtbot):
        """Fallback changes the LABEL: DFT without a model -> 5-point."""
        ctrl, state, plot, info, _ = rig
        state["params"].hd_method = HD_METHOD_DFT
        ctrl.set_visible(True)
        _wait_idle(qtbot, ctrl)
        assert t("plot.Wl_method_5point") in info.text()
        assert t("plot.Wl_method_dft") not in info.text()

    def test_live_hd_equals_analyze_hd_real_data(self, qapp):
        """Live/panel unity on REAL data: live-layer THD == full
        Analyze THD with the same method (single routing — a forced-
        method mutant in compute_working_line is caught here)."""
        from lm19.amp_engine import AmplifierEngine, AmpParams
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        eng = AmplifierEngine()
        eng.set_data(pts, series_labels={}, srk=None, is_triode=False)
        p = AmpParams(ub=300.0, ug1_bias=-7.0, half_swing=3.0,
                      circuit=CIRCUIT_PP, pp_raa=8.0,
                      ug2_filter=250.0, hd_method=HD_METHOD_CHEBYSHEV)
        live = eng.compute_working_line(p)
        full = eng.analyze(p).working_line
        assert live.hd is not None and full.hd is not None
        assert live.hd["thd"] == full.hd["thd"]
        assert live.method_used == full.method_used == HD_METHOD_CHEBYSHEV
        assert live.polyline == full.polyline    # same kink geometry

    def test_budget_overrun_logged(self, rig, qtbot, monkeypatch, caplog):
        """Degradation is visible: exceeding the budget logs WARNING."""
        import time as _time
        from lm19.amp_engine import WorkingLineView
        ctrl, state, *_ = rig

        def slow(p):
            _time.sleep(0.06)
            return WorkingLineView(circuit=p.circuit)

        monkeypatch.setattr(ctrl._engine, "compute_working_line", slow)
        ctrl.set_visible(True)
        with caplog.at_level(logging.WARNING, logger="app.working_line"):
            _wait_idle(qtbot, ctrl)
        assert any("recompute" in r.message and "budget" in r.message
                   for r in caplog.records)
