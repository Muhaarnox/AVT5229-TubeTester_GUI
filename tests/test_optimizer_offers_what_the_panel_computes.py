"""A point the optimizer offers is one the panel computes.

Found on a real pentode scan with several screen levels:
* a refined point carried the figures of the screen level the panel
  stood on when the run was started, not of the level it names;
* the bias was searched over the limits of the bias field, which left
  two or three values inside the scan of a small tube and stopped short
  of the bias of a large one — whose bias the field could not hold;
* whatever else makes the panel compute an applied point differently
  (the precision of its fields, another load line) was not said.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional
from unittest.mock import MagicMock

import pytest

from PySide6.QtWidgets import QApplication

import app.optimize_controller as optimize_controller
import app.optimize_worker as optimize_worker
import lm19.amplifier.distortion as distortion
import lm19.optimizer as optimizer
import lm19.optimizer_point as optimizer_point
from app.amp_control_panel import AmpControlPanel
from app.main_window import MainWindow
from i18n_setup import t
from lm19.amplifier import (
    build_stage_load_line,
    compute_distortion,
    find_intersections,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_DFT,
    KEY_HD3_NOT_READ,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.label_formats import as_set
from lm19.optimizer import (
    OptimizerConstraints,
    OptPoint,
    optimize_measurements,
    optimize_model,
    optimize_pp,
    refine_optimum,
)
from lm19.tube_sim import ScanGrid, load_model, quick_triode
from tests._idle_workers import idle
from tests._main_window import lines_drawn

# ── module local constants ──
UB = 300.0
SCREEN_LOW, SCREEN_HIGH = 200.0, 250.0
NO_PA_LIMIT_W = 1000.0
OVERLAY_SID = 1
WARNING_SIGN = chr(0x26A0)
# a scan as a curve tracer for large triodes writes it: far below the
# limits the bias field is built with
DEEP_LEVELS = [-120.0, -105.0, -90.0, -75.0, -60.0, -45.0, -30.0, -15.0]


def _two_screens() -> List[Dict]:
    """A pentode scanned at two screen voltages."""
    return load_model("EL84").generate_scan(ScanGrid(
        ua=(0, 300, 10), ug1=(-15, 0, 1.5),
        ug2=(SCREEN_LOW, SCREEN_HIGH, SCREEN_HIGH - SCREEN_LOW),
        uh=6.3, ih=0.76))


def _constraints(circuit: str = CIRCUIT_SE) -> OptimizerConstraints:
    return OptimizerConstraints(
        circuit=circuit, hd_method=HD_METHOD_5POINT,
        pa_max_w=NO_PA_LIMIT_W, ug1_range=(-12.0, -3.0),
        ra_range=(3.0, 9.0), ug1_steps=7, ra_steps=4, swing_steps=1)


# ── the refinement ────────────────────────────────────────────────────

class TestAPointIsRefinedOnTheCurvesOfItsOwnScreen:

    @pytest.fixture(scope="class")
    def points(self) -> List[Dict]:
        return _two_screens()

    def _a_point_at(self, points: List[Dict], screen: float) -> OptPoint:
        result = optimize_measurements(
            points, ub=UB, constraints=_constraints(),
            ug2_filter=SCREEN_LOW, ug2_values=[SCREEN_LOW, SCREEN_HIGH])
        at_screen = [p for p in result.grid_points
                     if p.valid and p.ug2 == screen]
        assert at_screen
        return min(at_screen, key=lambda p: p.thd)

    def _figures(self, points: List[Dict], point: OptPoint,
                 screen: float) -> Optional[Dict]:
        line = build_stage_load_line(CIRCUIT_SE, point.ub, point.ra)
        return compute_distortion(
            find_intersections(points, line, ug2_filter=screen),
            ug1_bias=point.ug1, half_swing=point.half_swing or None,
            ub=point.ub)

    @pytest.mark.parametrize("screen, panel_stands_on", [
        (SCREEN_HIGH, SCREEN_LOW), (SCREEN_LOW, SCREEN_HIGH)])
    def test_whatever_level_the_caller_stands_on(
            self, points: List[Dict], screen: float,
            panel_stands_on: float) -> None:
        start = self._a_point_at(points, screen)
        refined = refine_optimum(
            start, points, None, _constraints(), ug2_filter=panel_stands_on)
        assert refined is not None and refined.ug2 == screen
        own = self._figures(points, refined, screen)
        other = self._figures(points, refined, panel_stands_on)
        assert own is not None
        assert refined.thd == pytest.approx(own["thd"], rel=1e-9)
        assert refined.pout_mw == pytest.approx(own["pout_mw"], rel=1e-9)
        # the two levels are two different stages at this point
        assert other is None or abs(other["pout_mw"] - own["pout_mw"]) > (
            0.05 * own["pout_mw"])

    def test_the_curves_are_grouped_for_the_level_of_the_point(
            self, points: List[Dict],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """... and once: a search asks for them hundreds of times."""
        start = self._a_point_at(points, SCREEN_HIGH)
        asked = self._levels_put_together(monkeypatch)
        refine_optimum(start, points, None, _constraints(),
                       ug2_filter=SCREEN_LOW)
        assert asked == [SCREEN_HIGH]

    # (the anode of a transformer stage swings above its supply: the curves
    # have to go on there)
    @pytest.mark.parametrize("circuit, ub", [
        (CIRCUIT_SE, UB), (CIRCUIT_SE_XFMR, 200.0), (CIRCUIT_CF, UB)])
    def test_the_grid_puts_the_curves_of_a_level_together_once(
            self, points: List[Dict], circuit: str, ub: float,
            monkeypatch: pytest.MonkeyPatch) -> None:
        asked = self._levels_put_together(monkeypatch)
        result = optimize_measurements(
            points, ub=ub, constraints=_constraints(circuit),
            ug2_filter=SCREEN_LOW, ug2_values=[SCREEN_LOW, SCREEN_HIGH])
        assert {p.ug2 for p in result.grid_points if p.valid} == {SCREEN_LOW, SCREEN_HIGH}
        assert asked == [SCREEN_LOW, SCREEN_HIGH]

    @staticmethod
    def _levels_put_together(monkeypatch: pytest.MonkeyPatch) -> List[Optional[float]]:
        """The screen level of every set of curves the optimizer makes."""
        asked: List[Optional[float]] = []
        real = distortion.CurvesOfATube.__init__

        def made(tube: object, points: List[Dict], ug2_filter: Optional[float] = None,
                 *more: object) -> None:
            asked.append(ug2_filter)
            real(tube, points, ug2_filter, *more)

        monkeypatch.setattr(distortion.CurvesOfATube, "__init__", made)
        return asked

    def test_a_follower_reads_the_level_of_its_point_too(
            self, points: List[Dict],
            monkeypatch: pytest.MonkeyPatch) -> None:
        constraints = _constraints(CIRCUIT_CF)
        result = optimize_measurements(
            points, ub=UB, constraints=constraints,
            ug2_filter=SCREEN_LOW, ug2_values=[SCREEN_LOW, SCREEN_HIGH])
        at_high = [p for p in result.grid_points
                   if p.valid and p.ug2 == SCREEN_HIGH]
        assert at_high
        asked = self._levels_put_together(monkeypatch)
        refine_optimum(at_high[0], points, None, constraints,
                       ug2_filter=SCREEN_LOW)
        assert asked == [SCREEN_HIGH]

    def test_a_point_without_a_screen_takes_every_curve(self) -> None:
        _model, points = quick_triode("12AX7")
        constraints = OptimizerConstraints(
            circuit=CIRCUIT_SE, hd_method=HD_METHOD_5POINT,
            pa_max_w=NO_PA_LIMIT_W, ug1_range=(-3.0, -0.5),
            ra_range=(50.0, 200.0), ug1_steps=6, ra_steps=4, swing_steps=1)
        result = optimize_measurements(points, ub=250.0,
                                       constraints=constraints)
        start = min((p for p in result.grid_points if p.valid),
                    key=lambda p: p.thd)
        assert start.ug2 == 0.0
        assert optimizer_point._screen_filter(start.ug2) is None
        # the caller's level names no curve of a triode scan: a point
        # refined by it would find nothing to stand on
        refined = refine_optimum(start, points, None, constraints,
                                 ug2_filter=SCREEN_HIGH)
        assert refined is not None

    @pytest.mark.parametrize("of_the_run", [SCREEN_HIGH, None])
    def test_a_pair_keeps_the_screen_of_the_run(
            self, points: List[Dict], monkeypatch: pytest.MonkeyPatch,
            of_the_run: Optional[float]) -> None:
        """A pair is run at one screen setting, that of the caller —
        also when it is "every curve": the point then names a screen
        voltage (for the display) that selected nothing in the run."""
        constraints = _constraints(CIRCUIT_PP)
        constraints.ra_range = (6.0, 10.0)
        result = optimizer.optimize_pp(
            points, ub=UB, constraints=constraints, ug2_filter=of_the_run)
        start = next(p for p in result.grid_points if p.valid)
        assert start.ug2 > 0
        asked: List[Optional[float]] = []
        real = optimizer_point.build_pair_surfaces

        def surfaces(pts_a: List[Dict], pts_b: Optional[List[Dict]],
                     ug2_filter: Optional[float] = None) -> object:
            asked.append(ug2_filter)
            return real(pts_a, pts_b, ug2_filter)

        monkeypatch.setattr(optimizer_point, "build_pair_surfaces", surfaces)
        refine_optimum(start, points, None, constraints,
                       ug2_filter=of_the_run)
        assert asked == [of_the_run]


# ── the window ────────────────────────────────────────────────────────

def _deep_triode(sid: int = 0) -> List[Dict]:
    """A large triode: ia = S*(ug1 + ua/mu), cut off at zero."""
    return [{"ua": float(ua), "ug1": ug1, "series_id": sid,
             "ia": max(0.0, 1.5 * (ug1 + ua / 4.0))}
            for ug1 in DEEP_LEVELS for ua in range(0, 501, 25)]


def _shown(window: MainWindow, points: List[Dict]) -> None:
    window.plot_mgr.points = points
    window.plot_mgr.invalidate_cache()
    window.plot_mgr.render_all()


class TestAPointSaysWhatItWasComputedOn:
    """The panel has a column of figures for the curves and one for the model:
    a point is held against its own."""

    @staticmethod
    def _asked(circuit: str = CIRCUIT_SE, method: str = HD_METHOD_5POINT) -> OptimizerConstraints:
        return replace(_constraints(circuit), hd_method=method, ug1_steps=2, ra_steps=2)

    @pytest.mark.parametrize("run, on_model", [
        ("the curves", False), ("the curves by the spectrum", True), ("the model", True),
        ("a pair on the curves", False), ("a pair on the model", True)])
    def test_in_every_run(self, run: str, on_model: bool) -> None:
        points = [p for p in _two_screens() if p["ug2"] == SCREEN_HIGH]
        model = load_model("EL84") if on_model else None
        pair = "pair" in run
        asked = self._asked(CIRCUIT_PP if pair else CIRCUIT_SE,
                            HD_METHOD_DFT if on_model else HD_METHOD_5POINT)
        if pair:
            result = optimize_pp(points, ub=UB, constraints=asked, model=model,
                                 ug2_filter=SCREEN_HIGH)
        elif run == "the model":
            asked = replace(asked, ub_range=(UB, UB))
            result = optimize_model(model, asked, ug1_values=sorted({p["ug1"] for p in points}),
                                    ug2=SCREEN_HIGH, points=points)
        else:
            result = optimize_measurements(points, ub=UB, constraints=asked, model=model,
                                           ug2_filter=SCREEN_HIGH)
        refined = refine_optimum(result.best, points, model, asked, ug2_filter=SCREEN_HIGH)
        assert {p.on_model for p in (*result.grid_points, refined)} == {on_model}


# A worker that never runs; it keeps what it was started with.
_Worker = idle(optimize_worker.OptimizeWorker)


class TestTheBiasIsSearchedWhereTheTubeWasMeasured:

    def test_the_grid_of_the_run_spans_the_measured_levels(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _shown(window, _deep_triode())
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        window.amplifier.optimizer.run()
        constraints = _Worker.started_with["constraints"]
        assert constraints.ug1_range == (DEEP_LEVELS[0], DEEP_LEVELS[-1])
        field = window.amp_control_panel.ug1_spin
        assert constraints.ug1_range != (field.minimum(), field.maximum())

    def test_the_levels_are_those_of_the_series_analysed(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        shallow = [{"ua": float(ua), "ug1": ug1, "series_id": OVERLAY_SID,
                    "ia": max(0.0, 2.0 * (ug1 + ua / 20.0))}
                   for ug1 in (-9.0, -7.0, -5.0, -3.0)
                   for ua in range(0, 301, 25)]
        window.plot_mgr.series_labels = {OVERLAY_SID: "a small tube"}
        _shown(window, _deep_triode() + shallow)
        combo = window.amp_control_panel.source_combo
        combo.setCurrentIndex(combo.findData(OVERLAY_SID))
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        window.amplifier.optimizer.run()
        assert _Worker.started_with["constraints"].ug1_range == (-9.0, -3.0)


class TestTheBiasFieldHoldsEveryMeasuredLevel:

    def test_a_deep_scan_widens_the_field(self, window: MainWindow) -> None:
        field = window.amp_control_panel.ug1_spin
        built_with = field.minimum()
        assert built_with > DEEP_LEVELS[0]
        _shown(window, _deep_triode())
        assert field.minimum() == DEEP_LEVELS[0]
        field.setValue(-75.0)
        assert field.value() == -75.0

    def test_an_applied_point_keeps_its_bias(self, window: MainWindow) -> None:
        _shown(window, _deep_triode())
        window.amplifier.optimizer._put_on_the_panel(400.0, 0.0, -90.0, 5.0, 20.0)
        assert window.amp_control_panel.ug1_spin.value() == -90.0

    def test_the_plots_tell_the_panel_both_ends(
            self, window: MainWindow) -> None:
        told = MagicMock()
        window.amp_control_panel.hold_bias_levels = told
        positive = [{"ua": 100.0, "ug1": 4.2, "ia": 30.0, "series_id": 0}]
        _shown(window, _deep_triode() + positive)
        told.assert_called_with(DEEP_LEVELS[0], 4.2)

    def test_no_data_tells_it_nothing(self, window: MainWindow) -> None:
        told = MagicMock()
        window.amp_control_panel.hold_bias_levels = told
        window.plot_mgr.clear_all()
        told.assert_not_called()


class TestHoldBiasLevels:

    @pytest.fixture
    def panel(self, qapp: QApplication) -> AmpControlPanel:
        return AmpControlPanel()

    def test_it_widens_to_whole_volts_on_both_sides(
            self, panel: AmpControlPanel) -> None:
        field = panel.ug1_spin
        panel.hold_bias_levels(field.minimum() - 12.3, field.maximum() + 2.2)
        assert (field.minimum(), field.maximum()) == (-63.0, 3.0)

    def test_it_never_narrows(self, panel: AmpControlPanel) -> None:
        field = panel.ug1_spin
        before = (field.minimum(), field.maximum())
        field.setValue(-42.0)
        panel.hold_bias_levels(-9.0, -1.0)
        assert (field.minimum(), field.maximum()) == before
        assert field.value() == -42.0

    def test_each_side_on_its_own(self, panel: AmpControlPanel) -> None:
        field = panel.ug1_spin
        top = field.maximum()
        panel.hold_bias_levels(-80.0, -1.0)
        assert (field.minimum(), field.maximum()) == (-80.0, top)
        panel.hold_bias_levels(-5.0, 6.0)
        assert (field.minimum(), field.maximum()) == (-80.0, 6.0)

    def test_the_bias_entered_and_the_analysis_stay(
            self, panel: AmpControlPanel) -> None:
        panel.ug1_spin.setValue(-7.5)
        changed = MagicMock()
        panel.settings_changed.connect(changed)
        panel.hold_bias_levels(-120.0, 0.0)
        assert panel.ug1_spin.value() == -7.5
        changed.assert_not_called()


# ── an applied point against the panel ────────────────────────────────

def _scan() -> List[Dict]:
    return [{"ua": float(ua), "ug1": ug1, "series_id": 0,
             "ia": max(0.0, 0.004 * (ua / 12.0 + ug1 + 14.0) ** 2 * 10.0)}
            for ug1 in (-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0)
            for ua in range(0, 301, 10)]


def _panel_figures(window: MainWindow) -> Dict:
    return window.amplifier.result.per_source[SOURCE_MEASUREMENTS].dist


def _point_as_the_panel_has_it(window: MainWindow, **changed: float
                               ) -> OptPoint:
    """The stage now on the panel, as an optimizer point."""
    panel = window.amp_control_panel
    dist = _panel_figures(window)
    fields = dict(
        ub=panel.ub_spin.value(), ug2=0.0, ug1=panel.ug1_spin.value(),
        ra=panel.ra_spin.value(), thd=dist["thd"], hd2=dist["hd2"],
        hd3=dist["hd3"], pout_mw=dist["pout_mw"], pa_mw=1000.0,
        ia_0=dist["ia_0"], ua_0=dist["ua_0"], amp_class="A",
        max_swing=dist["half_swing"], half_swing=dist["half_swing"])
    fields.update(changed)
    return OptPoint(**fields)


@pytest.fixture
def staged(window: MainWindow) -> MainWindow:
    """A window with a scan on the plots and a stage that has figures."""
    _shown(window, _scan())
    panel = window.amp_control_panel
    panel.ub_spin.setValue(250.0)
    panel.ra_spin.setValue(8.0)
    panel.ug1_spin.setValue(-6.0)
    panel.swing_spin.setValue(3.0)
    window.amplifier.update()
    assert _panel_figures(window) is not None
    return window


class TestAnAppliedPointIsCheckedAgainstThePanel:

    def _status(self, window: MainWindow) -> str:
        return window.amp_control_panel.optimizer.opt_status_label.text()

    def test_a_point_the_panel_reproduces_says_nothing_more(
            self, staged: MainWindow) -> None:
        point = _point_as_the_panel_has_it(staged)
        staged.amplifier.optimizer.apply(point)
        status = self._status(staged)
        for told in (t("amp.opt_applied", point="").strip(),
                     t("amp.opt_point", ub="250", load="Ra", ra="8",
                       ug1=as_set(point.ug1)).split("  ")[-1],
                     t("amp.opt_point_swing", swing="3")):
            assert told in status
        assert WARNING_SIGN not in status

    def test_its_stage_is_analysed_once(self, staged: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """Field by field, "Apply" held the window for fifty seconds."""
        point = _point_as_the_panel_has_it(staged, ub=240.0, ug1=-7.0, ra=6.0, half_swing=2.0)
        analysed, real = [], staged.amp_engine.analyze
        monkeypatch.setattr(staged.amp_engine, "analyze", lambda params: analysed.append(params) or real(params))
        staged.amplifier.optimizer.apply(point)
        (params,) = analysed
        assert (params.ub, params.ug1_bias, params.ra, params.half_swing) == (240.0, -7.0, 6.0, 2.0)
        assert staged.amplifier.result.params is params

    def test_other_figures_are_said_with_both_pairs(
            self, staged: MainWindow) -> None:
        dist = _panel_figures(staged)
        listed = _point_as_the_panel_has_it(
            staged, thd=dist["thd"] / 3.0, pout_mw=dist["pout_mw"] * 2.0)
        staged.amplifier.optimizer.apply(listed)
        assert t("amp.opt_applied_differs", source=t("amp.source_measurements"),
                 thd=f"{dist['thd']:.2f}", hd2_only="",
                 pout=f"{dist['pout_mw'] / 1000.0:.3f}",
                 thd_list=f"{listed.thd:.2f}",
                 pout_list=f"{listed.pout_mw / 1000.0:.3f}"
                 ) in self._status(staged)

    def test_a_thd_of_the_second_harmonic_alone_is_marked(
            self, staged: MainWindow) -> None:
        """The THD of the panel in the line carries the mark the panel
        gives it when the third harmonic was not read."""
        listed = _point_as_the_panel_has_it(staged)
        listed.thd *= 3.0
        real = staged.amp_engine.analyze

        def unread(params: object) -> object:
            result = real(params)
            result.per_source[SOURCE_MEASUREMENTS].dist[
                KEY_HD3_NOT_READ] = True
            return result

        staged.amp_engine.analyze = unread
        text = staged.amplifier.optimizer.check_of(listed)
        dist = _panel_figures(staged)
        assert f"{dist['thd']:.2f}%{t('amp.thd_hd2_only')}" in text

    def test_no_figures_is_said(self, staged: MainWindow) -> None:
        # a bias above every measured level: the panel has nothing
        staged.amp_control_panel.hold_bias_levels(-12.0, 9.0)
        staged.amplifier.optimizer.apply(_point_as_the_panel_has_it(staged, ug1=9.0))
        assert _panel_figures(staged) is None
        assert t("amp.opt_applied_no_figures") in self._status(staged)

    @pytest.mark.parametrize("thd_factor, pout_factor, agrees", [
        (1.0 + 0.9 * optimize_controller._APPLIED_POINT_AGREEMENT, 1.0, True),
        (1.0 + 1.5 * optimize_controller._APPLIED_POINT_AGREEMENT, 1.0, False),
        (1.0 - 1.5 * optimize_controller._APPLIED_POINT_AGREEMENT, 1.0, False),
        (1.0, 1.0 + 0.9 * optimize_controller._APPLIED_POINT_AGREEMENT, True),
        (1.0, 1.0 + 1.5 * optimize_controller._APPLIED_POINT_AGREEMENT, False),
        (1.0, 1.0 - 1.5 * optimize_controller._APPLIED_POINT_AGREEMENT, False),
    ])
    def test_the_two_agree_within_a_share_of_the_point(
            self, thd_factor: float, pout_factor: float,
            agrees: bool) -> None:
        point = OptPoint(ub=250.0, ug2=0.0, ug1=-6.0, ra=8.0, thd=4.0,
                         hd2=3.0, hd3=1.0, pout_mw=900.0, pa_mw=1000.0,
                         ia_0=10.0, ua_0=200.0, amp_class="A",
                         max_swing=3.0, half_swing=3.0)
        dist = {"thd": point.thd * thd_factor,
                "pout_mw": point.pout_mw * pout_factor}
        assert optimize_controller.agrees_with_point(dist, point) is agrees

    def test_tiny_distortions_are_compared_by_their_difference(
            self) -> None:
        floor = optimize_controller._APPLIED_THD_FLOOR_PCT
        point = OptPoint(ub=250.0, ug2=0.0, ug1=-6.0, ra=8.0, thd=0.01,
                         hd2=0.01, hd3=0.0, pout_mw=900.0, pa_mw=1000.0,
                         ia_0=10.0, ua_0=200.0, amp_class="A",
                         max_swing=3.0, half_swing=3.0)
        # three times the THD of the point, and still the same figure
        assert optimize_controller.agrees_with_point(
            {"thd": 0.03, "pout_mw": 900.0}, point)
        assert not optimize_controller.agrees_with_point(
            {"thd": point.thd + 1.5 * floor, "pout_mw": 900.0}, point)

    @pytest.mark.parametrize("on_model", [False, True])
    def test_a_point_is_held_against_the_source_it_was_computed_on(
            self, staged: MainWindow, on_model: bool) -> None:
        """The panel shows a column for the curves and one for the model: a
        point of the curves was told to differ by the figures of the model
        beside them, and let pass where only the other column agreed."""
        listed = _point_as_the_panel_has_it(staged, on_model=on_model)
        curves = {"thd": listed.thd, "pout_mw": listed.pout_mw}
        model = {"thd": listed.thd * 5.0, "pout_mw": listed.pout_mw * 0.5}
        real = staged.amp_engine.analyze

        def with_a_model(params: object) -> object:
            result = real(params)
            column = MagicMock(dist=model, follower=None)
            result.per_source[SOURCE_MEASUREMENTS].dist.update(curves)
            result.per_source = {**result.per_source, MODEL_TYPE_KOREN: column}
            result.tools_source = MODEL_TYPE_KOREN
            return result

        staged.amp_engine.analyze = with_a_model
        staged.amplifier_tab.render = MagicMock(return_value="")
        staged.amplifier_tab.collect_warnings = MagicMock(return_value=[])
        told = staged.amplifier.optimizer.check_of(listed)
        if not on_model:
            assert told == ""
            listed.thd, listed.pout_mw = listed.thd * 3.0, listed.pout_mw * 2.0
            told, shown = staged.amplifier.optimizer.check_of(listed), curves
        else:
            shown = model
        source = t("amp.source_measurements") if not on_model else "Koren"
        assert f"({source})" in told
        assert f"{shown['thd']:.2f}%" in told and f"{listed.thd:.2f}%" in told

    def test_a_pair_is_read_from_the_figures_of_the_pair(
            self, staged: MainWindow) -> None:
        combo = staged.amp_control_panel.circuit_combo
        combo.setCurrentIndex(combo.findData(CIRCUIT_PP))
        staged.amplifier.update()
        pair = staged.amplifier.result.pp_dist
        assert pair is not None
        # the single-ended figures of the same analysis are not asked
        assert _panel_figures(staged) is None
        panel = staged.amp_control_panel
        listed = OptPoint(
            ub=panel.ub_spin.value(), ug2=0.0, ug1=panel.ug1_spin.value(),
            ra=panel.params_snapshot().pp_raa, thd=pair["thd"],
            hd2=pair["hd2"], hd3=pair["hd3"], pout_mw=pair["pout_mw"],
            pa_mw=1000.0, ia_0=10.0, ua_0=250.0, amp_class="A",
            max_swing=pair["half_swing"], half_swing=pair["half_swing"])
        assert staged.amplifier.optimizer.check_of(listed) == ""
        listed.pout_mw *= 3.0
        assert t("amp.opt_applied_differs", source=t("amp.source_measurements"),
                 thd=f"{pair['thd']:.2f}", hd2_only="",
                 pout=f"{pair['pout_mw'] / 1000.0:.3f}",
                 thd_list=f"{listed.thd:.2f}",
                 pout_list=f"{listed.pout_mw / 1000.0:.3f}"
                 ) == staged.amplifier.optimizer.check_of(listed)

    def test_the_figures_are_those_of_a_fresh_analysis(
            self, staged: MainWindow) -> None:
        listed = _point_as_the_panel_has_it(staged)
        stale = staged.amplifier.result
        stale.per_source[SOURCE_MEASUREMENTS].dist = {
            "thd": 99.0, "pout_mw": 1.0}
        # the analysis runs again: the stale figures are not compared
        assert staged.amplifier.optimizer.check_of(listed) == ""
        assert staged.amplifier.result is not stale

    def test_without_an_analysis_there_is_nothing_to_compare(
            self, staged: MainWindow) -> None:
        listed = _point_as_the_panel_has_it(staged, thd=50.0)
        staged.amplifier.update = lambda: None      # e.g. a dialog declined
        assert staged.amplifier.optimizer.check_of(listed) == ""

    def test_without_data_there_is_nothing_to_compare(
            self, window: MainWindow) -> None:
        point = OptPoint(ub=250.0, ug2=0.0, ug1=-6.0, ra=8.0, thd=4.0,
                         hd2=3.0, hd3=1.0, pout_mw=900.0, pa_mw=1000.0,
                         ia_0=10.0, ua_0=200.0, amp_class="A",
                         max_swing=3.0, half_swing=3.0)
        assert window.amplifier.optimizer.check_of(point) == ""


class TestOneAppliedLineAtATime:

    @pytest.fixture
    def panel(self, qapp: QApplication) -> AmpControlPanel:
        return AmpControlPanel()

    def test_the_last_one_replaces_the_one_before(
            self, panel: AmpControlPanel) -> None:
        panel.optimizer.set_status("the run")
        panel.optimizer.append_status("applied first")
        panel.optimizer.append_status("applied second")
        assert lines_drawn(panel.optimizer.opt_status_label) == ["the run", "applied second"]

    def test_a_new_status_takes_the_line_off(
            self, panel: AmpControlPanel) -> None:
        panel.optimizer.set_status("the run")
        panel.optimizer.append_status("applied")
        panel.optimizer.set_status("another run")
        assert panel.optimizer.opt_status_label.text() == "another run"
        panel.optimizer.append_status("applied again")
        assert lines_drawn(panel.optimizer.opt_status_label) == ["another run", "applied again"]

    def test_a_run_that_starts_leaves_nothing_of_the_last(
            self, panel: AmpControlPanel) -> None:
        panel.optimizer.set_status("the run")
        panel.optimizer.append_status("applied")
        panel.optimizer.set_running(True)
        assert panel.optimizer.opt_status_label.text() == ""
        panel.optimizer.append_status("applied again")
        assert panel.optimizer.opt_status_label.text() == "applied again"
